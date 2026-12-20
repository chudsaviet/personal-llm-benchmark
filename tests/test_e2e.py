import json
import shutil

import pytest
from helpers import FakeEndpoint, project_handler, write_project

from personal_llm_benchmark import cli
from personal_llm_benchmark.cli import main
from personal_llm_benchmark.client import ChatClient, RetryPolicy


@pytest.fixture
def fake(monkeypatch):
    """Route every client the CLI builds to one fake OpenAI-compatible endpoint."""
    endpoint = FakeEndpoint(handler=project_handler)

    def make_client(endpoint_config, retry):
        return ChatClient(
            base_url=endpoint_config.base_url,
            api_key=None,
            concurrency=endpoint_config.concurrency,
            retry=RetryPolicy(attempts=retry.attempts, initial_delay_s=0, max_delay_s=0),
            timeout_s=retry.timeout_s,
            http_client=endpoint.http_client(),
        )

    monkeypatch.setattr(cli, "make_client", make_client)
    return endpoint


def _only_run(root):
    runs = sorted((root / "runs").iterdir())
    assert len(runs) == 1, runs
    return runs[0]


def _jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_run_creates_all_outputs_and_numbers_match(tmp_path, fake, capsys):
    config, questions = write_project(tmp_path)

    code = main(["run", "--config", str(config), "--questions", str(questions), "--model", "under"])

    assert code == 0
    run = _only_run(tmp_path)
    assert run.name.endswith("-under")

    manifest = json.loads((run / "run.json").read_text(encoding="utf-8"))
    assert manifest["model"] == "under"
    assert manifest["program_version"] == "0.1.0"
    assert len(manifest["item_ids"]) == 4
    assert manifest["question_files"] and all(
        len(digest) == 64 for digest in manifest["question_files"].values()
    )
    # The snapshot names the key variable only; it never holds a key value.
    assert manifest["config"]["endpoints"]["fake"] == {
        "base_url": manifest["config"]["endpoints"]["fake"]["base_url"],
        "api_key_env": None,
        "concurrency": 2,
    }

    answers = _jsonl(run / "answers.jsonl")
    assert len(answers) == 4
    assert all(record["status"] == "ok" for record in answers)

    verdicts = _jsonl(run / "judgments" / "judge-m" / "verdicts.jsonl")
    assert len(verdicts) == 4 * 3  # three samples per item by default
    assert all(record["status"] == "ok" for record in verdicts)
    assert (run / "judgments" / "judge-m" / "judge.json").is_file()

    summary = json.loads((run / "summary.json").read_text(encoding="utf-8"))
    # Judge scores: 0.9, 0.6, 0.1, 0.9 for the four items, all three samples equal.
    assert summary["judged_items"] == 4
    assert summary["incomplete"] is False
    assert summary["score"] == pytest.approx(0.625)
    assert summary["failure_rate"] == pytest.approx(0.25)  # only the 0.1 item is below 0.3
    assert summary["by_tag"]["coding"]["score"] == pytest.approx(0.75)
    assert summary["by_tag"]["coding"]["item_count"] == 2
    assert summary["by_tag"]["history"]["score"] == pytest.approx(0.35)
    assert summary["by_tag"]["history"]["failure_rate"] == pytest.approx(0.5)

    assert (run / "report.md").is_file()
    html = (run / "report.html").read_text(encoding="utf-8")
    assert "<html" in html.lower()

    # 4 answer calls and 12 judge calls reached the endpoint.
    assert len(fake.requests) == 16
    out = capsys.readouterr().out
    assert "answer: 4 answered" in out
    assert "judge judge-m: 12 verdicts" in out
    assert f"Run directory: {run}" in out


def test_compare_two_runs_over_shared_items(tmp_path, fake, capsys):
    config, questions = write_project(tmp_path)
    common = ["--config", str(config), "--questions", str(questions)]
    assert main(["run", *common, "--model", "under"]) == 0
    assert main(["run", *common, "--model", "other", "--tag", "coding"]) == 0
    capsys.readouterr()

    runs = sorted((tmp_path / "runs").iterdir())
    full = next(r for r in runs if r.name.endswith("-under"))
    coding = next(r for r in runs if r.name.endswith("-other"))
    markdown = tmp_path / "compare.md"

    code = main(["compare", str(full), str(coding), "--markdown", str(markdown)])

    assert code == 0
    out = capsys.readouterr().out
    assert "Shared items: 2" in out
    # Both runs are restricted to items A and B: (0.9 + 0.6) / 2 for each.
    score_row = next(line for line in out.splitlines() if line.startswith("score"))
    assert score_row.split()[1:] == ["0.750", "0.750"]
    assert "By tag (shared items):" in out
    text = markdown.read_text(encoding="utf-8")
    assert "| score | 0.750 | 0.750 |" in text


def test_run_logs_time_left_and_saves_timings(tmp_path, fake, capsys):
    config, questions = write_project(tmp_path)
    args = ["--config", str(config), "--questions", str(questions), "--model", "under"]

    assert main(["run", *args]) == 0
    err = capsys.readouterr().err
    assert "answer [1/" in err and " left" in err
    assert "judge (speed not known yet)" in err  # first run: no judge speed yet
    timings = json.loads((config.parent / "timings.json").read_text(encoding="utf-8"))
    assert set(timings) == {"answer:under", "judge:judge-m"}

    shutil.rmtree(_only_run(tmp_path))  # run names have one-second resolution
    assert main(["run", *args]) == 0
    assert "speed not known yet" not in capsys.readouterr().err  # speeds from the first run
