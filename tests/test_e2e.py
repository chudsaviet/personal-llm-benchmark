import csv
import json

import pytest
from helpers import (
    ITEM_IDS,
    JUDGE_API_MODEL,
    FakeEndpoint,
    chat_completion,
    llama_models,
    project_handler,
    write_project,
)

from personal_llm_benchmark import cli
from personal_llm_benchmark.cli import main
from personal_llm_benchmark.client import ChatClient, RetryPolicy
from personal_llm_benchmark.loops import WINDOW_CHARS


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
    assert run.name.endswith("_under")

    manifest = json.loads((run / "run.json").read_text(encoding="utf-8"))
    assert manifest["model"] == "under"
    assert manifest["program_version"] == "0.1.0"
    assert len(manifest["item_ids"]) == 4
    assert manifest["question_files"] and all(
        len(digest) == 64 for digest in manifest["question_files"].values()
    )
    # The snapshot names the key variable only; it never holds a key value.
    assert manifest["config"]["endpoints"]["fake"] == {
        "kind": "openai",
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


def _items_csv(run):
    with (run / "items.csv").open(encoding="utf-8", newline="") as file:
        return {row["id"]: row for row in csv.DictReader(file)}


def test_looping_answer_is_not_judged_until_it_is_answered_again(tmp_path, monkeypatch, fake):
    def loop_on_alpha(body, index):
        if body["messages"][-1]["content"] == "Q alpha?":
            text = "Wait, let me check. " * (WINDOW_CHARS // 10)
            return 200, chat_completion("", reasoning_content=text)
        return project_handler(body, index)

    monkeypatch.setattr(fake, "_handler", loop_on_alpha)
    config, questions = write_project(tmp_path)
    common = ["--config", str(config), "--questions", str(questions)]
    alpha = ITEM_IDS[0]

    assert main(["run", *common, "--model", "under"]) == 0

    run = _only_run(tmp_path)
    verdicts_path = run / "judgments" / "judge-m" / "verdicts.jsonl"
    judge_calls = [body for body in fake.requests if body["model"] == JUDGE_API_MODEL]
    assert len(judge_calls) == 3 * 3  # none for the looping answer
    assert not any(body.get("stream") for body in judge_calls)
    assert alpha not in {record["id"] for record in _jsonl(verdicts_path)}
    items = _items_csv(run)
    assert (items[alpha]["score"], items[alpha]["looped"]) == ("0.01", "true")
    assert [items[other]["looped"] for other in ITEM_IDS[1:]] == ["false"] * 3
    summary = json.loads((run / "summary.json").read_text(encoding="utf-8"))
    assert summary["judged_items"] == 4
    assert summary["score"] == pytest.approx((0.01 + 0.6 + 0.1 + 0.9) / 4)

    # Asked again, the question gets a whole answer, which is judged like any other.
    monkeypatch.setattr(fake, "_handler", project_handler)
    asked = len(fake.requests)
    existing = [*common, "--run", str(run)]
    assert main(["answer", *existing, "--reanswer-truncated"]) == 0
    assert len(fake.requests) == asked + 1
    assert main(["judge", *existing]) == 0
    assert len(fake.requests) == asked + 1 + 3
    assert main(["report", *existing]) == 0
    row = _items_csv(run)[alpha]
    assert (row["score"], row["truncated"], row["looped"]) == ("0.9", "false", "false")


def test_compare_two_runs_over_shared_items(tmp_path, fake, capsys):
    config, questions = write_project(tmp_path)
    common = ["--config", str(config), "--questions", str(questions)]
    assert main(["run", *common, "--model", "under"]) == 0
    assert main(["run", *common, "--model", "other", "--tag", "coding"]) == 0
    capsys.readouterr()

    runs = sorted((tmp_path / "runs").iterdir())
    full = next(r for r in runs if r.name.endswith("_under"))
    coding = next(r for r in runs if r.name.endswith("_other"))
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


def test_run_prints_score_and_running_average_after_each_question(tmp_path, fake, capsys):
    config, questions = write_project(tmp_path)
    args = ["--config", str(config), "--questions", str(questions), "--model", "under"]

    assert main(["run", *args]) == 0
    out = capsys.readouterr().out
    lines = [line for line in out.splitlines() if line.startswith("[")]
    assert [line.split()[0] for line in lines] == ["[1/4]", "[2/4]", "[3/4]", "[4/4]"]
    assert all("score " in line and "average " in line and "std dev " in line for line in lines)
    assert "(1 judged) [judge-m] | " in lines[0]
    assert "(4 judged) [judge-m] | " in lines[-1]
    assert all(line.endswith("left") or "not known yet" in line for line in lines)
    timings = json.loads((config.parent / "timings.json").read_text(encoding="utf-8"))
    assert set(timings) == {"answer:under", "judge:judge-m"}


def test_run_last_running_average_matches_report(tmp_path, fake, capsys):
    config, questions = write_project(tmp_path)
    args = ["--config", str(config), "--questions", str(questions), "--model", "under"]

    assert main(["run", *args]) == 0
    out = capsys.readouterr().out
    last = [line for line in out.splitlines() if line.startswith("[4/4]")][0]
    run = _only_run(tmp_path)
    summary = json.loads((run / "summary.json").read_text(encoding="utf-8"))
    assert f"average {summary['score']:.3f}" in last
    assert f"std dev {summary['score_stdev']:.3f}" in last


def test_run_passes_question_position_to_answer_and_judge_logs(tmp_path, fake, capsys):
    config, questions = write_project(tmp_path)
    args = ["--config", str(config), "--questions", str(questions), "--model", "under"]

    assert main(["run", *args]) == 0
    text = capsys.readouterr().err
    assert "answer [3/4]" in text and "judge [3/4]" in text
    assert "Asking" not in text
    assert "answer [1/1]" not in text and "judge [1/1]" not in text


def test_run_is_named_after_the_llama_cpp_model_and_quantization(tmp_path, fake, capsys):
    fake.models = (200, llama_models("/srv/models/qwen-27b-Q5_K_M.gguf"))
    config, questions = write_project(tmp_path)

    code = main(["run", "--config", str(config), "--questions", str(questions), "--model", "under"])

    assert code == 0
    run = _only_run(tmp_path)
    assert run.name.endswith("_qwen-27b_Q5_K_M")
    assert fake.model_listings == 1
    manifest = json.loads((run / "run.json").read_text(encoding="utf-8"))
    assert manifest["model"] == "under"
    assert manifest["served_model"] == {
        "id": "/srv/models/qwen-27b-Q5_K_M.gguf",
        "name": "qwen-27b",
        "quantization": "Q5_K_M",
        "ftype": "Q5_K - Medium",
    }
    assert "Model: qwen-27b Q5_K_M (under)" in capsys.readouterr().out
    assert "- Model: qwen-27b Q5_K_M (under)" in (run / "report.md").read_text(encoding="utf-8")
    items = (run / "items.csv").read_text(encoding="utf-8").splitlines()
    assert items[0].startswith("run,model,served_model,quantization,")
    assert f"{run.name},under,qwen-27b,Q5_K_M," in items[1]


def test_run_falls_back_to_the_config_name_with_a_warning(tmp_path, fake, capsys):
    config, questions = write_project(tmp_path)

    code = main(["run", "--config", str(config), "--questions", str(questions), "--model", "under"])

    assert code == 0
    run = _only_run(tmp_path)
    assert run.name.endswith("_under")
    assert json.loads((run / "run.json").read_text(encoding="utf-8"))["served_model"] is None
    assert "WARNING: served model of under unknown" in capsys.readouterr().err


def test_answer_on_a_run_refuses_when_the_server_now_serves_another_model(tmp_path, fake, capsys):
    fake.models = (200, llama_models("/srv/models/qwen-27b-Q5_K_M.gguf"))
    config, questions = write_project(tmp_path)
    common = ["--config", str(config), "--questions", str(questions)]
    assert main(["answer", *common, "--model", "under", "--limit", "1"]) == 0
    run = _only_run(tmp_path)
    answered = len(fake.requests)
    capsys.readouterr()

    fake.models = (200, llama_models("/srv/models/qwen-27b-Q8_0.gguf", "Q8_0"))
    assert main(["answer", *common, "--run", str(run)]) == 2

    err = capsys.readouterr().err
    assert "the run was started with qwen-27b Q5_K_M, but under now serves qwen-27b Q8_0" in err
    assert len(fake.requests) == answered  # nothing was asked


def test_answer_on_a_run_accepts_the_same_model_from_another_path(tmp_path, fake):
    fake.models = (200, llama_models("/srv/models/qwen-27b-Q5_K_M.gguf"))
    config, questions = write_project(tmp_path)
    common = ["--config", str(config), "--questions", str(questions)]
    assert main(["answer", *common, "--model", "under", "--limit", "1"]) == 0
    run = _only_run(tmp_path)

    fake.models = (200, llama_models("/new/place/qwen-27b-Q5_K_M.gguf"))
    assert main(["answer", *common, "--run", str(run)]) == 0


def test_answer_speed_is_saved_under_the_served_model(tmp_path, fake):
    fake.models = (200, llama_models("/srv/models/qwen-27b-Q5_K_M.gguf"))
    config, questions = write_project(tmp_path)
    (tmp_path / "timings.json").write_text(json.dumps({"answer:under": 999.0}), encoding="utf-8")

    args = ["--config", str(config), "--questions", str(questions), "--model", "under"]
    assert main(["run", *args]) == 0

    timings = json.loads((tmp_path / "timings.json").read_text(encoding="utf-8"))
    assert "answer:under@qwen-27b_Q5_K_M" in timings
    assert timings["answer:under"] == 999.0  # another model's speed, left alone


def test_answer_on_a_run_with_the_same_served_model_does_not_warn(tmp_path, fake, capsys):
    fake.models = (200, llama_models("/srv/models/qwen-27b-Q5_K_M.gguf"))
    config, questions = write_project(tmp_path)
    common = ["--config", str(config), "--questions", str(questions)]
    assert main(["answer", *common, "--model", "under", "--limit", "1"]) == 0
    run = _only_run(tmp_path)
    capsys.readouterr()

    assert main(["answer", *common, "--run", str(run)]) == 0

    assert "WARNING" not in capsys.readouterr().err
    assert fake.model_listings == 2


def test_judge_refuses_a_run_judged_at_another_temperature(tmp_path, fake, capsys):
    config, questions = write_project(tmp_path)
    common = ["--config", str(config), "--questions", str(questions)]
    assert main(["run", *common, "--model", "under"]) == 0
    run = _only_run(tmp_path)
    calls = len(fake.requests)
    config.write_text(
        config.read_text(encoding="utf-8").replace(
            f"    model: {JUDGE_API_MODEL}\n",
            f"    model: {JUDGE_API_MODEL}\n    params: {{temperature: 1.0}}\n",
        ),
        encoding="utf-8",
    )
    capsys.readouterr()

    assert main(["judge", *common, "--run", str(run)]) == 1

    err = capsys.readouterr().err
    assert "judge-m: the run was judged with other settings" in err
    assert "{} are now {'temperature': 1.0}" in err
    assert len(fake.requests) == calls
