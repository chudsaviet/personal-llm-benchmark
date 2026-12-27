import json

import pytest
from helpers import FakeEndpoint, project_handler, questions_text, write_project

from personal_llm_benchmark import cli
from personal_llm_benchmark.cli import main
from personal_llm_benchmark.client import ChatClient, RetryPolicy


@pytest.fixture
def fake(monkeypatch):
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


def _args(config, questions, *extra):
    return ["--config", str(config), "--questions", str(questions), *extra]


def test_missing_config_exits_2(tmp_path, capsys):
    questions = tmp_path / "questions"
    questions.mkdir()

    code = main(["run", *_args(tmp_path / "missing.yaml", questions, "--model", "under")])

    assert code == 2
    assert "missing.yaml" in capsys.readouterr().err


def test_invalid_config_exits_2(tmp_path, capsys):
    config, questions = write_project(tmp_path)
    config.write_text(config.read_text(encoding="utf-8") + "surprise: 1\n", encoding="utf-8")

    code = main(["run", *_args(config, questions, "--model", "under")])

    assert code == 2
    assert "unknown key" in capsys.readouterr().err


@pytest.mark.parametrize("option", [["--model", "nope"], ["--judge", "nope"]])
def test_unknown_model_in_override_exits_2(tmp_path, option, capsys):
    config, questions = write_project(tmp_path)

    code = main(["run", *_args(config, questions, "--model", "under", *option)])

    assert code == 2
    assert "not defined in models" in capsys.readouterr().err


def test_run_without_model_exits_2_and_creates_nothing(tmp_path, capsys):
    config, questions = write_project(tmp_path)

    code = main(["run", *_args(config, questions)])

    assert code == 2
    assert "--model" in capsys.readouterr().err
    assert not (tmp_path / "runs").exists()


def test_config_snapshot_records_stop_loops(tmp_path):
    config, _questions = write_project(tmp_path)
    text = config.read_text(encoding="utf-8")
    config.write_text(
        text.replace("model: model-under\n", "model: model-under\n    stop_loops: false\n"),
        encoding="utf-8",
    )

    models = cli.config_snapshot(cli.load_config(config))["models"]

    assert models["under"]["stop_loops"] is False
    assert models["other"]["stop_loops"] is True


def test_unknown_tag_exits_2(tmp_path, capsys):
    config, questions = write_project(tmp_path)

    code = main(["run", *_args(config, questions, "--model", "under", "--tag", "nothing")])

    assert code == 2


def test_report_on_missing_run_exits_2(tmp_path, capsys):
    config, questions = write_project(tmp_path)

    code = main(["report", *_args(config, questions, "--run", str(tmp_path / "no-such-run"))])

    assert code == 2


def test_changed_question_exits_1_until_reanswered(tmp_path, fake, capsys):
    config, questions = write_project(tmp_path)
    assert main(["run", *_args(config, questions, "--model", "under")]) == 0
    run_dir = next((tmp_path / "runs").iterdir())
    answers_before = len(fake.requests)
    capsys.readouterr()

    (questions / "made-up.yaml").write_text(
        questions_text({0: "Q alpha? edited"}), encoding="utf-8"
    )

    code = main(["answer", *_args(config, questions, "--run", str(run_dir), "--model", "under")])

    assert code == 1
    assert "changed" in capsys.readouterr().err
    assert len(fake.requests) == answers_before  # nothing was sent to the model

    code = main(
        [
            "answer",
            *_args(config, questions, "--run", str(run_dir), "--model", "under"),
            "--reanswer-changed",
        ]
    )
    assert code == 0
    records = [json.loads(line) for line in (run_dir / "answers.jsonl").read_text().splitlines()]
    assert len(records) == 5  # four originals and the one re-answered item
    assert records[-1]["id"] == cli.load_questions(questions)[0].id


def test_judge_skips_answers_to_changed_questions_and_report_needs_all_samples(
    tmp_path, fake, capsys
):
    config, questions = write_project(tmp_path)
    assert main(["run", *_args(config, questions, "--model", "under")]) == 0
    run_dir = next((tmp_path / "runs").iterdir())
    requests_before = len(fake.requests)
    capsys.readouterr()

    (questions / "made-up.yaml").write_text(
        questions_text({0: "Q alpha? edited"}), encoding="utf-8"
    )
    assert main(["judge", *_args(config, questions, "--run", str(run_dir))]) == 0
    captured = capsys.readouterr()
    assert len(fake.requests) == requests_before  # nothing judged again
    assert "older question text" in captured.err

    assert main(["report", *_args(config, questions, "--run", str(run_dir))]) == 0
    assert "3 of 4 items judged" in capsys.readouterr().out

    # The run was judged with 3 samples; asking for 4 leaves every item short of one.
    # (Without --samples, report uses the count the run was judged with.)
    assert main(["report", *_args(config, questions, "--run", str(run_dir), "--samples", "4")]) == 0
    assert "0 of 4 items judged" in capsys.readouterr().out


def test_compare_refuses_run_without_summary(tmp_path, fake, capsys):
    config, questions = write_project(tmp_path)
    assert main(["answer", *_args(config, questions, "--model", "under")]) == 0
    run_dir = next((tmp_path / "runs").iterdir())
    capsys.readouterr()

    code = main(["compare", str(run_dir)])

    assert code == 1
    assert "no summary.json" in capsys.readouterr().err


def test_stages_run_separately_on_one_run_directory(tmp_path, fake, capsys):
    config, questions = write_project(tmp_path)
    assert main(["answer", *_args(config, questions, "--model", "under")]) == 0
    run_dir = next((tmp_path / "runs").iterdir())

    assert main(["judge", *_args(config, questions, "--run", str(run_dir))]) == 0
    assert main(["report", *_args(config, questions, "--run", str(run_dir))]) == 0

    assert (run_dir / "summary.json").is_file()
    assert "answer: 4 answered" in capsys.readouterr().out


def test_no_subcommand_prints_help(capsys):
    assert main([]) == 0
    assert "usage:" in capsys.readouterr().out


def test_stages_on_a_limited_run_cover_only_its_items(tmp_path, fake, capsys):
    config, questions = write_project(tmp_path)
    assert main(["answer", *_args(config, questions, "--model", "under", "--limit", "2")]) == 0
    run_dir = next((tmp_path / "runs").iterdir())

    assert main(["judge", *_args(config, questions, "--run", str(run_dir))]) == 0
    assert main(["report", *_args(config, questions, "--run", str(run_dir))]) == 0

    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    assert len(summary["items"]) == 2
    assert summary["incomplete"] is False


def test_answer_on_run_with_other_model_exits_2(tmp_path, fake, capsys):
    config, questions = write_project(tmp_path)
    assert main(["answer", *_args(config, questions, "--model", "under")]) == 0
    run_dir = next((tmp_path / "runs").iterdir())
    requests_before = len(fake.requests)
    capsys.readouterr()

    code = main(["answer", *_args(config, questions, "--run", str(run_dir), "--model", "judge-m")])

    assert code == 2
    assert "does not match" in capsys.readouterr().err
    assert len(fake.requests) == requests_before


def test_report_uses_the_sample_count_the_run_was_judged_with(tmp_path, fake, capsys):
    config, questions = write_project(tmp_path)  # the config asks for 3 samples
    assert main(["answer", *_args(config, questions, "--model", "under")]) == 0
    run_dir = next((tmp_path / "runs").iterdir())
    run_args = _args(config, questions, "--run", str(run_dir))
    assert main(["judge", *run_args, "--samples", "1"]) == 0
    capsys.readouterr()

    assert main(["report", *run_args]) == 0
    assert "all 4 items judged" in capsys.readouterr().out

    # An explicit --samples still wins.
    assert main(["report", *run_args, "--samples", "3"]) == 0
    assert "0 of 4 items judged" in capsys.readouterr().out


def test_make_client_picks_the_client_for_the_endpoint_kind():
    from personal_llm_benchmark.anthropic_client import AnthropicClient
    from personal_llm_benchmark.client import ChatClient
    from personal_llm_benchmark.config import Endpoint, Retry

    retry = Retry()
    openai_like = cli.make_client(Endpoint(name="a", base_url="http://x.test/v1"), retry)
    anthropic_like = cli.make_client(
        Endpoint(name="b", base_url=None, api_key_env=None, kind="anthropic"), retry
    )
    assert type(openai_like) is ChatClient
    assert type(anthropic_like) is AnthropicClient
