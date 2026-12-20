import json
from pathlib import Path

import pytest
from helpers import BASE_URL, FakeEndpoint, chat_completion, error_body

from personal_llm_benchmark.client import ChatClient, RetryPolicy
from personal_llm_benchmark.config import Judge, Model
from personal_llm_benchmark.judge import (
    JUDGE_SCHEMA,
    VerdictError,
    judge_prompt_sha256,
    load_judge_prompt,
    parse_verdict,
    run_judgments,
)
from personal_llm_benchmark.questions import Question
from personal_llm_benchmark.store import RunDir, append_jsonl, read_jsonl_latest, sha256_text

GOOD = '{"reasoning": "Matches the reference in substance.", "score": 0.8}'
JUDGE_MODEL = Model(name="judge-a", endpoint="fake", model="fake-judge-model")
JUDGE = Judge(model="judge-a", samples=2, params={"temperature": 1.0})
FAST = RetryPolicy(attempts=3, initial_delay_s=0, max_delay_s=0)
Q1 = "11111111-1111-4111-8111-111111111111"
Q2 = "22222222-2222-4222-8222-222222222222"


def make_question(qid: str, **extra) -> Question:
    fields = {
        "source": "made-up-app",
        "file": Path("made-up-app.yaml"),
        "id": qid,
        "name": f"Made-up item {qid[:4]}",
        "question": f"Made-up question {qid[:4]}?",
        "answer": f"Made-up reference {qid[:4]}.",
    }
    fields.update(extra)
    return Question(**fields)


def make_client(endpoint: FakeEndpoint, retry: RetryPolicy = FAST) -> ChatClient:
    async def no_sleep(delay: float) -> None:
        return None

    return ChatClient(
        base_url=BASE_URL,
        api_key=None,
        concurrency=4,
        retry=retry,
        timeout_s=5.0,
        http_client=endpoint.http_client(),
        sleep=no_sleep,
    )


def make_run(tmp_path: Path, answers: dict[str, str | None]) -> RunDir:
    """A run whose answers.jsonl holds an ok record per id (None means an error record)."""
    run = RunDir.create(tmp_path / "runs", "run", {"schema_version": 1})
    for qid, text in answers.items():
        if text is None:
            append_jsonl(
                run.answers_path,
                {"id": qid, "status": "error", "error": "made-up error", "finished_at": "x"},
            )
        else:
            append_jsonl(
                run.answers_path,
                {
                    "id": qid,
                    "status": "ok",
                    "answer": text,
                    "question_sha256": "0" * 64,
                    "finished_at": "x",
                },
            )
    return run


def verdicts(run: RunDir) -> dict:
    return read_jsonl_latest(run.judgments_path("judge-a"), ("id", "sample"))


async def judge_run(run, client, *, questions=None, samples=None, judge=JUDGE, retry=FAST):
    return await run_judgments(
        run=run,
        label="judge-a",
        questions=questions or [make_question(Q1), make_question(Q2)],
        judge=judge,
        judge_model=JUDGE_MODEL,
        client=client,
        samples=samples,
        retry=retry,
    )


def has_schema(body: dict) -> bool:
    return body.get("response_format", {}).get("type") == "json_schema"


# --- prompt and parsing -------------------------------------------------------


def test_prompt_ships_with_placeholders_and_hash():
    prompt = load_judge_prompt()
    for name in ("context", "question", "reference_answer", "judge_notes", "candidate_answer"):
        assert f"${name}" in prompt
    assert judge_prompt_sha256() == sha256_text(prompt)


def test_schema_is_strict_object():
    assert JUDGE_SCHEMA["additionalProperties"] is False
    assert set(JUDGE_SCHEMA["required"]) == {"reasoning", "score"}


def test_parse_verdict_takes_first_json_object_in_text():
    text = 'Here you go: {"reasoning": "ok", "score": 0.25} and some {trailing} text'
    assert parse_verdict(text) == (0.25, "ok")


def test_parse_verdict_skips_broken_braces_before_the_object():
    assert parse_verdict('{not json} {"reasoning": "r", "score": 0.5}') == (0.5, "r")


@pytest.mark.parametrize(
    "text",
    [
        '{"reasoning": "r", "score": 0}',
        '{"reasoning": "r", "score": 1}',
        '{"reasoning": "r", "score": 1.0}',
        '{"reasoning": "r", "score": -0.1}',
        '{"reasoning": "r", "score": NaN}',
        '{"reasoning": "r", "score": Infinity}',
        '{"reasoning": "r", "score": "0.5"}',
        '{"reasoning": "r", "score": true}',
        '{"reasoning": "r", "score": false}',
        '{"reasoning": 3, "score": 0.5}',
        '{"score": 0.5}',
        '{"reasoning": "r"}',
        "no json here at all",
        "",
    ],
)
def test_parse_verdict_rejects_invalid_output(text):
    with pytest.raises(VerdictError):
        parse_verdict(text)


# --- request paths -----------------------------------------------------------


async def test_schema_path_success(tmp_path):
    endpoint = FakeEndpoint(handler=lambda body, i: (200, chat_completion(GOOD)))
    client = make_client(endpoint)
    run = make_run(tmp_path, {Q1: "Made-up candidate.", Q2: None})

    stats = await judge_run(run, client, samples=1)
    await client.aclose()

    assert (stats.ok, stats.skipped, stats.errors, stats.json_schema_fallback) == (1, 0, 0, False)
    assert len(endpoint.requests) == 1
    request = endpoint.requests[0]
    assert request["model"] == "fake-judge-model"
    assert request["temperature"] == 1.0
    assert request["response_format"]["type"] == "json_schema"
    assert request["response_format"]["json_schema"]["strict"] is True
    assert request["response_format"]["json_schema"]["schema"] == JUDGE_SCHEMA
    assert len(request["messages"]) == 1 and request["messages"][0]["role"] == "user"
    assert "Made-up candidate." in request["messages"][0]["content"]

    record = verdicts(run)[(Q1, 0)]
    assert record["status"] == "ok"
    assert record["score"] == 0.8
    assert record["reasoning"] == "Matches the reference in substance."
    assert record["answer_sha256"] == sha256_text("Made-up candidate.")
    assert record["usage"]["prompt_tokens"] == 11
    assert (Q2, 0) not in verdicts(run)  # the item without an ok answer is not judged


async def test_plain_text_fallback_after_400_on_json_schema(tmp_path):
    def handler(body, index):
        if has_schema(body):
            return 400, error_body("response_format not supported")
        return 200, chat_completion(f"Sure, here it is:\n{GOOD}")

    endpoint = FakeEndpoint(handler=handler)
    client = make_client(endpoint)
    run = make_run(tmp_path, {Q1: "Candidate one.", Q2: "Candidate two."})

    stats = await judge_run(run, client, samples=1)
    await client.aclose()

    assert stats.ok == 2 and stats.errors == 0
    assert stats.json_schema_fallback is True
    # One refused schema request, then plain requests for the rest of the run.
    assert sum(has_schema(body) for body in endpoint.requests) == 1
    assert all(not has_schema(body) for body in endpoint.requests[1:])
    assert verdicts(run)[(Q1, 0)]["score"] == 0.8


async def test_invalid_json_is_retried_then_succeeds(tmp_path):
    endpoint = FakeEndpoint(
        script=[
            (200, chat_completion("this is not json")),
            (200, chat_completion('{"reasoning": "r", "score": 1}')),
            (200, chat_completion(GOOD)),
        ]
    )
    client = make_client(endpoint, RetryPolicy(attempts=3, initial_delay_s=0, max_delay_s=0))
    run = make_run(tmp_path, {Q1: "Candidate."})

    stats = await judge_run(run, client, questions=[make_question(Q1)], samples=1)
    await client.aclose()

    assert (stats.ok, stats.errors) == (1, 0)
    assert len(endpoint.requests) == 3
    assert verdicts(run)[(Q1, 0)]["score"] == 0.8


@pytest.mark.parametrize(
    "reply",
    [
        '{"reasoning": "r", "score": 0}',
        '{"reasoning": "r", "score": 1}',
        '{"reasoning": "r", "score": NaN}',
        '{"reasoning": "r", "score": "0.5"}',
        '{"reasoning": "r", "score": true}',
    ],
)
async def test_out_of_range_scores_are_rejected(tmp_path, reply):
    endpoint = FakeEndpoint(handler=lambda body, i: (200, chat_completion(reply)))
    client = make_client(endpoint)
    run = make_run(tmp_path, {Q1: "Candidate."})

    stats = await judge_run(
        run,
        client,
        questions=[make_question(Q1)],
        samples=1,
        retry=RetryPolicy(attempts=2, initial_delay_s=0, max_delay_s=0),
    )
    await client.aclose()

    assert (stats.ok, stats.errors) == (0, 1)
    assert len(endpoint.requests) == 2  # both attempts used
    record = verdicts(run)[(Q1, 0)]
    assert record["status"] == "error"
    assert "score" not in record


# --- resume and samples -------------------------------------------------------


async def test_resume_skips_ok_samples_and_makes_no_requests(tmp_path):
    endpoint = FakeEndpoint(handler=lambda body, i: (200, chat_completion(GOOD)))
    client = make_client(endpoint)
    run = make_run(tmp_path, {Q1: "Candidate one.", Q2: "Candidate two."})

    first = await judge_run(run, client, samples=2)
    requests_after_first = len(endpoint.requests)
    second = await judge_run(run, client, samples=2)
    await client.aclose()

    assert (first.ok, first.skipped) == (4, 0)
    assert requests_after_first == 4
    assert (second.ok, second.skipped, second.errors) == (0, 4, 0)
    assert len(endpoint.requests) == requests_after_first


async def test_raising_samples_adds_only_missing_samples(tmp_path):
    endpoint = FakeEndpoint(handler=lambda body, i: (200, chat_completion(GOOD)))
    client = make_client(endpoint)
    run = make_run(tmp_path, {Q1: "Candidate one.", Q2: "Candidate two."})

    await judge_run(run, client, samples=1)
    assert len(endpoint.requests) == 2
    stats = await judge_run(run, client, samples=3)
    await client.aclose()

    assert (stats.ok, stats.skipped) == (4, 2)
    assert len(endpoint.requests) == 6
    assert sorted(verdicts(run)) == [(Q1, 0), (Q1, 1), (Q1, 2), (Q2, 0), (Q2, 1), (Q2, 2)]


async def test_ok_verdicts_for_a_replaced_answer_are_judged_again(tmp_path):
    endpoint = FakeEndpoint(handler=lambda body, i: (200, chat_completion(GOOD)))
    client = make_client(endpoint)
    run = make_run(tmp_path, {Q1: "Old candidate."})
    questions = [make_question(Q1)]

    await judge_run(run, client, questions=questions, samples=2)
    assert len(endpoint.requests) == 2
    # The item is answered again (for example with --reanswer-changed).
    append_jsonl(
        run.answers_path,
        {"id": Q1, "status": "ok", "answer": "New candidate.", "question_sha256": "1" * 64},
    )
    stats = await judge_run(run, client, questions=questions, samples=2)
    await client.aclose()

    assert (stats.ok, stats.skipped) == (2, 0)
    assert len(endpoint.requests) == 4
    assert "New candidate." in endpoint.requests[-1]["messages"][0]["content"]
    new_sha = sha256_text("New candidate.")
    assert {v["answer_sha256"] for v in verdicts(run).values()} == {new_sha}


async def test_errors_are_recorded_not_ok_and_retried_on_resume(tmp_path):
    failing = FakeEndpoint(handler=lambda body, i: (401, error_body("bad key")))
    client = make_client(failing)
    run = make_run(tmp_path, {Q1: "Candidate."})

    stats = await judge_run(run, client, questions=[make_question(Q1)], samples=1)
    await client.aclose()

    assert (stats.ok, stats.errors) == (0, 1)
    record = verdicts(run)[(Q1, 0)]
    assert record["status"] == "error"
    assert record["error"]
    assert record["answer_sha256"] == sha256_text("Candidate.")

    working = FakeEndpoint(handler=lambda body, i: (200, chat_completion(GOOD)))
    client = make_client(working)
    stats = await judge_run(run, client, questions=[make_question(Q1)], samples=1)
    await client.aclose()

    assert (stats.ok, stats.skipped, stats.errors) == (1, 0, 0)
    assert verdicts(run)[(Q1, 0)]["status"] == "ok"


async def test_judge_json_is_written_once(tmp_path):
    endpoint = FakeEndpoint(handler=lambda body, i: (200, chat_completion(GOOD)))
    client = make_client(endpoint)
    run = make_run(tmp_path, {Q1: "Candidate."})
    config_path = run.judgments_path("judge-a").parent / "judge.json"

    await judge_run(run, client, questions=[make_question(Q1)], samples=1)
    first_text = config_path.read_text(encoding="utf-8")
    await judge_run(
        run,
        client,
        questions=[make_question(Q1)],
        samples=2,
        judge=Judge(model="judge-a", samples=5, params={"temperature": 0.3}),
    )
    await client.aclose()

    assert config_path.read_text(encoding="utf-8") == first_text
    snapshot = json.loads(first_text)
    assert snapshot["label"] == "judge-a"
    assert snapshot["prompt_sha256"] == judge_prompt_sha256()
    assert snapshot["model"]["model"] == "fake-judge-model"
    assert "base_url" not in first_text and "api_key" not in first_text


async def test_error_messages_contain_no_personal_text(tmp_path):
    secret_q = "SECRET-QUESTION-TEXT"
    secret_a = "SECRET-CANDIDATE-TEXT"
    secret_r = "SECRET-REASONING-TEXT"

    # A reply that is never valid: the error must not echo it.
    endpoint = FakeEndpoint(
        handler=lambda body, i: (200, chat_completion(f"{secret_r} not a verdict"))
    )
    client = make_client(endpoint)
    run = make_run(tmp_path, {Q1: f"{secret_a} body"})
    questions = [make_question(Q1, question=secret_q, judge_notes=secret_r)]

    stats = await judge_run(
        run,
        client,
        questions=questions,
        samples=1,
        retry=RetryPolicy(attempts=2, initial_delay_s=0, max_delay_s=0),
    )
    await client.aclose()
    assert stats.errors == 1
    assert all(
        secret not in verdicts(run)[(Q1, 0)]["error"] for secret in (secret_q, secret_a, secret_r)
    )

    # A refused request (not a schema problem): same check.
    endpoint = FakeEndpoint(handler=lambda body, i: (401, error_body(secret_q)))
    client = make_client(endpoint)
    run = make_run(tmp_path / "second", {Q1: f"{secret_a} body"})
    await judge_run(run, client, questions=questions, samples=1)
    await client.aclose()
    message = verdicts(run)[(Q1, 0)]["error"]
    assert secret_q not in message and secret_a not in message
