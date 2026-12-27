import json
from dataclasses import replace
from pathlib import Path

import pytest
from helpers import BASE_URL, FakeEndpoint, chat_completion, error_body

from personal_llm_benchmark.answer import question_sha256
from personal_llm_benchmark.client import ChatClient, RetryPolicy
from personal_llm_benchmark.config import Judge, Model
from personal_llm_benchmark.judge import (
    JUDGE_SCHEMA,
    ChangedJudgeError,
    VerdictError,
    judge_input_sha256,
    judge_prompt_sha256,
    load_judge_prompt,
    load_judge_system_prompt,
    parse_verdict,
    run_judgments,
)
from personal_llm_benchmark.questions import Question
from personal_llm_benchmark.store import RunDir, append_jsonl, read_jsonl_latest, sha256_text

GOOD = '{"reasoning": "Matches the reference in substance.", "score": 0.8}'
JUDGE_MODEL = Model(
    name="judge-a", endpoint="fake", model="fake-judge-model", params={"temperature": 1.0}
)
JUDGE = Judge(model="judge-a", samples=2)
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


def make_run(
    tmp_path: Path, answers: dict[str, str | None], questions: list[Question] | None = None
) -> RunDir:
    """A run whose answers.jsonl holds an ok record per id (None means an error record).

    Each ok record answered the current text of its question in ``questions``
    (default: ``make_question(id)``).
    """
    by_id = {q.id: q for q in questions or []}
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
                    "question_sha256": question_sha256(by_id.get(qid) or make_question(qid)),
                    "finished_at": "x",
                },
            )
    return run


def verdicts(run: RunDir) -> dict:
    return read_jsonl_latest(run.judgments_path("judge-a"), ("id", "sample"))


async def judge_run(
    run,
    client,
    *,
    questions=None,
    samples=None,
    judge=JUDGE,
    judge_model=JUDGE_MODEL,
    retry=FAST,
    parallelism=4,
):
    return await run_judgments(
        run=run,
        label="judge-a",
        questions=questions or [make_question(Q1), make_question(Q2)],
        judge=judge,
        judge_model=judge_model,
        client=client,
        samples=samples,
        retry=retry,
        parallelism=parallelism,
    )


def has_schema(body: dict) -> bool:
    return body.get("response_format", {}).get("type") == "json_schema"


def has_system(body: dict) -> bool:
    return body["messages"][0]["role"] == "system"


# --- prompt and parsing -------------------------------------------------------


def test_prompt_ships_with_placeholders_and_hash():
    prompt = load_judge_prompt()
    for name in ("context", "question", "reference_answer", "judge_notes", "candidate_answer"):
        assert f"${name}" in prompt
    system = load_judge_system_prompt()
    assert "random gibberish" in system and "frontier" in system
    assert "$" not in system  # not a template: no placeholders
    assert judge_prompt_sha256() == sha256_text(f"{system}\0{prompt}")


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
    assert [m["role"] for m in request["messages"]] == ["system", "user"]
    assert request["messages"][0]["content"] == load_judge_system_prompt()
    assert "Made-up candidate." in request["messages"][-1]["content"]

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
        {
            "id": Q1,
            "status": "ok",
            "answer": "New candidate.",
            "question_sha256": question_sha256(questions[0]),
        },
    )
    stats = await judge_run(run, client, questions=questions, samples=2)
    await client.aclose()

    assert (stats.ok, stats.skipped) == (2, 0)
    assert len(endpoint.requests) == 4
    assert "New candidate." in endpoint.requests[-1]["messages"][-1]["content"]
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


async def test_judge_json_is_written_once_but_tracks_the_latest_samples(tmp_path):
    endpoint = FakeEndpoint(handler=lambda body, i: (200, chat_completion(GOOD)))
    client = make_client(endpoint)
    run = make_run(tmp_path, {Q1: "Candidate."})
    config_path = run.judgments_path("judge-a").parent / "judge.json"

    await judge_run(run, client, questions=[make_question(Q1)], samples=1)
    first_text = config_path.read_text(encoding="utf-8")
    await judge_run(run, client, questions=[make_question(Q1)], samples=2)
    await client.aclose()

    snapshot = json.loads(config_path.read_text(encoding="utf-8"))
    assert {**snapshot, "samples": 1} == json.loads(first_text)  # only samples changed
    assert snapshot["samples"] == 2
    assert snapshot["label"] == "judge-a"
    assert snapshot["prompt_sha256"] == judge_prompt_sha256()
    assert snapshot["model"]["model"] == "fake-judge-model"
    assert "base_url" not in first_text and "api_key" not in first_text


async def test_judging_with_other_params_than_judge_json_records_is_refused(tmp_path):
    endpoint = FakeEndpoint(handler=lambda body, i: (200, chat_completion(GOOD)))
    client = make_client(endpoint)
    run = make_run(tmp_path, {Q1: "Candidate."})
    await judge_run(run, client, questions=[make_question(Q1)], samples=1)
    calls = len(endpoint.requests)

    with pytest.raises(ChangedJudgeError, match=r"params .*1\.0.* are now .*0\.3"):
        await judge_run(
            run,
            client,
            questions=[make_question(Q1)],
            samples=2,
            judge_model=replace(JUDGE_MODEL, params={"temperature": 0.3}),
        )
    await client.aclose()

    assert len(endpoint.requests) == calls
    snapshot = json.loads((run.judgments_path("judge-a").parent / "judge.json").read_text())
    assert snapshot["samples"] == 1 and snapshot["params"] == {"temperature": 1.0}


async def test_judging_with_another_api_model_than_judge_json_records_is_refused(tmp_path):
    endpoint = FakeEndpoint(handler=lambda body, i: (200, chat_completion(GOOD)))
    client = make_client(endpoint)
    run = make_run(tmp_path, {Q1: "Candidate."})
    await judge_run(run, client, questions=[make_question(Q1)], samples=1)

    other = Model(name="judge-a", endpoint=JUDGE_MODEL.endpoint, model="other-judge-model")
    with pytest.raises(ChangedJudgeError, match="other-judge-model"):
        await run_judgments(
            run=run,
            label="judge-a",
            questions=[make_question(Q1)],
            judge=JUDGE,
            judge_model=other,
            client=client,
            retry=FAST,
        )
    await client.aclose()


async def test_error_messages_contain_no_personal_text(tmp_path):
    secret_q = "SECRET-QUESTION-TEXT"
    secret_a = "SECRET-CANDIDATE-TEXT"
    secret_r = "SECRET-REASONING-TEXT"

    # A reply that is never valid: the error must not echo it.
    endpoint = FakeEndpoint(
        handler=lambda body, i: (200, chat_completion(f"{secret_r} not a verdict"))
    )
    client = make_client(endpoint)
    questions = [make_question(Q1, question=secret_q, judge_notes=secret_r)]
    run = make_run(tmp_path, {Q1: f"{secret_a} body"}, questions)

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
    run = make_run(tmp_path / "second", {Q1: f"{secret_a} body"}, questions)
    await judge_run(run, client, questions=questions, samples=1)
    await client.aclose()
    message = verdicts(run)[(Q1, 0)]["error"]
    assert secret_q not in message and secret_a not in message


# --- stale verdicts, changed questions, non-schema 400s -------------------------


async def test_verdicts_record_judge_input_and_go_stale_when_the_reference_changes(tmp_path):
    endpoint = FakeEndpoint(handler=lambda body, i: (200, chat_completion(GOOD)))
    client = make_client(endpoint)
    run = make_run(tmp_path, {Q1: "Candidate."})
    original = make_question(Q1)

    await judge_run(run, client, questions=[original], samples=1)
    record = verdicts(run)[(Q1, 0)]
    assert record["judge_input_sha256"] == judge_input_sha256(original, "Candidate.")
    sent = endpoint.requests[0]["messages"]
    system, user = sent[0]["content"], sent[1]["content"]
    assert record["judge_input_sha256"] == sha256_text(f"{system}\0{user}")

    # Same question text (so the answer stays current), but a corrected reference.
    corrected = make_question(Q1, answer="Corrected made-up reference.")
    stats = await judge_run(run, client, questions=[corrected], samples=1)
    await client.aclose()

    assert (stats.ok, stats.skipped) == (1, 0)
    assert len(endpoint.requests) == 2
    assert "Corrected made-up reference." in endpoint.requests[-1]["messages"][-1]["content"]


async def test_verdicts_without_judge_input_hash_are_kept(tmp_path):
    endpoint = FakeEndpoint(handler=lambda body, i: (200, chat_completion(GOOD)))
    client = make_client(endpoint)
    run = make_run(tmp_path, {Q1: "Candidate."})
    # A verdict from before judge_input_sha256 was recorded.
    append_jsonl(
        run.judgments_path("judge-a"),
        {
            "id": Q1,
            "sample": 0,
            "answer_sha256": sha256_text("Candidate."),
            "status": "ok",
            "score": 0.5,
            "reasoning": "r",
        },
    )
    stats = await judge_run(run, client, questions=[make_question(Q1)], samples=1)
    await client.aclose()

    assert (stats.ok, stats.skipped) == (0, 1)
    assert endpoint.requests == []


async def test_truncated_answers_are_not_judged(tmp_path):
    endpoint = FakeEndpoint(handler=lambda body, i: (200, chat_completion(GOOD)))
    client = make_client(endpoint)
    run = make_run(tmp_path, {Q1: "Candidate one.", Q2: "Candidate two."})
    record = read_jsonl_latest(run.answers_path, "id")[Q1]
    append_jsonl(run.answers_path, {**record, "truncated": True})

    stats = await judge_run(run, client, samples=1)
    await client.aclose()

    assert (stats.ok, stats.skipped, stats.errors) == (1, 0, 0)
    assert len(endpoint.requests) == 1
    assert set(verdicts(run)) == {(Q2, 0)}


async def test_log_says_why_an_answer_is_not_judged(tmp_path, caplog):
    client = make_client(FakeEndpoint(script=[]))
    run = make_run(tmp_path, {Q1: "Candidate one.", Q2: "Candidate two."})
    records = read_jsonl_latest(run.answers_path, "id")
    append_jsonl(run.answers_path, {**records[Q1], "truncated": True})
    append_jsonl(run.answers_path, {**records[Q2], "truncated": True, "looped": True})

    with caplog.at_level("INFO", logger="personal_llm_benchmark"):
        await judge_run(run, client)
    await client.aclose()

    assert f"judge {Q1}: not judged, cut off at max_tokens" in caplog.text
    assert f"judge {Q2}: not judged, stopped in a loop" in caplog.text


async def test_answers_to_an_older_question_text_are_not_judged(tmp_path):
    endpoint = FakeEndpoint(handler=lambda body, i: (200, chat_completion(GOOD)))
    client = make_client(endpoint)
    run = make_run(tmp_path, {Q1: "Candidate one.", Q2: "Candidate two."})
    edited = make_question(Q1, question="Edited made-up question?")

    stats = await judge_run(run, client, questions=[edited, make_question(Q2)], samples=1)
    await client.aclose()

    assert (stats.ok, stats.changed) == (1, 1)
    assert len(endpoint.requests) == 1
    assert "Candidate two." in endpoint.requests[0]["messages"][-1]["content"]
    assert (Q1, 0) not in verdicts(run)


async def test_400_that_is_not_about_the_schema_keeps_the_schema_on(tmp_path):
    def handler(body, index):
        if "Candidate one." in body["messages"][-1]["content"]:
            return 400, error_body("context length exceeded")
        return 200, chat_completion(GOOD)

    endpoint = FakeEndpoint(handler=handler)
    client = make_client(endpoint)
    run = make_run(tmp_path, {Q1: "Candidate one.", Q2: "Candidate two."})

    stats = await judge_run(run, client, samples=1)
    await client.aclose()

    assert (stats.ok, stats.errors) == (1, 1)
    assert (stats.json_schema_fallback, stats.system_message_fallback) == (False, False)
    first_item = [b for b in endpoint.requests if "Candidate one." in b["messages"][-1]["content"]]
    # Tried in every form (schema on/off, system message on/off); all refused.
    assert [(has_schema(b), has_system(b)) for b in first_item] == [
        (True, True),
        (False, True),
        (True, False),
        (False, False),
    ]
    second_item = [b for b in endpoint.requests if "Candidate two." in b["messages"][-1]["content"]]
    assert [(has_schema(b), has_system(b)) for b in second_item] == [(True, True)]
    record = verdicts(run)[(Q1, 0)]
    assert record["status"] == "error"
    assert "400" in record["error"] or "context length" in record["error"]


async def test_plain_reply_that_is_no_verdict_still_switches_the_schema_off(tmp_path):
    def handler(body, index):
        if has_schema(body):
            return 400, error_body("response_format not supported")
        return 200, chat_completion("no json here")

    endpoint = FakeEndpoint(handler=handler)
    client = make_client(endpoint)
    run = make_run(tmp_path, {Q1: "Candidate one.", Q2: "Candidate two."})

    stats = await judge_run(run, client, samples=1)
    await client.aclose()

    assert stats.errors == 2 and stats.json_schema_fallback is True
    # The endpoint refused the schema once; it is not sent again.
    assert sum(has_schema(body) for body in endpoint.requests) == 1
    record = verdicts(run)[(Q1, 0)]
    assert record["status"] == "error"
    assert "response_format" not in record["error"]  # the real cause: no valid verdict


async def test_logs_progress_and_shows_reasoning_only_at_debug(tmp_path, caplog):
    endpoint = FakeEndpoint(handler=lambda body, i: (200, chat_completion(GOOD)))
    client = make_client(endpoint)
    run = make_run(tmp_path, {Q1: "Made-up candidate.", Q2: None})

    with caplog.at_level("INFO", logger="personal_llm_benchmark"):
        await judge_run(run, client, samples=2)
    assert "judge [1/2]" in caplog.text and "judge [2/2]" in caplog.text
    assert "score 0.80" in caplog.text
    assert "Matches the reference" not in caplog.text

    caplog.clear()
    with caplog.at_level("DEBUG", logger="personal_llm_benchmark"):
        await judge_run(run, client, samples=3)  # only the new sample is judged
    await client.aclose()
    assert "judge [1/1]" in caplog.text
    assert "Matches the reference in substance." in caplog.text


@pytest.mark.parametrize("parallelism", [1, 2])
async def test_parallelism_limits_samples_in_flight(tmp_path, parallelism):
    endpoint = FakeEndpoint(handler=lambda body, i: (200, chat_completion(GOOD)), delay_s=0.01)
    client = make_client(endpoint)  # endpoint concurrency 4
    run = make_run(tmp_path, {Q1: "Made-up candidate.", Q2: "Another made-up candidate."})

    stats = await judge_run(run, client, samples=3, parallelism=parallelism)
    await client.aclose()

    assert stats.ok == 6
    assert endpoint.max_in_flight == parallelism


async def test_scale_moves_into_the_user_message_when_the_system_role_is_refused(tmp_path):
    def handler(body, index):
        if has_system(body):
            return 400, error_body("system role not supported")
        return 200, chat_completion(GOOD)

    endpoint = FakeEndpoint(handler=handler)
    client = make_client(endpoint)
    questions = [make_question(Q1), make_question(Q2)]
    run = make_run(tmp_path, {Q1: "Candidate one.", Q2: "Candidate two."}, questions)

    stats = await judge_run(run, client, questions=questions, samples=2, parallelism=1)
    await client.aclose()

    assert (stats.ok, stats.errors) == (4, 0)
    assert (stats.json_schema_fallback, stats.system_message_fallback) == (False, True)
    # Refused with and without the schema, then taken with the schema and no system
    # message; that form is kept for the rest of the run.
    forms = [(has_schema(b), has_system(b)) for b in endpoint.requests]
    assert forms == [(True, True), (False, True)] + [(True, False)] * 4
    user = endpoint.requests[-1]["messages"][0]
    assert user["role"] == "user"
    assert user["content"].startswith(load_judge_system_prompt().rstrip() + "\n\n")
    # The verdict hash does not depend on how the scale was sent.
    record = verdicts(run)[(Q1, 0)]
    assert record["judge_input_sha256"] == judge_input_sha256(questions[0], "Candidate one.")


async def test_schema_and_system_message_both_dropped_when_both_are_refused(tmp_path):
    def handler(body, index):
        if has_system(body) or has_schema(body):
            return 400, error_body("not supported")
        return 200, chat_completion(GOOD)

    endpoint = FakeEndpoint(handler=handler)
    client = make_client(endpoint)
    run = make_run(tmp_path, {Q1: "Candidate one."})

    stats = await judge_run(run, client, questions=[make_question(Q1)], samples=1)
    await client.aclose()

    assert (stats.ok, stats.json_schema_fallback, stats.system_message_fallback) == (
        1,
        True,
        True,
    )
