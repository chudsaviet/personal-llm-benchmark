import json
from dataclasses import replace
from datetime import datetime
from pathlib import Path

import pytest
from helpers import BASE_URL, FakeEndpoint, chat_completion, error_body

from personal_llm_benchmark.answer import (
    ChangedQuestionError,
    ask_order,
    build_user_text,
    question_sha256,
    run_answers,
)
from personal_llm_benchmark.client import ChatClient, RetryPolicy
from personal_llm_benchmark.config import Model
from personal_llm_benchmark.loops import CHECK_EVERY_CHARS, MIN_LOOP_CHARS
from personal_llm_benchmark.questions import Question
from personal_llm_benchmark.store import RunDir, append_jsonl, read_jsonl_latest

FAST = RetryPolicy(attempts=1, initial_delay_s=0, max_delay_s=0)
PARAMS = {"temperature": 0.0, "max_tokens": 64}
MODEL = Model(name="under-test", endpoint="fake", model="fake-model", params=PARAMS)


def make_question(qid: str, **overrides) -> Question:
    fields = {
        "source": "made-up-source",
        "file": Path("made-up.yaml"),
        "id": qid,
        "name": f"Item {qid}",
        "question": f"Made-up question {qid} about tea?",
        "answer": "Reference text.",
    }
    fields.update(overrides)
    return Question(**fields)


def make_client(endpoint: FakeEndpoint, concurrency: int = 1) -> ChatClient:
    async def no_sleep(delay: float) -> None:
        pass

    return ChatClient(
        base_url=BASE_URL,
        api_key="test-key",
        concurrency=concurrency,
        retry=FAST,
        timeout_s=5.0,
        http_client=endpoint.http_client(),
        sleep=no_sleep,
    )


@pytest.fixture
def run(tmp_path) -> RunDir:
    return RunDir.create(
        tmp_path / "runs", "2026-12-19T211500+0100_under-test", {"schema_version": 1}
    )


def answers(run: RunDir) -> dict:
    return read_jsonl_latest(run.answers_path, "id")


def test_build_user_text_joins_context_and_question():
    plain = make_question("a")
    with_context = make_question("b", context="Made-up context.")

    assert build_user_text(plain) == plain.question
    assert build_user_text(with_context) == "Made-up context.\n\n" + with_context.question
    assert question_sha256(with_context) != question_sha256(plain)


async def test_successful_run_writes_answers(run):
    questions = [make_question("b"), make_question("a")]
    endpoint = FakeEndpoint(
        handler=lambda body, i: (200, chat_completion(f"Answer {i}.", model="served-x"))
    )
    client = make_client(endpoint)

    stats = await run_answers(
        run=run, questions=questions, model_name="under-test", model=MODEL, client=client
    )
    await client.aclose()

    assert (stats.ok, stats.skipped, stats.errors) == (2, 0, 0)
    stored = answers(run)
    assert set(stored) == {"a", "b"}
    record = stored["a"]
    assert record["status"] == "ok"
    assert record["question_sha256"] == question_sha256(questions[1])
    assert record["served_model"] == "served-x"
    assert datetime.fromisoformat(record["finished_at"]).utcoffset() is not None
    assert record["latency_s"] >= 0
    # Each question is asked once; the order is random (see ask_order).
    assert sorted(r["messages"][-1]["content"] for r in endpoint.requests) == [
        "Made-up question a about tea?",
        "Made-up question b about tea?",
    ]
    assert all(r["model"] == "fake-model" and r["temperature"] == 0.0 for r in endpoint.requests)


async def test_resume_skips_ok_items(run):
    questions = [make_question("a"), make_question("b")]
    first = FakeEndpoint(handler=lambda body, i: (200, chat_completion("First.")))
    client = make_client(first)
    await run_answers(run=run, questions=questions, model_name="u", model=MODEL, client=client)
    await client.aclose()

    second = FakeEndpoint(script=[])
    client = make_client(second)
    stats = await run_answers(
        run=run, questions=questions, model_name="u", model=MODEL, client=client
    )
    await client.aclose()

    assert (stats.ok, stats.skipped, stats.errors) == (0, 2, 0)
    assert second.requests == []


async def test_error_record_is_retried_on_next_run(run):
    questions = [make_question("a")]
    failing = FakeEndpoint(script=[(400, error_body("bad request"))])
    client = make_client(failing)
    stats = await run_answers(
        run=run, questions=questions, model_name="u", model=MODEL, client=client
    )
    await client.aclose()

    assert (stats.ok, stats.errors) == (0, 1)
    assert answers(run)["a"]["status"] == "error"

    working = FakeEndpoint(script=[(200, chat_completion("Now fine."))])
    client = make_client(working)
    stats = await run_answers(
        run=run, questions=questions, model_name="u", model=MODEL, client=client
    )
    await client.aclose()

    assert (stats.ok, stats.errors) == (1, 0)
    assert len(working.requests) == 1
    assert answers(run)["a"]["status"] == "ok"
    assert answers(run)["a"]["answer"] == "Now fine."


async def test_truncated_reply_is_saved_as_ok_and_marked(run):
    questions = [make_question("a")]
    # max_tokens ran out inside the reasoning: empty answer, finish_reason "length".
    cut = FakeEndpoint(
        script=[
            (200, chat_completion("", reasoning_content="Still thinking.", finish_reason="length"))
        ]
    )
    client = make_client(cut)
    stats = await run_answers(
        run=run, questions=questions, model_name="u", model=MODEL, client=client
    )
    await client.aclose()

    assert (stats.ok, stats.errors) == (1, 0)
    record = answers(run)["a"]
    assert record["status"] == "ok"
    assert record["truncated"] is True
    assert record["answer"] == ""
    assert record["reasoning"] == "Still thinking."


@pytest.mark.parametrize("stop_loops", [True, False])
async def test_looping_reply_is_stopped_and_marked(run, stop_loops):
    longest_kept = MIN_LOOP_CHARS + 2 * CHECK_EVERY_CHARS
    text = "Wait, let me check. " * (longest_kept // 10)  # twice as long
    looping = chat_completion("", reasoning_content=text)
    endpoint = FakeEndpoint(script=[(200, looping)])
    client = make_client(endpoint)
    model = replace(MODEL, stop_loops=stop_loops)
    await run_answers(
        run=run, questions=[make_question("a")], model_name="u", model=model, client=client
    )
    await client.aclose()

    assert endpoint.requests[0].get("stream", False) is stop_loops
    record = answers(run)["a"]
    assert record["status"] == "ok"
    assert record.get("looped", False) is stop_loops
    assert record.get("truncated", False) is stop_loops
    assert (len(record["reasoning"]) < longest_kept) is stop_loops


async def test_complete_reply_is_not_marked_truncated(run):
    questions = [make_question("a")]
    client = make_client(FakeEndpoint(script=[(200, chat_completion("Done."))]))
    await run_answers(run=run, questions=questions, model_name="u", model=MODEL, client=client)
    await client.aclose()

    assert "truncated" not in answers(run)["a"]
    assert answers(run)["a"]["answer"] == "Done."


async def test_changed_question_raises_and_writes_nothing(run):
    original = [make_question("a"), make_question("b")]
    endpoint = FakeEndpoint(handler=lambda body, i: (200, chat_completion("Old.")))
    client = make_client(endpoint)
    await run_answers(run=run, questions=original, model_name="u", model=MODEL, client=client)
    await client.aclose()
    before = run.answers_path.read_text(encoding="utf-8")

    edited = [make_question("a", question="Made-up edited question?"), make_question("b")]
    untouched = FakeEndpoint(script=[])
    client = make_client(untouched)
    with pytest.raises(ChangedQuestionError, match="item\\(s\\): a") as excinfo:
        await run_answers(run=run, questions=edited, model_name="u", model=MODEL, client=client)
    await client.aclose()

    assert untouched.requests == []
    assert run.answers_path.read_text(encoding="utf-8") == before
    assert "Made-up edited question" not in str(excinfo.value)


async def test_reanswer_changed_answers_changed_items(run):
    original = [make_question("a")]
    client = make_client(FakeEndpoint(handler=lambda body, i: (200, chat_completion("Old."))))
    await run_answers(run=run, questions=original, model_name="u", model=MODEL, client=client)
    await client.aclose()

    edited = [make_question("a", context="Made-up context.")]
    endpoint = FakeEndpoint(script=[(200, chat_completion("New."))])
    client = make_client(endpoint)
    stats = await run_answers(
        run=run,
        questions=edited,
        model_name="u",
        model=MODEL,
        client=client,
        reanswer_changed=True,
    )
    await client.aclose()

    assert stats.ok == 1
    assert endpoint.requests[0]["messages"][-1]["content"].startswith("Made-up context.\n\n")
    record = answers(run)["a"]
    assert record["answer"] == "New."
    assert record["question_sha256"] == question_sha256(edited[0])


def save_answer(run: RunDir, question: Question, **extra) -> None:
    record = {"id": question.id, "question_sha256": question_sha256(question), "status": "ok"}
    append_jsonl(run.answers_path, {**record, "answer": "Old.", **extra})


async def test_reanswer_truncated_asks_again_only_for_truncated_answers(run):
    questions = [make_question(q) for q in ("whole", "cut", "looped")]
    save_answer(run, questions[0])
    save_answer(run, questions[1], truncated=True)
    save_answer(run, questions[2], truncated=True, looped=True)
    endpoint = FakeEndpoint(handler=lambda body, i: (200, chat_completion("New.")))
    client = make_client(endpoint)
    common = {"run": run, "questions": questions, "model_name": "u", "model": MODEL}

    stats = await run_answers(**common, client=client)
    assert (stats.ok, stats.skipped) == (0, 3)  # without the flag they count as done

    stats = await run_answers(**common, client=client, reanswer_truncated=True, limit=1)
    assert (stats.ok, stats.skipped) == (1, 1)
    stats = await run_answers(**common, client=client, reanswer_truncated=True)
    assert (stats.ok, stats.skipped) == (1, 2)  # the one answered above is whole now
    await client.aclose()

    assert len(endpoint.requests) == 2
    assert {q: r["answer"] for q, r in answers(run).items()} == {
        "whole": "Old.",
        "cut": "New.",
        "looped": "New.",
    }
    assert not any(r.get("truncated") or r.get("looped") for r in answers(run).values())


async def test_truncated_answer_to_a_changed_question_needs_reanswer_changed(run):
    save_answer(run, make_question("a"), truncated=True)
    edited = [make_question("a", question="Made-up edited question?")]
    endpoint = FakeEndpoint(script=[(200, chat_completion("New."))])
    client = make_client(endpoint)
    common = {"run": run, "questions": edited, "model_name": "u", "model": MODEL}

    with pytest.raises(ChangedQuestionError):
        await run_answers(**common, client=client, reanswer_truncated=True)
    assert endpoint.requests == []

    stats = await run_answers(**common, client=client, reanswer_changed=True)
    await client.aclose()
    assert stats.ok == 1


async def test_limit_counts_only_model_calls(run):
    questions = [make_question(q) for q in ("a", "b", "c", "d")]
    client = make_client(FakeEndpoint(script=[(200, chat_completion("Done."))]))
    await run_answers(run=run, questions=questions[:1], model_name="u", model=MODEL, client=client)
    await client.aclose()

    endpoint = FakeEndpoint(handler=lambda body, i: (200, chat_completion("Limited.")))
    client = make_client(endpoint)
    stats = await run_answers(
        run=run, questions=questions, model_name="u", model=MODEL, client=client, limit=2
    )
    await client.aclose()

    # "a" is already answered and is skipped; the limit applies to two of "b", "c", "d",
    # which are picked in random order.
    assert (stats.ok, stats.skipped) == (2, 1)
    assert len(endpoint.requests) == 2
    assert len(answers(run)) == 3 and "a" in answers(run)


async def test_reasoning_and_usage_are_stored(run):
    endpoint = FakeEndpoint(
        script=[(200, chat_completion("Final.", reasoning_content="Thinking."))]
    )
    client = make_client(endpoint)
    await run_answers(
        run=run, questions=[make_question("a")], model_name="u", model=MODEL, client=client
    )
    await client.aclose()

    record = answers(run)["a"]
    assert record["reasoning"] == "Thinking."
    assert record["answer"] == "Final."
    assert record["usage"] == {"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18}


async def test_system_prompt_is_sent_first(run):
    model = Model(
        name="under-test",
        endpoint="fake",
        model="fake-model",
        system_prompt="Made-up system prompt.",
        params=PARAMS,
    )
    endpoint = FakeEndpoint(script=[(200, chat_completion("Ok."))])
    client = make_client(endpoint)
    await run_answers(
        run=run, questions=[make_question("a")], model_name="u", model=model, client=client
    )
    await client.aclose()

    assert endpoint.requests[0]["messages"] == [
        {"role": "system", "content": "Made-up system prompt."},
        {"role": "user", "content": "Made-up question a about tea?"},
    ]


def test_indent_cuts_long_text_to_1024_characters():
    from personal_llm_benchmark.answer import indent

    assert indent("short\ntext") == "    short\n    text"
    cut = indent("x" * 1500)
    assert cut == "    " + "x" * 1024 + "\n    ..."
    assert indent("y" * 1024) == "    " + "y" * 1024


async def test_error_records_do_not_contain_question_text(run):
    question = make_question("a", question="Made-up secret question text?")
    endpoint = FakeEndpoint(script=[(400, error_body("nope"))])
    client = make_client(endpoint)
    stats = await run_answers(
        run=run, questions=[question], model_name="u", model=MODEL, client=client
    )
    await client.aclose()

    assert stats.errors == 1
    raw = run.answers_path.read_text(encoding="utf-8")
    assert "Made-up secret question" not in raw
    record = json.loads(raw.splitlines()[0])
    assert record["status"] == "error"
    assert "Made-up secret" not in record["error"]


async def test_logs_progress_and_shows_text_only_at_debug(run, caplog):
    questions = [make_question("a"), make_question("b")]
    endpoint = FakeEndpoint(handler=lambda body, i: (200, chat_completion(f"Secret answer {i}.")))
    client = make_client(endpoint)

    with caplog.at_level("INFO", logger="personal_llm_benchmark"):
        await run_answers(
            run=run, questions=questions, model_name="under-test", model=MODEL, client=client
        )
    info = caplog.text
    assert "answer [1/2]" in info and "answer [2/2]" in info
    assert "Item a" not in info and "about tea" not in info and "Secret answer" not in info

    caplog.clear()
    with caplog.at_level("DEBUG", logger="personal_llm_benchmark"):
        await run_answers(
            run=run,
            questions=[make_question("c")],
            model_name="under-test",
            model=MODEL,
            client=client,
        )
    await client.aclose()
    assert "Made-up question c about tea?" not in caplog.text  # question text is never logged
    assert "Item c" in caplog.text
    assert "Secret answer" in caplog.text


@pytest.mark.parametrize("parallelism", [1, 3])
async def test_parallelism_limits_questions_in_flight(run, parallelism):
    questions = [make_question(str(i)) for i in range(6)]
    endpoint = FakeEndpoint(handler=lambda body, i: (200, chat_completion("Fine.")), delay_s=0.01)
    client = make_client(endpoint, concurrency=8)
    stats = await run_answers(
        run=run,
        questions=questions,
        model_name="u",
        model=MODEL,
        client=client,
        parallelism=parallelism,
    )
    await client.aclose()

    assert stats.ok == 6
    assert endpoint.max_in_flight == parallelism


def test_ask_order_is_a_random_permutation_of_the_questions():
    questions = [make_question(c) for c in "abcdef"]
    orders = set()
    for _ in range(20):
        ordered = ask_order(questions)
        assert sorted(q.id for q in ordered) == sorted(q.id for q in questions)
        orders.add(tuple(q.id for q in ordered))
    assert len(orders) > 1  # 20 shuffles of 6 items are not all the same order
    assert [q.id for q in questions] == list("abcdef")  # the input list is not reordered
