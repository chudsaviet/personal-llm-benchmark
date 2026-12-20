import json
from pathlib import Path

import pytest

from personal_llm_benchmark.questions import Question
from personal_llm_benchmark.scoring import (
    build_summary,
    coverage,
    failure_rate,
    item_score,
    overall_score,
    score_stdev,
    spread,
    summarize,
)
from personal_llm_benchmark.store import RunDir, append_jsonl, sha256_text

JUDGE = "judge-a"
UUIDS = [
    "11111111-1111-4111-8111-111111111111",
    "22222222-2222-4222-8222-222222222222",
    "33333333-3333-4333-8333-333333333333",
    "44444444-4444-4444-8444-444444444444",
]
QUESTION_TEXT = "Made-up question text about lemons"
ANSWER_TEXT = "Made-up reference answer about citrus"
CANDIDATE_TEXT = "Made-up candidate answer about limes"


def question(index, tags=(), source="example-app", name=None):
    return Question(
        source=source,
        file=Path("personal/questions/example-app.yaml"),
        id=UUIDS[index],
        name=name or f"item {index}",
        question=QUESTION_TEXT,
        answer=ANSWER_TEXT,
        context="Made-up context",
        tags=tuple(tags),
    )


def test_item_score_is_mean_of_samples():
    assert item_score([0.2, 0.4, 0.9]) == pytest.approx(0.5)
    assert item_score([0.7]) == 0.7
    with pytest.raises(ValueError):
        item_score([])


def test_overall_score_is_mean_of_items():
    assert overall_score([0.2, 0.6, 0.7]) == pytest.approx(0.5)
    with pytest.raises(ValueError):
        overall_score([])


def test_score_stdev_is_population_standard_deviation():
    assert score_stdev([0.2, 0.4, 0.6, 0.8]) == pytest.approx(0.2236067977)
    assert score_stdev([0.5, 0.5]) == 0.0
    assert score_stdev([0.7]) == 0.0
    with pytest.raises(ValueError):
        score_stdev([])


def test_failure_rate_counts_strictly_below_threshold():
    scores = [0.29, 0.3, 0.31, 0.9]
    assert failure_rate(scores, 0.3) == pytest.approx(0.25)  # 0.3 itself is not a failure
    assert failure_rate([0.5, 0.6], 0.3) == 0.0


def test_spread_is_max_minus_min():
    assert spread([0.2, 0.9, 0.5]) == pytest.approx(0.7)
    assert spread([0.4]) == 0.0


def test_coverage_is_judged_over_total():
    assert coverage(3, 4) == pytest.approx(0.75)
    assert coverage(0, 0) == 1.0


def test_build_summary_per_tag_and_per_source_breakdown():
    questions = [
        question(0, tags=("coding",), source="app-a", name="a"),
        question(1, tags=("coding", "python"), source="app-a", name="b"),
        question(2, tags=("cooking",), source="app-b", name="c"),
    ]
    answers = {
        q.id: {
            "status": "ok",
            "answer": CANDIDATE_TEXT,
            "usage": {"prompt_tokens": 10, "completion_tokens": 5},
            "latency_s": 2.0,
        }
        for q in questions
    }
    verdicts = {
        (questions[0].id, 0): _verdict(questions[0].id, 0, 0.8),
        (questions[1].id, 0): _verdict(questions[1].id, 0, 0.2),
        (questions[2].id, 0): _verdict(questions[2].id, 0, 0.5),
    }
    summary = _build(questions, answers, verdicts)

    coding = summary.by_tag["coding"]
    assert coding.item_count == 2
    assert coding.score == pytest.approx(0.5)
    assert coding.failure_rate == pytest.approx(0.5)
    assert coding.total_tokens == 30
    assert coding.mean_latency_s == pytest.approx(2.0)
    assert summary.by_tag["python"].item_count == 1
    assert summary.by_tag["cooking"].score == pytest.approx(0.5)
    assert summary.by_source["app-a"].item_count == 2
    assert summary.by_source["app-b"].item_count == 1
    assert summary.score == pytest.approx((0.8 + 0.2 + 0.5) / 3)
    assert summary.score_stdev == pytest.approx(score_stdev([0.8, 0.2, 0.5]))


def test_item_result_carries_samples_spread_and_texts():
    q = question(0, tags=("coding",))
    answers = {q.id: {"status": "ok", "answer": CANDIDATE_TEXT, "usage": {}, "latency_s": None}}
    verdicts = {
        (q.id, 0): _verdict(q.id, 0, 0.4, reasoning="first"),
        (q.id, 1): _verdict(q.id, 1, 0.8, reasoning="second"),
    }
    summary = _build([q], answers, verdicts, samples=2)
    (item,) = summary.items
    assert item.sample_scores == (0.4, 0.8)
    assert item.score == pytest.approx(0.6)
    assert item.spread == pytest.approx(0.4)
    assert item.reasoning == ("first", "second")
    assert item.reference == ANSWER_TEXT
    assert item.candidate == CANDIDATE_TEXT
    assert item.latency_s is None


def test_unjudged_items_are_excluded_and_reported():
    judged, no_verdict, no_answer, error_answer = (question(i) for i in range(4))
    questions = [judged, no_verdict, no_answer, error_answer]
    answers = {
        judged.id: _answer(),
        no_verdict.id: _answer(),
        error_answer.id: {"status": "error", "error": "boom"},
    }
    verdicts = {(judged.id, 0): _verdict(judged.id, 0, 0.6)}
    summary = _build(questions, answers, verdicts)

    assert [item.id for item in summary.items] == [judged.id]
    assert summary.score == pytest.approx(0.6)
    assert summary.judged_items == 1
    assert summary.total_items == 4
    assert summary.incomplete is True
    assert summary.coverage == pytest.approx(0.25)
    assert set(summary.unjudged_ids) == {no_verdict.id, no_answer.id, error_answer.id}


def test_complete_run_is_not_incomplete_and_empty_run_has_no_score():
    q = question(0)
    complete = _build([q], {q.id: _answer()}, {(q.id, 0): _verdict(q.id, 0, 0.9)})
    assert complete.incomplete is False
    assert complete.coverage == 1.0

    empty = _build([q], {}, {})
    assert empty.score is None
    assert empty.failure_rate is None
    assert empty.items == ()
    assert empty.incomplete is True


def test_error_and_stale_verdicts_are_not_used():
    q = question(0)
    answers = {q.id: _answer()}
    verdicts = {
        (q.id, 0): _verdict(q.id, 0, 0.9),
        (q.id, 1): {**_verdict(q.id, 1, 0.1), "answer_sha256": sha256_text("old answer")},
        (q.id, 2): {"id": q.id, "sample": 2, "status": "error", "error": "x"},
    }
    summary = _build([q], answers, verdicts)
    assert summary.items[0].sample_scores == (0.9,)
    # Sample 1 is stale and sample 2 failed, so two or three samples are not all judged.
    for samples in (2, 3):
        assert _build([q], answers, verdicts, samples=samples).items == ()


def test_summarize_reads_last_record_wins(tmp_path):
    q1, q2 = question(0), question(1)
    run = RunDir.create(tmp_path / "runs", "2026-12-19T211500+0100_model", {"model": "m"})
    append_jsonl(run.answers_path, {"id": q1.id, "status": "error", "error": "x"})
    append_jsonl(run.answers_path, {"id": q1.id, **_answer()})
    append_jsonl(run.answers_path, {"id": q2.id, **_answer()})
    verdicts_path = run.judgments_path(JUDGE)
    append_jsonl(verdicts_path, _verdict(q1.id, 0, 0.1))
    append_jsonl(verdicts_path, _verdict(q1.id, 0, 0.7))
    append_jsonl(verdicts_path, {"id": q2.id, "sample": 0, "status": "error", "error": "y"})

    summary = summarize(run, [q1, q2], JUDGE, 0.3, samples=1)
    assert [item.id for item in summary.items] == [q1.id]
    assert summary.items[0].score == pytest.approx(0.7)
    assert summary.incomplete is True
    assert summary.run["name"] == "2026-12-19T211500+0100_model"
    assert summary.run["model"] == "m"


def test_summary_json_has_numbers_and_ids_but_no_question_or_answer_text():
    q = question(0, tags=("coding",), name="Visible name")
    summary = _build(
        [q],
        {q.id: _answer()},
        {(q.id, 0): _verdict(q.id, 0, 0.5, reasoning="Made-up reasoning text")},
    )
    text = json.dumps(summary.to_dict())
    assert q.id in text
    assert "Visible name" in text
    for secret in (
        QUESTION_TEXT,
        ANSWER_TEXT,
        CANDIDATE_TEXT,
        "Made-up context",
        "Made-up reasoning text",
    ):
        assert secret not in text
    data = summary.to_dict()
    assert data["items"][0]["score"] == pytest.approx(0.5)
    assert data["coverage"] == 1.0
    assert data["incomplete"] is False


def _answer():
    return {
        "status": "ok",
        "answer": CANDIDATE_TEXT,
        "usage": {"prompt_tokens": 1, "completion_tokens": 2},
        "latency_s": 1.5,
    }


def _verdict(item_id, sample, score, reasoning="judge reasoning"):
    return {
        "id": item_id,
        "sample": sample,
        "answer_sha256": sha256_text(CANDIDATE_TEXT),
        "status": "ok",
        "score": score,
        "reasoning": reasoning,
        "usage": {},
        "finished_at": "2026-12-19T21:15:03+01:00",
    }


def _build(questions, answers, verdicts, threshold=0.3, samples=1, judge_system=None, divisor=2.0):
    return build_summary(
        run={"name": "run"},
        judge_label=JUDGE,
        threshold=threshold,
        questions=questions,
        answers=answers,
        verdicts=verdicts,
        samples=samples,
        judge_system=judge_system,
        truncated_divisor=divisor,
    )


def test_truncated_answer_is_judged_and_its_score_divided_by_the_divisor():
    questions = [question(1)]
    answers = {UUIDS[1]: {**_answer(), "id": UUIDS[1], "truncated": True}}
    verdicts = {(UUIDS[1], 0): _verdict(UUIDS[1], 0, 0.8)}
    summary = _build(questions, answers, verdicts)
    assert summary.judged_items == 1
    assert summary.items[0].score == pytest.approx(0.4)
    assert summary.items[0].sample_scores == (0.8,)


def test_truncated_divisor_is_configurable_and_complete_answers_are_not_divided():
    questions = [question(1), question(2)]
    answers = {
        UUIDS[1]: {**_answer(), "id": UUIDS[1], "truncated": True},
        UUIDS[2]: {**_answer(), "id": UUIDS[2]},
    }
    verdicts = {
        (UUIDS[1], 0): _verdict(UUIDS[1], 0, 0.8),
        (UUIDS[2], 0): _verdict(UUIDS[2], 0, 0.8),
    }
    summary = _build(questions, answers, verdicts, divisor=4.0)
    scores = {item.id: item.score for item in summary.items}
    assert scores == {UUIDS[1]: pytest.approx(0.2), UUIDS[2]: pytest.approx(0.8)}


def test_answer_to_an_older_question_text_is_not_scored():
    from personal_llm_benchmark.answer import question_sha256

    current, edited = question(0), question(1)
    answers = {
        current.id: {**_answer(), "question_sha256": question_sha256(current)},
        edited.id: {**_answer(), "question_sha256": sha256_text("an older question text")},
    }
    verdicts = {
        (current.id, 0): _verdict(current.id, 0, 0.9),
        (edited.id, 0): _verdict(edited.id, 0, 0.1),
    }
    summary = _build([current, edited], answers, verdicts)
    assert [item.id for item in summary.items] == [current.id]
    assert summary.unjudged_ids == (edited.id,)
    assert summary.score == pytest.approx(0.9)


def test_repeated_tag_counts_an_item_once_in_its_group():
    a = question(0, tags=("coding", "coding"))
    b = question(1, tags=("coding",))
    answers = {a.id: _answer(), b.id: _answer()}
    verdicts = {(a.id, 0): _verdict(a.id, 0, 0.1), (b.id, 0): _verdict(b.id, 0, 0.9)}
    coding = _build([a, b], answers, verdicts).by_tag["coding"]
    assert coding.item_count == 2
    assert coding.score == pytest.approx(0.5)
    assert coding.failure_rate == pytest.approx(0.5)


def test_item_needs_all_expected_samples_and_ignores_extra_ones():
    full, partial = question(0), question(1)
    answers = {full.id: _answer(), partial.id: _answer()}
    verdicts = {
        (full.id, 0): _verdict(full.id, 0, 0.2),
        (full.id, 1): _verdict(full.id, 1, 0.4),
        (full.id, 2): _verdict(full.id, 2, 0.9),  # from an earlier run with more samples
        (partial.id, 0): _verdict(partial.id, 0, 0.8),
        (partial.id, 2): _verdict(partial.id, 2, 0.8),  # sample 1 is missing
    }
    summary = _build([full, partial], answers, verdicts, samples=2)

    assert [item.id for item in summary.items] == [full.id]
    assert summary.items[0].sample_scores == (0.2, 0.4)
    assert summary.unjudged_ids == (partial.id,)
    assert summary.incomplete is True
    with pytest.raises(ValueError):
        _build([full], answers, verdicts, samples=0)


def test_verdict_for_another_judge_input_is_not_used():
    from personal_llm_benchmark.judge import judge_input_sha256

    q = question(0)
    current = judge_input_sha256(q, CANDIDATE_TEXT)
    answers = {q.id: _answer()}
    fresh = {(q.id, 0): {**_verdict(q.id, 0, 0.9), "judge_input_sha256": current}}
    assert _build([q], answers, fresh).items[0].score == pytest.approx(0.9)

    # Judged against an older reference answer (or judge prompt): stale.
    stale = {(q.id, 0): {**_verdict(q.id, 0, 0.9), "judge_input_sha256": sha256_text("old")}}
    summary = _build([q], answers, stale)
    assert summary.items == ()
    assert summary.incomplete is True
    assert summary.stale_ids == (q.id,)  # so the report can say why
    assert _build([q], answers, {}).stale_ids == ()  # never judged: not stale


def test_custom_judge_system_text_is_used_for_the_judge_input():
    from personal_llm_benchmark.judge import judge_input_sha256

    q = question(0)
    custom = judge_input_sha256(q, CANDIDATE_TEXT, system="Made-up scale.")
    answers = {q.id: _answer()}
    verdicts = {(q.id, 0): {**_verdict(q.id, 0, 0.9), "judge_input_sha256": custom}}

    assert _build([q], answers, verdicts).items == ()  # shipped system text: stale
    summary = _build([q], answers, verdicts, judge_system="Made-up scale.")
    assert summary.items[0].score == pytest.approx(0.9)
