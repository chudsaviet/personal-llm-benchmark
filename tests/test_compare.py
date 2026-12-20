import json

import pytest

from personal_llm_benchmark.compare import (
    CompareError,
    MissingSummaryError,
    compare_runs,
    format_markdown,
    format_terminal,
    load_summary,
    shared_item_ids,
    write_markdown,
)


def make_summary(items, *, threshold=0.3, incomplete=False):
    """A dict shaped like summary.json: only the fields compare reads, plus schema_version."""
    return {
        "schema_version": 1,
        "threshold": threshold,
        "incomplete": incomplete,
        "items": [
            {"id": item_id, "name": item_id, "tags": list(tags), "score": score}
            for item_id, score, tags in items
        ],
    }


RUN_A = make_summary(
    [
        ("1", 0.9, ["coding"]),
        ("2", 0.5, ["coding", "history"]),
        ("3", 0.2, ["history"]),
        ("4", 0.8, ["only-in-a"]),
    ]
)
RUN_B = make_summary(
    [
        ("2", 0.7, ["coding", "history"]),
        ("3", 0.6, ["history"]),
        ("5", 0.1, ["only-in-b"]),
    ]
)


def test_shared_item_ids_are_the_intersection():
    assert shared_item_ids([RUN_A, RUN_B]) == {"2", "3"}


def test_scores_use_shared_items_only():
    comparison = compare_runs([("a", RUN_A), ("b", RUN_B)])

    assert comparison.shared_items == 2
    a, b = comparison.runs
    assert a.score == pytest.approx((0.5 + 0.2) / 2)
    assert b.score == pytest.approx((0.7 + 0.6) / 2)
    assert a.judged_items == 4  # the full judged count is still reported
    assert b.judged_items == 3


def test_failure_rate_uses_shared_items_and_each_threshold():
    comparison = compare_runs([("a", RUN_A), ("b", RUN_B)])
    a, b = comparison.runs

    assert a.failure_rate == pytest.approx(0.5)  # item 3 (0.2) of shared {2, 3}
    assert b.failure_rate == pytest.approx(0.0)


def test_tags_come_only_from_shared_items():
    comparison = compare_runs([("a", RUN_A), ("b", RUN_B)])

    assert comparison.tags == ("coding", "history")
    a, _ = comparison.runs
    assert a.by_tag["coding"].items == 1
    assert a.by_tag["coding"].score == pytest.approx(0.5)
    assert a.by_tag["history"].score == pytest.approx((0.5 + 0.2) / 2)


def test_no_shared_items_is_an_error():
    other = make_summary([("9", 0.4, [])])
    with pytest.raises(CompareError, match="share no judged items"):
        compare_runs([("a", RUN_A), ("c", other)])


def test_missing_summary_is_refused_with_a_clear_message(tmp_path):
    (tmp_path / "run.json").write_text("{}", encoding="utf-8")

    with pytest.raises(MissingSummaryError, match="no summary.json"):
        load_summary(tmp_path)


def test_load_summary_reads_a_written_summary(tmp_path):
    (tmp_path / "summary.json").write_text(json.dumps(RUN_A), encoding="utf-8")

    assert load_summary(tmp_path)["items"][0]["id"] == "1"


def test_load_summary_rejects_other_schema(tmp_path):
    (tmp_path / "summary.json").write_text(json.dumps({"schema_version": 99}), encoding="utf-8")

    with pytest.raises(CompareError, match="schema"):
        load_summary(tmp_path)


def test_terminal_and_markdown_output(tmp_path):
    comparison = compare_runs([("a", RUN_A), ("b", RUN_B)])

    text = format_terminal(comparison)
    assert text.startswith("Shared items: 2")
    assert "score" in text and "By tag (shared items):" in text

    markdown = format_markdown(comparison)
    assert "| score | 0.350 | 0.650 |" in markdown

    target = tmp_path / "out.md"
    write_markdown(target, comparison)
    assert target.read_text(encoding="utf-8") == markdown


def test_tag_item_count_comes_from_a_run_that_has_the_tag():
    first = make_summary([("1", 0.9, [])])
    second = make_summary([("1", 0.5, ["coding"])])
    comparison = compare_runs([("a", first), ("b", second)])
    markdown = format_markdown(comparison)
    assert "| coding | 1 | n/a | 0.500 |" in markdown


def test_markdown_cells_stay_on_one_line():
    comparison = compare_runs([("run\none", RUN_A), ("b|c", RUN_B)])
    markdown = format_markdown(comparison)
    assert "|  | run one | b\\|c |" in markdown
