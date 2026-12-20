import json
import shutil
import subprocess
from pathlib import Path

import pytest

from personal_llm_benchmark.questions import Question
from personal_llm_benchmark.report import (
    format_html,
    format_markdown,
    format_terminal,
    write_reports,
)
from personal_llm_benchmark.scoring import build_summary, summarize
from personal_llm_benchmark.store import RunDir, append_jsonl, sha256_text

JUDGE = "judge-a"
HOSTILE = '<script>alert("x")</script> & "quotes" <img src=x onerror=1>'
UUIDS = [
    "11111111-1111-4111-8111-111111111111",
    "22222222-2222-4222-8222-222222222222",
]


def _questions():
    common = {"source": "example-app", "file": Path("personal/questions/example-app.yaml")}
    return [
        Question(
            id=UUIDS[0],
            name="Made-up good item",
            question="Made-up question one",
            answer="Made-up reference one",
            tags=("coding",),
            **common,
        ),
        Question(
            id=UUIDS[1],
            name="Made-up bad item",
            question=f"Made-up question two {HOSTILE}",
            answer="Made-up reference two",
            context="Made-up context two",
            tags=("cooking",),
            **common,
        ),
    ]


def _summary(*, judged_second=True):
    questions = _questions()
    answers = {
        UUIDS[0]: {
            "status": "ok",
            "answer": "Made-up candidate one",
            "usage": {"prompt_tokens": 100, "completion_tokens": 50},
            "latency_s": 3.25,
        },
        UUIDS[1]: {
            "status": "ok",
            "answer": f"Made-up candidate two {HOSTILE}",
            "usage": {"prompt_tokens": 10, "completion_tokens": 5},
            "latency_s": 1.0,
        },
    }
    verdicts = {
        (UUIDS[0], 0): _verdict(UUIDS[0], 0, 0.9, "Made-up reasoning one"),
        (UUIDS[0], 1): _verdict(UUIDS[0], 1, 0.7, "Made-up reasoning one again"),
    }
    if judged_second:
        verdicts[(UUIDS[1], 0)] = _verdict(UUIDS[1], 0, 0.1, f"Made-up reasoning {HOSTILE}")
        verdicts[(UUIDS[1], 1)] = _verdict(UUIDS[1], 1, 0.1, "Made-up reasoning two again")
    return build_summary(
        run={"name": "2026-12-19T201500-model"},
        judge_label=JUDGE,
        threshold=0.3,
        questions=questions,
        answers=answers,
        verdicts=verdicts,
        samples=2,
    )


def _verdict(item_id, sample, score, reasoning):
    return {
        "id": item_id,
        "sample": sample,
        "answer_sha256": sha256_text(
            "Made-up candidate one" if item_id == UUIDS[0] else f"Made-up candidate two {HOSTILE}"
        ),
        "status": "ok",
        "score": score,
        "reasoning": reasoning,
        "usage": {},
        "finished_at": "2026-12-19T20:15:03Z",
    }


def test_terminal_shows_numbers_breakdowns_and_lowest_items():
    text = format_terminal(_summary())
    assert "Run: 2026-12-19T201500-model" in text
    assert "Score:        0.450" in text  # mean of 0.8 and 0.1
    assert "Failure rate: 50.0%" in text
    assert "coding" in text and "cooking" in text
    assert "example-app" in text
    lowest = text.split("Lowest-scoring items")[1]
    assert lowest.index("Made-up bad item") < lowest.index("Made-up good item")
    assert "INCOMPLETE" not in text


def test_terminal_marks_incomplete_runs():
    text = format_terminal(_summary(judged_second=False))
    assert "INCOMPLETE: 1 of 2 items judged" in text
    assert "Not judged: 1 item(s)" in text


def test_markdown_lists_low_items_with_texts_and_escapes_nothing_fancy():
    text = format_markdown(_summary())
    assert "# Report: 2026-12-19T201500-model" in text
    assert "Score: 0.450" in text
    assert "Failure rate: 50.0%" in text
    assert "## Items below the threshold (1)" in text
    assert "### Made-up bad item" in text
    assert "Made-up reference two" in text
    assert "Made-up context two" in text
    assert "Made-up reasoning" in text
    # Good item is above the threshold, so it is not expanded.
    assert "### Made-up good item" not in text
    # Hostile text is kept verbatim inside fenced blocks, never turned into HTML.
    assert HOSTILE in text


def test_markdown_fence_is_longer_than_backticks_in_text():
    fenced_text = "```\ncode\n```"
    questions = _questions()
    summary = build_summary(
        run={"name": "r"},
        judge_label=JUDGE,
        threshold=0.3,
        questions=questions,
        answers={UUIDS[1]: {"status": "ok", "answer": fenced_text, "usage": {}}},
        verdicts={
            (UUIDS[1], 0): {
                **_verdict(UUIDS[1], 0, 0.1, "r"),
                "answer_sha256": sha256_text(fenced_text),
            }
        },
        samples=1,
    )
    text = format_markdown(summary)
    assert "````text\n" + fenced_text + "\n````" in text


def test_html_escapes_all_text_and_loads_nothing_from_network():
    page = format_html(_summary())
    assert "<!DOCTYPE html>" in page
    assert "http" not in page
    assert "<link" not in page
    assert "<img" not in page
    assert '<script>alert("x")' not in page
    assert "&lt;script&gt;alert(&quot;x&quot;)&lt;/script&gt;" in page
    assert "Made-up candidate two" in page
    assert "Score" in page and "0.450" in page
    assert "50.0%" in page


def test_html_shows_incomplete_banner_and_table_rows():
    page = format_html(_summary(judged_second=False))
    assert "INCOMPLETE: 1 of 2 items judged" in page
    assert page.count("<tbody data-below=") == 1
    assert 'id="filter-text"' in page
    assert "Made-up reference one" in page


def test_write_reports_writes_three_files(tmp_path):
    run = RunDir.create(tmp_path / "runs", "2026-12-19T201500-model", {"model": "m"})
    questions = _questions()
    append_jsonl(
        run.answers_path,
        {
            "id": UUIDS[0],
            "status": "ok",
            "answer": "Made-up candidate one",
            "usage": {"prompt_tokens": 1, "completion_tokens": 1},
            "latency_s": 0.5,
        },
    )
    append_jsonl(run.judgments_path(JUDGE), _verdict(UUIDS[0], 0, 0.6, "Made-up reasoning"))
    summary = summarize(run, questions, JUDGE, 0.3, samples=1)

    write_reports(run, summary)

    assert (run.path / "report.md").read_text(encoding="utf-8") == format_markdown(summary)
    assert (run.path / "report.html").read_text(encoding="utf-8") == format_html(summary)
    assert '"incomplete": true' in (run.path / "summary.json").read_text(encoding="utf-8")
    assert "Made-up question one" not in (run.path / "summary.json").read_text(encoding="utf-8")


def test_markdown_keeps_names_with_newlines_on_one_line():
    questions = _questions()
    questions[1] = Question(
        id=UUIDS[1],
        name="Made-up bad\n# not a heading",
        question="q",
        answer="a",
        source="example\napp",
        file=Path("personal/questions/example-app.yaml"),
        tags=("cooking",),
    )
    summary = build_summary(
        run={"name": "r"},
        judge_label=JUDGE,
        threshold=0.3,
        questions=questions,
        answers={UUIDS[1]: {"status": "ok", "answer": f"Made-up candidate two {HOSTILE}"}},
        verdicts={(UUIDS[1], 0): _verdict(UUIDS[1], 0, 0.1, "r")},
        samples=1,
    )
    text = format_markdown(summary)
    assert "### Made-up bad # not a heading\n" in text
    assert "- source: example app\n" in text
    assert "| example app |" in text
    assert "\n# not a heading" not in text


def _js_compare():
    """The page's comparator, pulled out of the inline script."""
    from personal_llm_benchmark.report.html import _JS

    start = _JS.index("function compare(")
    end = _JS.index("\n  }\n", start) + len("\n  }\n")
    return _JS[start:end]


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node")
def test_html_sort_puts_unknown_numbers_last_in_both_directions():
    script = (
        _js_compare()
        + "var v = ['', '2.0', '1.0', ''];"
        + "var out = [1, -1].map(function (d) {"
        + "  return v.slice().sort(function (a, b) { return compare(a, b, true, d); });"
        + "});"
        + "console.log(JSON.stringify(out));"
    )
    result = subprocess.run(["node", "-e", script], capture_output=True, text=True, check=True)
    ascending, descending = json.loads(result.stdout)
    assert ascending == ["1.0", "2.0", "", ""]
    assert descending == ["2.0", "1.0", "", ""]
