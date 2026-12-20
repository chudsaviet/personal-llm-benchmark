"""Compare runs side by side over the items they share (ARCHITECTURE.md, Stages > compare).

The arithmetic and the text layout are pure functions over summary.json contents.
`load_summary` and `write_markdown` are the only functions that touch files.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from personal_llm_benchmark.report import SUMMARY_JSON
from personal_llm_benchmark.scoring import SUMMARY_SCHEMA_VERSION


class CompareError(Exception):
    """The runs cannot be compared. The message says why."""


class MissingSummaryError(CompareError):
    """A run has no summary.json, so `report` has not been run on it."""


@dataclass(frozen=True)
class TagScore:
    score: float
    items: int


@dataclass(frozen=True)
class RunColumn:
    """One run, restricted to the shared items."""

    label: str
    threshold: float
    incomplete: bool
    judged_items: int  # all judged items of the run, before restricting to shared ones
    score: float
    failure_rate: float
    by_tag: dict[str, TagScore]


@dataclass(frozen=True)
class Comparison:
    shared_items: int
    tags: tuple[str, ...]
    runs: tuple[RunColumn, ...]


def load_summary(run_dir: Path) -> dict[str, Any]:
    """Read ``summary.json`` from a run directory and check that it is a usable summary."""
    path = Path(run_dir) / SUMMARY_JSON
    if not path.is_file():
        raise MissingSummaryError(
            f"{run_dir}: no {SUMMARY_JSON}; run `report --run {run_dir}` first"
        )
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as e:
        raise CompareError(f"{path}: cannot read summary: {e}") from e
    if not isinstance(data, dict) or data.get("schema_version") != SUMMARY_SCHEMA_VERSION:
        raise CompareError(f"{path}: not a summary.json of schema {SUMMARY_SCHEMA_VERSION}")
    if not isinstance(data.get("items"), list):
        raise CompareError(f"{path}: summary has no item list")
    return data


def shared_item_ids(summaries: Sequence[Mapping[str, Any]]) -> set[str]:
    """Ids of the judged items that every summary has."""
    per_run = [{item["id"] for item in summary["items"]} for summary in summaries]
    return set.intersection(*per_run) if per_run else set()


def _mean(values: Sequence[float]) -> float:
    return sum(values) / len(values)


def _column(
    label: str, summary: Mapping[str, Any], shared: set[str], tags: Sequence[str]
) -> RunColumn:
    threshold = float(summary["threshold"])
    items = [item for item in summary["items"] if item["id"] in shared]
    scores = [float(item["score"]) for item in items]
    by_tag: dict[str, TagScore] = {}
    for tag in tags:
        members = [float(item["score"]) for item in items if tag in item["tags"]]
        if members:
            by_tag[tag] = TagScore(score=_mean(members), items=len(members))
    return RunColumn(
        label=label,
        threshold=threshold,
        incomplete=bool(summary.get("incomplete", False)),
        judged_items=len(summary["items"]),
        score=_mean(scores),
        failure_rate=sum(1 for s in scores if s < threshold) / len(scores),
        by_tag=by_tag,
    )


def compare_runs(runs: Sequence[tuple[str, Mapping[str, Any]]]) -> Comparison:
    """Compare ``(label, summary)`` pairs over the judged items all of them share.

    Scores, failure rates and tag scores are recomputed from each run's item list, so
    every column covers exactly the same items. Raises CompareError when there are no
    runs or they share no item.
    """
    if not runs:
        raise CompareError("give at least one run")
    summaries = [summary for _, summary in runs]
    shared = shared_item_ids(summaries)
    if not shared:
        raise CompareError("the runs share no judged items")

    tags = sorted(
        {
            tag
            for summary in summaries
            for item in summary["items"]
            if item["id"] in shared
            for tag in item["tags"]
        }
    )
    columns = tuple(_column(label, summary, shared, tags) for label, summary in runs)
    return Comparison(shared_items=len(shared), tags=tuple(tags), runs=columns)


# --- text ----------------------------------------------------------------------


def _num(value: float) -> str:
    return f"{value:.3f}"


def _pct(value: float) -> str:
    return f"{value * 100:.1f}%"


def _layout(
    comparison: Comparison,
) -> tuple[list[str], list[list[str]], list[str], list[list[str]]]:
    """Headers and rows of the overall table and the per-tag table (empty without tags)."""
    labels = [column.label for column in comparison.runs]
    headers = ["", *labels]
    rows = [
        ["judged items (all)", *(str(c.judged_items) for c in comparison.runs)],
        ["threshold", *(_num(c.threshold) for c in comparison.runs)],
        ["score", *(_num(c.score) for c in comparison.runs)],
        ["failure rate", *(_pct(c.failure_rate) for c in comparison.runs)],
    ]
    if comparison.tags:
        tag_headers = ["tag", "items", *labels]
        tag_rows = []
        for tag in comparison.tags:
            # The first run that has the tag gives the count: a run whose items lack
            # the tag would otherwise show 0 next to another run's score.
            count = next((c.by_tag[tag].items for c in comparison.runs if tag in c.by_tag), 0)
            cells = [
                _num(c.by_tag[tag].score) if tag in c.by_tag else "n/a" for c in comparison.runs
            ]
            tag_rows.append([tag, str(count), *cells])
        return headers, rows, tag_headers, tag_rows
    return headers, rows, [], []


def _notes(comparison: Comparison) -> list[str]:
    notes = [f"Shared items: {comparison.shared_items} (judged in every run)"]
    incomplete = [c.label for c in comparison.runs if c.incomplete]
    if incomplete:
        notes.append(
            "Incomplete runs (numbers cover shared judged items only): " + ", ".join(incomplete)
        )
    return notes


def _table(headers: Sequence[str], rows: Sequence[Sequence[str]]) -> list[str]:
    widths = [len(h) for h in headers]
    for row in rows:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(cell))

    def line(cells: Sequence[str]) -> str:
        return "  ".join(cell.ljust(widths[i]) for i, cell in enumerate(cells)).rstrip()

    return [line(headers), line(["-" * w for w in widths]), *(line(row) for row in rows)]


def format_terminal(comparison: Comparison) -> str:
    """The comparison as plain text for a terminal."""
    headers, rows, tag_headers, tag_rows = _layout(comparison)
    lines = _notes(comparison) + [""]
    lines.extend(_table(headers, rows))
    if tag_rows:
        lines += ["", "By tag (shared items):"]
        lines.extend(_table(tag_headers, tag_rows))
    return "\n".join(lines) + "\n"


def _md_row(cells: Sequence[str]) -> str:
    return "| " + " | ".join(" ".join(c.split()).replace("|", "\\|") for c in cells) + " |"


def format_markdown(comparison: Comparison) -> str:
    """The comparison as Markdown tables."""
    headers, rows, tag_headers, tag_rows = _layout(comparison)
    lines = ["# Run comparison", ""]
    lines += [f"- {note}" for note in _notes(comparison)]
    lines += ["", _md_row(headers), _md_row(["---"] * len(headers))]
    lines += [_md_row(row) for row in rows]
    if tag_rows:
        lines += ["", "## By tag (shared items)", "", _md_row(tag_headers)]
        lines += [_md_row(["---"] * len(tag_headers))]
        lines += [_md_row(row) for row in tag_rows]
    return "\n".join(lines) + "\n"


def write_markdown(path: Path, comparison: Comparison) -> None:
    Path(path).write_text(format_markdown(comparison), encoding="utf-8")
