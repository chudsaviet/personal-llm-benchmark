"""CSV exports for analysis and graphs: one row per judged item, one row per group.

Both files hold numbers and ids only, like summary.json. Multi-valued cells (tags,
per-sample scores) are joined with ``;`` so each row stays one record. Every row
names its run, model, served model and quantization, so the CSVs of several runs
can be concatenated.
"""

from __future__ import annotations

import csv
import io

from personal_llm_benchmark.scoring import GroupStats, Summary

ITEMS_HEADER = (
    "run",
    "model",
    "served_model",
    "quantization",
    "id",
    "name",
    "source",
    "tags",
    "score",
    "sample_scores",
    "spread",
    "tokens",
    "latency_s",
    "truncated",
    "looped",
)

GROUPS_HEADER = (
    "run",
    "model",
    "served_model",
    "quantization",
    "kind",
    "name",
    "item_count",
    "score",
    "failure_rate",
    "total_tokens",
    "mean_latency_s",
)


def _cell(value: object) -> object:
    """None becomes an empty cell, so a missing latency is blank rather than the word None."""
    return "" if value is None else value


def _render(header: tuple[str, ...], rows: list[list[object]]) -> str:
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(header)
    writer.writerows(rows)
    return buffer.getvalue()


def _run_cells(summary: Summary) -> list[object]:
    run = summary.run
    return [_cell(run.get(key)) for key in ("name", "model", "served_model", "quantization")]


def format_items_csv(summary: Summary) -> str:
    """One row per judged item, in question order."""
    run = _run_cells(summary)
    rows = [
        [
            *run,
            item.id,
            item.name,
            item.source,
            ";".join(item.tags),
            item.score,
            ";".join(str(score) for score in item.sample_scores),
            item.spread,
            item.tokens,
            _cell(item.latency_s),
            "true" if item.truncated else "false",
            "true" if item.looped else "false",
        ]
        for item in summary.items
    ]
    return _render(ITEMS_HEADER, rows)


def _group_rows(kind: str, groups: dict[str, GroupStats], run: list[object]) -> list[list[object]]:
    return [
        [
            *run,
            kind,
            group.name,
            group.item_count,
            group.score,
            group.failure_rate,
            group.total_tokens,
            _cell(group.mean_latency_s),
        ]
        for group in groups.values()
    ]


def format_groups_csv(summary: Summary) -> str:
    """The whole run (``kind`` = all), then one row per tag and per source.

    The ``all`` row is left out when nothing is judged, since it has no score.
    """
    run = _run_cells(summary)
    rows: list[list[object]] = []
    if summary.items:
        rows.append(
            [
                *run,
                "all",
                "",
                summary.judged_items,
                summary.score,
                summary.failure_rate,
                summary.total_tokens,
                _cell(summary.mean_latency_s),
            ]
        )
    rows += _group_rows("tag", summary.by_tag, run) + _group_rows("source", summary.by_source, run)
    return _render(GROUPS_HEADER, rows)
