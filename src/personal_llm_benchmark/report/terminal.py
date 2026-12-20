"""Console summary: overall numbers, per-tag and per-source tables, lowest items."""

from __future__ import annotations

from collections.abc import Sequence

from personal_llm_benchmark.scoring import GroupStats, ItemResult, Summary, model_line

LOWEST_ITEMS = 10


def _num(value: float | None, digits: int = 3) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


def _pct(value: float | None) -> str:
    return "n/a" if value is None else f"{value * 100:.1f}%"


def _table(headers: Sequence[str], rows: Sequence[Sequence[str]]) -> list[str]:
    widths = [len(h) for h in headers]
    for row in rows:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(cell))

    def line(cells: Sequence[str]) -> str:
        return "  ".join(cell.ljust(widths[i]) for i, cell in enumerate(cells)).rstrip()

    return [line(headers), line(["-" * w for w in widths]), *(line(row) for row in rows)]


def _group_rows(groups: dict[str, GroupStats]) -> list[list[str]]:
    return [
        [
            name,
            str(group.item_count),
            _num(group.score),
            _pct(group.failure_rate),
            str(group.total_tokens),
            _num(group.mean_latency_s, 1),
        ]
        for name, group in groups.items()
    ]


GROUP_HEADERS = ["", "items", "score", "failures", "tokens", "latency_s"]


def format_terminal(summary: Summary) -> str:
    """The run summary as plain text for a terminal."""
    lines: list[str] = []
    lines.append(f"Run: {summary.run.get('name', '?')}")
    lines.append(f"Model: {model_line(summary.run)}")
    lines.append(f"Judge: {summary.judge_label}    Failure threshold: {summary.threshold}")
    if summary.incomplete:
        lines.append(
            f"INCOMPLETE: {summary.judged_items} of {summary.total_items} items judged "
            f"({_pct(summary.coverage)} coverage). Numbers cover judged items only."
        )
    else:
        lines.append(f"Coverage: all {summary.total_items} items judged")
    lines.append("")
    lines.append(f"Score:        {_num(summary.score)}")
    lines.append(f"Std dev:      {_num(summary.score_stdev)}")
    lines.append(f"Failure rate: {_pct(summary.failure_rate)}")
    lines.append(f"Tokens:       {summary.total_tokens}")
    lines.append(f"Latency (mean s): {_num(summary.mean_latency_s, 1)}")

    if summary.by_tag:
        lines.append("")
        lines.append("By tag:")
        lines.extend(_table(["tag", *GROUP_HEADERS[1:]], _group_rows(summary.by_tag)))
    if summary.by_source:
        lines.append("")
        lines.append("By source:")
        lines.extend(_table(["source", *GROUP_HEADERS[1:]], _group_rows(summary.by_source)))

    lowest = _lowest(summary.items)
    if lowest:
        lines.append("")
        lines.append(f"Lowest-scoring items ({len(lowest)}):")
        for item in lowest:
            flag = " *" if item.score < summary.threshold else ""
            lines.append(f"  {_num(item.score)}  {item.name}{flag}")
    if summary.unjudged_ids:
        lines.append("")
        lines.append(f"Not judged: {len(summary.unjudged_ids)} item(s)")
    if summary.stale_ids:
        lines.append(
            f"  {len(summary.stale_ids)} of them have verdicts for an older judge input"
            " (question, reference, judge_notes or judge prompt changed): run judge again"
        )
    return "\n".join(lines) + "\n"


def _lowest(items: Sequence[ItemResult]) -> list[ItemResult]:
    return sorted(items, key=lambda item: (item.score, item.name))[:LOWEST_ITEMS]
