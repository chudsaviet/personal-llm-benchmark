"""report.md: the summary numbers plus every item below the failure threshold."""

from __future__ import annotations

from personal_llm_benchmark.scoring import GroupStats, ItemResult, Summary, model_line


def _num(value: float | None, digits: int = 3) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


def _pct(value: float | None) -> str:
    return "n/a" if value is None else f"{value * 100:.1f}%"


def _fence(text: str) -> str:
    """A fenced block long enough that the text cannot close it early."""
    longest = 0
    run = 0
    for char in text:
        run = run + 1 if char == "`" else 0
        longest = max(longest, run)
    marker = "`" * max(3, longest + 1)
    return f"{marker}text\n{text.rstrip()}\n{marker}"


def _inline(text: str) -> str:
    """Text on one line, so a newline cannot end a heading or a list item early."""
    return " ".join(text.split())


def _cell(text: str) -> str:
    return _inline(text).replace("|", "\\|")


def _group_table(title: str, groups: dict[str, GroupStats]) -> list[str]:
    if not groups:
        return []
    lines = [
        f"## {title}",
        "",
        "| name | items | score | failure rate | tokens | mean latency (s) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, group in groups.items():
        lines.append(
            f"| {_cell(name)} | {group.item_count} | {_num(group.score)} | "
            f"{_pct(group.failure_rate)} | {group.total_tokens} | "
            f"{_num(group.mean_latency_s, 1)} |"
        )
    lines.append("")
    return lines


def _item_section(item: ItemResult, threshold: float) -> list[str]:
    if item.truncated:
        basis = "not judged: cut off at max_tokens"
    else:
        samples = ", ".join(_num(s) for s in item.sample_scores)
        basis = f"samples: {samples}; spread {_num(item.spread)}"
    lines = [
        f"### {_inline(item.name)}",
        "",
        f"- id: `{item.id}`",
        f"- score: {_num(item.score)} ({basis})",
        f"- source: {_inline(item.source)}",
    ]
    if item.tags:
        lines.append(f"- tags: {_inline(', '.join(item.tags))}")
    lines.append("")
    if item.context:
        lines += ["**Context**", "", _fence(item.context), ""]
    lines += ["**Question**", "", _fence(item.question), ""]
    lines += ["**Reference answer**", "", _fence(item.reference), ""]
    lines += ["**Candidate answer**", "", _fence(item.candidate), ""]
    for index, reasoning in enumerate(item.reasoning):
        lines += [f"**Judge reasoning, sample {index}**", "", _fence(reasoning), ""]
    return lines


def format_markdown(summary: Summary) -> str:
    """The run report as Markdown."""
    lines: list[str] = [f"# Report: {_inline(str(summary.run.get('name', '?')))}", ""]
    if summary.incomplete:
        lines += [
            f"**INCOMPLETE:** {summary.judged_items} of {summary.total_items} items judged "
            f"({_pct(summary.coverage)}). Numbers cover judged items only.",
            "",
        ]
    lines += [
        "## Overall",
        "",
        f"- Model: {_inline(model_line(summary.run))}",
        f"- Judge: {_inline(summary.judge_label)}",
        f"- Failure threshold: {summary.threshold}",
        f"- Score: {_num(summary.score)}",
        f"- Score standard deviation: {_num(summary.score_stdev)}",
        f"- Failure rate: {_pct(summary.failure_rate)}",
        f"- Items: {summary.judged_items} judged of {summary.total_items}",
        f"- Tokens: {summary.total_tokens}",
        f"- Mean latency: {_num(summary.mean_latency_s, 1)} s",
        "",
    ]
    lines += _group_table("By tag", summary.by_tag)
    lines += _group_table("By source", summary.by_source)

    low = sorted(
        (item for item in summary.items if item.score < summary.threshold),
        key=lambda item: (item.score, item.name),
    )
    lines += [f"## Items below the threshold ({len(low)})", ""]
    if not low:
        lines += ["None.", ""]
    for item in low:
        lines += _item_section(item, summary.threshold)
    if summary.unjudged_ids:
        lines += [f"## Not judged ({len(summary.unjudged_ids)})", ""]
        lines += [f"- `{item_id}`" for item_id in summary.unjudged_ids]
        lines.append("")
    return "\n".join(lines)
