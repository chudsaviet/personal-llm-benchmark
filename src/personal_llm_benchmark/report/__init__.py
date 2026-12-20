"""Reports: terminal text, report.md, a self-contained report.html, summary.json and CSVs."""

from __future__ import annotations

import json
from pathlib import Path

from personal_llm_benchmark.report.csv_export import format_groups_csv, format_items_csv
from personal_llm_benchmark.report.html import format_html
from personal_llm_benchmark.report.markdown import format_markdown
from personal_llm_benchmark.report.terminal import format_terminal
from personal_llm_benchmark.scoring import Summary
from personal_llm_benchmark.store import RunDir

__all__ = [
    "format_groups_csv",
    "format_html",
    "format_items_csv",
    "format_markdown",
    "format_terminal",
    "write_reports",
]

REPORT_MD = "report.md"
REPORT_HTML = "report.html"
SUMMARY_JSON = "summary.json"
ITEMS_CSV = "items.csv"
GROUPS_CSV = "groups.csv"


def write_reports(run: RunDir, summary: Summary) -> None:
    """Write report.md, report.html, summary.json, items.csv and groups.csv into the run directory.

    Existing files are replaced, so reports can be regenerated after more judging.
    """
    run.path.mkdir(parents=True, exist_ok=True)
    _write_text(run.path / REPORT_MD, format_markdown(summary))
    _write_text(run.path / REPORT_HTML, format_html(summary))
    _write_text(run.path / SUMMARY_JSON, _json_text(summary))
    _write_text(run.path / ITEMS_CSV, format_items_csv(summary))
    _write_text(run.path / GROUPS_CSV, format_groups_csv(summary))


def _json_text(summary: Summary) -> str:
    return json.dumps(summary.to_dict(), indent=2, ensure_ascii=False) + "\n"


def _write_text(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as handle:
        handle.write(text)
        handle.flush()
    tmp.replace(path)
