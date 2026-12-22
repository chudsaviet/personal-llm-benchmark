"""report.html: one self-contained page with inline CSS and JS and no network requests.

Every piece of text from the run goes through ``html.escape``. The page has a table of
all judged items that sorts by column, filters by text and by threshold, and expands
each row to show the question, reference, candidate answer and judge reasoning.
"""

from __future__ import annotations

from html import escape

from personal_llm_benchmark.scoring import GroupStats, ItemResult, Summary, model_line

_CSS = """
body { font-family: system-ui, sans-serif; margin: 2rem; color: #1d1d1f; background: #fff; }
h1 { font-size: 1.5rem; margin-bottom: 0.25rem; }
h2 { font-size: 1.15rem; margin-top: 2rem; }
.banner { background: #fff4e5; border: 1px solid #f0a33a; padding: 0.6rem 0.9rem;
          border-radius: 6px; font-weight: 600; }
.numbers { display: flex; gap: 2rem; flex-wrap: wrap; margin: 1rem 0; }
.numbers div { min-width: 9rem; }
.numbers .label { color: #6e6e73; font-size: 0.85rem; }
.numbers .value { font-size: 1.4rem; font-weight: 600; }
table { border-collapse: collapse; width: 100%; font-size: 0.92rem; }
th, td { border-bottom: 1px solid #e5e5ea; padding: 0.35rem 0.5rem; text-align: left;
         vertical-align: top; }
th { background: #f5f5f7; cursor: pointer; user-select: none; white-space: nowrap; }
th.sorted-asc::after { content: " \\25B2"; }
th.sorted-desc::after { content: " \\25BC"; }
td.num, th.num { text-align: right; font-variant-numeric: tabular-nums; }
tr.row { cursor: pointer; }
tr.row:hover { background: #fafafc; }
tr.below td.score { color: #b00020; font-weight: 600; }
tr.detail td { background: #fbfbfd; }
.detail-block { margin: 0.4rem 0 0.8rem; }
.detail-block .label { font-size: 0.8rem; color: #6e6e73; text-transform: uppercase;
                       letter-spacing: 0.04em; }
pre { white-space: pre-wrap; word-wrap: break-word; background: #f5f5f7; padding: 0.5rem;
      border-radius: 4px; margin: 0.2rem 0 0; font-family: ui-monospace, Menlo, monospace;
      font-size: 0.85rem; }
.controls { display: flex; gap: 1rem; align-items: center; margin: 1rem 0; flex-wrap: wrap; }
.controls input[type=text] { padding: 0.35rem 0.5rem; min-width: 16rem; }
.count { color: #6e6e73; font-size: 0.9rem; }
"""

_JS = """
(function () {
  var table = document.getElementById('items');
  var groups = Array.prototype.slice.call(table.tBodies);
  var filterText = document.getElementById('filter-text');
  var filterBelow = document.getElementById('filter-below');
  var counter = document.getElementById('filter-count');
  var sortState = { col: -1, dir: 1 };

  function cellValue(group, col) {
    var cell = group.querySelector('tr.row').cells[col];
    return cell.getAttribute('data-v');
  }

  // Unknown numbers (empty data-v) sort last in both directions.
  function compare(a, b, numeric, dir) {
    if (numeric) {
      var x = parseFloat(a), y = parseFloat(b);
      var xn = isNaN(x), yn = isNaN(y);
      if (xn || yn) return xn === yn ? 0 : (xn ? 1 : -1);
      return dir * (x - y);
    }
    return dir * a.localeCompare(b);
  }

  function applyFilter() {
    var text = filterText.value.trim().toLowerCase();
    var onlyBelow = filterBelow.checked;
    var shown = 0;
    groups.forEach(function (group) {
      var hay = group.getAttribute('data-search');
      var keep = (text === '' || hay.indexOf(text) !== -1) &&
                 (!onlyBelow || group.getAttribute('data-below') === '1');
      group.hidden = !keep;
      if (keep) shown += 1;
    });
    counter.textContent = shown + ' of ' + groups.length + ' items shown';
  }

  function sortBy(th, col) {
    var numeric = th.getAttribute('data-type') === 'num';
    var dir = (sortState.col === col) ? -sortState.dir : (numeric ? -1 : 1);
    sortState = { col: col, dir: dir };
    var sorted = groups.slice().sort(function (g1, g2) {
      return compare(cellValue(g1, col), cellValue(g2, col), numeric, dir);
    });
    sorted.forEach(function (group) { table.appendChild(group); });
    groups = sorted;
    Array.prototype.forEach.call(table.tHead.rows[0].cells, function (c) {
      c.classList.remove('sorted-asc', 'sorted-desc');
    });
    th.classList.add(dir === 1 ? 'sorted-asc' : 'sorted-desc');
  }

  Array.prototype.forEach.call(table.tHead.rows[0].cells, function (th, col) {
    th.addEventListener('click', function () { sortBy(th, col); applyFilter(); });
  });

  groups.forEach(function (group) {
    group.querySelector('tr.row').addEventListener('click', function () {
      var detail = group.querySelector('tr.detail');
      detail.hidden = !detail.hidden;
    });
  });

  filterText.addEventListener('input', applyFilter);
  filterBelow.addEventListener('change', applyFilter);
  applyFilter();
})();
"""

_COLUMNS = (
    ("Name", "text", False),
    ("Tags", "text", False),
    ("Source", "text", False),
    ("Score", "num", True),
    ("Spread", "num", True),
    ("Tokens", "num", True),
    ("Latency (s)", "num", True),
)


def _num(value: float | None, digits: int = 3) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


def _pct(value: float | None) -> str:
    return "n/a" if value is None else f"{value * 100:.1f}%"


def _v(value: float | None) -> str:
    """The value a column sorts by; empty for unknown, so unknowns sort last."""
    return "" if value is None else repr(float(value))


def _text_block(label: str, text: str | None) -> str:
    if text is None:
        return ""
    return (
        f'<div class="detail-block"><div class="label">{escape(label)}</div>'
        f"<pre>{escape(text)}</pre></div>"
    )


def _item_rows(item: ItemResult, threshold: float) -> str:
    below = item.score < threshold
    tags = ", ".join(item.tags)
    search = " ".join([item.name, tags, item.source, item.id]).lower()
    row_class = "row below" if below else "row"
    cells = [
        f'<td data-v="{escape(item.name.lower(), quote=True)}">{escape(item.name)}</td>',
        f'<td data-v="{escape(tags, quote=True)}">{escape(tags)}</td>',
        f'<td data-v="{escape(item.source.lower(), quote=True)}">{escape(item.source)}</td>',
        f'<td class="num score" data-v="{_v(item.score)}">{_num(item.score)}</td>',
        f'<td class="num" data-v="{_v(item.spread)}">{_num(item.spread)}</td>',
        f'<td class="num" data-v="{item.tokens}">{item.tokens}</td>',
        f'<td class="num" data-v="{_v(item.latency_s)}">{_num(item.latency_s, 1)}</td>',
    ]
    if item.truncated:
        samples = "not judged: cut off at max_tokens"
    else:
        samples = ", ".join(_num(s) for s in item.sample_scores)
    details = [
        f'<div class="detail-block"><div class="label">id</div><pre>{escape(item.id)}</pre></div>',
        f'<div class="detail-block"><div class="label">samples</div>'
        f"<pre>{escape(samples)}</pre></div>",
        _text_block("Context", item.context),
        _text_block("Question", item.question),
        _text_block("Reference answer", item.reference),
        _text_block("Candidate answer", item.candidate),
    ]
    for index, reasoning in enumerate(item.reasoning):
        details.append(_text_block(f"Judge reasoning, sample {index}", reasoning))
    return (
        f'<tbody data-below="{1 if below else 0}" data-search="{escape(search, quote=True)}">'
        f'<tr class="{row_class}">{"".join(cells)}</tr>'
        f'<tr class="detail" hidden><td colspan="{len(cells)}">{"".join(details)}</td></tr>'
        "</tbody>"
    )


def _group_table(title: str, groups: dict[str, GroupStats]) -> str:
    if not groups:
        return ""
    body = "".join(
        f"<tr><td>{escape(name)}</td>"
        f'<td class="num">{group.item_count}</td>'
        f'<td class="num">{_num(group.score)}</td>'
        f'<td class="num">{_pct(group.failure_rate)}</td>'
        f'<td class="num">{group.total_tokens}</td>'
        f'<td class="num">{_num(group.mean_latency_s, 1)}</td></tr>'
        for name, group in groups.items()
    )
    return (
        f"<h2>{escape(title)}</h2><table><thead><tr><th>name</th>"
        '<th class="num">items</th><th class="num">score</th>'
        '<th class="num">failure rate</th><th class="num">tokens</th>'
        '<th class="num">mean latency (s)</th></tr></thead>'
        f"<tbody>{body}</tbody></table>"
    )


def format_html(summary: Summary) -> str:
    """The run report as one self-contained HTML document."""
    title = f"Report: {summary.run.get('name', '?')}"
    parts: list[str] = [
        "<!DOCTYPE html>",
        '<html lang="en"><head><meta charset="utf-8">',
        '<meta name="viewport" content="width=device-width, initial-scale=1">',
        f"<title>{escape(title)}</title>",
        f"<style>{_CSS}</style>",
        "</head><body>",
        f"<h1>{escape(title)}</h1>",
    ]
    if summary.incomplete:
        parts.append(
            '<div class="banner">INCOMPLETE: '
            f"{summary.judged_items} of {summary.total_items} items judged "
            f"({_pct(summary.coverage)} coverage). Numbers cover judged items only.</div>"
        )
    parts.append('<div class="numbers">')
    for label, value in (
        ("Model", model_line(summary.run)),
        ("Score", _num(summary.score)),
        ("Std dev", _num(summary.score_stdev)),
        ("Failure rate", _pct(summary.failure_rate)),
        ("Judge", summary.judge_label),
        ("Threshold", str(summary.threshold)),
        ("Items judged", f"{summary.judged_items} / {summary.total_items}"),
        ("Tokens", str(summary.total_tokens)),
        ("Mean latency (s)", _num(summary.mean_latency_s, 1)),
    ):
        parts.append(
            f'<div><div class="label">{escape(label)}</div>'
            f'<div class="value">{escape(value)}</div></div>'
        )
    parts.append("</div>")

    parts.append(_group_table("By tag", summary.by_tag))
    parts.append(_group_table("By source", summary.by_source))

    parts.append("<h2>Items</h2>")
    parts.append(
        '<div class="controls">'
        '<input type="text" id="filter-text" placeholder="Filter by name, tag, source or id">'
        '<label><input type="checkbox" id="filter-below"> only below threshold</label>'
        '<span class="count" id="filter-count"></span></div>'
    )
    headers = "".join(
        f'<th data-type="{kind}"{' class="num"' if numeric else ""}>{escape(label)}</th>'
        for label, kind, numeric in _COLUMNS
    )
    parts.append(f'<table id="items"><thead><tr>{headers}</tr></thead>')
    parts.extend(_item_rows(item, summary.threshold) for item in summary.items)
    parts.append("</table>")

    if summary.unjudged_ids:
        parts.append(f"<h2>Not judged ({len(summary.unjudged_ids)})</h2><pre>")
        parts.append(escape("\n".join(summary.unjudged_ids)))
        parts.append("</pre>")

    parts.append(f"<script>{_JS}</script>")
    parts.append("</body></html>\n")
    return "\n".join(parts)
