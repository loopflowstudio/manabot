"""Policy-by-category competency heat matrix for the tactics suite.

Scores any mix of baselines (`random`, `heuristic`, `flat_mc`) and checkpoints on
one worker pool and renders a deterministic Markdown table, JSON payload, and
self-contained HTML heat map (`matrix.html`) with per-cell position drill-down.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from html import escape
import json
from pathlib import Path

from manabot.infra.files import atomic_json, exclusive_file_lock
from manabot.policy.protocol import BackendName
from manabot.tactics.admission import Suite
from manabot.tactics.calibration import read_cohort
from manabot.tactics.position import Category, Subset
from manabot.tactics.run import (
    Aggregate,
    PositionResult,
    SolverSpec,
    SuiteResult,
    lost_hands,
    result_payload,
    score_suites,
)


@dataclass(frozen=True)
class MatrixEntry:
    """One labeled solver row in a policy-by-category matrix."""

    label: str
    solver: SolverSpec
    group: str | None = None


@dataclass(frozen=True)
class MatrixRow:
    """Scored suite outcome for one labeled policy."""

    label: str
    group: str | None
    score: SuiteResult


@dataclass(frozen=True)
class MatrixResult:
    """Policies scored over the same admitted tactics suite."""

    suite_identity: str
    subset: Subset
    categories: tuple[Category, ...]
    rows: tuple[MatrixRow, ...]

    @property
    def has_failures(self) -> bool:
        return any(row.score.failures for row in self.rows)


def parse_solver_spec(value: str) -> SolverSpec:
    """Parse `random`, `heuristic`, `flat_mc`, or `checkpoint:<path>`."""
    if value in ("random", "heuristic", "flat_mc"):
        return value
    kind, _, raw_path = value.partition(":")
    if kind == "checkpoint" and raw_path:
        path = Path(raw_path)
        if not path.is_file():
            raise ValueError(f"no checkpoint file at {path}")
        return path
    raise ValueError("choose random, heuristic, flat_mc, or checkpoint:<path>")


def parse_matrix_entry(value: str) -> MatrixEntry:
    """Parse `<solver>` or `<label>=<solver>` into a labeled matrix entry."""
    if "=" in value:
        raw_label, _, raw_solver = value.partition("=")
        label = raw_label.strip()
        if not label:
            raise ValueError(f"empty matrix label in {value!r}")
        solver = parse_solver_spec(raw_solver.strip())
    else:
        solver = parse_solver_spec(value.strip())
        label = solver.stem if isinstance(solver, Path) else str(solver)
    group = "baseline" if isinstance(solver, str) else "checkpoint"
    return MatrixEntry(label=label, solver=solver, group=group)


def cohort_entries(cohort_path: Path) -> tuple[MatrixEntry, ...]:
    """Load calibration cohort rows as labeled matrix entries."""
    cohort = read_cohort(cohort_path)
    return tuple(
        MatrixEntry(
            label=row.label,
            solver=cohort_path.parent / row.checkpoint,
            group=row.group,
        )
        for row in cohort
    )


def score_matrix(
    suite: Suite,
    entries: Sequence[MatrixEntry],
    *,
    workers: int,
    backend: BackendName = "torch",
) -> MatrixResult:
    """Score every matrix entry on one shared worker pool."""
    if not entries:
        raise ValueError("matrix requires at least one solver or checkpoint")
    labels = [entry.label for entry in entries]
    if len(set(labels)) != len(labels):
        raise ValueError("matrix policy labels must be unique")
    scores = score_suites(
        suite,
        tuple(entry.solver for entry in entries),
        workers=workers,
        backend=backend,
    )
    categories = tuple(sorted({entry.position.category for entry in suite.positions}))
    rows = tuple(
        MatrixRow(entry.label, entry.group, score)
        for entry, score in zip(entries, scores, strict=True)
    )
    return MatrixResult(suite.identity, suite.subset, categories, rows)


def _format_cell(summary: Aggregate | None, *, failed: bool) -> str:
    if failed:
        return "failed"
    if summary is None:
        return "—"
    if summary.trials == summary.positions:
        return f"{summary.rate:.0%} ({summary.solved}/{summary.trials})"
    return f"{summary.rate:.1%}"


def render_matrix_markdown(result: MatrixResult) -> str:
    """Render a Markdown policy × category solve-rate table."""
    positions = len(result.rows[0].score.positions) if result.rows else 0
    lines = [
        "# Tactics heat matrix",
        "",
        "Fast training feedback and competency diagnosis. "
        "Use paired tournaments for release and promotion decisions.",
        "",
        f"{len(result.rows)} policies · {positions} positions · "
        f"subset `{result.subset}` · suite `{result.suite_identity}`",
        "",
    ]
    headers = ["Policy", "Overall", *result.categories]
    align = ["---", "---:", *("---:" for _ in result.categories)]
    lines.append(f"| {' | '.join(headers)} |")
    lines.append(f"| {' | '.join(align)} |")
    for row in result.rows:
        overall_failed = bool(row.score.failures) and row.score.overall is None
        cells = [
            row.label,
            _format_cell(row.score.overall, failed=overall_failed),
        ]
        for category in result.categories:
            cat_failed = any(
                pos.category == category and pos.failed is not None
                for pos in row.score.positions
            )
            cells.append(
                _format_cell(row.score.categories.get(category), failed=cat_failed)
            )
        lines.append(f"| {' | '.join(cells)} |")
    for row in result.rows:
        if row.score.failures:
            lines.extend(("", f"### {row.label} failures", ""))
            lines.extend(
                f"- `{pos.position}` — {pos.failed}" for pos in row.score.failures
            )
    return "\n".join(lines) + "\n"


def _heat_colors(rate: float | None) -> tuple[str, str]:
    """Map solve rate in [0, 1] to (background, foreground) hex in Sepia Etude."""
    if rate is None:
        return ("#ece6da", "#7c7265")
    clamped = max(0.0, min(1.0, rate))
    # Piecewise linear interpolation:
    # 0.0 -> warm clay (#f2ddd4), 0.5 -> parchment amber (#f1e3b4), 1.0 -> forest sage (#2f6e4e)
    stops: tuple[tuple[float, tuple[int, int, int]], ...] = (
        (0.0, (242, 221, 212)),
        (0.5, (241, 227, 180)),
        (1.0, (47, 110, 78)),
    )
    if clamped <= 0.5:
        t = clamped / 0.5
        c0, c1 = stops[0][1], stops[1][1]
    else:
        t = (clamped - 0.5) / 0.5
        c0, c1 = stops[1][1], stops[2][1]
    r = round(c0[0] + (c1[0] - c0[0]) * t)
    g = round(c0[1] + (c1[1] - c0[1]) * t)
    b = round(c0[2] + (c1[2] - c0[2]) * t)
    luminance = (0.299 * r + 0.587 * g + 0.114 * b) / 255.0
    fg = "#f9f6ef" if luminance < 0.54 else "#241d16"
    return (f"#{r:02x}{g:02x}{b:02x}", fg)


def _cell_positions_payload(
    positions: tuple[PositionResult, ...],
) -> list[dict[str, object]]:
    return [
        {
            "position": pos.position,
            "band": pos.band,
            "solved": pos.solved,
            "trials": len(pos.deals),
            "rate": pos.rate,
            "failed": pos.failed,
            "lost_hand": lost_hands(pos)
            if pos.villain_hidden_cards is not None
            else None,
        }
        for pos in positions
    ]


def _matrix_ui_payload(result: MatrixResult) -> dict[str, object]:
    categories = list(result.categories)
    category_counts: dict[str, int] = {}
    if result.rows:
        for category in categories:
            category_counts[category] = sum(
                1 for pos in result.rows[0].score.positions if pos.category == category
            )
    rows_data: list[dict[str, object]] = []
    for row in result.rows:
        overall = row.score.overall
        cells: dict[str, dict[str, object]] = {}
        for category in categories:
            summary = row.score.categories.get(category)
            cat_positions = tuple(
                pos for pos in row.score.positions if pos.category == category
            )
            bg, fg = _heat_colors(summary.rate if summary is not None else None)
            cells[category] = {
                "rate": summary.rate if summary is not None else None,
                "solved": summary.solved if summary is not None else 0,
                "trials": summary.trials if summary is not None else 0,
                "positions": summary.positions if summary is not None else 0,
                "bg": bg,
                "fg": fg,
                "details": _cell_positions_payload(cat_positions),
            }
        ov_bg, ov_fg = _heat_colors(overall.rate if overall is not None else None)
        rows_data.append(
            {
                "label": row.label,
                "group": row.group or "",
                "solver": row.score.solver,
                "overall": {
                    "rate": overall.rate if overall is not None else None,
                    "solved": overall.solved if overall is not None else 0,
                    "trials": overall.trials if overall is not None else 0,
                    "positions": overall.positions if overall is not None else 0,
                    "bg": ov_bg,
                    "fg": ov_fg,
                    "details": _cell_positions_payload(row.score.positions),
                },
                "cells": cells,
                "failures": len(row.score.failures),
            }
        )
    return {
        "suite_identity": result.suite_identity,
        "subset": result.subset,
        "categories": categories,
        "category_counts": category_counts,
        "rows": rows_data,
    }


def render_matrix_html(result: MatrixResult) -> str:
    """Render a self-contained Sepia Etude HTML heat matrix with drill-down."""
    positions = len(result.rows[0].score.positions) if result.rows else 0
    # Prevent closing script tag inside embedded JSON.
    ui_json = json.dumps(_matrix_ui_payload(result)).replace("</", "<\\/")
    subtitle = (
        f"{len(result.rows)} policies · {positions} positions · "
        f"subset {result.subset} · suite {result.suite_identity[:12]}"
    )
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Tactics Heat Matrix — {escape(result.subset)}</title>
<style>
  :root {{
    --bg: #f6f1e6;
    --surface: #fbf8f1;
    --ink: #241d16;
    --muted: #6c6154;
    --rule: #ddd2be;
    --accent: #2f6e4e;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    padding: 24px 28px 40px;
    background: var(--bg);
    color: var(--ink);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", system-ui, sans-serif;
    line-height: 1.45;
  }}
  header {{
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: flex-end;
    gap: 12px 20px;
    margin-bottom: 18px;
    border-bottom: 1px solid var(--rule);
    padding-bottom: 14px;
  }}
  h1 {{
    margin: 0 0 4px;
    font-size: 22px;
    font-weight: 650;
    letter-spacing: -0.01em;
  }}
  .meta {{ color: var(--muted); font-size: 13px; }}
  .caveat {{
    margin-top: 6px;
    font-size: 12.5px;
    color: var(--muted);
  }}
  .controls {{
    display: flex;
    align-items: center;
    gap: 12px;
  }}
  button {{
    appearance: none;
    border: 1px solid var(--rule);
    background: var(--surface);
    color: var(--ink);
    padding: 6px 12px;
    border-radius: 6px;
    font-size: 13px;
    font-weight: 500;
    cursor: pointer;
  }}
  button:hover {{ border-color: #b7a88e; background: #f2eadb; }}
  .legend {{
    display: inline-flex;
    align-items: center;
    gap: 6px;
    font-size: 12px;
    color: var(--muted);
  }}
  .swatch {{
    width: 96px;
    height: 11px;
    border-radius: 999px;
    background: linear-gradient(90deg, #f2ddd4 0%, #f1e3b4 50%, #2f6e4e 100%);
    border: 1px solid rgba(36, 29, 22, 0.14);
  }}
  .table-wrap {{
    overflow-x: auto;
    background: var(--surface);
    border: 1px solid var(--rule);
    border-radius: 10px;
    box-shadow: 0 1px 2px rgba(36, 29, 22, 0.04);
  }}
  table {{
    border-collapse: collapse;
    width: 100%;
    font-variant-numeric: tabular-nums;
  }}
  th, td {{
    border-bottom: 1px solid var(--rule);
    border-right: 1px solid var(--rule);
    padding: 7px 9px;
    text-align: center;
    font-size: 12.5px;
    white-space: nowrap;
  }}
  th:last-child, td:last-child {{ border-right: none; }}
  tr:last-child td, tr:last-child th {{ border-bottom: none; }}
  thead th {{
    background: #efe8d8;
    color: var(--ink);
    font-weight: 600;
    position: sticky;
    top: 0;
    z-index: 2;
  }}
  th.row-head {{
    text-align: left;
    background: #f5efe2;
    position: sticky;
    left: 0;
    z-index: 1;
    min-width: 155px;
    font-weight: 600;
  }}
  thead th.row-head {{ z-index: 3; background: #efe8d8; }}
  tr.group-sep td, tr.group-sep th {{ border-top: 2px solid #bfb29a; }}
  td.cell {{
    cursor: pointer;
    transition: filter 100ms ease;
    min-width: 78px;
  }}
  td.cell:hover {{ filter: brightness(0.95); outline: 2px solid var(--ink); outline-offset: -2px; }}
  td.cell.selected {{ outline: 2px solid var(--ink); outline-offset: -2px; }}
  td.overall {{ border-right: 2px solid #bfb29a; font-weight: 650; }}
  .pct {{ display: block; font-weight: 600; font-size: 13px; }}
  .frac {{ display: block; font-size: 11px; opacity: 0.85; }}
  .cat-count {{ display: block; font-size: 11px; font-weight: 400; color: var(--muted); }}
  #detail {{
    margin-top: 18px;
    background: var(--surface);
    border: 1px solid var(--rule);
    border-radius: 10px;
    padding: 14px 18px;
    display: none;
  }}
  #detail.open {{ display: block; }}
  #detail h2 {{ margin: 0 0 8px; font-size: 15px; }}
  #detail table {{ width: 100%; border: 1px solid var(--rule); border-radius: 6px; }}
  #detail th, #detail td {{ text-align: left; font-size: 12.5px; padding: 6px 10px; }}
  .pill {{
    display: inline-block;
    padding: 1px 7px;
    border-radius: 999px;
    font-size: 11.5px;
    font-weight: 600;
  }}
  .pill.ok {{ background: #d6eadf; color: #1b4d33; }}
  .pill.miss {{ background: #f2d9cf; color: #6e2612; }}
  .pill.fail {{ background: #e8d5f2; color: #4c1d6b; }}
</style>
</head>
<body>
<header>
  <div>
    <h1>Tactics Competency Heat Matrix</h1>
    <div class="meta">{escape(subtitle)}</div>
    <div class="caveat">Fast competency diagnostic only; use paired tournaments for release and promotion decisions. Click any cell to inspect individual positions.</div>
  </div>
  <div class="controls">
    <div class="legend"><span>0%</span><span class="swatch"></span><span>100%</span></div>
    <button id="transpose-btn" type="button">Transpose (Categories × Policies)</button>
  </div>
</header>
<div class="table-wrap" id="matrix-wrap"></div>
<section id="detail"></section>
<script>
const DATA = {ui_json};
let transposed = false;
let selected = null;

function fmtPct(rate) {{
  if (rate === null || rate === undefined) return "—";
  return (rate * 100).toFixed(rate > 0 && rate < 0.1 ? 1 : 0) + "%";
}}

function fmtFrac(cell) {{
  if (cell.trials === 0) return "—";
  if (cell.trials === cell.positions) return `${{cell.solved}}/${{cell.trials}}`;
  return `${{cell.solved}}/${{cell.trials}}t`;
}}

function niceName(cat) {{
  return cat === "overall" ? "Overall" : cat.replaceAll("_", " ");
}}

function esc(s) {{
  return String(s).replace(/[&<>"']/g, c => ({{'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}}[c]));
}}

function showDetail(rowIdx, cat) {{
  selected = {{ rowIdx, cat }};
  render();
  const row = DATA.rows[rowIdx];
  const cell = cat === "overall" ? row.overall : row.cells[cat];
  const el = document.getElementById("detail");
  const hasHidden = cell.details.some(d => d.lost_hand !== null);
  let html = `<h2>${{esc(row.label)}} · ${{esc(niceName(cat))}} — ${{fmtPct(cell.rate)}} (${{fmtFrac(cell)}})</h2>`;
  html += `<table><thead><tr><th>Position</th><th>Band</th><th>Result</th>${{hasHidden ? "<th>Lost hand</th>" : ""}}</tr></thead><tbody>`;
  for (const d of cell.details) {{
    let pill;
    if (d.failed) pill = `<span class="pill fail">failed: ${{esc(d.failed)}}</span>`;
    else if (d.rate === 1) pill = `<span class="pill ok">solved</span>`;
    else if (d.rate === 0) pill = `<span class="pill miss">missed</span>`;
    else pill = `<span class="pill ${{d.rate >= 0.5 ? "ok" : "miss"}}">${{fmtPct(d.rate)}} (${{d.solved}}/${{d.trials}})</span>`;
    html += `<tr><td><code>${{esc(d.position)}}</code></td><td>${{esc(d.band)}}</td><td>${{pill}}</td>${{hasHidden ? `<td>${{esc(d.lost_hand || "—")}}</td>` : ""}}</tr>`;
  }}
  html += `</tbody></table>`;
  el.innerHTML = html;
  el.classList.add("open");
}}

function render() {{
  const wrap = document.getElementById("matrix-wrap");
  const cols = ["overall", ...DATA.categories];
  const totalPos = DATA.rows.length ? DATA.rows[0].overall.positions : 0;
  let html = "<table><thead><tr>";
  if (!transposed) {{
    html += `<th class="row-head">Policy</th>`;
    for (const c of cols) {{
      const n = c === "overall" ? totalPos : DATA.category_counts[c];
      html += `<th class="${{c === "overall" ? "overall" : ""}}">${{esc(niceName(c))}}<span class="cat-count">${{n}}</span></th>`;
    }}
    html += "</tr></thead><tbody>";
    let prevGroup = null;
    DATA.rows.forEach((row, rIdx) => {{
      const sep = prevGroup !== null && row.group !== prevGroup ? " group-sep" : "";
      prevGroup = row.group;
      html += `<tr class="${{sep}}"><th class="row-head">${{esc(row.label)}}</th>`;
      for (const c of cols) {{
        const cell = c === "overall" ? row.overall : row.cells[c];
        const isSel = selected && selected.rowIdx === rIdx && selected.cat === c ? " selected" : "";
        html += `<td class="cell${{c === "overall" ? " overall" : ""}}${{isSel}}" style="background:${{cell.bg}};color:${{cell.fg}}" onclick="showDetail(${{rIdx}}, '${{c}}')">` +
          `<span class="pct">${{fmtPct(cell.rate)}}</span><span class="frac">${{fmtFrac(cell)}}</span></td>`;
      }}
      html += "</tr>";
    }});
  }} else {{
    html += `<th class="row-head">Category</th>`;
    for (const row of DATA.rows) {{
      html += `<th>${{esc(row.label)}}</th>`;
    }}
    html += "</tr></thead><tbody>";
    for (const c of cols) {{
      const n = c === "overall" ? totalPos : DATA.category_counts[c];
      const sep = c === DATA.categories[0] ? " group-sep" : "";
      html += `<tr class="${{sep}}"><th class="row-head">${{esc(niceName(c))}} <span class="cat-count" style="display:inline">(${{n}})</span></th>`;
      DATA.rows.forEach((row, rIdx) => {{
        const cell = c === "overall" ? row.overall : row.cells[c];
        const isSel = selected && selected.rowIdx === rIdx && selected.cat === c ? " selected" : "";
        html += `<td class="cell${{isSel}}" style="background:${{cell.bg}};color:${{cell.fg}}" onclick="showDetail(${{rIdx}}, '${{c}}')">` +
          `<span class="pct">${{fmtPct(cell.rate)}}</span><span class="frac">${{fmtFrac(cell)}}</span></td>`;
      }});
      html += "</tr>";
    }}
  }}
  html += "</tbody></table>";
  wrap.innerHTML = html;
}}

document.getElementById("transpose-btn").addEventListener("click", () => {{
  transposed = !transposed;
  document.getElementById("transpose-btn").textContent = transposed
    ? "Transpose (Policies × Categories)"
    : "Transpose (Categories × Policies)";
  render();
}});
render();
</script>
</body>
</html>
"""


def matrix_payload(result: MatrixResult) -> dict[str, object]:
    """Structured JSON payload for a scored policy-by-category matrix."""
    return {
        "suite_identity": result.suite_identity,
        "subset": result.subset,
        "categories": list(result.categories),
        "rows": [
            {
                "label": row.label,
                "group": row.group,
                "score": result_payload(row.score),
            }
            for row in result.rows
        ],
    }


def write_matrix(out: Path, result: MatrixResult) -> str:
    """Write `report.md`, `results.json`, and `matrix.html` atomically."""
    report = render_matrix_markdown(result)
    html_page = render_matrix_html(result)
    payload = matrix_payload(result)
    out.mkdir(parents=True, exist_ok=True)
    with exclusive_file_lock(out / ".tactics.lock"):
        (out / "report.md").write_text(report)
        (out / "matrix.html").write_text(html_page)
        atomic_json(out / "results.json", payload)
    return report
