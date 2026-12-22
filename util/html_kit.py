"""Shared HTML/image primitives for every report generator in the repo.

The single HTML kit. Consolidates: HTML escaping, base64 image embedding,
``contenteditable`` fields with ``localStorage`` autosave, metric tables with
best-cell highlighting, the hierarchy-ladder chips, legend/swatch rows, callout
boxes, box+mask overlay rendering, and the shared stylesheets.

Two page chromes:

- :func:`page` — centred single-column report (eval/result reports). Pass a
  ``store_key`` so the report's editable notes live under a distinct
  ``localStorage`` namespace; ``extra_css`` appends page-specific styles.
- :func:`render_page` — sidebar+main dataset-QA report (per-dataset demos).

One autosave semantic everywhere (:func:`autosave_js`): notes persist via
``innerHTML`` into a single JSON blob per ``store_key`` — ``innerHTML`` (not
``textContent``) so rich editable blocks (e.g. an ``<h1>`` inside an editable
wrapper) survive a restore; text typed into a note is entity-escaped by
contenteditable itself.
"""
from __future__ import annotations

import base64
import html
import io
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageDraw

# Box/mask palette — shared so every report colours "original" vs "refined" the
# same way (red = original LLM box, green = refined box/primary mask, blue =
# extra crowd instances, yellow = LLM anchor).
LLM_COLOR = (235, 64, 52)
REF_COLOR = (60, 220, 90)
SIB_COLOR = (90, 170, 255)
ANCHOR_COLOR = (255, 210, 0)
TIGHT_COLOR = (220, 0, 0)
EXPAND_COLOR = (255, 165, 0)


# --------------------------------------------------------------------------- #
# Escaping + images
# --------------------------------------------------------------------------- #
def esc(s) -> str:
    """HTML-escape a data-derived value before interpolating it into a report."""
    return html.escape(str(s if s is not None else ""))


def _resize(img: Image.Image, max_w: int | None) -> Image.Image:
    if max_w is not None and img.width > max_w:
        h = round(img.height * max_w / img.width)
        img = img.resize((max_w, h))
    return img


def b64_png(img: Image.Image, max_w: int | None = None) -> str:
    """Return a ``data:image/png;base64,...`` URI for ``img`` (optionally shrunk)."""
    buf = io.BytesIO()
    _resize(img, max_w).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def b64_jpeg(img: Image.Image, max_w: int | None = None, quality: int = 82) -> str:
    """Return a ``data:image/jpeg;base64,...`` URI (smaller for photo crops)."""
    buf = io.BytesIO()
    _resize(img.convert("RGB"), max_w).save(buf, format="JPEG", quality=quality)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def fig_to_b64(fig, dpi: int = 110) -> str:
    """Render a matplotlib figure to a ``data:image/png`` URI and close it."""
    import matplotlib.pyplot as plt  # deferred — most kit users never need it

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def img_to_b64(
    img: Image.Image,
    max_size: int = 224,
    bboxes: Sequence[Sequence[float]] | None = None,
    bbox_color: str = "#ffcc00",
    bbox_width: int = 3,
    quality: int = 85,
) -> str:
    """Thumbnail and base64-encode an image, optionally overlaying COCO bboxes.

    ``bboxes`` entries are ``[x, y, w, h]`` in original-image pixel space.
    Returns the *raw* base64 payload (no ``data:`` prefix) — the dataset-QA
    reports build their own ``src`` attributes.
    """
    img = img.convert("RGB").copy()
    if bboxes:
        draw = ImageDraw.Draw(img)
        for box in bboxes:
            x, y, w, h = box
            draw.rectangle([x, y, x + w, y + h], outline=bbox_color, width=bbox_width)
    img.thumbnail((max_size, max_size), Image.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    return base64.b64encode(buf.getvalue()).decode()


# --------------------------------------------------------------------------- #
# Box / mask overlay rendering
# --------------------------------------------------------------------------- #
def overlay_mask(img: Image.Image, mask: np.ndarray, color, alpha: float = 0.45) -> Image.Image:
    arr = np.array(img.convert("RGB")).astype(np.float32)
    arr[mask] = arr[mask] * (1 - alpha) + np.array(color, dtype=np.float32) * alpha
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


def draw_box(draw: ImageDraw.ImageDraw, box, color, width: int, label: str | None = None) -> None:
    draw.rectangle(list(box), outline=color, width=width)
    if label:
        x0, y0 = box[0], box[1]
        draw.text((x0 + 2, max(0, y0 - 12)), label, fill=color)


# --------------------------------------------------------------------------- #
# HTML fragments
# --------------------------------------------------------------------------- #
def editable(text, fid: str, *, tag: str = "span", cls: str = "") -> str:
    """A ``contenteditable`` element autosaved to ``localStorage`` (see :func:`page`)."""
    return (f'<{tag} class="edit {cls}" contenteditable="true" '
            f'data-k="{esc(fid)}">{esc(text)}</{tag}>')


def ladder_html(hierarchy) -> str:
    """Render ``[(label, conf|None), ...]`` broadest→finest as arrow-joined chips."""
    parts = []
    for lbl, conf in hierarchy:
        chip = esc(lbl) + (f' <span class="conf">{conf:.2f}</span>' if conf is not None else "")
        parts.append(f'<span class="chip">{chip}</span>')
    return '<span class="arrow"> → </span>'.join(parts)


def callout(body_html: str) -> str:
    return f'<div class="callout">{body_html}</div>'


def details(summary: str, body_html: str, *, open: bool = False) -> str:
    """A collapsible "how it works" block (open by default if ``open``)."""
    attr = " open" if open else ""
    return f'<details class="how"{attr}><summary>{esc(summary)}</summary>{body_html}</details>'


def swatch(color, label: str) -> str:
    return f"<span><span class='swatch' style='background:rgb{tuple(color)}'></span>{esc(label)}</span>"


def legend(items: list[str]) -> str:
    return "<div class='legend'>" + "".join(items) + "</div>"


def sidenav(items: list[tuple[str, str]], *, title: str = "Sections") -> str:
    """Fixed left-hand navigation: ``items`` is ``[(href, label), ...]``.

    Hidden below ~1300px wide (see CSS) so it never overlaps the centred
    content on narrow screens — keep a top nav as the fallback there.
    """
    links = "".join(f'<a href="{esc(href)}">{esc(label)}</a>' for href, label in items)
    return f'<nav class="sidenav"><div class="sidenav-title">{esc(title)}</div>{links}</nav>'


def metrics_table(
    metrics: dict[str, dict[str, float | None]],
    *,
    fmt: Callable[[str, float], str] = lambda k, v: f"{v:.4f}",
    lower_better: Callable[[str], bool] = lambda k: False,
    highlight: Callable[[str], bool] = lambda k: True,
    row_header: str = "metric",
) -> str:
    """Metric-rows × model-columns table with best-cell highlighting.

    ``metrics`` maps column label → ``{metric_key: value}`` (``None`` renders
    as an em-dash). Column order follows dict insertion; row order is the
    first-seen union of metric keys. The best cell per row gets
    ``class='best'`` — the min when ``lower_better(key)``, else the max —
    but only for keys where ``highlight(key)`` (descriptive rows like counts
    or thresholds should opt out) and when there is more than one column.
    Callers own the formatting/direction policy via the three callables.
    """
    columns = list(metrics.keys())
    keys: list[str] = []
    for col in columns:
        for k in metrics[col]:
            if k not in keys:
                keys.append(k)
    head = "".join(f"<th>{esc(c)}</th>" for c in columns)
    rows = []
    for k in keys:
        vals = {c: metrics[c].get(k) for c in columns}
        numeric = [v for v in vals.values() if v is not None]
        best = None
        if numeric and highlight(k) and len(columns) > 1:
            best = min(numeric) if lower_better(k) else max(numeric)
        cells = []
        for c in columns:
            v = vals[c]
            if v is None:
                cells.append("<td>—</td>")
            else:
                cls = " class='best'" if (best is not None and v == best) else ""
                cells.append(f"<td{cls}>{fmt(k, v)}</td>")
        rows.append(f"<tr><th class='metric'>{esc(k)}</th>{''.join(cells)}</tr>")
    return (
        f"<table class='metrics'><thead><tr><th>{esc(row_header)}</th>{head}</tr></thead>"
        f"<tbody>{''.join(rows)}</tbody></table>"
    )


# --------------------------------------------------------------------------- #
# Dataset-QA report page (sidebar + main)
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Section:
    """One <h2>-prefixed block of a report page (rendered after the subtitle)."""

    anchor: str
    title: str
    body_html: str


def pick_sample_indices(n_total: int, n_want: int) -> list[int]:
    """Evenly-spaced (deterministic) indices across ``[0, n_total)``."""
    if n_total <= n_want:
        return list(range(n_total))
    step = n_total / n_want
    return [int(i * step) for i in range(n_want)]


def stats_table(rows: Sequence[tuple[str, object]]) -> str:
    """Two-column key/value table (``<table class="stats">``)."""
    body = "\n".join(
        f"<tr><th>{esc(k)}</th><td>{esc(v)}</td></tr>" for k, v in rows
    )
    return f'<table class="stats"><tbody>{body}</tbody></table>'


def image_grid(cards_html: Sequence[str]) -> str:
    return f'<div class="grid">{"".join(cards_html)}</div>'


# --------------------------------------------------------------------------- #
# Page wrapper
# --------------------------------------------------------------------------- #
_CSS = """
body { max-width: 1100px; margin: 0 auto; padding: 2rem 1.5rem;
  font-family: -apple-system, Segoe UI, Roboto, sans-serif; color: #1c1c1c; line-height: 1.5; }
h1 { text-align: center; } h2 { margin-top: 2.6rem; border-bottom: 1px solid #ddd; padding-bottom: .3rem; }
h3 { margin: .2rem 0 .5rem; font-size: 1rem; }
p.lead, p.summary { max-width: 52rem; margin: .5rem auto; }
a.anchor { color: inherit; text-decoration: none; }
.nav { text-align: center; margin: 1rem 0 2rem; font-size: .9rem; }
.nav a { margin: 0 .6rem; color: #2456c8; text-decoration: none; }
.callout { background: #fff6e0; border: 1px solid #f0c869; border-radius: 10px;
  padding: 1rem 1.2rem; max-width: 52rem; margin: 1.2rem auto; }
.callout code { background: #00000010; padding: 0 4px; border-radius: 4px; }
.pending { background: #eef3ff; border-color: #b9ccf5; }
.legend { text-align: center; margin: 1rem 0; }
.legend span { display: inline-block; margin: 0 .7rem; font-size: .85rem; }
.swatch { display: inline-block; width: 12px; height: 12px; border-radius: 3px;
  vertical-align: middle; margin-right: 4px; }
section { padding-top: .6rem; }
.dim, .conf, .reason { color: #888; font-weight: normal; }
.global { display: flex; gap: 1.2rem; align-items: flex-start; flex-wrap: wrap; justify-content: center; }
.global img { display: block; border-radius: 6px; border: 1px solid #ddd; }
.gcap { flex: 1; min-width: 16rem; max-width: 32rem; }
.lbl { font-size: .72rem; text-transform: uppercase; letter-spacing: .04em; color: #999; margin-top: .6rem; }
.cards { display: flex; flex-wrap: wrap; gap: 1rem; margin-top: 1.2rem; justify-content: center; }
.card { width: 320px; border: 1px solid #e3e3e3; border-radius: 10px; overflow: hidden;
  display: flex; flex-direction: column; box-shadow: 0 1px 4px rgba(0,0,0,.05); }
.card > img { width: 100%; object-fit: contain; background: #fafafa; max-height: 220px; }
.card.wide { width: 760px; max-width: 100%; padding: 1rem; }
.card-body { padding: .7rem .8rem; font-size: .85rem; }
.meta { color: #555; font-size: .78rem; margin-bottom: .4rem; }
.ladder { margin: .3rem 0 .5rem; font-size: .8rem; }
.chip { background: #eef3ff; border-radius: 5px; padding: 1px 6px; white-space: nowrap; }
.arrow { color: #aaa; }
.caps ul { margin: .15rem 0 .4rem; padding-left: 1.1rem; }
.caps li { margin: 1px 0; }
dl { display: grid; grid-template-columns: auto 1fr; gap: .15rem .8rem; font-size: .85rem; margin: .6rem 0 0; }
dt { color: #666; } dd { margin: 0; }
.tag { background: #eef; color: #335; border-radius: 4px; padding: 0 .35rem; font-size: .75rem; }
.badge { float: right; border-radius: 6px; padding: .05rem .5rem; font-size: .72rem; color: #fff; }
.badge.ok { background: #3cae5a; } .badge.fb { background: #c0392b; }
/* caption-comparison rows */
.crow { display: flex; gap: 16px; border: 1px solid #e5e5e5; border-radius: 10px;
  padding: 14px; margin: 14px auto; max-width: 52rem; box-shadow: 0 1px 3px rgba(0,0,0,.05); }
.crow .thumb { flex: 0 0 180px; text-align: center; }
.crow .thumb img { width: 180px; border-radius: 6px; display: block; }
.crow .cap { font-size: .8rem; margin-top: 6px; }
.crow .texts { flex: 1; }
.trow { display: flex; flex-wrap: wrap; gap: 8px; padding: 3px 0; align-items: baseline; }
.trow .t { flex: 0 0 90px; font-size: .72rem; color: #777; text-transform: uppercase; letter-spacing: .04em; }
.trow .v { flex: 1; min-width: 60%; }
.trow.app .v { color: #0a6b2d; font-weight: 600; }
.removed { color: #b00; }
mark { background: #ffd0d0; padding: 0 2px; border-radius: 3px; }
table.metrics { margin: 12px auto; border-collapse: collapse; }
table.metrics th, table.metrics td { border: 1px solid #ddd; padding: 6px 14px; text-align: center; }
table.metrics tr:first-child { background: #f0f0f0; }
.empty { color: #bbb; }
.edit { outline: none; } .edit:focus { background: #fffbe6; }
.edit.block { border: 1px dashed #ddd; border-radius: 4px; padding: .2rem .4rem; min-height: 1.2rem; }
.note { color: #777; font-size: .8rem; margin-top: .4rem; }
/* Always-visible fixed side-navigation rail. The responsive body margins below
   reserve a gutter for it so it never overlaps the centred content. */
.sidenav { position: fixed; top: 0; left: 0; bottom: 0; width: 190px;
  overflow-y: auto; padding: 1.4rem .85rem; box-sizing: border-box;
  background: #f7f8fa; border-right: 1px solid #e7e9ee; }
.sidenav-title { font-weight: 600; color: #999; text-transform: uppercase;
  font-size: .68rem; letter-spacing: .06em; margin-bottom: .5rem; }
.sidenav a { display: block; padding: .3rem .5rem; color: #2456c8; text-decoration: none;
  font-size: .82rem; border-left: 2px solid transparent; border-radius: 0 4px 4px 0; }
.sidenav a:hover { border-left-color: #2456c8; background: #eef2fb; }
/* Keep content clear of the rail at every width: above 1520px (=1100 body +
   2×210 gutter) the auto side-margins already leave a gutter wider than the
   rail; below that, pin the left margin so content can never slide under it. */
@media (max-width: 1520px) { body { margin-left: 210px; margin-right: auto; } }
/* Narrow screens: collapse the rail into a static strip above the content. */
@media (max-width: 820px) {
  .sidenav { position: static; width: auto; height: auto; bottom: auto;
    border-right: none; border-bottom: 1px solid #e7e9ee;
    display: flex; flex-wrap: wrap; gap: .2rem .7rem; margin: 0 0 1.2rem; }
  body { margin-left: auto; }
}
/* "how it works" method explanation */
details.how { background: #f7f9fc; border: 1px solid #dde4f0; border-radius: 10px;
  padding: .4rem 1.1rem; max-width: 52rem; margin: 1rem auto; }
details.how > summary { cursor: pointer; font-weight: 600; color: #2a3f66; padding: .5rem 0; }
details.how[open] > summary { border-bottom: 1px solid #dde4f0; margin-bottom: .6rem; }
details.how ol, details.how ul { padding-left: 1.3rem; }
details.how li { margin: .3rem 0; }
details.how code { background: #00000010; padding: 0 4px; border-radius: 4px; }
"""


def autosave_js(store_key: str) -> str:
    """The one editable-note autosave script (``<script>`` element included).

    Persists every ``.edit`` element (see :func:`editable`) into a single JSON
    blob under ``localStorage[store_key]``, keyed by ``data-k``. ``innerHTML``
    semantics so rich editable blocks survive a restore; typed text is
    entity-escaped by contenteditable itself. Reports that build their own page
    shell (custom CSS) should still embed this rather than rolling a variant.
    """
    return f"""
<script>
  const KEY = {store_key!r};
  const store = JSON.parse(localStorage.getItem(KEY) || '{{}}');
  for (const el of document.querySelectorAll('.edit')) {{
    const k = el.dataset.k;
    if (store[k] !== undefined) el.innerHTML = store[k];
    el.addEventListener('input', () => {{
      store[k] = el.innerHTML;
      localStorage.setItem(KEY, JSON.stringify(store));
    }});
  }}
</script>
"""


def page(title: str, body: str, *, store_key: str, extra_css: str = "") -> str:
    """Wrap ``body`` in a self-contained HTML document with the shared CSS + JS.

    ``store_key`` namespaces this report's editable-note autosave in
    ``localStorage`` so reports don't clobber each other's notes. Page-specific
    styles go in ``extra_css`` (appended after the kit CSS, so they win ties) —
    never post-process the returned HTML to inject styles.
    """
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>{esc(title)}</title>
<style>{_CSS}{extra_css}</style></head><body>
{body}
{autosave_js(store_key)}
</body></html>"""


# --------------------------------------------------------------------------- #
# Dataset-QA page chrome (sidebar + main)
# --------------------------------------------------------------------------- #
_DATASET_CSS = """
*, *::before, *::after { box-sizing: border-box; }
body { font-family: system-ui, sans-serif; background: #f8f9fa; color: #212529; margin: 0; display: flex; }
.sidebar { position: sticky; top: 0; align-self: flex-start; height: 100vh; width: 180px; flex-shrink: 0;
           background: #fff; border-right: 1px solid #dee2e6; padding: 1.5rem 1rem; overflow-y: auto; }
.sidebar .sidebar-title { font-size: 0.7rem; font-weight: 700; text-transform: uppercase;
                          letter-spacing: 0.08em; color: #6c757d; margin-bottom: 0.75rem; }
.sidebar a { display: block; font-size: 0.85rem; color: #495057; text-decoration: none;
             padding: 0.3rem 0.5rem; border-radius: 4px; margin-bottom: 2px; }
.sidebar a:hover { background: #f1f3f5; color: #212529; }
.main { flex: 1; min-width: 0; padding: 2rem 1.5rem; max-width: 960px; margin: 0 auto; }
h1 { font-size: 1.6rem; margin-bottom: 0.3rem; }
h2 { font-size: 1.15rem; margin-top: 2rem; margin-bottom: 0.75rem;
     border-bottom: 1px solid #dee2e6; padding-bottom: 0.3rem; }
p.subtitle { color: #6c757d; margin-top: 0; max-width: 52rem; line-height: 1.5; }
.callout { background: #fff8e1; border: 1px solid #f3d96b; border-radius: 6px;
           padding: 0.75rem 1rem; max-width: 52rem; line-height: 1.5; font-size: 0.9rem; color: #5d4900;
           margin: 1rem 0; }
table.stats { border-collapse: collapse; margin: 1rem 0; }
table.stats th, table.stats td { padding: 0.35rem 1rem 0.35rem 0; text-align: left; }
table.stats th { color: #495057; font-weight: 600; padding-right: 1.5rem; white-space: nowrap; }
.grid { display: flex; flex-wrap: wrap; gap: 12px; justify-content: flex-start; margin-top: 0.5rem; }
.card { background: #fff; border: 1px solid #dee2e6; border-radius: 6px; overflow: hidden;
        font-size: 0.78rem; line-height: 1.4; }
.card img { display: block; object-fit: cover; }
.card .label { background: #e9ecef; color: #212529; font-size: 0.72rem; padding: 3px 6px; font-weight: 600; }
.card .meta { padding: 4px 7px 6px; color: #6c757d; word-break: break-all; }
.card.missing { padding: 0.5rem; color: #b02a37; }
.badge { display: inline-block; font-size: 0.65rem; font-weight: 700; letter-spacing: 0.04em;
         padding: 1px 5px; border-radius: 3px; margin-right: 5px; color: #fff; }
.badge.pos { background: #198754; }
.badge.neg { background: #6c757d; }
ul.itemized { columns: 2; gap: 1.5rem; padding-left: 0; list-style: none; max-width: 52rem;
              line-height: 1.8; font-size: 0.85rem; }
ul.itemized.three-col { columns: 3; }
ul.itemized li .cnt, ul.itemized li .cls-id {
  color: #6c757d; font-variant-numeric: tabular-nums; margin-right: 0.4em;
}
"""


def render_page(
    *,
    title: str,
    subtitle_html: str,
    sections: Sequence[Section],
    card_size: int = 160,
    extra_css: str = "",
    extra_js: str = "",
    sidebar_inner_html: str | None = None,
) -> str:
    """Render the standard sidebar+main dataset-QA report page.

    ``subtitle_html`` is inserted raw (caller controls escaping). ``card_size``
    sets the per-card width and image dimensions in pixels. Pass
    ``sidebar_inner_html`` to override the default flat anchor list (e.g. for
    grouped nav); anchors must match the rendered section IDs.
    """
    if sidebar_inner_html is None:
        nav_links = "\n  ".join(
            f'<a href="#{esc(s.anchor)}">{esc(s.title)}</a>' for s in sections
        )
        sidebar_inner_html = '<div class="sidebar-title">Contents</div>\n  ' + nav_links
    section_html = "\n".join(
        f'<h2 id="{esc(s.anchor)}">{esc(s.title)}</h2>\n{s.body_html}' for s in sections
    )
    card_css = (
        f".card {{ width: {card_size}px; }}\n"
        f".card img {{ width: {card_size}px; height: {card_size}px; }}\n"
        f".card.missing {{ width: {card_size}px; height: {card_size}px; }}\n"
    )
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>{esc(title)}</title>
<style>{_DATASET_CSS}{card_css}{extra_css}</style>
</head>
<body>
<nav class="sidebar">
  {sidebar_inner_html}
</nav>
<div class="main">
  <h1>{esc(title)}</h1>
  <p class="subtitle">{subtitle_html}</p>
  {section_html}
</div>
{f'<script>{extra_js}</script>' if extra_js else ''}
</body>
</html>
"""
