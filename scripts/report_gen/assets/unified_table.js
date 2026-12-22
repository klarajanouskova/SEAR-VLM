/* Interactive unified results table (paper_eval_unified_report.py).
 *
 * Consumes the `DATA` global the generator inlines above this script:
 *   DATA.datasets [{key,label,group,note,source,nImages,nRegions,nClasses,
 *                   perRegion,limited,headline,defaultOn}]
 *   DATA.metrics  [{key,label,short,fmt,higherBetter,neutral,defaultOn}]
 *   DATA.models   [{key,label,family,section,backbone,alpha,trained,trainableParams,
 *                   totalParams,dataSource,dataN,baseKey,isBase,note}]
 *   DATA.cells    {modelKey: {datasetKey: {metricKey: value}}}
 *   DATA.views    {datasets:[{id,label,note,keys,nMissing}], models:[{id,label,note,keys}]}
 * Metric keys are the generator's CANONICAL names (`top1`, not the runner's raw
 * `region_top1`) — anything hard-coding a metric here must use those.
 *
 * Every number is read from a per-run results file; this file only selects,
 * orders and paints them — it never derives a headline value beyond the
 * explicit delta/rank display modes, which are labelled as such in the UI.
 */
(() => {
  "use strict";

  const $ = (s) => document.querySelector(s);
  const DS = new Map(DATA.datasets.map((d) => [d.key, d]));
  const ME = new Map(DATA.metrics.map((m) => [m.key, m]));
  const MO = new Map(DATA.models.map((m) => [m.key, m]));

  const META_COLS = [
    { key: "label", label: "Model", cls: "sticky-l" },
    { key: "readout", label: "Readout", cls: "sticky-l2", title: "How the region was read out: MAP-head pooling, a pixel crop, Alpha-CLIP's alpha channel, or MaskInversion's per-region test-time optimisation. The eval is identical — only the readout differs." },
    { key: "backbone", label: "Backbone" },
    // Two unrelated knobs are both written α. Neither header is allowed to say
    // just "α": the WiSE-FT one is a property of the WEIGHTS, the anchor one of
    // the READOUT, and a row can carry both at once.
    { key: "alpha", label: "WiSE-FT α", title: "WiSE-FT interpolation weight — a property of the WEIGHTS: 0 = base backbone, 1 = fully finetuned, in between = interpolated. Not related to MaskInversion's anchor α, which has its own column." },
    { key: "anchorAlpha", label: "anchor α", title: "MaskInversion's anchor regulariser (paper 4.2: alpha × (1 − cos(LET, global))) — a property of the READOUT, not of the weights. 0 = anchor off, which is what the main MaskInversion shards run. “—” = not a MaskInversion readout, where the knob does not exist." },
    { key: "trained", label: "What was trained" },
    { key: "trainableParams", label: "Trainable", title: "Trainable parameter count (of the total backbone size)" },
    { key: "dataSource", label: "Train data" },
    { key: "dataN", label: "Train N", title: "Number of training samples seen (images / regions)" },
  ];

  const state = {
    ds: new Set(DATA.datasets.filter((d) => d.defaultOn).map((d) => d.key)),
    me: new Set(DATA.metrics.filter((m) => m.defaultOn).map((m) => m.key)),
    mo: new Set(DATA.models.map((m) => m.key)),
    meta: new Set(META_COLS.map((c) => c.key)),
    sort: { col: null, dir: -1 },   // col = "ds|metric" or "meta:<key>"; dir -1 = desc
    mode: "abs",                    // abs | delta | rank
    heat: true,
    best: true,
    dec: 1,
    filter: "",
    // Show the intermediate rungs of BOTH α ladders (see isAlphaStep). A display
    // FILTER over every row, exactly like `crops` — it used to re-filter model
    // views only, so with no view active the checkbox did nothing at all, and it
    // never knew about the anchor sweep. Default on: unticking is what removes
    // rows, so the table still opens on everything it harvested.
    aSteps: true,
    // Show the crop-baseline rows. A FILTER, not a state.mo edit — like the text
    // filter, it hides rows without forgetting they exist, so flipping it back
    // restores exactly the crop rows that were in the row set, and the picker /
    // row-× / views keep owning "which rows exist" untouched.
    crops: true,
    // Show the MaskInversion readout rows (every rung + the anchor sweep) and
    // the TextRegion rows. Same contract as `crops`: plain display FILTERS that
    // never edit the row set, so re-ticking restores exactly what was there.
    maskinv: true,
    textregion: true,
    // Hand-made row order: a permutation of EVERY model key, or null for the
    // generator's own order. Only the ORDER lives here — which rows show is
    // state.mo's business — so an ordered row that is later hidden keeps its
    // place for when it comes back. Dormant (not lost) while a column sort is
    // active; that sort wins until the next manual move re-materialises it.
    order: null,
  };

  // The crop baseline: same regions cut to pixels and encoded whole. Matched on
  // the exact readout label the generator writes (MaskInversion's "crop init"
  // rows are MaskInversion readouts, not crops), the same test the crop-coverage
  // callout uses.
  const isCrop = (m) => m.readout === "crop";

  // Row families matched on the readout label the generator writes, like isCrop.
  // "MaskInversion + crop init" is a MaskInversion rung (isCrop stays false for
  // it); MAP key-bias pooling is deliberately NOT in the family — it optimises a
  // different thing and keeps its own row when MaskInversion is unticked.
  const isMaskInv = (m) => (m.readout || "").startsWith("MaskInversion");
  const isTextRegion = (m) => (m.readout || "").startsWith("TextRegion");

  // An INTERMEDIATE rung of either α ladder — the rows "α steps" hides. The two
  // ladders are unrelated knobs (see the header tooltips) but they are swept the
  // same way, and what a reader wants when clearing them is the same: keep the
  // reference row, drop the sweep.
  //   WiSE-FT — α=0 (base, stored null) and α=1 (the finetune) are the endpoints
  //             the comparison is about; 0.25/0.5/0.75 are the sweep.
  //   anchor  — α=0 is the anchor switched OFF, i.e. the rung every other rung is
  //             measured against; 1/2.5/5/10 are the sweep. There is no "top"
  //             endpoint to keep, so every non-zero rung goes.
  const isAlphaStep = (m) =>
    (m.alpha !== null && m.alpha !== undefined && m.alpha !== 1)
    || (m.anchorAlpha !== null && m.anchorAlpha !== undefined && m.anchorAlpha !== 0);

  /* ---------------------------------------------------------------- data --- */

  const cell = (mk, dk, mek) => {
    const r = DATA.cells[mk];
    if (!r) return null;
    const c = r[dk];
    if (!c) return null;
    const v = c[mek];
    return v === undefined || v === null ? null : v;
  };

  // Display value under the current mode. `rank` is computed against the
  // currently *visible* rows, so it answers "best among what I'm looking at".
  function shown(mk, dk, mek, rows) {
    const v = cell(mk, dk, mek);
    if (v === null) return null;
    if (state.mode === "abs") return v;
    if (state.mode === "delta") {
      const m = MO.get(mk);
      if (!m || !m.baseKey) return 0;
      const b = cell(m.baseKey, dk, mek);
      return b === null ? null : v - b;
    }
    // rank
    const vals = rows.map((r) => cell(r.key, dk, mek)).filter((x) => x !== null);
    if (!vals.length) return null;
    const me = ME.get(mek);
    // A signed diagnostic (micro-macro gap) has no better direction, so rank it
    // by DISTANCE FROM ZERO: rank 1 is the most even spread over classes, which
    // is the only ordering the metric actually supports.
    if (me.neutral) return vals.filter((x) => Math.abs(x) < Math.abs(v)).length + 1;
    const better = vals.filter((x) => (me.higherBetter ? x > v : x < v)).length;
    return better + 1;
  }

  function fmt(v, mek) {
    if (v === null) return null;
    if (state.mode === "rank") return String(v);
    const m = ME.get(mek);
    if (m.fmt === "count") return state.mode === "delta" ? (v > 0 ? "+" : "") + v.toFixed(0) : v.toLocaleString();
    const pct = v * 100;
    const s = pct.toFixed(state.dec);
    return state.mode === "delta" && v > 0 ? "+" + s : s;
  }

  /* --------------------------------------------------------------- colour --- */

  const SEQ = Array.from({ length: 12 }, (_, i) => `var(--seq-${i})`);
  // Ordered WORSE -> BETTER, which is what the page promises ("blue = better
  // than base, red = worse"). The CSS ramp names run the other way — red is the
  // `pos` arm — so the array, not the index arithmetic, carries the flip.
  const DIV = ["var(--div-pos-3)", "var(--div-pos-2)", "var(--div-pos-1)",
               "var(--div-mid)", "var(--div-neg-1)", "var(--div-neg-2)", "var(--div-neg-3)"];
  const DARK_DIV = new Set([0, 1, 5, 6]);   // arms dark enough to need light ink

  // Sequential ramp for magnitude; diverging (grey midpoint) for signed deltas.
  // Rank mode is ordinal and deliberately unpainted. The fill goes on a custom
  // property rather than `background` directly, so the row-hover rule (a real
  // stylesheet rule) can still win over it — an inline background cannot be
  // overridden by CSS.
  function paint(td, v, colStats, mek) {
    if (!state.heat || v === null || state.mode === "rank") return;
    // Signed diagnostics (micro-macro gap) have no good end, and the heat map is
    // the most persuasive place to imply one — so they stay unpainted.
    if (ME.get(mek).neutral) return;
    const hb = ME.get(mek).higherBetter;
    if (state.mode === "delta") {
      const mag = Math.max(Math.abs(colStats.min), Math.abs(colStats.max)) || 1;
      const t = Math.max(-1, Math.min(1, (hb ? v : -v) / mag));
      const i = Math.round((t + 1) / 2 * (DIV.length - 1));
      td.style.setProperty("--heat", DIV[i]);
      // The midpoint is the one diverging step that is itself theme-aware
      // (--div-mid flips light/dark), so it must keep the inherited ink —
      // pinning a colour there is unreadable in whichever theme it wasn't
      // chosen for. Every other step is a fixed colour and needs a fixed ink.
      if (i !== 3) td.classList.add(DARK_DIV.has(i) ? "heat-ink-dark" : "heat-ink-light");
      return;
    }
    const { min, max } = colStats;
    if (max === min) return;
    let t = (v - min) / (max - min);
    if (!hb) t = 1 - t;                     // lower-is-better: dark still means good
    const i = Math.round(t * (SEQ.length - 1));
    td.style.setProperty("--heat", SEQ[i]);
    td.classList.add(i >= 8 ? "heat-ink-dark" : "heat-ink-light");
  }

  /* ------------------------------------------------------------- ordering --- */

  function visibleModels() {
    const f = state.filter.trim().toLowerCase();
    let rows = DATA.models.filter((m) => state.mo.has(m.key));
    if (!state.crops) rows = rows.filter((m) => !isCrop(m));
    if (!state.aSteps) rows = rows.filter((m) => !isAlphaStep(m));
    if (!state.maskinv) rows = rows.filter((m) => !isMaskInv(m));
    if (!state.textregion) rows = rows.filter((m) => !isTextRegion(m));
    if (f) {
      // Substring over every text the row shows, so "lora", "clip" and
      // "cc3m" all work without the user knowing which column holds it.
      rows = rows.filter((m) =>
        [m.label, m.key, m.family, m.backbone, m.trained, m.dataSource]
          .join(" ").toLowerCase().includes(f));
    }
    return rows;
  }

  // The order over ALL models as it currently reads on screen — the basis a
  // manual move edits. Derived from whichever ordering is in force, so nudging
  // one row out of a column-sorted table leaves every other row where the user
  // last saw it instead of snapping back to the generator's order.
  function currentFullOrder() {
    const all = DATA.models.map((m) => m.key);
    if (state.order) {
      // Keys the stored order does not mention — a newer build, or a row that
      // arrived after the order was pinned — keep their generator position, at
      // the end, rather than vanishing from the ordering entirely.
      const seen = new Set(state.order);
      return state.order.filter((k) => MO.has(k))
        .concat(all.filter((k) => !seen.has(k)));
    }
    if (state.sort.col) return sortRows(DATA.models.slice()).map((m) => m.key);
    return all;
  }

  // Swap a row with its neighbour IN THE VISIBLE LIST. Stepping over hidden rows
  // is what makes the click do something visible every time: swapping with the
  // next row of the underlying order would look like a no-op whenever that row
  // is filtered out.
  function moveRow(key, dir) {
    const vis = sortRows(visibleModels()).map((m) => m.key);
    const i = vis.indexOf(key), j = i + dir;
    if (i < 0 || j < 0 || j >= vis.length) return;
    const full = currentFullOrder();
    const a = full.indexOf(key), b = full.indexOf(vis[j]);
    if (a < 0 || b < 0) return;
    full[a] = vis[j];
    full[b] = key;
    state.order = full;
    // A live column sort would re-sort the row straight back and the click would
    // read as ignored, so the move takes ownership of the ordering.
    state.sort = { col: null, dir: -1 };
    render();
    saveHash();
  }

  function sortRows(rows) {
    const s = state.sort;
    if (!s.col) {
      if (!state.order) return rows;
      const pos = new Map(state.order.map((k, i) => [k, i]));
      // Unplaced keys sort to the end, stably, rather than to position 0.
      const at = (k) => (pos.has(k) ? pos.get(k) : Infinity);
      return [...rows].sort((x, y) => at(x.key) - at(y.key)
        || x.label.localeCompare(y.label));
    }
    const keyed = rows.map((m) => {
      let v;
      if (s.col.startsWith("meta:")) {
        const k = s.col.slice(5);
        v = m[k];
        // Base rows carry alpha=null but ARE alpha=0 (the page says so), so
        // ascending-by-alpha must start with them — unlike trainableParams /
        // dataN, where "not applicable" genuinely differs from zero.
        if (k === "alpha") v = v === null ? 0 : v;
        // Unlike the WiSE-FT α, a null anchor α is NOT a zero: it means the row
        // has no such knob, so it sinks rather than sorting in among the α=0
        // MaskInversion rungs it would otherwise be confused with.
        else if (k === "anchorAlpha" || k === "trainableParams" || k === "dataN")
          v = v === null ? -Infinity : v;
        else v = (v === null || v === undefined) ? "" : String(v).toLowerCase();
      } else {
        const [dk, mek] = s.col.split("|");
        v = shown(m.key, dk, mek, rows);
        if (v === null) v = -Infinity;              // missing sinks to the bottom either way
        // Normalise so "larger is better" holds for every column, then let
        // `dir` alone decide the direction.
        else if (state.mode === "rank") v = -v;     // rank 1 is best
        else if (!ME.get(mek).higherBetter) v = -v; // e.g. neg_outrank_rate, miss_rate
      }
      return { m, v };
    });
    keyed.sort((a, b) => {
      if (a.v === -Infinity && b.v === -Infinity) return a.m.label.localeCompare(b.m.label);
      if (a.v === -Infinity) return 1;              // missing always last
      if (b.v === -Infinity) return -1;
      if (a.v === b.v) return a.m.label.localeCompare(b.m.label);
      return (a.v > b.v ? 1 : -1) * state.sort.dir;
    });
    return keyed.map((k) => k.m);
  }

  /* ---------------------------------------------------------------- table --- */

  function columns() {
    const cols = [];
    for (const d of DATA.datasets) {
      if (!state.ds.has(d.key)) continue;
      const ms = DATA.metrics.filter(
        (m) => state.me.has(m.key) && DATA.cells && hasAny(d.key, m.key));
      if (ms.length) cols.push({ ds: d, metrics: ms });
    }
    return cols;
  }

  const _hasAny = new Map();
  function hasAny(dk, mek) {
    const k = dk + "|" + mek;
    if (!_hasAny.has(k)) {
      _hasAny.set(k, DATA.models.some((m) => cell(m.key, dk, mek) !== null));
    }
    return _hasAny.get(k);
  }

  function render() {
    const cols = columns();
    const rows = sortRows(visibleModels());
    const metaCols = META_COLS.filter((c) => state.meta.has(c.key));

    // per-column stats over the visible rows only
    const stats = new Map();
    for (const c of cols) {
      for (const me of c.metrics) {
        const vals = rows.map((m) => shown(m.key, c.ds.key, me.key, rows)).filter((v) => v !== null);
        stats.set(c.ds.key + "|" + me.key, {
          min: Math.min(...vals), max: Math.max(...vals), n: vals.length,
          // "Best" for a signed diagnostic is the value closest to zero — the
          // most even spread over classes — not the largest or the smallest.
          best: !vals.length ? null
            : me.neutral ? vals.reduce((a, b) => (Math.abs(b) < Math.abs(a) ? b : a))
            : (state.mode === "rank" || !me.higherBetter
              ? Math.min(...vals) : Math.max(...vals)),
        });
      }
    }

    const h1 = [], h2 = [];
    for (const c of metaCols) {
      h1.push(`<th rowspan="2" class="meta ${c.cls || ""}" data-sort="meta:${c.key}"${
        c.title ? ` title="${esc(c.title)}"` : ""}>${esc(c.label)}${arrow("meta:" + c.key)}</th>`);
    }
    for (const c of cols) {
      const t = [
        c.ds.note,
        c.ds.source ? "region source: " + c.ds.source : "",
        // Scored extent, so "is this the full set or a subset?" is answerable
        // from the column itself. `limited` means the runner capped the images.
        [c.ds.nImages ? c.ds.nImages.toLocaleString() + " images" : "",
         // The unit of `n` is per-region only for the region tasks; the
         // ImageNet-S and retrieval columns score whole images.
         c.ds.nRegions && c.ds.perRegion ? c.ds.nRegions.toLocaleString() + " regions" : "",
         c.ds.nClasses ? c.ds.nClasses + " classes" : ""].filter(Boolean).join(", "),
        c.ds.limited ? "SUBSET — the runner capped the image count" : "full split, no cap",
      ].filter(Boolean).join(" · ");
      h1.push(`<th class="ds" colspan="${c.metrics.length}" title="${esc(t)}">${esc(c.ds.label)}</th>`);
      c.metrics.forEach((me, i) => {
        const id = c.ds.key + "|" + me.key;
        h2.push(`<th class="metric${i === 0 ? " first" : ""}" data-sort="${id}" title="${
          esc(me.label + (me.neutral ? " (signed diagnostic — neither direction is better)"
            : me.higherBetter ? " (higher is better)" : " (lower is better)"))
        }">${esc(me.short)}${arrow(id)}</th>`);
      });
    }

    const body = [];
    let prevFam = null;
    let ri = -1;
    for (const m of rows) {
      ri += 1;
      const tds = [];
      for (const c of metaCols) tds.push(metaCell(m, c, ri, rows.length));
      for (const c of cols) {
        c.metrics.forEach((me, i) => {
          const id = c.ds.key + "|" + me.key;
          const v = shown(m.key, c.ds.key, me.key, rows);
          const txt = fmt(v, me.key);
          if (txt === null) { tds.push(`<td class="na${i === 0 ? " first" : ""}">&mdash;</td>`); return; }
          const st = stats.get(id);
          // Gate on the number of distinct VALUES, not visible rows: a column
          // kept alive by `hasAny` can hold a single number, and a constant
          // column (n, cands) has no winner — outlining every row there says
          // nothing. Matches paint()'s own `max === min` bail.
          const isBest = state.best && st.best !== null && v === st.best
            && st.n > 1 && st.min !== st.max;
          const td = document.createElement("td");
          td.className = "num" + (i === 0 ? " first" : "") + (isBest ? " best" : "");
          td.textContent = txt;
          td.title = `${m.label} · ${c.ds.label} · ${me.label}`;
          paint(td, v, st, me.key);
          tds.push(td.outerHTML);
        });
      }
      // The family rule assumes rows arrive grouped by family. A hand-made order
      // breaks that assumption, so it would draw a separator at every crossing
      // rather than between families — drop it there, as for a column sort.
      const famStart = prevFam !== null && m.family !== prevFam
        && !state.sort.col && !state.order;
      prevFam = m.family;
      body.push(`<tr class="${m.isBase ? "base " : ""}${famStart ? "famstart" : ""}">${tds.join("")}</tr>`);
    }

    $("#tbl").innerHTML =
      `<thead><tr>${h1.join("")}</tr><tr>${h2.join("")}</tr></thead><tbody>${body.join("")}</tbody>`;
    positionSticky();
    // `cols.length` counts what actually RENDERED, which is <= what is selected:
    // a dataset with no data for any selected metric drops out. Showing both
    // explains the gap instead of looking like a lost selection.
    const hidden = state.ds.size - cols.length;
    // Rows that are OUT OF THE ROW SET — hidden with the row ×, unticked in the
    // picker, or not part of the active model view. Rows the text filter is
    // holding back are not counted: they come back by clearing the filter, and
    // the "N / M models" count already shows them going.
    const nHiddenMo = DATA.models.length - state.mo.size;
    // Crop rows are held back by the toggle, not removed from the row set, so
    // they are reported separately and NOT by the "show all" button — that
    // button restores the row set, which would leave the count still short.
    const nCrop = state.crops ? 0
      : DATA.models.filter((m) => state.mo.has(m.key) && isCrop(m)).length;
    // Same accounting for the α sweeps. Counted AFTER the crop filter so the two
    // hints never claim the same row twice when both boxes are unticked.
    const nStep = state.aSteps ? 0
      : DATA.models.filter((m) => state.mo.has(m.key) && isAlphaStep(m)
          && (state.crops || !isCrop(m))).length;
    // The two readout-family toggles, counted after every earlier filter so the
    // hints never claim the same row twice however the boxes are combined.
    const survives = (m, ...fs) => fs.every((f) => f(m));
    const nMaskInv = state.maskinv ? 0
      : DATA.models.filter((m) => state.mo.has(m.key) && isMaskInv(m)
          && survives(m, (x) => state.crops || !isCrop(x),
                         (x) => state.aSteps || !isAlphaStep(x))).length;
    const nTextRegion = state.textregion ? 0
      : DATA.models.filter((m) => state.mo.has(m.key) && isTextRegion(m)
          && survives(m, (x) => state.crops || !isCrop(x),
                         (x) => state.aSteps || !isAlphaStep(x))).length;
    $("#status").innerHTML =
      `<span>${rows.length} / ${DATA.models.length} models` +
      (nHiddenMo > 0 ? ` <span class="hint">(${nHiddenMo} hidden)</span>`
        + `<button class="linkish" id="unhide" title="Put every model row back — `
        + `this clears the row × hides, the Models (rows) picker and any active `
        + `model view.">show all</button>` : "") +
      (nCrop > 0 ? ` <span class="hint">(${nCrop} crop `
        + `${nCrop === 1 ? "row" : "rows"} hidden — tick “crops” above)</span>` : "") +
      (nStep > 0 ? ` <span class="hint">(${nStep} α-sweep `
        + `${nStep === 1 ? "row" : "rows"} hidden — tick “α steps” above)</span>` : "") +
      (nMaskInv > 0 ? ` <span class="hint">(${nMaskInv} MaskInversion `
        + `${nMaskInv === 1 ? "row" : "rows"} hidden — tick “MaskInversion” above)</span>` : "") +
      (nTextRegion > 0 ? ` <span class="hint">(${nTextRegion} TextRegion `
        + `${nTextRegion === 1 ? "row" : "rows"} hidden — tick “TextRegion” above)</span>` : "") +
      `</span>` +
      // Only while the order is actually IN FORCE: a column sort supersedes it,
      // and offering to reset an order the table is not using reads as a bug.
      (state.order && !state.sort.col
        ? `<span><span class="hint">hand-ordered</span>`
          + `<button class="linkish" id="unorder" title="Drop the manual row order `
          + `and go back to the generator's own ordering (families grouped).">`
          + `reset order</button></span>` : "") +
      `<span>${cols.length} / ${state.ds.size} selected datasets` +
      (hidden > 0 ? ` <span class="hint">(${hidden} ${hidden === 1 ? "has" : "have"}` +
        ` no data for these metrics)</span>` : "") +
      `</span>` +
      `<span>${cols.reduce((a, c) => a + c.metrics.length, 0)} metric columns</span>` +
      `<span>${state.mode === "abs" ? "absolute" : state.mode === "delta"
        ? "Δ vs each model's own base backbone" : "rank among visible rows"}</span>`;

    renderLegend();
    updateCoverageBadges();
    refreshViewButtons();

    for (const th of document.querySelectorAll("[data-sort]")) {
      th.onclick = () => {
        const c = th.dataset.sort;
        if (state.sort.col === c) state.sort.dir = -state.sort.dir;
        else { state.sort.col = c; state.sort.dir = -1; }
        render(); saveHash();
      };
    }
    for (const b of document.querySelectorAll("#tbl [data-hide]")) {
      b.onclick = () => { hideModel(b.dataset.hide); };
    }
    for (const b of document.querySelectorAll("#tbl [data-mv]")) {
      if (!b.disabled) b.onclick = () => moveRow(b.dataset.mv, +b.dataset.dir);
    }
    const ro = $("#unorder");
    if (ro) ro.onclick = () => {
      state.order = null;
      render(); saveHash();
    };
    // Rebuilt with the status line on every render, so it is wired here rather
    // than in wire(), which runs once.
    const un = $("#unhide");
    if (un) un.onclick = () => {
      state.mo = new Set(DATA.models.map((m) => m.key));
      rebuildPickers(); render(); saveHash();
    };
  }

  // Hiding writes to the same row set the picker and the URL use, so there is
  // one notion of "which rows are showing" rather than a second hidden list to
  // keep in step with it.
  function hideModel(key) {
    state.mo.delete(key);
    rebuildPickers();
    render();
    saveHash();
  }

  // The ramp is oriented by GOODNESS, not by magnitude — on `neg` and `miss`
  // (lower is better) the dark end is the low end — so the legend has to say
  // "worse -> better", and has to swap ramp when the mode changes.
  // The readout column freezes NEXT TO the model column, so its `left` is the
  // model column's rendered width — which changes with every filter/sort, hence
  // recomputed after each render (and on zoom/resize) rather than hardcoded.
  function positionSticky() {
    const first = document.querySelector("#tbl th.sticky-l");
    const w = first ? first.getBoundingClientRect().width : 0;
    document.querySelectorAll("#tbl .sticky-l2").forEach((el) => { el.style.left = w + "px"; });
  }
  window.addEventListener("resize", positionSticky);

  function renderLegend() {
    const host = $("#legend");
    if (!host) return;
    if (!state.heat) { host.textContent = "heatmap off"; return; }
    if (state.mode === "rank") { host.textContent = "rank mode — cells are not painted"; return; }
    const steps = state.mode === "delta" ? DIV : SEQ;
    const bar = steps.map((c) => `<i style="background:${c}"></i>`).join("");
    host.innerHTML = state.mode === "delta"
      ? `worse than base <span class="ramp">${bar}</span> better than base `
        + `<span class="hint">(scaled per column)</span>`
      : `worse <span class="ramp">${bar}</span> better `
        + `<span class="hint">(scaled per column, over the visible rows)</span>`;
  }

  function arrow(id) {
    return state.sort.col === id
      ? ` <span class="arrow">${state.sort.dir === -1 ? "▼" : "▲"}</span>` : "";
  }

  function metaCell(m, c, ri, n) {
    const cls = `meta ${c.cls || ""}${c.key === "label" ? "" : " small"}`;
    let v = m[c.key];
    if (c.key === "label") {
      const base = m.isBase ? ' <span class="mtag">base</span>' : "";
      const who = esc(m.label) + (m.readout ? " · " + esc(m.readout) : "");
      // Move one row past its visible neighbour — i.e. swap the two. Disabled at
      // the ends, where there is nothing to swap with.
      const mv = (dir, glyph, word, off) =>
        `<button class="rowop rowmove" data-mv="${esc(m.key)}" data-dir="${dir}"`
        + `${off ? " disabled" : ""} title="Move ${who} ${word} one place — swaps it `
        + `with the row ${word === "up" ? "above" : "below"} and pins a manual order `
        + `you can clear under the table">${glyph}</button>`;
      // Per-row hide. It writes to state.mo — the same set the Models picker and
      // the URL already carry — so a hidden row unchecks its chip, survives a
      // shared link, and comes back from either place.
      const hide = `<button class="rowop rowhide" data-hide="${esc(m.key)}" title="Hide `
        + `${who} — bring it back with &quot;show all&quot; below the table or its `
        + `chip in Models (rows)">&times;</button>`;
      return `<td class="${cls}" title="${esc(m.key + (m.note ? " — " + m.note : ""))}">`
        + `<span class="rowops">${mv(-1, "&#9652;", "up", ri === 0)}`
        + `${mv(1, "&#9662;", "down", ri === n - 1)}${hide}</span>`
        + `${esc(v)}${base}</td>`;
    }
    if (c.key === "alpha") v = v === null ? "—" : `<span class="alpha">${v}</span>`;
    // 0 (anchor off) must render as "0", not as the falsy-blank "—" — it is a
    // real swept value, and the rung the α=1/2.5/5/10 rows are compared against.
    else if (c.key === "anchorAlpha") v = v === null ? "—"
      : `<span class="alpha">${v}</span>`;
    else if (c.key === "trainableParams") v = v === null ? "—" : human(v) +
      (m.totalParams ? ` <span class="alpha">/ ${human(m.totalParams)}</span>` : "");
    else if (c.key === "dataN") v = v === null ? "—" : human(v);
    else v = v === null || v === undefined || v === "" ? "—" : esc(String(v));
    return `<td class="${cls}">${v}</td>`;
  }

  const human = (n) => n >= 1e9 ? (n / 1e9).toFixed(n >= 1e10 ? 0 : 1) + "B"
    : n >= 1e6 ? (n / 1e6).toFixed(n >= 1e8 ? 0 : 1) + "M"
    : n >= 1e3 ? (n / 1e3).toFixed(n >= 1e5 ? 0 : 1) + "k" : String(n);

  const clampDec = (v) => Math.max(0, Math.min(4, Math.round(+v) || 0));

  const esc = (s) => String(s).replace(/[&<>"]/g, (c) =>
    ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));

  /* -------------------------------------------------------------- pickers --- */

  const COV = DATA.coverage || {};

  // `subGroupOf` (optional) adds a SECOND heading level inside each top group:
  // the model picker groups by backbone (family) then splits base / AAAI /
  // WiSE-FT within it, so one "CLIP-L/336" heading no longer lumps three lines
  // of work together. A top group with a single sub-group renders flat (no
  // sub-label), so simple backbones stay uncluttered. The other pickers pass no
  // `subGroupOf` and keep the plain one-level layout. Items arrive already
  // sorted, so first-seen order fixes both the group and sub-group ordering.
  function buildPicker(host, items, sel, groupOf, labelOf, titleOf, subGroupOf) {
    const bucket = (map, k, it) => { (map.get(k) || map.set(k, []).get(k)).push(it); };
    const groups = new Map();
    for (const it of items) bucket(groups, groupOf(it), it);
    host.innerHTML = "";
    const makeChip = (it) => {
      const lab = document.createElement("label");
      lab.className = "chip" + (sel.has(it.key) ? "" : " off");
      lab.dataset.k = it.key;
      if (titleOf) lab.title = titleOf(it);
      lab.innerHTML = `<input type="checkbox"${sel.has(it.key) ? " checked" : ""}> `
        + `${esc(labelOf(it))}<span class="cnt"></span>`;
      lab.querySelector("input").onchange = (e) => {
        e.target.checked ? sel.add(it.key) : sel.delete(it.key);
        lab.classList.toggle("off", !e.target.checked);
        render(); saveHash();
      };
      return lab;
    };
    for (const [g, its] of groups) {
      const div = document.createElement("div");
      div.className = "pgroup";
      div.innerHTML = `<h4>${esc(g)} <button data-all="1">all</button><button data-all="0">none</button></h4>`;
      const subs = new Map();
      if (subGroupOf) for (const it of its) bucket(subs, subGroupOf(it), it);
      if (subGroupOf && subs.size > 1) {
        for (const [s, sits] of subs) {
          const sub = document.createElement("div");
          sub.className = "psub";
          const chips = document.createElement("div");
          chips.className = "chips";
          for (const it of sits) chips.appendChild(makeChip(it));
          sub.innerHTML = `<span class="psublab">${esc(s)}</span>`;
          sub.appendChild(chips);
          div.appendChild(sub);
        }
      } else {
        const chips = document.createElement("div");
        chips.className = "chips";
        for (const it of its) chips.appendChild(makeChip(it));
        div.appendChild(chips);
      }
      for (const b of div.querySelectorAll("[data-all]")) {
        b.onclick = () => {
          for (const it of its) b.dataset.all === "1" ? sel.add(it.key) : sel.delete(it.key);
          rebuildPickers(); render(); saveHash();
        };
      }
      host.appendChild(div);
    }
  }

  // Live coverage badges: each metric chip shows how many of the CURRENTLY
  // SELECTED datasets carry it (and vice versa), so "which metrics exist for
  // which dataset" is displayed rather than memorised. A chip whose count is 0
  // is marked dead — ticking it would add no column.
  function updateCoverageBadges() {
    const dsSel = [...state.ds];
    const meSel = [...state.me];
    for (const lab of document.querySelectorAll("#pick-me .chip")) {
      const k = lab.dataset.k;
      const n = dsSel.filter((d) => (COV[d] || []).includes(k)).length;
      lab.querySelector(".cnt").textContent = ` ${n}/${dsSel.length}`;
      lab.classList.toggle("dead", n === 0);
      const m = ME.get(k);
      lab.title = `${m.label}\nAvailable on: ${m.scope || "—"}\n`
        + `${n} of your ${dsSel.length} selected datasets have it`;
    }
    for (const lab of document.querySelectorAll("#pick-ds .chip")) {
      const k = lab.dataset.k, have = COV[k] || [];
      const n = meSel.filter((m) => have.includes(m)).length;
      lab.querySelector(".cnt").textContent = ` ${n}/${meSel.length}`;
      lab.classList.toggle("dead", n === 0);
      const d = DS.get(k);
      lab.title = `${d.label}\n${d.note || ""}\nHas: ${have.map((x) => ME.get(x).short).join(", ")}`
        + `\n${n} of your ${meSel.length} selected metrics`;
    }
  }

  // Several rows share one `label` and differ ONLY in readout (e.g. the four
  // CLIP-L/336 rows: MAP-head pooling, crop, full image, MaskInversion). The
  // picker used to show `label` alone, so those arrived as identical unchecked
  // boxes with no way to tell which was which — 24 of 50 rows were ambiguous.
  // Append the readout for exactly the labels that collide, leaving the already
  // unique ones short.
  function pickerLabelFor(models) {
    const seen = new Set(), dup = new Set();
    for (const m of models) (seen.has(m.label) ? dup : seen).add(m.label);
    return (m) => (dup.has(m.label) && m.readout) ? `${m.label} · ${m.readout}` : m.label;
  }

  function rebuildPickers() {
    buildPicker($("#pick-ds"), DATA.datasets, state.ds, (d) => d.group, (d) => d.label);
    buildPicker($("#pick-mo"), DATA.models, state.mo, (m) => m.family,
                pickerLabelFor(DATA.models),
                (m) => `${m.key}\n${m.trained}\n${m.note || ""}`,
                (m) => m.section);
    buildPicker($("#pick-me"), DATA.metrics, state.me, (m) => m.group, (m) => m.short);
    buildPicker($("#pick-meta"), META_COLS, state.meta, () => "Description columns", (c) => c.label);
    updateCoverageBadges();
  }

  /* --------------------------------------------------------------- export --- */

  // Export mirrors the visible view, but count columns take the RAW number
  // rather than the displayed one: `toLocaleString` is locale-dependent, and a
  // de-DE browser renders 36781 as "36.781", which any comma-stripping export
  // would silently turn into 36.781.
  function tableRows() {
    const cols = columns(), rows = sortRows(visibleModels());
    const metaCols = META_COLS.filter((c) => state.meta.has(c.key));
    const head = [...metaCols.map((c) => c.label)];
    for (const c of cols) for (const me of c.metrics) head.push(`${c.ds.label} ${me.short}`);
    const out = [head];
    for (const m of rows) {
      const r = metaCols.map((c) => {
        const v = m[c.key];
        return v === null || v === undefined ? "" : String(v);
      });
      for (const c of cols) for (const me of c.metrics) {
        const v = shown(m.key, c.ds.key, me.key, rows);
        if (v === null) { r.push(""); continue; }
        r.push(me.fmt === "count" && state.mode !== "rank" ? String(v) : (fmt(v, me.key) || ""));
      }
      out.push(r);
    }
    return { rows: out, nMeta: metaCols.length };
  }

  const toCSV = () => tableRows().rows
    .map((r) => r.map((c) => /[",\n]/.test(c) ? '"' + c.replace(/"/g, '""') + '"' : c).join(",")).join("\n");

  // Escape order matters: backslashes first, then LaTeX specials, then the
  // non-ASCII characters the labels genuinely contain (α, ·, →, Δ, —), which
  // pdflatex cannot typeset without inputenc gymnastics.
  const _TEX = [[/\\/g, "\\textbackslash{}"], [/([&%$#_{}])/g, "\\$1"],
                [/α/g, "$\\alpha$"], [/Δ/g, "$\\Delta$"], [/→/g, "$\\to$"],
                [/×/g, "$\\times$"], [/·/g, "\\textperiodcentered{}"], [/†/g, "$\\dagger$"],
                [/—/g, "--"], [/≈/g, "$\\approx$"]];

  function toLaTeX() {
    const { rows: rs, nMeta } = tableRows();
    const esc_ = (s) => _TEX.reduce((acc, [re, to]) => acc.replace(re, to), String(s));
    // Description columns are textual (left), metric columns numeric (right).
    // Guard nMeta=0 — every description column can be hidden — or the spec
    // declares one column more than the table has.
    const spec = nMeta ? "l".repeat(nMeta) + "r".repeat(rs[0].length - nMeta)
                       : "r".repeat(rs[0].length);
    return [`\\begin{tabular}{${spec}}`, "\\toprule",
      rs[0].map(esc_).join(" & ") + " \\\\", "\\midrule",
      ...rs.slice(1).map((r) => r.map(esc_).join(" & ") + " \\\\"),
      "\\bottomrule", "\\end{tabular}"].join("\n");
  }

  function copy(text, btn) {
    const flash = (msg) => {
      const o = btn.dataset.label || btn.textContent;
      btn.dataset.label = o;
      btn.textContent = msg;
      setTimeout(() => (btn.textContent = o), 1400);
    };
    // Fails on an unfocused document or a denied permission — say so rather
    // than leaving the user with a silently empty clipboard.
    navigator.clipboard.writeText(text).then(() => flash("copied ✓"),
                                             () => flash("copy blocked — use CSV"));
  }

  /* ----------------------------------------------------------- url  state --- */

  function saveHash() {
    const p = new URLSearchParams();
    const pack = (s, all) => s.size === all.length ? "*" : [...s].join(",");
    p.set("ds", pack(state.ds, DATA.datasets));
    p.set("mo", pack(state.mo, DATA.models));
    p.set("me", pack(state.me, DATA.metrics));
    p.set("meta", pack(state.meta, META_COLS));
    p.set("mode", state.mode);
    p.set("dec", state.dec);
    if (state.filter) p.set("q", state.filter);
    if (state.sort.col) p.set("sort", state.sort.col + ":" + state.sort.dir);
    if (!state.heat) p.set("heat", "0");
    if (!state.best) p.set("best", "0");
    if (!state.aSteps) p.set("asteps", "0");
    if (!state.crops) p.set("crops", "0");
    if (!state.maskinv) p.set("maskinv", "0");
    if (!state.textregion) p.set("textregion", "0");
    // Positions, not keys: the keys are long ("…::MaskInversion (10 it · lr 0.1 ·
    // 448px · anchor α=2.5)") and 50+ of them would swamp the URL. loadHash only
    // accepts a full permutation of THIS build, so the compactness costs nothing
    // but portability across rebuilds, which it checks for.
    if (state.order) {
      const idx = new Map(DATA.models.map((m, i) => [m.key, i]));
      p.set("ord", state.order.map((k) => idx.get(k)).join(","));
    }
    history.replaceState(null, "", "#" + p.toString());
  }

  function loadHash() {
    if (!location.hash.length) return;
    const p = new URLSearchParams(location.hash.slice(1));
    const un = (k, s, all) => {
      const v = p.get(k);
      if (v === null) return;
      s.clear();
      if (v === "*") all.forEach((x) => s.add(x.key));
      else v.split(",").filter(Boolean).forEach((x) => s.add(x));
    };
    un("ds", state.ds, DATA.datasets); un("mo", state.mo, DATA.models);
    un("me", state.me, DATA.metrics); un("meta", state.meta, META_COLS);
    // A shared URL is untrusted input: an out-of-range `dec` makes toFixed throw
    // inside render(), which would leave the table permanently blank.
    if (["abs", "delta", "rank"].includes(p.get("mode"))) state.mode = p.get("mode");
    if (p.get("dec")) state.dec = clampDec(p.get("dec"));
    if (p.get("q")) state.filter = p.get("q");
    if (p.get("sort")) {
      const i = p.get("sort").lastIndexOf(":");
      state.sort = { col: p.get("sort").slice(0, i), dir: +p.get("sort").slice(i + 1) };
    }
    if (p.get("heat") === "0") state.heat = false;
    if (p.get("best") === "0") state.best = false;
    // `asteps=0` hides the sweeps. A pre-existing link may carry `asteps=1`,
    // which meant the same thing this default now does, so it needs no handling.
    if (p.get("asteps") === "0") state.aSteps = false;
    if (p.get("crops") === "0") state.crops = false;
    if (p.get("maskinv") === "0") state.maskinv = false;
    if (p.get("textregion") === "0") state.textregion = false;
    const ord = p.get("ord");
    if (ord) {
      const n = DATA.models.length;
      const ix = ord.split(",").map(Number);
      // Indices are positional, so a link is only meaningful against the build
      // it was copied from. Anything that is not an exact permutation of this
      // build's rows is DROPPED rather than applied partially — a scrambled or
      // half-applied order is worse than the default one.
      const ok = ix.length === n && new Set(ix).size === n
        && ix.every((i) => Number.isInteger(i) && i >= 0 && i < n);
      if (ok) state.order = ix.map((i) => DATA.models[i].key);
    }
  }

  /* ---------------------------------------------------------------- views --- */
  /* Two independent named selections: a dataset view sets the COLUMNS, a model
   * view sets the ROWS, and the table is their product. Unlike the presets
   * below, a view never touches the other axis — that is the whole point.
   * The generator resolves both against what was actually harvested, so a view
   * whose runs are missing arrives with an empty `keys` and renders disabled. */

  const VIEWS = DATA.views || { datasets: [], models: [] };

  // A model view selects its full row set, full stop. The α-steps checkbox used
  // to be applied HERE — which is why it appeared dead unless a view happened to
  // be active. It is now a display filter over every row (see isAlphaStep), so a
  // view has one meaning whatever the checkbox says, and the two compose.
  const moViewKeys = (v) => v.keys;

  const sameSet = (set, arr) => set.size === arr.length && arr.every((k) => set.has(k));

  function applyDsView(v) {
    state.ds = new Set(v.keys);
    dropStaleSort();
  }

  function applyMoView(v) {
    state.mo = new Set(moViewKeys(v));
  }

  // A sort on a column the new view hides would silently keep ordering the
  // table by something invisible. Meta-column sorts stay — those columns are
  // always there.
  function dropStaleSort() {
    const c = state.sort.col;
    if (c && !c.startsWith("meta:") && !state.ds.has(c.split("|")[0])) {
      state.sort = { col: null, dir: -1 };
    }
  }

  // Enabled/disabled and the tooltip come from the view's FULL key set, never
  // from the α-filtered one: an α-steps toggle must not be able to grey a button
  // out or leave a stale "selects N" behind it.
  function buildViews(sel, views, kind, apply) {
    const host = $(sel);
    host.innerHTML = "";
    for (const v of views) {
      const b = document.createElement("button");
      b.className = "view";
      b.textContent = v.label;
      const label = (k) => (kind === "ds" ? DS.get(k).label : MO.get(k).label);
      if (!v.keys.length) {
        b.disabled = true;
        b.title = `${v.label}\n\n${v.note}\n\nNothing to show: no matching `
          + `${kind === "ds" ? "column" : "row"} is in this build.`;
      } else {
        b.title = `${v.label}\n\n${v.note}`
          + (v.nMissing ? `\n\n${v.nMissing} of its columns have not been run `
                        + "and are left out." : "")
          + (kind === "mo" ? "\n\nSelects these rows whatever the α-steps box says; "
                           + "unticking it then hides the sweep rungs among them." : "")
          + `\n\n${v.keys.length} ${kind === "ds" ? "columns" : "rows"}: `
          + v.keys.map(label).join(", ");
        b.onclick = () => { apply(v); rebuildPickers(); render(); saveHash(); };
      }
      host.appendChild(b);
    }
  }

  // Light the button whose selection the current state IS — including after the
  // pickers were edited by hand, which is why this runs from render() rather
  // than from the click handler.
  function refreshViewButtons() {
    const hosts = [["#view-ds", VIEWS.datasets, (v) => v.keys, state.ds],
                   ["#view-mo", VIEWS.models, moViewKeys, state.mo]];
    for (const [sel, views, keysOf, set] of hosts) {
      const btns = $(sel).querySelectorAll("button.view");
      // `keys.length &&` keeps an empty (disabled) view from lighting up when
      // the axis it selects has been emptied by hand — two empty sets match.
      views.forEach((v, i) => {
        const keys = keysOf(v);
        btns[i].classList.toggle("on", keys.length > 0 && sameSet(set, keys));
      });
    }
  }

  /* -------------------------------------------------------------- presets --- */

  const PRESETS = {
    headline: () => {
      state.ds = new Set(DATA.datasets.filter((d) => d.headline).map((d) => d.key));
      state.me = new Set(["top1"]);
      state.mo = new Set(DATA.models.filter((m) => m.isBase || m.alpha === 1).map((m) => m.key));
      state.mode = "abs";
    },
    sweep: () => {
      state.ds = new Set(DATA.datasets.filter((d) => d.headline).map((d) => d.key));
      state.me = new Set(["top1"]);
      state.mo = new Set(DATA.models.map((m) => m.key));
      state.mode = "abs";
    },
    saco: () => {
      state.ds = new Set(DATA.datasets.filter((d) => d.group.startsWith("SACo")).map((d) => d.key));
      state.me = new Set(["top1"]);
      state.mo = new Set(DATA.models.map((m) => m.key));
    },
    gains: () => {
      state.ds = new Set(DATA.datasets.filter((d) => d.headline).map((d) => d.key));
      state.me = new Set(["top1"]);
      state.mo = new Set(DATA.models.filter((m) => !m.isBase).map((m) => m.key));
      state.mode = "delta";
    },
    all: () => {
      state.ds = new Set(DATA.datasets.map((d) => d.key));
      state.me = new Set(DATA.metrics.map((m) => m.key));
      state.mo = new Set(DATA.models.map((m) => m.key));
    },
  };

  /* ----------------------------------------------------------------- wire --- */

  function wire() {
    // Δ-vs-base needs at least one row that HAS a base row to subtract. A table
    // of frozen backbones read out several ways has none — every row IS a base —
    // so the mode would paint a wall of zeros and the "Gains vs base" preset
    // would select no row at all. Grey both out instead, the same idiom as a
    // view whose rows are not in this build. A `mode=delta` arriving from a
    // shared URL is downgraded here, or the table would open on that wall.
    const hasDelta = DATA.models.some((m) => m.baseKey);
    if (!hasDelta && state.mode === "delta") state.mode = "abs";

    // Both α sweeps at once. Like `crops`, a plain display filter: it never edits
    // the row set, so re-ticking restores exactly the rows that were there.
    const asb = $("#asteps");
    if (DATA.models.some(isAlphaStep)) {
      asb.checked = state.aSteps;
      asb.onchange = (e) => { state.aSteps = e.target.checked; render(); saveHash(); };
    } else {
      asb.checked = true;
      asb.disabled = true;
      asb.closest("label").title =
        "No intermediate α row is in this build — neither sweep was harvested.";
    }

    // Show/hide the crop-baseline rows in one click. A build with no crop row
    // greys the box out, the same idiom as the disabled views and delta mode.
    const crb = $("#crops");
    if (DATA.models.some(isCrop)) {
      crb.checked = state.crops;
      crb.onchange = (e) => { state.crops = e.target.checked; render(); saveHash(); };
    } else {
      crb.checked = true;
      crb.disabled = true;
      crb.closest("label").title = "No crop-baseline row is in this build.";
    }

    // Same idiom for the two readout families.
    const mib = $("#maskinv");
    if (DATA.models.some(isMaskInv)) {
      mib.checked = state.maskinv;
      mib.onchange = (e) => { state.maskinv = e.target.checked; render(); saveHash(); };
    } else {
      mib.checked = true;
      mib.disabled = true;
      mib.closest("label").title = "No MaskInversion row is in this build.";
    }
    const trb = $("#textregion");
    if (DATA.models.some(isTextRegion)) {
      trb.checked = state.textregion;
      trb.onchange = (e) => { state.textregion = e.target.checked; render(); saveHash(); };
    } else {
      trb.checked = true;
      trb.disabled = true;
      trb.closest("label").title = "No TextRegion row is in this build.";
    }

    $("#q").value = state.filter;
    $("#q").oninput = (e) => { state.filter = e.target.value; render(); saveHash(); };
    $("#dec").value = state.dec;
    // `max="4"` only marks the field :invalid — it does not stop .value from
    // returning 101, which would throw in toFixed and blank the table. Clamp
    // here as well as on the hash path.
    $("#dec").onchange = (e) => {
      state.dec = clampDec(e.target.value);
      e.target.value = state.dec;
      render(); saveHash();
    };

    const NO_BASE = "Nothing to compare against: every row in this table is a base "
      + "checkpoint (no finetune is in this build), so Δ-vs-base would be all zeros.";
    for (const b of document.querySelectorAll("[data-mode]")) {
      if (b.dataset.mode === "delta" && !hasDelta) {
        b.disabled = true;
        b.title = NO_BASE;
        continue;
      }
      b.classList.toggle("on", b.dataset.mode === state.mode);
      b.onclick = () => {
        state.mode = b.dataset.mode;
        for (const o of document.querySelectorAll("[data-mode]")) o.classList.toggle("on", o === b);
        render(); saveHash();
      };
    }
    const tog = (sel, key) => {
      const b = $(sel);
      b.classList.toggle("on", state[key]);
      b.onclick = () => { state[key] = !state[key]; b.classList.toggle("on", state[key]); render(); saveHash(); };
    };
    tog("#t-heat", "heat"); tog("#t-best", "best");

    for (const b of document.querySelectorAll("[data-preset]")) {
      if (b.dataset.preset === "gains" && !hasDelta) {
        b.disabled = true;
        b.title = NO_BASE;
        continue;
      }
      b.onclick = () => {
        PRESETS[b.dataset.preset]();
        state.sort = { col: null, dir: -1 };
        for (const o of document.querySelectorAll("[data-mode]")) o.classList.toggle("on", o.dataset.mode === state.mode);
        rebuildPickers(); render(); saveHash();
      };
    }
    $("#csv").onclick = (e) => copy(toCSV(), e.target);
    $("#tex").onclick = (e) => copy(toLaTeX(), e.target);
    $("#dl").onclick = () => {
      const a = document.createElement("a");
      a.href = URL.createObjectURL(new Blob([toCSV()], { type: "text/csv" }));
      a.download = "paper_eval_unified.csv"; a.click(); URL.revokeObjectURL(a.href);
    };
    $("#reset").onclick = () => { location.hash = ""; location.reload(); };
  }

  loadHash();
  rebuildPickers();
  buildViews("#view-ds", VIEWS.datasets, "ds", applyDsView);
  buildViews("#view-mo", VIEWS.models, "mo", applyMoView);
  wire();
  render();
})();
