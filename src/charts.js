/* Result charts for the SEAR-VLM page. Plain SVG, no dependencies.
   Numbers are copied from the paper's tables; the same numbers sit in the
   collapsed "Show the numbers" tables under each chart. */
(function () {
  var NS = 'http://www.w3.org/2000/svg';

  /* ── Data ─────────────────────────────────────────────────────────── */

  // [benchmark, SigLIP2 baseline, SEAR-SigLIP2 (head only), SEAR-SigLIP2-LoRA]
  var SIGLIP = {
    series: ['SigLIP2 – baseline', 'SEAR-SigLIP2', 'SEAR-SigLIP2-LoRA'],
    base: 0, ours: 1,
    deltaHead: 'Gain',
    groups: [
      { title: 'Fine-grained and compositional language · top-1', rows: [
        ['PhraseCut', 55.7, 73.4, 72.8],
        ['RefCOCO', 45.6, 62.0, 63.3],
        ['RefCOCO+', 49.5, 60.7, 59.5],
        ['RefCOCOg', 59.6, 72.6, 73.8],
        ['FG-OVD', 35.6, 55.4, 56.9]
      ]},
      { title: 'Open-vocabulary category naming · top-1', rows: [
        ['COCO', 67.2, 77.2, 78.5],
        ['LVIS', 41.1, 49.7, 50.0],
        ['SACo', 55.9, 59.4, 60.2],
        ['ReIN-hard', 58.4, 68.7, 67.3],
        ['VG-5k', 38.3, 57.0, 57.1],
        ['Stuff-171', 32.3, 52.1, 52.9],
        ['Object-81', 70.5, 82.1, 82.4]
      ]},
      { title: 'Segmentation with SAM2 proposals · mIoU', rows: [
        ['Stuff-171', 17.0, 31.9, 32.8],
        ['Object-81', 24.1, 43.7, 44.6]
      ]},
      { title: 'Dominant-object controls · top-1', rows: [
        ['ImageNet-S', 86.9, 84.9, 84.5],
        ['ImageNet-A', 73.7, 66.1, 63.4],
        ['ObjectNet', 64.5, 58.7, 59.7]
      ]}
    ]
  };

  // [benchmark, [CLS], Crop, MaskCLIP, MaskInversion, TextRegion, Alpha-CLIP-L, SEAR-CLIP]
  var CLIP = {
    series: ['[CLS] pooling', 'Crop', 'MaskCLIP value pooling', 'MaskInversion', 'TextRegion', 'Alpha-CLIP-L', 'SEAR-CLIP'],
    ours: 6,
    shades: true, // one shade of blue per prior method (--viz-s0 … --viz-s5)
    deltaHead: 'vs. best prior',
    groups: [
      { title: 'Region benchmarks · top-1', rows: [
        ['COCO', 23.4, 49.5, 24.6, 57.0, 56.7, 45.2, 73.6],
        ['LVIS', 7.0, 18.5, 9.0, 32.6, 34.9, 29.1, 41.5],
        ['VG-5k', 19.2, 35.2, 17.0, 45.6, 46.8, 38.8, 52.4],
        ['RefCOCO', 43.6, 32.6, 36.1, 38.6, 43.1, 39.7, 53.9],
        ['RefCOCO+', 46.2, 37.6, 37.9, 43.3, 46.0, 40.6, 55.0],
        ['RefCOCOg', 59.3, 56.2, 41.6, 51.9, 48.3, 56.7, 68.0],
        ['PhraseCut', 47.2, 45.7, 43.8, 60.4, 66.7, 70.6, 71.0],
        ['FG-OVD', 27.3, 40.0, 23.7, 41.3, 41.5, 39.5, 45.5],
        ['Stuff-171', 16.9, 20.1, 12.9, 38.4, 43.5, 29.9, 49.3],
        ['Object-81', 41.0, 48.5, 36.3, 68.6, 72.3, 55.9, 78.4]
      ]},
      { title: 'Dominant-object controls · top-1', rows: [
        ['ImageNet-A', 53.2, 47.3, 19.7, 54.0, 54.1, 59.5, 51.4],
        ['ObjectNet', 51.6, 52.9, 17.3, 46.1, 47.2, 48.6, 49.1]
      ]}
    ]
  };

  /* ── Helpers ──────────────────────────────────────────────────────── */

  function el(name, attrs, parent) {
    var n = document.createElementNS(NS, name);
    for (var k in attrs) n.setAttribute(k, attrs[k]);
    if (parent) parent.appendChild(n);
    return n;
  }
  function text(str, attrs, parent) {
    var t = el('text', attrs, parent);
    t.textContent = str;
    return t;
  }
  function signed(d) {
    return (d < 0 ? '−' : '+') + Math.abs(d).toFixed(1);
  }
  function esc(s) {
    return String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;');
  }

  /* ── Dot-row chart (shared by both result charts) ─────────────────── */

  function drawRows(host, data) {
    var plot = host.querySelector('.viz-plot');
    var tip = host.querySelector('.viz-tip');
    var W = Math.max(300, Math.floor(plot.clientWidth));
    var narrow = W < 520;
    var labelW = narrow ? 82 : 112;
    var deltaW = narrow ? 50 : 76;
    var x0 = labelW, x1 = W - deltaW - 10;
    var rowH = 28, headH = 34, topH = 22, axisH = 30;
    var sx = function (v) { return x0 + (x1 - x0) * v / 100; };

    var nRows = 0;
    data.groups.forEach(function (g) { nRows += g.rows.length; });
    var H = topH + data.groups.length * headH + nRows * rowH + axisH;

    plot.textContent = '';
    var svg = el('svg', { width: W, height: H, viewBox: '0 0 ' + W + ' ' + H, role: 'img', 'aria-label': host.getAttribute('data-label') }, plot);

    // grid + ticks
    var plotBottom = H - axisH;
    for (var t = 0; t <= 100; t += 20) {
      el('line', { x1: sx(t), x2: sx(t), y1: topH, y2: plotBottom, 'class': 'viz-grid' }, svg);
      text(String(t), { x: sx(t), y: plotBottom + 17, 'text-anchor': 'middle', 'class': 'viz-tick' }, svg);
    }
    text(data.deltaHead, { x: W, y: 13, 'text-anchor': 'end', 'class': 'viz-colhead' }, svg);

    var y = topH;
    data.groups.forEach(function (g) {
      text(g.title, { x: 0, y: y + 22, 'class': 'viz-group' }, svg);
      y += headH;
      g.rows.forEach(function (row) {
        var cy = y + rowH / 2;
        var vals = row.slice(1);
        var ours = vals[data.ours];
        var ref, delta;
        var rowG = el('g', { 'class': 'viz-row', tabindex: 0 }, svg);
        el('rect', { x: 0, y: y, width: W, height: rowH, 'class': 'viz-hit' }, rowG);
        text(row[0], { x: labelW - 12, y: cy + 4, 'text-anchor': 'end', 'class': 'viz-label' }, rowG);

        if (data.base !== undefined) {
          // dumbbell: baseline → ours
          ref = vals[data.base];
          el('line', { x1: sx(ref), x2: sx(ours), y1: cy, y2: cy, 'class': 'viz-link' }, rowG);
          el('circle', { cx: sx(ref), cy: cy, r: 4.5, 'class': 'viz-dot viz-dot--base' }, rowG);
        } else {
          // strip: every other method, then ours on top
          ref = -Infinity;
          vals.forEach(function (v, i) {
            if (i === data.ours) return;
            if (v > ref) ref = v;
            if (data.shades) {
              el('circle', { cx: sx(v), cy: cy, r: 4.5, 'class': 'viz-dot viz-dot--s' + i, 'data-s': i }, rowG);
            } else {
              el('circle', { cx: sx(v), cy: cy, r: 4, 'class': 'viz-dot viz-dot--base' }, rowG);
            }
          });
        }
        el('circle', { cx: sx(ours), cy: cy, r: 5.5, 'class': 'viz-dot viz-dot--ours' }, rowG);
        delta = ours - ref;
        text(signed(delta), { x: W, y: cy + 4, 'text-anchor': 'end', 'class': 'viz-delta' }, rowG);

        // tooltip: every value in this row, highest first
        var order = vals.map(function (v, i) { return i; }).sort(function (a, b) { return vals[b] - vals[a]; });
        var html = '<div class="viz-tip-title">' + esc(row[0]) + '</div>' + order.map(function (i) {
          var cls = i === data.ours ? 'ours' : data.shades ? 's' + i : (data.base === undefined || i === data.base ? 'base' : 'none');
          return '<div class="viz-tip-row' + (i === data.ours ? ' is-ours' : '') + '"><span class="viz-key viz-key--' + cls + '"></span><span>' +
            esc(data.series[i]) + '</span><span class="viz-tip-val">' + vals[i].toFixed(1) + '</span></div>';
        }).join('');

        function show(clientX) {
          tip.innerHTML = html;
          tip.hidden = false;
          var box = host.getBoundingClientRect();
          var left = (clientX === null ? box.left + sx(ours) : clientX) - box.left;
          left = Math.max(8, Math.min(left - tip.offsetWidth / 2, box.width - tip.offsetWidth - 8));
          var top = plot.offsetTop + cy + rowH / 2 + 4;
          tip.style.left = left + 'px';
          tip.style.top = top + 'px';
        }
        rowG.addEventListener('pointermove', function (e) { show(e.clientX); });
        rowG.addEventListener('pointerleave', function () { tip.hidden = true; });
        rowG.addEventListener('focus', function () { show(null); });
        rowG.addEventListener('blur', function () { tip.hidden = true; });
        y += rowH;
      });
    });
  }

  /* ── Wire up ──────────────────────────────────────────────────────── */

  var charts = [['viz-siglip', SIGLIP], ['viz-clip', CLIP]];
  function drawAll() {
    charts.forEach(function (c) {
      var host = document.getElementById(c[0]);
      if (host) drawRows(host, c[1]);
    });
  }
  drawAll();

  // Hovering (or focusing) a legend entry fades every other prior method.
  Array.prototype.forEach.call(document.querySelectorAll('.viz-legend [data-s]'), function (key) {
    var host = key.closest('.viz');
    function focus(on) {
      var s = key.getAttribute('data-s');
      host.classList.toggle('is-focus', on);
      Array.prototype.forEach.call(host.querySelectorAll('circle[data-s]'), function (c) {
        c.classList.toggle('is-dim', on && c.getAttribute('data-s') !== s);
      });
    }
    key.addEventListener('pointerenter', function () { focus(true); });
    key.addEventListener('pointerleave', function () { focus(false); });
    key.addEventListener('focus', function () { focus(true); });
    key.addEventListener('blur', function () { focus(false); });
  });

  var pending;
  window.addEventListener('resize', function () {
    clearTimeout(pending);
    pending = setTimeout(drawAll, 120);
  });
})();
