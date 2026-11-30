/* Placement guide: drawing only. Two pure functions that turn the server's data into SVG markup:
     PGV.overlay(P)            what lies over the workspace camera image (viewBox 0 0 960 540)
     PGV.map(P, S, layer)      the arena seen from above, with the coverage layers
   P = /api/status .placement, S = /api/placement/static. No DOM access here, so the same code draws the examples
   in the documentation. Arena cm: x from the white edge to the red edge, y from the blue edge to the yellow edge. */
const PGV = (() => {
  const SIDE = {red: '#d32f2f', blue: '#1e73c8', yellow: '#f6c50f', white: '#eeeeea'};
  const CUBE = {red: '#b71c1c', blue: '#187d8c', yellow: '#e0a800'};
  const WOOD = '#c99a5e';
  const STEPS = [[30, '#1d5f8a', '#fff'], [10, '#5b9cc4', '#10202c'], [1, '#bcd6e6', '#10202c'], [0, '#f3ece0', '#6b5a43']];   // grasps within one cell width: 30+, 10-29, 1-9, none
  const esc = t => String(t).replace(/[&<>"]/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;'}[c]));
  const step = n => STEPS.find(s => n >= s[0]);

  function project(M, x, y) {            // arena cm -> pixel of the 960x540 image
    const w = M[2][0] * x + M[2][1] * y + M[2][2];
    return [960 * (M[0][0] * x + M[0][1] * y + M[0][2]) / w, 540 * (M[1][0] * x + M[1][1] * y + M[1][2]) / w];
  }
  function square(cx, cy, size, deg) {   // corners of a cube footprint, turned by deg
    const a = deg * Math.PI / 180, c = Math.cos(a), s = Math.sin(a), h = size / 2;
    return [[-h, -h], [h, -h], [h, h], [-h, h]].map(([x, y]) => [cx + x * c - y * s, cy + x * s + y * c]);
  }
  const turn = t => !t ? 0 : t.corner_first ? 45 : t.orientation === 'c1' ? 30 : t.orientation === 'c2' ? -30 : 0;
  const pts = a => a.map(p => p[0].toFixed(1) + ',' + p[1].toFixed(1)).join(' ');
  function cells(floor, cell) {
    const [w, h] = floor, nx = Math.max(1, Math.round(w / cell)), ny = Math.max(1, Math.round(h / cell));
    return {nx, ny, sx: w / nx, sy: h / ny};
  }
  function near(points, x, y, r) { let n = 0; for (const p of points) if ((p.x - x) ** 2 + (p.y - y) ** 2 <= r * r) n++; return n; }

  function overlay(P) {
    if (!P || P.mode === 'off' || !P.arena || !P.arena.cm_to_image) return '';
    const M = P.arena.cm_to_image, [w, h] = P.floor_cm, g = cells(P.floor_cm, P.cell_cm), pr = (x, y) => project(M, x, y);
    let s = '<g fill="none" stroke-linecap="round" stroke-linejoin="round">';
    let grid = '';
    for (let i = 0; i <= g.nx; i++) { const a = pr(i * g.sx, 0), b = pr(i * g.sx, h); grid += `M${a[0].toFixed(1)} ${a[1].toFixed(1)}L${b[0].toFixed(1)} ${b[1].toFixed(1)}`; }
    for (let j = 0; j <= g.ny; j++) { const a = pr(0, j * g.sy), b = pr(w, j * g.sy); grid += `M${a[0].toFixed(1)} ${a[1].toFixed(1)}L${b[0].toFixed(1)} ${b[1].toFixed(1)}`; }
    s += `<path d="${grid}" stroke="#fff" stroke-opacity=".38" stroke-width="1"/>`;
    for (const t of P.targets || []) { const p = pr(t.x, t.y); s += `<circle cx="${p[0].toFixed(1)}" cy="${p[1].toFixed(1)}" r="5" ${t.done ? 'fill="#3ad17a" stroke="#0b3d22"' : 'fill="#000" fill-opacity=".35" stroke="#fff"'} stroke-width="1.5"/>`; }
    for (const d of P.session || []) { const p = pr(d.x, d.y); s += `<circle cx="${p[0].toFixed(1)}" cy="${p[1].toFixed(1)}" r="3" fill="${CUBE[d.c] || '#fff'}" stroke="#fff" stroke-width="1"/>`; }
    const t = P.target;
    if (t) {
      const ok = !!t.on_target, col = ok ? '#3ad17a' : '#fff', q = pts(square(t.x, t.y, P.cube_cm, turn(t)).map(p => pr(p[0], p[1]))), c = pr(t.x, t.y);
      s += `<polygon points="${q}" stroke="#000" stroke-opacity=".7" stroke-width="5"/><polygon points="${q}" stroke="${col}" stroke-width="2.5" ${ok ? '' : 'stroke-dasharray="7 5"'}/>`;
      s += `<path d="M${c[0] - 7} ${c[1]}h14M${c[0]} ${c[1] - 7}v14" stroke="#000" stroke-opacity=".7" stroke-width="4"/><path d="M${c[0] - 7} ${c[1]}h14M${c[0]} ${c[1] - 7}v14" stroke="${col}" stroke-width="1.8"/>`;
    }
    if (P.cube) { const p = pr(P.cube.x, P.cube.y); s += `<circle cx="${p[0].toFixed(1)}" cy="${p[1].toFixed(1)}" r="22" stroke="#000" stroke-opacity=".6" stroke-width="5"/><circle cx="${p[0].toFixed(1)}" cy="${p[1].toFixed(1)}" r="22" stroke="${P.cube.source === 'click' ? '#ffd54a' : '#7fe3ff'}" stroke-width="2"/>`; }
    return s + '</g>';
  }

  /* layer: 'plan' | 'all' | 'guided' | 'misses' */
  function map(P, S, layer, opts) {
    opts = opts || {};
    const k = opts.scale || 9, m = 7, [w, h] = P.floor_cm, W = (w + 2 * m) * k, H = (h + 2 * m) * k, X = x => (x + m) * k, Y = y => (y + m) * k;
    const colour = P.colour, g = cells(P.floor_cm, P.cell_cm), r = P.cell_cm;
    const hist = ((S && S.grasps) || []).filter(p => p.c === colour), logged = (P.logged || []).filter(p => p.c === colour);
    const cover = layer === 'guided' ? logged : hist.concat(logged), heat = layer === 'all' || layer === 'guided';
    let s = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${W} ${H}" role="img" aria-label="Arena from above">`;
    const quad = (a, f) => `<polygon points="${pts(a.map(p => [X(p[0]), Y(p[1])]))}" fill="${f}"/>`;
    s += quad([[-m, -m], [w + m, -m], [w, 0], [0, 0]], SIDE.blue) + quad([[w + m, -m], [w + m, h + m], [w, h], [w, 0]], SIDE.red)
       + quad([[-m, h + m], [w + m, h + m], [w, h], [0, h]], SIDE.yellow) + quad([[-m, -m], [-m, h + m], [0, h], [0, 0]], SIDE.white);
    s += `<rect x="${X(0)}" y="${Y(0)}" width="${w * k}" height="${h * k}" fill="${WOOD}"/>`;
    if (heat) {
      for (let j = 0; j < g.ny; j++) for (let i = 0; i < g.nx; i++) {
        const cx = (i + .5) * g.sx, cy = (j + .5) * g.sy, n = near(cover, cx, cy, r), st = step(n);
        s += `<rect x="${X(i * g.sx) + 1}" y="${Y(j * g.sy) + 1}" width="${g.sx * k - 2}" height="${g.sy * k - 2}" rx="3" fill="${st[1]}"/><text x="${X(cx)}" y="${Y(cy) + 4}" text-anchor="middle" font-size="12" font-weight="600" fill="${st[2]}">${n}</text>`;
      }
      const ring = [];                     // on the surfaces: one count per stretch along each edge
      for (let i = 0; i < g.nx; i++) ring.push([(i + .5) * g.sx, -m / 2], [(i + .5) * g.sx, h + m / 2]);
      for (let j = 0; j < g.ny; j++) ring.push([-m / 2, (j + .5) * g.sy], [w + m / 2, (j + .5) * g.sy]);
      for (const [cx, cy] of ring) {
        const n = cover.filter(p => (p.x < 0 || p.x > w || p.y < 0 || p.y > h) && Math.abs(p.x - Math.min(w, Math.max(0, cx))) <= g.sx / 2 + (cx < 0 || cx > w ? m : 0) && Math.abs(p.y - Math.min(h, Math.max(0, cy))) <= g.sy / 2 + (cy < 0 || cy > h ? m : 0) && (cx < 0 ? p.x < 0 : cx > w ? p.x > w : cy < 0 ? p.y < 0 : p.y > h)).length;
        const st = step(n);
        s += `<circle cx="${X(cx)}" cy="${Y(cy)}" r="11" fill="${st[1]}" stroke="#0003"/><text x="${X(cx)}" y="${Y(cy) + 4}" text-anchor="middle" font-size="11" font-weight="600" fill="${st[2]}">${n}</text>`;
      }
    } else {
      let grid = '';
      for (let i = 1; i < g.nx; i++) grid += `M${X(i * g.sx)} ${Y(0)}V${Y(h)}`;
      for (let j = 1; j < g.ny; j++) grid += `M${X(0)} ${Y(j * g.sy)}H${X(w)}`;
      s += `<path d="${grid}" stroke="#fff" stroke-opacity=".45" stroke-width="1" fill="none"/>`;
    }
    if (layer === 'misses') for (const p of ((S && S.policy_failures) || []).filter(p => p.c === colour))
      s += `<path d="M${X(p.x) - 4} ${Y(p.y) - 4}l8 8m0 -8l-8 8" stroke="#1b1b1b" stroke-width="2.2" stroke-linecap="round"><title>${esc(p.p)}: failed attempt</title></path>`;
    if (layer === 'plan' || layer === 'misses') {
      for (const t of P.targets || []) s += `<circle cx="${X(t.x)}" cy="${Y(t.y)}" r="6" ${t.done ? 'fill="#2fae66" stroke="#0b3d22"' : 'fill="#fff" fill-opacity=".85" stroke="#333"'} stroke-width="1.5"/>`;
    }
    for (const d of (P.session || []).filter(d => d.c === colour)) s += `<circle cx="${X(d.x)}" cy="${Y(d.y)}" r="3.2" fill="${CUBE[d.c]}" stroke="#fff" stroke-width="1.2"/>`;
    const t = P.target;
    if (t) {
      const q = pts(square(t.x, t.y, P.cube_cm, turn(t)).map(p => [X(p[0]), Y(p[1])]));
      s += `<polygon points="${q}" fill="none" stroke="#fff" stroke-width="4.5"/><polygon points="${q}" fill="none" stroke="${t.on_target ? '#12843f' : '#111'}" stroke-width="2" ${t.on_target ? '' : 'stroke-dasharray="6 4"'}/>`;
    }
    if (P.cube) s += `<polygon points="${pts(square(P.cube.x, P.cube.y, P.cube_cm * .78, 0).map(p => [X(p[0]), Y(p[1])]))}" fill="${CUBE[colour]}" stroke="#fff" stroke-width="1.5"><title>cube: ${P.cube.x}, ${P.cube.y} cm (${esc(P.cube.source)})</title></polygon>`;
    const lab = (x, y, t, fill) => `<text x="${X(x)}" y="${Y(y)}" text-anchor="middle" font-size="11" font-weight="700" fill="${fill}" opacity=".85">${t}</text>`;
    if (!heat) s += lab(w / 2, -m + 2.2, 'BLUE', '#fff') + lab(w / 2, h + m - 1, 'YELLOW', '#3b2f00') + `<text transform="translate(${X(-m + 2.4)} ${Y(h / 2)}) rotate(-90)" text-anchor="middle" font-size="11" font-weight="700" fill="#555">WHITE</text><text transform="translate(${X(w + m - 1.4)} ${Y(h / 2)}) rotate(90)" text-anchor="middle" font-size="11" font-weight="700" fill="#fff" opacity=".85">RED</text>`;
    return s + '</svg>';
  }

  function legend(layer) {
    if (layer === 'all' || layer === 'guided')
      return 'Grasps within one cell width: ' + STEPS.slice().reverse().map((s, i, a) => `<span style="display:inline-block;width:11px;height:11px;border-radius:2px;background:${s[1]};border:1px solid #0003;vertical-align:-1px"></span> ${s[0] === 0 ? '0' : s[0] + (i === a.length - 1 ? '+' : '–' + (a[i + 1][0] - 1))}`).join(' &nbsp; ');
    if (layer === 'misses') return '✕ failed policy attempt (last evaluation day) &nbsp; ○ target &nbsp; ● placed this session';
    return '○ target &nbsp; <span style="color:#2fae66">●</span> done &nbsp; ● placed this session &nbsp; ▢ next target &nbsp; ■ cube now';
  }
  return {overlay, map, legend, project, cells};
})();
if (typeof module !== 'undefined') module.exports = PGV;
