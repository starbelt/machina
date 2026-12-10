// chart.js -- a small dependency-free SVG chart: lines, areas, points, bands, rules, a cursor.
//
//   const chart = createChart(container, {height: 150, xLabel: "hours", onPick: (x) => ...});
//   chart.update({
//     lines:  [{x, y, color, width, dash}],           // polylines; dash: "5 3" or none
//     areas:  [{x, y, base, color, below}],           // filled between y and base where
//                                                     // y > base (below: where y < base)
//     points: [{x, y, colors, r, stroke, strokeWidth}],   // colors: one CSS colour per
//                                                     // point; stroke: a ring round each
//     bands:  [{x0, x1, color, title}],               // vertical spans
//     rules:  [{y, color, dash, label, align}],       // horizontal lines; the label sits
//                                                     // at the right end, or align: "left"
//   });
//   chart.setCursor(x);          // a vertical line at x, or null
//   chart.setView(x0, x1);       // zoom the x axis; no arguments shows everything
//
// x and y are plain arrays in data units. A click on the plot calls onPick with the x value.

const NS = "http://www.w3.org/2000/svg";
const MARGIN = {left: 36, right: 8, top: 8, bottom: 26};

function el(name, attrs = {}, text = null) {
  const node = document.createElementNS(NS, name);
  for (const [key, value] of Object.entries(attrs)) {
    node.setAttribute(key, value);
  }
  if (text !== null) {
    node.textContent = text;
  }
  return node;
}

/** About `count` round tick values covering [lo, hi]. */
function ticks(lo, hi, count = 5) {
  if (!(hi > lo)) {
    return [lo];
  }
  const raw = (hi - lo) / count;
  const power = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * power).find((s) => s >= raw);
  const out = [];
  for (let v = Math.ceil(lo / step) * step; v <= hi + 1e-9 * step; v += step) {
    out.push(Math.abs(v) < 1e-12 * step ? 0 : v);
  }
  return out;
}

function extent(groups, key) {
  let lo = Infinity;
  let hi = -Infinity;
  for (const group of groups) {
    for (const value of group[key]) {
      if (value < lo) { lo = value; }
      if (value > hi) { hi = value; }
    }
  }
  return lo <= hi ? [lo, hi] : [0, 1];
}

export function createChart(container, options = {}) {
  const {height = 150, xLabel = "", yLabel = "", yRange = null, onPick = null,
         xFormat = (v) => String(+v.toFixed(2)), yFormat = (v) => String(+v.toFixed(2))} = options;
  const svg = el("svg", {class: "chart", role: "img"});
  container.append(svg);

  let data = {lines: [], areas: [], points: [], bands: [], rules: []};
  let view = null;        // [x0, x1] or null for the full extent
  let cursorX = null;
  let scale = null;       // {x(v), y(v), invX(px), x0, x1}
  let cursorLine = null;

  function layout() {
    const width = Math.max(container.clientWidth, 160);
    const plot = {x: MARGIN.left, y: MARGIN.top, w: width - MARGIN.left - MARGIN.right,
                  h: height - MARGIN.top - MARGIN.bottom};
    const series = [...data.lines, ...data.areas, ...data.points];
    const [fx0, fx1] = extent(series, "x");
    const [x0, x1] = view ?? [fx0, fx1];
    let [y0, y1] = yRange ?? extent(series, "y");
    if (y0 === y1) { y0 -= 1; y1 += 1; }
    scale = {
      x0, x1, y0, y1, plot, width,
      x: (v) => plot.x + ((v - x0) / (x1 - x0)) * plot.w,
      y: (v) => plot.y + plot.h - ((v - y0) / (y1 - y0)) * plot.h,
      invX: (px) => x0 + ((px - plot.x) / plot.w) * (x1 - x0),
    };
  }

  function pathOf(x, y) {
    let d = "";
    let pen = false;
    for (let i = 0; i < x.length; i += 1) {
      if (x[i] < scale.x0 || x[i] > scale.x1 || y[i] === null) {
        // keep one point outside the view on each side so the line reaches the edge
        const near = (i + 1 < x.length && x[i + 1] >= scale.x0 && x[i] < scale.x0) ||
                     (i > 0 && x[i - 1] <= scale.x1 && x[i] > scale.x1);
        if (!near || y[i] === null) { pen = false; continue; }
      }
      d += `${pen ? "L" : "M"}${scale.x(x[i]).toFixed(1)},${scale.y(y[i]).toFixed(1)}`;
      pen = true;
    }
    return d;
  }

  function areaOf(x, y, base, below = false) {
    // Closed runs where y > base (or, with `below`, y < base), the crossings interpolated.
    const inside = (v) => (below ? v < base : v > base);
    let d = "";
    const yb = scale.y(base).toFixed(1);
    let open = false;
    const point = (px, py) => `L${scale.x(px).toFixed(1)},${scale.y(py).toFixed(1)}`;
    for (let i = 0; i < x.length; i += 1) {
      const above = inside(y[i]);
      if (i > 0 && above !== inside(y[i - 1])) {
        const xc = x[i - 1] + ((base - y[i - 1]) / (y[i] - y[i - 1])) * (x[i] - x[i - 1]);
        if (above) {
          d += `M${scale.x(xc).toFixed(1)},${yb}`;
          open = true;
        } else if (open) {
          d += `L${scale.x(xc).toFixed(1)},${yb}Z`;
          open = false;
        }
      } else if (above && !open) {
        d += `M${scale.x(x[i]).toFixed(1)},${yb}`;
        open = true;
      }
      if (above) {
        d += point(x[i], y[i]);
      }
    }
    if (open) {
      d += `L${scale.x(x[x.length - 1]).toFixed(1)},${yb}Z`;
    }
    return d;
  }

  function draw() {
    layout();
    const {plot, width} = scale;
    svg.replaceChildren();
    svg.setAttribute("viewBox", `0 0 ${width} ${height}`);
    svg.setAttribute("height", height);
    const clipId = `clip-${Math.random().toString(36).slice(2)}`;
    const defs = el("defs");
    const clip = el("clipPath", {id: clipId});
    clip.append(el("rect", {x: plot.x, y: plot.y, width: plot.w, height: plot.h}));
    defs.append(clip);
    svg.append(defs);

    for (const v of ticks(scale.y0, scale.y1, 4)) {
      const y = scale.y(v).toFixed(1);
      svg.append(el("line", {class: "gridline", x1: plot.x, x2: plot.x + plot.w, y1: y, y2: y}));
      svg.append(el("text", {x: plot.x - 4, y, "text-anchor": "end", "dominant-baseline": "middle"},
                    yFormat(v)));
    }
    for (const v of ticks(scale.x0, scale.x1, 6)) {
      const x = scale.x(v).toFixed(1);
      svg.append(el("line", {class: "gridline", x1: x, x2: x, y1: plot.y, y2: plot.y + plot.h}));
      svg.append(el("text", {x, y: plot.y + plot.h + 11, "text-anchor": "middle"}, xFormat(v)));
    }
    svg.append(el("rect", {class: "axis", x: plot.x, y: plot.y, width: plot.w, height: plot.h,
                           fill: "none"}));
    if (xLabel) {
      svg.append(el("text", {x: plot.x + plot.w, y: height - 3, "text-anchor": "end"}, xLabel));
    }
    if (yLabel) {
      svg.append(el("text", {x: 2, y: 8, "dominant-baseline": "middle"}, yLabel));
    }

    const body = el("g", {"clip-path": `url(#${clipId})`});
    svg.append(body);
    for (const band of data.bands ?? []) {
      const x = scale.x(band.x0);
      const rect = el("rect", {x: x.toFixed(1), y: plot.y, height: plot.h,
                               width: Math.max(scale.x(band.x1) - x, 1).toFixed(1),
                               fill: band.color});
      if (band.title) { rect.append(el("title", {}, band.title)); }
      body.append(rect);
    }
    for (const area of data.areas ?? []) {
      body.append(el("path", {d: areaOf(area.x, area.y, area.base, area.below),
                              fill: area.color, stroke: "none"}));
    }
    for (const rule of data.rules ?? []) {
      const y = scale.y(rule.y).toFixed(1);
      body.append(el("line", {x1: plot.x, x2: plot.x + plot.w, y1: y, y2: y, stroke: rule.color,
                              "stroke-width": 1, "stroke-dasharray": rule.dash ?? "4 3"}));
      if (rule.label) {
        const left = rule.align === "left";
        svg.append(el("text", {x: left ? plot.x + 3 : plot.x + plot.w - 3, y: y - 3,
                               "text-anchor": left ? "start" : "end",
                               style: `fill:${rule.color}`}, rule.label));
      }
    }
    for (const line of data.lines ?? []) {
      const path = el("path", {d: pathOf(line.x, line.y), fill: "none", stroke: line.color,
                               "stroke-width": line.width ?? 1.2, "stroke-linejoin": "round"});
      if (line.dash) { path.setAttribute("stroke-dasharray", line.dash); }
      body.append(path);
    }
    for (const group of data.points ?? []) {
      const g = el("g");
      for (let i = 0; i < group.x.length; i += 1) {
        if (group.x[i] >= scale.x0 && group.x[i] <= scale.x1) {
          g.append(el("circle", {cx: scale.x(group.x[i]).toFixed(1),
                                 cy: scale.y(group.y[i]).toFixed(1), r: group.r ?? 1.5,
                                 fill: group.colors[i], stroke: group.stroke ?? "none",
                                 "stroke-width": group.strokeWidth ?? 1}));
        }
      }
      body.append(g);
    }
    cursorLine = el("line", {class: "cursor", y1: plot.y, y2: plot.y + plot.h, visibility: "hidden"});
    body.append(cursorLine);
    placeCursor();

    if (onPick) {
      const hit = el("rect", {class: "hit", x: plot.x, y: plot.y, width: plot.w, height: plot.h});
      hit.addEventListener("click", (event) => {
        const box = svg.getBoundingClientRect();
        onPick(scale.invX(((event.clientX - box.left) / box.width) * width));
      });
      svg.append(hit);
    }
  }

  function placeCursor() {
    if (!cursorLine || !scale) { return; }
    const visible = cursorX !== null && cursorX >= scale.x0 && cursorX <= scale.x1;
    cursorLine.setAttribute("visibility", visible ? "visible" : "hidden");
    if (visible) {
      const x = scale.x(cursorX).toFixed(1);
      cursorLine.setAttribute("x1", x);
      cursorLine.setAttribute("x2", x);
    }
  }

  window.addEventListener("resize", () => draw());

  return {
    update(next) { data = {lines: [], areas: [], points: [], bands: [], rules: [], ...next}; draw(); },
    setCursor(x) { cursorX = x; placeCursor(); },
    setView(x0 = null, x1 = null) { view = x0 === null ? null : [x0, x1]; draw(); },
    redraw: draw,
  };
}
