// panel-iterates.js -- the solver's path: a slider over its iterates and two charts.
//
// createIteratesPanel(root, {log, designs, spec, start, chip, onSelect})
//     -> {setDesign(design), stop(), redraw()}
//   root      the panel's body element (#panel-iterates .panel-body)
//   log       iterates.json (bundle.loadIterates): one entry per iterate in every list
//   designs   manifest.designs, for the label and kind of the design an iterate is drawn by
//   spec      problem.objective.headline, {label, unit, sense, format}
//   start     the initial guess's headline number, or null: what "x the start" compares with
//   chip      the element in the panel's title that names the design on screen, or null
//   onSelect  (designId) => Promise. Shows that design everywhere on the page (select() in
//             app.js) and resolves once it is on the globe, or could not be shown.
//   setDesign(design)   called whenever a design goes on screen, whoever chose it; puts the
//                       slider and the cursors on the iterate that design stands for
//   stop()              stops playing
//   redraw()            draws the charts again (a hidden or folded box has no width to measure)
//
// The slider has one stop per iterate that has a design (log.design[k] is not null); the
// charts show every iterate. Left: the watched number. Right: IPOPT's inf_du ("optimality")
// and inf_pr ("constraints") on a log scale, in the solver's scaled units, with its tolerance
// as a rule; it is left out when the plugin reports neither.
//
// log.design[0] is "initial" when iterate 0 is exactly the initial guess, and log.design[last]
// is "solution" when the last iterate is exactly the solution. When IPOPT moved the guess (it
// pushes a guess that sits on a bound inside), iterate 0 is a design of its own and the
// Initial guess tab is a point the slider does not have; the cursors are hidden for it.
//
// DOM and SVG only: no CesiumJS.

import {createChart} from "./chart.js";
import {gainRatio, h, headline as formatHeadline, num} from "./format.js";

const STEP_MS = 600;             // how long each iterate stays up while playing
const CHART_HEIGHT = 104;        // pixels
const LOG_FLOOR = -16;           // log10 of the smallest error drawn; an exact 0 is drawn here

// The colour of each kind of design, as on the globe (machina.viz.viewer._COLORS) and in
// the top bar (style.css: --initial, --accent, --iterate).
const COLOURS = {initial: "#ffa500", solution: "#00ffff", iterate: "#bea0ff"};
// Legend names. "start" and not "initial guess": each chart head has to fit on one line, and
// the rule on the chart says "start" as well.
const KIND_NAMES = {initial: "start", iterate: "iterate", solution: "solution"};
const NOT_DRAWN = "rgba(190, 160, 255, 0.35)";    // a dot for an iterate without a design
const GAIN_FILL = "rgba(190, 160, 255, 0.18)";
const DUAL = "#ffffff";          // the optimality line
const PRIMAL = "#aaaaaa";        // the constraints line (dashed)
const TOLERANCE = "#ffff00";
const RING = "#ffffff";          // around the dot of the iterate the slider is on

const DOT = "·";            // the separator in the readout
const TIMES = "×";          // as in the top bar: "3.91x the start" with a real cross

const HINTS = {
  optimality: "inf_du: IPOPT's dual infeasibility. How far the point is from one where no " +
              "small step improves the objective, in the solver's scaled units.",
  constraints: "inf_pr: IPOPT's primal infeasibility. How far the point is outside its " +
               "constraints, in the solver's scaled units.",
};

function clamp(value, low, high) {
  return Math.min(Math.max(value, low), high);
}

/** log10 for the error chart: null stays null, and 0 (or less) sits on the floor. */
function log10(value) {
  if (value === null || value === undefined) {
    return null;
  }
  return value > 0 ? Math.max(Math.log10(value), LOG_FLOOR) : LOG_FLOOR;
}

/** [lowest, highest] of the numbers in the lists given, nulls skipped; null when none. */
function extent(...lists) {
  let low = Infinity;
  let high = -Infinity;
  for (const list of lists) {
    for (const value of list ?? []) {
      if (value !== null && value !== undefined) {
        low = Math.min(low, value);
        high = Math.max(high, value);
      }
    }
  }
  return low <= high ? [low, high] : null;
}

/** A legend entry: a square (or, with `line`, a short line in that style) and a name. */
function key(colour, text, {line = null, title = null} = {}) {
  const mark = line === null
    ? h("i", {style: `background: ${colour}`})
    : h("i", {class: "line", style: `border-top: 2px ${line} ${colour}`});
  return h("span", {title}, mark, text);
}

const sleep = (ms) => new Promise((resolve) => { window.setTimeout(resolve, ms); });
// A tick label only where the tick is a whole number: iterates and powers of ten are.
const whole = (v) => (Number.isInteger(v) ? String(v) : "");

export function createIteratesPanel(root, {log, designs, spec, start = null, chip = null,
                                           onSelect = async () => {}}) {
  const last = log.count - 1;
  const iterate = log.iteration;                  // [0, 1, ..., last]: the x of both charts
  const entries = new Map(designs.map((d) => [d.id, d]));
  const stops = iterate.filter((k) => log.design[k] !== null);
  // The kind of the design that draws iterate k, or null when it has none.
  const kindOf = (k) => (log.design[k] === null ? null
    : entries.get(log.design[k])?.kind ?? "iterate");
  const dotColours = iterate.map((k) => (kindOf(k) === null ? NOT_DRAWN
    : COLOURS[kindOf(k)] ?? COLOURS.iterate));

  // ---- state ---------------------------------------------------------------------------
  let current = null;       // the iterate the readout and the cursors are on, or null when
                            // the design on screen is not on the slider
  let playing = false;
  let run = 0;              // counts play() calls: a loop that is no longer the newest ends

  // ---- the gain chart: what it needs that never changes -----------------------------------
  // The start is the initial guess's number when the bundle has one, so "x the start" here
  // and in the top bar mean the same thing; otherwise it is iterate 0's.
  const base = start ?? log.headline[0];
  const [gainLow, gainHigh] = extent(log.headline, [base]) ?? [0, 1];
  const gainPad = 0.08 * (gainHigh - gainLow) || 1;
  const gainAxis = spec.format === "percent"
    ? (v) => `${+(100 * v).toFixed(2)}%`
    : (v) => num(v, 2);
  // Dots only where there is a number (the bundle writes a non-finite one as null).
  const dotted = iterate.filter((k) => log.headline[k] !== null);

  // ---- the error chart: the same -----------------------------------------------------------
  const dual = log.inf_du ? log.inf_du.map(log10) : null;
  const primal = log.inf_pr ? log.inf_pr.map(log10) : null;
  const hasErrors = Boolean(dual || primal);
  const tolerance = log.tolerance > 0 ? Math.log10(log.tolerance) : null;
  const errorSpan = extent(dual, primal, tolerance === null ? [] : [tolerance]) ?? [-1, 0];
  const errorLow = Math.max(Math.floor(errorSpan[0]), LOG_FLOOR);
  const errorHigh = Math.max(Math.ceil(errorSpan[1]), errorLow + 1);

  // ---- DOM -----------------------------------------------------------------------------
  const playButton = h("button", {class: "action play", text: "Play"});
  const back = h("button", {class: "action", text: "<", title: "Previous iterate",
                            "aria-label": "Previous iterate"});
  const forward = h("button", {class: "action", text: ">", title: "Next iterate",
                               "aria-label": "Next iterate"});
  // The slider counts stops, not iterates: its value is a position in `stops`.
  const slider = h("input", {type: "range", min: "0", step: "1", value: "0",
                             max: String(Math.max(stops.length - 1, 0)),
                             "aria-label": "Iterate"});
  const readout = h("div", {class: "now"});
  const gainBox = h("div");
  const errorBox = h("div");

  const kinds = ["initial", "iterate", "solution"].filter((kind) =>
    iterate.some((k) => kindOf(k) === kind));
  root.replaceChildren(
    h("div", {class: "iterate-controls"}, playButton, back, forward, slider, readout),
    h("div", {class: hasErrors ? "iterate-charts" : "iterate-charts single"},
      h("div", {},
        h("div", {class: "chart-head"},
          h("h2", {text: spec.label}),
          h("div", {class: "legend"},
            kinds.map((kind) => key(COLOURS[kind], KIND_NAMES[kind])))),
        gainBox),
      hasErrors && h("div", {},
        h("div", {class: "chart-head"},
          h("h2", {text: "Solver's error"}),
          h("div", {class: "legend"},
            dual && key(DUAL, "optimality", {line: "solid", title: HINTS.optimality}),
            primal && key(PRIMAL, "constraints", {line: "dashed", title: HINTS.constraints}))),
        errorBox)));

  // A click on either chart goes to the nearest iterate that has a design.
  const pick = (x) => {
    const k = clamp(Math.round(x), 0, last);
    let nearest = 0;
    stops.forEach((at, position) => {
      if (Math.abs(at - k) < Math.abs(stops[nearest] - k)) {
        nearest = position;
      }
    });
    stop();
    if (stops.length) {
      go(nearest);
    }
  };
  const gainChart = createChart(gainBox, {
    height: CHART_HEIGHT, xLabel: "iterate", yRange: [gainLow - gainPad, gainHigh + gainPad],
    xFormat: whole, yFormat: gainAxis, onPick: pick,
  });
  const errorChart = hasErrors ? createChart(errorBox, {
    height: CHART_HEIGHT, xLabel: "iterate", yRange: [errorLow, errorHigh],
    // The axis is log10 of the error: a tick at -5 reads 1e-5.
    xFormat: whole, yFormat: (v) => (v === 0 ? "1" : whole(v) && `1e${v}`), onPick: pick,
  }) : null;

  // Half an iterate of room at both ends, so the first and the last dot are whole: the
  // chart clips at its frame. Both charts get the same view, so their x axes line up.
  gainChart.setView(-0.6, last + 0.6);
  errorChart?.setView(-0.6, last + 0.6);

  // ---- what the charts draw for iterate k (null: no iterate is marked) -------------------
  function gainData(k) {
    const data = {
      // The gain, shaded: between the curve and the start, on the side that is better.
      areas: [{x: iterate, y: log.headline, base, color: GAIN_FILL,
               below: spec.sense === "minimize"}],
      rules: [{y: base, color: COLOURS.initial, label: `start ${formatHeadline(spec, base)}`}],
      lines: [{x: iterate, y: log.headline, color: COLOURS.iterate, width: 1.6}],
      points: [{x: dotted, y: dotted.map((i) => log.headline[i]),
                colors: dotted.map((i) => dotColours[i]), r: 2.6}],
    };
    if (k !== null && log.headline[k] !== null) {
      data.points.push({x: [k], y: [log.headline[k]], colors: [dotColours[k]], r: 4.5,
                        stroke: RING, strokeWidth: 1.5});
    }
    return data;
  }

  function errorData(k) {
    const data = {rules: [], lines: [], points: []};
    if (tolerance !== null) {
      // Labelled on the chart, at the left: on the right the two lines end close to it.
      data.rules.push({y: tolerance, color: TOLERANCE, dash: "1 3", align: "left",
                       label: `tolerance ${num(log.tolerance, 1)}`});
    }
    for (const [series, colour, dash] of [[primal, PRIMAL, "5 3"], [dual, DUAL, null]]) {
      if (!series) {
        continue;
      }
      data.lines.push({x: iterate, y: series, color: colour, width: dash ? 1.3 : 1.6, dash});
      if (k !== null && series[k] !== null) {
        data.points.push({x: [k], y: [series[k]], colors: [colour], r: 3.5,
                          stroke: "#000000", strokeWidth: 1});
      }
    }
    return data;
  }

  // ---- PAINT: the one place the controls, the readout and the charts are written ---------
  function paint() {
    const position = current === null ? -1 : stops.indexOf(current);
    if (position >= 0) {
      slider.value = String(position);       // setting the value raises no "input" event
    }
    const walkable = stops.length > 1;
    slider.disabled = !walkable;
    playButton.disabled = !walkable;
    playButton.textContent = playing ? "Pause" : "Play";
    back.disabled = position <= 0;
    forward.disabled = !stops.length || position >= stops.length - 1;

    if (current === null) {
      readout.replaceChildren(h("span", {class: "note",
        text: "the design on screen is not an iterate of the solve"}));
    } else {
      const value = log.headline[current];
      const ratio = gainRatio(spec, start, value);
      const parts = [`${current} of ${last}`, formatHeadline(spec, value)];
      // Not for the initial guess itself: "1x the start" says nothing.
      if (ratio !== null && kindOf(current) !== "initial") {
        parts.push(`${num(ratio, 3)}${TIMES} the start`);
      }
      readout.textContent = parts.join(`  ${DOT}  `);
    }

    gainChart.update(gainData(current));
    gainChart.setCursor(current);
    if (errorChart) {
      errorChart.update(errorData(current));
      errorChart.setCursor(current);
    }
  }

  // ---- GO: put the slider on a stop and ask the page to show its design -------------------
  // The readout and the cursors move here, at once. The panels and the globe follow when the
  // design has loaded: app.js then calls setDesign(), which lands on the same iterate. In a
  // quick drag select() lets only the newest design through, so none pulls the slider back.
  function go(position) {
    current = stops[position];
    paint();
    return onSelect(log.design[current]);
  }

  // ---- PLAY ------------------------------------------------------------------------------
  // Step through the stops, STEP_MS apart. Each step waits for its design to be on the globe
  // before the pause starts, so a slow download slows the playback and never skips a design.
  // From the last stop, or from a design that is not on the slider, it starts at the first.
  async function play() {
    const mine = ++run;
    playing = true;
    paint();
    try {
      let position = current === null ? -1 : stops.indexOf(current);
      if (position >= stops.length - 1) {
        position = -1;
      }
      while (mine === run && position < stops.length - 1) {
        position += 1;
        await go(position);
        if (mine !== run || position === stops.length - 1) {
          break;
        }
        await sleep(STEP_MS);
      }
    } finally {
      // Only the newest loop may say that playing is over: an older one ends here too,
      // after stop() or a second play() has taken over.
      if (mine === run) {
        playing = false;
        paint();
      }
    }
  }

  function stop() {
    if (playing) {
      run += 1;                 // the running loop sees this and ends at its next check
      playing = false;
      paint();
    }
  }

  // ---- the controls ------------------------------------------------------------------------
  playButton.addEventListener("click", () => (playing ? stop() : play()));
  back.addEventListener("click", () => {
    stop();
    go(Math.max(stops.indexOf(current) - 1, 0));
  });
  forward.addEventListener("click", () => {
    stop();
    // From a design that is not on the slider (indexOf gives -1) this goes to the first stop.
    go(Math.min(stops.indexOf(current) + 1, stops.length - 1));
  });
  slider.addEventListener("input", () => {
    // Read the slider first: stop() repaints, and a repaint puts the slider back on the
    // iterate that was playing.
    const position = Number(slider.value);
    stop();
    go(position);
  });

  // ---- the rest of the contract ------------------------------------------------------------
  function setDesign(design) {
    const k = log.design.indexOf(design.id);
    current = k === -1 ? null : k;
    if (chip) {
      chip.replaceChildren(
        h("i", {style: `background: ${COLOURS[design.kind] ?? COLOURS.iterate}`}),
        design.label);
    }
    paint();
  }

  function redraw() {
    gainChart.redraw();
    errorChart?.redraw();
  }

  paint();
  return {setDesign, stop, redraw};
}
