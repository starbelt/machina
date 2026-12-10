// panel-access.js -- when the site sees the satellite: the measure that is optimized, drawn.
//
// The elevation of the satellite at the site over the whole window, the mask as a rule, and
// the time above the mask shaded: that shaded time over the window is what the solver
// maximizes (through a smooth step, so the objective and the hard count differ slightly and
// both are shown). The points the objective was evaluated at can be laid over the curve,
// coloured by their score; the same checkbox reports its state through onPoints(visible),
// which app.js passes to the globe. Below it: pass statistics, a readout at the clock time,
// and the passes as rows that move the clock.
//
// This module is DOM and SVG only. It knows no CesiumJS: access-live.js feeds it the clock
// (setTime) and the look angles it measures in the browser (setLive), and is told where to
// move the clock through onSeek(seconds after the epoch).

import {createChart} from "./chart.js";
import {duration, h, interpolate, num, percent, utc} from "./format.js";

const HOUR = 3600;
const PAD_S = 600;      // context shown around a pass when the chart zooms to it

function scoreColour(score) {
  const s = Math.min(Math.max(score, 0), 1);
  return `hsl(50, 95%, ${(22 + 48 * s).toFixed(0)}%)`;
}

export function createAccessPanel(root, {onSeek = () => {}, onPoints = () => {}} = {}) {
  const stats = h("div", {class: "readout"});
  const chartBox = h("div");
  const showPoints = h("input", {type: "checkbox"});
  const pointsLabel = h("span", {text: "evaluation points"});
  const whole = h("button", {class: "action", text: "Whole window"});
  const live = h("div", {class: "readout"});
  const model = h("p", {class: "note"});
  const passes = h("div", {class: "windows"});
  const empty = h("p", {class: "note", hidden: true,
    text: "This design has no access analysis: no component of the problem describes a site."});
  const content = h("div", {},
    h("h2", {text: "Over the window"}), stats,
    h("h2", {text: "Elevation at the site"}), chartBox,
    h("div", {class: "legend"},
      h("label", {}, showPoints, " ", pointsLabel),
      h("span", {}, h("i", {style: "background: rgba(0, 255, 255, 0.4)"}), "above the mask"),
      whole),
    h("h2", {text: "Now"}), live, model,
    h("h2", {text: "Passes"}), passes);
  root.replaceChildren(empty, content);

  const chart = createChart(chartBox, {
    height: 160, xLabel: "hours after the epoch", yLabel: "deg", yRange: [-90, 90],
    xFormat: (v) => String(+v.toFixed(2)), yFormat: (v) => String(v),
    onPick: (hours) => onSeek(hours * HOUR),
  });

  let state = null;       // {access, samples, epochIso, hours, rows}
  let lastLive = null;

  function draw() {
    const {access, samples, hours} = state;
    const mask = access.mask_deg ?? 0;
    const data = {
      bands: access.windows.map((w, i) => ({
        x0: w.rise_s / HOUR, x1: w.set_s / HOUR, color: "rgba(0, 255, 0, 0.16)",
        title: `Pass ${i + 1}: ${duration(w.duration_s)}, peak ${num(w.peak_elevation_deg, 3)} deg`})),
      areas: [{x: hours, y: access.elevation_deg, base: mask, color: "rgba(0, 255, 255, 0.4)"}],
      lines: [{x: hours, y: access.elevation_deg, color: "#ffffff", width: 1}],
      rules: [{y: mask, color: "#ffff00", label: `mask ${num(mask, 3)} deg`},
              {y: 0, color: "rgba(255, 255, 255, 0.35)", dash: "1 3"}],
      points: [],
    };
    if (showPoints.checked && samples) {
      data.points.push({x: samples.t_s.map((t) => t / HOUR), y: samples.elevation_deg,
                        colors: samples.score.map(scoreColour), r: 1.6});
    }
    chart.update(data);
  }

  function stat(label, text) {
    return h("div", {}, h("b", {text}), h("span", {text: label}));
  }

  function setDesign(design, spec) {
    const scene = design.scene;
    const access = scene?.access?.[0];
    empty.hidden = Boolean(access);
    content.hidden = !access;
    if (!access) {
      state = null;
      return;
    }
    const samples = scene.samples?.find((s) => s.body === access.body && s.site === access.site)
      ?? null;
    const site = scene.sites.find((s) => s.id === access.site);
    state = {access, samples, epochIso: scene.epoch.iso, window: scene.window_s,
             hours: access.t_s.map((t) => t / HOUR), rows: []};

    const summary = access.summary;
    stats.replaceChildren(
      stat(`${spec.label}: the objective (smooth step)`, percent(design.headline)),
      stat(`time above ${num(access.mask_deg, 3)} deg (hard count)`, percent(summary.fraction)),
      stat("passes", String(summary.passes)),
      stat("mean pass", duration(summary.mean_pass_s)),
      stat("longest pass", duration(summary.longest_pass_s)),
      stat("longest gap", duration(summary.longest_gap_s)));

    pointsLabel.textContent = samples
      ? `the ${samples.t_s.length} evaluation points, by score (chart and globe)`
      : "no evaluation points";
    showPoints.disabled = !samples;

    state.rows = access.windows.map((w, i) => {
      const row = h("tr", {title: "Move the clock to this pass"},
        h("td", {text: String(i + 1)}),
        h("td", {text: utc(state.epochIso, w.rise_s) + (w.open_start ? " (already up)" : "")}),
        h("td", {class: "num", text: duration(w.duration_s)}),
        h("td", {class: "num", text: `${num(w.peak_elevation_deg, 3)} deg`}));
      row.addEventListener("click", () => {
        chart.setView(Math.max(w.rise_s - PAD_S, 0) / HOUR,
                      Math.min(w.set_s + PAD_S, state.window) / HOUR);
        onSeek(w.rise_s);
      });
      return row;
    });
    passes.replaceChildren(access.windows.length
      ? h("table", {class: "grid"},
          h("tr", {}, h("th", {text: "#"}), h("th", {text: `Rise at ${site?.label ?? "the site"} (UTC)`}),
            h("th", {class: "num", text: "Duration"}), h("th", {class: "num", text: "Peak"})),
          state.rows)
      : h("p", {class: "note", text: "The site never sees the satellite above the mask in this window."}));

    chart.setView();
    draw();
    setLive(lastLive);
  }

  /** The clock is `seconds` after the epoch: moves the cursor and marks the pass in view. */
  function setTime(seconds) {
    if (!state) { return; }
    chart.setCursor(seconds / HOUR);
    const {access} = state;
    access.windows.forEach((w, i) => {
      state.rows[i].classList.toggle("now", seconds >= w.rise_s && seconds <= w.set_s);
    });
    const el = interpolate(access.t_s, access.elevation_deg, seconds);
    const range = interpolate(access.t_s, access.range_km, seconds);
    model.textContent = `Model at ${utc(state.epochIso, seconds)} UTC: elevation ` +
      `${num(el, 4)} deg, range ${num(range, 5)} km.`;
  }

  /**
   * Look angles measured in the browser at the clock time, or null when there are none:
   * {elevationDeg, azimuthDeg, rangeKm}. Shown beside the model's own series as a check.
   */
  function setLive(measured) {
    lastLive = measured;
    const cell = (label, text) => h("div", {}, h("b", {text}), h("span", {text: label}));
    if (!measured) {
      live.replaceChildren(cell("elevation", "–"), cell("azimuth", "–"),
                           cell("range", "–"));
      return;
    }
    const inView = state && measured.elevationDeg >= (state.access.mask_deg ?? 0);
    live.replaceChildren(
      cell(inView ? "elevation, in view" : "elevation", `${num(measured.elevationDeg, 4)}°`),
      cell("azimuth", `${num(measured.azimuthDeg, 4)}°`),
      cell("range", `${num(measured.rangeKm, 5)} km`));
  }

  showPoints.addEventListener("change", () => {
    onPoints(showPoints.checked);
    if (state) { draw(); }
  });
  whole.addEventListener("click", () => chart.setView());
  setLive(null);

  return {setDesign, setTime, setLive, redraw: () => state && chart.redraw()};
}
