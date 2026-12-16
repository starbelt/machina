// panel-access.js -- when the site sees the satellite: the measure that is optimized, drawn.
//
// Statistics over the window; a chart of the satellite's elevation at the site with the
// mask, the time above it shaded (what the solver maximizes, through a smooth step, so the
// objective and the hard count differ slightly), the passes and eclipses as bands and, on
// request, the evaluation points colored by score; a readout at the clock time; and the
// passes as rows that move the clock.
//
// DOM and SVG only, no CesiumJS: setTime and setLive are called by access-live.js and
// setSun by app.js; onSeek(seconds after the epoch) and onPoints(visible) report clicks.

import {createChart} from "./chart.js";
import {duration, h, interpolate, num, percent, utc} from "./format.js";

const HOUR = 3600;
const ECLIPSE = "rgba(128, 128, 128, 0.4)";    // the chart's eclipse bands and their legend
const PAD_S = 600;      // context shown around a pass when the chart zooms to it

function sunState(fraction) {
  return fraction === 1 ? "sunlight" : fraction === 0 ? "umbra" : "penumbra";
}

function scoreColor(score) {
  const s = Math.min(Math.max(score, 0), 1);
  return `hsl(50, 95%, ${(22 + 48 * s).toFixed(0)}%)`;
}

export function createAccessPanel(root, {onSeek = () => {}, onPoints = () => {}} = {}) {
  const stats = h("div", {class: "readout"});
  const sunStats = h("div", {class: "readout"});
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
    h("h2", {text: "Over the window"}), stats, sunStats,
    h("h2", {text: "Elevation at the site"}), chartBox,
    h("div", {class: "legend"},
      h("label", {}, showPoints, " ", pointsLabel),
      h("span", {}, h("i", {style: "background: rgba(0, 255, 255, 0.4)"}), "above the mask"),
      h("span", {}, h("i", {style: `background: ${ECLIPSE}`}), "eclipse"),
      whole),
    h("h2", {text: "Now"}), live, model,
    h("h2", {text: "Passes"}), passes);
  root.replaceChildren(empty, content);

  const chart = createChart(chartBox, {
    height: 160, xLabel: "hours after the epoch", yLabel: "deg", yRange: [-90, 90],
    xFormat: (v) => String(+v.toFixed(2)), yFormat: (v) => String(v),
    onPick: (hours) => onSeek(hours * HOUR),
  });

  let state = null;       // {access, samples, epochIso, window, hours, rows, sun}
  let lastLive = null;

  function draw() {
    const {access, samples, hours} = state;
    const mask = access.mask_deg ?? 0;
    const data = {
      bands: [
        ...(state.sun?.eclipses ?? []).map((e) => ({
          x0: e.start_s / HOUR, x1: e.end_s / HOUR, color: ECLIPSE,
          title: `Eclipse: ${duration(e.end_s - e.start_s)}`})),
        ...access.windows.map((w, i) => ({
          x0: w.rise_s / HOUR, x1: w.set_s / HOUR, color: "rgba(0, 255, 0, 0.16)",
          title: `Pass ${i + 1}: ${duration(w.duration_s)}, ` +
                 `peak ${num(w.peak_elevation_deg, 3)} deg`}))],
      areas: [{x: hours, y: access.elevation_deg, base: mask, color: "rgba(0, 255, 255, 0.4)"}],
      lines: [{x: hours, y: access.elevation_deg, color: "#ffffff", width: 1}],
      rules: [{y: mask, color: "#ffff00", label: `mask ${num(mask, 3)} deg`},
              {y: 0, color: "rgba(255, 255, 255, 0.35)", dash: "1 3"}],
      points: [],
    };
    if (showPoints.checked && samples) {
      data.points.push({x: samples.t_s.map((t) => t / HOUR), y: samples.elevation_deg,
                        colors: samples.score.map(scoreColor), r: 1.6});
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
             hours: access.t_s.map((t) => t / HOUR), rows: [], sun: null};
    sunStats.replaceChildren();                        // filled by setSun()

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
        h("td", {class: "num", text: `${num(w.peak_elevation_deg, 3)} deg`}),
        h("td", {class: "num"}));                      // sunlit: filled by setSun()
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
            h("th", {class: "num", text: "Duration"}), h("th", {class: "num", text: "Peak"}),
            h("th", {class: "num", text: "Sunlit", title: "Share of the pass with the " +
                                                          "satellite in full sunlight"})),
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

  /** {eclipses, umbra} from sun.js: the eclipse statistics, chart bands and Sunlit column. */
  function setSun(sun) {
    if (!state) { return; }
    state.sun = sun;
    const total = (spans) => spans.reduce((sum, e) => sum + e.end_s - e.start_s, 0);
    sunStats.replaceChildren(
      stat("in eclipse (Sun partly or fully hidden)", percent(total(sun.eclipses) / state.window)),
      stat("in umbra (Sun fully hidden)", percent(total(sun.umbra) / state.window)),
      stat("eclipses", String(sun.eclipses.length)),
      stat("longest eclipse",
           duration(Math.max(0, ...sun.eclipses.map((e) => e.end_s - e.start_s)))));
    state.access.windows.forEach((w, i) => {
      const dark = sun.eclipses.reduce((sum, e) => sum +
        Math.max(0, Math.min(e.end_s, w.set_s) - Math.max(e.start_s, w.rise_s)), 0);
      state.rows[i].lastChild.textContent = percent(1 - dark / w.duration_s, 0);
    });
    draw();
  }

  /**
   * {elevationDeg, azimuthDeg, rangeKm, sunVisible} measured in the browser at the clock
   * time, or null. The look angles are shown beside the model's own series as a check.
   */
  function setLive(measured) {
    lastLive = measured;
    const cell = (label, text) => h("div", {}, h("b", {text}), h("span", {text: label}));
    if (!measured) {
      live.replaceChildren(cell("elevation", "–"), cell("azimuth", "–"),
                           cell("range", "–"), cell("Sun seen from the satellite", "–"));
      return;
    }
    const inView = state && measured.elevationDeg >= (state.access.mask_deg ?? 0);
    live.replaceChildren(
      cell(inView ? "elevation, in view" : "elevation", `${num(measured.elevationDeg, 4)}°`),
      cell("azimuth", `${num(measured.azimuthDeg, 4)}°`),
      cell("range", `${num(measured.rangeKm, 5)} km`),
      cell(`Sun seen from the satellite (${sunState(measured.sunVisible)})`,
           percent(measured.sunVisible, 1)));
  }

  showPoints.addEventListener("change", () => {
    onPoints(showPoints.checked);
    if (state) { draw(); }
  });
  whole.addEventListener("click", () => chart.setView());
  setLive(null);

  return {setDesign, setTime, setLive, setSun, redraw: () => state && chart.redraw()};
}
