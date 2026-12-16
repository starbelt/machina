// app.js -- boot order, design selection, and the last line of defense for errors.
//
//   1. the bundle: manifest.json and problem.json; without them nothing is shown
//   2. the panels: problem and access, and iterates when the bundle has the solver's log
//   3. the globe: viewer.js, then designs.js, camera.js and access-live.js; one of them
//      failing is reported and the rest of the page keeps working
//   4. the default design
//
// A design is one point in decision space (the initial guess, the solution, an iterate).
// The tabs and the iterate slider both select through select(), which loads the design's
// JSON for the panels and hands its CZML to designs.js.

import * as bundle from "./bundle.js";
import * as errors from "./errors.js";
import {gainRatio, h, headline as formatHeadline, num} from "./format.js";
import {createProblemPanel} from "./panel-problem.js";
import {createAccessPanel} from "./panel-access.js";
import {createIteratesPanel} from "./panel-iterates.js";
import {createViewer} from "./viewer.js";
import {createDesigns} from "./designs.js";
import {installCameras} from "./camera.js";
import {installLive} from "./access-live.js";
import {eclipses} from "./sun.js";

const state = {
  manifest: null, problem: null,
  design: null,         // the design JSON on screen
  initial: null,        // the initial guess, for comparison
  viewer: null, designs: null, live: null,
  scene: null,          // what designs.show() returned for the design on screen
  ticket: 0,            // the latest select() wins
};
const panels = {problem: null, access: null, iterates: null};

// What the Cesium-facing modules may ask the app for.
const context = {
  getDesign: () => state.design,
  getScene: () => state.scene,
};

function wirePanelTitles() {
  for (const button of document.querySelectorAll(".panel-title")) {
    button.addEventListener("click", () => {
      const open = button.getAttribute("aria-expanded") !== "true";
      button.setAttribute("aria-expanded", String(open));
      // A chart drawn while its panel was folded had no width to measure.
      if (open) { panels.access?.redraw(); panels.iterates?.redraw(); }
    });
  }
}

function fillHeader() {
  const {manifest} = state;
  document.title = `${manifest.title} · machina`;
  document.getElementById("title").textContent = manifest.title;

  const tabs = document.getElementById("designs");
  tabs.replaceChildren(...manifest.designs
    .filter((d) => d.kind === "initial" || d.kind === "solution")
    .map((d) => h("button", {role: "tab", "data-design": d.id, "aria-selected": "false",
                             text: d.label,
                             onclick: () => { panels.iterates?.stop(); select(d.id); }})));
}

function fillHeadline(design) {
  const spec = state.problem.objective.headline;
  const box = document.getElementById("headline");
  const start = state.manifest.designs.find((d) => d.kind === "initial");
  const parts = [h("span", {class: "label", text: spec.label})];
  if (start && start.id !== design.id) {
    parts.push(h("span", {class: "number from", text: formatHeadline(spec, start.headline)}),
               h("span", {class: "label", text: "→"}));
  }
  // The number wears the color of its design on the globe.
  const tone = {initial: "from", solution: "to"}[design.kind] ?? "iterate";
  parts.push(h("span", {class: `number ${tone}`, text: formatHeadline(spec, design.headline)}),
             h("span", {class: "label", text: spec.unit}));
  const ratio = start && start.id !== design.id
    ? gainRatio(spec, start.headline, design.headline) : null;
  if (ratio !== null) {
    parts.push(h("span", {class: "gain", text: `${num(ratio, 3)}× the start`}));
  }
  box.replaceChildren(...parts);
  box.hidden = false;
}

/** Show one design: panels first (they need only JSON), then the globe. */
async function select(id) {
  const ticket = ++state.ticket;
  const entry = bundle.entry(state.manifest, id);
  errors.status(`Loading ${entry.label}…`);
  try {
    const design = await bundle.loadDesign(state.manifest, id);
    if (ticket !== state.ticket) { return; }
    state.design = design;
    for (const tab of document.querySelectorAll("#designs button")) {
      tab.setAttribute("aria-selected", String(tab.dataset.design === id));
    }
    fillHeadline(design);
    panels.problem.setDesign(design, state.initial);
    panels.access.setDesign(design, state.problem.objective.headline);
    panels.access.setTime(0);
    panels.iterates?.setDesign(design);
    if (state.designs && entry.czml) {
      const scene = await state.designs.show(entry, design);
      if (ticket !== state.ticket) { return; }
      state.scene = scene;
      panels.access.setSun(scene.sun ??= eclipses(scene));   // computed once per design
    }
  } catch (error) {
    errors.report(error, {title: `${entry.label} could not be shown`});
  } finally {
    if (ticket === state.ticket) { errors.status(""); }
  }
}

async function startGlobe() {
  if (typeof Cesium === "undefined") {
    throw new errors.ViewerError("CesiumJS did not load",
      "The page could not fetch the CesiumJS library, so there is no globe.",
      {file: "cesium.com/downloads/cesiumjs/releases/1.133", hint:
        "Check the network connection and reload. The panels below still show the design."});
  }
  const config = window.MACHINA_CONFIG;
  if (!config) {
    errors.report(new errors.ViewerError("config.js is missing",
      "The bundle's config.js did not load, so there is no Cesium ion token.",
      {file: "config.js", hint: "Write the bundle again with machina.viz.viewer.export()."}),
      {warning: true});
  }
  state.viewer = await createViewer("globe", config ?? {ionToken: ""});
  state.designs = await errors.guard("Designs cannot be drawn on the globe",
                                     () => createDesigns(state.viewer));
  await errors.guard("The camera controls are not available",
                     () => installCameras(state.viewer, document.getElementById("cameras"), context));
  state.live = await errors.guard("The live readout is not available",
                                  () => installLive(state.viewer, {panel: panels.access, ...context}));
}

/**
 * The iterates panel, for a bundle that has the solver's iterates. Without them the panel
 * stays hidden; when the log cannot be read the page says so once and carries on.
 */
async function startIterates() {
  if (!state.manifest.files?.iterates) {
    return;
  }
  let log;
  try {
    log = await bundle.loadIterates(state.manifest);
  } catch (error) {
    errors.report(error, {title: "The solver's iterates cannot be shown", warning: true});
    return;
  }
  const box = document.getElementById("panel-iterates");
  box.hidden = false;                 // before the panel is made: its charts measure the box
  panels.iterates = createIteratesPanel(box.querySelector(".panel-body"), {
    log,
    designs: state.manifest.designs,
    spec: state.problem.objective.headline,
    start: state.manifest.designs.find((d) => d.kind === "initial")?.headline ?? null,
    chip: box.querySelector(".chip"),
    // select() resolves when the design is on the globe (or could not be shown), which is
    // what the panel's Play waits for between two steps.
    onSelect: select,
  });
}

async function main() {
  errors.install();
  wirePanelTitles();
  errors.status("Loading the bundle…");

  state.manifest = await bundle.loadManifest();
  state.problem = await bundle.loadProblem(state.manifest);
  fillHeader();

  panels.problem = createProblemPanel(
    document.querySelector("#panel-problem .panel-body"), state.problem);
  panels.access = createAccessPanel(document.querySelector("#panel-access .panel-body"), {
    // With a globe the clock is the one source of time; without one the chart still answers.
    onSeek: (seconds) => (state.live ? state.live.seek(seconds) : panels.access.setTime(seconds)),
    // One checkbox for the evaluation points: the panel draws them on its chart and the
    // globe is told here. Both start hidden.
    onPoints: (visible) => state.designs?.setPointsVisible(visible),
  });

  await startIterates();

  const start = state.manifest.designs.find((d) => d.kind === "initial");
  if (start) {
    state.initial = await errors.guard("The initial guess could not be loaded",
                                       () => bundle.loadDesign(state.manifest, start.id)) ?? null;
  }

  await errors.guard("The globe did not start", startGlobe);
  await select(state.manifest.default_design);
}

main().catch((error) => {
  errors.status("");
  errors.report(error, {title: error.title ?? "The viewer could not start"});
});
