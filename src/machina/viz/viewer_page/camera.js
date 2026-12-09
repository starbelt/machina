// camera.js -- the camera modes.
//
// installCameras(viewer, toolbar, context) -> {getMode(), setMode(name), nextPass()}
//   toolbar   the empty <div id="cameras" class="segmented"> in the top bar; it is given one
//             button per mode and one for the Next pass action
//   context   {getScene(), getDesign()}: the Scene of designs.js for the
//             design on the globe, and the design JSON the panels are showing. Both change
//             when another design is selected, so they are asked for every time, never kept.
//   app.js does not use what is returned.
//
// Exactly one mode is on at a time, and its button is the pressed one:
//   Home       Earth-fixed frame: the whole Earth from above the site; drag and zoom are free
//   Site       the site's horizon: the camera stands at the site and turns to keep the
//              satellite in the middle of the view; the mouse is off
//   Track      a frame that moves with the satellite; a drag orbits the satellite
//   Inertial   ICRF: the camera holds still among the stars while the Earth turns underneath;
//              a drag orbits the Earth's centre
//   Next pass  an action, not a mode: puts the clock PASS_LEAD_S before the next rise, plays
//              at PASS_MULTIPLIER and goes to Site
//
// `mode` changes only in setMode(), and only render() writes the buttons. One listener on
// scene.postUpdate (onFrame) notices a design switch and does the per-frame work of Site and
// Inertial.

import {flash, listener} from "./errors.js";
import {h} from "./format.js";
import {lookAngles} from "./access-live.js";

// Nothing at the top level of this file may touch `Cesium`: app.js imports this module even
// when the CesiumJS script failed to load, and the page still has to show its panels.

// Home: the camera's height above the site (the Earth's disk is about half the canvas height).
const HOME_HEIGHT_M = 2.4e7;
const HOME_FLIGHT_S = 1.0;       // how long the Home button's flight takes; 0 would jump

// Track: where the camera rides, in the frame CesiumJS follows a satellite in (x along the
// motion, y along the orbit normal, z away from the Earth's centre): 9000 km behind and
// 6000 km above. Without any offset CesiumJS puts the camera 100 m from the satellite.
const TRACK_OFFSET_M = [-9.0e6, 0, 6.0e6];

// Site: the eye's height above the site, and the lowest the view ever looks. Without a floor
// the camera points into the ground between passes.
const EYE_M = 2;
const PITCH_FLOOR_DEG = 5;

// Next pass: the lead before the rise, and the speed (at 30x a 19 minute pass takes 38 s).
const PASS_LEAD_S = 60;
const PASS_MULTIPLIER = 30;

// The buttons, in the order they are shown. The title is the tooltip and names the frame.
const MODES = [
  {name: "home", label: "Home",
   title: "The whole Earth from above the site. Frame: Earth-fixed. Drag and zoom freely."},
  {name: "site", label: "Site",
   title: "Stand at the site and follow the satellite across its sky. Frame: the site's " +
          "horizon."},
  {name: "track", label: "Track",
   title: "Follow the satellite. Frame: moves with the satellite. Drag to orbit it."},
  {name: "inertial", label: "Inertial",
   title: "Hold the camera still among the stars while the Earth turns. Frame: inertial " +
          "(ICRF)."},
];
const NEXT_PASS = {
  label: "Next pass",
  title: "Go to just before the satellite next rises over the site, and watch from there.",
};
// What render() looks at, in a fixed order: the modes, then the action.
const NAMES = [...MODES.map((m) => m.name), "nextPass"];

// Said when the design cannot give what is asked for. The buttons are disabled in these
// cases, so the notes are only reached from code: a design switch, or a call from outside.
const WHY_NOT = {
  home: "",
  site: "This design has no site and satellite to watch from the ground.",
  track: "This design has no satellite to follow.",
  inertial: "The inertial view is not available: its frame data has not loaded.",
  nextPass: "This design has no passes to go to.",
};
const WRAP_NOTE = "That was the last pass of the window: back to the first.";

export function installCameras(viewer, toolbar, context) {
  const camera = viewer.camera;
  const clock = viewer.clock;
  const controller = viewer.scene.screenSpaceCameraController;   // the mouse and touch input
  const pitchFloor = Cesium.Math.toRadians(PITCH_FLOOR_DEG);

  // ---- state ---------------------------------------------------------------------------
  let mode = "home";
  // The Scene (designs.js) the camera was last set up for. onFrame compares it, by
  // identity, with what context.getScene() answers; a difference is a design switch.
  let seenScene = null;
  let inertialStart = null;      // inertial camera position for the first locked frame only
  let flying = false;            // true while a Home flight is under way
  let savedMultiplier = null;    // the clock speed from before Next pass changed it, or null
  let drawn = "";                // what render() last wrote; the DOM is touched on a change
  const buttons = {};            // name -> <button>

  // Scratch objects for `result` arguments: Site and Inertial run every frame.
  const sitePosition = new Cesium.Cartesian3();
  const bodyPosition = new Cesium.Cartesian3();
  const eye = new Cesium.Cartesian3();
  const offset = new Cesium.Cartesian3();
  const cartographic = new Cesium.Cartographic();
  const rotation = new Cesium.Matrix3();
  const frame = new Cesium.Matrix4();

  // ---- who is followed -------------------------------------------------------------------
  // The satellite and the site of the design on the globe: {scene, access, body, site}, each
  // null when there is none.
  function pair() {
    const scene = context.getScene() ?? null;
    if (!scene) {
      return {scene: null, access: null, body: null, site: null};
    }
    // The first access entry of the design is the pair the access panel reports on. Its JSON
    // is only used when it belongs to the design on the globe: the ids differ while a design
    // loads, and for good when a design's CZML failed (the guard of access-live.js).
    const design = context.getDesign();
    const access = (design?.id === scene.id && design.scene?.access?.[0]) || null;
    // access.body and access.site are CZML entity ids; the fallback is the Scene's first.
    const entities = scene.source.entities;
    return {
      scene,
      access,
      body: (access && entities.getById(access.body)) || scene.bodies[0] || null,
      site: (access && entities.getById(access.site)) || scene.sites[0] || null,
    };
  }

  // Whether a mode, or the Next pass action, can be used with what the design has.
  function available(name, p) {
    switch (name) {
      case "home":
        return true;
      case "track":
        return p.body !== null;
      case "site":
        return p.body !== null && p.site !== null;
      case "inertial":
        // Undefined until CesiumJS has downloaded the frame data for this time (designs.js
        // asks for each design's interval), or when viewer.js could not get it.
        return Cesium.Transforms.computeIcrfToFixedMatrix(clock.currentTime, rotation) !==
          undefined;
      case "nextPass":
        return p.body !== null && p.site !== null && (p.access?.windows?.length ?? 0) > 0;
      default:
        return false;
    }
  }

  // ---- leaving a mode --------------------------------------------------------------------
  // Undo whatever any mode may have set up: no flight, nothing tracked, the Earth-fixed
  // frame, the mouse on. The camera stays where it was (a cancelled flight stops where it
  // is), so every mode places the camera outright.
  function release() {
    // First: CesiumJS turns the mouse back on when a flight ends or is cancelled, so
    // enableInputs has to be set after this.
    camera.cancelFlight();
    viewer.trackedEntity = undefined;
    camera.lookAtTransform(Cesium.Matrix4.IDENTITY);   // back to the Earth-fixed frame
    controller.enableInputs = true;
    inertialStart = null;
    if (savedMultiplier !== null) {
      // Put back the speed from before Next pass, unless another has been set since.
      if (clock.multiplier === PASS_MULTIPLIER) {
        clock.multiplier = savedMultiplier;
      }
      savedMultiplier = null;
    }
  }

  // ---- HOME ------------------------------------------------------------------------------
  // Fly (duration in seconds) or jump (0) to HOME_HEIGHT_M above the site, looking straight
  // down. Nothing runs per frame in this mode.
  function goHome(p, duration) {
    const s = p.site?.position?.getValue(clock.currentTime, sitePosition);
    // A design with no site gets the middle of CesiumJS's own default view instead.
    const c = (s && Cesium.Cartographic.fromCartesian(s, Cesium.Ellipsoid.WGS84, cartographic))
      || Cesium.Rectangle.center(Cesium.Camera.DEFAULT_VIEW_RECTANGLE, cartographic);
    // With no orientation flyTo ends north up, looking straight down. With duration 0 the
    // camera is there, and `complete` has been called, when flyTo returns.
    camera.flyTo({
      destination: Cesium.Cartesian3.fromRadians(c.longitude, c.latitude, HOME_HEIGHT_M),
      duration,
      complete: () => { flying = false; },
      cancel: () => { flying = false; },
    });
    // For a jump `complete` has already run, so the flag must not be turned on again.
    flying = duration > 0;
  }

  // ---- TRACK -----------------------------------------------------------------------------
  // CesiumJS follows a tracked entity itself, so nothing runs per frame. `from` is where the
  // camera starts, in the frame described at TRACK_OFFSET_M.
  function enterTrack(p, from = new Cesium.Cartesian3(...TRACK_OFFSET_M)) {
    p.body.viewFrom = from;                            // read once, when the tracking starts
    viewer.trackedEntity = p.body;
  }

  // ---- INERTIAL --------------------------------------------------------------------------
  // `settled` says whether the view is one composed in Home with no flight under way. If so,
  // that view is locked. Otherwise the camera jumps to the Home view first: a flight cannot
  // run while the lock below moves the camera.
  function enterInertial(p, settled) {
    if (!settled) {
      goHome(p, 0);
    }
    // The camera's position in inertial axes, used once by holdInertial(). Without it the
    // first frame would read Earth-fixed coordinates as inertial and the camera would swing
    // about the pole by the Earth's rotation angle. available() has checked the matrix exists.
    const toIcrf = Cesium.Transforms.computeFixedToIcrfMatrix(clock.currentTime, rotation);
    inertialStart = Cesium.Matrix3.multiplyByVector(toIcrf, camera.positionWC,
                                                    new Cesium.Cartesian3());
    holdInertial(clock.currentTime);                   // now, so the view answers the click
  }

  // Runs every frame while the mode is "inertial". lookAtTransform(frame, offset) puts the
  // camera at `offset` in `frame`, looking at its origin (the Earth's centre) with its z axis
  // (celestial north) up. The frame is the inertial axes as they sit in the Earth-fixed frame
  // at `time`, so camera.position is the camera's place in inertial axes, and giving it back
  // every frame holds it there. A drag or a zoom changes camera.position and so still works;
  // the view always faces the Earth's centre, so a view tilted in Home is turned on entry.
  function holdInertial(time) {
    const toFixed = Cesium.Transforms.computeIcrfToFixedMatrix(time, rotation);
    if (!toFixed) {
      return;        // no frame data for this time
    }
    const from = inertialStart ?? Cesium.Cartesian3.clone(camera.position, offset);
    inertialStart = null;
    camera.lookAtTransform(
      Cesium.Matrix4.fromRotationTranslation(toFixed, Cesium.Cartesian3.ZERO, frame), from);
  }

  // ---- SITE ------------------------------------------------------------------------------
  // Runs every frame while the mode is "site", and once when the mode is entered.
  function standAtSite(p, time) {
    // Earth-fixed, metres. Outside the body's samples the view stays as it was.
    const s = p.site?.position?.getValue(time, sitePosition);
    const b = p.body?.position?.getValue(time, bodyPosition);
    if (!s || !b) {
      return;
    }
    // The function the access panel's readout uses, so the camera points at the numbers the
    // panel shows.
    const sky = lookAngles(b, s);
    const c = Cesium.Cartographic.fromCartesian(s, Cesium.Ellipsoid.WGS84, cartographic);
    if (!sky || !c) {
      return;
    }
    // EYE_M above the site, or above the terrain where that is higher. globe.getHeight() is
    // above the ellipsoid (not sea level), and undefined where no terrain is loaded.
    const ground = viewer.scene.globe.getHeight(c);
    const height = Math.max(c.height, ground ?? -Infinity) + EYE_M;
    // Heading and pitch at the camera are azimuth and elevation at the site. roll: 0 keeps
    // the horizon level, so near the zenith the view spins with the azimuth.
    camera.setView({
      destination: Cesium.Cartesian3.fromRadians(c.longitude, c.latitude, height,
                                                 Cesium.Ellipsoid.WGS84, eye),
      orientation: {
        heading: sky.azimuth,
        pitch: Math.max(sky.elevation, pitchFloor),
        roll: 0,
      },
    });
  }

  function enterSite(p) {
    // The view is set every frame, so a drag would fight it.
    controller.enableInputs = false;
    standAtSite(p, clock.currentTime);                 // now, so the view answers the click
  }

  // ---- setMode: the only place the mode changes -------------------------------------------
  // Returns true when the mode was entered. Entering the mode already on resets its view.
  function setMode(next, {animate = true} = {}) {
    const p = pair();
    if (!available(next, p)) {
      flash(WHY_NOT[next] ?? `There is no camera mode called "${next}".`);
      return false;
    }
    // Read before release(), which cancels the flight. A Home flight still under way is not
    // a settled view: Inertial would lock the camera wherever the flight was cut off.
    const settled = mode === "home" && !flying;
    release();
    mode = next;
    if (next === "home") {
      goHome(p, animate ? HOME_FLIGHT_S : 0);
    } else if (next === "track") {
      enterTrack(p);
    } else if (next === "inertial") {
      enterInertial(p, settled);
    } else {
      enterSite(p);
    }
    render(p);
    return true;
  }

  // ---- NEXT PASS: an action ---------------------------------------------------------------
  function nextPass() {
    const p = pair();
    if (!available("nextPass", p)) {
      flash(WHY_NOT.nextPass);
      return;
    }
    const t = Cesium.JulianDate.secondsDifference(clock.currentTime, p.scene.epoch);
    // Where the clock is put for a pass (seconds after the epoch). The windows are in order.
    const target = (w) => Math.max(0, w.rise_s - PASS_LEAD_S);
    // The first pass whose target is still ahead. The 0.001 s is what makes a second press
    // move on: the first press leaves a paused clock exactly on its target, which must then
    // no longer count as ahead. After the last pass it goes round to the first.
    let pass = p.access.windows.find((w) => target(w) > t + 0.001);
    if (!pass) {
      pass = p.access.windows[0];
      flash(WRAP_NOTE);
    }
    // The mode first: its release() puts back the speed of an earlier Next pass, so the
    // speed saved below is the one from before any Next pass.
    if (!setMode("site")) {
      return;
    }
    // A new JulianDate each time: the clock keeps the object it is given.
    clock.currentTime = Cesium.JulianDate.addSeconds(p.scene.epoch, target(pass),
                                                     new Cesium.JulianDate());
    savedMultiplier = clock.multiplier;
    clock.multiplier = PASS_MULTIPLIER;
    clock.shouldAnimate = true;        // a paused clock starts playing
  }

  // ---- the buttons ------------------------------------------------------------------------
  // The only place that writes them, from `mode` and what the design has, so a button cannot
  // go stale. Called every frame; the string comparison keeps it off the DOM unless something
  // changed.
  function render(p) {
    let state = mode;
    for (const name of NAMES) {
      state += available(name, p) ? " 1" : " 0";
    }
    if (state === drawn) {
      return;
    }
    drawn = state;
    for (const name of NAMES) {
      buttons[name].disabled = !available(name, p);
      if (name !== "nextPass") {
        buttons[name].setAttribute("aria-pressed", String(name === mode));
      }
    }
  }

  // ---- every frame ------------------------------------------------------------------------
  // scene.postUpdate is raised once a frame, after CesiumJS has applied the mouse and its
  // flights and before the frame is drawn, so a camera set here is the one it is drawn with.
  // errors.listener() is required: a throw in a scene listener ends in scene.renderError and
  // CesiumJS stops drawing.
  const onFrame = listener("The camera stopped following", (scene, time) => {
    const p = pair();

    // A design switch. app.js sets its scene a moment after designs.js has put the new
    // design on the globe, so for a frame or two the camera still works with the old one.
    if (p.scene !== seenScene) {
      const first = seenScene === null;
      seenScene = p.scene;
      if (!available(mode, p)) {
        // The new design has nothing for the mode to hold on to.
        setMode("home", {animate: false});
      } else if (first && mode === "home") {
        // The first design: the Home view replaces CesiumJS's default view.
        setMode("home", {animate: false});
      } else if (mode === "track") {
        // viewer.trackedEntity is still the old, hidden satellite. While CesiumJS tracks,
        // camera.position is the camera's place in the tracking frame; giving it to the new
        // satellite keeps the zoom and angle. With an IDENTITY transform the tracking had
        // not started and camera.position is not an offset.
        const tracking = !Cesium.Matrix4.equals(camera.transform, Cesium.Matrix4.IDENTITY);
        enterTrack(p, tracking ? Cesium.Cartesian3.clone(camera.position) : undefined);
      }
      // Site is handed the new pair below; Home and Inertial follow no entity.
    }

    if (mode === "inertial") {
      holdInertial(time);
    } else if (mode === "site") {
      standAtSite(p, time);
    }
    render(p);
  });

  // ---- install ----------------------------------------------------------------------------
  // The click handlers need no wrapper: errors.install() already turns a throw into a card.
  for (const m of MODES) {
    buttons[m.name] = h("button", {type: "button", text: m.label, title: m.title,
                                   "aria-pressed": "false",
                                   onclick: () => { setMode(m.name); }});
  }
  buttons.nextPass = h("button", {type: "button", class: "step", text: NEXT_PASS.label,
                                  title: NEXT_PASS.title, onclick: nextPass});
  toolbar.replaceChildren(...NAMES.map((name) => buttons[name]));

  // CesiumJS tracks whatever entity is double-clicked, which would start following behind
  // the back of `mode`. That action is removed; a single click still selects an entity.
  viewer.screenSpaceEventHandler.removeInputAction(
    Cesium.ScreenSpaceEventType.LEFT_DOUBLE_CLICK);

  viewer.scene.postUpdate.addEventListener(onFrame);
  render(pair());

  return {getMode: () => mode, setMode, nextPass};
}
