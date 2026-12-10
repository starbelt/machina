// access-live.js -- the clock and the look angles, measured in the browser.
//
// installLive(viewer, {panel, getScene, getDesign}) -> {seek(seconds)}
//   panel         the access panel (panel-access.js), which knows no CesiumJS. It is given
//                   panel.setTime(seconds)    seconds after the scene's epoch
//                   panel.setLive(measured)   {elevationDeg, azimuthDeg, rangeKm} at the clock
//                                             time, or null when there is nothing to measure
//   getScene()    the Scene of designs.js for the design on the globe, or null
//   getDesign()   the design JSON the panels are showing
//   seek(seconds) moves the viewer's clock to epoch + seconds and updates the panel at once
//
// lookAngles(bodyPosition, sitePosition) -> {elevation, azimuth, range} | null
//   Two Earth-fixed positions in, radians, radians and metres out. The readout here and the
//   site view of camera.js both use it, so the camera and the numbers cannot disagree.
//
// One listener on the viewer's clock sends the panel the time and the look angles every
// PUSH_EVERY_MS. Every update asks getScene() and getDesign() afresh, so a design switch
// needs no code here.
//
// Python computes the same look angles (design.scene.access[0]). At its sample times the two
// agree to 0.00014 deg in elevation, 0.0011 deg in azimuth and 3 m in range. Between samples
// the panel's "Model at ..." line is a linear interpolation of samples 30 s apart, and is off
// by up to 0.80 deg and 2.8 km near the top of a high pass.

import {listener} from "./errors.js";

// Nothing at the top level may touch `Cesium`: the module is imported even when the CesiumJS
// script failed to load.

const PUSH_EVERY_MS = 200;       // how often the panel is updated, in wall-clock time

function clamp(value, low, high) {
  return Math.min(Math.max(value, low), high);
}

// Scratch objects for lookAngles(), made on its first call because of the rule above.
let scratch = null;

/**
 * Where a body is in the sky of a site.
 *
 * bodyPosition, sitePosition   Cesium.Cartesian3, Earth-fixed, metres
 * Returns {elevation, azimuth, range}: elevation in radians above the site's horizontal
 * plane, azimuth in radians clockwise from north in [0, 2 pi), range in metres. Returns null
 * when the two positions are the same point.
 */
export function lookAngles(bodyPosition, sitePosition) {
  if (scratch === null) {
    scratch = {
      toFixed: new Cesium.Matrix4(),
      toLocal: new Cesium.Matrix4(),
      local: new Cesium.Cartesian3(),
    };
  }
  // The site's east-north-up frame. "Up" is the normal of the ellipsoid, the same vertical
  // Python uses (geometry.site_ecef in machina.astro), not the direction from the Earth's
  // centre; the two differ by up to 0.19 deg, so this choice is what makes the numbers agree.
  Cesium.Transforms.eastNorthUpToFixedFrame(sitePosition, Cesium.Ellipsoid.WGS84,
                                            scratch.toFixed);
  Cesium.Matrix4.inverseTransformation(scratch.toFixed, scratch.toLocal);
  // v = (east, north, up) in metres.
  const v = Cesium.Matrix4.multiplyByPoint(scratch.toLocal, bodyPosition, scratch.local);

  const range = Cesium.Cartesian3.magnitude(v);
  if (!(range > 0)) {
    return null;                                       // the body is at the site
  }
  // asinClamped: straight overhead, rounding can push the ratio a hair past 1.
  const elevation = Cesium.Math.asinClamped(v.z / range);
  // Clockwise from north, so atan2(east, north); then from (-pi, pi] to [0, 2 pi).
  let azimuth = Math.atan2(v.x, v.y);
  if (azimuth < 0) {
    azimuth += 2 * Math.PI;
  }
  if (azimuth >= 2 * Math.PI) {
    azimuth = 0;                                       // a tiny negative angle rounds to 2 pi
  }
  return {elevation, azimuth, range};
}

export function installLive(viewer, {panel, getScene, getDesign}) {
  let lastPush = -Infinity;      // performance.now() of the last update sent to the panel

  // Scratch objects for the two positions.
  const bodyAt = new Cesium.Cartesian3();
  const siteAt = new Cesium.Cartesian3();

  // ---- measure ---------------------------------------------------------------------------
  // The look angles at `time` from the two entities' own positions, in the panel's units:
  // {elevationDeg, azimuthDeg, rangeKm}, or null when either has no position then.
  function measure(scene, access, time) {
    // `access.body` and `access.site` are entity ids of the design's CZML.
    const body = scene.source.entities.getById(access.body);
    const site = scene.source.entities.getById(access.site);
    // Earth-fixed, metres. The body's position is undefined outside its samples.
    const b = body?.position?.getValue(time, bodyAt);
    const s = site?.position?.getValue(time, siteAt);
    if (!b || !s) {
      return null;
    }

    const angles = lookAngles(b, s);
    if (!angles) {
      return null;
    }
    return {
      elevationDeg: Cesium.Math.toDegrees(angles.elevation),
      azimuthDeg: Cesium.Math.toDegrees(angles.azimuth),
      rangeKm: angles.range / 1000,
    };
  }

  // ---- one update of the panel -------------------------------------------------------------
  function push(time) {
    const scene = getScene();
    if (!scene) {
      // No design is on the globe; the panel keeps the time it has.
      panel.setLive(null);
      return;
    }
    panel.setTime(Cesium.JulianDate.secondsDifference(time, scene.epoch));

    const design = getDesign();
    const access = design?.scene?.access?.[0];
    if (!access || design.id !== scene.id) {
      // The ids differ while a design is loading (app.js switches the panels first), and for
      // good when its CZML failed: designs.js then leaves the old design on the globe. A
      // measurement of one design must not sit beside the model numbers of another.
      panel.setLive(null);
      return;
    }
    panel.setLive(measure(scene, access, time));
  }

  // ---- the clock listener ------------------------------------------------------------------
  // Clock.onTick is raised once a frame, also while the clock is paused, so a paused page
  // still follows a design switch or a drag on the timeline. errors.listener() is required:
  // a throw in a clock listener stops CesiumJS's render loop with no event and no log.
  const onTick = listener("The live readout failed", (clock) => {
    // The throttle counts wall time, not scene time. There is no "the time has not changed"
    // test: after a design switch with the clock paused, select() in app.js has put the chart
    // cursor back at 0, and only the next update from here puts it right.
    const now = performance.now();
    if (now - lastPush < PUSH_EVERY_MS) {
      return;
    }
    lastPush = now;
    push(clock.currentTime);
  });
  viewer.clock.onTick.addEventListener(onTick);

  // ---- seek --------------------------------------------------------------------------------
  // Runs inside a DOM click handler, where a throw already becomes a card (errors.install),
  // so it needs no wrapper of its own.
  function seek(seconds) {
    if (!Number.isFinite(seconds)) {
      return;
    }
    const scene = getScene();
    if (!scene) {
      panel.setTime(seconds);    // no clock to move, but the chart cursor can still answer
      return;
    }
    // A new JulianDate each time: the clock keeps the object it is given. shouldAnimate is
    // left alone: a playing clock plays on from the new time and a paused one stays paused.
    viewer.clock.currentTime = Cesium.JulianDate.addSeconds(scene.epoch,
      clamp(seconds, 0, scene.windowSeconds), new Cesium.JulianDate());

    // Update the panel now and restart the throttle, so the click is answered at once.
    lastPush = performance.now();
    push(viewer.clock.currentTime);
  }

  return {seek};
}
