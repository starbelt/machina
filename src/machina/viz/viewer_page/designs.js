// designs.js -- one design on the globe at a time, from its CZML.
//
// createDesigns(viewer) -> {show, current, setPointsVisible}
//
//   show(entry, design) -> Promise<Scene>
//     entry    the manifest's row for the design: {id, label, kind, czml, data, window_s, ...}
//     design   its JSON (designs/<id>.json), already loaded; design.scene has the analysis
//     Puts the design on the globe in place of the one before and hands it the viewer's
//     clock, keeping the place in time and the playback speed. When the CZML cannot be loaded
//     it rejects with an errors.ViewerError and the design that was on the globe stays there.
//   current() -> Scene | null       the Scene on the globe
//   setPointsVisible(visible)       show or hide the evaluation points; hidden to begin with
//
//   Scene = {
//     id,                      // the design id
//     source,                  // the Cesium.CzmlDataSource
//     epoch,                   // Cesium.JulianDate of the scene's t = 0 (the clock start)
//     windowSeconds,           // length of the clock interval
//     bodies: [Cesium.Entity], // moving entities, in the order of design.scene.bodies
//     sites:  [Cesium.Entity], // fixed entities, in the order of design.scene.sites
//   }
//
// A design's CZML (machina.viz.viewer._scene_packets) has a document packet with the clock
// (epoch to epoch + window, LOOP_STOP), an entity per site and per body under the ids of the
// design's JSON, each body's position sampled in the FIXED frame (metres) with a one-period
// trail, and a link per access pair shown inside the visit windows. Added here, because the
// CZML cannot carry them: the inertial orbit ring, a note when the clock loops, and the
// evaluation points of the objective.

import {ViewerError, flash, listener} from "./errors.js";
import {url} from "./bundle.js";
import {preloadIcrf} from "./viewer.js";

// Nothing at the top level of this file may touch `Cesium`. app.js imports this module even
// when the CesiumJS script failed to load; a throw during the import would take the panels
// down with the globe.

const RING_VERTICES = 1440;      // points around one orbit; see buildRing() for why so many
const RING_WIDTH = 1.5;          // pixels
const RING_ALPHA = 0.75;         // white, a little see-through, so the trail reads on top
const ICRF_PAD_S = 60;           // load frame data this far past both ends of the window
const POINT_PIXELS = [2, 5];     // an evaluation point's size at score 0 and at score 1
const RESTART_NOTE = "End of the window: the clock is back at the epoch.";
const REWRITE_HINT = "Write the bundle again with machina.viz.viewer.export().";

/** What went wrong, in a few words: an HTTP status when the error has one, else its text. */
function reason(error) {
  if (error?.statusCode) {
    return `HTTP ${error.statusCode}`;
  }
  return error?.message ?? String(error);
}

function clamp(value, low, high) {
  return Math.min(Math.max(value, low), high);
}

export function createDesigns(viewer) {
  // ---- state ---------------------------------------------------------------------------
  // Item = {scene, ring, points, added}: everything one design owns on the globe.
  //   ring     a Cesium.PolylineCollection (the inertial ring), or null
  //   points   a Cesium.PointPrimitiveCollection (the evaluation points), or null
  //   added    whether scene.source is in viewer.dataSources yet
  const loaded = new Map();      // design id -> Promise<Item>; a design is loaded once
  let active = null;             // the Item on the globe, or null before the first show()
  let ticket = 0;                // counts show() calls; only the newest may change the globe
  let pointsWanted = false;      // the toggle; applied to whichever design is active

  // ---- LOAD ------------------------------------------------------------------------------
  // Fetch and build one design. Nothing here touches viewer.clock or viewer.dataSources, so
  // a load overtaken by a later click cannot disturb the design on screen. The ring and the
  // points go into viewer.scene.primitives hidden.
  async function load(entry, design) {
    let source;
    try {
      // A missing file or bad JSON rejects; a 404 arrives with error.statusCode = 404.
      source = await Cesium.CzmlDataSource.load(url(entry.czml));
    } catch (cause) {
      throw new ViewerError(`${entry.label} cannot be drawn`,
        `Its scene file did not load (${reason(cause)}).`,
        {file: entry.czml, hint: REWRITE_HINT, cause});
    }

    // source.clock only describes the CZML's clock; the clock that runs is viewer.clock.
    const clock = source.clock;
    if (!clock) {
      throw new ViewerError(`${entry.label} cannot be drawn`,
        "Its scene file has no clock, so the page cannot tell when the scene happens.",
        {file: entry.czml, hint: REWRITE_HINT});
    }
    // Cloned: viewer.clock is later given this same JulianDate object as its startTime.
    const epoch = Cesium.JulianDate.clone(clock.startTime);
    const windowSeconds = Cesium.JulianDate.secondsDifference(clock.stopTime, epoch);

    const scene = {
      id: entry.id, source, epoch, windowSeconds,
      bodies: entities(source, design.scene?.bodies, "body", entry),
      sites: entities(source, design.scene?.sites, "site", entry),
    };
    const ring = await buildRing(scene, design);
    const points = buildPoints(scene, design);
    return {scene, ring, points, added: false};
  }

  // The entities the design's JSON names, in its order. An id the CZML does not have can
  // only mean the two files of the design come from different exports.
  function entities(source, specs, what, entry) {
    return (specs ?? []).map((spec) => {
      const entity = source.entities.getById(spec.id);
      if (!entity) {
        throw new ViewerError(`${entry.label} cannot be drawn`,
          `Its data file names the ${what} "${spec.id}", which its scene file does not have.`,
          {file: `${entry.czml} and ${entry.data}`, hint: REWRITE_HINT});
      }
      return entity;
    });
  }

  // ---- RING --------------------------------------------------------------------------------
  // The orbit as a closed curve that keeps still in the inertial frame while the Earth turns
  // under it; the CZML trail is the Earth-fixed track, which never closes. Here, once per
  // design: one period of the body's Earth-fixed positions, each rotated to the inertial
  // frame with the rotation of its own time. Every frame, turnRing() rotates the whole curve
  // back to the Earth-fixed frame of the current time, which is the frame CesiumJS draws in.
  // The ring is drawn as chords: at 1440 vertices a chord sags 20 m from the true arc; at 360
  // the sag is 310 m, which shows when a camera follows the satellite closely.
  async function buildRing(scene, design) {
    const specs = design.scene?.bodies ?? [];
    if (specs.length === 0) {
      return null;
    }
    // preloadIcrf (viewer.js) waits for CesiumJS's Earth orientation tables and resolves
    // false, after showing a warning card, when they cannot be had. No ring then.
    const ready = await preloadIcrf(scene.epoch, scene.source.clock.stopTime, ICRF_PAD_S);
    if (!ready) {
      return null;
    }

    const ring = new Cesium.PolylineCollection();
    const material = Cesium.Material.fromType("Color",
      {color: Cesium.Color.WHITE.withAlpha(RING_ALPHA)});
    // Scratch objects for the `result` arguments below.
    const time = new Cesium.JulianDate();
    const fixed = new Cesium.Cartesian3();
    const toIcrf = new Cesium.Matrix3();

    specs.forEach((spec, index) => {
      const position = scene.bodies[index].position;   // a SampledPositionProperty
      const period = spec.period_s;
      if (!position || !(period > 0)) {
        return;                                        // nothing to draw for this body
      }
      const vertices = [];
      for (let j = 0; j < RING_VERTICES; j += 1) {
        Cesium.JulianDate.addSeconds(scene.epoch, (j * period) / RING_VERTICES, time);
        // getValue answers in the FIXED frame, and undefined outside the samples.
        const here = position.getValue(time, fixed);
        const rotation = Cesium.Transforms.computeFixedToIcrfMatrix(time, toIcrf);
        if (!here || !rotation) {
          return;                                      // window shorter than one orbit
        }
        // A new Cartesian3 per vertex: the polyline keeps these objects.
        vertices.push(Cesium.Matrix3.multiplyByVector(rotation, here, new Cesium.Cartesian3()));
      }
      vertices.push(vertices[0]);                      // close the curve
      ring.add({positions: vertices, width: RING_WIDTH, material});
    });

    if (ring.length === 0) {
      ring.destroy();
      return null;
    }
    ring.show = false;                                 // show() turns it on
    return viewer.scene.primitives.add(ring);
  }

  // ---- POINTS ------------------------------------------------------------------------------
  // The points the objective was evaluated at. design.scene.samples[k] = {body, site, label,
  // t_s, score, weight, elevation_deg}; the last four are arrays of equal length, and score
  // is the smooth in-view indicator the objective integrates, 0 to 1. One collection holds
  // them all, which costs far less than an entity each. The positions are Earth-fixed and
  // need no per-frame work: a point marks where the satellite is at that sample time.
  function buildPoints(scene, design) {
    const groups = design.scene?.samples ?? [];
    const points = new Cesium.PointPrimitiveCollection();
    const time = new Cesium.JulianDate();
    const where = new Cesium.Cartesian3();
    const colour = new Cesium.Color();

    for (const group of groups) {
      const position = scene.source.entities.getById(group.body)?.position;
      if (!position) {
        continue;
      }
      for (let i = 0; i < group.t_s.length; i += 1) {
        Cesium.JulianDate.addSeconds(scene.epoch, group.t_s[i], time);
        const here = position.getValue(time, where);
        if (!here) {
          continue;
        }
        const score = clamp(group.score[i], 0, 1);
        // The colour ramp of scoreColour() in panel-access.js. add() copies the position and
        // the colour, so the scratch objects can be reused.
        points.add({
          position: here,
          pixelSize: POINT_PIXELS[0] + (POINT_PIXELS[1] - POINT_PIXELS[0]) * score,
          color: Cesium.Color.fromHsl(50 / 360, 0.95, 0.22 + 0.48 * score, 1.0, colour),
        });
      }
    }

    if (points.length === 0) {
      points.destroy();
      return null;
    }
    points.show = false;                               // show() and the toggle turn it on
    return viewer.scene.primitives.add(points);
  }

  // ---- SHOW --------------------------------------------------------------------------------
  function setVisible(item, visible) {
    item.scene.source.show = visible;
    if (item.ring) {
      item.ring.show = visible;
    }
    if (item.points) {
      item.points.show = visible && pointsWanted;
    }
  }

  async function show(entry, design) {
    // The ticket: after the wait below, a call whose number is no longer the newest has been
    // overtaken by a later click and must leave the globe alone (as select() in app.js).
    const mine = ++ticket;

    // The map holds the promise, not the result, so two quick clicks on the same new design
    // share one download. A failed load is forgotten again, so the next click can retry.
    if (!loaded.has(entry.id)) {
      const pending = load(entry, design);
      pending.catch(() => {
        if (loaded.get(entry.id) === pending) {
          loaded.delete(entry.id);
        }
      });
      loaded.set(entry.id, pending);
    }
    const item = await loaded.get(entry.id);          // rejects with the ViewerError of load()
    if (mine !== ticket || item === active) {
      return item.scene;                               // overtaken, or already on screen
    }
    // From here to the end nothing waits, so the ticket needs no second check.

    // A switch keeps the clock's offset into the window and its speed; both are read before
    // the clock is handed over.
    const clock = viewer.clock;
    const kept = active && {
      offset: Cesium.JulianDate.secondsDifference(clock.currentTime, active.scene.epoch),
      multiplier: clock.multiplier,
    };

    if (active) {
      setVisible(active, false);
    }
    if (!item.added) {
      // add() puts the source in the collection one tick later. It is not awaited: the
      // lines below must run before that tick (see the clock note).
      viewer.dataSources.add(item.scene.source);
      item.added = true;
    }
    active = item;
    setVisible(item, true);

    // The clock. Assigning clockTrackedDataSource copies startTime, stopTime, currentTime,
    // multiplier, clockRange and clockStep from source.clock to viewer.clock and zooms the
    // timeline. It leaves shouldAnimate alone and does nothing when the source is already
    // the tracked one. The viewer also does this by itself one tick after a source is added,
    // which would put the time back at the epoch; assigning it here first makes that a no-op.
    viewer.clockTrackedDataSource = item.scene.source;
    if (kept) {
      // The windows differ between designs, hence the clamp. A new JulianDate, because the
      // clock keeps the object it is given.
      clock.currentTime = Cesium.JulianDate.addSeconds(item.scene.epoch,
        clamp(kept.offset, 0, item.scene.windowSeconds), new Cesium.JulianDate());
      clock.multiplier = kept.multiplier;
    }
    return item.scene;
  }

  // ---- listeners that live as long as the page -------------------------------------------
  // Both go through errors.listener(): a throw in a function CesiumJS calls every frame stops
  // its render loop, and from a clock listener it does so silently (see viewer.js).

  // The ring's positions are inertial, so every frame its modelMatrix is set to the
  // inertial-to-fixed rotation of the time about to be drawn, which scene.preUpdate passes.
  // The satellite drifts from its ring by up to 12 m over 15 orbits, likely because the
  // model's inertial frame is the fixed frame turned by GMST alone while CesiumJS's ICRF also
  // carries precession and nutation.
  const toFixed = new Cesium.Matrix3();
  const turnRing = listener("The orbit ring stopped turning", (scene, time) => {
    const ring = active?.ring;
    if (!ring) {
      return;
    }
    const rotation = Cesium.Transforms.computeIcrfToFixedMatrix(time, toFixed);
    if (rotation) {                                    // undefined outside the preloaded dates
      ring.modelMatrix = Cesium.Matrix4.fromRotation(rotation, ring.modelMatrix);
    }
  });
  viewer.scene.preUpdate.addEventListener(turnRing);

  // The CZML clock is LOOP_STOP: past stopTime the time wraps to startTime, and the
  // satellite jumps with it. Clock.onStop is raised exactly at that wrap.
  const noteRestart = listener("The end-of-window note failed", (clock) => {
    if (active && clock.clockRange === Cesium.ClockRange.LOOP_STOP) {
      flash(RESTART_NOTE);
    }
  });
  viewer.clock.onStop.addEventListener(noteRestart);

  // ---- the rest of the contract ------------------------------------------------------------
  function setPointsVisible(visible) {
    pointsWanted = Boolean(visible);
    if (active?.points) {
      active.points.show = pointsWanted;
    }
  }

  return {show, current: () => (active ? active.scene : null), setPointsVisible};
}
