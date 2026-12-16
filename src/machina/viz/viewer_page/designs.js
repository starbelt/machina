// designs.js -- one design on the globe at a time, from its CZML.
//
// createDesigns(viewer) -> {show, current, setPointsVisible}
//   show(entry, design) -> Promise<Scene>   puts the design (its manifest row and its JSON)
//                                           on the globe and keeps the clock's place and
//                                           speed; rejects with a ViewerError
//   current() -> Scene | null               the Scene on the globe
//   setPointsVisible(visible)               the evaluation points; hidden to begin with
//
// Scene = {id, source, epoch, windowSeconds, bodies, sites}: the CzmlDataSource, the
// JulianDate of t = 0, the length of the clock interval in seconds, and the body and site
// entities in the order of design.scene.
//
// Added here, because the CZML cannot carry them: the orbit ring with its shadowed arc
// dashed, the Sun arrow, the note when the clock loops, the evaluation points, and the
// check of every model file.

import {ViewerError, flash, listener, report} from "./errors.js";
import {url} from "./bundle.js";
import {preloadIcrf} from "./viewer.js";
import {sunFixed, sunFraction} from "./sun.js";

// Nothing at the top level may touch `Cesium`: app.js imports this module even when the
// CesiumJS script failed to load.

const RING_VERTICES = 1440;      // points around one orbit; see buildRing() for why so many
const RING_WIDTH = 1.5;          // pixels
const RING_ALPHA = 0.75;         // white, a little see-through, so the trail reads on top
const SHADE_EVERY_S = 600;       // scene seconds between two splits of the ring
const SUN_ARROW_M = 2.0e6;       // length of the arrow from the satellite toward the Sun
const SITE_MODEL_NEAR_M = 100;   // a site's model is not drawn from closer than this
const ICRF_PAD_S = 60;           // load frame data this far past both ends of the window
const POINT_PIXELS = [2, 5];     // an evaluation point's size at score 0 and at score 1
const RESTART_NOTE = "End of the window: the clock is back at the epoch.";
const REWRITE_HINT = "Write the bundle again with machina.viz.viewer.export().";
const MODEL_MISSING_HINT = "Copy the models/ folder with the bundle, or write the bundle " +
                           "again with machina.viz.viewer.export(models=...).";
const MODEL_DAMAGED_HINT = "Replace the file with a binary glTF 2.0 (.glb) that opens in " +
                           "another viewer, then write the bundle again.";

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
  //   ring     a Cesium.PolylineCollection (the inertial ring) given a shade(time), or null
  //   points   a Cesium.PointPrimitiveCollection (the evaluation points), or null
  //   added    whether scene.source is in viewer.dataSources yet
  const loaded = new Map();      // design id -> Promise<Item>; a design is loaded once
  let active = null;             // the Item on the globe, or null before the first show()
  let ticket = 0;                // counts show() calls; only the newest may change the globe
  let pointsWanted = false;      // the toggle; applied to whichever design is active
  const modelChecks = new Map(); // model URL -> Promise<boolean>; a model file is checked once

  // ---- LOAD ------------------------------------------------------------------------------
  // Fetch and build one design. Nothing here touches viewer.clock or viewer.dataSources, so
  // a load overtaken by a later click cannot disturb the design on screen.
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
    // The site view (camera.js) stands at the site, which is inside the site's model: at
    // true scale the model would fill the view.
    for (const site of scene.sites) {
      if (site.model) {
        site.model.distanceDisplayCondition =
          new Cesium.DistanceDisplayCondition(SITE_MODEL_NEAR_M);
      }
    }
    checkModels(source, epoch);                        // not awaited; see MODELS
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

  // ---- MODELS ------------------------------------------------------------------------------
  // CesiumJS only logs an entity's model that fails to load: the page gets no event and no
  // rejected promise. So each model file is loaded here once, hidden, and a failure becomes
  // a warning card. Model.fromGltfAsync rejects for a missing or unreadable file;
  // Model.errorEvent reports a bad buffer or texture once the scene works on the model.
  // load() does not wait for any of this.
  function checkModels(source, time) {
    for (const entity of source.entities.values) {
      const uri = entity.model?.uri?.getValue(time);
      if (!uri) {
        continue;
      }
      modelLoads(Cesium.Resource.createIfNeeded(uri)).then((loads) => {
        if (!loads) {
          // Without this CesiumJS would ask for the file again for every design.
          entity.model = undefined;
        }
      });
    }
  }

  // Whether the model file loads. Never rejects: a failure is reported here, once per file.
  function modelLoads(resource) {
    const href = resource.url;
    if (!modelChecks.has(href)) {
      modelChecks.set(href, tryModel(resource).then(() => true, async (cause) => {
        const {what, hint} = await modelFailure(href, cause);
        report(new ViewerError("A model is not drawn",
          `${what} The objects that use it are drawn as points.`,
          {file: href, hint, cause}), {warning: true});
        return false;
      }));
    }
    return modelChecks.get(href);
  }

  // Resolves when CesiumJS has the model ready to draw, rejects with what stopped it.
  async function tryModel(resource) {
    // Textures are loaded before the model counts as ready, so a bad one is found here too.
    const model = await Cesium.Model.fromGltfAsync(
      {url: resource.clone(), show: false, incrementallyLoadTextures: false});
    const primitives = viewer.scene.primitives;
    primitives.add(model);               // hidden, but the scene still works on it each frame
    try {
      await new Promise((resolve, reject) => {
        model.readyEvent.addEventListener(resolve);
        model.errorEvent.addEventListener(reject);
      });
    } finally {
      primitives.remove(model);          // remove() also destroys it
    }
  }

  // {what, hint} for the card. CesiumJS's error carries no HTTP status, so the server is
  // asked for it; when the file is there, the last line of CesiumJS's message is the cause.
  async function modelFailure(href, cause) {
    try {
      const response = await fetch(href, {method: "HEAD", cache: "no-cache"});
      if (!response.ok) {
        return {what: `The server answered HTTP ${response.status} for the model file.`,
                hint: MODEL_MISSING_HINT};
      }
    } catch {
      return {what: "The request for the model file failed before the server answered.",
              hint: MODEL_MISSING_HINT};
    }
    const detail = String(cause?.message ?? cause).trim().split("\n").pop();
    return {what: `CesiumJS could not read the model file (${detail}).`,
            hint: MODEL_DAMAGED_HINT};
  }

  // ---- RING --------------------------------------------------------------------------------
  // The orbit as a closed curve that keeps still in the inertial frame; the CZML trail is
  // the Earth-fixed track, which never closes. Built once per design from one period of
  // positions, each rotated to the inertial frame of its own time; turnRing() rotates the
  // curve back every frame. At 1440 vertices a chord sags 20 m from the arc (310 m at 360).
  async function buildRing(scene, design) {
    const specs = design.scene?.bodies ?? [];
    if (specs.length === 0) {
      return null;
    }
    // false, after a warning card, when the Earth orientation data did not load: no ring.
    const ready = await preloadIcrf(scene.epoch, scene.source.clock.stopTime, ICRF_PAD_S);
    if (!ready) {
      return null;
    }

    const ring = new Cesium.PolylineCollection();
    const material = Cesium.Material.fromType("Color",
      {color: Cesium.Color.WHITE.withAlpha(RING_ALPHA)});
    const shadow = Cesium.Material.fromType("PolylineDash",
      {color: Cesium.Color.WHITE.withAlpha(RING_ALPHA), dashLength: 12});
    const splits = [];                                 // one per ring: (sun) => sets its arcs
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
      // Two polylines: the arc in sunlight and the arc where the Earth hides some of the
      // Sun. The vertices are inertial and so is CesiumJS's Sun, so they compare directly.
      const lit = ring.add({width: RING_WIDTH, material});
      const dark = ring.add({width: RING_WIDTH, material: shadow});
      splits.push((sun) => {
        const hidden = vertices.map((vertex) => sunFraction(vertex, sun) < 1);
        // Start at the first hidden vertex after a sunlit one, so that each arc is one run.
        const first = Math.max(hidden.findIndex((h, j) => h && !hidden.at(j - 1)), 0);
        const turned = [...vertices.slice(first), ...vertices.slice(0, first + 1)];   // closed
        let count = 0;
        while (count < RING_VERTICES && hidden[(first + count) % RING_VERTICES]) {
          count += 1;
        }
        dark.positions = turned.slice(0, count + 1);
        dark.show = count > 0;
        lit.positions = turned.slice(count);
        lit.show = count < RING_VERTICES;
      });
    });

    if (ring.length === 0) {
      ring.destroy();
      return null;
    }
    // The shadow moves around the ring about 1 deg a day, so turnRing() repeats the split.
    let shadedAt = null;
    ring.shade = (time) => {
      if (shadedAt &&
          Math.abs(Cesium.JulianDate.secondsDifference(time, shadedAt)) < SHADE_EVERY_S) {
        return;
      }
      shadedAt = Cesium.JulianDate.clone(time);
      const sun = Cesium.Simon1994PlanetaryPositions.computeSunPositionInEarthInertialFrame(time);
      splits.forEach((split) => split(sun));
    };
    ring.shade(scene.epoch);
    ring.show = false;                                 // show() turns it on
    return viewer.scene.primitives.add(ring);
  }

  // ---- POINTS ------------------------------------------------------------------------------
  // The points the objective was evaluated at. design.scene.samples[k] = {body, site, label,
  // t_s, score, weight, elevation_deg}; score is the smooth in-view indicator, 0 to 1. One
  // collection holds them all; the positions are Earth-fixed and need no per-frame work.
  function buildPoints(scene, design) {
    const groups = design.scene?.samples ?? [];
    const points = new Cesium.PointPrimitiveCollection();
    const time = new Cesium.JulianDate();
    const where = new Cesium.Cartesian3();
    const color = new Cesium.Color();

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
        // The color ramp of scoreColor() in panel-access.js. add() copies the position and
        // the color, so the scratch objects can be reused.
        points.add({
          position: here,
          pixelSize: POINT_PIXELS[0] + (POINT_PIXELS[1] - POINT_PIXELS[0]) * score,
          color: Cesium.Color.fromHsl(50 / 360, 0.95, 0.22 + 0.48 * score, 1.0, color),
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

    // The clock. Assigning clockTrackedDataSource copies source.clock to viewer.clock and
    // zooms the timeline; shouldAnimate is left alone. The viewer also does this by itself
    // one tick after a source is added, which would put the time back at the epoch;
    // assigning it here first makes that a no-op.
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
  // All go through errors.listener(): a throw in a function CesiumJS calls every frame stops
  // its render loop, and from a clock listener it does so silently (see viewer.js).

  // The ring's positions are inertial, so every frame its modelMatrix is set to the
  // inertial-to-fixed rotation of the time about to be drawn. The satellite drifts from its
  // ring by up to 12 m over 15 orbits, likely because the model's inertial frame is the
  // fixed frame turned by GMST alone while CesiumJS's ICRF also has precession and nutation.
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
    ring.shade(time);
  });
  viewer.scene.preUpdate.addEventListener(turnRing);

  // One arrow for the page, from the first body of the design on the globe toward the Sun.
  // CesiumJS asks for its two ends every frame; undefined hides it.
  viewer.entities.add({
    name: "Direction to the Sun",
    polyline: {
      positions: new Cesium.CallbackProperty(listener("The Sun arrow failed", (time) => {
        const body = active?.scene.bodies[0]?.position?.getValue(time);
        if (!body) {
          return undefined;
        }
        const toSun = Cesium.Cartesian3.subtract(sunFixed(time), body, new Cesium.Cartesian3());
        Cesium.Cartesian3.normalize(toSun, toSun);
        Cesium.Cartesian3.multiplyByScalar(toSun, SUN_ARROW_M, toSun);
        return [body, Cesium.Cartesian3.add(body, toSun, toSun)];
      }), false),
      width: 8,
      arcType: Cesium.ArcType.NONE,
      material: new Cesium.PolylineArrowMaterialProperty(Cesium.Color.YELLOW),
    },
  });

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
