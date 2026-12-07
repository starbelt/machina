// app.js: loads the scene machina wrote (scene.czml, scene.json, config.js), fills the overlay,
// and wires the toggle and camera buttons. No positions are computed here; everything comes
// from the CZML. The ICRF data has to be preloaded before the CZML loads.

const ui = {
  title: document.getElementById("title"),
  results: document.getElementById("results"),
  status: document.getElementById("status"),
  toggleInitial: document.getElementById("btn-toggle-initial"),
  camTarget: document.getElementById("btn-cam-target"),
  camTrack: document.getElementById("btn-cam-track"),
  camInertial: document.getElementById("btn-cam-inertial"),
  camHome: document.getElementById("btn-cam-home"),
};

function setStatus(text) {
  ui.status.textContent = text;
}

function createViewer(config) {
  // set the ion token (should be in your .env, loaded by config.js)
  if (config.ionToken) {
    Cesium.Ion.defaultAccessToken = config.ionToken;
  }
  // create the viewer
  const viewer = new Cesium.Viewer("cesiumContainer", {
    shouldAnimate: true,
    navigationInstructionsInitiallyVisible: false,
    terrain: config.ionToken ? Cesium.Terrain.fromWorldTerrain() : undefined
  })
  // enable lighting for the globe
  viewer.scene.globe.enableLighting = true;
  return viewer;
}

async function loadScene() {
  const response = await fetch("scene.json?v=" + Date.now());
  if (!response.ok) throw new Error("scene.json: HTTP " + response.status);
  return response.json();
}

function fillOverlay(scene) {
  ui.title.textContent = scene.title;
  ui.results.innerHTML = "";
  for (const [label, value] of scene.overlay) {
    const row = document.createElement("tr");
    const cellLabel = document.createElement("td");
    cellLabel.textContent = label;
    const cellValue = document.createElement("td");
    cellValue.textContent = value;
    row.appendChild(cellLabel);
    row.appendChild(cellValue);
    ui.results.appendChild(row);
  }
}

async function preloadIcrf(scene) {
  const epoch = Cesium.JulianDate.fromIso8601(scene.epoch);
  // Match the scene time to the time we propagated the satellites over t0 - T to t0 + 2T
  const start = Cesium.JulianDate.addSeconds(epoch, -scene.period_s, new Cesium.JulianDate());
  const stop = Cesium.JulianDate.addSeconds(epoch, 2 * scene.period_s, new Cesium.JulianDate());
  
  try {
    await Cesium.Transforms.preloadIcrfFixed(new Cesium.TimeInterval({start, stop}));
    setStatus("ICRF data preloaded");
  } catch (err) {
    setStatus("ICRF data unavailable; TEME fallback");
    console.warn(err);
  }
}

async function loadCzml(viewer) {
  // load the czml data source written by the coverage_cesium.py script
  const source = await Cesium.CzmlDataSource.load("scene.czml?v=" + Date.now());
  if (!source) throw new Error("Failed to load scene.czml");
  
  await viewer.dataSources.add(source);
  return source;
}

function wireToggle(source, scene) {
  const group = source.entities.getById(scene.groups.initial);

  // hiding the parent hides the whole group: ring, trail, dots and model
  ui.toggleInitial.addEventListener("click", () => {
    group.show = !group.show;
    ui.toggleInitial.textContent = group.show ? "Hide initial guess" : "Show initial guess";
  });
  
}

// Camera modes
let inertialView = false;

function resetCamera(viewer) {
  // just resets the camera
  viewer.trackedEntity = undefined;
  inertialView = false;
  viewer.camera.lookAtTransform(Cesium.Matrix4.IDENTITY);
}

function wireCameras(viewer, source, scene) {
  const byId = (id) => source.entities.getById(id);
  const target = byId(scene.entities.target);
  const satellite = byId(scene.entities.satellite);

  // flyTo: a one-off flight to Washington DC
  ui.camTarget.addEventListener("click", () => {
    resetCamera(viewer);
    viewer.flyTo(target, {offset: new Cesium.HeadingPitchRange(0, -0.6, 4e6)});
  });

  // trackedEntity: ride along with the solved satellite
  ui.camTrack.addEventListener("click", () => {
    resetCamera(viewer);
    viewer.trackedEntity = satellite;
  });

  // lookAtTransform every frame: the inertial view. The Earth turns under a fixed camera
  // (the ICRF lock from assignment 1).
  function icrfLock(sceneObj, time) {
    if (!inertialView || sceneObj.mode !== Cesium.SceneMode.SCENE3D) return;
    const icrfToFixed = Cesium.Transforms.computeIcrfToFixedMatrix(time);
    if (!Cesium.defined(icrfToFixed)) return;

    const transform = Cesium.Matrix4.fromRotationTranslation(icrfToFixed);
    const offset = Cesium.Cartesian3.clone(viewer.camera.position);
    viewer.camera.lookAtTransform(transform, offset);

  }
  viewer.scene.postUpdate.addEventListener(icrfLock);

  ui.camInertial.addEventListener("click", () => {
    const entering = !inertialView;
    resetCamera(viewer);
    inertialView = entering;

    if (entering) {
      viewer.camera.lookAtTransform(Cesium.Matrix4.IDENTITY, new Cesium.Cartesian3(0, -3.0e7, 2.0e7));
    }
    ui.camInertial.textContent = entering ? "Earth view" : "Inertial view";
  });

  // home
  ui.camHome.addEventListener("click", () => {
    resetCamera(viewer);
    viewer.camera.flyHome(1.0);
  });
}

async function main() {
  const config = window.MACHINA_CONFIG || {};
  const viewer = createViewer(config);
  const scene = await loadScene();
  fillOverlay(scene);
  await preloadIcrf(scene);
  const source = await loadCzml(viewer);
  wireToggle(source, scene);
  wireCameras(viewer, source, scene);

  setStatus(`ICRF data preloaded; scene loaded: ${source.entities.values.length} entities, ${source.entities.values.filter((e) => Cesium.defined(e.model)).length} models`);
  window.machinaViewer = viewer; // for the browser console
  window.machinaSource = source;
}

main().catch((err) => {
  setStatus("failed to load the scene: " + err.message);
  console.error(err);
});
