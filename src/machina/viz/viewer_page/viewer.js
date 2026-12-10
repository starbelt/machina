// viewer.js -- the CesiumJS viewer: token, imagery and terrain, and its failure modes.
//
// createViewer(containerId, config) -> Promise<Cesium.Viewer>
//   containerId   "globe", the id of the full-window div
//   config        {ionToken: string}; the token is "" when the bundle was written without one
//   Throws an errors.ViewerError when CesiumJS cannot create its view (no WebGL); app.js
//   reports it and the panels keep working.
// preloadIcrf(start, stop, padSeconds) -> Promise<boolean>, described at the function.
//
// With a token the globe has Cesium ion world imagery and terrain. With no token, or when ion
// does not serve it, it has the Natural Earth II imagery that ships inside CesiumJS, on a
// smooth ellipsoid, and a warning card says so. A render loop that stopped becomes a card.
//
// The clock comes from each design's CZML document packet (designs.js), not from here.

import * as errors from "./errors.js";

const NATURAL_EARTH = "Assets/Textures/NaturalEarthII";   // a folder of the CesiumJS build

// Widgets the page replaces or has no use for. Their buttons would sit hidden under the top
// bar: camera.js owns "home", and the base layer is chosen here.
const WIDGETS_OFF = {
  baseLayerPicker: false,       // also required for the `baseLayer` option to be honoured
  geocoder: false,
  homeButton: false,
  sceneModePicker: false,
  navigationHelpButton: false,
  // Its iframe logs "Blocked script execution in 'about:blank'" whenever an entity is
  // selected. The panels show what it would.
  infoBox: false,
  // A render failure goes to errors.report(), not to CesiumJS's own panel.
  showRenderLoopErrors: false,
};

/** What went wrong, in a few words: an HTTP status when the error has one, else its text. */
function describe(error) {
  if (error?.statusCode) {
    return `HTTP ${error.statusCode}`;
  }
  return error?.message ?? String(error);
}

/** The imagery that needs no account: Natural Earth II, served with the CesiumJS build. */
function naturalEarthLayer() {
  const layer = Cesium.ImageryLayer.fromProviderAsync(
    Cesium.TileMapServiceImageryProvider.fromUrl(Cesium.buildModuleUrl(NATURAL_EARTH)));
  layer.errorEvent.addEventListener((error) => {
    errors.report(new errors.ViewerError("No imagery could be loaded",
      `The built-in Natural Earth imagery did not load (${describe(error)}), so the globe ` +
      "is drawn without a map.",
      {hint: "Check the network connection and reload."}), {warning: true});
  });
  return layer;
}

/**
 * Fall back when ion does not serve what was asked of it. The imagery layer and the terrain
 * each raise an errorEvent when their provider cannot be created (a refused token is a 401
 * on the first request); either one shows the warning, once, and each puts its own
 * replacement in place.
 */
function watchIon(viewer, ionLayer, terrain) {
  let told = false;
  const tell = (error) => {
    if (told) {
      return;
    }
    told = true;
    errors.report(new errors.ViewerError("Cesium ion is not available",
      `Cesium ion did not serve its imagery or terrain (${describe(error)}). The globe uses ` +
      "the built-in Natural Earth imagery and no terrain instead.",
      {hint: "The token may have expired or be restricted to another site's URL (the public " +
             "demo's token only works on that site), or ion cannot be reached. Check " +
             "CESIUM_ION_TOKEN in .env and write the bundle again."}), {warning: true});
  };
  ionLayer.errorEvent.addEventListener((error) => {
    tell(error);
    if (!viewer.isDestroyed()) {
      viewer.imageryLayers.remove(ionLayer, true);
      viewer.imageryLayers.add(naturalEarthLayer(), 0);
    }
  });
  // While ion terrain loads, the scene has no terrain provider, and a globe without one is
  // not drawn. When ion refuses, nothing else fills that gap: give the scene the ellipsoid.
  terrain.errorEvent.addEventListener((error) => {
    tell(error);
    if (!viewer.isDestroyed()) {
      viewer.scene.terrainProvider = new Cesium.EllipsoidTerrainProvider();
    }
  });
}

export async function createViewer(containerId, config) {
  const token = (config?.ionToken ?? "").trim();
  const useIon = token !== "";
  if (useIon) {
    Cesium.Ion.defaultAccessToken = token;
  } else {
    errors.report(new errors.ViewerError("No Cesium ion token",
      "This bundle was written without a Cesium ion token, so the globe uses the built-in " +
      "Natural Earth imagery and no terrain.",
      {hint: "For satellite imagery and terrain, put CESIUM_ION_TOKEN in .env and write the " +
             "bundle again."}), {warning: true});
  }

  const baseLayer = useIon ? Cesium.ImageryLayer.fromWorldImagery() : naturalEarthLayer();
  const terrain = useIon ? Cesium.Terrain.fromWorldTerrain() : undefined;

  let viewer;
  try {
    viewer = new Cesium.Viewer(containerId, {
      ...WIDGETS_OFF,
      baseLayer,
      terrain,
      shouldAnimate: true,
    });
  } catch (cause) {
    throw new errors.ViewerError("The globe did not start",
      `CesiumJS could not create its view: ${describe(cause)}`,
      {hint: "The globe needs WebGL. Turn on hardware acceleration in the browser, or try " +
             "another browser or device. The panels still show the design.", cause});
  }

  if (useIon) {
    watchIon(viewer, baseLayer, terrain);
  }

  // CesiumJS stops its render loop after an error and, with its own panel off, shows nothing.
  let stopTold = false;
  viewer.scene.renderError.addEventListener((scene, error) => {
    stopTold = true;
    errors.report(new errors.ViewerError("The globe stopped rendering",
      `CesiumJS hit an error while drawing and stopped: ${describe(error)}`,
      {hint: "Reload the page to start it again. The panels still show the design."}));
  });
  // renderError only covers errors raised while the scene draws. A throw anywhere else in a
  // frame, in a viewer.clock listener for one, also stops the loop, with no event and no log
  // (hence errors.listener()). The only trace is useDefaultRenderLoop having turned false, so
  // it is looked at once a second. Nothing on this page turns that loop off on purpose.
  const watch = window.setInterval(() => {
    if (viewer.isDestroyed()) {
      window.clearInterval(watch);
    } else if (!viewer.useDefaultRenderLoop && !stopTold) {
      stopTold = true;
      errors.report(new errors.ViewerError("The globe stopped rendering",
        "CesiumJS stopped drawing after an error outside its scene, most likely in a " +
        "listener on the viewer's clock. CesiumJS does not log that error.",
        {hint: "Reload the page to start it again. To find the cause, wrap the page's " +
               "clock listeners in errors.listener(). The panels still show the design."}));
    }
  }, 1000);

  viewer.scene.globe.enableLighting = true;
  return viewer;
}

/**
 * Load the data CesiumJS needs to rotate between the Earth-fixed and the inertial (ICRF)
 * frame over [start, stop] (Cesium.JulianDate, a design's clock interval), widened by
 * padSeconds at both ends. Until it has loaded, computeFixedToIcrfMatrix() returns undefined.
 * Resolves true when the data is loaded; a failure is reported as a warning and resolves
 * false. designs.js calls it for each design.
 */
export async function preloadIcrf(start, stop, padSeconds = 0) {
  const interval = new Cesium.TimeInterval({
    start: Cesium.JulianDate.addSeconds(start, -padSeconds, new Cesium.JulianDate()),
    stop: Cesium.JulianDate.addSeconds(stop, padSeconds, new Cesium.JulianDate()),
  });
  try {
    await Cesium.Transforms.preloadIcrfFixed(interval);
    return true;
  } catch (cause) {
    errors.report(new errors.ViewerError("Inertial-frame data did not load",
      `CesiumJS could not load its Earth orientation data (${describe(cause)}), so the ` +
      "inertial orbit ring and the inertial camera are not available.",
      {hint: "Check the network connection and reload."}), {warning: true});
    return false;
  }
}
