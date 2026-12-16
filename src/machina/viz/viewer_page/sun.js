// sun.js -- the Sun's direction and the eclipses, computed in the page.
//
//   sunFixed(time) -> Cesium.Cartesian3     the Sun in the Earth-fixed frame, meters
//   sunFraction(body, sun) -> 0..1          the share of the Sun's disk seen from `body`
//                                           (1 sunlight, 0 umbra); both in meters from the
//                                           Earth's center, same frame. From sun_frac_visible.py
//   eclipses(scene) -> {eclipses, umbra}    spans [{start_s, end_s}] of the first body's
//                                           window with the Sun partly or fully hidden
//                                           (eclipses) and fully hidden (umbra)
//
// The Sun is CesiumJS's (Simon et al. 1994). The Earth is a sphere of its equatorial radius
// with no atmosphere, and the Sun is a uniform disk. Future improvements will move sun
// calculations into machina.astro. Nothing at the top level may touch `Cesium`: app.js
// imports this module even when the CesiumJS script failed to load.

const R_EARTH = 6378137.0;       // m
const R_SUN = 695700.0e3;        // m
const STEP_S = 30;
const EDGE_S = 0.1;              // the start and end of a span are bisected to this

export function sunFixed(time) {
  const sun = Cesium.Simon1994PlanetaryPositions.computeSunPositionInEarthInertialFrame(time);
  // The ICRF rotation is undefined until its data has loaded (viewer.js, preloadIcrf); the
  // TEME rotation doesn't need any data and is about 0.4 deg away from it in 2026.
  const toFixed = Cesium.Transforms.computeIcrfToFixedMatrix(time)
    ?? Cesium.Transforms.computeTemeToPseudoFixed(time);
  return Cesium.Matrix3.multiplyByVector(toFixed, sun, sun);
}

export function sunFraction(body, sun) {
  // same method as sun_frac_visible.py
  const toSun = Cesium.Cartesian3.subtract(sun, body, new Cesium.Cartesian3());
  const rBody = Cesium.Cartesian3.magnitude(body);
  const rSun = Cesium.Cartesian3.magnitude(toSun);

  const earth = Math.asin(Math.min(R_EARTH / rBody, 1));
  const disk = Math.asin(R_SUN / rSun);
  const apart = Cesium.Math.acosClamped(-Cesium.Cartesian3.dot(body, toSun) / (rBody * rSun));
  if (apart >= earth + disk) {
    return 1;
  }
  if (apart <= earth - disk) {
    return 0;
  }

  const acos = Cesium.Math.acosClamped;
  const shared = disk ** 2 * acos((apart ** 2 + disk ** 2 - earth ** 2) / (2 * apart * disk))
    + earth ** 2 * acos((apart ** 2 + earth ** 2 - disk ** 2) / (2 * apart * earth))
    - 0.5 * Math.sqrt(Math.max(0, (-apart + disk + earth) * (apart + disk - earth)
                                  * (apart - disk + earth) * (apart + disk + earth)));
  return 1 - shared / (Math.PI * disk ** 2);
}

/** The spans [{start_s, end_s}] of [0, stop] where test(seconds) is true. */
function spans(test, stop) {
  const found = [];
  let before = 0;                // the last time tested
  let was = test(0);
  let start = 0;                 // where the open span began
  for (let t = STEP_S; before < stop; t += STEP_S) {
    const now = Math.min(t, stop);
    if (test(now) !== was) {
      let [low, high] = [before, now];                 // the change is between these
      while (high - low > EDGE_S) {
        const middle = (low + high) / 2;
        if (test(middle) === was) { low = middle; } else { high = middle; }
      }
      if (was) { found.push({start_s: start, end_s: high}); } else { start = high; }
      was = !was;
    }
    before = now;
  }
  if (was) {
    found.push({start_s: start, end_s: stop});
  }
  return found;
}

export function eclipses(scene) {
  const position = scene.bodies[0]?.position;
  const fraction = (seconds) => {
    const time = Cesium.JulianDate.addSeconds(scene.epoch, seconds, new Cesium.JulianDate());
    const body = position?.getValue(time);             // Earth-fixed; undefined off the samples
    return body ? sunFraction(body, sunFixed(time)) : 1;
  };
  return {
    eclipses: spans((seconds) => fraction(seconds) < 1, scene.windowSeconds),
    umbra: spans((seconds) => fraction(seconds) === 0, scene.windowSeconds),
  };
}
