"""
examples/coverage_cesium.py -- the solved DC coverage design as a CesiumJS scene.

Solves the single-satellite coverage problem (the recipe of coverage_optimization.py),
propagates the initial guess and the solution over three periods, aligns machina's
snapshot frame to ECI at an epoch, and writes a static site (scene.czml, scene.json,
page, models) that any HTTP server can serve:

    python examples/coverage_cesium.py --epoch 2026-10-27T00:00:00Z --outdir build/cesium
    python -m http.server 8000 --directory build/cesium

Run from the project root. Without --models the satellites are drawn as points; without a
CESIUM_ION_TOKEN in .env the page loads without ion imagery and terrain.
"""

import argparse
import math
from datetime import datetime, timedelta
from pathlib import Path

import casadi as ca
import numpy as np

from machina.astro import SingleSatCoverage
from machina.compiler import Problem
from machina.library import registry
from machina.model import Scope
from machina.study import Evaluator
from machina.viz import cesium, czml

# CONSTANTS
MU      = 398600.4418   # km^3/s^2, baked into the factories (a factory parameter)
R_EARTH = 6378.137      # km

LAT_DC    = 38.9        # deg  (Washington DC)
LON_DC    = -77.0       # deg
MIN_ELEV  = 10.0        # deg  elevation mask
SIGMOID_K = 20.0        # 1/rad, steepness of the smooth coverage indicator

# Demo 2's start, box and April options: the recipe that
# tests/astro/test_single_sat_coverage.py::TestOracles pins.
SCOPE          = "sat"
START_INC_DEG  = 51.6
START_RAAN_DEG = 240.0
ELEMENT_BOUNDS = (("p", R_EARTH + 200.0, R_EARTH + 1600.0), ("f", -0.30, 0.30),
                  ("g", -0.30, 0.30), ("h", -1.5, 1.5), ("k", -1.5, 1.5))
APRIL_OPTS     = {"ipopt.tol": 1e-4, "ipopt.acceptable_tol": 1e-2, "ipopt.acceptable_iter": 3}

# The scene: a fixed default epoch keeps the output byte-stable run to run; the ring is
# sampled N_PER_ORBIT times per period over three periods, [-T, 2T] from the epoch.
EPOCH_DEFAULT = "2026-10-27T00:00:00Z"
OUT_DEFAULT   = "build/cesium"
N_PER_ORBIT   = 360
J2000         = datetime(2000, 1, 1, 12)   # util.gmst counts seconds from here

koe_to_mee_fd = registry.get("transform.koe_to_mee")()
mee_to_koe_fd = registry.get("transform.mee_to_koe")()
mee_to_eci_fd = registry.get("transform.mee_to_eci")(mu=MU)
gt_eci_fd     = registry.get("geometry.ground_target_eci")(R_earth=R_EARTH)
elev_angle_fd = registry.get("geometry.elevation_angle")()
smooth_cov_fd = registry.get("cost.smooth_coverage")()
prop_fd       = registry.get("transform.propagate_universal")(mu=MU)
gmst_fd       = registry.get("util.gmst")()
rotz_fd       = registry.get("util.rotate_z")()

def start_elements() -> dict:
    """The initial guess: ISS-like, 500 km, f = 0.01 (never exactly 0), RAAN 240 deg."""
    tan_half_i = math.tan(math.radians(START_INC_DEG) / 2.0)
    raan = math.radians(START_RAAN_DEG)
    return {"p": R_EARTH + 500.0, "f": 0.01, "g": 0.0,
            "h": tan_half_i * math.cos(raan), "k": tan_half_i * math.sin(raan)}

def coverage_problem(sat: SingleSatCoverage, unit_scale=False, solver_opts=None, ) -> Problem:
    
    problem = Problem([Scope(SCOPE, [sat])], solver_opts=solver_opts, verbose=False)

    start = start_elements() # initial guess
    overrides = {f"{SCOPE}/{name}": {"x0": start[name], "lb": lb, "ub": ub} for name, lb, ub in ELEMENT_BOUNDS}

    if unit_scale:
            overrides[f"{SCOPE}/p"]["scale"] = 1.0
            overrides[f"{SCOPE}/perigee_altitude"] = {"scale": 1.0}
            overrides[f"{SCOPE}/apogee_altitude"] = {"scale": 1.0}
    problem.compile(overrides=overrides)

    problem.add_cost(-problem.expr(f"{SCOPE}/coverage_total").symbol, name="neg_coverage")

    return problem.build()

def keplerian_elements(values: dict) -> dict:
    mee = [np.asarray(values[f"{SCOPE}/{name}"], dtype=float).item() for name in "pfghk"]
    koe = np.asarray(mee_to_koe_fd.function(ca.DM(mee + [0.0])).full(), dtype=float).ravel()
    a, e, inc, raan = (float(x) for x in koe[:4])
    return {"a": a, "e": e, "i": inc, "raan": raan % (2.0 * math.pi),
            "perigee_altitude": a * (1.0 - e) - R_EARTH,
            "apogee_altitude": a * (1.0 + e) - R_EARTH}

def mee_of(values: dict) -> list:
    """[p, f, g, h, k] as floats from a SolutionResult.x_opt or a dict keyed sat/p ... sat/k."""
    return [float(np.asarray(values[f"{SCOPE}/{name}"], dtype=float).item()) for name in "pfghk"]

def describe(label: str, mee: list, coverage: float) -> None:
    orbit = keplerian_elements({f"{SCOPE}/{name}": value for name, value in zip("pfghk", mee)})
    p, f, g, h, k = mee
    print(label)
    print(f"  p = {p:.3f} km   f = {f:+.5f}  g = {g:+.5f}  h = {h:+.5f}  k = {k:+.5f}")
    print(f"  a = {orbit['a']:.1f} km  e = {orbit['e']:.4f}  "
          f"i = {math.degrees(orbit['i']):.2f} deg  RAAN = {math.degrees(orbit['raan']):.2f} deg")
    print(f"  perigee / apogee altitude = {orbit['perigee_altitude']:.1f} / "
          f"{orbit['apogee_altitude']:.1f} km")
    print(f"  coverage, 24 samples = {coverage:.6f}")

def sample_points(sat : SingleSatCoverage, mee: list) -> tuple:
    r_target = ca.DM(sat.target_position())

    elev_min, k_sig = ca.DM(math.radians(MIN_ELEV)), ca.DM(SIGMOID_K)

    points, scores = [], []

    for L in sat.sample_longitudes().ravel():
        r_sat, _ = mee_to_eci_fd.function(ca.DM(mee + [float(L)]))
        elev = elev_angle_fd.function(r_sat, r_target)
        points.append(np.asarray(r_sat.full()).ravel())
        scores.append(float(smooth_cov_fd.function(elev, elev_min, k_sig)))

    return np.vstack(points), np.asarray(scores)

def calc_period_s(mee: list) -> float:
    """Orbital period [s] of [p, f, g, h, k]: a = p / (1 - e^2) with e^2 = f^2 + g^2."""
    p, f, g = mee[:3]
    a = p / (1.0 - f * f - g * g)
    return float(2.0 * np.pi * np.sqrt(a ** 3 / MU))

def time_grid(period_s: float) -> np.ndarray:
    """Seconds from the epoch over [-T, 2T], so the ring is complete wherever the clock is."""
    return np.linspace(-period_s, 2.0 * period_s, 3 * N_PER_ORBIT + 1)

def propagate(mee: list, times_s: np.ndarray) -> np.ndarray:
    """(N, 3) positions [km] in machina's frame at ``times_s``.

    The state at t = 0 is the orbit at true longitude L = 0 through transform.mee_to_eci;
    transform.propagate_universal (universal-variable Kepler) moves it to each time, so
    the satellite runs fast at perigee and slow at apogee, as the clock will show.
    """
    r0, v0 = mee_to_eci_fd.function(ca.DM(mee + [0.0]))
    rows = [np.asarray(prop_fd.function(r0, v0, ca.DM(float(t)))[0].full()).ravel()
            for t in times_s]
    return np.vstack(rows)

def parse_args(argv=None) -> tuple:
    """(epoch datetime, output folder, models folder or None), validated before any solve."""
    parser = argparse.ArgumentParser(
        description="Solve the DC coverage problem and write it as a CesiumJS scene.")
    parser.add_argument("-e", "--epoch", default=EPOCH_DEFAULT,
                        help=f"scene epoch, UTC, as YYYY-MM-DDTHH:MM:SSZ (default {EPOCH_DEFAULT})")
    parser.add_argument("-o", "--outdir", default=OUT_DEFAULT,
                        help=f"site folder, created if missing (default {OUT_DEFAULT})")
    parser.add_argument("-m", "--models", default=None,
                        help="folder holding the glTF models (optional: points are drawn without)")
    args = parser.parse_args(argv)
    try:
        epoch = datetime.strptime(args.epoch, "%Y-%m-%dT%H:%M:%SZ")
    except ValueError:
        parser.error(f"--epoch must look like {EPOCH_DEFAULT} (UTC, trailing Z), got {args.epoch!r}")
    models = None
    if args.models is not None:
        models = Path(args.models)
        if not models.is_dir():
            parser.error(f"--models {models} is not a directory")
    return epoch, Path(args.outdir), models

def time_averaged_coverage(sat: SingleSatCoverage, ring_km, times_s, t0_s, period_s) -> tuple:
    """Mean smooth coverage over one orbit from the epoch with the Earth turning, and the
    max elevation over DC [deg].

    The ring spans [-T, 2T]; only 0 <= t < T is averaged. Earth rotation enters as the
    difference gmst(t0 + t) - gmst(t0): the target is turned forward in machina's frame
    while the satellite stays put. Same relative geometry, no frame alignment needed, and
    the precession subtlety cancels in the difference.
    """
    r_target = ca.DM(sat.target_position())
    elev_min, k_sig = ca.DM(math.radians(MIN_ELEV)), ca.DM(SIGMOID_K)
    theta0 = float(gmst_fd.function(ca.DM(t0_s)))
    scores, elevations = [], []
    for r_sat, t in zip(ring_km, times_s):
        if not 0.0 <= t < period_s:
            continue
        theta = float(gmst_fd.function(ca.DM(t0_s + t))) - theta0
        r_target_t = rotz_fd.function(r_target, ca.DM(theta))      # ECEF -> ECI is +theta
        elev = elev_angle_fd.function(ca.DM(r_sat), r_target_t)
        elevations.append(float(elev))
        scores.append(float(smooth_cov_fd.function(elev, elev_min, k_sig)))
    return float(np.mean(scores)), math.degrees(max(elevations))


# ---- scene constants ----------------------------------------------------------------
MASK_LENGTH_M = 250e3  # the elevation mask is drawn as an inverted cone this tall
MODEL_FILES = {"sat": "satellite.glb", "sat0": "iss.glb", "dc": "ground_station.glb"}
LOOP_SECONDS = 30.0  # wall-clock seconds per solved-orbit period
PATH_RESOLUTION_S = 10.0  # path sampling step; the CesiumJS default of 60 s looks polygonal


# ---- frame alignment ----------------------------------------------------------------

def _r3(angle: float) -> np.ndarray:
    """Frame rotation about z: the components of a fixed vector in axes turned by ``angle``."""
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]])


def _r2(angle: float) -> np.ndarray:
    """Frame rotation about y."""
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, 0.0, -s], [0.0, 1.0, 0.0], [s, 0.0, c]])


def alignment_matrix(t0_s: float) -> np.ndarray:
    """The 3x3 that takes machina's frame into the frame CesiumJS calls INERTIAL (ICRF).

    machina's coverage model never rotates the target, so its frame is Earth-fixed at the
    epoch. Earth-fixed to ICRF is the transpose of ICRF-to-fixed: GMST about z after the
    IAU 1976 precession (Lieske's zeta_A, z_A, theta_A); nutation and polar motion are
    left out. Checked against Cesium's ``Transforms.computeIcrfToFixedMatrix`` at the epoch.
    """
    T = t0_s / 3155760000.0                                   # Julian centuries since J2000
    arcsec = math.pi / 648000.0
    zeta = (2306.2181 * T + 0.30188 * T ** 2 + 0.017998 * T ** 3) * arcsec
    z = (2306.2181 * T + 1.09468 * T ** 2 + 0.018203 * T ** 3) * arcsec
    theta = (2004.3109 * T - 0.42665 * T ** 2 - 0.041833 * T ** 3) * arcsec
    precession = _r3(-z) @ _r2(theta) @ _r3(-zeta)             # ICRF -> mean of date
    gmst = float(gmst_fd.function(ca.DM(t0_s)))
    icrf_to_fixed = _r3(gmst) @ precession
    return icrf_to_fixed.T


def to_eci_m(r_km: np.ndarray, align: np.ndarray) -> np.ndarray:
    """Rows of km in machina's frame -> rows of metres in ICRF."""
    return (np.atleast_2d(np.asarray(r_km, dtype=float)) @ align.T) * 1e3


# ---- packets -------------------------------------------------------------------------

def orbit_packets(design: dict, prefix: str, parent: str, epoch, align, dim, bright,
                  model_uri) -> list:
    """The satellite (its path *is* the orbit ring), a short bright trail, and the 24 dots."""
    period = design["period_s"]
    availability = (epoch - timedelta(seconds=period), epoch + timedelta(seconds=2.0 * period))
    ring_m = to_eci_m(design["ring_km"], align)
    satellite = czml.packet(
        prefix, name=design["label"], parent=parent, availability=availability,
        position=czml.sampled_position(epoch, design["times_s"], ring_m),
        path=czml.path(lead_s=period / 2.0, trail_s=period / 2.0, color=dim, width=1.5,
                       resolution_s=PATH_RESOLUTION_S),
        model=czml.model(model_uri) if model_uri else None,
        point=None if model_uri else czml.point(bright, pixel_size=10),
        label=czml.label(design["label"], color=bright),
    )
    trail = czml.packet(
        f"{prefix}-trail", parent=parent, availability=availability,
        position=czml.reference_position(prefix),
        path=czml.path(lead_s=0.0, trail_s=period / 10.0, color=bright, width=3.0,
                       resolution_s=PATH_RESOLUTION_S),
    )
    samples_m = to_eci_m(design["samples_km"], align)
    dots = [
        czml.packet(f"{prefix}-sample-{k:02d}", parent=parent,
                    position=czml.constant_position(r),
                    point=czml.point(czml.lerp_color(score, (40, 40, 40), bright), pixel_size=6))
        for k, (r, score) in enumerate(zip(samples_m, design["sample_scores"]))
    ]
    return [satellite, trail, *dots]


def target_packets(sat, align, model_uri) -> list:
    """The real DC on the rotating Earth, its elevation mask, and the model's DC frozen in ECI."""
    real = czml.packet(
        "dc", name="Washington DC", parent="target",
        position=czml.cartographic_position(LON_DC, LAT_DC, 0.0),
        point=czml.point((255, 255, 255), pixel_size=10),
        label=czml.label("Washington DC"),
        model=czml.model(model_uri) if model_uri else None,
    )
    # A cylinder is centred on its position: stand it on the ground by lifting it half its length.
    mask = czml.packet(
        "dc-mask", name=f"{MIN_ELEV:.0f} deg elevation mask", parent="target",
        position=czml.cartographic_position(LON_DC, LAT_DC, MASK_LENGTH_M / 2.0),
        cylinder=czml.cylinder(MASK_LENGTH_M, MASK_LENGTH_M * math.tan(math.radians(90.0 - MIN_ELEV)),
                               0.0, (255, 255, 0, 40), outline=False),
    )
    frozen = czml.packet(
        "dc-model", name="model target (ECI snapshot)", parent="target",
        position=czml.constant_position(to_eci_m(sat.target_position().ravel(), align)[0]),
        point=czml.point((255, 80, 80, 0), pixel_size=12, outline_color=(255, 80, 80),
                         outline_width=2),
        label=czml.label("model target (ECI snapshot)", color=(255, 80, 80)),
    )
    return [real, mask, frozen]


def build_packets(designs: list, sat, epoch, align, models: dict) -> list:
    """The whole CZML document: clock, three groups, two orbits, the target."""
    initial, solved = designs
    cyan, cyan_dim = czml.rgba(0, 255, 255), czml.rgba(0, 255, 255, 110)
    orange, orange_dim = czml.rgba(255, 150, 0), czml.rgba(255, 150, 0, 110)
    uri = {key: f"models/{name}" for key, name in MODEL_FILES.items() if name in models}
    return [
        czml.document("machina coverage design", epoch,
                      epoch + timedelta(seconds=solved["period_s"]),
                      multiplier=solved["period_s"] / LOOP_SECONDS),
        czml.packet("solution", name="Solved orbit"),
        czml.packet("initial", name="Initial guess"),
        czml.packet("target", name="Target"),
        *orbit_packets(solved, "sat", "solution", epoch, align, cyan_dim, cyan, uri.get("sat")),
        *orbit_packets(initial, "sat0", "initial", epoch, align, orange_dim, orange, uri.get("sat0")),
        *target_packets(sat, align, uri.get("dc")),
    ]


# ---- scene.json: the overlay rows (the README's Results table) and raw numbers --------

def _pair(initial, solved, fmt: str) -> str:
    """'initial -> solved' with one format, 'n/a' for a value not computed yet."""
    def one(value):
        return "n/a" if value is None else format(value, fmt)
    return f"{one(initial)} -> {one(solved)}"


def overlay_rows(designs: list, solver: dict) -> list:
    i, s = designs
    ie, se = i["elements"], s["elements"]
    return [
        ["Design", "initial guess -> solved"],
        ["Smooth coverage of DC, 24 samples (the objective)",
         _pair(i["coverage"], s["coverage"], ".4f")],
        ["Time-averaged coverage, one orbit, Earth rotating",
         _pair(i["time_avg_coverage"], s["time_avg_coverage"], ".4f")],
        ["Max elevation over DC [deg]", _pair(i["max_elev_deg"], s["max_elev_deg"], ".1f")],
        ["p [km]", _pair(i["mee"][0], s["mee"][0], ".1f")],
        ["Perigee / apogee altitude [km]",
         f"{ie['perigee_altitude']:.0f} / {ie['apogee_altitude']:.0f} -> "
         f"{se['perigee_altitude']:.0f} / {se['apogee_altitude']:.0f}"],
        ["Inclination / RAAN [deg]",
         f"{math.degrees(ie['i']):.1f} / {math.degrees(ie['raan']):.1f} -> "
         f"{math.degrees(se['i']):.1f} / {math.degrees(se['raan']):.1f}"],
        ["Period [min]", _pair(i["period_s"] / 60.0, s["period_s"] / 60.0, ".1f")],
        ["IPOPT", f"{solver['iterations']} iterations, {solver['status']}"],
        ["Bound multiplier on p (price of the apogee cap)", f"{solver['p_bound_multiplier']:.2e}"],
    ]


def build_scene(designs: list, solver: dict, epoch, align) -> dict:
    initial, solved = designs
    def numbers(d):
        return {"mee": list(d["mee"]), "period_s": d["period_s"], "coverage": d["coverage"],
                "time_avg_coverage": d["time_avg_coverage"], "max_elev_deg": d["max_elev_deg"],
                "elements": d["elements"]}
    return {
        "title": "Coverage of Washington DC: initial guess vs. IPOPT solution",
        "epoch": czml.iso(epoch),
        "period_s": solved["period_s"],
        "groups": {"solution": "solution", "initial": "initial", "target": "target"},
        "entities": {"satellite": "sat", "initial_satellite": "sat0", "target": "dc"},
        "overlay": overlay_rows(designs, solver),
        "numbers": {"initial": numbers(initial), "solved": numbers(solved), "solver": solver,
                    "alignment_z_angle_deg": math.degrees(math.atan2(align[1, 0], align[0, 0]))},
    }


def find_models(models_dir) -> dict:
    """{file name: path} for the MODEL_FILES present in ``models_dir``; empty without a dir."""
    if models_dir is None:
        return {}
    found = {name: models_dir / name for name in MODEL_FILES.values() if (models_dir / name).is_file()}
    missing = sorted(set(MODEL_FILES.values()) - set(found))
    if missing:
        print(f"models not found in {models_dir}: {missing} (drawn as points)")
    return found



def main():
    epoch, outdir, models = parse_args()
    t0_s = (epoch - J2000).total_seconds()      # the epoch as util.gmst wants it
    print("=" * 10)
    print("Running coverage_cesium.py demo:")
    print(f"epoch = {epoch:%Y-%m-%dT%H:%M:%SZ} (t0 = {t0_s:.0f} s after J2000), "
          f"outdir = {outdir}, models = {models}")

    """
        This first section is all machina, no cesium. All of this I developed separately
        from CASMA and existed before this class.
    """
    # Get the initial guess elements (ISS-like orbit)
    start = {f"{SCOPE}/{name}": value for name, value in start_elements().items()}
    mee_start = mee_of(start)

    sat = SingleSatCoverage(target_lat_deg=LAT_DC, target_lon_deg=LON_DC, n_sample_points=24, min_elevation_deg=MIN_ELEV,
                            sigmoid_k=SIGMOID_K, perigee_min_km=200, apogee_max_km=1600.0, mu=MU, R_earth=R_EARTH)

    problem = coverage_problem(sat=sat) # look in this function to see the machina core workflow

    # machina can evaluate at initial guess without solving the problem
    coverage_start = Evaluator.from_problem(problem)()[f"{SCOPE}/coverage_total"].item()

    result = problem.solve()

    # print out the initial guess
    describe("Initial guess (ISS-like orbit):", mee_start, coverage_start)

    mee_solved = mee_of(result.x_opt)
    coverage_solved = -result.f_opt
    print(f"Solve: {result.status}, {result.iterations} iterations")
    print(f" bound multiplier on sat/p = {result.bound_multiplier('sat/p').item():.3e}")
    describe("Solved orbit", mee_solved, coverage_solved)

    # record data in the right shapes to hand to cesium visualizer
    i_sample_points, i_scores = sample_points(sat, mee_start)
    o_sample_points, o_scores = sample_points(sat, mee_solved)
    # The dots must show exactly what the optimizer scored: the recomputed means equal
    # the component's coverage_total at x0 and the solved objective.
    assert abs(i_scores.mean() - coverage_start) < 1e-9, (i_scores.mean(), coverage_start)
    assert abs(o_scores.mean() - coverage_solved) < 1e-9, (o_scores.mean(), coverage_solved)

    i_period_s = calc_period_s(mee_start)
    o_period_s = calc_period_s(mee_solved)

    # propagate and record: each design on its own three-period grid, [-T, 2T] from the epoch
    i_times_s = time_grid(i_period_s)
    o_times_s = time_grid(o_period_s)
    i_ring_km = propagate(mee_start, i_times_s)
    o_ring_km = propagate(mee_solved, o_times_s)
    # One period later the satellite is back where it started (indices of t = 0 and t = T).
    for ring in (i_ring_km, o_ring_km):
        assert np.allclose(ring[N_PER_ORBIT], ring[2 * N_PER_ORBIT], atol=1e-5), "not periodic"
    print(f"Propagated {len(o_times_s)} samples per design; periods "
          f"{i_period_s / 60:.1f} / {o_period_s / 60:.1f} min")

    # time averaged coverage and max elevation
    i_av_cov, i_max_elev = time_averaged_coverage(sat, i_ring_km, i_times_s, t0_s, i_period_s)
    o_av_cov, o_max_elev = time_averaged_coverage(sat, o_ring_km, o_times_s, t0_s, o_period_s)

    # The two designs in the shape the scene assembly reads. time_averaged_coverage(...)
    # fills the two None entries: mean smooth coverage over one orbit from the epoch with
    # the Earth rotating, and the max elevation over DC in degrees.
    designs = [
        {"label": "Initial guess (ISS-like)", "mee": mee_start, "period_s": i_period_s,
         "times_s": i_times_s, "ring_km": i_ring_km,
         "samples_km": i_sample_points, "sample_scores": i_scores, "coverage": coverage_start,
         "time_avg_coverage": i_av_cov, "max_elev_deg": i_max_elev,
         "elements": keplerian_elements(start)},
        {"label": "Solved orbit", "mee": mee_solved, "period_s": o_period_s,
         "times_s": o_times_s, "ring_km": o_ring_km,
         "samples_km": o_sample_points, "sample_scores": o_scores, "coverage": coverage_solved,
         "time_avg_coverage": o_av_cov, "max_elev_deg": o_max_elev,
         "elements": keplerian_elements(result.x_opt)},
    ]
    solver_numbers = {"status": result.status, "iterations": result.iterations,
                      "p_km": mee_solved[0],
                      "p_bound_multiplier": result.bound_multiplier("sat/p").item()}

    align = alignment_matrix(t0_s)
    models_found = find_models(models)
    packets = build_packets(designs, sat, epoch, align, models_found)
    scene = build_scene(designs, solver_numbers, epoch, align)
    page = cesium.write_site(outdir, packets=packets, scene=scene,
                             token=cesium.ion_token(), models=models_found)
    print()
    print("Results (also in scene.json):")
    for label, value in scene["overlay"]:
        print(f"  {label:<52} {value}")
    print(f"wrote {page}; serve with: python -m http.server 8000 --directory {outdir}")


    """
        This second section demonstrates the new work I did for this midterm.
    """





if __name__ == "__main__":
    main()