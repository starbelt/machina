"""
examples/coverage_viewer.py -- which orbit sees Washington DC the longest? Solved, then shown.

The problem, in the model's own time (one epoch shared by everything, Earth rotating):

    choose   the orbit p, f, g, h, k and where the satellite is on it at the epoch, L0
    maximize the fraction of the next 15 orbits (about a day) that Washington DC sees the
             satellite 10 deg or more above its horizon
    subject  perigee above 200 km, apogee below 1600 km

The objective is a time integral of a smooth in-view indicator, evaluated at 2400 nodes; the
script checks that four times the nodes score the solved design the same. IPOPT finds a local
optimum from the ISS-like start (the objective has several).

The problem is built with record=True, so the result carries every point IPOPT went through.
The script then writes the viewer bundle (machina.viz.viewer): the problem, the initial guess,
the solution and each iterate, all with their visit windows, as static files any HTTP server
can serve.

    python examples/coverage_viewer.py                    # writes build/viewer
    python examples/coverage_viewer.py --show             # ... serves it and opens the browser
    python examples/coverage_viewer.py --models build/models --outdir build/site

Run from the project root. Without --models the satellite and the site are drawn as points;
without a CESIUM_ION_TOKEN in .env the page loads without ion imagery and terrain.
"""

import argparse
import math
from pathlib import Path

import numpy as np

from machina.astro import Epoch, SiteCoverage
from machina.compiler import Problem
from machina.model import Scope
from machina.viz import viewer

R_EARTH = 6378.137      # km

EPOCH_DEFAULT = "2026-12-08T00:00:00Z"
OUT_DEFAULT = "build/viewer"

SITE_NAME = "Washington DC"
SITE_LAT_DEG, SITE_LON_DEG = 38.9, -77.0
MASK_DEG = 10.0
N_NODES, N_REVS = 2400, 15
PERIGEE_MIN_KM, APOGEE_MAX_KM = 200.0, 1600.0

# The start: an ISS-like orbit, 500 km circular at 51.6 deg, node at 240 deg.
START_INC_DEG, START_RAAN_DEG = 51.6, 240.0

# glTF files looked for in --models, by the role the viewer gives them.
MODEL_FILES = {"satellite": "satellite.glb", "satellite:initial": "iss.glb",
               "site": "ground_station.glb"}

STATEMENT = (
    f"Find the modified equinoctial elements p, f, g, h, k and the true longitude at the "
    f"epoch, L0, that maximize J. J is the time average, over the interval T, of a smooth "
    f"indicator that the elevation of the satellite at {SITE_NAME}, el(t), is at least "
    f"{MASK_DEG:g} deg. T is {N_REVS} orbital periods, measured from the epoch. Constraints: "
    f"perigee altitude \u2265 {PERIGEE_MIN_KM:g} km; apogee altitude \u2264 "
    f"{APOGEE_MAX_KM:g} km.")
# Two lines: the page keeps the line break. "a" and not "k": k is one of the elements.
FORMULA = (
    f"J = (1/T) \u222b s(el(t) \u2212 {MASK_DEG:g} deg) dt,  0 \u2264 t \u2264 T\n"
    f"s(x) = 1 / (1 + exp(\u2212a x)),  a = sigmoid_k")
HEADLINE = {"path": "sat/coverage_total", "label": "Time in view", "sense": "maximize",
            "unit": f"of {N_REVS} orbits", "format": "percent"}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Solve the DC coverage problem and write the machina viewer bundle.")
    parser.add_argument("-e", "--epoch", default=EPOCH_DEFAULT,
                        help=f"UTC epoch of the problem's t = 0 (default: {EPOCH_DEFAULT})")
    parser.add_argument("-o", "--outdir", default=OUT_DEFAULT,
                        help=f"folder the bundle is written to (default: {OUT_DEFAULT})")
    parser.add_argument("-m", "--models", default=None,
                        help="folder holding " + ", ".join(sorted(set(MODEL_FILES.values()))))
    parser.add_argument("--show", action="store_true",
                        help="serve the bundle on a free local port and open the browser")
    return parser.parse_args()


def build_problem(epoch_iso: str, n_samples: int = N_NODES):
    """The DC problem, compiled and built to record its iterates; returns it with its
    coverage component."""
    coverage = SiteCoverage(site_lat_deg=SITE_LAT_DEG, site_lon_deg=SITE_LON_DEG,
                            site_name=SITE_NAME, min_elevation_deg=MASK_DEG,
                            n_samples=n_samples, n_revs=N_REVS,
                            perigee_min_km=PERIGEE_MIN_KM, apogee_max_km=APOGEE_MAX_KM)
    problem = Problem([Epoch(epoch_iso), Scope("sat", [coverage])], verbose=False)
    tan_half, raan = math.tan(math.radians(START_INC_DEG) / 2.0), math.radians(START_RAAN_DEG)
    problem.compile(overrides={
        "sat/p": {"lb": R_EARTH + PERIGEE_MIN_KM, "ub": R_EARTH + APOGEE_MAX_KM},
        "sat/f": {"lb": -0.3, "ub": 0.3},
        "sat/g": {"lb": -0.3, "ub": 0.3},
        "sat/h": {"x0": tan_half * math.cos(raan)},
        "sat/k": {"x0": tan_half * math.sin(raan)},
    })
    problem.add_cost(-problem.expr("sat/coverage_total").symbol, name="neg_time_in_view",
                     doc="minus the fraction of the window the site sees the satellite")
    problem.build(record=True)
    return problem, coverage


def find_models(models_dir) -> dict:
    """{role: path} for the MODEL_FILES present in ``models_dir``; empty without a folder."""
    if models_dir is None:
        return {}
    folder = Path(models_dir)
    found = {role: folder / name for role, name in MODEL_FILES.items()
             if (folder / name).is_file()}
    missing = sorted({name for role, name in MODEL_FILES.items() if role not in found})
    if missing:
        print(f"models: {', '.join(missing)} not in {folder}; drawn as points")
    return found


def scalar(value) -> float:
    return float(np.ravel(value)[0])


def main():
    args = parse_args()
    problem, coverage = build_problem(args.epoch)
    result = problem.solve()
    if not result.success:
        raise SystemExit(f"coverage_viewer: the solve failed ({result.status})")

    values = problem.evaluate(result)
    design = {name: scalar(values[f"sat/{name}"]) for name in ("p", "f", "g", "h", "k", "L0")}
    ecc = math.hypot(design["f"], design["g"])
    sma = design["p"] / (1.0 - ecc ** 2)
    inc = math.degrees(2.0 * math.atan(math.hypot(design["h"], design["k"])))
    solved = scalar(values["sat/coverage_total"])
    print(f"solved: {result.status}, time in view {100.0 * solved:.3f} % of {N_REVS} orbits")
    print(f"orbit:  {sma * (1 - ecc) - R_EARTH:.1f} x {sma * (1 + ecc) - R_EARTH:.1f} km, "
          f"i = {inc:.2f} deg, e = {ecc:.4f}")
    # The cost is minus the time in view, so the recorded objective is the gain, iterate by
    # iterate.
    path = ", ".join(f"{-100.0 * f:.2f}" for f in result.iterates.f)
    print(f"path:   {len(result.iterates)} iterates, time in view {path} %")

    # The node count is a numerical setting, not part of the answer.
    fine = SiteCoverage(site_lat_deg=SITE_LAT_DEG, site_lon_deg=SITE_LON_DEG,
                        min_elevation_deg=MASK_DEG, n_samples=4 * N_NODES, n_revs=N_REVS)
    table = fine.sample_table(epoch=scalar(values["epoch"]), **design)
    refined = float(table["weight"] @ table["score"])
    assert abs(refined - solved) < 1e-5, (
        f"{4 * N_NODES} nodes score the design {refined:.6f}, {N_NODES} nodes {solved:.6f}; "
        f"the quadrature has not converged")
    print(f"check:  {4 * N_NODES} nodes score the same design {100.0 * refined:.3f} %")

    options = dict(title=f"Longest view of {SITE_NAME}", statement=STATEMENT, formula=FORMULA,
                   headline=HEADLINE, models=find_models(args.models))
    if args.show:
        viewer.show(problem, result, out_dir=args.outdir, **options)
    else:
        page = viewer.export(args.outdir, problem, result, token=viewer.ion_token(), **options)
        print(f"wrote {page.parent}; serve it with: python -m machina.viz.viewer "
              f"{page.parent.as_posix()}")


if __name__ == "__main__":
    main()
