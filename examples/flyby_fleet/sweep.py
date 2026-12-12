"""
Solve the MILP over a grid of limits and write the results to data/sweep.csv.

    python examples/flyby_fleet/sweep.py        about 3 minutes

Two columns are not results of the MILP:

    exact_value      value of the design at its dish diameter, without interpolation
    relaxed_value    upper bound on the value from the linear relaxation
"""

import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from flyby_fleet.catalog import load
from flyby_fleet.inputs import DATA, load_fire_timing, load_operating_points, load_params
from flyby_fleet.model import FleetModel
from flyby_fleet.reception import scans_per_orbit

__all__ = ["MASS_LIMITS", "FLYBY_LIMITS", "run", "save", "load_sweep"]

MASS_LIMITS = tuple(i / 1000 for i in range(1325, 2001, 25))      # [kg]
FLYBY_LIMITS = tuple(range(1, 9))

# Decimal places in the file. The omitted digits depend on the solver tolerances.
_DIGITS = {"value": 6, "exact_value": 6, "relaxed_value": 6, "payload_mass_kg": 4, "dish_m": 4,
           "gap": 9, "seconds": 2}
_TYPES = {"flyby_limit": int, "flybys": int, "detector": str, "formations": str}


def run(mass_limits=MASS_LIMITS, flyby_limits=FLYBY_LIMITS, *, show=False) -> list:
    """One dict for each pair of limits."""
    p = load_params()
    points, catalog = load_operating_points(p), load()
    weights = load_fire_timing(scans_per_orbit(p))
    model = FleetModel(catalog, points, p)
    relaxed = FleetModel(catalog, points, p, relax=True)

    rows = []
    for mass_limit in mass_limits:
        for flyby_limit in flyby_limits:
            design = model.solve(mass_limit, flyby_limit)
            row = {
                "mass_limit_kg": mass_limit,
                "flyby_limit": flyby_limit,
                "value": design.value,
                "exact_value": design.exact_value(p, weights),
                "flybys": design.flybys,
                "payload_mass_kg": design.payload_mass,
                "detector": design.detector.name,
                "dish_m": design.dish,
                # One row number of catalog.csv for each client. Row 0 is the empty formation.
                "formations": "+".join(str(catalog.formations.index(f))
                                       for f in design.formations),
                "relaxed_value": relaxed.best_value(mass_limit, flyby_limit)[0],
                "gap": max(result.mip_gap for result in design.solves),
                "seconds": design.seconds,
            }
            rows.append({k: round(v, _DIGITS[k]) if k in _DIGITS else v for k, v in row.items()})
            if show:
                print("{mass_limit_kg:6.3f} kg {flyby_limit:2d} flybys:  value {value:.4f}  "
                      "{flybys} x {payload_mass_kg:.3f} kg  {detector:11s} {dish_m:.3f} m  "
                      "{seconds:5.2f} s".format(**rows[-1]), flush=True)
    return rows


def save(rows, path: Path = DATA / "sweep.csv") -> None:
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def load_sweep(path: Path = DATA / "sweep.csv") -> list:
    with open(path, newline="", encoding="utf-8") as handle:
        return [{k: _TYPES.get(k, float)(v) for k, v in row.items()}
                for row in csv.DictReader(handle)]


def main():
    rows = run(show=True)
    save(rows)
    seconds = [row["seconds"] for row in rows]
    above = [row["relaxed_value"] / row["value"] - 1.0 for row in rows]
    print(f"{len(rows)} cases, {3 * len(rows)} solves, {sum(seconds):.0f} s in HiGHS; the slowest "
          f"case {max(seconds):.1f} s; the largest gap {max(row['gap'] for row in rows):.1e}")
    print(f"relaxation bound above the optimum: mean {100 * sum(above) / len(above):.2f} %, "
          f"largest {100 * max(above):.2f} %")


if __name__ == "__main__":
    main()
