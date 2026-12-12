"""
Run the flyby fleet example, in less than a minute.

    python examples/flyby_fleet/run.py              12 cases of the sweep
    python examples/flyby_fleet/run.py --full       all 224 cases of the sweep, 3 to 4 minutes
    python examples/flyby_fleet/run.py --no-figures

1. Solve one case and print the design.
2. Compare the result with enumeration and with the saved Gurobi result.
3. Solve cases of the sweep and compare the results with data/sweep.csv.
4. Write the figures of the report to results/flyby_fleet.

The script exits with an error if a result does not match.
"""

import argparse
import csv
import importlib.util
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from flyby_fleet import catalog, sweep
from flyby_fleet.enumeration import enumerate_designs
from flyby_fleet.inputs import HERE, load_fire_timing, load_operating_points, load_params
from flyby_fleet.model import FleetModel
from flyby_fleet.reception import scans_per_orbit

MASS_LIMIT, FLYBY_LIMIT = 1.7, 4                # steps 1 and 2; a case of gurobi/results.csv
SHORT = ((1.4, 1.6, 1.8, 2.0), (2, 4, 6))       # step 3: mass limits [kg] and flyby limits
FIGURES = HERE.parent.parent / "results" / "flyby_fleet"


def heading(text):
    print(f"\n{text}\n{'-' * len(text)}")


def close(a, b) -> bool:
    """Whether two results ``(value, flybys, payload mass)`` agree."""
    return a[1] == b[1] and abs(a[0] - b[0]) < 1e-5 and abs(a[2] - b[2]) < 1e-4


def gurobi_answer(mass_limit, flyby_limit) -> tuple:
    with open(HERE / "gurobi" / "results.csv", newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if (float(row["mass_limit_kg"]), int(row["flyby_limit"])) == (mass_limit, flyby_limit):
                return float(row["value"]), int(row["flybys"]), float(row["payload_mass_kg"])
    raise ValueError(f"gurobi/results.csv has no case of {mass_limit} kg and {flyby_limit} flybys.")


def one_case(p, points, formations):
    """Steps 1 and 2. True if the results agree."""
    model = FleetModel(formations, points, p)
    variables = model.problem.backend.variables()
    binary = sum(int(v.discrete.sum()) for v in variables)
    total = sum(v.discrete.size for v in variables)

    heading(f"1. One case: at most {MASS_LIMIT} kg of payload and {FLYBY_LIMIT} flybys, "
            f"two clients")
    print(f"MILP: {binary} binary and {total - binary} continuous variables, solved with HiGHS")
    design = model.solve(MASS_LIMIT, FLYBY_LIMIT)
    goals = ("most value", "fewest flybys", "lightest payload")
    answers = (f"{design.value:.6f}", f"{design.flybys}", f"{design.payload_mass:.4f} kg")
    for goal, answer, result in zip(goals, answers, design.solves):
        print(f"  {goal:18s} {answer:>10s}   gap {result.mip_gap:.0e}   {result.t_wall:.2f} s")

    weights = load_fire_timing(scans_per_orbit(p))
    print("\nThe design")
    print(f"  detector and board   {design.detector.detector}, {design.detector.board}")
    print(f"  dish diameter        {design.dish:.3f} m")
    print(f"  payload mass         {design.payload_mass:.3f} kg per flyby")
    for name, f in zip(model.clients, design.formations):
        print(f"  {name:20s} {f.n} flybys on a {2 * f.rho_e / 1e3:.0f} by {4 * f.rho_e / 1e3:.0f}"
              f" km loop, {abs(f.rho_lam) / 1e3:.1f} km off center, "
              f"{math.degrees(f.step):.0f} degrees apart")
    print(f"  value                {design.value:.4f}, or {design.exact_value(p, weights):.4f} "
          f"scored at its exact dish diameter")

    heading("2. The same case, solved three ways")
    found = {
        "HiGHS, through machina": (design.value, design.flybys, design.payload_mass),
        "Enumeration": enumerate_designs(formations, points, p, MASS_LIMIT, FLYBY_LIMIT),
        "Gurobi, saved answer": gurobi_answer(MASS_LIMIT, FLYBY_LIMIT),
    }
    print(f"{'':24s} {'value':>9s} {'flybys':>7s} {'payload':>11s}")
    for name, (value, flybys, mass) in found.items():
        print(f"{name:24s} {value:9.6f} {flybys:7d} {mass:8.4f} kg")
    first, *others = found.values()
    return all(close(first, other) for other in others)


def more_cases(full) -> bool:
    """Step 3. True if every case matches data/sweep.csv."""
    masses, flybys = (sweep.MASS_LIMITS, sweep.FLYBY_LIMITS) if full else SHORT
    heading(f"3. The sweep: {len(masses) * len(flybys)} of the 224 cases in data/sweep.csv")
    saved = {(row["mass_limit_kg"], row["flyby_limit"]): row for row in sweep.load_sweep()}
    rows = sweep.run(masses, flybys, show=True)

    def answer(row):
        return row["value"], row["flybys"], row["payload_mass_kg"]

    wrong = [row for row in rows
             if not close(answer(row), answer(saved[row["mass_limit_kg"], row["flyby_limit"]]))]
    print(f"{sum(row['seconds'] for row in rows):.1f} s in HiGHS. "
          f"{len(rows) - len(wrong)} of {len(rows)} match the saved answers.")
    return not wrong


def main():
    parser = argparse.ArgumentParser(description="The flyby fleet example, start to finish.")
    parser.add_argument("--full", action="store_true", help="solve the whole sweep")
    parser.add_argument("--no-figures", action="store_true", help="skip the figures")
    args = parser.parse_args()

    p = load_params()
    checks = [one_case(p, load_operating_points(p), catalog.load()), more_cases(args.full)]

    if not args.no_figures:
        heading("4. The figures")
        if importlib.util.find_spec("matplotlib") is None:
            print("Skipped: matplotlib is not installed. Run: python -m pip install matplotlib")
        else:
            from flyby_fleet import figures
            figures.save(FIGURES)

    if not all(checks):
        sys.exit("\nERROR: an answer does not match; see above.")
    print("\nEvery check passed.")


if __name__ == "__main__":
    main()
