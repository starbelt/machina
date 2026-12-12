"""
Solve the MILP of ../FORMULATION.md with Pyomo and Gurobi, without machina or CasADi.

    python solve.py                             the cases of results.csv
    python solve.py --mass 1.7 --flybys 4       one case
    python solve.py --solver highs              without a Gurobi license
"""

import argparse
import csv
import time
from pathlib import Path

import pyomo.environ as pyo

HERE = Path(__file__).resolve().parent
FLEET = HERE.parent

CLIENTS = ("goes_east", "goes_west")
MASS_LIMITS = (1.4, 1.5, 1.6, 1.7, 1.8, 1.9)    # [kg]
FLYBY_LIMITS = (1, 2, 3, 4, 6, 8)
TOLERANCE = 1e-6                                # epsilon in (14)

# Pyomo name and options of each solver. The gap tolerance is zero.
SOLVERS = {
    "gurobi": ("gurobi_direct", {"MIPGap": 0, "FeasibilityTol": 1e-9, "IntFeasTol": 1e-9}),
    "highs": ("appsi_highs", {"mip_rel_gap": 0}),
}


def read(name) -> list:
    with open(FLEET / name, newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


class Data:
    """Sets and data of the formulation, from the data files of the machina model."""

    def __init__(self):
        p = {row["name"]: float(row["value"]) for row in read("params.csv")}

        points = read("data/operating_points.csv")
        kg_per_watt = (p["sigma_A"] / p["kappa"]
                       + p["sigma_B"] * p["T_eclipse"] / (p["DoD"] * p["eta_b"]))
        self.points = [row["name"] for row in points]
        self.V = [float(row["value"]) for row in points]
        self.m = [float(row["module_mass_kg"]) + kg_per_watt * float(row["power_W"])
                  for row in points]

        rows = read("data/catalog.csv")
        columns = [name for name in rows[0] if name.startswith("g_")]
        self.n = [int(row["n"]) for row in rows]
        self.g = [[float(row[name]) for name in columns] for row in rows]
        self.d = [float(name[2:]) for name in columns]
        self.a = [p["mu_0"] + p["mu_2"] * d ** 2 for d in self.d]


def build(data, clients=CLIENTS) -> pyo.ConcreteModel:
    """The MILP. Constraint numbers are those of FORMULATION.md."""
    V, m, n, g, a = data.V, data.m, data.n, data.g, data.a
    M = pyo.ConcreteModel()
    M.C, M.T = pyo.RangeSet(0, len(clients) - 1), pyo.RangeSet(0, len(V) - 1)
    M.P, M.K = pyo.RangeSet(0, len(n) - 1), pyo.RangeSet(0, len(a) - 1)
    M.S = pyo.RangeSet(0, len(a) - 2)

    M.mass_limit = pyo.Param(mutable=True, initialize=0.0)
    M.flyby_limit = pyo.Param(mutable=True, initialize=0)
    M.value_floor = pyo.Param(mutable=True, initialize=0.0)

    M.y = pyo.Var(M.T, domain=pyo.Binary)
    M.z = pyo.Var(M.C, M.P, domain=pyo.Binary)
    M.s = pyo.Var(M.S, domain=pyo.Binary)
    M.u = pyo.Var(M.T, M.K, domain=pyo.NonNegativeReals)
    M.lam = pyo.Var(M.C, M.P, M.K, domain=pyo.NonNegativeReals)
    M.h = pyo.Var(M.C, M.T, domain=pyo.NonNegativeReals)

    value = sum(V[t] * M.h[c, t] for c in M.C for t in M.T) / len(clients)
    flybys = sum(n[i] * M.z[c, i] for c in M.C for i in M.P)
    mass = sum(m[t] * M.y[t] + sum(a[k] * M.u[t, k] for k in M.K) for t in M.T)

    M.most_value = pyo.Objective(expr=value, sense=pyo.maximize)                        # (1)
    M.fewest_flybys = pyo.Objective(expr=flybys, sense=pyo.minimize)
    M.lightest = pyo.Objective(expr=mass, sense=pyo.minimize)

    M.c2 = pyo.Constraint(expr=sum(M.y[t] for t in M.T) == 1)
    M.c3 = pyo.Constraint(M.C, rule=lambda M, c: sum(M.z[c, i] for i in M.P) == 1)
    M.c4 = pyo.Constraint(expr=sum(M.s[k] for k in M.S) == 1)
    M.c5 = pyo.Constraint(M.K, rule=lambda M, k: (
        sum(M.u[t, k] for t in M.T) <= sum(M.s[j] for j in (k - 1, k) if j in M.S)))
    M.c6 = pyo.Constraint(M.T, rule=lambda M, t: sum(M.u[t, k] for k in M.K) == M.y[t])
    M.c7 = pyo.Constraint(M.C, M.K, rule=lambda M, c, k: (
        sum(M.lam[c, i, k] for i in M.P) == sum(M.u[t, k] for t in M.T)))
    M.c8 = pyo.Constraint(M.C, M.P, rule=lambda M, c, i: (
        sum(M.lam[c, i, k] for k in M.K) == M.z[c, i]))
    M.c9 = pyo.Constraint(M.C, rule=lambda M, c: (
        sum(M.h[c, t] for t in M.T)
        == sum(g[i][k] * M.lam[c, i, k] for i in M.P for k in M.K if g[i][k])))
    M.c10 = pyo.Constraint(M.C, M.T, rule=lambda M, c, t: M.h[c, t] <= M.y[t])
    M.c11 = pyo.Constraint(M.T, rule=lambda M, t: (
        m[t] * M.y[t] + sum(a[k] * M.u[t, k] for k in M.K) <= M.mass_limit * M.y[t]))
    M.c12 = pyo.Constraint(expr=flybys <= M.flyby_limit)
    M.c13 = pyo.Constraint(M.C, rule=lambda M, c: (
        pyo.Constraint.Skip if c + 1 not in M.C else
        sum(n[i] * M.z[c, i] for i in M.P) >= sum(n[i] * M.z[c + 1, i] for i in M.P)))
    M.c14 = pyo.Constraint(expr=value >= M.value_floor)
    return M


def optimize(M, objective, solver) -> tuple:
    """``(objective value, seconds)`` at the proven optimum."""
    for each in (M.most_value, M.fewest_flybys, M.lightest):
        each.deactivate()
    objective.activate()
    start = time.perf_counter()
    pyo.assert_optimal_termination(solver.solve(M))
    return pyo.value(objective), time.perf_counter() - start


def solve(M, solver, mass_limit, flyby_limit) -> dict:
    """The three solves of one case."""
    M.mass_limit, M.flyby_limit, M.value_floor = mass_limit, flyby_limit, 0.0
    value, first = optimize(M, M.most_value, solver)
    M.value_floor = value - TOLERANCE                                                   # (14)
    flybys, second = optimize(M, M.fewest_flybys, solver)
    M.flyby_limit = round(flybys)                                                       # (15)
    mass, third = optimize(M, M.lightest, solver)
    return {"mass_limit_kg": mass_limit, "flyby_limit": flyby_limit, "value": round(value, 7),
            "flybys": round(flybys), "payload_mass_kg": round(mass, 5),
            "seconds": round(first + second + third, 2)}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("--solver", choices=SOLVERS, default="gurobi")
    parser.add_argument("--mass", type=float, nargs="+", default=MASS_LIMITS, metavar="KG")
    parser.add_argument("--flybys", type=int, nargs="+", default=FLYBY_LIMITS, metavar="N")
    parser.add_argument("--out", type=Path, help="also write the table to this CSV file")
    args = parser.parse_args()

    name, options = SOLVERS[args.solver]
    solver = pyo.SolverFactory(name)
    if not solver.available():
        parser.error(f"{args.solver} is not available here. See README.md.")
    solver.options.update(options)

    M = build(Data())
    rows = []
    print("mass limit  flyby limit     value  flybys  payload mass  seconds")
    for mass in args.mass:
        for flybys in args.flybys:
            row = solve(M, solver, mass, flybys)
            rows.append(row)
            print("{mass_limit_kg:7.2f} kg {flyby_limit:12d} {value:9.6f} {flybys:7d} "
                  "{payload_mass_kg:10.4f} kg {seconds:8.2f}".format(**row), flush=True)
    if args.out:
        with open(args.out, "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
