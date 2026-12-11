"""
The catalog: every formation the MILP may choose for a client, and what each is worth.

A formation is a relative orbit, a number of flybys, their spacing and their start phase. The
catalog lists a grid of them and holds, for each, the value factor g at every dish size in
DISHES. It is committed as data/catalog.csv; rebuild that file with

    python examples/flyby_fleet/catalog.py

Two facts keep it small.

Every orbit sits on the separation limit. The radial-normal separation of an orbit is r_safe
when its radial amplitude is

    rho_e = r_safe sqrt((rho_i^2 - r_safe^2) / (rho_i^2 cos^2 psi - r_safe^2)),

or r_safe when rho_i = r_safe and psi = 0. A larger rho_e only takes the flyby farther away.

Dominated formations are dropped. A formation cannot improve the optimum when another one has
no more flybys and is worth at least as much at every dish size: swapping it in keeps the dish
and the mass, never adds a flyby and never loses value. This is exact, not a tolerance.
"""

import csv
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from flyby_fleet.inputs import DATA, load_fire_timing, load_params
from flyby_fleet.reception import (
    Formation,
    min_separation,
    receives,
    scan_values,
    scans_per_orbit,
    smallest_dish,
)

__all__ = ["DISHES", "Catalog", "build", "undominated", "save", "load"]

# Dish diameters [m]: fine where the value changes fast, coarse where it has leveled off.
DISHES = (0.3, 0.325, 0.35, 0.375, 0.4, 0.425, 0.45, 0.475, 0.5, 0.55, 0.6,
          0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5)

# The grid, with lengths in units of r_safe and angles in degrees.
CROSS_TRACK = (1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
PSI = (0, 15, 30, -15, -30, 180, 165, 195, 150, 210)
OFFSET = (-4.0, -3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 4.0)
SPACING = (60, 90, 120, 180)    # 60 and above keep every two flybys r_safe apart
START_EVERY = 7                 # scans between start phases: 35 minutes


@dataclass(frozen=True)
class Catalog:
    """Formations and their value factors. Entry 0 is the empty formation, worth nothing."""

    formations: tuple       # of Formation
    dishes: np.ndarray      # (K,) [m]
    values: np.ndarray      # (formations, K) value factor g

    @property
    def counts(self) -> np.ndarray:
        """Flybys in each formation."""
        return np.array([f.n for f in self.formations])


def orbits(p):
    """Every relative orbit of the grid: ``(rho_e, rho_i, psi, rho_lam)``, on the limit."""
    r = p.r_safe
    for multiple in CROSS_TRACK:
        rho_i = multiple * r
        for psi in (math.radians(angle) for angle in PSI):
            parallel = abs(math.sin(psi)) < 1e-9
            if parallel:
                rho_e = r
            elif rho_i * abs(math.cos(psi)) > r:
                rho_e = r * math.sqrt((rho_i ** 2 - r ** 2)
                                      / ((rho_i * math.cos(psi)) ** 2 - r ** 2))
            else:
                continue        # no rho_e reaches the separation
            for offset in OFFSET:
                yield rho_e, rho_i, psi, offset * r


def candidates(p):
    """Every formation of the grid, at start phase zero."""
    for rho_e, rho_i, psi, rho_lam in orbits(p):
        yield Formation(1, rho_e, rho_i, psi, rho_lam)
        for n in range(2, int(p.n_max) + 1):
            for spacing in SPACING:
                if n * spacing <= 360:
                    yield Formation(n, rho_e, rho_i, psi, rho_lam, spacing=math.radians(spacing))


def undominated(counts, values) -> list:
    """Positions of the formations to keep, in increasing number of flybys.

    ``counts`` is (formations,), ``values`` is (formations, K). Of formations that are equal
    the first is kept.
    """
    counts, values = np.asarray(counts), np.asarray(values)
    # A formation that dominates another comes before it in this order.
    order = np.lexsort((-values.sum(axis=1), counts))
    kept, table = [], np.zeros((0, values.shape[1]))
    for i in order:
        if not (table >= values[i]).all(axis=1).any():
            kept.append(int(i))
            table = np.vstack([table, values[i]])
    return kept


def build(p, weights, dishes=DISHES) -> tuple:
    """``(catalog, candidates)``: the undominated formations, and how many were tried."""
    scans = scans_per_orbit(p)
    starts = np.arange(0, scans, START_EVERY)
    # A flyby that starts m scans further along meets the fires m scans earlier.
    shifted = np.stack([np.roll(weights, m) for m in starts])

    formations, tables = [], []
    for f in candidates(p):
        separation = min_separation(f)
        if separation < p.r_safe * (1.0 - 1e-9):
            raise ValueError(f"{f} comes within {separation:.1f} m of the client; the limit is "
                             f"{p.r_safe:.1f} m.")
        needed = smallest_dish(f, p)
        kept = np.stack([scan_values(receives(dish, needed), p) for dish in dishes], axis=1)
        tables.append(shifted @ kept)
        formations.extend(
            Formation(f.n, f.rho_e, f.rho_i, f.psi, f.rho_lam, 2.0 * math.pi * m / scans,
                      f.spacing) for m in starts)
    # Six decimals: what the file holds, and the same on every machine.
    values = np.round(np.concatenate(tables), 6)

    keep = undominated([f.n for f in formations], values)
    return Catalog(
        formations=(Formation(0), *(formations[i] for i in keep)),
        dishes=np.array(dishes),
        values=np.vstack([np.zeros(len(dishes)), values[keep]]),
    ), len(formations)


# --- data/catalog.csv

_COLUMNS = ("n", "rho_e_m", "rho_i_m", "psi_rad", "rho_lam_m", "x0_rad", "spacing_rad")


def save(catalog: Catalog, path: Path = DATA / "catalog.csv") -> None:
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow((*_COLUMNS, *(f"g_{dish:g}" for dish in catalog.dishes)))
        for f, values in zip(catalog.formations, catalog.values):
            spacing = "" if f.spacing is None else repr(float(f.spacing))
            shape = (repr(float(v)) for v in (f.rho_e, f.rho_i, f.psi, f.rho_lam, f.x0))
            writer.writerow((f.n, *shape, spacing, *(repr(float(v)) for v in values)))


def load(path: Path = DATA / "catalog.csv") -> Catalog:
    with open(path, newline="", encoding="utf-8") as handle:
        header, *rows = csv.reader(handle)
    k = len(_COLUMNS)
    if tuple(header[:k]) != _COLUMNS or not all(name.startswith("g_") for name in header[k:]):
        raise ValueError(f"{path}: unexpected header {header}. Rebuild it with "
                         f"`python examples/flyby_fleet/catalog.py`.")
    return Catalog(
        formations=tuple(Formation(int(row[0]), *map(float, row[1:k - 1]),
                                   float(row[k - 1]) if row[k - 1] else None) for row in rows),
        dishes=np.array([float(name[2:]) for name in header[k:]]),
        values=np.array([[float(v) for v in row[k:]] for row in rows]),
    )


def main():
    p = load_params()
    catalog, tried = build(p, load_fire_timing(scans_per_orbit(p)))
    save(catalog)
    print(f"{tried} formations tried, {len(catalog.formations) - 1} kept")
    print("flybys  kept  best value factor at a dish of 0.3, 0.4, 0.5, 1.0, 1.5 m")
    show = [catalog.dishes.tolist().index(d) for d in (0.3, 0.4, 0.5, 1.0, 1.5)]
    for n in range(1, int(p.n_max) + 1):
        table = catalog.values[catalog.counts == n]
        print(f"{n:6d}  {len(table):4d}  "
              + "  ".join(f"{v:.3f}" for v in table.max(axis=0)[show]))


if __name__ == "__main__":
    main()
