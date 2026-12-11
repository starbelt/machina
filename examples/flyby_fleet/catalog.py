"""
Catalog of the formations that the MILP can select, with the value factor of each.

    python examples/flyby_fleet/catalog.py          rebuilds data/catalog.csv

A formation is a relative orbit, a number of flybys, their spacing and their start phase. The
catalog is a grid of formations, with the value factor g of each at every dish size in DISHES.
Two rules limit its size.

1. Each orbit has the smallest radial amplitude that keeps the radial-normal separation r_safe:

    rho_e = r_safe sqrt((rho_i^2 - r_safe^2) / (rho_i^2 cos^2 psi - r_safe^2)),

   or rho_e = r_safe when rho_i = r_safe and sin psi = 0.

2. A formation is kept if, at some dish between the smallest and the largest, no formation with as
   many flybys or fewer has a larger value factor. The value factor is interpolated linearly
   between dish sizes, as in the MILP. All flybys have the same dish and all clients use the same
   catalog, so the formations that are removed do not change the optimum.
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

__all__ = ["DISHES", "Catalog", "build", "ever_best", "save", "load"]

# Dish diameters [m], at smaller steps where the value factor changes faster.
DISHES = (0.3, 0.3125, 0.325, 0.3375, 0.35, 0.3625, 0.375, 0.3875, 0.4, 0.4125, 0.425, 0.4375,
          0.45, 0.4625, 0.475, 0.4875, 0.5, 0.55, 0.6,
          0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5)

# The grid, with lengths in units of r_safe and angles in degrees.
CROSS_TRACK = (1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
PSI = (0, 15, 30, -15, -30, 180, 165, 195, 150, 210)
OFFSET = (-4.0, -3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 4.0)
# Finer offsets for the smallest orbit (cross-track 1), which is the best for a small dish.
FINE_OFFSET = (-4.0, -3.0, -2.0, *(i / 20 for i in range(-20, 21)), 2.0, 3.0, 4.0)
SPACING = tuple(range(60, 181, 10))     # at 60 or more, flybys stay r_safe apart
START_EVERY = 7                         # scans between start phases: 35 minutes


@dataclass(frozen=True)
class Catalog:
    """Formations and their value factors. Entry 0 is the empty formation, with zero value."""

    formations: tuple       # of Formation
    dishes: np.ndarray      # (K,) [m]
    values: np.ndarray      # (formations, K) value factor g

    @property
    def counts(self) -> np.ndarray:
        """Number of flybys in each formation."""
        return np.array([f.n for f in self.formations])


def orbits(p):
    """Relative orbits of the grid, at the separation limit: ``(rho_e, rho_i, psi, rho_lam)``."""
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
                continue        # no rho_e gives the separation
            for offset in FINE_OFFSET if multiple == 1.0 else OFFSET:
                yield rho_e, rho_i, psi, offset * r


def candidates(p):
    """Formations of the grid, at start phase zero."""
    for rho_e, rho_i, psi, rho_lam in orbits(p):
        yield Formation(1, rho_e, rho_i, psi, rho_lam)
        for n in range(2, int(p.n_max) + 1):
            for spacing in SPACING:
                if n * spacing <= 360:
                    yield Formation(n, rho_e, rho_i, psi, rho_lam, spacing=math.radians(spacing))


def _highest(left, right) -> list:
    """Indices of the lines that are highest at some dish between two dish sizes.

    ``left`` and ``right`` are the values of the lines at the two sizes. Of equal lines, only the
    first is listed.
    """
    slope = right - left
    tied = np.flatnonzero(left == left.max())
    line = tied[slope[tied].argmax()]
    found = [line]
    while True:
        # The next highest line is the steeper line with the first crossing.
        steeper = np.flatnonzero(slope > slope[line])
        meet = (left[line] - left[steeper]) / (slope[steeper] - slope[line])
        if not (meet < 1.0).any():
            return found
        tied = steeper[meet == meet.min()]
        line = tied[slope[tied].argmax()]
        found.append(line)


def ever_best(counts, values) -> list:
    """Indices of the formations to keep, in increasing number of flybys.

    ``counts`` is (formations,), ``values`` is (formations, K). A formation is kept if it is the
    best at some dish for some limit on the number of flybys. Of equal formations, the one with
    the fewest flybys is kept, then the first.
    """
    counts, values = np.asarray(counts), np.asarray(values)
    order = np.argsort(counts, kind="stable")
    counts, columns = counts[order], values[order].T
    keep = np.zeros(len(order), dtype=bool)
    for limit in np.unique(counts):
        allowed = np.searchsorted(counts, limit, side="right")
        for left, right in zip(columns[:-1, :allowed], columns[1:, :allowed]):
            keep[_highest(left, right)] = True
    return order[keep].tolist()


def build(p, weights, dishes=DISHES) -> tuple:
    """``(catalog, tried)``: the catalog, and the number of formations evaluated."""
    scans = scans_per_orbit(p)
    starts = np.arange(0, scans, START_EVERY)
    # A start phase of m scans is equivalent to a shift of the fire timing by m scans.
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
    # Integers in units of 1e-6, the precision of the file. Equal values then compare equal, and
    # the result is the same on every machine.
    values = np.rint(1e6 * np.concatenate(tables)).astype(int)

    keep = ever_best([f.n for f in formations], values)
    return Catalog(
        formations=(Formation(0), *(formations[i] for i in keep)),
        dishes=np.array(dishes),
        values=np.vstack([np.zeros(len(dishes)), values[keep] / 1e6]),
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
