"""
Solve a case by enumeration, as a check on the MILP.

The value does not decrease with dish size, so the best dish for each operating point is the
largest one within the mass limit. The enumeration evaluates every combination of operating point
and formations. The data and the linear interpolation between dish sizes are the same as in the
MILP.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from flyby_fleet.reception import antenna_mass

__all__ = ["enumerate_designs"]

TOLERANCE = 1e-6


def enumerate_designs(catalog, points, p, mass_limit, flyby_limit, *, clients=2) -> tuple:
    """``(value, flybys, payload_mass)``: the maximum value, then the fewest flybys that reach it,
    then the lightest payload."""
    if (np.diff(catalog.values, axis=1) < 0.0).any():
        raise ValueError("data/catalog.csv: a formation is worth less with a larger dish, so "
                         "the largest dish need not be the best one.")
    antenna = antenna_mass(catalog.dishes, p)

    # Every combination of formations: its number of flybys and its mean g at each dish size.
    flybys, shares = np.zeros(1, dtype=int), np.zeros((1, len(catalog.dishes)))
    for _ in range(clients):
        flybys = (flybys[:, None] + catalog.counts).ravel()
        shares = (shares[:, None] + catalog.values / clients).reshape(-1, len(catalog.dishes))
    allowed = flybys <= flyby_limit
    flybys, shares = flybys[allowed], shares[allowed]

    # For each operating point, the value of every combination at the largest dish.
    values = []
    for point in points:
        room = mass_limit - point.added_mass(p)
        if room < antenna[0]:
            values.append(np.full(len(flybys), -np.inf))
            continue
        k = min(np.searchsorted(antenna, room, side="right") - 1, len(antenna) - 2)
        t = min((room - antenna[k]) / (antenna[k + 1] - antenna[k]), 1.0)
        values.append(point.value * ((1.0 - t) * shares[:, k] + t * shares[:, k + 1]))
    values = np.array(values)
    value = values.max()
    if not np.isfinite(value):
        raise ValueError(f"No flyby is as light as {mass_limit} kg.")
    floor = value - TOLERANCE
    reaches = values >= floor
    fewest = int(flybys[reaches.any(axis=0)].min())

    lightest = np.inf
    for point, ok in zip(points, reaches):
        for row in point.value * shares[ok & (flybys <= fewest)]:
            lightest = min(lightest, point.added_mass(p) + _mass_to_reach(floor, row, antenna))
    return float(value), fewest, float(lightest)


def _mass_to_reach(floor, values, antenna) -> float:
    """Antenna mass at the smallest dish where the interpolated ``values`` reach ``floor`` [kg]."""
    k = int(np.argmax(values >= floor))
    if k == 0:
        return antenna[0]
    t = (floor - values[k - 1]) / (values[k] - values[k - 1])
    return antenna[k - 1] + t * (antenna[k] - antenna[k - 1])
