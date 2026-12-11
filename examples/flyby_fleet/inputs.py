"""
Read and check the input tables of the flyby fleet example.

params.csv                 scalar parameters with provenance (machina params format)
data/operating_points.csv  operating points: detectors and boards
data/fire_timing.csv       share of the 2025 season value by the scan in which a fire starts

Units are SI. Provenance codes: D documented, P physics, E estimate, A assumption, M measured.
"""

import csv
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from machina.params import values_from

__all__ = ["HERE", "DATA", "OperatingPoint", "load_params", "load_operating_points",
           "load_fire_timing", "power_mass_per_watt"]

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"


def load_params(path: Path = HERE / "params.csv") -> SimpleNamespace:
    """The values of params.csv as attributes: ``load_params().T_refresh``."""
    return SimpleNamespace(**{name: row.value for name, row in values_from(path).items()})


def power_mass_per_watt(p) -> float:
    """Solar array and battery mass per watt of constant load [kg/W].

    The cycle-average power of the array equals the load. The battery supplies the load during
    the longest eclipse: ``sigma_A / kappa + sigma_B T_eclipse / (DoD eta_b)``.
    """
    return p.sigma_A / p.kappa + p.sigma_B * p.T_eclipse / (p.DoD * p.eta_b)


@dataclass(frozen=True)
class OperatingPoint:
    """One detector on one board. All flybys of a fleet carry the same one."""

    name: str
    detector: str
    precision: str
    board: str
    value: float         # season value when every scan is received, 0 to 1
    detect_time: float   # [s] per scan
    power: float         # [W] average over a scan interval
    module_mass: float   # [kg] board, carrier and housing

    def added_mass(self, p) -> float:
        """Mass of the board and of the array and battery that power it [kg]."""
        return self.module_mass + power_mass_per_watt(p) * self.power


def load_operating_points(p, path: Path = DATA / "operating_points.csv") -> tuple:
    """All operating points, in file order. A detection time above ``T_refresh`` is an error."""
    points = []
    with open(path, newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            point = OperatingPoint(
                name=row["name"], detector=row["detector"], precision=row["precision"],
                board=row["board"], value=float(row["value"]),
                detect_time=float(row["detect_time_s"]), power=float(row["power_W"]),
                module_mass=float(row["module_mass_kg"]))
            if point.detect_time > p.T_refresh:
                raise ValueError(
                    f"{path}: {point.name} needs {point.detect_time} s per scan, but a scan "
                    f"arrives every {p.T_refresh} s. Remove the row or speed the detector up.")
            points.append(point)
    return tuple(points)


def load_fire_timing(scans: int, path: Path = DATA / "fire_timing.csv") -> np.ndarray:
    """Share of the season value from fires that start in each scan, ``(scans,)``; sums to 1."""
    with open(path, newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if [int(row["scan"]) for row in rows] != list(range(scans)):
        raise ValueError(f"{path}: expected scans 0 to {scans - 1} in order, one per row.")
    weights = np.array([float(row["weight"]) for row in rows])
    if (weights < 0.0).any() or abs(weights.sum() - 1.0) > 1e-9:
        raise ValueError(f"{path}: weights must be non-negative and sum to 1; "
                         f"they sum to {weights.sum()!r}.")
    return weights
