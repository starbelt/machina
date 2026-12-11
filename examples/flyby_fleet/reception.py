"""
Reception model: the scans that a formation receives, and its value factor g.

A flyby receives its client's downlink through the side lobes of the client's antenna. It receives
a scan with a dish of diameter d if its position r relative to the client satisfies

    ||r|| <= R_side d / d_ref        and        off-axis angle <= phi_block

The first condition is the range of the dish. Beyond phi_block the client's body blocks the link.

The relative orbit around the client repeats every sidereal day. The machina factory
transform.formation_to_rtn gives the position at angle x along the orbit:

    r(x) = (-rho_e cos x,  rho_lam + 2 rho_e sin x,  rho_i sin(x + psi))     radial, along, normal

A formation receives a scan if any of its flybys receives it. A fire in a missed scan is detected
at the next received scan. The wait of a fire that starts in scan j is

    w_j = 0 if scan j is received, otherwise T_refresh + w_(j+1)

The value of a detection at latency L is G(L) = 1 / (1 + (L / tau)^q). The value factor is

    g = sum over j of  omega_j  G(L_fix + w_j) / G(L_fix)

where omega_j is the share of the season value from fires that start in scan j (fire_timing.csv).

G is applied to each wait before the average is taken, because G is nonlinear. The value factor
depends on the time of day of the outage, so the start phase x0 (the angle x at EPOCH_ISO) is a
property of the formation.

The functions are not differentiable. Lengths are in meters.
"""

import math
from dataclasses import dataclass
from functools import cache

import casadi as ca
import numpy as np

import machina.astro  # noqa: F401  (registers the orbit and beam factories)
from machina.library import registry

__all__ = ["EPOCH_ISO", "Formation", "scans_per_orbit", "boresight", "positions",
           "min_separation", "smallest_dish", "receives", "received", "waits", "scan_values",
           "value_factor", "antenna_mass"]

# Time zero of the start phase x0 and of the scans in fire_timing.csv: the first day of the 2025
# season.
EPOCH_ISO = "2025-07-01T00:00:00Z"


@dataclass(frozen=True)
class Formation:
    """``n`` flybys on one relative orbit."""

    n: int
    rho_e: float = 0.0      # [m] radial amplitude; the along-track amplitude is twice this
    rho_i: float = 0.0      # [m] cross-track amplitude
    psi: float = 0.0        # [rad] phase of the cross-track motion
    rho_lam: float = 0.0    # [m] along-track offset of the orbit's center
    x0: float = 0.0         # [rad] angle x of the first flyby at EPOCH_ISO
    spacing: float = None   # [rad] between adjacent flybys; None: 2 pi / n

    @property
    def step(self) -> float:
        """Angle between adjacent flybys [rad]."""
        return 2.0 * math.pi / max(self.n, 1) if self.spacing is None else self.spacing


def scans_per_orbit(p) -> int:
    """Number of scans in one relative orbit."""
    return round(p.T_sid / p.T_refresh)


def boresight(p) -> np.ndarray:
    """Unit vector along the client's raw-link antenna: nadir (-R), tilted north (+N)."""
    return np.array([-math.cos(p.boresight_tilt), 0.0, math.sin(p.boresight_tilt)])


@cache
def _orbit(n: int, scans: int):
    """Positions of ``n`` flybys, mapped over the scans."""
    return registry.get("transform.formation_to_rtn")(n=n).function.map(scans)


@cache
def _off_axis(scans: int):
    """Angle from the antenna's boresight, mapped over the scans."""
    return registry.get("geometry.off_axis_angle")().function.map(scans)


def positions(formation: Formation, p) -> np.ndarray:
    """Position of each flyby at each scan, ``(n, scans, 3)`` in the client's RTN frame."""
    f, scans = formation, scans_per_orbit(p)
    if f.n == 0:
        return np.zeros((0, scans, 3))
    x = f.x0 + 2.0 * math.pi * np.arange(scans) / scans
    r = np.array(_orbit(f.n, scans)(f.rho_e, f.rho_i, f.psi, f.rho_lam, ca.DM(x).T, f.step))
    return r.reshape(3, scans, f.n).transpose(2, 1, 0)      # one column per scan and flyby


def min_separation(formation: Formation) -> float:
    """Minimum distance to the client in the radial-normal plane [m]."""
    f = formation
    # With a = 1 the relative eccentricity and inclination vectors are in meters.
    separation = registry.get("geometry.rn_min_separation")(a=1.0).function
    return float(separation(ca.DM([f.rho_e, 0.0]),
                            f.rho_i * ca.DM([math.cos(f.psi), -math.sin(f.psi)])))


def smallest_dish(formation: Formation, p) -> np.ndarray:
    """Smallest dish that receives each scan [m]; ``inf`` where the link is blocked."""
    scans = scans_per_orbit(p)
    angle = _off_axis(scans)
    best = np.full(scans, np.inf)
    for r in positions(formation, p):
        dish = np.linalg.norm(r, axis=1) * p.d_ref / p.R_side
        off_axis = np.array(angle(ca.DM(boresight(p)), ca.DM(r.T))).ravel()
        best = np.minimum(best, np.where(off_axis <= p.phi_block, dish, np.inf))
    return best


def receives(dish: float, needed) -> np.ndarray:
    """Whether a dish receives each scan, given the smallest dish that does.

    The relative tolerance of 1e-9 covers rounding at the edge of the range.
    """
    return np.asarray(needed) <= dish * (1.0 + 1e-9)


def received(formation: Formation, dish: float, p) -> np.ndarray:
    """Whether each scan is received by any flyby of the formation."""
    return receives(dish, smallest_dish(formation, p))


def waits(received_scans, T_refresh: float) -> np.ndarray:
    """Time from each scan to the next received scan, periodic over the cycle [s].

    Zero for a received scan. ``inf`` for all scans if none is received.
    """
    received_scans = np.asarray(received_scans, dtype=bool)
    scans = np.arange(received_scans.size)
    hits = np.flatnonzero(received_scans)
    if hits.size == 0:
        return np.full(received_scans.size, np.inf)
    hits = np.append(hits, hits[0] + received_scans.size)     # first hit of the next cycle
    return T_refresh * (hits[np.searchsorted(hits, scans)] - scans)


def scan_values(received_scans, p) -> np.ndarray:
    """``G(L_fix + w_j) / G(L_fix)`` for a fire that starts in each scan j, 0 to 1."""
    latency = p.L_fix + waits(received_scans, p.T_refresh)
    value = 1.0 / (1.0 + (latency / p.tau) ** p.q)
    return value * (1.0 + (p.L_fix / p.tau) ** p.q)


def value_factor(received_scans, weights, p) -> float:
    """Value factor g: the share of the full-reception value that is kept, 0 to 1."""
    return float(np.dot(weights, scan_values(received_scans, p)))


def antenna_mass(dish, p):
    """Receive antenna mass at a dish diameter [kg]."""
    return p.mu_0 + p.mu_2 * dish ** 2
