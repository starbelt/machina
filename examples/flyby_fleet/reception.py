"""
What a formation of flybys receives, and what that is worth.

A flyby listens to its client's downlink through the antenna's side lobes. It receives a scan
when it is close enough for its dish and not behind the client's body:

    ||r|| <= R_side d / d_ref        and        off-axis angle <= phi_block

Around the client it follows a relative orbit that repeats every sidereal day, one machina factory
(transform.formation_to_rtn). At angle x along it,

    r(x) = (-rho_e cos x,  rho_lam + 2 rho_e sin x,  rho_i sin(x + psi))     radial, along, normal

The client has a scan if any flyby of the formation received it. A missed scan does not lose its
fires; they wait for the next scan that is received. So a fire that starts in scan j waits

    w_j = 0 if scan j is received, otherwise T_refresh + w_(j+1)

and a wait costs value through the timeliness curve G(L) = 1 / (1 + (L / tau)^q):

    g = sum over j of  omega_j  G(L_fix + w_j) / G(L_fix)

with omega_j the share of the season's value whose fires start in scan j (fire_timing.csv).

Two things follow. The curve is applied to each wait and then averaged, never to the average
wait: a few long waits cost little, and averaging first would charge them to every fire. And
*when* the outage falls matters, because most fires start during the day. The start phase x0,
the angle x at EPOCH_ISO, is therefore part of a formation.

Exact and not differentiable: these functions score designs. All lengths in metres.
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

# The instant the start phase x0 and the scans of fire_timing.csv count from: the first day of
# the 2025 season.
EPOCH_ISO = "2025-07-01T00:00:00Z"


@dataclass(frozen=True)
class Formation:
    """``n`` flybys on one relative orbit, spaced along it."""

    n: int
    rho_e: float = 0.0      # [m] radial amplitude; the along-track amplitude is twice this
    rho_i: float = 0.0      # [m] cross-track amplitude
    psi: float = 0.0        # [rad] phase of the cross-track motion
    rho_lam: float = 0.0    # [m] along-track offset of the orbit's center
    x0: float = 0.0         # [rad] where the first flyby is at EPOCH_ISO
    spacing: float = None   # [rad] between neighbours; None spreads them evenly, 2 pi / n

    @property
    def step(self) -> float:
        """The angle from each flyby to the next [rad]."""
        return 2.0 * math.pi / max(self.n, 1) if self.spacing is None else self.spacing


def scans_per_orbit(p) -> int:
    """Scans the client sends while a flyby goes once around it."""
    return round(p.T_sid / p.T_refresh)


def boresight(p) -> np.ndarray:
    """Direction of the client's raw-link antenna: nadir (-R), tilted north (+N)."""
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
    """Closest approach to the client in the radial-normal plane [m]."""
    f = formation
    # a = 1: the two vectors then carry lengths, the amplitudes of the orbit.
    separation = registry.get("geometry.rn_min_separation")(a=1.0).function
    return float(separation(ca.DM([f.rho_e, 0.0]),
                            f.rho_i * ca.DM([math.cos(f.psi), -math.sin(f.psi)])))


def smallest_dish(formation: Formation, p) -> np.ndarray:
    """The smallest dish that receives each scan [m]; ``inf`` where the link is blocked.

    One evaluation answers every dish size: see :func:`receives`.
    """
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

    A scan exactly at the edge of the range counts as received, whatever the rounding.
    """
    return np.asarray(needed) <= dish * (1.0 + 1e-9)


def received(formation: Formation, dish: float, p) -> np.ndarray:
    """Whether each scan is received by any flyby of the formation."""
    return receives(dish, smallest_dish(formation, p))


def waits(received_scans, T_refresh: float) -> np.ndarray:
    """Seconds from each scan to the next one received, around the cycle.

    Zero where the scan is received, ``inf`` everywhere when none is.
    """
    received_scans = np.asarray(received_scans, dtype=bool)
    scans = np.arange(received_scans.size)
    hits = np.flatnonzero(received_scans)
    if hits.size == 0:
        return np.full(received_scans.size, np.inf)
    hits = np.append(hits, hits[0] + received_scans.size)     # the first one of the next cycle
    return T_refresh * (hits[np.searchsorted(hits, scans)] - scans)


def scan_values(received_scans, p) -> np.ndarray:
    """Share of its full value a fire keeps, by the scan it starts in, 0 to 1."""
    latency = p.L_fix + waits(received_scans, p.T_refresh)
    value = 1.0 / (1.0 + (latency / p.tau) ** p.q)
    return value * (1.0 + (p.L_fix / p.tau) ** p.q)


def value_factor(received_scans, weights, p) -> float:
    """Share of the full-reception value that survives the missed scans, 0 to 1."""
    return float(np.dot(weights, scan_values(received_scans, p)))


def antenna_mass(dish, p):
    """Receive antenna mass at a dish diameter [kg]."""
    return p.mu_0 + p.mu_2 * dish ** 2
