"""
machina.astro.access -- what a site sees of an orbit, on a uniform time grid.

Post-solve and display-only: numbers in, numpy out, nothing here goes back on
the wire (Decision Log #33 covers the derived elements; the same holds for
visit windows). It answers the questions a solved design is asked next: where
is the satellite at each time, how high does it stand over the site, when
does each pass start and end.

The ephemeris inverts the model's own time of flight instead of calling a
propagator: the mean longitude grows linearly in time, Kepler's equation in
equinoctial elements gives the eccentric longitude (Newton, in numpy), and
the true longitude follows in closed form. Positions then come from the same
``transform.mee_to_eci`` and ``transform.eci_to_ecef`` the NLP used, so the
view and the model share one orbit and one Earth.
"""

import math

import casadi as ca
import numpy as np

from machina.astro.geometry import make_site_ecef, make_site_elevation
from machina.astro.time import make_eci_to_ecef
from machina.astro.transforms import make_mee_to_eci

__all__ = ["period", "true_longitude", "ephemeris", "look_angles", "visit_windows",
           "summarize"]

_NEWTON_STEPS = 50


def _closed(f: float, g: float, where: str) -> float:
    """``1 - e^2``, refusing an orbit that is not closed."""
    s2 = 1.0 - f * f - g * g
    if not s2 > 0.0:
        raise ValueError(
            f"{where}: f = {f}, g = {g} give e = {math.hypot(f, g):.6g} >= 1. The access "
            f"analysis covers closed orbits only")
    return s2


def period(p: float, f: float, g: float, *, mu: float) -> float:
    """Orbital period [s] of the elements (display-only, like every derived element)."""
    sma = p / _closed(f, g, "access.period")
    return 2.0 * math.pi * math.sqrt(sma ** 3 / mu)


def _mean_longitude(f: float, g: float, lon):
    """Mean longitude at true longitude ``lon``: the formulas of transform.mee_time_of_flight."""
    s2 = 1.0 - f * f - g * g
    s = math.sqrt(s2)
    beta = 1.0 / (1.0 + s)
    cos_l, sin_l = np.cos(lon), np.sin(lon)
    w = 1.0 + f * cos_l + g * sin_l
    a_term = s2 * cos_l / w + f
    b_term = s2 * sin_l / w + g
    cos_f = ((1.0 - f * f * beta) * a_term - f * g * beta * b_term) / s
    sin_f = ((1.0 - g * g * beta) * b_term - f * g * beta * a_term) / s
    ecc_lon = lon + np.arctan2(sin_f * cos_l - cos_f * sin_l, cos_f * cos_l + sin_f * sin_l)
    return ecc_lon - f * sin_f + g * cos_f


def true_longitude(p: float, f: float, g: float, L0: float, t, *, mu: float) -> np.ndarray:
    """True longitude [rad] at times ``t`` [s] after the satellite was at ``L0``.

    Unwrapped: it grows by ``2 pi`` each revolution, the way the model's
    samples count it. The inverse of ``transform.mee_time_of_flight``.
    """
    t = np.asarray(t, dtype=float).reshape(-1)
    s2 = _closed(f, g, "access.true_longitude")
    mean_motion = math.sqrt(mu / (p / s2) ** 3)
    mean_lon = _mean_longitude(f, g, float(L0)) + mean_motion * t

    # Kepler's equation in equinoctial elements, F - f sin F + g cos F = lambda. The start is
    # the first-order solution; from there Newton converges for every closed orbit.
    ecc_lon = mean_lon + f * np.sin(mean_lon) - g * np.cos(mean_lon)
    tolerance = 8.0 * np.finfo(float).eps * max(1.0, float(np.max(np.abs(mean_lon), initial=0.0)))
    for _ in range(_NEWTON_STEPS):
        sin_f, cos_f = np.sin(ecc_lon), np.cos(ecc_lon)
        step = (ecc_lon - f * sin_f + g * cos_f - mean_lon) / (1.0 - f * cos_f - g * sin_f)
        ecc_lon = ecc_lon - step
        if float(np.max(np.abs(step), initial=0.0)) <= tolerance:
            break
    else:
        raise RuntimeError(
            f"access.true_longitude: Kepler's equation did not converge in {_NEWTON_STEPS} "
            f"Newton steps for f = {f}, g = {g} (e = {math.hypot(f, g):.6g})")

    beta = 1.0 / (1.0 + math.sqrt(s2))
    sin_f, cos_f = np.sin(ecc_lon), np.cos(ecc_lon)
    x = (1.0 - g * g * beta) * cos_f + f * g * beta * sin_f - f     # (r/a) cos L
    y = (1.0 - f * f * beta) * sin_f + f * g * beta * cos_f - g     # (r/a) sin L
    return ecc_lon + np.arctan2(y * cos_f - x * sin_f, x * cos_f + y * sin_f)


def ephemeris(elements, t, *, epoch: float, mu: float) -> dict:
    """Positions of a two-body orbit on a time grid.

    ``elements`` is ``(p, f, g, h, k, L0)`` with ``L0`` the true longitude at
    the epoch; ``t`` is seconds after the epoch; ``epoch`` is machina time.
    Returns ``t``, ``L`` (true longitude, unwrapped) and the ``(n, 3)``
    positions ``r_eci`` and ``r_ecef`` in kilometres.
    """
    p, f, g, h, k, L0 = (float(np.asarray(v, dtype=float).reshape(-1)[0]) for v in elements)
    t = np.asarray(t, dtype=float).reshape(-1)
    n = t.size
    if n == 0:
        raise ValueError("access.ephemeris: the time grid is empty")
    lon = true_longitude(p, f, g, L0, t, mu=mu)

    mee = np.vstack([np.full(n, p), np.full(n, f), np.full(n, g), np.full(n, h), np.full(n, k),
                     lon])
    r_eci = make_mee_to_eci(mu=mu).function.map(n)(ca.DM(mee))[0]
    r_ecef = make_eci_to_ecef().function.map(n)(r_eci, ca.DM(float(epoch) + t).T)
    return {"t": t, "L": lon,
            "r_eci": np.asarray(r_eci).T.copy(), "r_ecef": np.asarray(r_ecef).T.copy()}


def look_angles(r_ecef, *, lat: float, lon: float, alt: float = 0.0,
                R_equator: float, flattening: float) -> dict:
    """Elevation, azimuth and range of Earth-fixed positions as seen from a site.

    ``r_ecef`` is ``(n, 3)`` kilometres; ``lat``, ``lon`` are radians and
    ``alt`` kilometres. Returns ``elevation`` and ``azimuth`` [rad]
    (azimuth clockwise from north, in ``[0, 2 pi)``), ``range`` [km], and the
    site's ``r_site`` and ``up``. The elevation is ``geometry.site_elevation``,
    the function the coverage model scores.
    """
    r_ecef = np.asarray(r_ecef, dtype=float).reshape(-1, 3)
    n = r_ecef.shape[0]
    r_site, up = make_site_ecef(R_equator=R_equator, flattening=flattening).function(
        float(lat), float(lon), float(alt))
    elevation = make_site_elevation().function.map(n)(
        ca.DM(r_ecef.T), ca.repmat(r_site, 1, n), ca.repmat(up, 1, n))

    r_site = np.asarray(r_site).reshape(3)
    up = np.asarray(up).reshape(3)
    east = np.array([-math.sin(lon), math.cos(lon), 0.0])
    north = np.cross(up, east)
    rho = r_ecef - r_site
    azimuth = np.mod(np.arctan2(rho @ east, rho @ north), 2.0 * math.pi)
    azimuth[azimuth >= 2.0 * math.pi] = 0.0    # mod rounds a tiny negative angle up to 2 pi
    return {"elevation": np.asarray(elevation).reshape(-1), "azimuth": azimuth,
            "range": np.linalg.norm(rho, axis=1), "r_site": r_site, "up": up}


def visit_windows(t, elevation, mask: float) -> list:
    """The intervals in which ``elevation`` is at or above ``mask``, in grid order.

    Each window is a dict: ``rise`` and ``set`` [s] (the mask crossings,
    interpolated linearly between grid points), ``duration`` [s], ``peak``
    [s] and ``peak_elevation`` [rad] (the highest grid point), and
    ``open_start`` / ``open_end``, true when the grid begins or ends inside
    the pass, so that end is the grid's edge and not a crossing.
    """
    t = np.asarray(t, dtype=float).reshape(-1)
    elevation = np.asarray(elevation, dtype=float).reshape(-1)
    if t.shape != elevation.shape or t.size < 2:
        raise ValueError(
            f"access.visit_windows: t and elevation must be equal-length series of at least "
            f"two points, got {t.shape} and {elevation.shape}")
    above = elevation >= mask
    change = np.flatnonzero(above[1:] != above[:-1])     # the crossing lies in (i, i + 1)

    def crossing(i):
        fraction = (mask - elevation[i]) / (elevation[i + 1] - elevation[i])
        return float(t[i] + fraction * (t[i + 1] - t[i]))

    starts = [(None, 0)] if above[0] else []
    stops = []
    for i in change:
        if above[i + 1]:
            starts.append((crossing(i), int(i) + 1))
        else:
            stops.append((crossing(i), int(i)))
    if above[-1]:
        stops.append((None, t.size - 1))

    windows = []
    for (rise, first), (fall, last) in zip(starts, stops):
        top = first + int(np.argmax(elevation[first:last + 1]))
        begin = float(t[0]) if rise is None else rise
        end = float(t[-1]) if fall is None else fall
        windows.append({"rise": begin, "set": end, "duration": end - begin,
                        "peak": float(t[top]), "peak_elevation": float(elevation[top]),
                        "open_start": rise is None, "open_end": fall is None})
    return windows


def summarize(windows: list, t_start: float, t_stop: float) -> dict:
    """Pass statistics over ``[t_start, t_stop]``, all times in seconds.

    ``passes``, ``fraction`` (time in view over the span), ``mean_pass``,
    ``longest_pass`` and ``longest_gap`` (the longest stretch with no pass,
    counting the stretches before the first pass and after the last).
    """
    span = float(t_stop) - float(t_start)
    if not span > 0.0:
        raise ValueError(f"access.summarize: the span [{t_start}, {t_stop}] is empty")
    durations = [w["duration"] for w in windows]
    edges = [float(t_start)]
    for window in windows:
        edges.extend((window["rise"], window["set"]))
    edges.append(float(t_stop))
    gaps = [edges[i + 1] - edges[i] for i in range(0, len(edges), 2)]
    return {"passes": len(windows),
            "fraction": sum(durations) / span,
            "mean_pass": sum(durations) / len(durations) if durations else 0.0,
            "longest_pass": max(durations, default=0.0),
            "longest_gap": max(gaps)}
