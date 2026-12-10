"""
machina time: the one time standard of the astro pack, and the factories on it.

**machina time** ``t`` [s] is ``86400 * (JD_UTC - 2451545.0)``: seconds since
J2000 noon (2000-01-01T12:00:00Z) counted on the UTC calendar with 86400 s
days. :func:`seconds_from_iso` and :func:`iso_from_seconds` are the only
conversions between it and a calendar date.

What the standard leaves out, and where it would go:

* UT1 is taken equal to UTC (:data:`UT1_MINUS_UTC_S`). The true difference
  stays under 0.9 s, which is under 420 m of Earth rotation at the equator.
  Earth orientation data would replace that constant.
* No leap second is counted, so a scenario must not span one.
* TT, TDB and relativistic time are not modelled. They enter where UT1 does:
  as an offset applied before a time is used.

**Frames.** ``ecef`` is the Earth-fixed frame. ``eci`` is that frame turned
back by the Greenwich mean sidereal angle about z, and
``transform.eci_to_ecef`` is the only conversion between them. Precession,
nutation and polar motion are not modelled.

**The epoch** of a problem is the machina time of its ``t = 0``. One root
component, :class:`machina.astro.Epoch`, owns it and puts it on the wire as
the signal ``epoch``.

Registered functions
--------------------
util.gmst              -- machina time -> Greenwich mean sidereal time [rad], wrapped to [0, 2 pi)
transform.eci_to_ecef  -- ECI position and machina time -> Earth-fixed position
"""

import math
from datetime import datetime, timedelta

import casadi as ca

from machina.library.registry import register
from machina.model.descriptor import FunctionDescriptor

__all__ = ["J2000", "UT1_MINUS_UTC_S", "seconds_from_iso", "iso_from_seconds"]

J2000 = datetime(2000, 1, 1, 12)   # naive, read as UTC: machina time counts from here
UT1_MINUS_UTC_S = 0.0              # the seam for Earth orientation data (and for TT, TDB)

_ISO_FORMATS = ("%Y-%m-%dT%H:%M:%SZ", "%Y-%m-%dT%H:%M:%S.%fZ")


def seconds_from_iso(text: str) -> float:
    """machina time [s] of a UTC instant written ``YYYY-MM-DDTHH:MM:SS[.ffffff]Z``.

    The trailing ``Z`` is required: machina time is defined on UTC, and a
    local time or an offset would be a second convention.
    """
    if not isinstance(text, str):
        raise TypeError(
            f"seconds_from_iso: expected a string like '2026-12-08T00:00:00Z', got "
            f"{type(text).__name__}")
    for fmt in _ISO_FORMATS:   # strptime, not fromisoformat: Python 3.10 refuses the 'Z'
        try:
            instant = datetime.strptime(text, fmt)
        except ValueError:
            continue
        return (instant - J2000).total_seconds()
    raise ValueError(
        f"seconds_from_iso: {text!r} is not a UTC instant. Write it as "
        f"'YYYY-MM-DDTHH:MM:SSZ' (fractional seconds allowed, the 'Z' is required)")


def iso_from_seconds(t: float) -> str:
    """The UTC instant of machina time ``t`` [s], as :func:`seconds_from_iso` reads it.

    Whole seconds print without a fraction; anything else prints microseconds.
    """
    t = float(t)
    if not math.isfinite(t):
        raise ValueError(f"iso_from_seconds: t = {t} is not a finite number of seconds")
    instant = J2000 + timedelta(seconds=t)
    fmt = _ISO_FORMATS[1] if instant.microsecond else _ISO_FORMATS[0]
    return instant.strftime(fmt)


@register('util.gmst')
def make_gmst() -> FunctionDescriptor:
    """
        Factory for J2000, seconds -> GMST angle (wrapped 0, 2pi)

        Factory Parameters
        -------------------
        none

        Function interface
        -------------------
        Inputs
            t_j2000 : (1, 1) -- time since J2000 [sec]

        Outputs:
            theta : (1, 1) -- GMST angle [rad], [0, 2pi)

        Notes:
            Uses the Vallado polynomial
    """

    t_j2000_s = ca.SX.sym('t_j2000')
    T_UT1 = t_j2000_s / (36525.0 * 86400.0)
    theta_g_sec = 67310.54841 + (876600 * 60* 60 + 8640184.812866) * T_UT1 + 0.093104*T_UT1**2 - 6.2e-6 * T_UT1**3
    theta_g_sec = ca.fmod(ca.fmod(theta_g_sec, 86400) + 86400, 86400) # handle negative values smoothly, may revist if this slows evals significantly
    theta_g_rad = theta_g_sec * (2*ca.pi / 86400)

    fn = ca.Function(
        'gmst',
        [t_j2000_s], [theta_g_rad],
        ['t_j2000'], ['theta_g']
    )

    return FunctionDescriptor(
        fn,
        description="Seconds since J2000 to the GMST angle [rad], wrapped to [0, 2 pi)"
    )


@register('transform.eci_to_ecef')
def make_eci_to_ecef() -> FunctionDescriptor:
    """
        Factory for ECI position -> Earth-fixed position at a machina time

        Factory Parameters
        -------------------
        none

        Function interface
        -------------------
        Inputs
            r_eci : (3, 1) -- position in the eci frame [any length unit]
            t     : (1, 1) -- machina time [s]

        Outputs:
            r_ecef : (3, 1) -- the same position in the ecef frame

        Notes:
            r_ecef = R_z(theta) r_eci with theta = util.gmst(t + UT1_MINUS_UTC_S), so
            x_ecef =  cos(theta) x + sin(theta) y and y_ecef = -sin(theta) x + cos(theta) y.
            Position only: a velocity also needs the omega x r term.
    """
    r_eci = ca.SX.sym('r_eci', 3)
    t = ca.SX.sym('t')

    theta = make_gmst().function(t + UT1_MINUS_UTC_S)
    cos_t, sin_t = ca.cos(theta), ca.sin(theta)
    r_ecef = ca.vertcat(
        cos_t * r_eci[0] + sin_t * r_eci[1],
        -sin_t * r_eci[0] + cos_t * r_eci[1],
        r_eci[2],
    )

    fn = ca.Function(
        'eci_to_ecef',
        [r_eci, t], [r_ecef],
        ['r_eci', 't'], ['r_ecef']
    )

    return FunctionDescriptor(
        fn,
        description="ECI position to Earth-fixed position at a machina time (GMST rotation about z)"
    )
