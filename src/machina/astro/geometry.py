"""
Geometry factories for orbital mechanics.

Registered functions
--------------------
geometry.ground_target_eci  -- Geodetic lat/lon -> ECI position (spherical Earth)
geometry.elevation_angle    -- Elevation angle of satellite above ground target horizon
geometry.site_ecef          -- Geodetic lat/lon/alt -> Earth-fixed position and local vertical
geometry.site_elevation     -- Elevation angle of a satellite above a site's horizon, Earth-fixed

The first two use the spherical Earth approximation and snapshot geometry
(Earth rotation is not modelled): the target is treated as stationary in ECI.
The ``site_*`` pair is the time-aware form: the site sits on the reference
ellipsoid in the Earth-fixed frame, its vertical is the ellipsoid normal, and
the satellite is brought to that frame with ``transform.eci_to_ecef``.

Importing this module registers all four; ``import machina.astro`` imports it.
"""

import casadi as ca

from machina.library.numerics import TINY
from machina.library.registry import register
from machina.model.descriptor import FunctionDescriptor

# ---------------------------------------------------------------------------
# geometry.ground_target_eci
# ---------------------------------------------------------------------------

@register('geometry.ground_target_eci')
def make_ground_target_eci(*, R_earth: float) -> FunctionDescriptor:
    """
    Factory for geodetic lat/lon -> ECI position on a spherical Earth.

    R_earth is baked in at factory time (consistent with the mee_to_eci(mu=...)
    pattern).  This keeps the function interface minimal and matches the
    project convention that physical constants are factory parameters.

    Factory parameters
    ------------------
    R_earth : float
        Mean Earth radius [km] (or any consistent length unit).
        Typical value: 6378.137 km (WGS-84 equatorial radius).

    Function interface
    ------------------
    Inputs
        lat : (1,1)  -- geodetic latitude  [rad]
        lon : (1,1)  -- geodetic longitude [rad]
    Output
        r_target : (3,1)  -- ECI position [km] (same units as R_earth)

    Notes
    -----
    Uses the spherical Earth approximation:
        r_target = R_earth * [cos(lat)*cos(lon),
                               cos(lat)*sin(lon),
                               sin(lat)]
    Earth rotation is not modelled — the target is stationary in ECI.
    For coverage geometry this is an adequate approximation.
    """
    lat = ca.SX.sym('lat')
    lon = ca.SX.sym('lon')

    r_target = ca.vertcat(
        R_earth * ca.cos(lat) * ca.cos(lon),
        R_earth * ca.cos(lat) * ca.sin(lon),
        R_earth * ca.sin(lat),
    )

    fn = ca.Function(
        'ground_target_eci',
        [lat, lon], [r_target],
        ['lat', 'lon'], ['r_target'],
    )
    return FunctionDescriptor(
        fn,
        description=(
            f'Geodetic lat/lon [rad] -> ECI [km] '
            f'(R_earth={R_earth} km, spherical Earth)'
        ),
    )


# ---------------------------------------------------------------------------
# geometry.elevation_angle
# ---------------------------------------------------------------------------

@register('geometry.elevation_angle')
def make_elevation_angle() -> FunctionDescriptor:
    """
    Factory for satellite elevation angle above a ground target's horizon.

    Computes the angle between the range vector (target -> satellite) and
    the local horizontal plane at the target.  Positive elevation means the
    satellite is above the horizon; zero means on the horizon; negative means
    below the horizon.

    Uses the spherical Earth approximation: the local vertical at the target
    is the geocentric radial direction r_target / ||r_target||.

    Function interface
    ------------------
    Inputs
        r_sat    : (3,1)  -- satellite ECI position [km]
        r_target : (3,1)  -- ground target ECI position [km]
    Output
        elevation : (1,1)  -- elevation angle [rad]
                              Range: [-pi/2, pi/2]
                              Positive = above horizon, negative = below.

    Math
    ----
        rho     = r_sat - r_target              (range vector)
        rho_hat = rho / ||rho||                 (unit range vector)
        n_hat   = r_target / ||r_target||       (local vertical at target)
        epsilon = arcsin(clamp(rho_hat . n_hat, -1, 1))

    Notes
    -----
    The TINY guard on ||rho|| prevents NaN when r_sat == r_target
    (degenerate case, not physical).  The dot-product is clamped to
    [-1, 1] before arcsin to avoid domain errors from floating-point noise.
    """
    r_sat    = ca.SX.sym('r_sat',    3)
    r_target = ca.SX.sym('r_target', 3)

    # Range vector
    rho      = r_sat - r_target
    rho_norm = ca.norm_2(rho)
    rho_hat  = rho / ca.fmax(rho_norm, TINY)

    # Local vertical at target (geocentric radial direction)
    r_target_norm = ca.norm_2(r_target)
    n_hat         = r_target / ca.fmax(r_target_norm, TINY)

    # Elevation angle via arcsin; clamp argument to avoid domain errors
    dot_val     = ca.dot(rho_hat, n_hat)
    dot_clamped = ca.fmin(ca.fmax(dot_val, -1.0), 1.0)
    elevation   = ca.asin(dot_clamped)

    fn = ca.Function(
        'elevation_angle',
        [r_sat, r_target], [elevation],
        ['r_sat', 'r_target'], ['elevation'],
    )
    return FunctionDescriptor(
        fn,
        description='Elevation angle [rad] of satellite above ground target horizon',
    )


# ---------------------------------------------------------------------------
# geometry.site_ecef
# ---------------------------------------------------------------------------

@register('geometry.site_ecef')
def make_site_ecef(*, R_equator: float, flattening: float) -> FunctionDescriptor:
    """
    Factory for geodetic lat/lon/alt -> Earth-fixed position and local vertical.

    Factory parameters
    ------------------
    R_equator : float
        Equatorial radius of the reference ellipsoid [km]. WGS-84: 6378.137.
    flattening : float
        Flattening of the reference ellipsoid. WGS-84: 1/298.257223563.
        Zero gives a sphere, on which the vertical is the radial direction.

    Function interface
    ------------------
    Inputs
        lat : (1,1)  -- geodetic latitude  [rad]
        lon : (1,1)  -- longitude, east positive [rad]
        alt : (1,1)  -- height above the ellipsoid [km]
    Outputs
        r_site : (3,1)  -- position in the ecef frame [km]
        up     : (3,1)  -- unit normal of the ellipsoid at the site (the local vertical)

    Math
    ----
        e2     = flattening * (2 - flattening)
        N      = R_equator / sqrt(1 - e2 sin(lat)^2)      (prime vertical radius)
        up     = [cos(lat) cos(lon), cos(lat) sin(lon), sin(lat)]
        r_site = [(N + alt) cos(lat) cos(lon), (N + alt) cos(lat) sin(lon),
                  (N (1 - e2) + alt) sin(lat)]

    ``1 - e2 sin(lat)^2 >= (1 - flattening)^2 > 0``, so the square root needs no guard.
    """
    if not 0.0 <= flattening < 1.0:
        raise ValueError(
            f"geometry.site_ecef: flattening = {flattening} must be in [0, 1); "
            f"WGS-84 is 1/298.257223563")
    lat = ca.SX.sym('lat')
    lon = ca.SX.sym('lon')
    alt = ca.SX.sym('alt')

    e2 = flattening * (2.0 - flattening)
    prime_vertical = R_equator / ca.sqrt(1.0 - e2 * ca.sin(lat) ** 2)
    up = ca.vertcat(
        ca.cos(lat) * ca.cos(lon),
        ca.cos(lat) * ca.sin(lon),
        ca.sin(lat),
    )
    r_site = ca.vertcat(
        (prime_vertical + alt) * up[0],
        (prime_vertical + alt) * up[1],
        (prime_vertical * (1.0 - e2) + alt) * up[2],
    )

    fn = ca.Function(
        'site_ecef',
        [lat, lon, alt], [r_site, up],
        ['lat', 'lon', 'alt'], ['r_site', 'up'],
    )
    return FunctionDescriptor(
        fn,
        description=(
            f'Geodetic lat/lon [rad], alt [km] -> ECEF position [km] and local vertical '
            f'(R_equator={R_equator} km, flattening={flattening})'
        ),
    )


# ---------------------------------------------------------------------------
# geometry.site_elevation
# ---------------------------------------------------------------------------

# asin has an infinite slope at +-1. The sine of the elevation is clamped this far inside, so
# a satellite exactly at the zenith gives a finite gradient (zero through the clamp) instead
# of NaN. The clamp moves the elevation by 1.4e-6 rad at the zenith and by nothing elsewhere.
_SIN_MARGIN = 1e-12


@register('geometry.site_elevation')
def make_site_elevation() -> FunctionDescriptor:
    """
    Factory for the elevation of a satellite above a site's local horizon.

    All three inputs are in one frame (the Earth-fixed frame in the astro
    pack: ``geometry.site_ecef`` gives the site and its vertical, and
    ``transform.eci_to_ecef`` brings the satellite there).

    Function interface
    ------------------
    Inputs
        r_sat  : (3,1)  -- satellite position [km]
        r_site : (3,1)  -- site position [km]
        up     : (3,1)  -- unit local vertical at the site
    Output
        elevation : (1,1)  -- elevation angle [rad] in [-pi/2, pi/2]; positive is
                              above the horizon

    Math
    ----
        rho       = r_sat - r_site
        elevation = arcsin(clamp(rho . up / ||rho||))

    ``||rho||`` is guarded with TINY inside the square root, so a satellite
    at the site itself gives zero instead of NaN.
    """
    r_sat = ca.SX.sym('r_sat', 3)
    r_site = ca.SX.sym('r_site', 3)
    up = ca.SX.sym('up', 3)

    rho = r_sat - r_site
    rho_norm = ca.sqrt(ca.fmax(ca.dot(rho, rho), TINY))
    sin_elevation = ca.dot(rho, up) / rho_norm
    elevation = ca.asin(ca.fmin(ca.fmax(sin_elevation, -1.0 + _SIN_MARGIN), 1.0 - _SIN_MARGIN))

    fn = ca.Function(
        'site_elevation',
        [r_sat, r_site, up], [elevation],
        ['r_sat', 'r_site', 'up'], ['elevation'],
    )
    return FunctionDescriptor(
        fn,
        description='Elevation angle [rad] of a satellite above a site, from the local vertical',
    )
