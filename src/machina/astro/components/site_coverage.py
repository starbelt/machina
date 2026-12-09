"""
Coverage of one ground site over a window of time, in modified equinoctial
elements: the time-aware successor of ``SingleSatCoverage``.

``coverage_total`` is the fraction of the window the site sees the satellite
above an elevation mask,

    coverage_total = (1/H) * integral over [0, H] of c(elevation(t)) dt,

with ``c`` the smooth indicator ``cost.smooth_coverage`` and ``H`` the time of
``n_revs`` revolutions after the problem's epoch. The Earth turns under the
orbit: the site is fixed in the Earth-fixed frame on the reference ellipsoid,
and the satellite is brought there with the sidereal angle at
``epoch + t``. The epoch is the signal ``epoch``, read from the root
:class:`~machina.astro.Epoch`; this component has no clock of its own.

**The integral is evaluated at nodes.** It has no closed form, so it is a
quadrature: ``n_samples`` nodes, uniform in true longitude across the
``n_revs`` revolutions, each weighted by the time it stands for. Because
``dt/dL = r^2 / sqrt(mu p)``, the weight is ``r^2`` and the constant cancels:

    coverage_total = sum_j r_j^2 c_j / sum_j r_j^2.

The time of each node is a closed form of the elements
(``transform.mee_time_of_flight``), so there is no Kepler root-find in the
NLP. The node count is a numerical setting, not part of the question: with
160 nodes per revolution (the default, 2400 over 15) the optimum of the DC
problem is the same to six digits as with 320 and 640, and 16 per revolution
aliases to a different optimum.

**Rule 5, as read here.** The physics of one node is an SX ``ca.Function``
composed from the registered factories. ``g`` maps it over the nodes
(``Function.map``) and sums the result, which makes ``g`` itself an MX
Function wrapping an SX one. Expanding 2400 copies into one SX graph gives
the same numbers and takes 18 s to build against 0.1 s.

Like its predecessor the component produces no derived elements and declares
no costs (Decision Log #33, #20): the problem adds ``-coverage_total``.
Distances are kilometres, ``mu`` and the ellipsoid are factory parameters.
"""

import math

import casadi as ca
import numpy as np

from machina.astro import access
from machina.astro.coverage import make_smooth_coverage
from machina.astro.geometry import make_site_ecef, make_site_elevation
from machina.astro.time import make_eci_to_ecef
from machina.astro.transforms import make_mee_time_of_flight, make_mee_to_eci
from machina.model import Component, Constraint, Declaration, ModelError, Quantity, Role

__all__ = ["SiteCoverage"]

_ELEMENTS = ("p", "f", "g", "h", "k", "L0")
_SITE = ("site_lat", "site_lon", "site_alt")
_MASK = ("min_elevation", "sigmoid_k")


class SiteCoverage(Component):
    """Six MEE elements, five parameters, one coverage number, two altitude rows.

    Parameters
    ----------
    name:
        Instance suffix. ``None`` gives the component its default name,
        ``site_coverage``.
    site_lat_deg, site_lon_deg, site_alt_km:
        The ground site: geodetic latitude, east longitude and height above
        the ellipsoid. Converted once, here; the quantities are in radians.
    site_name:
        What a view calls the site. Display only; ``None`` labels it by its
        coordinates.
    n_samples, n_revs:
        Quadrature nodes and the revolutions they span from the epoch. Both
        are structure: changing either rebuilds the component.
    min_elevation_deg, sigmoid_k:
        The coverage mask: elevation at which the smooth indicator reads 0.5,
        and the steepness of the transition in ``1/rad``.
    perigee_min_km, apogee_max_km:
        Altitude box, as altitudes above ``R_earth``.
    mu, R_earth, flattening:
        Earth gravitational parameter ``[km^3/s^2]``, equatorial radius
        ``[km]`` and flattening of the reference ellipsoid (WGS-84 by
        default). Baked into the factories at construction.
    """

    def __init__(self, name: str = None, *, site_lat_deg: float = 38.9,
                 site_lon_deg: float = -77.0, site_alt_km: float = 0.0,
                 site_name: str = None, n_samples: int = 2400, n_revs: int = 15,
                 min_elevation_deg: float = 10.0, sigmoid_k: float = 20.0,
                 perigee_min_km: float = 200.0, apogee_max_km: float = 40000.0,
                 mu: float = 398600.4418, R_earth: float = 6378.137,
                 flattening: float = 1.0 / 298.257223563):
        super().__init__(name)
        self.site_lat_deg = float(site_lat_deg)
        self.site_lon_deg = float(site_lon_deg)
        self.site_alt_km = float(site_alt_km)
        self.site_name = None if site_name is None else str(site_name)
        self.n_samples = int(n_samples)
        self.n_revs = int(n_revs)
        self.min_elevation_deg = float(min_elevation_deg)
        self.sigmoid_k = float(sigmoid_k)
        self.perigee_min_km = float(perigee_min_km)
        self.apogee_max_km = float(apogee_max_km)
        self.mu = float(mu)
        self.R_earth = float(R_earth)
        self.flattening = float(flattening)
        if self.n_samples < 1 or self.n_revs < 1:
            raise ModelError(
                f"{self.name}: n_samples = {n_samples} and n_revs = {n_revs} must both be at "
                f"least 1 (the defaults are 2400 nodes over 15 revolutions)."
            )

    # --- derived numbers, all of them plain Python ------------------------------------------

    @property
    def R_min(self) -> float:
        """Smallest admissible perigee radius ``[km]``."""
        return self.R_earth + self.perigee_min_km

    @property
    def R_max(self) -> float:
        """Largest admissible apogee radius ``[km]``."""
        return self.R_earth + self.apogee_max_km

    @property
    def p_scale(self) -> float:
        """Nominal magnitude of ``p``: a radius, so of the order of ``R_earth``."""
        return self.R_earth

    @property
    def altitude_scale(self) -> float:
        """Nominal magnitude of the squared altitude rows, ``p_scale ** 2``."""
        return self.p_scale ** 2

    def sample_offsets(self) -> np.ndarray:
        """The ``(N,)`` true-longitude offsets of the nodes past ``L0``, across ``n_revs`` turns."""
        n = self.n_samples
        return 2.0 * math.pi * self.n_revs * np.arange(n) / n

    # --- declare ----------------------------------------------------------------------------

    def declare(self) -> Declaration:
        half_pi = math.pi / 2.0
        return Declaration(
            # Order is SingleSatCoverage's, with L0 after the five it shares.
            quantities=(
                Quantity(
                    "p", unit="km", doc="Semi-latus rectum",
                    role=Role.FLEXIBLE, default_role=Role.VARIABLE,
                    default=self.R_earth + 500.0,
                    lb=100.0, ub=self.R_earth + self.apogee_max_km,
                    scale=self.p_scale,
                    provenance="A", source="ISS-like starting orbit; MEE Numerics Rules 3-4"),
                Quantity(
                    "f", unit="1",
                    doc="MEE eccentricity vector x-component, e cos(omega + RAAN). The bounds "
                        "[-0.7, 0.7] on f and g keep f^2 + g^2 < 1 at every iterate, which the "
                        "time of flight needs (a closed orbit); the altitude rows bound the "
                        "eccentricity further",
                    role=Role.FLEXIBLE, default_role=Role.VARIABLE,
                    default=0.01, lb=-0.7, ub=0.7,
                    provenance="A",
                    source="non-zero f avoids the circular-orbit singularity (Rule 3)"),
                Quantity(
                    "g", unit="1",
                    doc="MEE eccentricity vector y-component, e sin(omega + RAAN). Bounded "
                        "with f so that f^2 + g^2 < 1",
                    role=Role.FLEXIBLE, default_role=Role.VARIABLE,
                    default=0.0, lb=-0.7, ub=0.7,
                    provenance="A",
                    source="g = 0 at the start; f carries the non-zero eccentricity (Rule 3)"),
                Quantity(
                    "h", unit="1",
                    doc="MEE inclination vector x-component, tan(i/2) cos(RAAN). The bounds "
                        "[-1.5, 1.5] on h and k cover inclinations up to 112.6 deg at any RAAN "
                        "(129.5 deg at the box corners); do not extend them past +-2, where "
                        "the Hessian goes ill-conditioned",
                    role=Role.FLEXIBLE, default_role=Role.VARIABLE,
                    default=math.tan(math.radians(51.6) / 2.0), lb=-1.5, ub=1.5,
                    provenance="A", source="i = 51.6 deg, RAAN = 0; bounds per Rule 5"),
                Quantity(
                    "k", unit="1",
                    doc="MEE inclination vector y-component, tan(i/2) sin(RAAN). The bounds "
                        "[-1.5, 1.5] on h and k cover inclinations up to 112.6 deg at any RAAN "
                        "(129.5 deg at the box corners)",
                    role=Role.FLEXIBLE, default_role=Role.VARIABLE,
                    default=0.0, lb=-1.5, ub=1.5,
                    provenance="A", source="i = 51.6 deg, RAAN = 0; bounds per Rule 5"),
                Quantity(
                    "L0", unit="rad",
                    doc="True longitude at the epoch: where on the orbit the satellite is at "
                        "t = 0. An angle, so the box spans three turns and the optimum is "
                        "interior",
                    role=Role.FLEXIBLE, default_role=Role.VARIABLE,
                    default=0.0, lb=-2.0 * math.pi, ub=4.0 * math.pi,
                    provenance="A", source="phase at the epoch, free"),
                Quantity(
                    "site_lat", unit="rad", role=Role.PARAMETER,
                    doc=f"Geodetic latitude of the site ({self.site_lat_deg:.2f} deg)",
                    default=math.radians(self.site_lat_deg), lb=-half_pi, ub=half_pi,
                    provenance="A", source="a chosen site, on the reference ellipsoid"),
                Quantity(
                    "site_lon", unit="rad", role=Role.PARAMETER,
                    doc=f"Longitude of the site, east positive ({self.site_lon_deg:.2f} deg)",
                    default=math.radians(self.site_lon_deg),
                    lb=-2.0 * math.pi, ub=2.0 * math.pi,
                    provenance="A", source="a chosen site, on the reference ellipsoid"),
                Quantity(
                    "site_alt", unit="km", role=Role.PARAMETER,
                    doc="Height of the site above the reference ellipsoid",
                    default=self.site_alt_km,
                    provenance="A", source="a chosen site; zero puts it on the ellipsoid"),
                Quantity(
                    "min_elevation", unit="rad", role=Role.PARAMETER,
                    doc=f"Elevation at which the coverage indicator reads 0.5 "
                        f"({self.min_elevation_deg:.1f} deg)",
                    default=math.radians(self.min_elevation_deg), lb=-half_pi, ub=half_pi,
                    provenance="A", source="elevation mask"),
                Quantity(
                    "sigmoid_k", unit="1/rad", role=Role.PARAMETER,
                    doc="Steepness of the smooth coverage indicator; larger is a sharper "
                        "transition about min_elevation",
                    default=self.sigmoid_k, lb=0.0,
                    provenance="A", source="April tuning of the smooth coverage indicator"),
            ),
            algebraic=("epoch",),
            produces=("coverage_total",),
            # Squared altitude forms, per MEE Numerics Rules 1-2 (see SingleSatCoverage).
            constraints=(
                Constraint(
                    "perigee_altitude", lb=0.0, scale=self.altitude_scale,
                    doc=f"Perigee radius >= R_earth + {self.perigee_min_km:g} km, written "
                        f"(p - R_min)^2 - R_min^2 (f^2 + g^2) >= 0"),
                Constraint(
                    "apogee_altitude", lb=0.0, scale=self.altitude_scale,
                    doc=f"Apogee radius <= R_earth + {self.apogee_max_km:g} km, written "
                        f"(R_max - p)^2 - R_max^2 (f^2 + g^2) >= 0"),
            ),
        )

    def check_wiring(self, path: str, resolved: dict, producers: dict) -> None:
        """Refuse an ``epoch`` that is not the root one.

        A bare ``epoch`` resolves in this component's scope first, so a
        producer of ``<scope>/epoch`` would give this satellite a clock of
        its own.
        """
        if resolved["epoch"] != "epoch":
            raise ModelError(
                f"{path}: 'epoch' resolves to {resolved['epoch']!r}, produced by "
                f"{list(producers.get(resolved['epoch'], ()))}. Time-aware components read the "
                f"one epoch at the root: remove that producer and place machina.astro.Epoch at "
                f"the top level of the component list."
            )

    # --- build ------------------------------------------------------------------------------

    def _sample(self, outputs: tuple) -> ca.Function:
        """One quadrature node as an SX Function; ``outputs`` picks from its results.

        Inputs: ``elements`` (p f g h k L0), ``offset`` (true longitude past
        L0), ``epoch``, ``r_site``, ``up``, ``min_elevation``, ``sigmoid_k``.
        Results: ``elapsed`` [s since the epoch], ``elevation`` [rad],
        ``score`` (the smooth indicator), ``weight`` (r^2, proportional to the
        time the node stands for) and ``weighted_score``.
        """
        mee_to_eci = make_mee_to_eci(mu=self.mu)
        time_of_flight = make_mee_time_of_flight(mu=self.mu)
        eci_to_ecef = make_eci_to_ecef()
        site_elevation = make_site_elevation()
        smooth_coverage = make_smooth_coverage()

        elements = ca.SX.sym("elements", 6)
        offset = ca.SX.sym("offset")
        epoch = ca.SX.sym("epoch")
        r_site = ca.SX.sym("r_site", 3)
        up = ca.SX.sym("up", 3)
        min_elevation = ca.SX.sym("min_elevation")
        sigmoid_k = ca.SX.sym("sigmoid_k")

        # Composed at SX level through .function(...), not the validating __call__.
        p, f, g = elements[0], elements[1], elements[2]
        longitude = elements[5] + offset
        elapsed = time_of_flight.function(elements, longitude)
        r_eci = mee_to_eci.function(ca.vertcat(elements[0:5], longitude))[0]
        r_ecef = eci_to_ecef.function(r_eci, epoch + elapsed)
        elevation = site_elevation.function(r_ecef, r_site, up)
        score = smooth_coverage.function(elevation, min_elevation, sigmoid_k)
        weight = (p / (1.0 + f * ca.cos(longitude) + g * ca.sin(longitude))) ** 2

        results = {"elapsed": elapsed, "elevation": elevation, "score": score,
                   "weight": weight, "weighted_score": weight * score}
        return ca.Function(
            f"{self.name}_sample",
            [elements, offset, epoch, r_site, up, min_elevation, sigmoid_k],
            [results[name] for name in outputs],
            ["elements", "offset", "epoch", "r_site", "up", "min_elevation", "sigmoid_k"],
            list(outputs),
        )

    def _mapped(self, outputs: tuple, symbols: dict) -> list:
        """The node Function mapped over every node, called on ``symbols`` (MX or DM)."""
        n = self.n_samples
        site_ecef = make_site_ecef(R_equator=self.R_earth, flattening=self.flattening)
        r_site, up = site_ecef.function(*(symbols[name] for name in _SITE))
        elements = ca.vertcat(*(symbols[name] for name in _ELEMENTS))

        def across(value):
            return ca.repmat(value, 1, n)

        result = self._sample(outputs).map(n)(
            across(elements), ca.DM(self.sample_offsets()).T, across(symbols["epoch"]),
            across(r_site), across(up),
            across(symbols["min_elevation"]), across(symbols["sigmoid_k"]))
        return result if isinstance(result, (list, tuple)) else [result]

    def build(self, helpers: dict) -> dict:
        names = _ELEMENTS + ("epoch",) + _SITE + _MASK
        symbols = {name: ca.MX.sym(name) for name in names}
        weighted, weight = self._mapped(("weighted_score", "weight"), symbols)
        coverage = ca.Function(
            f"{self.name}_g",
            [symbols[name] for name in names],
            [ca.sum2(weighted) / ca.sum2(weight)],
            list(names),
            ["coverage_total"],
        )

        p = ca.SX.sym("p")
        f = ca.SX.sym("f")
        g = ca.SX.sym("g")
        e_squared = f ** 2 + g ** 2
        altitudes = ca.Function(
            f"{self.name}_h",
            [p, f, g],
            [(p - self.R_min) ** 2 - self.R_min ** 2 * e_squared,
             (self.R_max - p) ** 2 - self.R_max ** 2 * e_squared],
            ["p", "f", "g"],
            ["perigee_altitude", "apogee_altitude"],
        )

        return {"g": coverage, "h": altitudes}

    # --- what the quadrature saw, for display -----------------------------------------------

    def sample_table(self, *, p, f, g, h, k, L0, epoch, site_lat=None, site_lon=None,
                     site_alt=None, min_elevation=None, sigmoid_k=None) -> dict:
        """The quadrature nodes of one design, as numpy arrays of length ``n_samples``.

        ``t`` [s since the epoch], ``elevation`` [rad], ``score`` (the smooth
        indicator) and ``weight`` (normalized to sum to one), from the same
        node Function ``build()`` maps, so ``sum(weight * score)`` is
        ``coverage_total``. Parameters left out take the declared defaults.
        Display only: nothing here goes back on the wire.
        """
        defaults = {q.name: q.default for q in self.declare().quantities}
        given = {"p": p, "f": f, "g": g, "h": h, "k": k, "L0": L0, "epoch": epoch,
                 "site_lat": site_lat, "site_lon": site_lon, "site_alt": site_alt,
                 "min_elevation": min_elevation, "sigmoid_k": sigmoid_k}
        values = {}
        for name, value in given.items():
            value = defaults[name] if value is None else value
            values[name] = ca.DM(float(np.asarray(value, dtype=float).reshape(-1)[0]))
        elapsed, elevation, score, weight = (
            np.asarray(ca.DM(column)).reshape(-1)
            for column in self._mapped(("elapsed", "elevation", "score", "weight"), values))
        return {"t": elapsed, "elevation": elevation, "score": score,
                "weight": weight / weight.sum()}

    #: Step of the display time grid in :meth:`viz_scene` [s]. A LEO pass lasts minutes.
    display_step_s = 30.0

    def viz_scene(self, path: str, values: dict) -> dict:
        """What ``machina.viz.viewer`` draws for one design: the orbit, the site, the passes.

        ``values`` is every quantity and signal of the design by instance
        path (``Problem.evaluate``). Everything returned is display-only and
        in display units: the satellite's Earth-fixed track on a uniform time
        grid across the window the objective integrates, the site and its
        mask, elevation, azimuth and range over time with the visit windows
        (:mod:`machina.astro.access`), the quadrature nodes with their scores
        (:meth:`sample_table`), and the derived elements.
        """
        scope = path.rpartition("/")[0]

        def read(name):
            key = f"{scope}/{name}" if scope else name
            return float(np.asarray(values[key], dtype=float).reshape(-1)[0])

        elements = {name: read(name) for name in _ELEMENTS}
        site = {name: read(name) for name in _SITE}
        mask = read("min_elevation")
        epoch = float(np.asarray(values["epoch"], dtype=float).reshape(-1)[0])

        orbit_period = access.period(elements["p"], elements["f"], elements["g"], mu=self.mu)
        window = self.n_revs * orbit_period
        t = np.linspace(0.0, window, int(math.ceil(window / self.display_step_s)) + 1)
        track = access.ephemeris([elements[name] for name in _ELEMENTS], t, epoch=epoch,
                                 mu=self.mu)
        look = access.look_angles(track["r_ecef"], lat=site["site_lat"], lon=site["site_lon"],
                                  alt=site["site_alt"], R_equator=self.R_earth,
                                  flattening=self.flattening)
        windows = access.visit_windows(t, look["elevation"], mask)
        table = self.sample_table(epoch=epoch, min_elevation=mask, sigmoid_k=read("sigmoid_k"),
                                  **elements, **site)

        ecc = math.hypot(elements["f"], elements["g"])
        sma = elements["p"] / (1.0 - ecc ** 2)
        lat_deg, lon_deg = math.degrees(site["site_lat"]), math.degrees(site["site_lon"])
        site_label = self.site_name or (
            f"Site {abs(lat_deg):.2f} {'N' if lat_deg >= 0 else 'S'}, "
            f"{abs(lon_deg):.2f} {'E' if lon_deg >= 0 else 'W'}")
        body_id, site_id = path, f"{path}:site"
        return {
            "window_s": window,
            "bodies": [{
                "id": body_id, "label": scope or self.name, "kind": "satellite",
                "t_s": t, "ecef_km": track["r_ecef"], "period_s": orbit_period,
                "elements": {
                    "sma_km": sma, "ecc": ecc,
                    "inc_deg": math.degrees(2.0 * math.atan(math.hypot(elements["h"],
                                                                        elements["k"]))),
                    "raan_deg": math.degrees(math.atan2(elements["k"], elements["h"])) % 360.0,
                    "perigee_alt_km": sma * (1.0 - ecc) - self.R_earth,
                    "apogee_alt_km": sma * (1.0 + ecc) - self.R_earth,
                    "period_s": orbit_period,
                },
            }],
            "sites": [{
                "id": site_id, "label": site_label, "lat_deg": lat_deg, "lon_deg": lon_deg,
                "alt_km": site["site_alt"], "mask_deg": math.degrees(mask),
            }],
            "access": [{
                "body": body_id, "site": site_id, "mask_deg": math.degrees(mask),
                "t_s": t, "elevation_deg": np.degrees(look["elevation"]),
                "azimuth_deg": np.degrees(look["azimuth"]), "range_km": look["range"],
                "windows": [{
                    "rise_s": w["rise"], "set_s": w["set"], "duration_s": w["duration"],
                    "peak_s": w["peak"], "peak_elevation_deg": math.degrees(w["peak_elevation"]),
                    "open_start": w["open_start"], "open_end": w["open_end"],
                } for w in windows],
                "summary": {key if key in ("passes", "fraction") else f"{key}_s": value
                            for key, value in access.summarize(windows, 0.0, window).items()},
            }],
            "samples": [{
                "body": body_id, "site": site_id, "label": "quadrature nodes of coverage_total",
                "t_s": table["t"], "elevation_deg": np.degrees(table["elevation"]),
                "score": table["score"], "weight": table["weight"],
            }],
        }
