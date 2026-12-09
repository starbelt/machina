"""
The astro pack's time-aware pair: ``Epoch``, the root component that owns a
problem's ``t = 0``, and ``SiteCoverage``, the fraction of a window of time a
ground site sees the satellite.

The value oracle is independent of the component's own route: it propagates
classical elements on a uniform time grid by solving Kepler's equation,
builds the perifocal-to-ECI rotation from the angles, turns the Earth with
``util.gmst`` and takes the plain time average. The component samples true
longitude, takes each time in closed form and weights by ``r^2``; the two
agree only if the time of flight, the weights, the frame rotation and the
site geometry are all right.

``TestSolve`` runs the motivating problem (Washington DC, one day, 2400 nodes)
and pins what IPOPT finds from the documented start. The optimum is a local
one -- the objective has several, one per near-repeating ground track -- so
the pin is the basin of that start, not a claim about the global optimum.
"""

import math

import casadi as ca
import numpy as np
import pytest

from machina.astro import Epoch, SiteCoverage
from machina.astro import signals as astro_signals
from machina.astro.time import seconds_from_iso
from machina.compiler import Problem
from machina.library import registry
from machina.model import Builder, Component, Declaration, ModelError, Role, Scope
from machina.model import signals as model_signals
from machina.study import Evaluator

pytestmark = pytest.mark.requires_casadi

R_EARTH = 6378.137
MU = 398600.4418
FLATTENING = 1.0 / 298.257223563
EPOCH_ISO = "2026-12-08T00:00:00Z"
EPOCH_S = 849960000.0
SIDEREAL_DAY_S = 86164.0905

VARIABLES = ("p", "f", "g", "h", "k", "L0")
PARAMETERS = ("site_lat", "site_lon", "site_alt", "min_elevation", "sigmoid_k")


def quantities(component) -> dict:
    """The component's quantities by name."""
    return {q.name: q for q in component.declare().quantities}


def koe_to_mee(a, e, inc_deg, raan_deg, argp_deg, nu_deg) -> dict:
    """Classical elements to the six the component flies; ``L0`` is the true longitude."""
    inc, raan, argp, nu = (math.radians(x) for x in (inc_deg, raan_deg, argp_deg, nu_deg))
    return {"p": a * (1.0 - e * e), "f": e * math.cos(argp + raan), "g": e * math.sin(argp + raan),
            "h": math.tan(inc / 2.0) * math.cos(raan), "k": math.tan(inc / 2.0) * math.sin(raan),
            "L0": raan + argp + nu}


# A generic eccentric orbit: nothing on an axis, nothing at zero.
KOE = dict(a=7600.0, e=0.1, inc_deg=52.0, raan_deg=250.0, argp_deg=30.0, nu_deg=40.0)


def coverage(component, elements: dict, epoch: float = EPOCH_S, **parameters) -> float:
    """``coverage_total`` of ``component`` at ``elements``, wired with numbers."""
    builder = Builder([Epoch(EPOCH_ISO), Scope("sat", [component])]).declare()
    leaves = {"t0": ca.DM(float(epoch))}
    for quantity in component.declare().quantities:
        value = {**elements, **parameters}.get(quantity.name, quantity.default)
        leaves[f"sat/{quantity.name}"] = ca.DM(float(value))
    return float(builder.wire(leaves).values["sat/coverage_total"])


def uniform_time_coverage(koe: dict, n_revs: int, epoch: float, lat_deg: float, lon_deg: float,
                          mask_deg: float = 10.0, k: float = 20.0, n: int = 200001) -> float:
    """The same quantity by an independent route: Kepler in classical elements, uniform time."""
    a, e = koe["a"], koe["e"]
    inc, raan, argp, nu0 = (math.radians(koe[x]) for x in ("inc_deg", "raan_deg", "argp_deg",
                                                             "nu_deg"))
    mean_motion = math.sqrt(MU / a ** 3)
    t = np.linspace(0.0, n_revs * 2.0 * math.pi / mean_motion, n)
    ecc0 = 2.0 * math.atan2(math.sqrt(1.0 - e) * math.sin(nu0 / 2.0),
                            math.sqrt(1.0 + e) * math.cos(nu0 / 2.0))
    mean = ecc0 - e * math.sin(ecc0) + mean_motion * t
    ecc = mean.copy()
    for _ in range(15):
        ecc -= (ecc - e * np.sin(ecc) - mean) / (1.0 - e * np.cos(ecc))
    x_pf = a * (np.cos(ecc) - e)
    y_pf = a * math.sqrt(1.0 - e * e) * np.sin(ecc)
    p_hat = np.array([math.cos(raan) * math.cos(argp) - math.sin(raan) * math.sin(argp) * math.cos(inc),
                      math.sin(raan) * math.cos(argp) + math.cos(raan) * math.sin(argp) * math.cos(inc),
                      math.sin(argp) * math.sin(inc)])
    q_hat = np.array([-math.cos(raan) * math.sin(argp) - math.sin(raan) * math.cos(argp) * math.cos(inc),
                      -math.sin(raan) * math.sin(argp) + math.cos(raan) * math.cos(argp) * math.cos(inc),
                      math.cos(argp) * math.sin(inc)])
    r_eci = np.outer(x_pf, p_hat) + np.outer(y_pf, q_hat)

    gmst = registry.get("util.gmst")().function
    theta = np.array(gmst.map(n)(ca.DM(epoch + t).T)).flatten()
    r_ecef = np.column_stack([np.cos(theta) * r_eci[:, 0] + np.sin(theta) * r_eci[:, 1],
                              -np.sin(theta) * r_eci[:, 0] + np.cos(theta) * r_eci[:, 1],
                              r_eci[:, 2]])

    lat, lon = math.radians(lat_deg), math.radians(lon_deg)
    e2 = FLATTENING * (2.0 - FLATTENING)
    prime_vertical = R_EARTH / math.sqrt(1.0 - e2 * math.sin(lat) ** 2)
    up = np.array([math.cos(lat) * math.cos(lon), math.cos(lat) * math.sin(lon), math.sin(lat)])
    site = np.array([prime_vertical * up[0], prime_vertical * up[1],
                     prime_vertical * (1.0 - e2) * up[2]])
    rho = r_ecef - site
    elevation = np.arcsin(rho @ up / np.linalg.norm(rho, axis=1))
    score = 1.0 / (1.0 + np.exp(-k * (elevation - math.radians(mask_deg))))
    # Trapezoid in time: the end points carry half weight.
    return float((score[:-1] + score[1:]).sum() / (2.0 * (n - 1)))


def dc_problem(n_samples: int = 2400, n_revs: int = 15) -> Problem:
    """The motivating problem: DC, an ISS-like start at RAAN 240 deg, a 200 to 1600 km box."""
    sat = SiteCoverage(n_samples=n_samples, n_revs=n_revs, apogee_max_km=1600.0)
    tan_half_i, raan = math.tan(math.radians(51.6) / 2.0), math.radians(240.0)
    problem = Problem([Epoch(EPOCH_ISO), Scope("sat", [sat])], verbose=False)
    problem.compile(overrides={
        "sat/p": {"lb": R_EARTH + 200.0, "ub": R_EARTH + 1600.0},
        "sat/f": {"lb": -0.3, "ub": 0.3}, "sat/g": {"lb": -0.3, "ub": 0.3},
        "sat/h": {"x0": tan_half_i * math.cos(raan)}, "sat/k": {"x0": tan_half_i * math.sin(raan)},
    })
    problem.add_cost(-problem.expr("sat/coverage_total").symbol, name="neg_coverage")
    return problem.build()


class TestEpoch:
    """One root component owns t = 0 and puts it on the wire."""

    def test_holds_the_instant_in_both_forms(self):
        epoch = Epoch("2026-12-08T00:00:00.000Z")
        assert epoch.t0 == EPOCH_S == seconds_from_iso(EPOCH_ISO)
        assert epoch.iso == EPOCH_ISO
        assert epoch.name == "epoch"

    def test_declares_one_parameter_and_produces_epoch(self):
        declaration = Epoch(EPOCH_ISO).declare()
        (t0,) = declaration.quantities
        assert (t0.name, t0.unit, t0.role, t0.default) == ("t0", "s", Role.PARAMETER, EPOCH_S)
        assert t0.provenance == "A" and EPOCH_ISO in t0.source
        assert declaration.produces == ("epoch",)

    def test_the_signal_is_unique_seconds(self):
        signal = model_signals.DEFAULT.get("epoch")
        assert signal.unit == "s" and signal.aggregation is model_signals.Aggregation.UNIQUE
        assert astro_signals.SIGNALS == ("coverage_total", "epoch")

    def test_the_wire_carries_t0(self):
        builder = Builder([Epoch(EPOCH_ISO)]).declare()
        assert float(builder.wire({"t0": ca.DM(EPOCH_S)}).values["epoch"]) == EPOCH_S

    def test_refuses_a_bad_instant_at_construction(self):
        with pytest.raises(ValueError, match="YYYY-MM-DDTHH:MM:SSZ"):
            Epoch("2026-12-08 00:00")


class Clock(Component):
    """A second producer of ``epoch``, for the refusals."""

    def declare(self):
        return Declaration(produces=("epoch",))

    def build(self, helpers):
        return {"g": ca.Function("clock_g", [], [ca.DM(5.0)], [], ["epoch"])}


class TestOneEpochAtTheRoot:
    """UNIQUE is checked per scoped path; the components close the gap themselves."""

    def test_site_coverage_without_an_epoch_is_refused(self):
        with pytest.raises(ModelError, match="epoch"):
            Builder([Scope("sat", [SiteCoverage(n_samples=8, n_revs=1)])]).declare()

    def test_an_epoch_inside_a_scope_is_refused(self):
        with pytest.raises(ModelError, match="outside every Scope"):
            Builder([Scope("sat", [Epoch(EPOCH_ISO), SiteCoverage(n_samples=8, n_revs=1)])]).declare()

    def test_two_root_epochs_are_refused(self):
        with pytest.raises(ModelError, match="declared UNIQUE"):
            Builder([Epoch(EPOCH_ISO), Epoch(EPOCH_ISO, "second")]).declare()

    def test_another_producer_beside_the_root_epoch_is_refused(self):
        with pytest.raises(ModelError, match=r"also produced at \['sat/epoch'\]"):
            Builder([Epoch(EPOCH_ISO),
                     Scope("sat", [Clock(), SiteCoverage(n_samples=8, n_revs=1)])]).declare()

    def test_a_scoped_clock_without_a_root_epoch_is_refused(self):
        with pytest.raises(ModelError, match="resolves to 'sat/epoch'"):
            Builder([Scope("sat", [Clock(), SiteCoverage(n_samples=8, n_revs=1)])]).declare()

    def test_two_satellites_read_the_same_epoch(self):
        builder = Builder([Epoch(EPOCH_ISO),
                           Scope("a", [SiteCoverage(n_samples=8, n_revs=1)]),
                           Scope("b", [SiteCoverage(n_samples=8, n_revs=1)])]).declare()
        assert builder.resolved("a/site_coverage")["epoch"] == "epoch"
        assert builder.resolved("b/site_coverage")["epoch"] == "epoch"


class TestDeclaration:
    """Six elements to fly, five parameters to hold, one signal in, one out."""

    def test_quantities_in_layout_order(self):
        declared = SiteCoverage().declare().quantities
        assert tuple(q.name for q in declared) == VARIABLES + PARAMETERS

    def test_roles(self):
        q = quantities(SiteCoverage())
        assert all(q[name].role is Role.FLEXIBLE and q[name].default_role is Role.VARIABLE
                   for name in VARIABLES)
        assert all(q[name].role is Role.PARAMETER for name in PARAMETERS)

    def test_reads_epoch_and_produces_coverage(self):
        declaration = SiteCoverage().declare()
        assert declaration.algebraic == (("epoch", "epoch"),)
        assert declaration.produces == ("coverage_total",)
        assert tuple(c.name for c in declaration.constraints) == ("perigee_altitude",
                                                                   "apogee_altitude")

    def test_scales_are_the_single_sat_recipe(self):
        sat = SiteCoverage()
        assert quantities(sat)["p"].scale == R_EARTH
        assert all(c.scale == R_EARTH ** 2 for c in sat.declare().constraints)

    def test_the_eccentricity_box_keeps_the_orbit_closed(self):
        q = quantities(SiteCoverage())
        assert q["f"].ub ** 2 + q["g"].ub ** 2 < 1.0
        assert (q["f"].lb, q["g"].lb) == (-q["f"].ub, -q["g"].ub)

    def test_site_is_converted_to_radians_once(self):
        q = quantities(SiteCoverage(site_lat_deg=38.9, site_lon_deg=-77.0, site_alt_km=0.1))
        np.testing.assert_allclose([q["site_lat"].default, q["site_lon"].default],
                                   np.radians([38.9, -77.0]), rtol=1e-15)
        assert q["site_alt"].default == 0.1 and q["site_alt"].unit == "km"

    def test_every_quantity_is_documented_and_sourced(self):
        for quantity in SiteCoverage().declare().quantities:
            assert quantity.doc and quantity.provenance == "A" and quantity.source

    def test_sample_offsets_span_the_revolutions(self):
        offsets = SiteCoverage(n_samples=8, n_revs=2).sample_offsets()
        np.testing.assert_allclose(offsets, 4.0 * math.pi * np.arange(8) / 8.0, rtol=1e-15)

    @pytest.mark.parametrize("bad", [{"n_samples": 0}, {"n_revs": 0}])
    def test_refuses_an_empty_quadrature(self, bad):
        with pytest.raises(ModelError, match="at least 1"):
            SiteCoverage(**bad)

    def test_a_latitude_in_degrees_is_refused(self):
        problem = Problem([Epoch(EPOCH_ISO), Scope("sat", [SiteCoverage(n_samples=8, n_revs=1)])],
                          verbose=False)
        with pytest.raises(ValueError, match="sat/site_lat.*outside its bounds"):
            problem.compile(values={"sat/site_lat": 38.9})


class TestCoverageValue:
    """The quadrature against an independent uniform-time integration, and its invariances."""

    def test_matches_a_uniform_time_integration(self):
        elements = koe_to_mee(**KOE)
        sat = SiteCoverage(n_samples=4000, n_revs=2, site_lat_deg=38.9, site_lon_deg=-77.0)
        reference = uniform_time_coverage(KOE, 2, EPOCH_S, 38.9, -77.0)
        assert reference > 0.02          # the site does see this orbit: the test is not vacuous
        np.testing.assert_allclose(coverage(sat, elements), reference, atol=2e-5)

    def test_matches_at_another_site_and_epoch(self):
        elements = koe_to_mee(**KOE)
        sat = SiteCoverage(n_samples=4000, n_revs=2, site_lat_deg=-33.9, site_lon_deg=151.2)
        epoch = EPOCH_S + 14.0 * 3600.0
        reference = uniform_time_coverage(KOE, 2, epoch, -33.9, 151.2)
        assert reference > 0.02
        np.testing.assert_allclose(coverage(sat, elements, epoch=epoch), reference, atol=2e-5)

    def test_the_earth_turns(self):
        """Six hours later the same orbit passes over other ground."""
        elements = koe_to_mee(**KOE)
        sat = SiteCoverage(n_samples=600, n_revs=2)
        now, later = coverage(sat, elements), coverage(sat, elements, epoch=EPOCH_S + 21600.0)
        assert abs(now - later) > 1e-3

    def test_one_sidereal_day_later_is_the_same_geometry(self):
        elements = koe_to_mee(**KOE)
        sat = SiteCoverage(n_samples=600, n_revs=2)
        np.testing.assert_allclose(coverage(sat, elements, epoch=EPOCH_S + SIDEREAL_DAY_S),
                                   coverage(sat, elements), atol=1e-7)

    def test_turning_the_orbit_with_the_earth_changes_nothing(self):
        """Shift the epoch and rotate the orbit about z by the Earth's turn: same passes."""
        gmst = registry.get("util.gmst")().function
        shift = 4000.0
        turn = float(gmst(EPOCH_S + shift)) - float(gmst(EPOCH_S))
        turned = koe_to_mee(**{**KOE, "raan_deg": KOE["raan_deg"] + math.degrees(turn)})
        sat = SiteCoverage(n_samples=600, n_revs=2)
        np.testing.assert_allclose(coverage(sat, turned, epoch=EPOCH_S + shift),
                                   coverage(sat, koe_to_mee(**KOE)), atol=1e-12)

    def test_a_mask_at_minus_90_deg_sees_everything(self):
        sat = SiteCoverage(n_samples=200, n_revs=1)
        value = coverage(sat, koe_to_mee(**KOE), min_elevation=-math.pi / 2.0, sigmoid_k=400.0)
        np.testing.assert_allclose(value, 1.0, atol=1e-9)

    def test_the_gradient_matches_finite_differences(self):
        sat = SiteCoverage(n_samples=400, n_revs=2)
        fn = sat.build({})["g"]
        elements = koe_to_mee(**KOE)
        defaults = {q.name: q.default for q in sat.declare().quantities}
        names = [fn.name_in(i) for i in range(fn.n_in())]
        point = {**defaults, **elements, "epoch": EPOCH_S}

        def value(**changed):
            return float(fn(*[ca.DM(float({**point, **changed}[name])) for name in names]))

        args = fn.mx_in()
        jacobian = ca.Function("coverage_gradient", args,
                               [ca.jacobian(fn(*args), ca.vertcat(*args[:6]))])
        exact = np.array(jacobian(*[ca.DM(float(point[name])) for name in names])).flatten()
        assert names[:6] == list(VARIABLES)
        for index, name in enumerate(VARIABLES):
            step = 1e-6 * max(1.0, abs(point[name]))
            numeric = (value(**{name: point[name] + step})
                       - value(**{name: point[name] - step})) / (2.0 * step)
            np.testing.assert_allclose(exact[index], numeric, rtol=1e-5, atol=1e-10,
                                       err_msg=f"d coverage / d {name}")

    def test_value_and_gradient_are_finite_on_a_circular_orbit(self):
        sat = SiteCoverage(n_samples=200, n_revs=1)
        fn = sat.build({})["g"]
        defaults = {q.name: q.default for q in sat.declare().quantities}
        point = {**defaults, "f": 0.0, "g": 0.0, "epoch": EPOCH_S}
        args = fn.mx_in()
        jacobian = ca.Function("coverage_gradient", args,
                               [fn(*args), ca.jacobian(fn(*args), ca.vertcat(*args[:6]))])
        value, gradient = jacobian(*[ca.DM(float(point[fn.name_in(i)])) for i in range(fn.n_in())])
        assert 0.0 <= float(value) <= 1.0
        assert np.all(np.isfinite(np.array(gradient)))


class TestSampleTable:
    """What the quadrature saw, node by node, from the same node Function."""

    def test_the_weighted_scores_sum_to_coverage_total(self):
        elements = koe_to_mee(**KOE)
        sat = SiteCoverage(n_samples=600, n_revs=2)
        table = sat.sample_table(epoch=EPOCH_S, **elements)
        assert all(table[key].shape == (600,) for key in ("t", "elevation", "score", "weight"))
        np.testing.assert_allclose(table["weight"].sum(), 1.0, rtol=1e-13)
        np.testing.assert_allclose(table["weight"] @ table["score"], coverage(sat, elements),
                                   rtol=1e-12)

    def test_times_start_at_the_epoch_and_end_before_the_last_turn_closes(self):
        elements = koe_to_mee(**KOE)
        table = SiteCoverage(n_samples=600, n_revs=2).sample_table(epoch=EPOCH_S, **elements)
        period = 2.0 * math.pi * math.sqrt(KOE["a"] ** 3 / MU)
        assert table["t"][0] == 0.0
        assert np.all(np.diff(table["t"]) > 0.0)
        assert 2.0 * period * (1.0 - 2.0 / 600.0) < table["t"][-1] < 2.0 * period

    def test_weights_are_the_time_each_node_stands_for(self):
        elements = koe_to_mee(**KOE)
        table = SiteCoverage(n_samples=4000, n_revs=1).sample_table(epoch=EPOCH_S, **elements)
        period = 2.0 * math.pi * math.sqrt(KOE["a"] ** 3 / MU)
        np.testing.assert_allclose(table["weight"], np.gradient(table["t"]) / period, rtol=2e-3)
        assert table["weight"].max() / table["weight"].min() > 1.3     # e = 0.1: not uniform

    def test_parameters_default_to_the_declared_site(self):
        elements = koe_to_mee(**KOE)
        sat = SiteCoverage(n_samples=200, n_revs=1, site_lat_deg=10.0, site_lon_deg=20.0)
        explicit = sat.sample_table(epoch=EPOCH_S, site_lat=math.radians(10.0),
                                    site_lon=math.radians(20.0), **elements)
        np.testing.assert_array_equal(sat.sample_table(epoch=EPOCH_S, **elements)["elevation"],
                                      explicit["elevation"])


class TestSolve:
    """The DC problem through ``Problem``: what IPOPT finds from the documented start."""

    def test_the_documented_start_and_its_local_optimum(self):
        problem = dc_problem()
        start = Evaluator.from_problem(problem)()
        np.testing.assert_allclose(float(np.ravel(start["sat/coverage_total"])[0]), 0.022734,
                                   atol=2e-6)

        result = problem.solve()
        assert result.success and result.iterations < 100
        np.testing.assert_allclose(-result.f_opt, 0.088855, atol=1e-5)

        values = problem.evaluate(result)
        x = {name: float(np.ravel(values[f"sat/{name}"])[0]) for name in VARIABLES}
        e = math.hypot(x["f"], x["g"])
        sma = x["p"] / (1.0 - e * e)
        np.testing.assert_allclose(sma * (1.0 + e) - R_EARTH, 1600.0, atol=1e-3)   # on the cap
        np.testing.assert_allclose(sma * (1.0 - e) - R_EARTH, 911.9, atol=1.0)
        np.testing.assert_allclose(math.degrees(2.0 * math.atan(math.hypot(x["h"], x["k"]))),
                                   56.38, atol=0.05)
        assert bool(result.constraint("sat/apogee_altitude").active[0])
        assert float(np.ravel(values["epoch"])[0]) == EPOCH_S

        # The epoch is a parameter, and with RAAN and the phase free it is worth nothing.
        assert abs(float(np.ravel(result.sensitivity("t0"))[0])) < 1e-10

        # The node count is a numerical setting: four times the nodes score the design the same.
        fine = SiteCoverage(n_samples=9600, n_revs=15, apogee_max_km=1600.0)
        table = fine.sample_table(epoch=EPOCH_S, **x)
        np.testing.assert_allclose(table["weight"] @ table["score"], -result.f_opt, atol=1e-5)

    def test_layout(self):
        problem = dc_problem(n_samples=24, n_revs=1)
        assert [v.name for v in problem.backend.variables()] == [f"sat/{n}" for n in VARIABLES]
        assert [p.name for p in problem.backend.parameters()] == \
            ["t0"] + [f"sat/{n}" for n in PARAMETERS]
