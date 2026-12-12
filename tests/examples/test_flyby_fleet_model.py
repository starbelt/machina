"""Tests of the flyby fleet MILP against enumeration and Gurobi."""

import csv

import numpy as np
import pytest

pytest.importorskip("casadi")

from flyby_fleet.catalog import Catalog, ever_best, load
from flyby_fleet.enumeration import enumerate_designs
from flyby_fleet.inputs import HERE, load_fire_timing, load_operating_points, load_params
from flyby_fleet.model import CLIENTS, FleetModel
from flyby_fleet.reception import Formation, antenna_mass, scans_per_orbit

pytestmark = [pytest.mark.requires_casadi, pytest.mark.requires_highs]

P = load_params()
POINTS = load_operating_points(P)
CATALOG = load()
# Cases with active limits, and with different detectors, dishes and numbers of flybys.
CASES = ((1.32, 3), (1.4, 2), (1.5, 3), (1.6, 4), (1.7, 4), (1.7, 6), (1.9, 1), (2.0, 8))


@pytest.fixture(scope="module")
def model():
    return FleetModel(CATALOG, POINTS, P)


def answer(design):
    return design.value, design.flybys, design.payload_mass


def assert_same(a, b):
    assert a[1] == b[1]
    np.testing.assert_allclose(a[0], b[0], rtol=0, atol=2e-7)
    # (14) holds to the solver tolerance, which changes the mass by a few milligrams.
    np.testing.assert_allclose(a[2], b[2], rtol=0, atol=2e-5)


def gurobi_results():
    with open(HERE / "gurobi" / "results.csv", newline="") as handle:
        return [(float(row["mass_limit_kg"]), int(row["flyby_limit"]),
                 (float(row["value"]), int(row["flybys"]), float(row["payload_mass_kg"])))
                for row in csv.DictReader(handle)]


class TestTheAnswer:

    @pytest.mark.parametrize("mass, flybys", CASES)
    def test_it_is_what_enumeration_finds(self, model, mass, flybys):
        assert_same(answer(model.solve(mass, flybys)),
                    enumerate_designs(CATALOG, POINTS, P, mass, flybys))

    @pytest.mark.parametrize("mass, flybys", ((1.45, 1), (1.65, 2), (2.0, 4)))
    def test_it_is_with_one_client_too(self, mass, flybys):
        one = FleetModel(CATALOG, POINTS, P, clients=("goes_east",))
        assert_same(answer(one.solve(mass, flybys)),
                    enumerate_designs(CATALOG, POINTS, P, mass, flybys, clients=1))

    def test_it_is_what_gurobi_found(self, model):
        cases = gurobi_results()
        assert len(cases) == 36
        for mass, flybys, found in cases:
            assert_same(found, enumerate_designs(CATALOG, POINTS, P, mass, flybys))
        for mass, flybys, found in cases[3::12]:
            assert_same(found, answer(model.solve(mass, flybys)))

    @pytest.mark.parametrize("seed", range(3))
    def test_formations_that_are_never_the_best_make_no_difference(self, seed):
        """Random formations, few enough to solve without the removal."""
        rng = np.random.default_rng(seed)
        counts = np.concatenate([[0], rng.integers(1, 4, size=30)])
        values = np.round(np.sort(rng.random((31, 5)), axis=1) * np.sqrt(counts / 3.0)[:, None], 3)
        dishes = np.array([0.3, 0.4, 0.5, 0.7, 1.0])

        def catalog(rows):
            return Catalog(tuple(Formation(int(counts[i])) for i in rows), dishes, values[rows])

        kept = [0] + [i + 1 for i in ever_best(counts[1:], values[1:])]
        assert len(kept) < 25
        for mass, flybys in ((1.5, 2), (1.8, 3)):
            every = answer(FleetModel(catalog(list(range(31))), POINTS, P).solve(mass, flybys))
            assert_same(answer(FleetModel(catalog(kept), POINTS, P).solve(mass, flybys)), every)
            assert_same(enumerate_designs(catalog(kept), POINTS, P, mass, flybys), every)

    def test_what_the_data_imply(self, model):
        """The properties of the data in FORMULATION.md."""
        for mass, flybys in CASES:
            design = model.solve(mass, flybys)
            assert design.detector.name != "fdca-jetson"
            counts = [f.n for f in design.formations]
            assert max(counts) - min(counts) <= 1
        assert answer(model.solve(5.0, 8)) == pytest.approx(answer(model.solve(1.85, 4)), abs=2e-5)


class TestADesign:

    @pytest.mark.parametrize("mass, flybys", ((1.5, 3), (1.7, 4)))
    def test_every_solve_obeys_the_formulation(self, model, mass, flybys):
        for result in model.solve(mass, flybys).solves:
            assert result.mip_gap < 1e-9
            y, u = result["detector"], result["size"]
            np.testing.assert_allclose(sorted(y), [0, 0, 1], atol=1e-6)
            # One dish for the fleet, between two adjacent sizes.
            used = np.flatnonzero(u.sum(axis=0) > 1e-6)
            assert len(used) <= 2 and used[-1] - used[0] <= 1
            np.testing.assert_allclose(u.sum(axis=1), y, atol=1e-6)
            for client in CLIENTS:
                z, mix = result[f"{client}/formation"], result[f"{client}/mix"]
                np.testing.assert_allclose(z, z.round(), atol=1e-6)
                np.testing.assert_allclose(mix, np.outer(z, u.sum(axis=0)), atol=1e-6)
                np.testing.assert_allclose(result[f"{client}/kept"],
                                           y * (CATALOG.values * mix).sum(), atol=1e-6)

    def test_it_says_what_to_build(self, model):
        design = model.solve(1.7, 4)
        assert design.detector.name == "unet-jetson"
        assert [f.n for f in design.formations] == [2, 2]
        # The mass from the dish and the detector.
        mass = np.interp(design.dish, CATALOG.dishes, antenna_mass(CATALOG.dishes, P))
        np.testing.assert_allclose(design.payload_mass, design.detector.added_mass(P) + mass,
                                   atol=1e-6)
        assert design.payload_mass <= 1.7 + 1e-6
        # The value from the formations at that dish, without interpolation.
        weights = load_fire_timing(scans_per_orbit(P))
        np.testing.assert_allclose(design.exact_value(P, weights), design.value, atol=2e-3)

    def test_no_flybys_are_worth_nothing(self, model):
        design = model.solve(1.5, 0)
        assert (design.value, design.flybys) == (0.0, 0)

    def test_a_flyby_that_cannot_be_built_is_refused(self, model):
        with pytest.raises(ValueError, match="lightest payload is 1.31"):
            model.solve(1.3, 4)
        with pytest.raises(ValueError, match="as light as 1.3"):
            enumerate_designs(CATALOG, POINTS, P, 1.3, 4)


class TestTheModel:

    def test_the_relaxation_is_a_bound(self, model):
        relaxed = FleetModel(CATALOG, POINTS, P, relax=True)
        for mass, flybys in ((1.5, 3), (1.7, 4)):
            bound = relaxed.best_value(mass, flybys)[0]
            value = model.best_value(mass, flybys)[0]
            assert value <= bound < 1.03 * value

    @pytest.mark.parametrize("clients, binary, continuous", ((("goes_east",), 128, 2831),
                                                             (CLIENTS, 226, 5578)))
    def test_its_size_is_the_one_in_the_formulation(self, clients, binary, continuous):
        variables = FleetModel(CATALOG, POINTS, P, clients).problem.backend.variables()
        assert sum(int(np.sum(v.discrete)) for v in variables) == binary
        assert sum(int(np.sum(np.logical_not(v.discrete))) for v in variables) == continuous

    def test_enumeration_refuses_data_that_break_its_argument(self):
        values = CATALOG.values.copy()
        values[1, -1] = 0.0
        with pytest.raises(ValueError, match="worth less with a larger dish"):
            enumerate_designs(Catalog(CATALOG.formations, CATALOG.dishes, values), POINTS, P,
                              1.5, 2)
