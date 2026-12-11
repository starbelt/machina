"""The flyby fleet example's formation catalog: what is in it, and what may be left out of it."""

import itertools

import numpy as np
import pytest

pytest.importorskip("casadi")

from flyby_fleet.catalog import DISHES, build, candidates, load, orbits, save, undominated
from flyby_fleet.inputs import DATA, load_fire_timing, load_params
from flyby_fleet.reception import (
    Formation,
    min_separation,
    positions,
    received,
    scans_per_orbit,
    value_factor,
)

pytestmark = pytest.mark.requires_casadi

P = load_params()
WEIGHTS = load_fire_timing(scans_per_orbit(P))


def best(counts, values, limit):
    """The best value at each dish with at most ``limit`` flybys."""
    return values[np.asarray(counts) <= limit].max(axis=0)


class TestTheGrid:

    def test_every_orbit_sits_on_the_separation_limit(self):
        for rho_e, rho_i, psi, rho_lam in orbits(P):
            separation = min_separation(Formation(1, rho_e, rho_i, psi, rho_lam))
            np.testing.assert_allclose(separation, P.r_safe, rtol=1e-9)

    def test_flybys_of_a_formation_keep_the_same_distance_from_each_other(self):
        several = [f for f in candidates(P) if f.n > 1]
        for f in several[::97]:
            in_plane = positions(f, P)[:, :, [0, 2]]        # radial and normal
            for a, b in itertools.combinations(in_plane, 2):
                assert np.linalg.norm(a - b, axis=1).min() >= P.r_safe * (1.0 - 1e-9), f

    def test_the_dishes_span_the_allowed_range(self):
        assert (DISHES[0], DISHES[-1]) == (P.d_min, P.d_max)
        assert list(DISHES) == sorted(set(DISHES))


class TestDominatedFormationsAreDropped:

    def test_by_hand(self):
        counts = [1, 1, 2, 2, 1]
        values = [[0.5, 0.9],       # kept
                  [0.6, 0.7],       # kept: better on the first dish
                  [0.5, 0.9],       # dropped: entry 0 does as well with one flyby
                  [0.6, 0.95],      # kept: worth the second flyby
                  [0.5, 0.9]]       # dropped: equal to entry 0
        assert sorted(undominated(counts, values)) == [0, 1, 3]

    @pytest.mark.parametrize("seed", range(5))
    def test_what_is_kept_is_exactly_the_frontier(self, seed):
        rng = np.random.default_rng(seed)
        counts = rng.integers(1, 4, size=120)
        values = np.round(np.sort(rng.random((120, 3)), axis=1), 1)     # rounded, so ties occur
        kept = undominated(counts, values)

        def dominates(a, b):
            return counts[a] <= counts[b] and (values[a] >= values[b]).all()

        for i in range(120):
            others = [k for k in kept if k != i and dominates(k, i)]
            assert bool(others) == (i not in kept), i

    @pytest.mark.parametrize("seed", range(5))
    def test_the_best_value_for_any_dish_and_flyby_limit_is_unchanged(self, seed):
        rng = np.random.default_rng(seed)
        counts = rng.integers(1, 5, size=300)
        values = rng.random((300, 6))
        kept = undominated(counts, values)
        for limit in range(1, 5):
            np.testing.assert_array_equal(best(counts, values, limit),
                                          best(counts[kept], values[kept], limit))


class TestTheCommittedCatalog:

    def test_it_is_what_the_code_builds(self, tmp_path):
        catalog, tried = build(P, WEIGHTS)
        assert tried > 100_000
        save(catalog, tmp_path / "catalog.csv")
        assert (tmp_path / "catalog.csv").read_bytes() == (DATA / "catalog.csv").read_bytes()

    def test_it_opens_with_the_empty_formation(self):
        catalog = load()
        assert catalog.formations[0] == Formation(0)
        assert (catalog.values[0] == 0.0).all()
        assert set(catalog.counts[1:].tolist()) == {1, 2, 3, 4}

    def test_a_larger_dish_is_never_worth_less(self):
        catalog = load()
        assert (np.diff(catalog.values, axis=1) >= 0.0).all()
        assert catalog.values.max() == 1.0

    @pytest.mark.parametrize("column", (0, 6, 19))
    def test_each_value_is_the_reception_models(self, column):
        catalog = load()
        dish = catalog.dishes[column]
        exact = [value_factor(received(f, dish, P), WEIGHTS, P) for f in catalog.formations]
        np.testing.assert_allclose(catalog.values[:, column], exact, atol=1e-6)

    def test_a_file_with_another_header_is_refused(self, tmp_path):
        bad = tmp_path / "bad.csv"
        bad.write_text("n,orbit\n1,2\n", encoding="utf-8")
        with pytest.raises(ValueError, match="unexpected header"):
            load(bad)


class TestTheInterpolationBetweenDishes:

    @pytest.mark.parametrize("limit", (1, 2, 3))
    def test_it_misrates_the_best_formation_by_less_than_one_percent(self, limit):
        """Between two dish sizes the MILP reads the value off a straight line."""
        catalog = load()
        allowed = np.flatnonzero(catalog.counts <= limit)
        # Steepest up to 0.6 m; beyond it the best values have leveled off.
        for dish in np.arange(0.3, 0.6, 0.005):
            line = np.array([np.interp(dish, catalog.dishes, catalog.values[i]) for i in allowed])
            chosen = catalog.formations[allowed[line.argmax()]]
            exact = value_factor(received(chosen, dish, P), WEIGHTS, P)
            assert abs(line.max() - exact) < 0.01, (dish, chosen)
