"""Tests of the flyby fleet formation catalog."""

import itertools

import numpy as np
import pytest

pytest.importorskip("casadi")

from flyby_fleet.catalog import DISHES, build, candidates, ever_best, load, orbits, save
from flyby_fleet.inputs import DATA, load_fire_timing, load_params
from flyby_fleet.reception import (
    Formation,
    min_separation,
    positions,
    received,
    receives,
    scans_per_orbit,
    smallest_dish,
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


class TestFormationsThatAreNeverTheBestAreDropped:

    def test_by_hand(self):
        counts = [1, 1, 1, 2, 2, 1]
        values = [[0.5, 0.9],       # kept: the best of one flyby with the large dish
                  [0.6, 0.7],       # kept: the best of one flyby with the small dish
                  [0.54, 0.79],     # dropped: at each dish another formation is better
                  [0.5, 0.9],       # dropped: entry 0 does as well with one flyby
                  [0.6, 0.95],      # kept: the best of two flybys with the large dish
                  [0.5, 0.9]]       # dropped: equal to entry 0
        assert sorted(ever_best(counts, values)) == [0, 1, 4]

    def test_one_that_is_best_only_between_two_dishes_is_kept(self):
        assert sorted(ever_best([1, 1, 1], [[1.0, 0.0], [0.0, 1.0], [0.6, 0.6]])) == [0, 1, 2]
        assert sorted(ever_best([1, 1, 1], [[1.0, 0.0], [0.0, 1.0], [0.5, 0.4]])) == [0, 1]

    @pytest.mark.parametrize("seed", range(10))
    def test_what_is_kept_is_exactly_what_is_ever_the_best(self, seed):
        """Compare with brute force: the highest line changes only where two lines cross."""
        rng = np.random.default_rng(seed)
        counts = rng.integers(1, 4, size=40)
        values = np.sort(rng.integers(0, 11, size=(40, 3)), axis=1)     # few numbers, for ties
        expected = set()
        for limit in (1, 2, 3):
            # In the order of the tie rule: fewest flybys, then first.
            allowed = [i for i in np.argsort(counts, kind="stable") if counts[i] <= limit]
            for left, right in ((values[:, 0], values[:, 1]), (values[:, 1], values[:, 2])):
                slope = right - left
                with np.errstate(divide="ignore", invalid="ignore"):
                    cross = ((left[:, None] - left) / (slope - slope[:, None])).ravel()
                cross = cross[np.isfinite(cross) & (cross > 0.0) & (cross < 1.0)]
                ends = np.unique(np.round(np.concatenate([[0.0], cross, [1.0]]), 9))
                for t in (ends[:-1] + ends[1:]) / 2.0:
                    line = np.round((left + t * slope)[allowed], 12)
                    expected.add(int(allowed[line.argmax()]))
        assert sorted(ever_best(counts, values)) == sorted(expected)

    @pytest.mark.parametrize("seed", range(5))
    def test_the_best_value_for_any_dish_and_flyby_limit_is_unchanged(self, seed):
        rng = np.random.default_rng(seed)
        counts = rng.integers(1, 5, size=300)
        values = rng.random((300, 6))
        kept = ever_best(counts, values)
        assert len(kept) < 150
        # At the dish sizes and between them, by linear interpolation.
        dishes = np.linspace(0.0, 5.0, 501)
        lines = np.array([np.interp(dishes, np.arange(6), v) for v in values])
        for limit in range(1, 5):
            np.testing.assert_allclose(best(counts[kept], lines[kept], limit),
                                       best(counts, lines, limit), rtol=0, atol=1e-12)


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

    @pytest.mark.parametrize("column", (0, 12, 27))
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
    """The MILP interpolates the value linearly between two dish sizes."""

    @pytest.mark.parametrize("limit, error, loss", ((1, 0.015, 0.018),
                                                    (2, 0.002, 0.004),
                                                    (3, 0.001, 0.003)))
    def test_the_best_formation_is_misrated_by_no_more_than_the_formulation_says(
            self, limit, error, loss):
        catalog = load()
        formations = [f for f in catalog.formations if 1 <= f.n <= limit]
        allowed = (catalog.counts >= 1) & (catalog.counts <= limit)
        # A small step, because the value is a step function of the dish. The value levels off
        # above 0.65 m.
        dishes = np.arange(0.3, 0.65, 0.0005)
        lines = np.array([np.interp(dishes, catalog.dishes, v) for v in catalog.values[allowed]])
        exact = np.array([[value_factor(receives(dish, needed), WEIGHTS, P) for dish in dishes]
                          for needed in (smallest_dish(f, P) for f in formations)])
        chosen = lines.argmax(axis=0), np.arange(len(dishes))
        assert np.abs(lines[chosen] - exact[chosen]).max() < error
        assert (exact.max(axis=0) - exact[chosen]).max() < loss
