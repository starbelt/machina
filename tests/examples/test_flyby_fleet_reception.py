"""The flyby fleet example's reception model, against closed forms and the season replay."""

import csv
import math

import numpy as np
import pytest

pytest.importorskip("casadi")

from flyby_fleet.inputs import DATA, load_fire_timing, load_params
from flyby_fleet.reception import (
    Formation,
    antenna_mass,
    min_separation,
    positions,
    received,
    scans_per_orbit,
    smallest_dish,
    value_factor,
    waits,
)

pytestmark = pytest.mark.requires_casadi

P = load_params()
SCANS = scans_per_orbit(P)
WEIGHTS = load_fire_timing(SCANS)
X = 2.0 * math.pi * np.arange(SCANS) / SCANS

# A spread of shapes: centered, offset, tilted cross-track motion, several flybys.
SHAPES = (
    Formation(1, 10010.0, 10010.0),
    Formation(2, 10010.0, 10010.0, rho_lam=10000.0, x0=1.3),
    Formation(3, 12000.0, 30000.0, psi=0.4, spacing=math.pi / 3),
)


def recursive_waits(s, T_refresh):
    """The report's recursion, written as it is stated and run twice around the cycle."""
    w = np.zeros(len(s))
    for _ in range(2):
        for j in range(len(s) - 1, -1, -1):
            w[j] = 0.0 if s[j] else T_refresh + w[(j + 1) % len(s)]
    return w


def replay_cases():
    with open(DATA / "replay_scores.csv", newline="") as handle:
        return list(csv.DictReader(handle))


def formation_of(case):
    return Formation(int(case["n"]), float(case["rho_e_m"]), float(case["rho_i_m"]),
                     float(case["psi_rad"]), float(case["rho_lam_m"]), float(case["x0_rad"]))


class TestTheRelativeOrbit:

    def test_positions_follow_the_closed_form(self):
        f = Formation(2, 11000.0, 13000.0, psi=0.3, rho_lam=-5000.0, x0=0.7)
        r = positions(f, P)
        for flyby, phase in enumerate((0.7, 0.7 + math.pi)):
            x = X + phase
            expected = np.stack([-11000.0 * np.cos(x), -5000.0 + 22000.0 * np.sin(x),
                                 13000.0 * np.sin(x + 0.3)], axis=1)
            np.testing.assert_allclose(r[flyby], expected, atol=1e-6)

    def test_flybys_are_spread_evenly_unless_a_spacing_is_given(self):
        assert Formation(4).step == pytest.approx(math.pi / 2)
        assert Formation(2, spacing=math.pi / 2).step == pytest.approx(math.pi / 2)
        # The second flyby of a pair is where a lone flyby that much further along would be.
        pair = positions(Formation(2, 9e3, 8e3, x0=1.0, spacing=math.pi / 2), P)
        alone = positions(Formation(1, 9e3, 8e3, x0=1.0 + math.pi / 2), P)
        np.testing.assert_allclose(pair[1], alone[0], atol=1e-6)

    @pytest.mark.parametrize("formation", SHAPES)
    def test_minimum_separation_matches_a_fine_sample_of_the_orbit(self, formation):
        x = np.linspace(0.0, 2.0 * math.pi, 20001)
        sampled = np.hypot(formation.rho_e * np.cos(x),
                           formation.rho_i * np.sin(x + formation.psi)).min()
        np.testing.assert_allclose(min_separation(formation), sampled, rtol=1e-6)


class TestReception:

    @pytest.mark.parametrize("formation", SHAPES)
    @pytest.mark.parametrize("dish", (0.3, 0.5, 1.0))
    def test_a_scan_is_received_when_a_flyby_is_in_range_and_in_front(self, formation, dish):
        tilt = math.radians(6.0)                 # nadir (-R), tilted north (+N)
        boresight = np.array([-math.cos(tilt), 0.0, math.sin(tilt)])
        expected = np.zeros(SCANS, dtype=bool)
        for r in positions(formation, P):
            distance = np.linalg.norm(r, axis=1)
            off_axis = np.arccos(np.clip(r @ boresight / distance, -1.0, 1.0))
            expected |= (distance <= P.R_side * dish / P.d_ref) & (off_axis <= P.phi_block)
        np.testing.assert_array_equal(received(formation, dish, P), expected)

    @pytest.mark.parametrize("formation", SHAPES)
    def test_a_larger_dish_never_loses_a_scan(self, formation):
        for small, large in ((0.3, 0.4), (0.4, 0.8), (0.8, 1.5)):
            assert not (received(formation, small, P) & ~received(formation, large, P)).any()

    def test_a_blocked_scan_needs_an_infinite_dish(self):
        needed = smallest_dish(Formation(1, 10010.0, 10010.0), P)
        assert np.isinf(needed).any()
        assert np.isfinite(needed).any()

    def test_an_empty_formation_receives_nothing(self):
        assert not received(Formation(0), 1.5, P).any()


class TestTheWait:

    def test_a_small_cycle_by_hand(self):
        s = [False, True, False, False, True, False]
        # Scan 5 waits into the next cycle: scan 0 is missed too, scan 1 is received.
        np.testing.assert_array_equal(waits(s, 300.0), [300, 0, 600, 300, 0, 600])

    @pytest.mark.parametrize("formation", SHAPES)
    def test_it_is_the_reports_recursion(self, formation):
        s = received(formation, 0.4, P)
        assert s.any() and not s.all()
        np.testing.assert_allclose(waits(s, P.T_refresh), recursive_waits(s, P.T_refresh))

    def test_nothing_received_waits_forever(self):
        assert np.isinf(waits(np.zeros(5, dtype=bool), 300.0)).all()


class TestTheValueFactor:

    def test_every_scan_received_is_worth_exactly_one(self):
        assert value_factor(np.ones(SCANS, dtype=bool), WEIGHTS, P) == pytest.approx(1.0, abs=1e-14)

    def test_no_scan_received_is_worth_exactly_zero(self):
        assert value_factor(np.zeros(SCANS, dtype=bool), WEIGHTS, P) == 0.0

    def test_the_curve_is_machinas_log_logistic_goodput(self):
        import machina.swapc  # noqa: F401  (registers the factory)
        from machina.library import registry
        G = registry.get("cost.loglogistic_goodput")(q=P.q, tau=P.tau).function
        # One fire, starting two missed scans before the next one received.
        s = np.array([False, False, True])
        expected = float(G(P.L_fix + 2.0 * P.T_refresh)) / float(G(P.L_fix))
        np.testing.assert_allclose(value_factor(s, np.array([1.0, 0.0, 0.0]), P), expected,
                                   rtol=1e-12)

    def test_it_averages_the_curve_and_not_the_wait(self):
        # The interim report's g(mean wait) reads this formation at 0.07.
        s = received(Formation(1, 10010.0, 10010.0), 0.5, P)
        mean = P.L_fix + waits(s, P.T_refresh).mean()
        of_the_mean = (1 + (P.L_fix / P.tau) ** P.q) / (1 + (mean / P.tau) ** P.q)
        assert of_the_mean < 0.1
        assert value_factor(s, np.full(SCANS, 1.0 / SCANS), P) > 0.6

    @pytest.mark.parametrize("shift", (1, 50, 143, 286))
    def test_a_start_phase_is_a_shift_against_the_fire_timing(self, shift):
        base = Formation(1, 10010.0, 10010.0)
        moved = Formation(1, 10010.0, 10010.0, x0=X[shift])
        rolled = np.roll(WEIGHTS, shift)
        np.testing.assert_allclose(value_factor(received(moved, 0.45, P), WEIGHTS, P),
                                   value_factor(received(base, 0.45, P), rolled, P), atol=1e-12)


class TestAgainstTheSeasonReplay:
    """Seven full replays of the 2025 season with the same scans withheld."""

    def formula(self):
        return [value_factor(received(formation_of(c), float(c["dish_m"]), P), WEIGHTS, P)
                for c in replay_cases()]

    def test_the_formula_ranks_the_cases_as_the_replay_does(self):
        replay = [float(c["replay_share"]) for c in replay_cases()]
        assert list(np.argsort(self.formula())) == list(np.argsort(replay))

    def test_the_formula_never_reads_above_the_replay(self):
        # It ignores the fires caught by a window that is held through an outage.
        for case, value in zip(replay_cases(), self.formula()):
            assert value < float(case["replay_share"]), case["case"]

    def test_the_values_are_the_ones_the_report_quotes(self):
        np.testing.assert_allclose(self.formula(), [0.942, 0.265, 0.752, 0.055, 0.803, 0.507, 0.297],
                                   atol=1e-3)


def test_antenna_mass_matches_the_two_dishes_it_was_fitted_to():
    np.testing.assert_allclose([antenna_mass(0.5, P), antenna_mass(1.5, P)], [1.5, 6.0], atol=0.01)
