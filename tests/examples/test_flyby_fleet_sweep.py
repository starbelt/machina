"""Tests of the flyby fleet sweep and its figures."""

import numpy as np
import pytest

pytest.importorskip("casadi")

from flyby_fleet.catalog import load
from flyby_fleet.enumeration import enumerate_designs
from flyby_fleet.inputs import load_fire_timing, load_operating_points, load_params
from flyby_fleet.reception import received, scans_per_orbit, value_factor
from flyby_fleet.sweep import FLYBY_LIMITS, MASS_LIMITS, load_sweep, run, save

pytestmark = pytest.mark.requires_casadi

P = load_params()
POINTS = {point.name: point for point in load_operating_points(P)}
CATALOG = load()
ROWS = load_sweep()


class TestTheSavedSweep:

    def test_it_has_every_pair_of_limits(self):
        assert ([(row["mass_limit_kg"], row["flyby_limit"]) for row in ROWS]
                == [(mass, flybys) for mass in MASS_LIMITS for flybys in FLYBY_LIMITS])

    def test_every_answer_is_what_enumeration_finds(self):
        for row in ROWS:
            found = enumerate_designs(CATALOG, tuple(POINTS.values()), P, row["mass_limit_kg"],
                                      row["flyby_limit"])
            assert row["flybys"] == found[1], row
            np.testing.assert_allclose([row["value"], row["payload_mass_kg"]],
                                       [found[0], found[2]], rtol=0, atol=1e-4, err_msg=str(row))

    def test_every_answer_is_a_proven_optimum_below_the_relaxation(self):
        for row in ROWS:
            assert row["gap"] < 1e-5
            assert row["value"] <= row["relaxed_value"] + 1e-6 < 1.05 * row["value"], row

    @pytest.mark.parametrize("position", (10, 100, 200))
    def test_the_exact_value_is_the_reception_models(self, position):
        row = ROWS[position]
        weights = load_fire_timing(scans_per_orbit(P))
        shares = [value_factor(received(CATALOG.formations[int(i)], row["dish_m"], P), weights, P)
                  for i in row["formations"].split("+")]
        # The dish is saved to 0.1 mm, which can change the reception of one scan.
        np.testing.assert_allclose(POINTS[row["detector"]].value * np.mean(shares),
                                   row["exact_value"], atol=2e-3)

    @pytest.mark.requires_highs
    def test_it_is_what_the_code_finds(self, tmp_path):
        rows = run((1.35, 1.7), (2, 6))
        save(rows, tmp_path / "sweep.csv")
        saved = {(row["mass_limit_kg"], row["flyby_limit"]): row for row in ROWS}
        for row in load_sweep(tmp_path / "sweep.csv"):
            expected = saved[row["mass_limit_kg"], row["flyby_limit"]]
            assert row.keys() == expected.keys()
            for name in ("detector", "flybys"):
                assert row[name] == expected[name]
            for name in ("value", "payload_mass_kg", "dish_m", "relaxed_value"):
                np.testing.assert_allclose(row[name], expected[name], rtol=0, atol=2e-4)


class TestTheFigures:

    def test_they_draw(self):
        pytest.importorskip("matplotlib")
        from flyby_fleet.figures import design_map, plt, value_curves
        for draw in (value_curves, design_map):
            fig = draw(ROWS)
            assert fig.axes[0].get_xlabel()
            plt.close(fig)

    def test_the_table_is_the_sweep(self):
        pytest.importorskip("matplotlib")
        from flyby_fleet.figures import value_table
        lines = value_table(ROWS).splitlines()
        assert lines[4] == r"1.4 & 0.639 & 0.701 & 0.764 & 0.776 \\"
        assert lines[7] == r"1.7 & 0.750 & 0.763 & \textbf{0.788} & \textbf{0.801} \\"

    def test_the_other_tables_are_the_data(self):
        pytest.importorskip("matplotlib")
        from flyby_fleet.figures import design_table, point_table, replay_table
        assert (r"1.6 & 4 & Coral & 0.4375 & 1.546 & 2 & $1.5$ & 180 & 220 & 180 & 286 & 0.776 \\"
                in design_table(ROWS).splitlines())
        assert r"1 & 0.5 & 0 & 0 & 0.95 & 0.94 & $-0.01$ \\" in replay_table().splitlines()
        assert point_table().splitlines()[4] == (
            r"U-Net, int8 & Coral Dev Board Micro & 0.776 & 38.5 & 3 & 0.1 & 0.175 \\")
