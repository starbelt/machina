"""The flyby fleet example's input tables: legal, complete, and what the loaders refuse."""

import sys
from pathlib import Path

import numpy as np
import pytest

from machina import cli

pytest.importorskip("casadi")

from flyby_fleet.inputs import (
    DATA,
    HERE,
    load_fire_timing,
    load_operating_points,
    load_params,
    power_mass_per_watt,
)

pytestmark = pytest.mark.requires_casadi


class TestTheParameterTable:

    def test_it_passes_the_params_check(self, capsys, monkeypatch):
        # Declared afresh: an earlier import's declarations are gone with that test's registry.
        monkeypatch.delitem(sys.modules, "flyby_fleet.parameters", raising=False)
        code = cli.main(["params", "check", "--csv", str(HERE / "params.csv"),
                         "--modules", "flyby_fleet.parameters"])
        assert code == 0, capsys.readouterr().out

    def test_power_mass_per_watt_is_the_interim_report_value(self):
        np.testing.assert_allclose(power_mass_per_watt(load_params()), 0.025, atol=5e-4)


class TestTheOperatingPoints:

    def test_every_point_meets_the_scan_cadence_and_has_a_physical_value(self):
        p = load_params()
        points = load_operating_points(p)
        assert [point.name for point in points] == ["unet-coral", "unet-jetson", "fdca-jetson"]
        for point in points:
            assert 0.0 < point.value < 1.0
            assert 0.0 < point.detect_time <= p.T_refresh
            assert point.added_mass(p) > point.module_mass > 0.0

    def test_a_point_that_misses_the_cadence_is_refused(self, tmp_path):
        text = (DATA / "operating_points.csv").read_text(encoding="utf-8")
        slow = tmp_path / "slow.csv"
        slow.write_text(text.replace(",38.5,", ",301.0,"), encoding="utf-8")
        with pytest.raises(ValueError, match="unet-coral needs 301.0 s"):
            load_operating_points(load_params(), slow)


class TestTheFireTiming:

    def test_it_is_a_distribution_over_the_287_scans(self):
        weights = load_fire_timing(287)
        assert weights.shape == (287,)
        assert (weights >= 0.0).all()
        np.testing.assert_allclose(weights.sum(), 1.0, rtol=1e-12)

    def test_a_table_for_another_cadence_is_refused(self):
        with pytest.raises(ValueError, match="expected scans 0 to 99"):
            load_fire_timing(100)

    def test_weights_that_do_not_sum_to_one_are_refused(self, tmp_path):
        bad = tmp_path / "bad.csv"
        bad.write_text("scan,weight\n0,0.5\n1,0.6\n", encoding="utf-8")
        with pytest.raises(ValueError, match="sum to 1"):
            load_fire_timing(2, bad)


def test_committed_tables_use_lf_line_ends():
    for path in sorted([HERE / "params.csv", *DATA.glob("*.csv")]):
        assert b"\r" not in Path(path).read_bytes(), path
