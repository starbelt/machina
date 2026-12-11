"""Tests of the CesiumJS view of the flyby fleet."""

import json
from dataclasses import replace

import numpy as np
import pytest

pytest.importorskip("casadi")

from flyby_fleet.catalog import load
from flyby_fleet.inputs import load_params
from flyby_fleet.reception import positions, received
from flyby_fleet.sweep import load_sweep
from flyby_fleet.view import LONGITUDE, R_GEO, rtn_axes, runs, scene, write

P = load_params()
ROW = next(row for row in load_sweep() if (row["mass_limit_kg"], row["flyby_limit"]) == (1.6, 4))
PACKETS, DESIGN = scene(ROW)
BY_ID = {packet["id"]: packet for packet in PACKETS}
FORMATION = load().formations[int(ROW["formations"].split("+")[0])]


def samples(id):
    """Times and positions of an entity."""
    values = np.reshape(BY_ID[id]["position"]["cartesian"], (-1, 4))
    return values[:, 0], values[:, 1:]


class TestPositions:

    def test_a_client_is_on_the_geostationary_orbit_at_its_longitude(self):
        x, y, z = BY_ID["goes_west"]["position"]["cartesian"]
        assert z == 0
        np.testing.assert_allclose(np.hypot(x, y), R_GEO)
        np.testing.assert_allclose(np.degrees(np.arctan2(y, x)), LONGITUDE["goes_west"])

    @pytest.mark.parametrize("client", ["goes_east", "goes_west"])
    @pytest.mark.parametrize("k, letter", [(0, "A"), (1, "B")])
    def test_a_flyby_follows_its_relative_orbit(self, client, k, letter):
        _, path = samples(f"{client}/{letter}")
        relative = (path - BY_ID[client]["position"]["cartesian"]) @ rtn_axes(LONGITUDE[client]).T
        expected = positions(FORMATION, P)[k]
        np.testing.assert_allclose(relative[:-1], expected, atol=0.2)
        np.testing.assert_allclose(relative[-1], expected[0], atol=0.2)

    def test_the_path_lasts_one_orbit(self):
        t, _ = samples("goes_east/A")
        assert t[0] == 0
        np.testing.assert_allclose(t[-1], P.T_sid)


class TestLinks:

    @pytest.mark.parametrize("k, letter", [(0, "A"), (1, "B")])
    def test_a_link_shows_for_the_time_that_the_flyby_receives(self, k, letter):
        one = replace(FORMATION, n=1, x0=FORMATION.x0 + k * FORMATION.step, spacing=None)
        expected = received(one, ROW["dish_m"], P).mean()
        shown = 0.0
        for piece in BY_ID[f"goes_east/{letter}/link"]["polyline"]["show"]:
            if piece["boolean"]:
                begin, end = (np.datetime64(time.rstrip("Z")) for time in
                              piece["interval"].split("/"))
                shown += (end - begin) / np.timedelta64(1, "ms") / 1e3
        np.testing.assert_allclose(shown / P.T_sid, expected, atol=1e-4)

    def test_the_page_gets_every_link(self):
        assert [client["links"] for client in DESIGN["clients"]] == [
            [f"{name}/A/link", f"{name}/B/link"] for name in ("goes_east", "goes_west")]
        assert all(id in BY_ID for client in DESIGN["clients"] for id in client["links"])


class TestHelpers:

    def test_runs(self):
        assert runs([True, True, False, True]) == [(0, 2), (3, 4)]
        assert runs([False, False]) == []


class TestThePage:

    def test_every_design_of_the_sweep_has_a_scene(self):
        for row in load_sweep():
            packets, _ = scene(row)
            letters = [p["id"] for p in packets if p["id"].endswith("/link")]
            assert len(letters) == row["flybys"], row

    def test_the_page_is_written_with_its_data(self, tmp_path):
        page = write(ROW, tmp_path)
        assert '<script src="data.js">' in page.read_text(encoding="utf-8")
        design, czml = (tmp_path / "data.js").read_text(encoding="utf-8").split(";\nconst CZML = ")
        assert json.loads(design.removeprefix("const DESIGN = ")) == DESIGN
        assert json.loads(czml.rstrip(";\n"))[0]["id"] == "document"
