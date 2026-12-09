"""
machina.viz.viewer -- the bundle a browser page reads: one design per point worth showing.

Sections
--------
TestBundle         -- the files of a solved astro problem and what each holds
TestScene          -- the CZML of a design: clock, site, mask, track, access link
TestWithoutResult  -- a compiled problem alone gives the initial guess
TestIterates       -- a recorded solve adds iterates.json and one design per iterate
TestIterateLimit   -- max_iterates thins the designs, never the log
TestHooks          -- what a component's viz_scene may return, and the refusals
TestOptions        -- headline, models, token, stale designs
TestIonToken       -- environment first, then the .env file; never raises
TestServe          -- the local server: MIME types, the live page
TestBytes          -- byte-identical across processes; numbers a browser can read
TestImports        -- the module loads no pack
"""

import json
import math
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import casadi as ca
import numpy as np
import pytest

from machina.astro import Epoch, SiteCoverage
from machina.compiler import Problem
from machina.model import Component, Cost, Declaration, Quantity, Scope
from machina.viz import viewer

pytestmark = pytest.mark.requires_casadi

SRC = Path(__file__).resolve().parents[2] / "src"
R_EARTH = 6378.137
EPOCH_ISO = "2026-12-08T00:00:00Z"
EPOCH_S = 849960000.0
TOKEN = "eyJ-not-a-real-token"
HEADLINE = {"path": "sat/coverage_total", "label": "Time in view", "sense": "maximize",
            "unit": "of the window", "format": "percent"}
FORMULA = "J = mean over the window of the in-view indicator"
BODY, SITE = "sat/site_coverage", "sat/site_coverage:site"


def dc_problem(n_samples: int = 48, n_revs: int = 2) -> Problem:
    """A small DC coverage problem, compiled with its cost; not built."""
    sat = SiteCoverage(n_samples=n_samples, n_revs=n_revs, apogee_max_km=1600.0,
                       site_name="Washington DC")
    tan_half_i, raan = math.tan(math.radians(51.6) / 2.0), math.radians(240.0)
    problem = Problem([Epoch(EPOCH_ISO), Scope("sat", [sat])], verbose=False)
    problem.compile(overrides={
        "sat/p": {"lb": R_EARTH + 200.0, "ub": R_EARTH + 1600.0},
        "sat/f": {"lb": -0.3, "ub": 0.3}, "sat/g": {"lb": -0.3, "ub": 0.3},
        "sat/h": {"x0": tan_half_i * math.cos(raan)}, "sat/k": {"x0": tan_half_i * math.sin(raan)},
    })
    problem.add_cost(-problem.expr("sat/coverage_total").symbol, name="neg_coverage")
    return problem


def read(path: Path):
    """Strict JSON: a NaN or Infinity literal fails, as it would in a browser."""
    def refuse(literal):
        raise AssertionError(f"{path.name} holds the non-JSON literal {literal}")
    return json.loads(path.read_text(encoding="utf-8"), parse_constant=refuse)


@pytest.fixture(scope="module")
def solved(tmp_path_factory):
    """``(problem, result, bundle folder)`` of one solve, exported once for the module."""
    problem = dc_problem().build()
    result = problem.solve()
    assert result.success
    out = tmp_path_factory.mktemp("bundle")
    page = viewer.export(out, problem, result, title="DC", statement="See DC the longest.",
                         formula=FORMULA, headline=HEADLINE, token=TOKEN)
    assert page == out / "index.html"
    return problem, result, out


@pytest.fixture(scope="module")
def recorded(tmp_path_factory):
    """``(problem, result, bundle folder)`` of one solve that recorded its iterates."""
    problem = dc_problem().build(record=True)
    result = problem.solve()
    assert result.success and len(result.iterates) >= 5
    out = tmp_path_factory.mktemp("recorded")
    viewer.export(out, problem, result, title="DC", headline=HEADLINE, token=TOKEN)
    return problem, result, out


def iterate_ids(manifest) -> list:
    return [d["id"] for d in manifest["designs"] if d["kind"] == "iterate"]


class Dial(Component):
    """One variable pulled to 2, and whatever scene the test hands it."""

    def __init__(self, scene=None, name=None):
        super().__init__(name)
        self._scene = scene

    def declare(self):
        return Declaration(
            quantities=(Quantity("x", unit="m", lb=0.0, ub=4.0, default=1.0, doc="A length",
                                 provenance="A", source="test fixture"),),
            costs=(Cost("miss", weight=1.0, doc="Squared distance to 2"),),
        )

    def build(self, helpers):
        x = ca.SX.sym("x")
        return {"J": ca.Function("dial_J", [x], [(x - 2.0) ** 2], ["x"], ["miss"])}

    def viz_scene(self, path, values):
        return self._scene(path, values) if callable(self._scene) else self._scene


class Plain(Dial):
    """A component with no hook at all."""

    viz_scene = None


class Pair(Component):
    """Two lengths in one variable pulled to (1, 3); the second stops on its bound of 2."""

    def declare(self):
        return Declaration(
            quantities=(Quantity("x", unit="m", shape=(2, 1), lb=0.0, ub=2.0,
                                 default=[0.5, 0.5], doc="Two lengths", provenance="A",
                                 source="test fixture"),),
            costs=(Cost("miss", weight=1.0, doc="Squared distance to (1, 3)"),),
        )

    def build(self, helpers):
        x = ca.SX.sym("x", 2)
        miss = (x[0] - 1.0) ** 2 + (x[1] - 3.0) ** 2
        return {"J": ca.Function("pair_J", [x], [miss], ["x"], ["miss"])}


def dial_problem(component) -> Problem:
    problem = Problem([component], verbose=False)
    problem.compile()
    return problem


class TestBundle:

    def test_files(self, solved):
        _, _, out = solved
        names = sorted(p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file())
        for name in ("config.js", "designs/initial.czml", "designs/initial.json",
                     "designs/solution.czml", "designs/solution.json", "index.html",
                     "manifest.json", "problem.json"):
            assert name in names

    def test_manifest(self, solved):
        _, result, out = solved
        manifest = read(out / "manifest.json")
        assert manifest["schema"] == viewer.SCHEMA == 1
        assert manifest["title"] == "DC" and manifest["statement"] == "See DC the longest."
        assert manifest["epoch"] == {"iso": EPOCH_ISO, "seconds": EPOCH_S}
        assert manifest["default_design"] == "solution"
        assert manifest["files"] == {"problem": "problem.json", "iterates": None, "table": None}
        assert [d["id"] for d in manifest["designs"]] == ["initial", "solution"]
        initial, solution = manifest["designs"]
        assert solution["czml"] == "designs/solution.czml"
        assert solution["data"] == "designs/solution.json"
        np.testing.assert_allclose(solution["objective"], result.f_opt, rtol=1e-10)
        np.testing.assert_allclose(solution["headline"], -result.f_opt, rtol=1e-10)
        assert solution["headline"] > initial["headline"] > 0.0
        assert initial["window_s"] > 0.0 and solution["window_s"] > 0.0

    def test_problem_file_says_what_is_solved(self, solved):
        problem, result, out = solved
        data = read(out / "problem.json")
        assert data["statement"] == "See DC the longest."
        assert data["objective"]["headline"] == HEADLINE
        assert data["objective"]["formula"] == FORMULA
        assert [t["name"] for t in data["objective"]["terms"]] == ["neg_coverage"]
        assert [v["path"] for v in data["variables"]] == \
            [f"sat/{n}" for n in ("p", "f", "g", "h", "k", "L0")]
        p = data["variables"][0]
        assert (p["unit"], p["lb"], p["ub"]) == ("km", R_EARTH + 200.0, R_EARTH + 1600.0)
        assert p["scale"] == R_EARTH and p["doc"] and p["component"] == BODY
        assert [q["path"] for q in data["parameters"]][0] == "t0"
        assert [c["path"] for c in data["constraints"]] == ["sat/perigee_altitude",
                                                           "sat/apogee_altitude"]
        perigee = data["constraints"][0]
        assert (perigee["lb"], perigee["ub"], perigee["rows"]) == (0.0, None, 1)   # +inf is null
        assert data["solver"] == {"plugin": "ipopt", "status": result.status, "success": True,
                                  "iterations": result.iterations}

    def test_solution_design_is_the_result(self, solved):
        problem, result, out = solved
        design = read(out / "designs/solution.json")
        assert (design["id"], design["kind"], design["schema"]) == ("solution", "solution", 1)
        for row in design["variables"]:
            np.testing.assert_allclose(row["value"], np.ravel(result.x_opt[row["path"]])[0],
                                       rtol=1e-11)
            assert row["multiplier"] is not None
        for row in design["constraints"]:
            at = result.constraint(row["path"])
            np.testing.assert_allclose(row["value"], at.value[0], rtol=1e-9)
            assert row["active"] == bool(at.active[0])
            np.testing.assert_allclose(row["multiplier"], at.multiplier[0], rtol=1e-9, atol=1e-30)
            # IPOPT leaves an active row a hair past its bound (1e-8 of the row's scale).
            np.testing.assert_allclose(row["violation"], at.violation[0], rtol=1e-6, atol=1e-6)
        values = problem.evaluate(result)
        assert list(design["values"]) == sorted(values)
        np.testing.assert_allclose(design["values"]["sat/coverage_total"],
                                   np.ravel(values["sat/coverage_total"])[0], rtol=1e-11)
        assert design["values"]["epoch"] == EPOCH_S

    def test_initial_design_is_the_starting_point(self, solved):
        problem, _, out = solved
        design = read(out / "designs/initial.json")
        assert design["kind"] == "initial"
        for row in design["variables"]:
            np.testing.assert_allclose(
                row["value"], np.ravel(problem.backend.initial_guess(row["path"]))[0], rtol=1e-11)
            assert row["multiplier"] is None
        assert all(row["multiplier"] is None for row in design["constraints"])
        np.testing.assert_allclose(design["objective"], -design["headline"], rtol=1e-11)

    def test_scene_analysis(self, solved):
        _, _, out = solved
        scene = read(out / "designs/solution.json")["scene"]
        assert scene["epoch"] == {"iso": EPOCH_ISO, "seconds": EPOCH_S}
        (body,), (site,), (access,), (samples,) = (scene[k] for k in
                                                   ("bodies", "sites", "access", "samples"))
        assert body["id"] == BODY and body["kind"] == "satellite"
        assert "ecef_km" not in body and "t_s" not in body        # the track is in the CZML
        assert set(body["elements"]) == {"sma_km", "ecc", "inc_deg", "raan_deg", "period_s",
                                         "perigee_alt_km", "apogee_alt_km"}
        np.testing.assert_allclose(scene["window_s"], 2 * body["period_s"], atol=2e-3)
        assert site == {"id": SITE, "label": "Washington DC", "lat_deg": 38.9, "lon_deg": -77.0,
                        "alt_km": 0.0, "mask_deg": 10.0}
        n = len(access["t_s"])
        assert n == len(access["elevation_deg"]) == len(access["azimuth_deg"]) \
            == len(access["range_km"]) > 100
        assert access["t_s"][0] == 0.0
        np.testing.assert_allclose(access["t_s"][-1], scene["window_s"], atol=1e-3)
        assert access["summary"]["passes"] == len(access["windows"])
        for window in access["windows"]:
            assert 0.0 <= window["rise_s"] < window["set_s"] <= scene["window_s"] + 1e-3
            assert window["peak_elevation_deg"] >= 10.0 - 1e-6
        assert len(samples["t_s"]) == len(samples["score"]) == len(samples["weight"]) == 48
        np.testing.assert_allclose(sum(samples["weight"]), 1.0, atol=1e-6)
        headline = read(out / "designs/solution.json")["headline"]
        np.testing.assert_allclose(float(np.dot(samples["weight"], samples["score"])), headline,
                                   atol=1e-6)


class TestScene:

    def packets(self, out, design="solution"):
        return read(out / f"designs/{design}.czml")

    def test_document_clock_runs_the_window_from_the_epoch(self, solved):
        _, _, out = solved
        document = self.packets(out)[0]
        assert document["id"] == "document"
        start, stop = document["clock"]["interval"].split("/")
        assert start == document["clock"]["currentTime"] == EPOCH_ISO
        window = read(out / "designs/solution.json")["scene"]["window_s"]
        seconds = (viewer.czml.instant(stop) - viewer.czml.instant(start)).total_seconds()
        np.testing.assert_allclose(seconds, window, atol=2e-3)

    def test_entities(self, solved):
        _, _, out = solved
        by_id = {p["id"]: p for p in self.packets(out)}
        assert list(by_id) == ["document", SITE, f"{SITE}/mask", BODY, f"{BODY}>{SITE}"]
        assert by_id[SITE]["position"] == {"cartographicDegrees": [-77.0, 38.9, 0.0]}
        mask = by_id[f"{SITE}/mask"]
        assert mask["parent"] == SITE
        length = mask["cylinder"]["length"]
        assert mask["position"]["cartographicDegrees"][2] == length / 2.0     # stands on the site
        np.testing.assert_allclose(mask["cylinder"]["topRadius"],
                                   length / math.tan(math.radians(10.0)), rtol=1e-9)
        assert mask["cylinder"]["bottomRadius"] == 0.0

    def test_track_is_earth_fixed_and_in_metres(self, solved):
        _, _, out = solved
        position = {p["id"]: p for p in self.packets(out)}[BODY]["position"]
        assert position["referenceFrame"] == "FIXED" and position["epoch"] == EPOCH_ISO
        samples = np.array(position["cartesian"]).reshape(-1, 4)
        assert samples[0, 0] == 0.0 and np.all(np.diff(samples[:, 0]) > 0.0)
        radius = np.linalg.norm(samples[:, 1:], axis=1)
        assert np.all((radius > 1000.0 * (R_EARTH + 190.0))
                      & (radius < 1000.0 * (R_EARTH + 1610.0)))

    def test_access_link_is_shown_exactly_in_the_visit_windows(self, solved):
        _, _, out = solved
        link = {p["id"]: p for p in self.packets(out)}[f"{BODY}>{SITE}"]
        assert link["polyline"]["positions"] == {
            "references": [f"{BODY}#position", f"{SITE}#position"]}
        show = link["polyline"]["show"]
        document = self.packets(out)[0]
        clock_start, clock_stop = document["clock"]["interval"].split("/")
        # A partition of the clock interval: no gap for CesiumJS to read as "shown".
        assert show[0]["interval"].split("/")[0] == clock_start
        assert show[-1]["interval"].split("/")[1] == clock_stop
        for before, after in zip(show, show[1:]):
            assert before["interval"].split("/")[1] == after["interval"].split("/")[0]
            assert before["boolean"] != after["boolean"]
        windows = read(out / "designs/solution.json")["scene"]["access"][0]["windows"]
        assert sum(piece["boolean"] for piece in show) == len(windows)
        assert set(link["properties"]) == {"elevation_deg", "range_km"}
        assert link["properties"]["range_km"]["epoch"] == EPOCH_ISO

    def test_designs_are_coloured_by_kind(self, solved):
        _, _, out = solved
        def colour(design):
            body = {p["id"]: p for p in self.packets(out, design)}[BODY]
            return body["point"]["color"]["rgba"]
        assert colour("initial") != colour("solution")


class TestWithoutResult:

    def test_a_compiled_problem_gives_the_initial_guess_only(self, tmp_path):
        viewer.export(tmp_path, dc_problem(n_samples=24, n_revs=1))
        manifest = read(tmp_path / "manifest.json")
        assert [d["id"] for d in manifest["designs"]] == ["initial"]
        assert manifest["default_design"] == "initial"
        assert read(tmp_path / "problem.json")["solver"] is None
        assert not (tmp_path / "designs/solution.json").exists()

    def test_default_headline_is_the_objective(self, tmp_path):
        viewer.export(tmp_path, dc_problem(n_samples=24, n_revs=1))
        entry = read(tmp_path / "manifest.json")["designs"][0]
        assert entry["headline"] == entry["objective"] < 0.0
        objective = read(tmp_path / "problem.json")["objective"]
        assert objective["headline"] == {"path": None, "label": "Objective", "sense": "minimize",
                                         "unit": "", "format": "number"}
        assert objective["formula"] is None

    def test_an_uncompiled_problem_is_refused(self, tmp_path):
        problem = Problem([Epoch(EPOCH_ISO), Scope("sat", [SiteCoverage(n_samples=8, n_revs=1)])],
                          verbose=False)
        with pytest.raises(RuntimeError, match="compile"):
            viewer.export(tmp_path, problem)


class TestIterates:

    def test_a_solve_that_did_not_record_writes_none(self, solved):
        _, result, out = solved
        assert result.iterates is None
        assert not (out / "iterates.json").exists()
        manifest = read(out / "manifest.json")
        assert iterate_ids(manifest) == []
        assert [d["iteration"] for d in manifest["designs"]] == [None, None]


    def test_the_iterates_between_the_ends_are_designs_of_their_own(self, recorded):
        _, result, out = recorded
        manifest = read(out / "manifest.json")
        last = len(result.iterates) - 1
        assert manifest["files"] == {"problem": "problem.json", "iterates": "iterates.json",
                                     "table": None}
        assert manifest["default_design"] == "solution"
        assert [d["id"] for d in manifest["designs"]] ==             ["initial", "solution"] + [f"iterate-{k:03d}" for k in range(1, last)]
        for k, entry in enumerate(manifest["designs"][2:], start=1):
            assert entry["kind"] == "iterate" and entry["iteration"] == k
            assert entry["label"] == f"Iterate {k}"
            assert (out / entry["czml"]).is_file()
            design = read(out / entry["data"])
            assert design["id"] == entry["id"] and design["iteration"] == k

    def test_the_log_file_is_the_solvers_record(self, recorded):
        problem, result, out = recorded
        log, data = result.iterates, read(out / "iterates.json")
        count = len(log)
        assert data["schema"] == viewer.SCHEMA and data["plugin"] == "ipopt"
        assert data["count"] == count == result.iterations + 1
        assert data["iteration"] == list(range(count))
        assert data["design"] ==             ["initial"] + [f"iterate-{k:03d}" for k in range(1, count - 1)] + ["solution"]
        assert data["tolerance"] == 1e-8                    # IPOPT's tol, the plugin default
        # Files keep 12 significant digits.
        np.testing.assert_allclose(data["objective"], log.f, rtol=1e-11)
        assert [v["path"] for v in data["variables"]] == problem.backend.variable_order()
        for column in data["variables"]:
            np.testing.assert_allclose(column["value"], log.variable(column["path"])[:, 0],
                                       rtol=1e-11)
            assert len(column["multiplier"]) == count
        assert [c["path"] for c in data["constraints"]] == ["sat/perigee_altitude",
                                                            "sat/apogee_altitude"]
        for column in data["constraints"]:
            np.testing.assert_allclose(column["value"], log.constraint(column["path"])[:, 0],
                                       rtol=1e-11)
            np.testing.assert_allclose(column["multiplier"],
                                       log.multiplier(column["path"])[:, 0], rtol=1e-11)
        for name in ("inf_pr", "inf_du", "mu"):
            np.testing.assert_allclose(data[name], getattr(log, name), rtol=1e-11)

    def test_the_headline_is_evaluated_at_every_iterate(self, recorded):
        _, result, out = recorded
        data = read(out / "iterates.json")
        # The cost is minus the watched coverage, so the two columns mirror each other.
        np.testing.assert_allclose(data["headline"], -result.iterates.f, rtol=1e-10)
        assert data["headline"][-1] > data["headline"][0] > 0.0
        # The design drawn for an iterate shows the same number, the two ends included.
        shown = {d["id"]: d["headline"] for d in read(out / "manifest.json")["designs"]}
        assert [shown[design] for design in data["design"]] == data["headline"]

    def test_violation_is_the_most_any_constraint_is_outside_its_bounds(self, recorded, tmp_path):
        problem, result, _ = recorded
        log = result.iterates
        perigee, apogee = problem.backend.constraints()
        g = log.g.copy()
        g[1, perigee.slice] = np.asarray(perigee.lb, dtype=float).reshape(-1) - 5.0
        g[2, perigee.slice] = np.asarray(perigee.lb, dtype=float).reshape(-1) - 5.0
        g[2, apogee.slice] = np.asarray(apogee.lb, dtype=float).reshape(-1) - 7.0
        shifted = replace(result, iterates=replace(log, g=g))
        viewer.export(tmp_path, problem, shifted, max_iterates=0)
        violation = read(tmp_path / "iterates.json")["violation"]
        assert violation[0] == 0.0 and min(violation) >= 0.0
        np.testing.assert_allclose(violation[1:3], [5.0, 7.0], rtol=1e-12)


    def test_an_interior_guess_is_iterate_0_and_is_not_drawn_twice(self, recorded):
        _, _, out = recorded
        assert read(out / "iterates.json")["design"][0] == "initial"
        assert read(out / "manifest.json")["designs"][0]["iteration"] == 0
        assert read(out / "designs/initial.json")["iteration"] == 0
        assert not (out / "designs/iterate-000.json").exists()

    def test_a_guess_on_its_bound_stays_as_declared_beside_the_solvers_start(self, tmp_path):
        problem = Problem([Plain()], verbose=False)
        problem.compile(overrides={"x": {"x0": 0.0}})        # the lower bound of [0, 4]
        result = problem.build(record=True).solve()
        viewer.export(tmp_path, problem, result)
        guess = read(tmp_path / "designs/initial.json")
        start = read(tmp_path / "designs/iterate-000.json")
        assert guess["variables"][0]["value"] == 0.0 and guess["iteration"] is None
        assert 0.0 < start["variables"][0]["value"] < 0.1    # IPOPT moved it inside
        assert start["label"] == "Iterate 0 (the solver's start)" and start["iteration"] == 0
        assert read(tmp_path / "iterates.json")["design"][0] == "iterate-000"


    def test_the_last_iterate_is_the_solution_and_is_not_drawn_twice(self, recorded):
        _, result, out = recorded
        last = len(result.iterates) - 1
        assert read(out / "iterates.json")["design"][last] == "solution"
        assert read(out / "manifest.json")["designs"][1]["iteration"] == last
        assert read(out / "designs/solution.json")["iteration"] == last
        assert not (out / f"designs/iterate-{last:03d}.json").exists()

    def test_iterates_have_a_colour_of_their_own(self, recorded):
        _, _, out = recorded
        def colour(design):
            body = {p["id"]: p for p in read(out / f"designs/{design}.czml")}[BODY]
            return body["point"]["color"]["rgba"]
        assert colour("iterate-001") not in (colour("initial"), colour("solution"))

    def test_without_a_headline_the_objective_is_the_number_watched(self, tmp_path):
        problem = dial_problem(Plain())
        viewer.export(tmp_path, problem, problem.build(record=True).solve())
        data = read(tmp_path / "iterates.json")
        assert data["headline"] == data["objective"] and data["count"] >= 2
        assert data["constraints"] == [] and data["violation"] == [0.0] * data["count"]

    def test_a_vector_keeps_its_elements_and_a_scalar_is_a_number(self, tmp_path):
        problem = Problem([Pair()], verbose=False)
        problem.compile()
        result = problem.build(record=True).solve()
        viewer.export(tmp_path, problem, result)
        (column,) = read(tmp_path / "iterates.json")["variables"]
        assert column["path"] == "x"
        np.testing.assert_allclose(column["value"], result.iterates.variable("x"),
                                   rtol=1e-11, atol=1e-12)
        np.testing.assert_allclose(column["value"][-1], [1.0, 2.0], atol=1e-6)
        # At the bound of 2 the slope of (x - 3)^2 is -2, which the multiplier balances.
        np.testing.assert_allclose(column["multiplier"][-1][1], 2.0, atol=1e-5)


class TestIterateLimit:

    def test_all_are_kept_up_to_the_limit(self):
        assert viewer._kept_iterates(5, 50) == [0, 1, 2, 3, 4]
        assert viewer._kept_iterates(50, 50) == list(range(50))
        assert viewer._kept_iterates(7, 0) == []

    def test_beyond_it_they_are_spread_evenly_and_keep_both_ends(self):
        assert viewer._kept_iterates(101, 5) == [0, 25, 50, 75, 100]
        assert viewer._kept_iterates(30, 2) == [0, 29]
        for count in range(3, 400, 7):
            for limit in (2, 3, 10, 50):
                kept = viewer._kept_iterates(count, limit)
                assert len(kept) == min(count, limit)
                assert kept[0] == 0 and kept[-1] == count - 1
                assert all(b > a for a, b in zip(kept, kept[1:]))


    def test_the_limit_thins_the_designs_and_not_the_log(self, recorded, tmp_path):
        problem, result, _ = recorded
        viewer.export(tmp_path, problem, result, max_iterates=3)
        count = len(result.iterates)
        middle = viewer._kept_iterates(count, 3)[1]
        ids = iterate_ids(read(tmp_path / "manifest.json"))
        assert ids == [f"iterate-{middle:03d}"]             # the ends are the two designs
        data = read(tmp_path / "iterates.json")
        assert data["count"] == count and len(data["objective"]) == count
        assert [d for d in data["design"] if d is not None] == ["initial", ids[0], "solution"]
        assert data["design"][1] is None
        assert sorted(p.stem for p in (tmp_path / "designs").glob("iterate-*.json")) == ids


    def test_zero_writes_the_log_and_no_iterate_designs(self, recorded, tmp_path):
        problem, result, _ = recorded
        viewer.export(tmp_path, problem, result, max_iterates=0)
        manifest = read(tmp_path / "manifest.json")
        assert [d["id"] for d in manifest["designs"]] == ["initial", "solution"]
        data = read(tmp_path / "iterates.json")
        count = len(result.iterates)
        assert data["count"] == count
        assert data["design"] == ["initial"] + [None] * (count - 2) + ["solution"]

    @pytest.mark.parametrize("limit", [1, -1, 2.5, True, "all"])
    def test_a_limit_that_cannot_keep_both_ends_is_refused(self, tmp_path, limit):
        with pytest.raises(ValueError, match="max_iterates"):
            viewer.export(tmp_path, dial_problem(Plain()), max_iterates=limit)

    def test_a_later_export_without_a_log_removes_the_old_one(self, recorded, tmp_path):
        problem, result, _ = recorded
        viewer.export(tmp_path, problem, result, max_iterates=2)
        assert (tmp_path / "iterates.json").is_file()
        viewer.export(tmp_path, problem)
        assert not (tmp_path / "iterates.json").exists()
        assert read(tmp_path / "manifest.json")["files"]["iterates"] is None
        assert sorted(p.name for p in (tmp_path / "designs").iterdir()) == ["initial.czml",
                                                                           "initial.json"]


class TestHooks:

    def test_no_hook_means_no_scene_but_the_problem_is_still_written(self, tmp_path):
        problem = dial_problem(Plain()).build()
        viewer.export(tmp_path, problem, problem.solve())
        manifest = read(tmp_path / "manifest.json")
        assert manifest["epoch"] is None
        assert [d["czml"] for d in manifest["designs"]] == [None, None]
        design = read(tmp_path / "designs/solution.json")
        assert design["scene"] is None
        np.testing.assert_allclose(design["values"]["x"], 2.0, atol=1e-6)
        assert not list((tmp_path / "designs").glob("*.czml"))
        row = read(tmp_path / "designs/initial.json")["variables"][0]
        assert (row["value"], row["at_lower"], row["at_upper"]) == (1.0, False, False)

    def test_sites_alone_need_no_epoch(self, tmp_path):
        scene = {"sites": [{"id": "pad", "label": "Pad", "lat_deg": 10.0, "lon_deg": 20.0,
                            "alt_km": 0.0}]}
        viewer.export(tmp_path, dial_problem(Dial(scene)))
        packets = read(tmp_path / "designs/initial.czml")
        assert [p["id"] for p in packets] == ["document", "pad"]       # no mask without mask_deg

    def test_the_hook_sees_the_design_values_by_path(self, tmp_path):
        seen = {}

        def scene(path, values):
            seen[path] = float(np.ravel(values["x"])[0])
            return {}

        problem = dial_problem(Dial(scene))
        viewer.export(tmp_path, problem)
        assert seen == {problem.builder.placed[0].path: 1.0}

    @pytest.mark.parametrize("scene, error, match", [
        (["not", "a", "dict"], TypeError, "expected a dict"),
        ({"satellites": []}, ValueError, "unknown key"),
        ({"bodies": [{"id": "b", "label": "b", "t_s": [0.0, 1.0],
                      "ecef_km": [[7000.0, 0.0, 0.0], [7000.0, 1.0, 0.0]]}], "window_s": 1.0},
         ValueError, "machina.astro.Epoch"),
        ({"sites": [{"id": "a", "label": "a", "lat_deg": 0.0, "lon_deg": 0.0},
                    {"id": "a", "label": "b", "lat_deg": 1.0, "lon_deg": 1.0}]},
         ValueError, "already used"),
        ({"epoch": {"seconds": 0.0, "iso": "2000-01-01T12:00:00Z"}, "window_s": 10.0,
          "access": [{"body": "ghost", "site": "pad", "t_s": [0.0, 10.0],
                      "elevation_deg": [0.0, 1.0], "range_km": [1.0, 2.0], "windows": []}]},
         ValueError, "names body 'ghost'"),
    ])
    def test_refusals(self, tmp_path, scene, error, match):
        with pytest.raises(error, match=match):
            viewer.export(tmp_path, dial_problem(Dial(scene)))

    def test_two_clock_origins_are_refused(self, tmp_path):
        first = Dial({"epoch": {"seconds": 0.0, "iso": "2000-01-01T12:00:00Z"}}, name="a")
        second = Dial({"epoch": {"seconds": 60.0, "iso": "2000-01-01T12:01:00Z"}}, name="b")
        problem = Problem([Scope("one", [first]), Scope("two", [second])], verbose=False)
        problem.compile()
        with pytest.raises(ValueError, match="one clock origin"):
            viewer.export(tmp_path, problem)


class TestOptions:

    def test_headline_must_name_one_number_of_the_problem(self, tmp_path):
        problem = dial_problem(Plain())
        with pytest.raises(ValueError, match="not a quantity or signal"):
            viewer.export(tmp_path, problem, headline={"path": "nope"})
        with pytest.raises(ValueError, match="'minimize' or 'maximize'"):
            viewer.export(tmp_path, problem, headline={"path": "x", "sense": "up"})
        with pytest.raises(ValueError, match="headline takes"):
            viewer.export(tmp_path, problem, headline={"path": "x", "colour": "red"})
        with pytest.raises(ValueError, match="'number' or 'percent'"):
            viewer.export(tmp_path, problem, headline={"path": "x", "format": "ratio"})

    def test_models_are_copied_and_assigned_by_role(self, tmp_path):
        files = {}
        for name in ("sat.glb", "start.glb", "dish.glb"):
            files[name] = tmp_path / name
            files[name].write_bytes(b"glTF" + name.encode())
        out = tmp_path / "bundle"
        problem = dc_problem(n_samples=24, n_revs=1).build()
        viewer.export(out, problem, problem.solve(), models={
            "satellite": files["sat.glb"], "satellite:initial": files["start.glb"],
            "site": files["dish.glb"]})
        assert read(out / "manifest.json")["models"] == {
            "satellite": "models/sat.glb", "satellite:initial": "models/start.glb",
            "site": "models/dish.glb"}
        assert (out / "models/start.glb").read_bytes() == b"glTFstart.glb"

        def uri(design, entity):
            packets = {p["id"]: p for p in read(out / f"designs/{design}.czml")}
            return packets[entity]["model"]["gltf"]
        assert uri("initial", BODY) == "../models/start.glb"
        assert uri("solution", BODY) == "../models/sat.glb"
        assert uri("solution", SITE) == "../models/dish.glb"

    def test_a_models_uri_leads_from_the_czml_that_names_it_to_the_copied_file(self, tmp_path):
        # CesiumJS resolves a uri in a CZML file against that file's address. A uri written
        # from the bundle folder ("models/sat.glb") asks for designs/models/sat.glb: a 404
        # and a globe with no models, which is what the first export with models gave.
        source = tmp_path / "sat.glb"
        source.write_bytes(b"glTF")
        out = tmp_path / "bundle"
        problem = dc_problem(n_samples=24, n_revs=1).build(record=True)
        viewer.export(out, problem, problem.solve(), models={"satellite": source, "site": source})
        named = 0
        for entry in read(out / "manifest.json")["designs"]:
            for packet in read(out / entry["czml"]):
                if "model" in packet:
                    target = (out / entry["czml"]).parent / packet["model"]["gltf"]
                    assert target.resolve() == (out / "models/sat.glb").resolve(), entry["id"]
                    named += 1
        assert named >= 2 * len(read(out / "manifest.json")["designs"]) > 4

    def test_a_missing_model_is_refused(self, tmp_path):
        with pytest.raises(FileNotFoundError, match="does not exist"):
            viewer.export(tmp_path, dial_problem(Plain()),
                          models={"satellite": tmp_path / "absent.glb"})

    def test_token_is_in_config_js_and_nowhere_else(self, solved):
        _, _, out = solved
        holders = sorted(p.relative_to(out).as_posix() for p in out.rglob("*")
                         if p.is_file() and TOKEN.encode() in p.read_bytes())
        assert holders == ["config.js"]
        assert (out / "config.js").read_text(encoding="utf-8") == \
            f'window.MACHINA_CONFIG = {{"ionToken": "{TOKEN}"}};\n'

    def test_without_a_token_the_page_is_told_so(self, tmp_path, capsys):
        viewer.export(tmp_path, dial_problem(Plain()))
        assert (tmp_path / "config.js").read_text(encoding="utf-8") == \
            'window.MACHINA_CONFIG = {"ionToken": ""};\n'
        assert "CESIUM_ION_TOKEN" in capsys.readouterr().err

    def test_stale_designs_are_removed_and_other_files_kept(self, tmp_path):
        (tmp_path / "designs").mkdir()
        (tmp_path / "designs/iter-0007.json").write_text("{}", encoding="utf-8")
        (tmp_path / "designs/iter-0007.czml").write_text("[]", encoding="utf-8")
        (tmp_path / "designs/notes.txt").write_text("mine", encoding="utf-8")
        viewer.export(tmp_path, dial_problem(Plain()))
        assert sorted(p.name for p in (tmp_path / "designs").iterdir()) == ["initial.json",
                                                                           "notes.txt"]

    def test_the_page_is_copied_beside_the_bundle(self, tmp_path):
        viewer.export(tmp_path, dial_problem(Plain()))
        for source in viewer.PAGE_DIR.iterdir():
            if source.is_file():
                assert (tmp_path / source.name).read_bytes() == source.read_bytes()


class TestIonToken:

    def test_environment_wins_and_is_stripped(self, tmp_path):
        (tmp_path / ".env").write_text("CESIUM_ION_TOKEN=from-file\n", encoding="utf-8")
        assert viewer.ion_token(tmp_path / ".env", environ={"CESIUM_ION_TOKEN": " abc "}) == "abc"

    def test_file_allows_comments_export_and_quotes(self, tmp_path):
        env = tmp_path / ".env"
        env.write_text("# machina\n\nMPLBACKEND=Agg\nexport CESIUM_ION_TOKEN='tok'\n",
                       encoding="utf-8")
        assert viewer.ion_token(env, environ={}) == "tok"

    def test_blank_commented_or_missing_token_is_none(self, tmp_path):
        env = tmp_path / ".env"
        env.write_text("#CESIUM_ION_TOKEN=\nCESIUM_ION_TOKEN=\n", encoding="utf-8")
        assert viewer.ion_token(env, environ={}) is None
        assert viewer.ion_token(tmp_path / "absent", environ={}) is None
        assert viewer.ion_token(env, environ={"CESIUM_ION_TOKEN": "  "}) is None


class TestServe:
    """The local server behind show() and ``python -m machina.viz.viewer``."""

    def fetch(self, server, name):
        import threading
        import urllib.request
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            url = f"http://127.0.0.1:{server.server_address[1]}/{name}"
            with urllib.request.urlopen(url, timeout=10) as response:
                return response.headers, response.read()
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=10)

    def test_modules_are_served_as_javascript(self, solved):
        _, _, out = solved
        headers, body = self.fetch(viewer._server(out), "app.js")
        assert headers["Content-Type"].startswith("text/javascript")
        assert body == (out / "app.js").read_bytes()
        assert headers["Cache-Control"] is None

    def test_live_page_serves_the_package_source_but_not_the_token(self, solved):
        _, _, out = solved
        stale = out / "chart.js"
        original = stale.read_bytes()
        stale.write_bytes(b"// an old copy")
        try:
            headers, body = self.fetch(viewer._server(out, live_page=True), "chart.js")
            assert body == (viewer.PAGE_DIR / "chart.js").read_bytes()
            assert headers["Cache-Control"] == "no-store"
            _, config = self.fetch(viewer._server(out, live_page=True), "config.js")
            assert TOKEN.encode() in config
            _, manifest = self.fetch(viewer._server(out, live_page=True), "manifest.json")
            assert manifest == (out / "manifest.json").read_bytes()
        finally:
            stale.write_bytes(original)

    def test_a_folder_without_a_bundle_is_refused(self, tmp_path):
        with pytest.raises(FileNotFoundError, match="manifest.json"):
            viewer._server(tmp_path)


EXPORT_IN_A_FRESH_PROCESS = """
import math, sys
from machina.astro import Epoch, SiteCoverage
from machina.compiler import Problem
from machina.model import Scope
from machina.viz import viewer
problem = Problem([Epoch("2026-12-08T00:00:00Z"),
                   Scope("sat", [SiteCoverage(n_samples=48, n_revs=2, site_name="DC")])],
                  verbose=False)
problem.compile(overrides={"sat/h": {"x0": 0.3}, "sat/k": {"x0": -0.4}})
problem.add_cost(-problem.expr("sat/coverage_total").symbol, name="neg_coverage")
viewer.export(sys.argv[1], problem, title="bytes", token="t")
"""


class TestBytes:

    def test_two_processes_write_the_same_bytes(self, tmp_path):
        # Different hash seeds, as in the determinism gate: an ordering that leaned on a set
        # would differ between the two.
        for name, seed in (("a", "1"), ("b", "2")):
            env = dict(os.environ, PYTHONHASHSEED=seed,
                       PYTHONPATH=str(SRC) + os.pathsep + os.environ.get("PYTHONPATH", ""))
            run = subprocess.run([sys.executable, "-c", EXPORT_IN_A_FRESH_PROCESS,
                                  str(tmp_path / name)], capture_output=True, text=True, env=env)
            assert run.returncode == 0, run.stderr

        def files(name):
            root = tmp_path / name
            return {p.relative_to(root).as_posix(): p.read_bytes()
                    for p in sorted(root.rglob("*")) if p.is_file()}
        first, second = files("a"), files("b")
        assert list(first) == list(second) and "designs/initial.czml" in first
        for name in first:
            assert first[name] == second[name], f"{name} differs between two processes"

    def test_files_use_lf_and_carry_no_machine_detail(self, solved):
        _, _, out = solved
        for path in [out / "manifest.json", out / "problem.json", out / "config.js",
                     *sorted((out / "designs").iterdir())]:
            data = path.read_bytes()
            assert b"\r" not in data and data.endswith(b"\n"), path.name
            text = data.decode("utf-8")
            assert str(out) not in text and "127.0.0.1" not in text, path.name
            assert "t_wall" not in text, path.name

    def test_plain_numbers(self):
        plain = viewer._plain
        assert plain(np.array([math.inf])) is None and plain(float("nan")) is None
        assert plain(np.array([2.5])) == 2.5                       # a scalar quantity
        assert plain(np.array([[1.0, 2.0], [3.0, 4.0]])) == [[1.0, 2.0], [3.0, 4.0]]
        assert plain(-0.0) == 0.0 and math.copysign(1.0, plain(-0.0)) == 1.0
        assert plain(1.23456789012345e-8) == 1.23456789012e-8      # digits, not decimals
        assert plain(np.array([True, False])) == [True, False]
        with pytest.raises(TypeError, match="cannot write"):
            plain(object())

    def test_scene_numbers_are_rounded_by_unit(self):
        tidy = viewer._tidy
        assert tidy("t_s", np.array([1.23456789, 2.0])) == [1.235, 2.0]
        assert tidy("elevation_deg", 10.123456789) == 10.1235
        assert tidy("range_km", [1000.123456]) == [1000.123]       # a series stays a list
        assert tidy("windows", [{"rise_s": 1.00049, "open_start": np.bool_(True)}]) == \
            [{"rise_s": 1.0, "open_start": True}]
        assert tidy("score", 0.123456789012345) == 0.123456789
        assert tidy("passes", 9) == 9 and tidy("label", "DC") == "DC" and tidy("x", None) is None


class TestImports:

    def test_the_viewer_loads_no_pack(self):
        env = dict(os.environ, PYTHONPATH=str(SRC) + os.pathsep + os.environ.get("PYTHONPATH", ""))
        run = subprocess.run(
            [sys.executable, "-c", "import machina.viz.viewer, sys; print(sorted(sys.modules))"],
            capture_output=True, text=True, env=env)
        assert run.returncode == 0, run.stderr
        modules = run.stdout
        assert "'machina.viz.viewer'" in modules
        for name in ("machina.astro", "machina.swapc", "machina.rigid", "machina.aero",
                     "machina.study", "machina.viz.graph", "networkx", "matplotlib", "pandas"):
            assert f"'{name}'" not in modules, (
                f"`import machina.viz.viewer` loaded {name}; the viewer asks components for "
                f"their scene and names no pack (src/machina/viz/viewer.py)")

    def test_the_czml_writer_does_not_import_the_viewer(self):
        env = dict(os.environ, PYTHONPATH=str(SRC) + os.pathsep + os.environ.get("PYTHONPATH", ""))
        run = subprocess.run(
            [sys.executable, "-c", "import machina.viz.czml, sys; print(sorted(sys.modules))"],
            capture_output=True, text=True, env=env)
        assert run.returncode == 0, run.stderr
        assert "'machina.viz.viewer'" not in run.stdout
