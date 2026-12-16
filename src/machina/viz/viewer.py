"""
machina.viz.viewer -- one window on a problem: the bundle a browser page reads.

:func:`export` writes a folder of static files (the *bundle*) from a compiled
``Problem`` and, when there is one, its ``SolutionResult``; :func:`show`
exports, serves the folder on a free local port and opens the browser;
:func:`serve` (``python -m machina.viz.viewer FOLDER``) serves a folder
already written. The same folder is what a static host (GitHub Pages) serves.
:func:`ion_token` reads the Cesium ion token from the environment or a ``.env``
file; without one the page still loads, without ion imagery and terrain.

A bundle holds one **design** per point in decision space worth looking at:
the initial guess, the solution and, when the solve recorded them
(``problem.build(record=True)``), the iterates the solver went through on the
way. Each design is a complete scene, so the page shows any of them the same
way.

=====================  =======================================================
``manifest.json``      title, epoch, the list of designs, the model files
``problem.json``       what is solved: objective, variables, parameters and
                       constraints with units, bounds and documentation
``designs/<id>.json``  one design: values, constraint activity, and the scene's
                       analysis (elevation series, visit windows, the points
                       the objective was evaluated at)
``designs/<id>.czml``  the same design as a CesiumJS scene: clock, sites,
                       tracks in the Earth-fixed frame, access links
``iterates.json``      a recorded solve only: every iterate as columns
                       (objective, headline, variables, constraints,
                       multipliers, the solver's own convergence measures) and
                       which of them has a design
``config.js``          the Cesium ion token; generated, never committed
=====================  =======================================================

**Who knows what.** This module knows problems, results and CZML; it knows no
orbit. What a design looks like comes from the components: one that defines
``viz_scene(path, values) -> dict`` is asked for its part of the scene (found
by ``getattr``, like ``check_wiring``), with ``values`` every quantity and
signal of the design by instance path. So this module imports no pack, and a
problem whose components define no hook still gets its problem and design
files, without a scene.

The scene a hook returns is plain data in display units. Every key is
optional, and lists from several components are concatenated in component
order:

``epoch``     ``{"seconds", "iso"}``: where the scene's clock starts
``window_s``  how long the scene runs from the epoch
``bodies``    moving things: ``id``, ``label``, ``kind``, ``t_s`` (n),
              ``ecef_km`` (n, 3), optional ``period_s`` and ``elements``
``sites``     fixed things: ``id``, ``label``, ``lat_deg``, ``lon_deg``,
              ``alt_km``, optional ``mask_deg``
``access``    one body seen from one site: ``body``, ``site``, ``t_s``,
              ``elevation_deg``, ``azimuth_deg``, ``range_km``, ``windows``
              (each with ``rise_s`` and ``set_s``), ``summary``
``samples``   the points an objective was evaluated at: ``body``, ``site``,
              ``t_s``, ``elevation_deg``, ``score``, ``weight``

Every number in a bundle comes from Python; the page computes nothing the
analysis reports. Files are byte-stable: sorted keys, rounded floats, LF, no
timestamp, port or absolute path, and non-finite numbers written as ``null``.
"""

import json
import math
import os
import posixpath
import shutil
import sys
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import casadi as ca
import numpy as np

from machina.viz import czml

__all__ = ["export", "show", "serve", "ion_token", "SCHEMA", "PAGE_DIR", "TOKEN_VARIABLE"]

SCHEMA = 1
PAGE_DIR = Path(__file__).with_name("viewer_page")
TOKEN_VARIABLE = "CESIUM_ION_TOKEN"
ACTIVE_TOL = 1e-6          # the rule of SolutionResult.constraint()
MASK_CONE_HEIGHT_M = 400e3
SECONDS_PER_LOOP = 30.0    # wall-clock seconds one orbit (or the whole window) takes to play

_COLORS = {
    "initial": (255, 165, 0, 255),
    "solution": (0, 255, 255, 255),
    "iterate": (190, 160, 255, 255),
    "site": (255, 255, 0, 255),
    "mask": (255, 255, 0, 40),
    "link": (0, 255, 0, 255),
}
# Decimals kept for a number of the scene, by the unit suffix of its key.
_DECIMALS = (("_s", 3), ("_deg", 4), ("_km", 3))
_OTHER_DIGITS = 9          # significant digits for scene numbers without a unit suffix
_SCENE_LISTS = ("bodies", "sites", "access", "samples")
_MIME = {".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8",
         ".json": "application/json", ".czml": "application/json",
         ".css": "text/css; charset=utf-8", ".glb": "model/gltf-binary",
         ".gltf": "model/gltf+json", ".png": "image/png", ".svg": "image/svg+xml"}


# ---------------------------------------------------------------------------
# Public
# ---------------------------------------------------------------------------

def export(out_dir, problem, result=None, *, title="machina design", statement="",
           formula=None, headline=None, models=None, token=None, max_iterates=50) -> Path:
    """Write the bundle for ``problem`` into ``out_dir``; returns the path of the page.

    ``result`` is the ``SolutionResult`` of ``problem.solve()``; without one
    the bundle holds the initial guess only (the problem needs ``compile()``,
    not ``build()``). ``statement`` says in a sentence what is being solved
    and ``formula`` writes the objective as one line of text. ``headline``
    names the one number a reader should watch, ``{"path":
    "sat/coverage_total", "label": "Time in view", "sense": "maximize",
    "unit": "of the window", "format": "percent"}`` (``format`` is
    ``"number"`` or ``"percent"``); by default it is the objective itself.
    ``models`` maps a role to a glTF file to copy: a body's or
    site's ``kind`` (``"satellite"``, ``"site"``), optionally narrowed to one
    design kind (``"satellite:initial"``). ``token`` is the Cesium ion token,
    or ``None`` for a page without ion imagery and terrain.

    A result of a problem built with ``build(record=True)`` carries the
    solver's iterates (``result.iterates``). ``iterates.json`` then lists
    every one of them, and each also becomes a design of kind ``"iterate"``
    (``iterate-001``, ...) after the initial guess and the solution. An
    iterate that is one of those two points exactly is not written twice:
    iterate 0 is normally the initial guess and the last iterate of a
    converged solve is the solution, and that design then carries the
    iterate's number as its ``iteration``. A design is a whole scene (about
    0.75 MB for a day of one satellite), so at most ``max_iterates`` iterates
    are drawn: past that they are thinned evenly, the first and the last
    always kept. ``max_iterates=0`` writes ``iterates.json`` and no iterate
    designs.

    ``out_dir/designs`` belongs to the bundle: design files left there by an
    earlier export are removed first.
    """
    if not getattr(problem, "is_compiled", False):
        raise RuntimeError(
            "viewer.export: the problem is not compiled. Call problem.compile() first (and "
            "build() and solve() for a solution); the viewer reads the backend's records")
    whole = isinstance(max_iterates, int) and not isinstance(max_iterates, bool)
    if not whole or max_iterates < 0 or max_iterates == 1:
        raise ValueError(
            f"viewer.export: max_iterates is 0 (no iterate designs) or a whole number of 2 or "
            f"more (the first and the last iterate are always kept); got {max_iterates!r}")
    backend = problem.backend
    out = Path(out_dir)
    (out / "designs").mkdir(parents=True, exist_ok=True)
    for stale in sorted((out / "designs").iterdir()):
        if stale.is_file() and stale.suffix in (".json", ".czml"):
            stale.unlink()

    model_uris = _copy_models(out, models)
    nlp = _nlp_evaluator(backend)
    headline = _headline(headline)

    entries, epoch = [], None
    for point in _design_points(backend, result, max_iterates):
        values = problem.evaluate(SimpleNamespace(x_opt=point["x"], p_opt=point["p"]))
        objective, g = nlp(point["x"], point["p"])
        scene = _collect_scene(problem, values)
        if scene["epoch"] is not None:
            if epoch is not None and scene["epoch"] != epoch:
                raise ValueError(
                    f"viewer.export: design {point['id']!r} has epoch {scene['epoch']}, the "
                    f"designs before it {epoch}. One bundle shows one epoch")
            epoch = scene["epoch"]
        watched = _watched(headline, values, objective)

        czml_name = None
        if scene["bodies"] or scene["sites"]:
            czml_name = f"designs/{point['id']}.czml"
            # CesiumJS resolves a uri inside a CZML file against that file's own address,
            # not the page's, so the models are named from designs/: "../models/sat.glb".
            beside = posixpath.dirname(czml_name)
            from_czml = {role: posixpath.relpath(uri, beside)
                         for role, uri in model_uris.items()}
            czml.write(_scene_packets(scene, f"{title}: {point['label']}", point["kind"],
                                      from_czml), out / czml_name)
        _write_json(out / f"designs/{point['id']}.json", {
            "schema": SCHEMA, "id": point["id"], "label": point["label"], "kind": point["kind"],
            "iteration": point.get("iteration"),
            "objective": objective, "headline": watched,
            "variables": _variable_rows(backend, point),
            "parameters": [{"path": name, "value": point["p"][name]}
                           for name in backend.parameter_order()],
            "constraints": _constraint_rows(backend, g, point.get("lam_g")),
            "values": dict(values),
            "scene": _scene_json(scene),
        }, compact=True)
        entries.append({"id": point["id"], "label": point["label"], "kind": point["kind"],
                        "iteration": point.get("iteration"), "objective": objective,
                        "headline": watched, "window_s": _tidy("window_s", scene["window_s"]),
                        "czml": czml_name, "data": f"designs/{point['id']}.json"})

    iterates_name = None
    if result is not None and result.iterates is not None:
        iterates_name = "iterates.json"
        _write_json(out / iterates_name, _iterates_json(problem, result, headline, entries),
                    compact=True)
    elif (out / "iterates.json").is_file():
        (out / "iterates.json").unlink()      # left by an earlier, recorded export

    _write_json(out / "problem.json",
                _problem_json(problem, result, statement, formula, headline))
    _write_json(out / "manifest.json", {
        "schema": SCHEMA, "title": str(title), "statement": str(statement),
        "generator": "machina.viz.viewer",
        "epoch": epoch,
        "default_design": "initial" if result is None else "solution",
        "designs": entries,
        "files": {"problem": "problem.json", "iterates": iterates_name, "table": None},
        "models": model_uris,
    })
    return _write_page(out, token)


def show(problem, result=None, *, out_dir="build/viewer", port=0, open_browser=True,
         token=None, **export_options) -> None:
    """Export the bundle, serve it on ``127.0.0.1`` and open the browser; Ctrl-C stops it.

    ``port=0`` takes a free port. The token is ``token``, else
    ``CESIUM_ION_TOKEN`` from the environment or ``.env``
    (:func:`ion_token`). Remaining keywords go to
    :func:`export`.
    """
    page = export(out_dir, problem, result, token=token or ion_token(), **export_options)
    serve(page.parent, port=port, open_browser=open_browser)


def serve(folder, *, port=0, open_browser=True, live_page=False) -> None:
    """Serve a bundle already written to ``folder`` on ``127.0.0.1``; Ctrl-C stops it.

    The same as ``python -m machina.viz.viewer FOLDER``. Unlike ``python -m
    http.server`` it sends the MIME types a browser insists on for ES modules
    whatever the machine's own table says. ``live_page`` serves the page's
    files from this package instead of the copies in the folder, uncached, so
    an edit to the page shows on reload without another export.
    """
    import webbrowser

    server = _server(folder, port, live_page)
    url = f"http://127.0.0.1:{server.server_address[1]}/index.html"
    print(f"machina.viz.viewer: serving {folder} at {url} (Ctrl-C to stop)", flush=True)
    if open_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


def ion_token(env_path=".env", *, environ=None):
    """The Cesium ion token, from ``environ`` first and then from the ``.env`` file; else ``None``.

    The file is read as ``KEY=VALUE`` lines; comments, blank lines, a leading
    ``export`` and surrounding quotes are allowed. The value is returned, never
    logged.
    """
    environ = os.environ if environ is None else environ
    value = (environ.get(TOKEN_VARIABLE) or "").strip()
    if value:
        return value
    env_file = Path(env_path)
    if not env_file.is_file():
        return None
    for raw in env_file.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export "):].strip()
        key, sep, val = line.partition("=")
        if sep and key.strip() == TOKEN_VARIABLE:
            val = val.strip().strip("'\"")
            if val:
                return val
    return None


def _server(folder, port=0, live_page=False):
    """The HTTP server of :func:`serve`, bound but not yet serving."""
    from functools import partial
    from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

    root = Path(folder).resolve()
    if not (root / "manifest.json").is_file():
        raise FileNotFoundError(
            f"viewer.serve: {folder} holds no manifest.json. Write a bundle there first with "
            f"viewer.export(), or call viewer.show()")

    class Handler(SimpleHTTPRequestHandler):
        # Python's table comes from the Windows registry, which can serve .js as text/plain;
        # a browser then refuses the page's ES modules.
        extensions_map = {**SimpleHTTPRequestHandler.extensions_map, **_MIME}

        def translate_path(self, path):
            local = Path(super().translate_path(path))
            page_file = PAGE_DIR / local.name
            if (live_page and local.parent == root and local.name != "config.js"
                    and page_file.is_file()):
                return str(page_file)
            return str(local)

        def end_headers(self):
            if live_page:
                self.send_header("Cache-Control", "no-store")
            super().end_headers()

        def log_message(self, *args):   # one line per request is noise here
            pass

    return ThreadingHTTPServer(("127.0.0.1", int(port)), partial(Handler, directory=str(root)))


# ---------------------------------------------------------------------------
# Designs: the points shown, and the problem evaluated at them
# ---------------------------------------------------------------------------

def _kept_iterates(count: int, limit: int) -> list:
    """Which of ``count`` iterates get a design: all of them up to ``limit``, else ``limit``
    of them spread evenly, the first and the last always among them."""
    if limit == 0:
        return []
    if count <= limit:
        return list(range(count))
    # The step is above 1 here, so no two of these round to the same iterate.
    return [math.floor(i * (count - 1) / (limit - 1) + 0.5) for i in range(limit)]


def _design_points(backend, result, max_iterates=0) -> list:
    """The initial guess, then the solution when there is one, then the recorded iterates."""
    names = backend.variable_order()
    initial_x = {name: np.array(backend.initial_guess(name), dtype=float) for name in names}
    if result is None:
        p = {}
        for name in backend.parameter_order():
            value = backend.parameter_value(name)
            if value is None:
                raise ValueError(
                    f"viewer.export: parameter {name!r} has no value and there is no result "
                    f"to take one from. Give it a value (compile(values=...)) or pass the "
                    f"result of solve()")
            p[name] = np.array(value, dtype=float)
        return [{"id": "initial", "label": "Initial guess", "kind": "initial", "x": initial_x,
                 "p": p}]
    p = {name: np.array(result.p_opt[name], dtype=float) for name in backend.parameter_order()}
    points = [
        {"id": "initial", "label": "Initial guess", "kind": "initial", "x": initial_x, "p": p},
        {"id": "solution", "label": "Solution", "kind": "solution",
         "x": {name: np.array(result.x_opt[name], dtype=float) for name in names}, "p": p,
         "lam_x": np.asarray(result.lam_x, dtype=float).reshape(-1),
         "lam_g": np.asarray(result.lam_g, dtype=float).reshape(-1)},
    ]
    log = result.iterates
    if log is not None:
        # Iterate 0 is the initial guess unless the solver moved it (IPOPT pushes a guess that
        # sits on a bound inside), and the last iterate of a converged solve is the solution.
        # Where the numbers are exactly equal, that design stands for the iterate and carries
        # its number. Where they are not, the iterate gets a design of its own below, and
        # "Initial guess" stays the point the problem declares.
        last = len(log) - 1
        ends = {}
        if np.array_equal(log.x[0], _flat(initial_x, names)):
            ends[0] = points[0]
        if np.array_equal(log.x[last], _flat(points[1]["x"], names)):
            ends[last] = points[1]       # second, so a log of one iterate is the solution
        for k, point in ends.items():
            point["iteration"] = k
        width = max(3, len(str(last)))
        for k in _kept_iterates(len(log), max_iterates):
            if k in ends:
                continue
            points.append({
                "id": f"iterate-{k:0{width}d}",
                "label": "Iterate 0 (the solver's start)" if k == 0 else f"Iterate {k}",
                "kind": "iterate", "iteration": k, "x": log.point(k), "p": p,
                "lam_x": log.lam_x[k], "lam_g": log.lam_g[k]})
    return points


def _iterates_json(problem, result, headline, entries) -> dict:
    """``iterates.json``: the whole log of a recorded solve, one entry per iterate in every list.

    ``objective``, the variables, the constraints and the multipliers are the solver's own
    record (``result.iterates``, physical units). ``headline`` is the watched quantity
    evaluated at each iterate and ``violation`` the largest amount any constraint is outside
    its bounds there, in that constraint's units. ``inf_pr``, ``inf_du`` and ``mu`` are the
    solver's convergence measures in the units it works in (``null`` when the plugin reports
    none) and ``tolerance`` the level the first two have to come under (``null`` when the
    plugin has no such number). ``design`` is the id of the design drawn for the iterate:
    ``initial`` or ``solution`` at an end that is exactly that point, an ``iterate-...`` id
    otherwise, ``null`` for an iterate that was thinned out. A scalar's entry is a number, a
    vector's a list.
    """
    backend, log = problem.backend, result.iterates
    count = len(log)
    p = {name: np.array(result.p_opt[name], dtype=float) for name in backend.parameter_order()}
    drawn = {entry["iteration"]: entry["id"] for entry in entries
             if entry["iteration"] is not None}

    watched, violation = [], []
    constraints = backend.constraints()
    for k in range(count):
        if headline["path"] is None:
            watched.append(float(log.f[k]))
        else:
            values = problem.evaluate(SimpleNamespace(x_opt=log.point(k), p_opt=p))
            watched.append(_watched(headline, values, float(log.f[k])))
        worst = 0.0
        for record in constraints:
            value = log.g[k, record.slice]
            lb, ub = (np.asarray(b, dtype=float).reshape(-1) for b in (record.lb, record.ub))
            worst = max(worst, float(np.max(np.maximum(lb - value, value - ub), initial=0.0)))
        violation.append(worst)

    def rows(block):
        return [np.array(row, dtype=float) for row in block]

    def column(values):
        return None if values is None else [float(v) for v in values]

    return {
        "schema": SCHEMA, "plugin": log.plugin, "count": count,
        "iteration": list(range(count)),
        "design": [drawn.get(k) for k in range(count)],
        "objective": column(log.f), "headline": watched, "violation": violation,
        "inf_pr": column(log.inf_pr), "inf_du": column(log.inf_du), "mu": column(log.mu),
        "tolerance": log.tolerance,
        "variables": [{"path": r.name, "value": rows(log.x[:, r.slice]),
                       "multiplier": rows(log.lam_x[:, r.slice])} for r in backend.variables()],
        "constraints": [{"path": r.name, "value": rows(log.g[:, r.slice]),
                         "multiplier": rows(log.lam_g[:, r.slice])} for r in constraints],
    }


def _flat(by_name: dict, order: list) -> np.ndarray:
    """A backend vector, column-major, from by-name values."""
    return np.concatenate([np.asarray(by_name[name], dtype=float).ravel(order="F")
                           for name in order])


def _nlp_evaluator(backend):
    """``(x by name, p by name) -> (objective, constraint vector)``, in physical units."""
    expressions = backend.nlp_expressions()
    x_order, p_order = backend.variable_order(), backend.parameter_order()
    symbols = [expressions["x"]] + ([expressions["p"]] if p_order else [])
    function = ca.Function("viewer_nlp", symbols, [expressions["f"], expressions["g"]])

    def evaluate(x, p):
        numbers = [ca.DM(_flat(x, x_order))] + ([ca.DM(_flat(p, p_order))] if p_order else [])
        f, g = function.call(numbers)
        return float(f), np.asarray(g.full(), dtype=float).reshape(-1)

    return evaluate


def _at_bounds(value, lb, ub) -> tuple:
    """Per element: sits on (or beyond) a finite lower bound, a finite upper bound."""
    with np.errstate(invalid="ignore"):
        lower = np.isfinite(lb) & (value <= lb + ACTIVE_TOL * np.maximum(1.0, np.abs(lb)))
        upper = np.isfinite(ub) & (value >= ub - ACTIVE_TOL * np.maximum(1.0, np.abs(ub)))
    return lower, upper


def _variable_rows(backend, point) -> list:
    lam = point.get("lam_x")
    rows = []
    for record in backend.variables():
        value = np.asarray(point["x"][record.name], dtype=float).ravel(order="F")
        lb, ub = (np.asarray(b, dtype=float).ravel(order="F") for b in (record.lb, record.ub))
        lower, upper = _at_bounds(value, lb, ub)
        rows.append({
            "path": record.name, "value": value, "at_lower": lower, "at_upper": upper,
            "multiplier": None if lam is None else lam[record.slice],
        })
    return rows


def _constraint_rows(backend, g, lam_g) -> list:
    rows = []
    for record in backend.constraints():
        value = g[record.slice]
        lb, ub = (np.asarray(b, dtype=float).reshape(-1) for b in (record.lb, record.ub))
        lower, upper = _at_bounds(value, lb, ub)
        rows.append({
            "path": record.name, "value": value, "active": lower | upper,
            "violation": np.maximum(0.0, np.maximum(lb - value, value - ub)),
            "multiplier": None if lam_g is None else lam_g[record.slice],
        })
    return rows


def _headline(headline) -> dict:
    if headline is None:
        return {"path": None, "label": "Objective", "sense": "minimize", "unit": "",
                "format": "number"}
    unknown = sorted(set(headline) - {"path", "label", "sense", "unit", "format"})
    if unknown or "path" not in headline:
        raise ValueError(
            f"viewer.export: headline takes 'path' and optionally 'label', 'sense', 'unit' and "
            f"'format'; got {sorted(headline)}")
    number_format = headline.get("format", "number")
    if number_format not in ("number", "percent"):
        raise ValueError(
            f"viewer.export: headline format is 'number' or 'percent', got {number_format!r}")
    sense = headline.get("sense", "minimize")
    if sense not in ("minimize", "maximize"):
        raise ValueError(
            f"viewer.export: headline sense is 'minimize' or 'maximize', got {sense!r}")
    return {"path": str(headline["path"]), "label": str(headline.get("label", headline["path"])),
            "sense": sense, "unit": str(headline.get("unit", "")), "format": number_format}


def _watched(headline, values, objective) -> float:
    if headline["path"] is None:
        return objective
    if headline["path"] not in values:
        raise ValueError(
            f"viewer.export: headline path {headline['path']!r} is not a quantity or signal of "
            f"the problem. Paths: {list(values)}")
    value = np.asarray(values[headline["path"]], dtype=float).reshape(-1)
    if value.size != 1:
        raise ValueError(
            f"viewer.export: headline path {headline['path']!r} has {value.size} elements; "
            f"the headline is one number")
    return float(value[0])


# ---------------------------------------------------------------------------
# problem.json
# ---------------------------------------------------------------------------

def _problem_json(problem, result, statement, formula, headline) -> dict:
    backend = problem.backend
    parameter_bounds = problem.parameter_bounds
    variables = [{
        "path": r.name, "unit": r.unit, "doc": r.doc, "component": r.component,
        "provenance": r.provenance, "source": r.source, "shape": list(r.shape),
        "lb": r.lb, "ub": r.ub, "scale": r.scale, "initial": backend.initial_guess(r.name),
    } for r in backend.variables()]
    parameters = []
    for r in backend.parameters():
        lb, ub = parameter_bounds.get(r.name, (None, None))
        parameters.append({
            "path": r.name, "unit": r.unit, "doc": r.doc, "component": r.component,
            "provenance": r.provenance, "source": r.source, "shape": list(r.shape),
            "lb": lb, "ub": ub,
        })
    constraints = [{
        "path": r.name, "doc": r.doc, "component": r.component,
        "rows": r.slice.stop - r.slice.start, "lb": r.lb, "ub": r.ub, "scale": r.scale,
    } for r in backend.constraints()]
    terms = [{
        "name": r.name, "doc": r.doc, "component": r.component,
        "weight": float(r.weight) if isinstance(r.weight, (int, float)) else None,
    } for r in backend.cost_terms()]
    solver = None
    if result is not None:
        solver = {"plugin": result.plugin, "status": result.status,
                  "success": bool(result.success), "iterations": result.iterations}
    return {
        "schema": SCHEMA, "statement": str(statement),
        "objective": {"sense": "minimize", "terms": terms, "headline": headline,
                      "formula": None if formula is None else str(formula)},
        "variables": variables, "parameters": parameters, "constraints": constraints,
        "solver": solver,
    }


# ---------------------------------------------------------------------------
# Scenes: what the components say a design looks like
# ---------------------------------------------------------------------------

def _collect_scene(problem, values) -> dict:
    """Every placed component's ``viz_scene``, merged in component order."""
    scene = {"epoch": None, "window_s": None}
    scene.update({key: [] for key in _SCENE_LISTS})
    owner = {}
    for item in problem.builder.placed:
        hook = getattr(item.component, "viz_scene", None)
        if hook is None:
            continue
        part = hook(item.path, values)
        if not isinstance(part, dict):
            raise TypeError(
                f"{item.path}: viz_scene returned {type(part).__name__}, expected a dict with "
                f"any of 'epoch', 'window_s', {', '.join(repr(k) for k in _SCENE_LISTS)}")
        unknown = sorted(set(part) - set(scene))
        if unknown:
            raise ValueError(
                f"{item.path}: viz_scene returned unknown key(s) {unknown}; a scene carries "
                f"{sorted(scene)}")
        if part.get("epoch") is not None:
            epoch = {"seconds": float(part["epoch"]["seconds"]), "iso": str(part["epoch"]["iso"])}
            if scene["epoch"] is not None and scene["epoch"] != epoch:
                raise ValueError(
                    f"{item.path}: viz_scene gives epoch {epoch}, another component gave "
                    f"{scene['epoch']}. A scene has one clock origin")
            scene["epoch"] = epoch
        if part.get("window_s") is not None:
            scene["window_s"] = max(float(part["window_s"]), scene["window_s"] or 0.0)
        for key in ("bodies", "sites"):
            for entry in part.get(key, ()):
                if entry["id"] in owner:
                    raise ValueError(
                        f"{item.path}: viz_scene {key} id {entry['id']!r} is already used by "
                        f"{owner[entry['id']]}. Ids are entity ids and must be unique in a scene")
                owner[entry["id"]] = item.path
        for key in _SCENE_LISTS:
            scene[key].extend(part.get(key, ()))
    for access in scene["access"]:
        for end, key in (("body", "bodies"), ("site", "sites")):
            if access[end] not in [entry["id"] for entry in scene[key]]:
                raise ValueError(
                    f"viewer.export: an access entry names {end} {access[end]!r}, which no "
                    f"component returned under {key!r}")
    if (scene["bodies"] or scene["access"]) and (scene["epoch"] is None
                                                 or not scene["window_s"]):
        raise ValueError(
            "viewer.export: the scene has moving bodies but no epoch or no window. A component "
            "that returns 'bodies' needs one that returns 'epoch' (machina.astro.Epoch does) "
            "and a positive 'window_s'")
    return scene


def _scene_json(scene):
    """The scene as the page reads it: the analysis, without the tracks (those are CZML)."""
    if not any(scene[key] for key in _SCENE_LISTS):
        return None
    bodies = [{key: value for key, value in body.items() if key not in ("t_s", "ecef_km")}
              for body in scene["bodies"]]
    return {
        "epoch": scene["epoch"], "window_s": _tidy("window_s", scene["window_s"]),
        "bodies": _tidy("bodies", bodies), "sites": _tidy("sites", scene["sites"]),
        "access": _tidy("access", scene["access"]), "samples": _tidy("samples", scene["samples"]),
    }


def _tidy(key, value):
    """A scene value with its numbers rounded by the unit suffix of the key that holds them."""
    if value is None or isinstance(value, (str, bool, np.bool_)):
        return None if value is None else (value if isinstance(value, str) else bool(value))
    if isinstance(value, dict):
        return {str(k): _tidy(str(k), v) for k, v in value.items()}
    if isinstance(value, (list, tuple)) and any(isinstance(v, (dict, str)) for v in value):
        return [_tidy(key, v) for v in value]
    if isinstance(value, (int, np.integer)):
        return int(value)
    array = np.asarray(value, dtype=float)
    decimals = next((d for suffix, d in _DECIMALS if key.endswith(suffix)), None)
    if decimals is not None:
        array = np.round(array, decimals)
    digits = 12 if decimals is not None else _OTHER_DIGITS
    # tolist(), not _plain(array): a one-sample series stays a list.
    return _plain(array.tolist(), digits)


def _scene_packets(scene, name, design_kind, model_uris) -> list:
    """The scene as CZML: document, sites with their mask cones, bodies, access links.

    ``model_uris`` are relative to the CZML file the packets are written to.
    """
    timed = scene["epoch"] is not None and bool(scene["window_s"])
    start = czml.instant(scene["epoch"]["iso"]) if timed else datetime(2000, 1, 1, 12)
    window = scene["window_s"] if timed else 86400.0
    periods = [body["period_s"] for body in scene["bodies"] if body.get("period_s")]
    loop = min(periods) if periods else window
    packets = [czml.document(name, start, start + timedelta(seconds=window),
                             multiplier=loop / SECONDS_PER_LOOP)]
    color = _COLORS.get(design_kind, _COLORS["solution"])

    def model_for(kind):
        uri = model_uris.get(f"{kind}:{design_kind}", model_uris.get(kind))
        return None if uri is None else czml.model(uri)

    sites = {}
    for site in scene["sites"]:
        sites[site["id"]] = site
        alt_m = 1000.0 * float(site.get("alt_km", 0.0))
        packets.append(czml.packet(
            site["id"], name=site["label"],
            position=czml.cartographic_position(site["lon_deg"], site["lat_deg"], alt_m),
            point=czml.point(_COLORS["site"], pixel_size=10),
            label=czml.label(site["label"], color=_COLORS["site"]),
            model=model_for(site.get("kind", "site"))))
        mask = site.get("mask_deg")
        if mask is not None and 0.5 <= mask < 89.5:
            # An inverted cone standing on the site: its surface is the elevation mask. A
            # cylinder is centered on its position, so it is lifted by half its length.
            radius = MASK_CONE_HEIGHT_M / math.tan(math.radians(mask))
            packets.append(czml.packet(
                f"{site['id']}/mask", name=f"{site['label']}: {mask:g} deg elevation mask",
                parent=site["id"],
                position=czml.cartographic_position(site["lon_deg"], site["lat_deg"],
                                                    alt_m + MASK_CONE_HEIGHT_M / 2.0),
                cylinder=czml.cylinder(MASK_CONE_HEIGHT_M, radius, 0.0, _COLORS["mask"])))

    bodies = {}
    for body in scene["bodies"]:
        bodies[body["id"]] = body
        xyz_m = np.round(1000.0 * np.asarray(body["ecef_km"], dtype=float), 1)
        packets.append(czml.packet(
            body["id"], name=body["label"],
            position=czml.sampled_position(start, body["t_s"], xyz_m, frame="FIXED"),
            path=czml.path(lead_s=0.0, trail_s=float(body.get("period_s") or window),
                           color=color, width=2.0),
            point=czml.point(color, pixel_size=8),
            label=czml.label(body["label"], color=color),
            model=model_for(body.get("kind", "body"))))

    for access in scene["access"]:
        spans = [(w["rise_s"], w["set_s"]) for w in access["windows"]]
        packets.append(czml.packet(
            f"{access['body']}>{access['site']}",
            name=f"{bodies[access['body']]['label']} to {sites[access['site']]['label']}",
            polyline=czml.link(access["body"], access["site"], _COLORS["link"], width=2.0,
                               show=czml.boolean_intervals(start, spans, 0.0, window)),
            properties={
                "elevation_deg": czml.sampled_number(start, access["t_s"],
                                                     np.round(access["elevation_deg"], 4)),
                "range_km": czml.sampled_number(start, access["t_s"],
                                                np.round(access["range_km"], 3)),
            }))
    return packets


# ---------------------------------------------------------------------------
# Files
# ---------------------------------------------------------------------------

def _copy_models(out: Path, models) -> dict:
    """Copy the glTF files into ``models/``; returns ``{role: "models/<name>"}``.

    The uris are relative to the bundle folder, as the manifest lists them.
    """
    uris = {}
    for role in sorted(models or {}):
        source = Path(models[role])
        if not source.is_file():
            raise FileNotFoundError(
                f"viewer.export: model {role!r}: {source} does not exist. Download the glTF "
                f"file first and pass its path, or leave the role out to draw a point")
        (out / "models").mkdir(exist_ok=True)
        shutil.copyfile(source, out / "models" / source.name)
        uris[str(role)] = f"models/{source.name}"
    return uris


def _write_page(out: Path, token) -> Path:
    """Copy the page beside the bundle and write ``config.js``, the only file with the token."""
    if not (PAGE_DIR / "index.html").is_file():
        raise FileNotFoundError(
            f"viewer.export: the page {PAGE_DIR / 'index.html'} is missing; reinstall machina "
            f"(the page ships as package data of machina.viz)")
    for source in sorted(PAGE_DIR.iterdir()):
        if source.is_file():
            shutil.copyfile(source, out / source.name)
    _write_text(out / "config.js",
                "window.MACHINA_CONFIG = " + json.dumps({"ionToken": token or ""}) + ";\n")
    if not token:
        print(f"machina.viz.viewer: no {TOKEN_VARIABLE} set; the page loads without Cesium ion "
              f"imagery and terrain. Put the token in .env (see .env.template).",
              file=sys.stderr)
    return out / "index.html"


def _plain(value, digits: int = 12):
    """JSON-ready: numpy unpacked, floats to ``digits`` significant digits, non-finite to null.

    A one-element array comes back as a number, so a scalar quantity reads
    as a scalar; a matrix keeps its rows.
    """
    if value is None or isinstance(value, (str, bool)):
        return value
    if isinstance(value, np.ndarray):
        if value.size == 1:
            return _plain(value.reshape(-1)[0], digits)
        return [_plain(v, digits) for v in value.tolist()]
    if isinstance(value, np.generic):
        return _plain(value.item(), digits)
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            return None
        rounded = float(f"{value:.{digits}g}")
        return 0.0 if rounded == 0 else rounded
    if isinstance(value, dict):
        return {str(k): _plain(v, digits) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v, digits) for v in value]
    raise TypeError(f"viewer: cannot write a {type(value).__name__} ({value!r}) to a bundle")


def _write_json(path: Path, payload, *, compact: bool = False) -> None:
    text = json.dumps(_plain(payload), sort_keys=True, ensure_ascii=True, allow_nan=False,
                      indent=None if compact else 1,
                      separators=(",", ":") if compact else (",", ": "))
    _write_text(path, text + "\n")


def _write_text(path: Path, text: str) -> None:
    with open(path, "w", encoding="utf-8", newline="") as handle:
        handle.write(text)


def _main(argv=None) -> None:
    import argparse
    parser = argparse.ArgumentParser(
        prog="python -m machina.viz.viewer",
        description="Serve a viewer bundle written by machina.viz.viewer.export().")
    parser.add_argument("folder", help="the bundle folder (the one holding manifest.json)")
    parser.add_argument("--port", type=int, default=0, help="port to serve on (default: a free one)")
    parser.add_argument("--no-browser", action="store_true", help="do not open the browser")
    parser.add_argument("--live-page", action="store_true",
                        help="serve the page from the package source, uncached (page development)")
    args = parser.parse_args(argv)
    serve(args.folder, port=args.port, open_browser=not args.no_browser,
          live_page=args.live_page)


if __name__ == "__main__":
    _main()
