"""
machina.viz.cesium -- a static CesiumJS site around a CZML scene.

:func:`write_site` writes ``scene.czml``, ``scene.json``, ``config.js`` (the
ion token), the page files from ``machina/viz/page/`` and any glTF models into
one folder that ``python -m http.server`` can serve. The folder belongs under
``build/``; the token is written nowhere else. :func:`ion_token` reads
``CESIUM_ION_TOKEN`` from the environment or from a ``.env`` file. Without a
token the page still loads, without ion imagery and terrain.
"""

import json
import os
import shutil
import sys
from pathlib import Path

from machina.viz.czml import write as write_czml

__all__ = ["ion_token", "write_site", "PAGE_DIR", "TOKEN_VARIABLE"]

PAGE_DIR = Path(__file__).with_name("page")
TOKEN_VARIABLE = "CESIUM_ION_TOKEN"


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


def write_site(out_dir, *, packets, scene, token, models=None, page_name="index.html") -> Path:
    """Write the site into ``out_dir``; returns the path of the page.

    ``packets`` is the CZML packet list (``czml.document`` first); ``scene`` is
    the dict the page reads as ``scene.json``; ``token`` is the ion token or
    ``None``; ``models`` maps a bare file name to the glTF file to copy, so the
    scene can reference it as ``models/<name>``.
    """
    if not isinstance(scene, dict):
        raise TypeError(f"write_site: scene must be a dict (it becomes scene.json), got "
                        f"{type(scene).__name__}")
    page = PAGE_DIR / "index.html"
    if not page.is_file():
        raise FileNotFoundError(f"write_site: the page template {page} is missing")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    write_czml(packets, out / "scene.czml")
    _write_text(out / "scene.json",
                json.dumps(scene, indent=2, sort_keys=True, ensure_ascii=True) + "\n")
    _write_text(out / "config.js",
                "window.MACHINA_CONFIG = " + json.dumps({"ionToken": token or ""}) + ";\n")
    shutil.copyfile(page, out / page_name)
    for extra in sorted(PAGE_DIR.iterdir()):
        if extra.is_file() and extra.name != "index.html":
            shutil.copyfile(extra, out / extra.name)

    models = dict(models or {})
    if models:
        (out / "models").mkdir(exist_ok=True)
    for name, source in models.items():
        if not isinstance(name, str) or not name or Path(name).name != name:
            raise ValueError(
                f"write_site: model key {name!r} must be a bare file name; the scene references "
                f"it as models/<name>")
        source = Path(source)
        if not source.is_file():
            raise FileNotFoundError(
                f"write_site: model {name!r}: {source} does not exist. Download the glTF file "
                f"first and pass its path")
        shutil.copyfile(source, out / "models" / name)

    if not token:
        print(f"machina.viz.cesium: no {TOKEN_VARIABLE} set; the page loads without Cesium ion "
              f"imagery and terrain. Put the token in .env (see .env.template).",
              file=sys.stderr)
    return out / page_name


def _write_text(path: Path, text: str) -> None:
    with open(path, "w", encoding="utf-8", newline="") as handle:
        handle.write(text)
