"""
Show a design of data/sweep.csv in CesiumJS.

    python examples/flyby_fleet/view.py                          1.6 kg, 4 flybys
    python examples/flyby_fleet/view.py --mass 1.4 --flybys 2    another case of the sweep
    python examples/flyby_fleet/view.py --no-serve               write the page only

The page is written to results/flyby_fleet/view and served on a local port. It needs an internet
connection for CesiumJS.

A client is fixed in the Earth-fixed frame, so the position of a flyby is the position of the
client plus the relative orbit of reception.py. The difference from two-body motion is below
0.1 km.
"""

import argparse
import json
import math
import sys
from dataclasses import replace
from datetime import datetime, timedelta
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from flyby_fleet import catalog
from flyby_fleet.inputs import HERE, load_operating_points, load_params
from flyby_fleet.model import CLIENTS
from flyby_fleet.reception import EPOCH_ISO, positions, received, scans_per_orbit
from flyby_fleet.sweep import load_sweep
from machina.viz import czml

__all__ = ["scene", "write"]

PAGE = HERE / "view" / "index.html"
R_GEO = 42164.17e3                                  # [m] radius of the geostationary orbit
LONGITUDE = {"goes_east": -75.2, "goes_west": -137.0}                               # [deg]
LABEL = {"goes_east": "GOES-East", "goes_west": "GOES-West"}
SECONDS_PER_ORBIT = 60.0                            # playback time of one relative orbit [s]
NEAR = {"distanceDisplayCondition": [0.0, 2.0e6]}   # camera range at which flybys are drawn [m]

FLYBY_COLORS = ((60, 220, 160), (170, 150, 255), (255, 170, 80), (110, 190, 255))
CLIENT_COLOR, RECEIVING, WAITING, RANGE = (
    (255, 255, 0), (60, 220, 160), (150, 150, 150), (170, 150, 255, 25))


def rtn_axes(longitude) -> np.ndarray:
    """Radial, along-track and normal unit vectors of a geostationary client, as rows, ECEF."""
    a = math.radians(longitude)
    return np.array([[math.cos(a), math.sin(a), 0.0], [-math.sin(a), math.cos(a), 0.0],
                     [0.0, 0.0, 1.0]])


def runs(flags) -> list:
    """``(start, stop)`` of each run of true flags."""
    edges = np.flatnonzero(np.diff(np.concatenate(([0], np.asarray(flags, dtype=int), [0]))))
    return list(zip(edges[::2].tolist(), edges[1::2].tolist()))


def client_packets(name, formation, dish, p, start) -> tuple:
    """The CZML packets of one client, and the ids of its links to its flybys."""
    axes = rtn_axes(LONGITUDE[name])
    center = R_GEO * axes[0]
    scans = scans_per_orbit(p)
    t = p.T_sid / scans * np.arange(scans + 1)
    packets = [czml.packet(name, name=LABEL[name],
                           position=czml.constant_position(center, frame="FIXED"),
                           point=czml.point(CLIENT_COLOR, pixel_size=10),
                           label=czml.label(LABEL[name], color=CLIENT_COLOR))]
    if formation.n == 0:
        return packets, []

    reach = p.R_side * dish / p.d_ref
    packets.append(czml.packet(
        f"{name}/range", name="Dish range",
        position=czml.constant_position(center, frame="FIXED"),
        ellipsoid={"radii": {"cartesian": [reach] * 3},
                   "material": {"solidColor": {"color": czml.rgba(*RANGE)}},
                   "outline": True, "outlineColor": czml.rgba(*RANGE[:3], 70),
                   "stackPartitions": 12, "slicePartitions": 18}))

    links = []
    for k, relative in enumerate(positions(formation, p)):
        one = replace(formation, n=1, x0=formation.x0 + k * formation.step, spacing=None)
        flags = received(one, dish, p)
        path = center + np.vstack([relative, relative[:1]]) @ axes
        if k == 0:                      # all flybys of a client follow the same loop
            for state, color, width in ((~flags, WAITING, 2.0), (flags, RECEIVING, 4.0)):
                for i, (a, b) in enumerate(runs(state)):
                    packets.append(czml.packet(
                        f"{name}/{'receiving' if width > 2 else 'waiting'}{i}",
                        polyline=czml.polyline(np.round(path[a:b + 1], 1), color, width=width)))
        letter, color = "ABCD"[k], FLYBY_COLORS[k]
        flyby = f"{name}/{letter}"
        packets.append(czml.packet(
            flyby, name=f"Flyby {letter}, {LABEL[name]}",
            position=czml.sampled_position(start, t, np.round(path, 1), frame="FIXED"),
            point={**czml.point(color, pixel_size=12), "distanceDisplayCondition": NEAR},
            label={**czml.label(letter, color=color), "distanceDisplayCondition": NEAR}))
        links.append(f"{flyby}/link")
        spans = [(t[a], t[b]) for a, b in runs(flags)]
        packets.append(czml.packet(
            links[-1], name=f"Flyby {letter} receives {LABEL[name]}",
            polyline=czml.link(flyby, name, color, width=2.0,
                               show=czml.boolean_intervals(start, spans, 0.0, t[-1]))))
    return packets, links


def scene(row) -> tuple:
    """``(packets, design)`` for a row of the sweep: the CZML, and the numbers for the page."""
    p = load_params()
    formations = catalog.load().formations
    point = {point.name: point for point in load_operating_points(p)}[row["detector"]]
    start = datetime.fromisoformat(EPOCH_ISO.replace("Z", ""))
    packets = [czml.document("Flyby fleet", start, start + timedelta(seconds=p.T_sid),
                             multiplier=p.T_sid / SECONDS_PER_ORBIT)]
    circle = [R_GEO * rtn_axes(longitude)[0] for longitude in range(0, 361, 2)]
    packets.append(czml.packet("geo", name="Geostationary orbit", polyline=czml.polyline(
        np.round(circle, 1), WAITING, width=1.0)))
    clients = []
    for name, index in zip(CLIENTS, row["formations"].split("+")):
        more, links = client_packets(name, formations[int(index)], row["dish_m"], p, start)
        packets += more
        clients.append({"id": name, "label": LABEL[name], "links": links})
    design = {"clients": clients, "rows": [
        ["Flybys", f"{row['flybys']}"],
        ["Payload mass", f"{row['payload_mass_kg']:.3f} kg"],
        ["Dish diameter", f"{row['dish_m']:.3f} m"],
        ["Detector", point.detector],
        ["Board", point.board],
        ["Value", f"{row['value']:.3f}"]]}
    return packets, design


def write(row, out) -> Path:
    """Write the page for a row of the sweep to the folder ``out``. Returns its path."""
    packets, design = scene(row)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    data = f"const DESIGN = {json.dumps(design)};\nconst CZML = {czml.dumps(packets)};\n"
    (out / "data.js").write_text(data, encoding="utf-8")
    (out / "index.html").write_text(PAGE.read_text(encoding="utf-8"), encoding="utf-8")
    return out / "index.html"


def serve(folder, port=0, open_browser=True) -> None:
    """Serve ``folder`` on a local port until Ctrl-C."""
    import webbrowser
    handler = partial(SimpleHTTPRequestHandler, directory=str(folder))
    with ThreadingHTTPServer(("127.0.0.1", port), handler) as server:
        url = f"http://127.0.0.1:{server.server_address[1]}/index.html"
        print(f"Serving {url}. Press Ctrl-C to stop.", flush=True)
        if open_browser:
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


def main():
    parser = argparse.ArgumentParser(description="Show a design of data/sweep.csv in CesiumJS.")
    parser.add_argument("--mass", type=float, default=1.6, help="payload mass limit [kg]")
    parser.add_argument("--flybys", type=int, default=4, help="limit on the number of flybys")
    parser.add_argument("--out", type=Path, default=HERE.parent.parent / "results" /
                        "flyby_fleet" / "view")
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--no-browser", action="store_true", help="do not open the browser")
    parser.add_argument("--no-serve", action="store_true", help="write the page only")
    args = parser.parse_args()
    rows = [row for row in load_sweep()
            if (row["mass_limit_kg"], row["flyby_limit"]) == (args.mass, args.flybys)]
    if not rows:
        sys.exit("ERROR: the case is not in data/sweep.csv. The sweep has mass limits from 1.325 "
                 "to 2 kg in steps of 0.025 kg, and flyby limits from 1 to 8.")
    page = write(rows[0], args.out)
    print(f"wrote {page}")
    if not args.no_serve:
        serve(page.parent, args.port, not args.no_browser)


if __name__ == "__main__":
    main()
