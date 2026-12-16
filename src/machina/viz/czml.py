"""
machina.viz.czml -- CZML packets as plain dicts, and a byte-stable writer.

CZML is Cesium's JSON scene format: an array of packets, the first describing
the document (version and clock), every other one describing one entity.
Property names follow https://github.com/AnalyticalGraphicsInc/czml-writer/wiki/Packet.
Lengths are metres; times are ``datetime`` (naive means UTC) or seconds after
an epoch. An orbit ring is a :func:`path`, not a :func:`polyline`: CesiumJS
ignores ``referenceFrame`` on polyline positions but draws a path in the frame
of the entity's position.

The writer sorts keys, rounds floats to six decimals, normalises ``-0.0`` and
writes LF, so two runs of the same scene give the same bytes.
"""

import json
import math
import numbers
from datetime import datetime, timedelta, timezone
from pathlib import Path

__all__ = [
    "iso", "instant", "interval", "document", "packet",
    "sampled_position", "constant_position", "cartographic_position", "reference_position",
    "rgba", "lerp_color", "point", "label", "path", "model", "cylinder", "polyline",
    "boolean_intervals", "link", "sampled_number",
    "dumps", "write",
]

FRAMES = ("FIXED", "INERTIAL")
INTERPOLATION = ("LINEAR", "LAGRANGE", "HERMITE")
CLOCK_RANGES = ("UNBOUNDED", "CLAMPED", "LOOP_STOP")
CLOCK_STEPS = ("TICK_DEPENDENT", "SYSTEM_CLOCK_MULTIPLIER", "SYSTEM_CLOCK")
ARC_TYPES = ("NONE", "GEODESIC", "RHUMB")

# Graphics a packet may carry; an unknown name is refused when the packet is built.
GRAPHICS = (
    "position", "orientation", "viewFrom", "properties",
    "billboard", "box", "corridor", "cylinder", "ellipse", "ellipsoid", "label", "model", "path",
    "point", "polygon", "polyline", "polylineVolume", "rectangle", "tileset", "wall",
)

DECIMALS = 6

# ---------------------------------------------------------------------------
# Time
# ---------------------------------------------------------------------------

def iso(t) -> str:
    """ISO 8601 UTC with a trailing ``Z``, the form CZML wants: ``2026-10-27T00:00:00Z``.

    A naive ``datetime`` is taken as UTC; an aware one is converted. Fractional
    seconds appear only when non-zero, with trailing zeros dropped. A string is
    returned as given, provided it already ends in ``Z``.
    """
    if isinstance(t, str):
        if not t.endswith("Z"):
            raise ValueError(f"czml.iso: a time string must be UTC and end in 'Z', got {t!r}")
        return t
    if not isinstance(t, datetime):
        raise TypeError(f"czml.iso: expected a datetime or an ISO string, got {type(t).__name__}")
    if t.tzinfo is not None:
        t = t.astimezone(timezone.utc).replace(tzinfo=None)
    text = t.strftime("%Y-%m-%dT%H:%M:%S")
    if t.microsecond:
        text += f".{t.microsecond:06d}".rstrip("0")
    return text + "Z"


def instant(t) -> datetime:
    """The naive UTC ``datetime`` of a ``datetime`` or of a string :func:`iso` accepts."""
    if isinstance(t, datetime):
        return t if t.tzinfo is None else t.astimezone(timezone.utc).replace(tzinfo=None)
    text = iso(t)
    for fmt in ("%Y-%m-%dT%H:%M:%SZ", "%Y-%m-%dT%H:%M:%S.%fZ"):
        try:
            return datetime.strptime(text, fmt)
        except ValueError:
            continue
    raise ValueError(f"czml.instant: {text!r} is not a UTC instant like '2026-12-08T00:00:00Z'")


def interval(start, stop) -> str:
    """``start/stop`` as CZML writes an interval, both ends through :func:`iso`."""
    return f"{iso(start)}/{iso(stop)}"


# ---------------------------------------------------------------------------
# Packets
# ---------------------------------------------------------------------------

def document(name, start, stop, *, multiplier=1.0, range="LOOP_STOP", current=None,
             step="SYSTEM_CLOCK_MULTIPLIER") -> dict:
    """The document packet: always first, the only one with a ``clock``.

    ``multiplier`` is simulated seconds per wall-clock second; ``range`` says
    what happens at the ends of the interval (``LOOP_STOP`` loops);
    ``current`` is where the clock starts, the interval start by default.
    """
    _choice("document", "range", range, CLOCK_RANGES)
    _choice("document", "step", step, CLOCK_STEPS)
    return {
        "id": "document",
        "name": str(name),
        "version": "1.0",
        "clock": {
            "interval": interval(start, stop),
            "currentTime": iso(start if current is None else current),
            "multiplier": float(multiplier),
            "range": range,
            "step": step,
        },
    }


def packet(id, *, name=None, parent=None, availability=None, description=None, show=None,
           **graphics) -> dict:
    """One entity: its ``id`` and the graphics it carries.

    ``parent`` names another packet; CesiumJS hides the children when the
    parent's ``show`` is false, which is how the page toggles a group.
    ``availability`` is a ``(start, stop)`` pair or a ready interval string.
    Each keyword in ``graphics`` is a CZML property name (``position``,
    ``point``, ``label``, ``path``, ``model``, ``cylinder``, ...) with the dict
    one of the helpers below returns; ``None`` values are dropped, so a
    graphic can be conditional at the call site.
    """
    if not isinstance(id, str) or not id:
        raise ValueError(f"czml.packet: id must be a non-empty string, got {id!r}")
    if id == "document":
        raise ValueError("czml.packet: 'document' is the document packet's id; use czml.document()")
    out = {"id": id}
    if name is not None:
        out["name"] = str(name)
    if parent is not None:
        out["parent"] = str(parent)
    if availability is not None:
        out["availability"] = (availability if isinstance(availability, str)
                               else interval(*availability))
    if description is not None:
        out["description"] = str(description)
    if show is not None:
        out["show"] = bool(show)
    for key, value in graphics.items():
        if key not in GRAPHICS:
            raise ValueError(
                f"czml.packet({id!r}): unknown graphics property {key!r}; CZML packets carry "
                f"{', '.join(GRAPHICS)}")
        if value is not None:
            out[key] = value
    return out


# ---------------------------------------------------------------------------
# Positions
# ---------------------------------------------------------------------------

def sampled_position(epoch, t_s, xyz_m, *, frame="INERTIAL", algorithm="LAGRANGE",
                     degree=5) -> dict:
    """A time-tagged position: ``t_s`` seconds after ``epoch``, ``xyz_m`` rows of metres.

    ``xyz_m`` is any ``(N, 3)`` sequence, a numpy array included. Times must
    increase strictly. CesiumJS interpolates between samples with the named
    algorithm; Lagrange of degree 5 is smooth for an orbit sampled every
    degree or so of true longitude.
    """
    _choice("sampled_position", "frame", frame, FRAMES)
    _choice("sampled_position", "algorithm", algorithm, INTERPOLATION)
    times = [float(t) for t in t_s]
    rows = [_xyz("sampled_position", row) for row in xyz_m]
    if len(times) != len(rows):
        raise ValueError(
            f"czml.sampled_position: {len(times)} times but {len(rows)} positions")
    if len(times) < 2:
        raise ValueError("czml.sampled_position: at least two samples are needed")
    if any(later <= earlier for earlier, later in zip(times, times[1:])):
        raise ValueError("czml.sampled_position: times must increase strictly")
    flat = []
    for t, (x, y, z) in zip(times, rows):
        flat.extend((t, x, y, z))
    return {
        "referenceFrame": frame,
        "epoch": iso(epoch),
        "interpolationAlgorithm": algorithm,
        "interpolationDegree": int(degree),
        "cartesian": flat,
    }


def constant_position(xyz_m, *, frame="INERTIAL") -> dict:
    """A position fixed in ``frame``. In ``INERTIAL`` it stays put while the Earth turns."""
    _choice("constant_position", "frame", frame, FRAMES)
    return {"referenceFrame": frame, "cartesian": list(_xyz("constant_position", xyz_m))}


def cartographic_position(lon_deg, lat_deg, height_m=0.0) -> dict:
    """A position on the WGS84 ellipsoid: longitude, latitude in degrees, height in metres."""
    lon, lat, height = float(lon_deg), float(lat_deg), float(height_m)
    if not -180.0 <= lon <= 360.0 or not -90.0 <= lat <= 90.0:
        raise ValueError(
            f"czml.cartographic_position: longitude {lon} / latitude {lat} out of range "
            f"(degrees, longitude first)")
    return {"cartographicDegrees": [lon, lat, height]}


def reference_position(entity_id) -> dict:
    """Another entity's position, shared by reference: ``"<id>#position"``."""
    if not isinstance(entity_id, str) or not entity_id:
        raise ValueError(f"czml.reference_position: entity id must be a string, got {entity_id!r}")
    return {"reference": f"{entity_id}#position"}


# ---------------------------------------------------------------------------
# Colours
# ---------------------------------------------------------------------------

def rgba(r, g, b, a=255) -> dict:
    """A colour as CZML spells it, four integers in ``[0, 255]``."""
    values = []
    for name, v in zip("rgba", (r, g, b, a)):
        if isinstance(v, bool) or not isinstance(v, numbers.Real) or v != int(v):
            raise ValueError(f"czml.rgba: {name} must be an integer in [0, 255], got {v!r}")
        v = int(v)
        if not 0 <= v <= 255:
            raise ValueError(f"czml.rgba: {name} must be in [0, 255], got {v}")
        values.append(v)
    return {"rgba": values}


def lerp_color(value, low, high) -> dict:
    """The colour ``value`` of the way from ``low`` to ``high``, ``value`` clamped to ``[0, 1]``.

    ``low`` and ``high`` are :func:`rgba` dicts or 3- or 4-tuples. A two-stop
    ramp is enough to colour sample points by a ``[0, 1]`` indicator.
    """
    lo, hi = _components(low), _components(high)
    u = min(1.0, max(0.0, float(value)))
    return rgba(*(int(round(a + (b - a) * u)) for a, b in zip(lo, hi)))


# ---------------------------------------------------------------------------
# Graphics
# ---------------------------------------------------------------------------

def point(color, *, pixel_size=8, outline_color=None, outline_width=0) -> dict:
    """A screen-space dot of ``pixel_size`` pixels at the entity's position."""
    out = {"color": _color(color), "pixelSize": float(pixel_size)}
    if outline_color is not None:
        out["outlineColor"] = _color(outline_color)
        out["outlineWidth"] = float(outline_width)
    return out


def label(text, *, color=None, pixel_offset=(0, -20), font="14px sans-serif", background=True,
          background_color=None, scale=1.0) -> dict:
    """Text at the entity's position, offset in pixels (``y`` grows downward)."""
    out = {
        "text": str(text),
        "font": str(font),
        "fillColor": rgba(255, 255, 255) if color is None else _color(color),
        "pixelOffset": {"cartesian2": [float(pixel_offset[0]), float(pixel_offset[1])]},
        "showBackground": bool(background),
        "verticalOrigin": "BOTTOM",
        "style": "FILL",
        "scale": float(scale),
    }
    if background_color is not None:
        out["backgroundColor"] = _color(background_color)
    return out


def path(*, lead_s, trail_s, color, width=1.0, resolution_s=10.0, show=True) -> dict:
    """The entity's track, drawn ``trail_s`` seconds behind and ``lead_s`` ahead of the clock.

    Drawn in the position's reference frame, so an inertial satellite gets an
    inertial ring: lead and trail of half a period each show the whole orbit.
    ``resolution_s`` is the sampling step along the path; the default of 60 s
    in CesiumJS makes a LEO ring visibly polygonal, 10 s does not.
    """
    if lead_s < 0 or trail_s < 0:
        raise ValueError(f"czml.path: lead_s and trail_s are durations >= 0, got {lead_s}, {trail_s}")
    return {
        "show": bool(show),
        "leadTime": float(lead_s),
        "trailTime": float(trail_s),
        "width": float(width),
        "resolution": float(resolution_s),
        "material": {"solidColor": {"color": _color(color)}},
    }


def model(uri, *, scale=1.0, minimum_pixel_size=64, maximum_scale=None, show=True) -> dict:
    """A glTF model at the entity's position.

    A relative ``uri`` is resolved against the address of the CZML file that
    holds the packet, not against the page: ``models/sat.glb`` for a CZML file
    beside the page, ``../models/sat.glb`` for one a folder down.
    ``minimum_pixel_size`` keeps a true-scale spacecraft visible from
    orbit-viewing distances, where its real size is a fraction of a pixel.
    """
    out = {
        "gltf": str(uri),
        "scale": float(scale),
        "minimumPixelSize": float(minimum_pixel_size),
        "show": bool(show),
    }
    if maximum_scale is not None:
        out["maximumScale"] = float(maximum_scale)
    return out


def cylinder(length_m, top_radius_m, bottom_radius_m, color, *, outline=True, outline_color=None,
             slices=64) -> dict:
    """A cylinder or cone, its axis along the local vertical, **centred** on the entity position.

    To stand it on the ground, place the entity at height ``length_m / 2``. An
    elevation mask of ``e`` degrees around a ground station is the inverted
    cone ``bottom_radius_m = 0``, ``top_radius_m = length_m * tan(90 - e)``.
    """
    length, top, bottom = float(length_m), float(top_radius_m), float(bottom_radius_m)
    if length <= 0 or top < 0 or bottom < 0 or (top == 0 and bottom == 0):
        raise ValueError(
            f"czml.cylinder: length must be > 0 and the radii >= 0 with one of them > 0, got "
            f"length {length}, top {top}, bottom {bottom}")
    out = {
        "length": length,
        "topRadius": top,
        "bottomRadius": bottom,
        "material": {"solidColor": {"color": _color(color)}},
        "outline": bool(outline),
        "slices": int(slices),
    }
    if outline:
        out["outlineColor"] = rgba(255, 255, 255, 120) if outline_color is None else _color(outline_color)
    return out


def polyline(positions_m, color, *, width=2.0, arc_type="NONE") -> dict:
    """A line through Earth-**fixed** points (rows of metres), straight in 3D by default.

    CesiumJS ignores ``referenceFrame`` on polyline positions, so this is for
    things attached to the Earth (axes, ground tracks); an orbit ring is a
    :func:`path`.
    """
    _choice("polyline", "arc_type", arc_type, ARC_TYPES)
    flat = []
    for row in positions_m:
        flat.extend(_xyz("polyline", row))
    if len(flat) < 6:
        raise ValueError("czml.polyline: at least two positions are needed")
    return {
        "positions": {"cartesian": flat},
        "width": float(width),
        "arcType": arc_type,
        "material": {"solidColor": {"color": _color(color)}},
    }


# ---------------------------------------------------------------------------
# Time-dynamic values
# ---------------------------------------------------------------------------

def boolean_intervals(epoch, spans_s, start_s, stop_s) -> list:
    """An interval-valued boolean over ``[start_s, stop_s]``: true inside each span, false between.

    ``spans_s`` are ``(begin, end)`` pairs in seconds after ``epoch``,
    increasing and disjoint; they are clipped to the range. The gaps are
    written out as false instead of left open, because CesiumJS reads an
    undefined ``show`` as true. Use it as the ``show`` of :func:`link`.
    """
    origin = instant(epoch)
    start, stop = float(start_s), float(stop_s)
    if not stop > start:
        raise ValueError(f"czml.boolean_intervals: the range [{start}, {stop}] is empty")

    def piece(begin, end, value):
        return {"interval": interval(origin + timedelta(seconds=begin),
                                     origin + timedelta(seconds=end)), "boolean": value}

    out, cursor = [], start
    for begin, end in spans_s:
        begin, end = max(float(begin), start), min(float(end), stop)
        if begin < cursor or end < begin:
            raise ValueError(
                f"czml.boolean_intervals: spans must be increasing and disjoint inside "
                f"[{start}, {stop}]; ({begin}, {end}) starts before {cursor} or ends before "
                f"it begins")
        if end == begin:
            continue
        if begin > cursor:
            out.append(piece(cursor, begin, False))
        out.append(piece(begin, end, True))
        cursor = end
    if cursor < stop:
        out.append(piece(cursor, stop, False))
    return out


def link(from_id, to_id, color, *, width=2.0, show=True) -> dict:
    """A straight line between two entities of the same document, by reference.

    A ``polyline`` whose ends follow the two positions. ``show`` is a bool
    or the list :func:`boolean_intervals` returns, which draws the line only
    inside those intervals (a link that exists during a pass).
    """
    for entity_id in (from_id, to_id):
        if not isinstance(entity_id, str) or not entity_id or "#" in entity_id or "\\" in entity_id:
            raise ValueError(
                f"czml.link: entity id {entity_id!r} must be a non-empty string without '#' or "
                f"a backslash; a CZML reference reads them as separators")
    return {
        "positions": {"references": [f"{from_id}#position", f"{to_id}#position"]},
        "width": float(width),
        "arcType": "NONE",
        "material": {"solidColor": {"color": _color(color)}},
        "show": show if isinstance(show, list) else bool(show),
    }


def sampled_number(epoch, t_s, values) -> dict:
    """A number sampled in time, for an entry of ``properties``; CesiumJS interpolates linearly.

    ``entity.properties.<name>.getValue(time)`` reads it in the page.
    """
    times = [float(t) for t in t_s]
    samples = [float(v) for v in values]
    if len(times) != len(samples) or len(times) < 2:
        raise ValueError(
            f"czml.sampled_number: need two equal-length series of at least two samples, got "
            f"{len(times)} times and {len(samples)} values")
    if any(later <= earlier for earlier, later in zip(times, times[1:])):
        raise ValueError("czml.sampled_number: times must increase strictly")
    flat = []
    for t, v in zip(times, samples):
        flat.extend((t, v))
    return {"epoch": iso(epoch), "number": flat}


# ---------------------------------------------------------------------------
# Writer
# ---------------------------------------------------------------------------

def dumps(packets) -> str:
    """The CZML text of ``packets``: document first, ids unique, parents known, byte-stable."""
    packets = [dict(p) for p in packets]
    if not packets or packets[0].get("id") != "document":
        raise ValueError(
            "czml.dumps: the first packet must be the document packet; put czml.document(...) "
            "first")
    ids = [p.get("id") for p in packets]
    seen = set()
    duplicates = sorted({i for i in ids if i in seen or seen.add(i)})
    if duplicates:
        raise ValueError(f"czml.dumps: duplicate packet ids {duplicates}")
    known = set(ids)
    for p in packets[1:]:
        parent = p.get("parent")
        if parent is not None and parent not in known:
            raise ValueError(
                f"czml.dumps: packet {p['id']!r} names parent {parent!r}, which is not a packet "
                f"in this document")
    return json.dumps(_clean(packets), indent=2, sort_keys=True, ensure_ascii=True) + "\n"


def write(packets, path) -> Path:
    """Write :func:`dumps` of ``packets`` to ``path`` with LF endings; returns the path."""
    text = dumps(packets)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as handle:
        handle.write(text)
    return path


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _choice(where, name, value, allowed) -> None:
    if value not in allowed:
        raise ValueError(f"czml.{where}: {name} must be one of {allowed}, got {value!r}")


def _xyz(where, row) -> tuple:
    try:
        values = tuple(float(c) for c in row)
    except (TypeError, ValueError) as error:
        raise ValueError(f"czml.{where}: a position must be three numbers, got {row!r}") from error
    if len(values) != 3:
        raise ValueError(f"czml.{where}: a position must have three components, got {len(values)}")
    return values


def _components(color) -> tuple:
    if isinstance(color, dict) and "rgba" in color:
        return tuple(color["rgba"])
    values = tuple(color)
    if len(values) == 3:
        values += (255,)
    if len(values) != 4:
        raise ValueError(f"czml: a colour is an rgba dict or a 3- or 4-tuple, got {color!r}")
    return values


def _color(color) -> dict:
    return rgba(*_components(color))


def _clean(value):
    """Round floats, normalise ``-0.0``, unpack numpy, refuse NaN and infinity."""
    if isinstance(value, bool):
        return value
    if isinstance(value, numbers.Integral):
        return int(value)
    if isinstance(value, numbers.Real):
        value = float(value)
        if not math.isfinite(value):
            raise ValueError("czml.dumps: a value is NaN or infinite; the scene must be finite")
        rounded = round(value, DECIMALS)
        return 0.0 if rounded == 0 else rounded
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        return {str(k): _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    if hasattr(value, "tolist"):
        return _clean(value.tolist())
    raise TypeError(f"czml.dumps: cannot write a {type(value).__name__} ({value!r})")
