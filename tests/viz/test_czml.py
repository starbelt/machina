"""
machina.viz.czml -- packets as plain dicts and the byte-stable writer.

No CasADi and no browser: the CZML contract is JSON, so these tests pin the
spelling CesiumJS reads (the property names of the czml-writer schema) and the
bytes two runs of the same scene must share.

Sections
--------
TestTimes       -- iso() and interval()
TestDocument    -- the document packet and its clock
TestPacket      -- ids, parents, availability, graphics names
TestPositions   -- sampled, constant, cartographic and reference positions
TestColours     -- rgba() and lerp_color()
TestGraphics    -- point, label, path, model, cylinder, polyline
TestWriter      -- dumps() checks, rounding, byte stability; write() endings
"""

import json
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from machina.viz import czml

T0 = datetime(2026, 10, 27, 0, 0, 0)
STOP = T0 + timedelta(seconds=120)
CYAN = czml.rgba(0, 255, 255)


def sat_packets():
    """A document, a group, a sampled inertial satellite with a path, and a trail by reference."""
    t = [0.0, 60.0, 120.0]
    xyz = [[7.0e6, 0.0, 0.0], [0.0, 7.0e6, 0.0], [-7.0e6, 0.0, 0.0]]
    return [
        czml.document("test", T0, STOP, multiplier=10.0),
        czml.packet("group", name="Solution"),
        czml.packet("sat", name="sat", parent="group",
                    position=czml.sampled_position(T0, t, xyz),
                    path=czml.path(lead_s=60.0, trail_s=60.0, color=CYAN)),
        czml.packet("trail", parent="group", position=czml.reference_position("sat")),
    ]


class TestTimes:

    def test_naive_datetime_is_utc_with_z(self):
        assert czml.iso(T0) == "2026-10-27T00:00:00Z"

    def test_aware_datetime_is_converted_to_utc(self):
        eastern = timezone(timedelta(hours=-4))
        assert czml.iso(datetime(2026, 10, 26, 20, 0, tzinfo=eastern)) == "2026-10-27T00:00:00Z"

    def test_fractional_seconds_keep_only_significant_digits(self):
        assert czml.iso(T0.replace(microsecond=250000)) == "2026-10-27T00:00:00.25Z"

    def test_iso_string_passes_through_and_must_end_in_z(self):
        assert czml.iso("2026-10-27T00:00:00Z") == "2026-10-27T00:00:00Z"
        with pytest.raises(ValueError, match="end in 'Z'"):
            czml.iso("2026-10-27T00:00:00")
        with pytest.raises(TypeError, match="datetime"):
            czml.iso(1.0)

    def test_interval_joins_both_ends(self):
        assert czml.interval(T0, STOP) == "2026-10-27T00:00:00Z/2026-10-27T00:02:00Z"


class TestDocument:

    def test_document_packet_fields(self):
        doc = czml.document("scene", T0, STOP, multiplier=30.0)
        assert doc["id"] == "document"
        assert doc["version"] == "1.0"
        assert doc["name"] == "scene"
        assert doc["clock"] == {
            "interval": "2026-10-27T00:00:00Z/2026-10-27T00:02:00Z",
            "currentTime": "2026-10-27T00:00:00Z",
            "multiplier": 30.0,
            "range": "LOOP_STOP",
            "step": "SYSTEM_CLOCK_MULTIPLIER",
        }

    def test_current_time_can_differ_from_the_start(self):
        doc = czml.document("scene", T0, STOP, current=T0 + timedelta(seconds=30))
        assert doc["clock"]["currentTime"] == "2026-10-27T00:00:30Z"

    def test_clock_range_is_validated(self):
        with pytest.raises(ValueError, match="range"):
            czml.document("scene", T0, STOP, range="LOOP")


class TestPacket:

    def test_minimal_packet_is_just_the_id(self):
        assert czml.packet("x") == {"id": "x"}

    def test_availability_pair_becomes_an_interval_string(self):
        assert czml.packet("x", availability=(T0, STOP))["availability"] == czml.interval(T0, STOP)
        assert czml.packet("x", availability="a/b")["availability"] == "a/b"

    def test_none_graphics_are_dropped(self):
        assert "label" not in czml.packet("x", label=None, point=czml.point(CYAN))

    def test_unknown_graphics_name_is_refused(self):
        with pytest.raises(ValueError, match="lable"):
            czml.packet("x", lable=czml.label("oops"))

    def test_document_id_and_empty_id_are_refused(self):
        with pytest.raises(ValueError, match="document"):
            czml.packet("document")
        with pytest.raises(ValueError, match="non-empty"):
            czml.packet("")


class TestPositions:

    def test_sampled_position_layout(self):
        pos = czml.sampled_position(T0, [0.0, 10.0], [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
        assert pos == {
            "referenceFrame": "INERTIAL",
            "epoch": "2026-10-27T00:00:00Z",
            "interpolationAlgorithm": "LAGRANGE",
            "interpolationDegree": 5,
            "cartesian": [0.0, 1.0, 2.0, 3.0, 10.0, 4.0, 5.0, 6.0],
        }

    def test_sampled_position_accepts_numpy(self):
        t = np.linspace(0.0, 100.0, 11)
        xyz = np.column_stack([t, 2 * t, 3 * t])
        pos = czml.sampled_position(T0, t, xyz, frame="FIXED", algorithm="LINEAR", degree=1)
        assert len(pos["cartesian"]) == 44
        assert pos["cartesian"][4:8] == [10.0, 10.0, 20.0, 30.0]
        assert pos["referenceFrame"] == "FIXED"

    def test_sampled_position_refuses_bad_input(self):
        with pytest.raises(ValueError, match="frame"):
            czml.sampled_position(T0, [0.0, 1.0], [[0, 0, 0], [1, 1, 1]], frame="ECI")
        with pytest.raises(ValueError, match="2 times but 1"):
            czml.sampled_position(T0, [0.0, 1.0], [[0, 0, 0]])
        with pytest.raises(ValueError, match="two samples"):
            czml.sampled_position(T0, [0.0], [[0, 0, 0]])
        with pytest.raises(ValueError, match="strictly"):
            czml.sampled_position(T0, [0.0, 0.0], [[0, 0, 0], [1, 1, 1]])
        with pytest.raises(ValueError, match="three components"):
            czml.sampled_position(T0, [0.0, 1.0], [[0, 0], [1, 1]])

    def test_constant_position(self):
        assert czml.constant_position((1, 2, 3)) == {"referenceFrame": "INERTIAL",
                                                     "cartesian": [1.0, 2.0, 3.0]}
        assert czml.constant_position(np.array([1.0, 2.0, 3.0]), frame="FIXED")["referenceFrame"] == "FIXED"

    def test_cartographic_position_is_lon_lat_height(self):
        assert czml.cartographic_position(-77.0, 38.9, 12.5) == {
            "cartographicDegrees": [-77.0, 38.9, 12.5]}
        with pytest.raises(ValueError, match="longitude first"):
            czml.cartographic_position(38.9, -77.0 - 90.0)

    def test_reference_position_names_the_entity(self):
        assert czml.reference_position("sat") == {"reference": "sat#position"}
        with pytest.raises(ValueError):
            czml.reference_position("")


class TestColours:

    def test_rgba_is_four_integers(self):
        assert czml.rgba(1, 2, 3) == {"rgba": [1, 2, 3, 255]}
        assert czml.rgba(1, 2, 3, 4) == {"rgba": [1, 2, 3, 4]}

    def test_rgba_refuses_fractions_booleans_and_out_of_range(self):
        with pytest.raises(ValueError, match="integer"):
            czml.rgba(1.5, 0, 0)
        with pytest.raises(ValueError, match="integer"):
            czml.rgba(True, 0, 0)
        with pytest.raises(ValueError, match="\\[0, 255\\]"):
            czml.rgba(256, 0, 0)

    def test_lerp_color_endpoints_midpoint_and_clamp(self):
        low, high = (0, 0, 0), czml.rgba(100, 200, 50, 255)
        assert czml.lerp_color(0.0, low, high) == {"rgba": [0, 0, 0, 255]}
        assert czml.lerp_color(1.0, low, high) == high
        assert czml.lerp_color(0.5, low, high) == {"rgba": [50, 100, 25, 255]}
        assert czml.lerp_color(7.0, low, high) == high
        assert czml.lerp_color(-1.0, low, high) == {"rgba": [0, 0, 0, 255]}


class TestGraphics:

    def test_point(self):
        assert czml.point(CYAN, pixel_size=10) == {"color": CYAN, "pixelSize": 10.0}
        with_outline = czml.point((1, 2, 3), outline_color=(9, 9, 9), outline_width=2)
        assert with_outline["outlineColor"] == {"rgba": [9, 9, 9, 255]}
        assert with_outline["outlineWidth"] == 2.0

    def test_label_spelling(self):
        lab = czml.label("DC", color=CYAN, pixel_offset=(0, -20))
        assert lab["text"] == "DC"
        assert lab["fillColor"] == CYAN
        assert lab["pixelOffset"] == {"cartesian2": [0.0, -20.0]}
        assert lab["showBackground"] is True
        assert lab["verticalOrigin"] == "BOTTOM"

    def test_path_spelling_and_durations(self):
        p = czml.path(lead_s=3000.0, trail_s=0.0, color=CYAN, width=3, resolution_s=5)
        assert p == {"show": True, "leadTime": 3000.0, "trailTime": 0.0, "width": 3.0,
                     "resolution": 5.0, "material": {"solidColor": {"color": CYAN}}}
        with pytest.raises(ValueError, match="durations"):
            czml.path(lead_s=-1.0, trail_s=0.0, color=CYAN)

    def test_model_spelling(self):
        m = czml.model("models/sat.glb", scale=2.0, maximum_scale=500.0)
        assert m == {"gltf": "models/sat.glb", "scale": 2.0, "minimumPixelSize": 64.0,
                     "show": True, "maximumScale": 500.0}

    def test_cylinder_cone_and_validation(self):
        cone = czml.cylinder(1000.0, 5671.0, 0.0, (255, 255, 0, 60), outline=False)
        assert cone["bottomRadius"] == 0.0 and cone["topRadius"] == 5671.0
        assert "outlineColor" not in cone
        assert czml.cylinder(1.0, 1.0, 1.0, CYAN)["outlineColor"] == {"rgba": [255, 255, 255, 120]}
        with pytest.raises(ValueError, match="length"):
            czml.cylinder(0.0, 1.0, 1.0, CYAN)
        with pytest.raises(ValueError, match="radii"):
            czml.cylinder(1.0, 0.0, 0.0, CYAN)

    def test_polyline_is_flat_earth_fixed_positions(self):
        line = czml.polyline([[0, 0, 0], [1, 2, 3]], CYAN)
        assert line["positions"] == {"cartesian": [0.0, 0.0, 0.0, 1.0, 2.0, 3.0]}
        assert line["arcType"] == "NONE"
        with pytest.raises(ValueError, match="two positions"):
            czml.polyline([[0, 0, 0]], CYAN)
        with pytest.raises(ValueError, match="arc_type"):
            czml.polyline([[0, 0, 0], [1, 1, 1]], CYAN, arc_type="CURVED")


class TestWriter:

    def test_document_must_come_first(self):
        packets = sat_packets()
        with pytest.raises(ValueError, match="first packet"):
            czml.dumps(packets[1:])
        with pytest.raises(ValueError, match="first packet"):
            czml.dumps([])

    def test_duplicate_ids_and_unknown_parents_are_refused(self):
        packets = sat_packets() + [czml.packet("sat")]
        with pytest.raises(ValueError, match="duplicate.*sat"):
            czml.dumps(packets)
        orphan = sat_packets() + [czml.packet("x", parent="nobody")]
        with pytest.raises(ValueError, match="nobody"):
            czml.dumps(orphan)

    def test_output_is_valid_json_with_the_document_first(self):
        parsed = json.loads(czml.dumps(sat_packets()))
        assert [p["id"] for p in parsed] == ["document", "group", "sat", "trail"]
        assert parsed[2]["position"]["referenceFrame"] == "INERTIAL"

    def test_bytes_do_not_depend_on_key_insertion_order(self):
        forward = czml.dumps(sat_packets())
        reversed_keys = [dict(reversed(list(p.items()))) for p in sat_packets()]
        assert czml.dumps(reversed_keys) == forward
        assert czml.dumps(sat_packets()) == forward

    def test_floats_are_rounded_and_negative_zero_normalised(self):
        doc = czml.document("x", T0, STOP)
        packets = [doc, czml.packet("p", position=czml.constant_position(
            (1.23456789, -0.0, 1e-9)))]
        parsed = json.loads(czml.dumps(packets))
        assert parsed[1]["position"]["cartesian"] == [1.234568, 0.0, 0.0]
        assert "-0.0" not in czml.dumps(packets)

    def test_numpy_scalars_and_arrays_are_written(self):
        doc = czml.document("x", T0, STOP)
        packets = [doc, {"id": "p", "properties": {"n": np.int64(3), "x": np.float64(0.5),
                                                   "v": np.arange(3.0)}}]
        parsed = json.loads(czml.dumps(packets))
        assert parsed[1]["properties"] == {"n": 3, "x": 0.5, "v": [0.0, 1.0, 2.0]}

    def test_non_finite_values_are_refused(self):
        doc = czml.document("x", T0, STOP)
        with pytest.raises(ValueError, match="NaN"):
            czml.dumps([doc, {"id": "p", "properties": {"x": float("nan")}}])

    def test_write_uses_lf_and_ends_with_a_newline(self, tmp_path):
        out = czml.write(sat_packets(), tmp_path / "nested" / "scene.czml")
        data = out.read_bytes()
        assert b"\r" not in data
        assert data.endswith(b"\n")
        assert json.loads(data)[0]["id"] == "document"
