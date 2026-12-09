"""
Tests for machina.astro.time -- machina time, Greenwich mean sidereal time and
the Earth-fixed frame.

``util.gmst`` maps seconds since J2000 to the GMST angle in [0, 2 pi) with
Vallado's polynomial (Fundamentals of Astrodynamics and Applications, the
theta_GMST expression in seconds of sidereal time). The oracles are textbook
values, so they also pin the conversion constant: one second of sidereal time
is 2 pi / 86400 rad, while the *rate* of the angle is Earth's rotation rate,
7.2921158553e-5 rad/s. The two differ by 0.27 % and are easy to swap; swapped,
the J2000 value lands at 281.23 deg instead of 280.46 and the oracle fails.

The frame rotation is ``util.rotate_z`` with the angle negated, pinned here
once because everything that puts a satellite over a site relies on that sign;
``transform.eci_to_ecef`` is that rotation at ``util.gmst`` of a machina time.

Sections
--------
TestGmstOracles        -- the J2000 epoch value and Vallado Example 3-5
TestGmstProperties     -- range, one sidereal day is one turn, the rotation rate
TestFrameRotationSign  -- rotate_z(r, -theta) is ECI -> ECEF; +theta undoes it
TestGmstRegistry       -- registered name and module, shapes, names, MX call
TestMachinaTime        -- UTC instant <-> seconds since J2000, and what is refused
TestEciToEcef          -- the frame conversion: sign, oracle, registry
"""

import math

import casadi as ca
import numpy as np
import pytest

import machina.astro  # noqa: F401
from machina.astro.time import J2000, UT1_MINUS_UTC_S, iso_from_seconds, seconds_from_iso
from machina.library import registry
from machina.model.descriptor import FunctionDescriptor

pytestmark = pytest.mark.requires_casadi

OMEGA_EARTH = 7.2921158553e-5        # rad/s, Earth's rotation rate
SIDEREAL_DAY_S = 86164.0905           # s, one full turn of the GMST angle
TWO_PI = 2.0 * math.pi

# The polynomial's constant term: GMST at J2000.0 itself, 67310.54841 s of sidereal time.
J2000_GMST_DEG = 67310.54841 / 240.0  # 280.46061837 deg

# Vallado Example 3-5: 1992-08-20 12:14:00 UT1, JD 2448855.0097222, GMST = 152.578787810 deg.
VALLADO_T_S = -2689.9902777778 * 86400.0
VALLADO_GMST_DEG = 152.578787810


def gmst():
    return registry.get('util.gmst')()


def gmst_at(t_s):
    return float(gmst().function(ca.DM(float(t_s))))


def rotate_z(v, theta):
    """``util.rotate_z`` on numbers, as a flat numpy vector."""
    fd = registry.get('util.rotate_z')()
    return np.array(fd.function(ca.DM(np.asarray(v, dtype=float)), ca.DM(float(theta)))).flatten()


def wrapped_difference(a, b):
    """``a - b`` wrapped into ``[-pi, pi)``."""
    return (a - b + math.pi) % TWO_PI - math.pi


class TestGmstOracles:

    def test_j2000_epoch(self):
        np.testing.assert_allclose(gmst_at(0.0), math.radians(J2000_GMST_DEG), rtol=0, atol=1e-9)

    def test_vallado_example_3_5(self):
        np.testing.assert_allclose(gmst_at(VALLADO_T_S), math.radians(VALLADO_GMST_DEG),
                                   rtol=0, atol=1e-8)


class TestGmstProperties:

    def test_output_is_in_the_half_open_turn(self):
        # +-63 years around J2000, negatives included: the wrap must never return 2 pi or less than 0.
        for t in np.linspace(-2.0e9, 2.0e9, 801):
            theta = gmst_at(t)
            assert 0.0 <= theta < TWO_PI, (t, theta)

    def test_one_sidereal_day_is_one_turn(self):
        for t in (0.0, 1.0e8, -2.3e8, 8.4e8):
            d = wrapped_difference(gmst_at(t + SIDEREAL_DAY_S), gmst_at(t))
            assert abs(d) < 1e-6, (t, d)

    def test_rate_is_earths_rotation_rate(self):
        # The angle advances at omega_earth; the conversion constant is a different number.
        for t in (0.0, -2.3e8, 8.4e8):
            rate = wrapped_difference(gmst_at(t + 1.0), gmst_at(t))
            np.testing.assert_allclose(rate, OMEGA_EARTH, rtol=1e-6)


class TestFrameRotationSign:
    """ECI -> ECEF is ``util.rotate_z`` with ``-theta``: the frame turns, not the vector."""

    def test_eci_x_axis_at_gmst_90_deg_is_ecef_minus_y(self):
        np.testing.assert_allclose(rotate_z([1.0, 0.0, 0.0], -math.pi / 2), [0.0, -1.0, 0.0],
                                   rtol=0, atol=1e-15)

    def test_plus_theta_is_ecef_to_eci(self):
        np.testing.assert_allclose(rotate_z([0.0, -1.0, 0.0], math.pi / 2), [1.0, 0.0, 0.0],
                                   rtol=0, atol=1e-15)

    def test_matches_the_frame_rotation_matrix(self):
        rng = np.random.default_rng(7)
        for theta in (0.3, 2.0, 4.5, -1.2):
            r = rng.normal(size=3)
            c, s = math.cos(theta), math.sin(theta)
            frame = np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]]) @ r
            np.testing.assert_allclose(rotate_z(r, -theta), frame, rtol=0, atol=1e-12)

    def test_roundtrip_and_norm_at_a_real_gmst(self):
        r = np.array([6500.0, -1200.0, 3300.0])
        theta = gmst_at(1.7e8)
        ecef = rotate_z(r, -theta)
        np.testing.assert_allclose(np.linalg.norm(ecef), np.linalg.norm(r), rtol=1e-14)
        np.testing.assert_allclose(rotate_z(ecef, theta), r, rtol=0, atol=1e-9)


class TestGmstRegistry:

    def test_registered_by_the_time_module(self):
        assert 'util.gmst' in registry.list_registered()
        assert registry.registered_in('util.gmst') == 'machina.astro.time'

    def test_descriptor_interface(self):
        fd = gmst()
        assert isinstance(fd, FunctionDescriptor)
        assert fd.input_shapes == [(1, 1)]
        assert fd.output_shapes == [(1, 1)]
        assert fd.input_names == ['t_j2000']
        assert fd.output_names == ['theta_g']
        assert fd.description

    def test_mx_call_by_keyword(self):
        out = gmst()(t_j2000=ca.MX.sym('t'))
        assert isinstance(out, ca.MX)


def eci_to_ecef(r, t_s):
    """``transform.eci_to_ecef`` on numbers, as a flat numpy vector."""
    fd = registry.get('transform.eci_to_ecef')()
    return np.array(fd.function(ca.DM(np.asarray(r, dtype=float)), ca.DM(float(t_s)))).flatten()


class TestMachinaTime:
    """Seconds since J2000 noon on the UTC calendar: 86400 * (JD - 2451545.0)."""

    def test_j2000_noon_is_zero(self):
        assert seconds_from_iso("2000-01-01T12:00:00Z") == 0.0
        assert J2000.isoformat() == "2000-01-01T12:00:00"

    def test_matches_the_julian_date_definition(self):
        # 2026-12-08T00:00:00Z is JD 2461382.5; Vallado's example instant is 14 min past noon.
        assert seconds_from_iso("2026-12-08T00:00:00Z") == 86400.0 * (2461382.5 - 2451545.0)
        np.testing.assert_allclose(seconds_from_iso("1992-08-20T12:14:00Z"), VALLADO_T_S, atol=1e-3)

    def test_the_calendar_and_the_sidereal_angle_agree(self):
        t = seconds_from_iso("1992-08-20T12:14:00Z")
        np.testing.assert_allclose(math.degrees(gmst_at(t)), VALLADO_GMST_DEG, atol=1e-6)

    def test_fractional_seconds(self):
        assert seconds_from_iso("2000-01-01T12:00:00.250Z") == 0.25

    @pytest.mark.parametrize("text", ["2026-12-08T00:00:00Z", "1992-08-20T12:14:00Z",
                                      "2026-12-08T06:30:15.500000Z"])
    def test_round_trip(self, text):
        assert iso_from_seconds(seconds_from_iso(text)) == text

    def test_whole_seconds_print_without_a_fraction(self):
        assert iso_from_seconds(849960000.0) == "2026-12-08T00:00:00Z"
        assert iso_from_seconds(849960000.25) == "2026-12-08T00:00:00.250000Z"

    @pytest.mark.parametrize("text", ["2026-12-08T00:00:00", "2026-12-08T00:00:00+00:00",
                                      "2026-12-08", "2026-12-08 00:00:00Z", "noon"])
    def test_refuses_anything_but_a_utc_instant(self, text):
        with pytest.raises(ValueError, match="YYYY-MM-DDTHH:MM:SSZ"):
            seconds_from_iso(text)

    def test_refuses_a_number(self):
        with pytest.raises(TypeError, match="expected a string"):
            seconds_from_iso(849960000.0)

    @pytest.mark.parametrize("t", [math.nan, math.inf])
    def test_refuses_a_non_finite_time(self, t):
        with pytest.raises(ValueError, match="finite"):
            iso_from_seconds(t)

    def test_ut1_is_utc(self):
        """The seam is one constant, and it is zero until Earth orientation data exists."""
        assert UT1_MINUS_UTC_S == 0.0


class TestEciToEcef:
    """r_ecef = R_z(gmst(t)) r_eci: the Earth-fixed axes are the inertial ones, turned."""

    def test_is_rotate_z_by_minus_gmst(self):
        r = [6524.834, 6862.875, 6448.296]
        np.testing.assert_allclose(eci_to_ecef(r, VALLADO_T_S),
                                   rotate_z(r, -gmst_at(VALLADO_T_S)), atol=1e-9)

    def test_the_greenwich_meridian_is_ecef_x(self):
        theta = gmst_at(VALLADO_T_S)
        on_meridian = [math.cos(theta), math.sin(theta), 0.0]
        np.testing.assert_allclose(eci_to_ecef(on_meridian, VALLADO_T_S), [1.0, 0.0, 0.0],
                                   atol=1e-12)

    def test_a_point_fixed_in_eci_drifts_west(self):
        """Ten minutes later the Earth has turned east under it: its longitude has dropped."""
        first = eci_to_ecef([1.0, 0.0, 0.0], VALLADO_T_S)
        later = eci_to_ecef([1.0, 0.0, 0.0], VALLADO_T_S + 600.0)
        drift = math.atan2(later[1], later[0]) - math.atan2(first[1], first[0])
        np.testing.assert_allclose(drift, -OMEGA_EARTH * 600.0, rtol=1e-6)

    def test_z_and_length_are_unchanged(self):
        r = np.array([-3141.5, 2718.2, 5772.1])
        out = eci_to_ecef(r, 849960000.0)
        assert out[2] == r[2]
        np.testing.assert_allclose(np.linalg.norm(out), np.linalg.norm(r), rtol=1e-14)

    def test_registered_by_the_time_module(self):
        assert registry.registered_in('transform.eci_to_ecef') == 'machina.astro.time'

    def test_descriptor_interface(self):
        fd = registry.get('transform.eci_to_ecef')()
        assert isinstance(fd, FunctionDescriptor)
        assert [fd.function.name_in(i) for i in range(fd.function.n_in())] == ['r_eci', 't']
        assert [fd.function.name_out(i) for i in range(fd.function.n_out())] == ['r_ecef']
        assert fd.function.size_in(0) == (3, 1) and fd.function.size_out(0) == (3, 1)
