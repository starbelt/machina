"""
Tests for machina.astro.time -- Greenwich mean sidereal time.

``util.gmst`` maps seconds since J2000 to the GMST angle in [0, 2 pi) with
Vallado's polynomial (Fundamentals of Astrodynamics and Applications, the
theta_GMST expression in seconds of sidereal time). The oracles are textbook
values, so they also pin the conversion constant: one second of sidereal time
is 2 pi / 86400 rad, while the *rate* of the angle is Earth's rotation rate,
7.2921158553e-5 rad/s. The two differ by 0.27 % and are easy to swap; swapped,
the J2000 value lands at 281.23 deg instead of 280.46 and the oracle fails.

There is no ECI/ECEF factory: the frame rotation is ``util.rotate_z`` with the
angle negated, pinned here once because the Cesium exporter and the
time-averaged coverage both rely on that sign.

Sections
--------
TestGmstOracles        -- the J2000 epoch value and Vallado Example 3-5
TestGmstProperties     -- range, one sidereal day is one turn, the rotation rate
TestFrameRotationSign  -- rotate_z(r, -theta) is ECI -> ECEF; +theta undoes it
TestGmstRegistry       -- registered name and module, shapes, names, MX call
"""

import math

import casadi as ca
import numpy as np
import pytest

import machina.astro  # noqa: F401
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
