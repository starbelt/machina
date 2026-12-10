"""
machina.astro.access -- the display-only analysis behind a scene: where the satellite is in
time, how a site sees it, and when.

Sections
--------
TestTrueLongitude  -- the inverse of the model's time of flight
TestEphemeris      -- positions on a time grid, in both frames
TestLookAngles     -- elevation, azimuth and range from a site on the ellipsoid
TestVisitWindows   -- mask crossings on a hand-checked series
TestSummarize      -- pass statistics
"""

import math

import casadi as ca
import numpy as np
import pytest

import machina.astro  # noqa: F401  (registers the pack's factories)
from machina.astro import access
from machina.library import registry

pytestmark = pytest.mark.requires_casadi

MU = 398600.4418
R_EARTH = 6378.137
FLATTENING = 1.0 / 298.257223563
EPOCH_S = 849960000.0

# a = 7600 km, e = 0.1, i = 52 deg, in the six elements the pack flies.
SMA, ECC = 7600.0, 0.1
P = SMA * (1.0 - ECC ** 2)
F, G = ECC * math.cos(1.2), ECC * math.sin(1.2)
H, K = math.tan(math.radians(26.0)) * math.cos(4.0), math.tan(math.radians(26.0)) * math.sin(4.0)
L0 = 0.7
ELEMENTS = (P, F, G, H, K, L0)
PERIOD = 2.0 * math.pi * math.sqrt(SMA ** 3 / MU)


def site_frame(lat: float, lon: float, alt: float = 0.0) -> tuple:
    """Site position and its east, north, up unit vectors on WGS-84, written out by hand."""
    e2 = FLATTENING * (2.0 - FLATTENING)
    n = R_EARTH / math.sqrt(1.0 - e2 * math.sin(lat) ** 2)
    up = np.array([math.cos(lat) * math.cos(lon), math.cos(lat) * math.sin(lon), math.sin(lat)])
    r_site = np.array([(n + alt) * up[0], (n + alt) * up[1], (n * (1.0 - e2) + alt) * up[2]])
    east = np.array([-math.sin(lon), math.cos(lon), 0.0])
    north = np.array([-math.sin(lat) * math.cos(lon), -math.sin(lat) * math.sin(lon),
                      math.cos(lat)])
    return r_site, east, north, up


class TestTrueLongitude:

    def test_period_is_keplers(self):
        np.testing.assert_allclose(access.period(P, F, G, mu=MU), PERIOD, rtol=1e-14)

    def test_starts_at_L0_and_gains_two_pi_per_period(self):
        lon = access.true_longitude(P, F, G, L0, [0.0, PERIOD, 7.0 * PERIOD], mu=MU)
        np.testing.assert_allclose(lon, [L0, L0 + 2.0 * math.pi, L0 + 14.0 * math.pi],
                                   atol=1e-10)

    def test_circular_orbit_moves_at_the_mean_motion(self):
        t = np.linspace(0.0, 20000.0, 9)
        lon = access.true_longitude(7000.0, 0.0, 0.0, 0.3, t, mu=MU)
        np.testing.assert_allclose(lon, 0.3 + math.sqrt(MU / 7000.0 ** 3) * t, atol=1e-10)

    def test_inverts_the_models_time_of_flight(self):
        t = np.linspace(0.0, 15.0 * PERIOD, 400)
        lon = access.true_longitude(P, F, G, L0, t, mu=MU)
        time_of_flight = registry.get("transform.mee_time_of_flight")(mu=MU).function
        back = np.array([float(time_of_flight(ca.DM(ELEMENTS), value)) for value in lon])
        np.testing.assert_allclose(back, t, atol=1e-6)

    def test_is_monotonic_and_unwrapped(self):
        lon = access.true_longitude(P, F, G, L0, np.linspace(0.0, 5.0 * PERIOD, 1000), mu=MU)
        assert np.all(np.diff(lon) > 0.0)
        assert lon[-1] - lon[0] > 9.9 * math.pi

    def test_an_open_orbit_is_refused(self):
        with pytest.raises(ValueError, match="closed"):
            access.true_longitude(P, 0.8, 0.7, L0, [0.0, 1.0], mu=MU)


class TestEphemeris:

    def test_position_at_the_epoch_is_the_models(self):
        track = access.ephemeris(ELEMENTS, [0.0, 60.0], epoch=EPOCH_S, mu=MU)
        mee_to_eci = registry.get("transform.mee_to_eci")(mu=MU).function
        expected = np.asarray(mee_to_eci(ca.DM(ELEMENTS))[0]).reshape(3)
        np.testing.assert_allclose(track["r_eci"][0], expected, atol=1e-9)

    def test_radius_stays_between_perigee_and_apogee_and_repeats(self):
        t = np.linspace(0.0, 2.0 * PERIOD, 721)
        track = access.ephemeris(ELEMENTS, t, epoch=EPOCH_S, mu=MU)
        radius = np.linalg.norm(track["r_eci"], axis=1)
        np.testing.assert_allclose(radius.min(), SMA * (1.0 - ECC), rtol=1e-4)
        np.testing.assert_allclose(radius.max(), SMA * (1.0 + ECC), rtol=1e-4)
        np.testing.assert_allclose(track["r_eci"][360], track["r_eci"][0], atol=1e-6)
        np.testing.assert_allclose(track["r_eci"][720], track["r_eci"][0], atol=1e-6)

    def test_earth_fixed_is_a_turn_about_z_by_the_sidereal_angle(self):
        t = np.array([0.0, 900.0, 5000.0])
        track = access.ephemeris(ELEMENTS, t, epoch=EPOCH_S, mu=MU)
        gmst = registry.get("util.gmst")().function
        for i, seconds in enumerate(t):
            theta = float(gmst(EPOCH_S + seconds))
            x, y, z = track["r_eci"][i]
            expected = [math.cos(theta) * x + math.sin(theta) * y,
                        -math.sin(theta) * x + math.cos(theta) * y, z]
            np.testing.assert_allclose(track["r_ecef"][i], expected, atol=1e-9)

    def test_shapes_and_the_empty_grid(self):
        track = access.ephemeris(ELEMENTS, np.linspace(0.0, 100.0, 5), epoch=EPOCH_S, mu=MU)
        assert track["r_eci"].shape == track["r_ecef"].shape == (5, 3)
        assert track["t"].shape == track["L"].shape == (5,)
        with pytest.raises(ValueError, match="empty"):
            access.ephemeris(ELEMENTS, [], epoch=EPOCH_S, mu=MU)


class TestLookAngles:

    LAT, LON = math.radians(38.9), math.radians(-77.0)

    def look(self, positions):
        return access.look_angles(positions, lat=self.LAT, lon=self.LON, R_equator=R_EARTH,
                                  flattening=FLATTENING)

    def test_recovers_elevation_azimuth_and_range(self):
        r_site, east, north, up = site_frame(self.LAT, self.LON)
        cases = [(10.0, 0.0, 2000.0), (35.0, 90.0, 900.0), (60.0, 225.0, 700.0),
                 (-20.0, 315.0, 5000.0), (0.0, 180.0, 2500.0)]
        positions = []
        for el_deg, az_deg, distance in cases:
            el, az = math.radians(el_deg), math.radians(az_deg)
            positions.append(r_site + distance * (
                math.cos(el) * (math.sin(az) * east + math.cos(az) * north) + math.sin(el) * up))
        look = self.look(np.array(positions))
        np.testing.assert_allclose(np.degrees(look["elevation"]), [c[0] for c in cases],
                                   atol=1e-9)
        np.testing.assert_allclose(np.degrees(look["azimuth"]), [c[1] for c in cases], atol=1e-9)
        np.testing.assert_allclose(look["range"], [c[2] for c in cases], rtol=1e-12)

    def test_straight_up_is_the_zenith(self):
        r_site, _, _, up = site_frame(self.LAT, self.LON)
        look = self.look((r_site + 500.0 * up).reshape(1, 3))
        np.testing.assert_allclose(math.degrees(look["elevation"][0]), 90.0, atol=1e-3)
        np.testing.assert_allclose(look["range"][0], 500.0, rtol=1e-12)

    def test_the_vertical_is_the_ellipsoid_normal_not_the_radius(self):
        r_site, _, _, up = site_frame(self.LAT, self.LON)
        look = self.look(np.zeros((1, 3)))
        np.testing.assert_allclose(look["r_site"], r_site, atol=1e-9)
        np.testing.assert_allclose(look["up"], up, atol=1e-12)
        radial = r_site / np.linalg.norm(r_site)
        assert math.degrees(math.acos(float(radial @ up))) > 0.15   # 0.19 deg at 38.9 N


class TestVisitWindows:

    T = np.array([0.0, 10.0, 20.0, 30.0, 40.0, 50.0])

    def test_one_pass_with_interpolated_crossings(self):
        windows = access.visit_windows(self.T, [-1.0, 1.0, 3.0, 1.0, -1.0, -3.0], 0.0)
        assert len(windows) == 1
        window = windows[0]
        np.testing.assert_allclose([window["rise"], window["set"], window["duration"]],
                                   [5.0, 35.0, 30.0], atol=1e-12)
        assert (window["peak"], window["peak_elevation"]) == (20.0, 3.0)
        assert (window["open_start"], window["open_end"]) == (False, False)

    def test_the_mask_moves_the_crossings(self):
        window = access.visit_windows(self.T, [-1.0, 1.0, 3.0, 1.0, -1.0, -3.0], 2.0)[0]
        np.testing.assert_allclose([window["rise"], window["set"]], [15.0, 25.0], atol=1e-12)

    def test_a_pass_open_at_either_end_stops_at_the_grid(self):
        windows = access.visit_windows(self.T, [2.0, -2.0, -2.0, -2.0, -1.0, 1.0], 0.0)
        assert [(w["rise"], w["set"]) for w in windows] == [(0.0, 5.0), (45.0, 50.0)]
        assert [(w["open_start"], w["open_end"]) for w in windows] == [(True, False),
                                                                      (False, True)]

    def test_at_the_mask_counts_as_in_view(self):
        windows = access.visit_windows(self.T, [-1.0, 0.0, 0.0, -1.0, -1.0, -1.0], 0.0)
        assert len(windows) == 1
        np.testing.assert_allclose([windows[0]["rise"], windows[0]["set"]], [10.0, 20.0],
                                   atol=1e-12)

    def test_never_and_always_in_view(self):
        assert access.visit_windows(self.T, [-1.0] * 6, 0.0) == []
        windows = access.visit_windows(self.T, [1.0] * 6, 0.0)
        assert [(w["rise"], w["set"], w["open_start"], w["open_end"]) for w in windows] == \
            [(0.0, 50.0, True, True)]

    def test_series_must_match(self):
        with pytest.raises(ValueError, match="equal-length"):
            access.visit_windows(self.T, [0.0, 1.0], 0.0)

    def test_agrees_with_a_dense_grid_on_a_real_pass(self):
        """A coarse 30 s grid places the crossings of a real orbit within a second or two."""
        lat, lon = math.radians(38.9), math.radians(-77.0)

        def windows(step):
            t = np.arange(0.0, 3.0 * PERIOD + step, step)
            track = access.ephemeris(ELEMENTS, t, epoch=EPOCH_S, mu=MU)
            look = access.look_angles(track["r_ecef"], lat=lat, lon=lon, R_equator=R_EARTH,
                                      flattening=FLATTENING)
            return access.visit_windows(t, look["elevation"], math.radians(10.0))

        coarse, dense = windows(30.0), windows(1.0)
        assert len(coarse) == len(dense) >= 1
        for a, b in zip(coarse, dense):
            np.testing.assert_allclose([a["rise"], a["set"]], [b["rise"], b["set"]], atol=2.0)


class TestSummarize:

    WINDOWS = [{"rise": 10.0, "set": 30.0, "duration": 20.0},
               {"rise": 60.0, "set": 70.0, "duration": 10.0}]

    def test_statistics(self):
        summary = access.summarize(self.WINDOWS, 0.0, 100.0)
        assert summary == {"passes": 2, "fraction": 0.3, "mean_pass": 15.0,
                           "longest_pass": 20.0, "longest_gap": 30.0}

    def test_gaps_count_the_ends_of_the_span(self):
        assert access.summarize(self.WINDOWS[:1], 0.0, 100.0)["longest_gap"] == 70.0

    def test_no_pass(self):
        summary = access.summarize([], 5.0, 105.0)
        assert summary == {"passes": 0, "fraction": 0.0, "mean_pass": 0.0, "longest_pass": 0.0,
                           "longest_gap": 100.0}

    def test_an_empty_span_is_refused(self):
        with pytest.raises(ValueError, match="empty"):
            access.summarize([], 5.0, 5.0)
