"""Time and Earth-fixed frames checked against Vallado Examples 3-3 and 3-5."""

import numpy as np
from ocro.frames import jday, gmst, ecef_to_geodetic, eci_to_ecef


def test_vallado_example_3_5_julian_date_and_gmst():
    # August 20, 1992, 12:14 UT1
    jd = jday(1992, 8, 20, 12, 14, 0.0)
    assert abs(jd - 2448855.009722) < 1e-6
    assert abs(np.degrees(gmst(jd)) - 152.578787810) < 1e-6


def test_vallado_example_3_3_ecef_to_geodetic():
    lat, lon, h = ecef_to_geodetic(np.array([6524.834, 6862.875, 6448.296]))
    assert abs(np.degrees(lat) - 34.352496) < 1e-5
    assert abs(np.degrees(lon) - 46.4464) < 1e-4
    assert abs(h - 5085.22) < 0.01


def test_ground_point_on_equator():
    # A point at zero height on the equator at 0 deg longitude
    lat, lon, h = ecef_to_geodetic(np.array([6378.137, 0.0, 0.0]))
    assert abs(lat) < 1e-12 and abs(lon) < 1e-12 and abs(h) < 1e-9


def test_eci_to_ecef_rotation_preserves_length():
    r = np.array([7000.0, 1000.0, 2000.0])
    assert abs(np.linalg.norm(eci_to_ecef(r, 1.234)) - np.linalg.norm(r)) < 1e-9
