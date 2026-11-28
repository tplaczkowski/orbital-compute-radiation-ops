"""Time and Earth-fixed frames.

- Julian date: Vallado Algorithm 14 (JDAY)
- GMST: Vallado Eq. 3-47 / Algorithm 15 (LSTIME)
- ECI <-> ECEF: simple GMST rotation about z (no precession/nutation/polar
  motion). Fine for locating a satellite over the radiation environment
  (errors << 1 km at LEO), NOT for precise orbit determination
  (Vallado Sec. 3.7 for the full IAU-2010 reduction).
- ECEF -> geodetic lat/lon/height: Vallado Algorithm 12 (iterative, Ex. 3-3)
"""

import numpy as np

from .constants import R_EARTH, ECC_EARTH_SQ, JD_J2000


def jday(year, month, day, hour=0, minute=0, sec=0.0):
    """Julian date, Vallado Algorithm 14 (valid 1900-2100)."""
    return (367.0 * year
            - int(7 * (year + int((month + 9) / 12.0)) * 0.25)
            + int(275 * month / 9.0)
            + day + 1721013.5
            + ((sec / 60.0 + minute) / 60.0 + hour) / 24.0)


def gmst(jd_ut1):
    """Greenwich mean sidereal time [rad], Vallado Eq. 3-47."""
    T = (jd_ut1 - JD_J2000) / 36525.0
    theta_sec = (67310.54841 + (876600.0 * 3600.0 + 8640184.812866) * T
                 + 0.093104 * T**2 - 6.2e-6 * T**3)
    theta_deg = (theta_sec % 86400.0) / 240.0
    return np.radians(theta_deg % 360.0)


def eci_to_ecef(r_eci, theta_gmst):
    """Rotate an ECI position into ECEF using GMST only (ROT3(theta))."""
    c, s = np.cos(theta_gmst), np.sin(theta_gmst)
    R = np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]])
    return R @ np.asarray(r_eci, dtype=float)


def ecef_to_geodetic(r_ecef, tol=1e-12, max_iter=20):
    """Geodetic latitude [rad], longitude [rad], ellipsoidal height [km].

    Vallado Algorithm 12 (iterative), verified against Example 3-3.
    """
    x, y, z = r_ecef
    r_dsat = np.hypot(x, y)
    lon = np.arctan2(y, x)
    lat = np.arctan2(z, r_dsat)  # geocentric start (delta)
    for _ in range(max_iter):
        C = R_EARTH / np.sqrt(1.0 - ECC_EARTH_SQ * np.sin(lat)**2)
        lat_new = np.arctan2(z + C * ECC_EARTH_SQ * np.sin(lat), r_dsat)
        if abs(lat_new - lat) < tol:
            lat = lat_new
            break
        lat = lat_new
    C = R_EARTH / np.sqrt(1.0 - ECC_EARTH_SQ * np.sin(lat)**2)
    if abs(np.cos(lat)) > 1e-6:
        h = r_dsat / np.cos(lat) - C
    else:
        h = abs(z) - C * (1.0 - ECC_EARTH_SQ)
    return lat, lon, h
