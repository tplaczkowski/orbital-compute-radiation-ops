"""Perturbing accelerations and secular rates.

- Two-body + J2 acceleration: Vallado Sec. 8.6.1 (Eq. 8-27 restricted to J2)
- Exponential atmosphere: Vallado Table 8-4, Eq. 8-33
- Drag acceleration: Vallado Eq. 8-28 with v_rel = v - omega_earth x r
- J2 secular rates: Vallado Eq. 9-37 (node), 9-39 (perigee), 9-41 (mean anomaly)

Units: km, s, kg. Density returned in kg/m^3 (as in Vallado's table) and
converted to kg/km^3 inside the drag acceleration.
"""

import numpy as np

from .constants import MU_EARTH, R_EARTH, J2, OMEGA_EARTH

# --------------------------------------------------------------------------
# Gravity
# --------------------------------------------------------------------------

def accel_two_body(r, mu=MU_EARTH):
    r = np.asarray(r, dtype=float)
    return -mu * r / np.linalg.norm(r) ** 3


def accel_j2(r, mu=MU_EARTH, re=R_EARTH, j2=J2):
    """J2 perturbing acceleration only (no point-mass term) [km/s^2].

    Same result as Tom's AAE 590 J2_orbit_prop.m (verified correct there).
    """
    x, y, z = r
    rmag = np.linalg.norm(r)
    k = -1.5 * j2 * mu * re**2 / rmag**5
    zr2 = 5.0 * z**2 / rmag**2
    return k * np.array([x * (1.0 - zr2), y * (1.0 - zr2), z * (3.0 - zr2)])


# --------------------------------------------------------------------------
# Atmosphere and drag
# --------------------------------------------------------------------------

# Vallado Table 8-4: (base altitude h0 [km], nominal density rho0 [kg/m^3], scale height H [km])
_EXP_ATMOSPHERE = np.array([
    (0, 1.225, 7.249), (25, 3.899e-2, 6.349), (30, 1.774e-2, 6.682),
    (40, 3.972e-3, 7.554), (50, 1.057e-3, 8.382), (60, 3.206e-4, 7.714),
    (70, 8.770e-5, 6.549), (80, 1.905e-5, 5.799), (90, 3.396e-6, 5.382),
    (100, 5.297e-7, 5.877), (110, 9.661e-8, 7.263), (120, 2.438e-8, 9.473),
    (130, 8.484e-9, 12.636), (140, 3.845e-9, 16.149), (150, 2.070e-9, 22.523),
    (180, 5.464e-10, 29.740), (200, 2.789e-10, 37.105), (250, 7.248e-11, 45.546),
    (300, 2.418e-11, 53.628), (350, 9.518e-12, 53.298), (400, 3.725e-12, 58.515),
    (450, 1.585e-12, 60.828), (500, 6.967e-13, 63.822), (600, 1.454e-13, 71.835),
    (700, 3.614e-14, 88.667), (800, 1.170e-14, 124.64), (900, 5.245e-15, 181.05),
    (1000, 3.019e-15, 268.00),
])


def density_exponential(h_km):
    """Atmospheric density [kg/m^3] at altitude h [km], Vallado Eq. 8-33 / Table 8-4.

    Static model: no solar-flux or geomagnetic-storm dependence. That gap is
    exactly what in-situ neutral-density measurements address (Vallado Sec. 8.6.2).
    """
    if h_km < 0:
        raise ValueError("altitude below the surface")
    idx = np.searchsorted(_EXP_ATMOSPHERE[:, 0], h_km, side="right") - 1
    h0, rho0, H = _EXP_ATMOSPHERE[idx]
    return rho0 * np.exp(-(h_km - h0) / H)


def accel_drag(r, v, cd_area_over_mass, density_fn=density_exponential, rotating_atmosphere=True):
    """Drag acceleration [km/s^2], Vallado Eq. 8-28.

    cd_area_over_mass: Cd*A/m in m^2/kg (the inverse of Vallado's ballistic coefficient BC).
    Altitude uses a spherical Earth (Vallado notes ellipsoidal height is better; the
    difference is small for the exponential model's accuracy).
    """
    r = np.asarray(r, dtype=float)
    v = np.asarray(v, dtype=float)
    v_rel = v - np.cross([0.0, 0.0, OMEGA_EARTH], r) if rotating_atmosphere else v
    rho = density_fn(np.linalg.norm(r) - R_EARTH) * 1e9      # kg/m^3 -> kg/km^3
    cdam = cd_area_over_mass * 1e-6                           # m^2/kg -> km^2/kg
    vrel_mag = np.linalg.norm(v_rel)
    return -0.5 * cdam * rho * vrel_mag * v_rel


# --------------------------------------------------------------------------
# Secular J2 rates (mean elements)
# --------------------------------------------------------------------------

def j2_secular_rates(a, e, i, mu=MU_EARTH, re=R_EARTH, j2=J2):
    """Secular rates [rad/s] of RAAN, argument of perigee, mean anomaly (incl. n).

    Vallado Eq. 9-37 (RAAN), 9-39 (argp), 9-41 (mean anomaly, first-order J2).
    """
    n = np.sqrt(mu / a**3)
    p = a * (1.0 - e**2)
    k = n * j2 * (re / p) ** 2
    raan_dot = -1.5 * k * np.cos(i)
    argp_dot = 0.75 * k * (4.0 - 5.0 * np.sin(i) ** 2)
    M_dot = n + 0.75 * k * np.sqrt(1.0 - e**2) * (2.0 - 3.0 * np.sin(i) ** 2)
    return raan_dot, argp_dot, M_dot
