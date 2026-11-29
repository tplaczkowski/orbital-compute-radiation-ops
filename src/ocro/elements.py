"""Classical orbital elements <-> position/velocity.

Vallado Sec. 2.5 (Algorithm 9, RV2COE) and Sec. 2.6 (Algorithm 10, COE2RV),
including the special cases Vallado defines for circular and equatorial orbits.
All orbital-data-center shells are near-circular, so the circular-inclined case
(argument of latitude u replaces argp and nu) matters most here.

Angles are radians throughout.
"""

import numpy as np

from .constants import MU_EARTH

_SMALL = 1e-10  # Vallado uses a small tolerance to flag circular / equatorial


def _angle(a, b):
    """Angle between vectors a and b in [0, pi]."""
    c = np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))
    return np.arccos(np.clip(c, -1.0, 1.0))


def rv2coe(r, v, mu=MU_EARTH):
    """Vallado Algorithm 9 (RV2COE).

    Returns a dict with p, a, e, i, raan, argp, nu, plus the special-case angles
    u (argument of latitude), lam_true (true longitude) and argp_true
    (true longitude of periapsis), and 'orbit_type'.
    """
    r = np.asarray(r, dtype=float)
    v = np.asarray(v, dtype=float)
    rmag, vmag = np.linalg.norm(r), np.linalg.norm(v)

    h = np.cross(r, v)
    hmag = np.linalg.norm(h)
    n = np.cross([0.0, 0.0, 1.0], h)          # node vector K x h
    nmag = np.linalg.norm(n)

    e_vec = ((vmag**2 - mu / rmag) * r - np.dot(r, v) * v) / mu
    e = np.linalg.norm(e_vec)

    energy = vmag**2 / 2.0 - mu / rmag
    a = -mu / (2.0 * energy) if abs(e - 1.0) > _SMALL else np.inf
    p = hmag**2 / mu

    i = np.arccos(np.clip(h[2] / hmag, -1.0, 1.0))

    circular = e < _SMALL
    equatorial = (i < _SMALL) or (abs(i - np.pi) < _SMALL)
    if circular and equatorial:
        orbit_type = "circular equatorial"
    elif circular:
        orbit_type = "circular inclined"
    elif equatorial:
        orbit_type = "elliptical equatorial"
    else:
        orbit_type = "elliptical inclined"

    raan = argp = nu = np.nan
    u = lam_true = argp_true = np.nan

    if not equatorial:
        raan = np.arccos(np.clip(n[0] / nmag, -1.0, 1.0))
        if n[1] < 0:
            raan = 2.0 * np.pi - raan

    if not circular and not equatorial:
        argp = _angle(n, e_vec)
        if e_vec[2] < 0:
            argp = 2.0 * np.pi - argp

    if not circular:
        nu = _angle(e_vec, r)
        if np.dot(r, v) < 0:
            nu = 2.0 * np.pi - nu

    # Special-case angles (computed whenever they are defined)
    if not equatorial:
        u = _angle(n, r)
        if r[2] < 0:
            u = 2.0 * np.pi - u
    if not circular:
        argp_true = np.arccos(np.clip(e_vec[0] / e, -1.0, 1.0))
        if e_vec[1] < 0:
            argp_true = 2.0 * np.pi - argp_true
        if i > np.pi / 2:
            argp_true = 2.0 * np.pi - argp_true
    lam_true = np.arccos(np.clip(r[0] / rmag, -1.0, 1.0))
    if r[1] < 0:
        lam_true = 2.0 * np.pi - lam_true

    return dict(p=p, a=a, e=e, i=i, raan=raan, argp=argp, nu=nu,
                u=u, lam_true=lam_true, argp_true=argp_true, orbit_type=orbit_type)


def _rot1(t):
    c, s = np.cos(t), np.sin(t)
    return np.array([[1, 0, 0], [0, c, s], [0, -s, c]])


def _rot3(t):
    c, s = np.cos(t), np.sin(t)
    return np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])


def coe2rv(p, e, i, raan, argp, nu, u=None, lam_true=None, argp_true=None, mu=MU_EARTH):
    """Vallado Algorithm 10 (COE2RV).

    Special cases (Vallado's substitutions):
      circular equatorial  -> argp = raan = 0, nu = lam_true
      circular inclined    -> argp = 0, nu = u
      elliptical equatorial -> raan = 0, argp = argp_true
    """
    equatorial = (i < _SMALL) or (abs(i - np.pi) < _SMALL)
    circular = e < _SMALL
    if circular and equatorial:
        argp, raan, nu = 0.0, 0.0, lam_true
    elif circular:
        argp, nu = 0.0, u
    elif equatorial:
        raan, argp = 0.0, argp_true

    r_pqw = np.array([p * np.cos(nu), p * np.sin(nu), 0.0]) / (1.0 + e * np.cos(nu))
    v_pqw = np.sqrt(mu / p) * np.array([-np.sin(nu), e + np.cos(nu), 0.0])

    # r_ijk = ROT3(-raan) ROT1(-i) ROT3(-argp) r_pqw  (Vallado Eq. 2-? / Ex. 2-6)
    T = _rot3(-raan) @ _rot1(-i) @ _rot3(-argp)
    return T @ r_pqw, T @ v_pqw


def circular_state(a, i, raan, u, mu=MU_EARTH):
    """Convenience: state for a circular orbit from a, i, raan, argument of latitude u."""
    # equatorial circular orbits use true longitude (Vallado Alg. 10 special case): lam_true = raan + u
    return coe2rv(a, 0.0, i, raan, 0.0, 0.0, u=u, lam_true=raan + u, mu=mu)
