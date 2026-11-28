"""Mission-orbit design: Sun-synchronous and repeat-groundtrack orbits.

- Sun-synchronous: Vallado Sec. 11.4.1, Eq. 11-14 to 11-16
- Repeat groundtrack: Vallado Sec. 11.4.2, Algorithm 71 (second approach,
  iterating on a to hold revolutions per day, with J2 secular rates)
"""

import numpy as np

from .constants import MU_EARTH, R_EARTH, J2, OMEGA_EARTH, OMEGA_DOT_SUNSYNC
from .perturbations import j2_secular_rates


def sso_inclination(a, e=0.0, mu=MU_EARTH, re=R_EARTH, j2=J2):
    """Inclination [rad] for a Sun-synchronous orbit, Vallado Eq. 11-15."""
    cos_i = -2.0 * a**3.5 * OMEGA_DOT_SUNSYNC * (1.0 - e**2) ** 2 / (3.0 * re**2 * j2 * np.sqrt(mu))
    if abs(cos_i) > 1.0:
        raise ValueError("no Sun-synchronous solution at this semimajor axis")
    return np.arccos(cos_i)


def sso_semimajor_axis(i, e=0.0, mu=MU_EARTH, re=R_EARTH, j2=J2):
    """Semimajor axis [km] for a Sun-synchronous orbit at inclination i, Vallado Eq. 11-14."""
    a35 = -3.0 * re**2 * j2 * np.sqrt(mu) * np.cos(i) / (2.0 * OMEGA_DOT_SUNSYNC * (1.0 - e**2) ** 2)
    return a35 ** (1.0 / 3.5)


def repeat_groundtrack_sma(k_rev, k_day, i, e=0.0, tol=1e-10, max_iter=200, mu=MU_EARTH):
    """Semimajor axis [km] that repeats the groundtrack every k_rev revs in k_day days.

    Vallado Algorithm 71: n = k_revpday*(omega_earth - raan_dot) - (M0_dot + argp_dot).
    Note: uses Earth's inertial rotation rate (Vallado Sec. 3.2), not 2*pi/86400.
    """
    k_revpday = k_rev / k_day
    n = k_revpday * OMEGA_EARTH
    a = (mu / n**2) ** (1.0 / 3.0)
    for _ in range(max_iter):
        raan_dot, argp_dot, M_dot = j2_secular_rates(a, e, i, mu=mu)
        n_kep = np.sqrt(mu / a**3)
        M0_dot = M_dot - n_kep
        n = k_revpday * (OMEGA_EARTH - raan_dot) - (M0_dot + argp_dot)
        a_new = (mu / n**2) ** (1.0 / 3.0)
        if abs(a_new - a) < tol:
            return a_new
        a = a_new
    raise RuntimeError("repeat-groundtrack iteration did not converge")
