"""Kepler's equation (elliptical case).

Vallado Sec. 2.2.5, Algorithm 2 (KepEqtnE).
"""

import numpy as np


def solve_kepler_E(M, e, tol=1e-12, max_iter=100):
    """Eccentric anomaly E [rad] from mean anomaly M [rad] and eccentricity e < 1.

    Newton-Raphson with Vallado's starting guess (Alg. 2):
    E0 = M - e if (-pi < M < 0) or (M > pi), else M + e.
    """
    if not 0.0 <= e < 1.0:
        raise ValueError("solve_kepler_E handles elliptical orbits only (0 <= e < 1)")
    M = np.mod(M, 2.0 * np.pi)
    if M > np.pi:
        E = M - e
    else:
        E = M + e
    for _ in range(max_iter):
        dE = (M - E + e * np.sin(E)) / (1.0 - e * np.cos(E))
        E += dE
        if abs(dE) < tol:
            return E
    raise RuntimeError("Kepler's equation did not converge")


def E_to_nu(E, e):
    """True anomaly from eccentric anomaly (Vallado Eq. 2-9)."""
    return 2.0 * np.arctan2(np.sqrt(1.0 + e) * np.sin(E / 2.0),
                            np.sqrt(1.0 - e) * np.cos(E / 2.0)) % (2.0 * np.pi)


def nu_to_E(nu, e):
    """Eccentric anomaly from true anomaly."""
    return 2.0 * np.arctan2(np.sqrt(1.0 - e) * np.sin(nu / 2.0),
                            np.sqrt(1.0 + e) * np.cos(nu / 2.0)) % (2.0 * np.pi)


def M_to_nu(M, e):
    """True anomaly [rad] from mean anomaly [rad]."""
    return E_to_nu(solve_kepler_E(M, e), e)


def nu_to_M(nu, e):
    """Mean anomaly [rad] from true anomaly [rad]."""
    E = nu_to_E(nu, e)
    return (E - e * np.sin(E)) % (2.0 * np.pi)
