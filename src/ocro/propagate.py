"""Numerical propagation (Cowell's formulation, Vallado Sec. 8.4).

Integrates r'' = a_two_body + a_J2 (+ a_drag optional) with a high-order
adaptive Runge-Kutta (DOP853). Tolerances follow Vallado Sec. 8.5 guidance:
tight enough that integration error is far below model error.
"""

import numpy as np
from scipy.integrate import solve_ivp

from .perturbations import accel_two_body, accel_j2, accel_drag


def propagate(r0, v0, t_eval, j2=True, cd_area_over_mass=None, rtol=1e-11, atol=1e-9):
    """Propagate a state over times t_eval [s from epoch].

    Returns (t, r[N,3], v[N,3]). Set cd_area_over_mass (m^2/kg) to add drag.
    """
    t_eval = np.asarray(t_eval, dtype=float)

    def rhs(_t, y):
        r, v = y[:3], y[3:]
        a = accel_two_body(r)
        if j2:
            a = a + accel_j2(r)
        if cd_area_over_mass is not None:
            a = a + accel_drag(r, v, cd_area_over_mass)
        return np.concatenate([v, a])

    sol = solve_ivp(rhs, (t_eval[0], t_eval[-1]), np.concatenate([r0, v0]),
                    method="DOP853", t_eval=t_eval, rtol=rtol, atol=atol)
    if not sol.success:
        raise RuntimeError(sol.message)
    return sol.t, sol.y[:3].T, sol.y[3:].T
