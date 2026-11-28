"""Kepler's equation checked against Vallado Example 2-1."""

import numpy as np
from ocro.kepler import solve_kepler_E, M_to_nu, nu_to_M


def test_vallado_example_2_1():
    # GIVEN: M = 235.4 deg, e = 0.4
    # Vallado's converged answer (Table 2-2): E = 220.512 074 767 522 deg
    # (3.848 661 46 rad in the text is only the 2nd iteration -- don't use it)
    E = solve_kepler_E(np.radians(235.4), 0.4)
    assert abs(np.degrees(E) - 220.512074767522) < 1e-9


def test_round_trip_mean_true_anomaly():
    # M -> nu -> M must return the same M for many cases
    for e in (0.0, 0.001, 0.1, 0.7):
        for M_deg in (0.0, 45.0, 179.9, 270.0, 359.0):
            M = np.radians(M_deg)
            assert abs(nu_to_M(M_to_nu(M, e), e) - M) < 1e-10
