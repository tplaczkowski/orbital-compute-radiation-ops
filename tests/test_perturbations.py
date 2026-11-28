"""Forces, propagation, and orbit design checked against Vallado and physics invariants."""

import numpy as np
from ocro.constants import MU_EARTH, R_EARTH, J2
from ocro.perturbations import accel_j2, density_exponential, accel_drag, j2_secular_rates
from ocro.elements import circular_state, rv2coe
from ocro.propagate import propagate
from ocro.design import sso_inclination, sso_semimajor_axis, repeat_groundtrack_sma


# ---------------- atmosphere ----------------

def test_vallado_example_8_4_density():
    # r = 7125.3489 km -> h = 747.2119 km -> rho = 2.121 985 4e-14 kg/m^3
    assert abs(density_exponential(747.2119) / 2.1219854e-14 - 1.0) < 1e-7


def test_density_continuous_at_table_boundaries():
    # Vallado: scale heights were adjusted to keep the model piecewise continuous
    for h in (150, 300, 500, 600, 700, 800, 900, 1000):
        below, above = density_exponential(h - 1e-6), density_exponential(h + 1e-6)
        assert abs(below / above - 1.0) < 0.05


def test_drag_decay_matches_analytical_rate():
    # Circular orbit, non-rotating atmosphere: da/dt = -rho*(Cd*A/m)*sqrt(mu*a)  (Vallado Sec. 9.6.2)
    a, cdam = R_EARTH + 400.0, 0.022  # Cd=2.2, A/m = 0.01 m^2/kg (Tom's HW3 case)
    r, v = circular_state(a, np.radians(51.6), 0.0, 0.0)
    acc = accel_drag(r, v, cdam, rotating_atmosphere=False)
    # Gauss VOP for circular orbit: da/dt = 2 a^2 v / mu * (a_tangential)
    da_dt = 2 * a**2 * np.linalg.norm(v) / MU_EARTH * np.dot(acc, v / np.linalg.norm(v))
    expected = -density_exponential(400.0) * 1e9 * cdam * 1e-6 * np.sqrt(MU_EARTH * a)
    assert abs(da_dt / expected - 1.0) < 1e-9
    assert abs(-da_dt * 1000 * 86400 - 368.0) < 1.0     # ~368 m/day (fixes HW3's 10x error)


# ---------------- J2 ----------------

def test_j2_acceleration_is_gradient_of_potential():
    def U(r):  # J2 disturbing potential
        rm = np.linalg.norm(r)
        return -MU_EARTH * J2 * R_EARTH**2 / (2 * rm**3) * (3 * (r[2] / rm) ** 2 - 1)
    r, h = np.array([4000.0, -3000.0, 5000.0]), 1e-3
    grad = np.array([(U(r + h * e) - U(r - h * e)) / (2 * h) for e in np.eye(3)])
    assert np.allclose(accel_j2(r), grad, rtol=1e-6)


def test_numerical_node_drift_matches_vallado_eq_9_37():
    # Propagate a 650 km SSO for 5 days with J2; mean RAAN drift must match Eq. 9-37
    a = R_EARTH + 650.0
    i = sso_inclination(a)
    r0, v0 = circular_state(a, i, 0.0, 0.0)
    t = np.linspace(0, 5 * 86400, 4000)
    _, r, v = propagate(r0, v0, t)
    raan = np.unwrap([rv2coe(ri, vi)["raan"] for ri, vi in zip(r, v)])
    slope = np.polyfit(t, raan, 1)[0]                      # least squares removes short-period wiggle
    raan_dot, _, _ = j2_secular_rates(a, 0.0, i)
    assert abs(slope / raan_dot - 1.0) < 0.01
    assert abs(np.degrees(slope) * 86400 - 0.9856) < 0.01  # Sun-synchronous: ~0.9856 deg/day


def test_two_body_energy_conserved():
    r0, v0 = circular_state(R_EARTH + 500.0, np.radians(45), 0.3, 0.0)
    _, r, v = propagate(r0, v0, np.linspace(0, 86400, 200), j2=False)
    E = 0.5 * np.sum(v**2, axis=1) - MU_EARTH / np.linalg.norm(r, axis=1)
    assert np.ptp(E) / abs(E[0]) < 1e-9


# ---------------- design ----------------

def test_vallado_example_11_2_sun_synchronous():
    # 800 km circular -> i = 98.6 deg
    i = sso_inclination(R_EARTH + 800.0)
    assert abs(np.degrees(i) - 98.6) < 0.01
    # same inclination, e = 0.2 -> a = 7346.846 km
    a = sso_semimajor_axis(np.radians(98.6), e=0.2)
    assert abs(a - 7346.846) < 0.5


def test_sso_inclinations_for_odc_altitudes():
    for h, inc in ((510, 97.44), (650, 97.986), (705, 98.208)):
        assert abs(np.degrees(sso_inclination(R_EARTH + h)) - inc) < 0.005


def test_repeat_groundtrack_algorithm_71():
    # 385 revs in 27 days at 98.5705 deg (Tom's AAE 590 HW4 P3; submitted answer 7177.875 km)
    a = repeat_groundtrack_sma(385, 27, np.radians(98.5705))
    assert abs(a - 7177.875) < 0.05
