"""RV2COE / COE2RV checked against Vallado Examples 2-5 and 2-6, plus round trips."""

import numpy as np
from ocro.elements import rv2coe, coe2rv, circular_state

DEG = np.degrees


def test_vallado_example_2_5_rv2coe():
    r = [6524.834, 6862.875, 6448.296]          # km
    v = [4.901327, 5.533756, -1.976341]         # km/s
    o = rv2coe(r, v)
    assert abs(o["p"] - 11067.790) < 0.01
    assert abs(o["a"] - 36127.343) < 0.01
    assert abs(o["e"] - 0.832853) < 1e-6
    assert abs(DEG(o["i"]) - 87.870) < 1e-3
    assert abs(DEG(o["raan"]) - 227.898) < 1e-3
    assert abs(DEG(o["argp"]) - 53.38) < 1e-2
    assert abs(DEG(o["nu"]) - 92.335) < 1e-3
    # Vallado prints u = 145.605 49 deg, but his own inputs in that same line give
    # 145.719 deg and his identity u = argp + nu (Eq. 2-90) gives 145.715 deg.
    # Treat the printed value as an erratum; test the identity instead.
    assert abs(DEG(o["u"]) - DEG(o["argp"] + o["nu"])) < 1e-9
    assert abs(DEG(o["u"]) - 145.719) < 1e-2
    # Vallado mixes |r| = 11456.57 and 11456.67 in this example; exact is 11456.5716.
    # Rounding moves lam_true by ~1e-4 deg, so compare at 1e-3 deg.
    assert abs(DEG(o["lam_true"]) - 55.282587) < 1e-3
    assert abs(DEG(o["argp_true"]) - 247.806) < 1e-3


def test_vallado_example_2_6_coe2rv():
    r, v = coe2rv(11067.790, 0.83285, np.radians(87.87), np.radians(227.89),
                  np.radians(53.38), np.radians(92.335))
    assert np.allclose(r, [6525.344, 6861.535, 6449.125], atol=1e-3)
    assert np.allclose(v, [4.902276, 5.533124, -1.975709], atol=1e-6)


def test_round_trip_general_orbits():
    """The case that broke the HW cart2orb_mod: inclined, eccentric, any RAAN/argp."""
    rng = np.random.default_rng(42)
    for _ in range(500):
        a = rng.uniform(6800, 42000)
        e = rng.uniform(0.001, 0.8)
        i, raan, argp, nu = (np.radians(rng.uniform(1, 179)), *np.radians(rng.uniform(0, 360, 3)))
        p = a * (1 - e**2)
        r, v = coe2rv(p, e, i, raan, argp, nu)
        r2, v2 = coe2rv(**{k: rv2coe(r, v)[k] for k in ("p", "e", "i", "raan", "argp", "nu")})
        assert np.linalg.norm(r2 - r) < 1e-6        # < 1 mm
        assert np.linalg.norm(v2 - v) < 1e-9


def test_round_trip_circular_sso():
    """All orbital-data-center shells: circular, sun-synchronous -> argument of latitude u."""
    for u_deg in (0, 37, 90, 181, 300):
        r, v = circular_state(6378.137 + 650, np.radians(97.986), np.radians(120), np.radians(u_deg))
        o = rv2coe(r, v)
        assert o["orbit_type"] == "circular inclined"
        assert abs(DEG(o["u"]) - u_deg % 360) < 1e-6
        r2, _ = circular_state(o["p"], o["i"], o["raan"], o["u"])
        assert np.linalg.norm(r2 - r) < 1e-6
