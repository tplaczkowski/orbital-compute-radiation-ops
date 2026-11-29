import numpy as np

from ocro.upsets import (TAIL_MIN_INDEX, Weibull, range_al, energy_from_range, shielded_spectrum,
                         spectrum, event_rates, fit_spectrum, Chip, E_GRID, KNOTS,
                         unshadowed_solid_angle)


def test_range_matches_pstar_and_google():
    assert np.isclose(range_al(10.0), 0.1695, rtol=1e-6)
    assert np.isclose(range_al(100.0), 9.98, rtol=1e-6)
    # Google (arXiv:2511.19468): 67 MeV protons range ~18 mm Al
    assert abs(range_al(67.0) / 2.70 * 10 - 18.0) < 1.0
    assert np.isclose(energy_from_range(range_al(42.0)), 42.0)


def test_zero_shield_is_identity():
    E = np.array([5.0, 30.0, 300.0])
    assert np.allclose(shielded_spectrum(E, 2.0, 2.5, 0.0), spectrum(E, 2.0, 2.5))


def test_shield_conserves_particles_that_get_through():
    # integral over E_out behind shield == integral over E_in above cutoff outside
    t = 10.0
    Ecut = energy_from_range(t * 0.1 * 2.70)
    Eout = np.geomspace(1e-3, 5000, 20000)
    Ein = np.geomspace(Ecut * (1 + 1e-9), 5000, 20000)
    behind = np.trapezoid(shielded_spectrum(Eout, 1.0, 2.0, t), Eout)
    outside = np.trapezoid(spectrum(Ein, 1.0, 2.0), Ein)
    assert abs(behind / outside - 1) < 0.02


def test_weibull_anchor_and_limits():
    w = Weibull.anchored(2e-9, 67.0)
    assert np.isclose(w(67.0), 2e-9)
    assert w(5.0) == 0.0
    assert w(1e5) <= w.sat * (1 + 1e-12)


def test_rate_with_flat_cross_section_equals_4pi_flux_integral():
    chip = Chip("flat", {"x": Weibull(sat=1e-9, E0=0.0, W=1e-6, s=1.0)})
    j25 = np.array([1.0]); j50 = np.array([2.0 ** -3.0]); j100 = np.array([4.0 ** -3.0])
    r = event_rates(j25, j50, j100, chip, t_mm_al=0.0)["x"][0]
    _, G = fit_spectrum(j25, j50, j100)
    expect = 4 * np.pi * 1e-9 * np.trapezoid(spectrum(E_GRID[None, :], 1.0, G)[0], E_GRID)
    assert np.isclose(r, expect, rtol=1e-6)


def test_piecewise_spectrum_hits_channels_and_steepens_tail():
    j25, j50, j100 = np.array([10.0]), np.array([6.0]), np.array([4.0])   # flat (SAA-like)
    _, G = fit_spectrum(j25, j50, j100)
    f = spectrum(np.array([[25.0, 50.0, 100.0, 200.0]]), j25[:, None], G)[0]
    assert np.allclose(f[:3], [10.0, 6.0, 4.0])
    assert np.isclose(f[3], 4.0 * 2.0 ** -TAIL_MIN_INDEX[0])   # AP9-shape floor above 100 MeV
    # a soft (SEP-like) spectrum keeps its own steeper index above 100 MeV
    _, G2 = fit_spectrum(np.array([10.0]), np.array([1.0]), np.array([0.1]))
    assert np.isclose(G2[0, 2], np.log2(10.0))


def test_polar_cap_keeps_hard_solar_tail():
    j = (np.array([10.0, 10.0]), np.array([5.0, 5.0]), np.array([2.5, 2.5]))   # index 1
    _, G = fit_spectrum(*j, trapped=np.array([True, False]))
    assert np.isclose(G[0, 4], TAIL_MIN_INDEX[2])   # trapped: AP9-shaped cutoff
    assert np.isclose(G[1, 4], 1.0)        # solar: measured index carried on


def test_earth_shadow_solid_angle():
    assert np.isclose(unshadowed_solid_angle(1e9), 4 * np.pi, rtol=1e-6)
    om = unshadowed_solid_angle(830.0)
    assert 8.5 < om < 10.0                 # ~27% of the sky is Earth at 830 km


def test_tabulated_matches_power_law_path():
    from ocro.upsets import event_rates_tabulated
    chip = Chip("x", {"u": Weibull.anchored(2e-9, 67.0)})
    Ep = np.geomspace(1.0, 2000.0, 60)
    J = 4 * np.pi * spectrum(Ep, 1.0, 2.0)                 # omni, plain power law
    r_tab = event_rates_tabulated(Ep, J[None, :], chip, 10.0)["u"][0]
    j = np.array([1.0]); _, G = fit_spectrum(j, j * 2.0 ** -2, j * 4.0 ** -2, trapped=False)
    r_pl = event_rates(j, j * 2.0 ** -2, j * 4.0 ** -2, chip, 10.0, trapped=False)["u"][0]
    assert abs(r_tab / r_pl - 1) < 0.03
