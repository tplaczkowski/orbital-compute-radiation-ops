"""Proton single-event upset (SEU) rate model.

Chain:  measured channels -> spectrum outside -> spectrum behind shielding
        -> x Weibull cross-section -> events per chip per second.

1. Spectrum. MEPED gives differential flux at 25, 50, 100 MeV. Per sample we use
   a piecewise power law through those three points. Above 100 MeV there is no
   measurement, so the index is not allowed to be flatter than the AP9 trapped
   spectrum shape (median SAA indices from AP9 along SSO orbits 650-2000 km:
   1.8 for 100-200 MeV, 4.7 for 200-400 MeV, 4.4 above 400 MeV).
   (Earlier versions used AP8 shapes 1.6 / 2.7 / 4.0, which overstated rates ~10%.)
   Without this, a flat SAA spectrum extrapolated to GeV overstates rates ~30x.

2. Shielding. Continuous slowing down in aluminum, Bragg-Kleeman range law
   R(E) = a * E^b  [g/cm^2], fitted to NIST PSTAR CSDA ranges for Al
   (0.1695 g/cm^2 at 10 MeV, 9.98 g/cm^2 at 100 MeV). Check: 67 MeV -> 18 mm,
   matching Google's stated ~18 mm Al range (arXiv:2511.19468).
   Nuclear attenuation in the shield is ignored (a few % per cm, conservative).
   A proton seen at E_out behind thickness t had E_in = R^-1(R(E_out) + t), and
       j_out(E_out) = j_in(E_in) * dE_in/dE_out = j_in(E_in) * (E_out/E_in)^(b-1)

3. Cross-section. Weibull: sigma(E) = s_sat * (1 - exp(-((E-E0)/W)^s)), E > E0.
   s_sat is anchored so sigma(E_beam) equals the beam-test cross-section.

4. Rate = Omega * integral j_out(E) sigma(E) dE   [events / s / chip]
   MEPED flux is per steradian. Omega = 4*pi minus the solid angle blocked by the
   Earth (plus ~100 km of atmosphere): about 9.2 sr at 830 km, not 12.6.

Ignored here (documented, add later): galactic cosmic rays, proton direct
ionization at < few MeV, trapped electrons.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

AL_DENSITY = 2.70                              # g/cm^3
_R10, _R100 = 0.1695, 9.98                     # NIST PSTAR CSDA range, Al, g/cm^2
BK_B = np.log10(_R100 / _R10)                  # ~1.77
BK_A = _R10 / 10.0 ** BK_B
GAMMA_MIN, GAMMA_MAX = 0.5, 6.0


def range_al(E):
    """CSDA range in aluminum [g/cm^2] for proton energy E [MeV]."""
    return BK_A * np.asarray(E, float) ** BK_B


def energy_from_range(R):
    return (np.asarray(R, float) / BK_A) ** (1.0 / BK_B)


KNOTS = np.array([25.0, 50.0, 100.0, 200.0, 400.0])
TAIL_MIN_INDEX = (1.8, 4.7, 4.4)    # 100-200, 200-400, >400 MeV (AP9 trapped shape)


def _index(ja, jb, ratio):
    with np.errstate(divide="ignore", invalid="ignore"):
        g = -np.log(np.asarray(jb, float) / np.asarray(ja, float)) / np.log(ratio)
    return np.clip(np.where(np.isfinite(g), g, GAMMA_MAX), GAMMA_MIN, GAMMA_MAX)


def fit_spectrum(j25, j50, j100, trapped=True):
    """Per-sample spectral indices for each segment. Returns (j25, G) with G shape (N, 5):
    segments <50 (and below 25), 50-100, 100-200, 200-400, >400 MeV.

    trapped: bool or bool array. Where True (radiation belts / SAA) the tail above
    100 MeV is steepened to at least the AP8 trapped shape. Where False (polar cap,
    solar particles) the measured 50-100 MeV index is carried on unchanged: solar
    events like GLE77 have hard spectra that reach GeV, and the trapped cutoff would
    wrongly delete them.
    """
    j25 = np.maximum(np.asarray(j25, float), 1e-30)
    g1 = _index(j25, j50, 2.0)
    g2 = _index(j50, j100, 2.0)
    tr = np.broadcast_to(np.asarray(trapped, bool), g2.shape)
    tails = [np.where(tr, np.maximum(g2, m), g2) for m in TAIL_MIN_INDEX]
    G = np.stack([g1, g2] + tails, axis=-1)
    return j25, G


def spectrum(E, j25, G):
    """Piecewise power law, continuous at the knots. E (..., M), j25 (..., 1), G (..., 5)."""
    E = np.asarray(E, float)
    G = np.asarray(G, float)
    if G.ndim == 0 or G.shape[-1] != 5:          # single index: plain power law
        return j25 * (E / 25.0) ** (-G)
    logj = np.log(j25) - G[..., 0:1] * np.log(np.minimum(E, 50.0) / 25.0)
    for k in range(1, 5):
        lo, hi = KNOTS[k], (KNOTS[k + 1] if k + 1 < 5 else np.inf)
        seg = np.clip(E, lo, hi)
        logj = logj - G[..., k:k + 1] * np.log(seg / lo)
    return np.exp(logj)


def shielded_spectrum(E_out, j25, G, t_mm_al):
    """Flux behind t mm of Al at energies E_out (MeV)."""
    t = t_mm_al * 0.1 * AL_DENSITY
    E_out = np.asarray(E_out, float)
    E_in = energy_from_range(range_al(E_out) + t)
    return spectrum(E_in, j25, G) * (E_out / E_in) ** (BK_B - 1.0)


@dataclass
class Weibull:
    sat: float          # cm^2 per chip
    E0: float = 10.0    # MeV onset
    W: float = 30.0     # MeV width
    s: float = 1.5      # shape

    def __call__(self, E):
        x = np.clip((np.asarray(E, float) - self.E0) / self.W, 0, None)
        return self.sat * (1.0 - np.exp(-x ** self.s))

    @classmethod
    def anchored(cls, sigma_at_beam, E_beam, **kw):
        w = cls(sat=1.0, **kw)
        return cls(sat=sigma_at_beam / w(E_beam), **kw)


@dataclass
class Chip:
    name: str
    effects: dict = field(default_factory=dict)   # effect -> Weibull
    beam_MeV: float = 67.0
    source: str = ""


def unshadowed_solid_angle(alt_km, atmosphere_km=100.0):
    """Solid angle [sr] not blocked by the Earth + atmosphere, seen from altitude."""
    from ocro.constants import R_EARTH
    sin_t = (R_EARTH + atmosphere_km) / (R_EARTH + np.asarray(alt_km, float))
    cos_t = np.sqrt(1.0 - np.clip(sin_t, 0, 1) ** 2)
    return 4 * np.pi - 2 * np.pi * (1.0 - cos_t)


E_GRID = np.geomspace(1.0, 2000.0, 400)            # MeV, behind-shield energies


def event_rates(j25, j50, j100, chip: Chip, t_mm_al=10.0, E=E_GRID, trapped=True,
                solid_angle=4 * np.pi):
    """Events per second per chip for each effect, for every sample.

    j25, j50, j100: MEPED differential flux (per sr) arrays of length N.
    solid_angle: sr; pass unshadowed_solid_angle(alt) for measured LEO data.
    Returns dict effect -> array(N).
    """
    j25, G = fit_spectrum(j25, j50, j100, trapped)
    j = shielded_spectrum(E[None, :], j25[:, None], G, t_mm_al)   # (N, M)
    out = {}
    for eff, sig in chip.effects.items():
        out[eff] = solid_angle * np.trapezoid(j * sig(E)[None, :], E, axis=1)
    return out


# ---- Chips (beam-test anchors) -------------------------------------------
# Google Trillium TPU v6e, 67 MeV protons, UC Davis CNL (arXiv:2511.19468, Sec. 4.3).
# Note the beam passed ~1 mm Al chassis + PCB + heatsink before the die, so these
# are cross-sections for a degraded spectrum; treated as 67 MeV here (documented).
TPU = Chip(
    name="Google TPU (Trillium v6e)",
    beam_MeV=67.0,
    source="arXiv:2511.19468 Sec 4.3, 67 MeV protons",
    effects={
        "HBM uncorrectable (UECC)":   Weibull.anchored(2e-9, 67.0),
        "Silent data corruption":      Weibull.anchored(8.3e-10, 67.0),
        "Core/SRAM upset":             Weibull.anchored(7e-10, 67.0),
        "Crash (SEFI)":                Weibull.anchored(2e-11, 67.0),
    },
)

# NVIDIA GPU proxy. Crash cross-section from NASA GSFC proton test of the GTX 1050
# at 200 MeV (Wyrwas 2017, NTRS 20170009005): 13 system halts over the summed
# effective fluence -> ~2.8e-11 cm^2/device (TODO: re-derive by hand from Table 4).
# No public proton data for H100;
# HBM-type effects borrowed from the TPU test (same HBM technology class).
GPU = Chip(
    name="NVIDIA GPU (H100-class proxy)",
    beam_MeV=200.0,
    source="NASA NTRS 20170009005 (GTX 1050, 200 MeV) + TPU HBM numbers",
    effects={
        "HBM uncorrectable (UECC)":   Weibull.anchored(2e-9, 67.0),
        "Silent data corruption":      Weibull.anchored(8.3e-10, 67.0),
        "Crash (SEFI)":                Weibull.anchored(2.8e-11, 200.0),
    },
)


def event_rates_tabulated(E_pts, J_omni, chip: Chip, t_mm_al=10.0, E=E_GRID):
    """Events/s/chip from a tabulated OMNIDIRECTIONAL differential spectrum (e.g. AP9 output).

    E_pts (M,) MeV ascending; J_omni (N, M) #/cm2/s/MeV. Log-log interpolation; zero outside
    the tabulated range (AP9 trapped protons end at 2000 MeV). Same shielding and Weibull
    math as event_rates, so the two are directly comparable.
    """
    E_pts = np.asarray(E_pts, float); J = np.atleast_2d(np.asarray(J_omni, float))
    t = t_mm_al * 0.1 * AL_DENSITY
    E_in = energy_from_range(range_al(E) + t)                       # (K,)
    lx = np.log(E_pts); ly = np.log(np.maximum(J, 1e-300))
    li = np.empty((J.shape[0], E.size))
    for n in range(J.shape[0]):
        li[n] = np.interp(np.log(E_in), lx, ly[n], left=-np.inf, right=-np.inf)
    j_in = np.where(np.isfinite(li), np.exp(li), 0.0)
    j_out = j_in * (E / E_in) ** (BK_B - 1.0)
    return {eff: np.trapezoid(j_out * sig(E)[None, :], E, axis=1) for eff, sig in chip.effects.items()}
