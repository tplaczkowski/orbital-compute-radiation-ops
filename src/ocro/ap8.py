"""AP8-MAX trapped-proton model along a track (IRBEM via SpacePy, optional dependency)."""
import numpy as np
import spacepy.coordinates as spc
import spacepy.irbempy as ib
import spacepy.time as spt

from ocro.constants import R_EARTH


def ap8_along_track(d, idx, E_MEV=25.0):
    t = spt.Ticktock([str(x) for x in d.time[idx].astype("datetime64[s]")], "ISO")
    r = 1.0 + d.alt[idx] / R_EARTH
    loci = spc.Coords(np.column_stack([r, d.lat[idx], d.lon[idx]]), "GEO", "sph",
                      use_irbem=True)
    loci.ticks = t
    f = ap8max_diff_protons(E_MEV, loci)
    return np.where(np.isfinite(f) & (f > 0), f, 0.0)


def ap8max_diff_protons(energy, loci):
    """Vectorized AP8-MAX differential proton flux.

    spacepy's get_AEP8 passes ntmax=1 to IRBEM, so it returns only the first
    point. This is the same IRBEM call (fly_in_nasa_aeap1) with ntmax = N.
    """
    import ctypes
    import spacepy.irbempy as _ib
    lib, int4, real8 = _ib.irbemlib, _ib.int4, _ib.real8
    n = len(loci)
    omni = {k: [0] * n for k in ['Kp', 'Dst', 'dens', 'velo', 'Pdyn', 'ByIMF', 'BzIMF',
                                 'G1', 'G2', 'G3', 'W1', 'W2', 'W3', 'W4', 'W5', 'W6']}
    d = _ib.prep_irbem(ticks=loci.ticks, loci=loci, omnivals=omni)
    c = _ib.prep_ctypes(d)
    nemax, ntmax = d['nalp_max'], d['ntime_max']
    assert n <= ntmax
    E = np.zeros((2, nemax)); E[:, 0] = energy
    flux = np.empty((ntmax, nemax), np.float64)
    lib.fly_in_nasa_aeap1(
        int4(n), c['sysaxes'], int4(4), int4(1), int4(1),        # 4 = AP8-MAX, 1 = diff
        E.ctypes.data_as(ctypes.POINTER((real8 * 2) * nemax)),
        c['iyearsat'], c['idoysat'], c['utsat'], c['xin1'], c['xin2'], c['xin3'],
        flux.ctypes.data_as(ctypes.POINTER((real8 * ntmax) * nemax)))
    out = flux.reshape(-1)[:n].copy()   # Fortran flux(ntime, nene): column-major
    out[np.isclose(out, d['badval'])] = np.nan
    return out
