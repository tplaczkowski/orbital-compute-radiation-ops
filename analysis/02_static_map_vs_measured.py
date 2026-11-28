"""Static radiation map (AP8, the classic design model) vs what MetOp actually measured.

AP8 = NASA trapped-proton model, run through IRBEM (via SpacePy).
Needs SpacePy:  pip install spacepy
Run from repo root:  python analysis/02_static_map_vs_measured.py

Unit note: MEPED omni flux is per steradian; AP8 is omnidirectional.
Assuming isotropy, j_omni = 4*pi * j.   Both are differential at 25 MeV (#/cm2 s MeV).
"""
from pathlib import Path
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import spacepy.coordinates as spc
import spacepy.irbempy as ib
import spacepy.time as spt

from ocro.constants import R_EARTH
from ocro.poes import read_sem2, polar_cap

warnings.filterwarnings("ignore")
RAW, OUT = Path("data/raw"), Path("figures")
DAYS = ["20251101", "20251110", "20251111", "20251112", "20251113"]
STEP = 15                 # every 15th sample = 30 s
E_MEV = 25.0
TXT, TXT2, GRID = "#191919", "#666666", "#e6e6e6"
MEAS, MODEL = "#2370cd", "#e8772e"   # series 1 (blue), series 2 (orange)


def ap8_along_track(d, idx):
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


rows = {}
for day in DAYS:
    for sat in ("m01", "m03"):
        d = read_sem2(RAW / f"poes_{sat}_{day}_proc.nc")
        idx = np.arange(0, len(d), STEP)
        idx = idx[np.isfinite(d.flux["p1"][idx]) & np.isfinite(d.alt[idx])]
        meas = 4 * np.pi * d.flux["p1"][idx]
        model = ap8_along_track(d, idx)
        rows[(day, sat)] = dict(t=d.time[idx], meas=meas, model=model,
                                pc=polar_cap(d)[idx], lat=d.lat[idx])
        print(day, d.sat, f"n={idx.size}",
              f"meas mean {meas.mean():.3g}  AP8 mean {model.mean():.3g}")

# ---- summary: daily orbit-averaged flux, measured vs AP8 (both sats pooled)
summary = []
for day in DAYS:
    m = np.concatenate([rows[(day, s)]["meas"] for s in ("m01", "m03")])
    a = np.concatenate([rows[(day, s)]["model"] for s in ("m01", "m03")])
    pc = np.concatenate([rows[(day, s)]["pc"] for s in ("m01", "m03")])
    summary.append(dict(day=day, meas=m.mean(), ap8=a.mean(),
                        meas_pc=m[pc].mean(), ap8_pc=a[pc].mean(),
                        pc_share=m[pc].sum() / m.sum()))
print("\nday       meas_avg   AP8_avg   ratio   polar-cap share of measured dose")
for s in summary:
    print(f"{s['day']}  {s['meas']:9.3g} {s['ap8']:9.3g} {s['meas']/s['ap8']:6.2f}x"
          f"   {100*s['pc_share']:5.1f}%")

# ---- figure
plt.rcParams.update({"font.size": 10, "text.color": TXT, "axes.labelcolor": TXT,
                     "xtick.color": TXT2, "ytick.color": TXT2, "axes.edgecolor": GRID})
fig = plt.figure(figsize=(12, 9))
gs = fig.add_gridspec(3, 1, height_ratios=[1, 1, 1.1], hspace=0.55)

def track(ax, day, title, hours=6):
    r = rows[(day, "m01")]
    t0 = r["t"][0]
    keep = r["t"] < t0 + np.timedelta64(hours, "h")
    hrs = (r["t"][keep] - t0) / np.timedelta64(1, "h")
    floor = 1e-1
    ax.semilogy(hrs, np.clip(r["meas"][keep], floor, None), color=MEAS, lw=1.5,
                label="Measured (MetOp-B)")
    ax.semilogy(hrs, np.clip(r["model"][keep], floor, None), color=MODEL, lw=1.5,
                label="AP8-MAX static model")
    ax.set_ylim(floor, 3e3); ax.set_xlim(0, hours)
    ax.grid(color=GRID, lw=0.5)
    ax.set_title(title, loc="left", fontsize=11, fontweight="bold")
    ax.set_ylabel("25 MeV flux\n(#/cm²·s·MeV)")
    return ax

ax1 = track(fig.add_subplot(gs[0]), "20251101", "Quiet day (1 Nov 2025), first 6 h: model finds the SAA passes but runs low")
ax1.legend(loc="upper right", frameon=False, ncol=2)
ax2 = track(fig.add_subplot(gs[1]), "20251112", "Storm day (12 Nov 2025), first 6 h: big polar-cap spikes the model says are zero")
ax2.set_xlabel("hours into day (UTC)")

ax3 = fig.add_subplot(gs[2])
x = np.arange(len(DAYS)); w = 0.38
ax3.bar(x - w/2 - 0.01, [s["meas"] for s in summary], w, color=MEAS, label="Measured")
ax3.bar(x + w/2 + 0.01, [s["ap8"] for s in summary], w, color=MODEL, label="AP8-MAX")
for i, s in enumerate(summary):
    ax3.text(x[i] - w/2, s["meas"] + 0.6, f"{s['meas']/s['ap8']:.1f}×", ha="center",
             fontsize=9, color=TXT)
ax3.set_xticks(x, ["1 Nov\n(quiet)", "10 Nov", "11 Nov\n(GLE77)", "12 Nov", "13 Nov"])
ax3.set_ylabel("orbit-average flux\n(#/cm²·s·MeV)"); ax3.set_ylim(0, 36)
ax3.grid(axis="y", color=GRID, lw=0.5)
ax3.legend(frameon=False, loc="upper left")
ax3.set_title("Orbit-averaged 25 MeV flux per day (MetOp-B + C): label = measured ÷ model",
              loc="left", fontsize=11, fontweight="bold")

fig.suptitle("The design map vs the sky: AP8 can't see solar storms",
             x=0.06, ha="left", fontsize=13, fontweight="bold")
fig.text(0.06, 0.01, "Measured: NOAA SEM-2 MEPED omni P1, ×4π for omnidirectional. "
         "Model: AP8-MAX trapped protons via IRBEM/SpacePy. MetOp ~830 km SSO.",
         color=TXT2, fontsize=8)
fig.savefig(OUT / "02_static_map_vs_measured.png", dpi=150, bbox_inches="tight",
            facecolor="white")
