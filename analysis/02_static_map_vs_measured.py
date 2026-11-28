"""Static radiation map (AP8, the classic design model) vs what MetOp actually measured.

AP8 = NASA trapped-proton model, run through IRBEM (via SpacePy).
Needs SpacePy:  pip install spacepy
Run from repo root:  python analysis/02_static_map_vs_measured.py

Unit note: MEPED omni flux is per steradian; AP8 is omnidirectional.
Measured omni = j * (sky not blocked by Earth, ~9.2 sr at 830 km), assuming isotropy
over the open sky. Both are differential at 25 MeV (#/cm2 s MeV).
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
from ocro.ap8 import ap8_along_track
from ocro.upsets import unshadowed_solid_angle

warnings.filterwarnings("ignore")
RAW, OUT = Path("data/raw"), Path("figures")
DAYS = ["20251101", "20251110", "20251111", "20251112", "20251113"]
STEP = 15                 # every 15th sample = 30 s
E_MEV = 25.0
TXT, TXT2, GRID = "#191919", "#666666", "#e6e6e6"
MEAS, MODEL = "#2370cd", "#e8772e"   # series 1 (blue), series 2 (orange)


rows = {}
for day in DAYS:
    for sat in ("m01", "m03"):
        d = read_sem2(RAW / f"poes_{sat}_{day}_proc.nc")
        idx = np.arange(0, len(d), STEP)
        idx = idx[np.isfinite(d.flux["p1"][idx]) & np.isfinite(d.alt[idx])]
        meas = unshadowed_solid_angle(d.alt[idx]) * d.flux["p1"][idx]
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
print("\nday       meas_avg   AP8_avg   ratio   polar-cap share of measured 25 MeV flux")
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

ax1 = track(fig.add_subplot(gs[0]), "20251101", "Quiet day (1 Nov 2025), first 6 h: model finds the SAA but low, and ~10° east of where it is now")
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
fig.text(0.06, 0.01, "Measured: NOAA SEM-2 MEPED omni P1, × unshadowed solid angle (~9.2 sr) for omnidirectional. "
         "Model: AP8-MAX trapped protons via IRBEM/SpacePy. MetOp ~830 km SSO.",
         color=TXT2, fontsize=8)
fig.savefig(OUT / "02_static_map_vs_measured.png", dpi=150, bbox_inches="tight",
            facecolor="white")
