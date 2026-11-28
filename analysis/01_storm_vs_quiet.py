"""First real-data look: >25 MeV protons seen by MetOp-B and MetOp-C.

Quiet day (2025-11-01) vs the November 2025 storm (GLE77 on 2025-11-11).
Run from repo root:  python analysis/01_storm_vs_quiet.py
Needs the 10 NOAA files in data/raw/ (see data/README.md).
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, LinearSegmentedColormap
import numpy as np

from ocro.poes import read_many, polar_cap

RAW = Path("data/raw")
OUT = Path("figures")
OUT.mkdir(exist_ok=True)

# single-hue sequential ramp (light -> dark blue)
RAMP = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
CMAP = LinearSegmentedColormap.from_list("blue_seq", RAMP)
TXT, TXT2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 10, "text.color": TXT, "axes.labelcolor": TXT,
                     "xtick.color": TXT2, "ytick.color": TXT2,
                     "axes.edgecolor": GRID})

def files(days):
    return [p for d in days for p in RAW.glob(f"poes_m0[13]_{d}_proc.nc")]

quiet = read_many(files(["20251101"]))
storm = read_many(files(["20251111", "20251112"]))
series = read_many(files(["20251110", "20251111", "20251112", "20251113"]))

FLOOR = 1e-2
norm = LogNorm(vmin=FLOOR, vmax=1e2)

fig = plt.figure(figsize=(12, 9))
gs = fig.add_gridspec(3, 2, height_ratios=[1, 1, 0.9], hspace=0.45, wspace=0.08)

for k, (data, title) in enumerate([
        (quiet, "Quiet day: 1 Nov 2025"),
        (storm, "Storm: 11-12 Nov 2025 (GLE77)")]):
    ax = fig.add_subplot(gs[k, :])
    f = np.clip(data.flux["p1"], FLOOR, None)
    ok = np.isfinite(f)
    order = np.argsort(f[ok])  # draw high flux on top
    sc = ax.scatter(data.lon[ok][order], data.lat[ok][order], c=f[ok][order],
                    s=2, cmap=CMAP, norm=norm, linewidths=0, rasterized=True)
    ax.set_xlim(-180, 180); ax.set_ylim(-90, 90)
    ax.set_xticks(range(-180, 181, 60)); ax.set_yticks(range(-90, 91, 30))
    ax.grid(color=GRID, lw=0.5)
    ax.set_title(title, loc="left", fontsize=11, fontweight="bold")
    ax.set_ylabel("Latitude (deg)")
    ax.annotate("South Atlantic Anomaly", xy=(-45, -30), xytext=(-170, -55),
                color=TXT, fontsize=9, bbox=dict(fc="white", ec=GRID, pad=2), arrowprops=dict(arrowstyle="-", color=TXT2, lw=0.8))
    if k == 1:
        ax.annotate("polar caps fill with solar protons", xy=(60, 72), xytext=(75, 35),
                    color=TXT, fontsize=9, bbox=dict(fc="white", ec=GRID, pad=2), arrowprops=dict(arrowstyle="-", color=TXT2, lw=0.8))
        ax.set_xlabel("Longitude (deg)")
cb = fig.colorbar(sc, ax=fig.axes[:2], pad=0.01, fraction=0.025)
cb.set_label(">25 MeV proton flux\n(#/cm²·s·sr·MeV)", color=TXT)

# time series: polar-cap (L > 6) flux, 10-min median, both satellites
ax = fig.add_subplot(gs[2, :])
t = series.time.astype("datetime64[s]").astype("int64")
pc = polar_cap(series) & np.isfinite(series.flux["p1"])
bins = np.arange(t.min(), t.max() + 600, 600)
idx = np.digitize(t[pc], bins)
med = np.full(bins.size, np.nan)
for i in np.unique(idx):
    med[i - 1] = np.median(series.flux["p1"][pc][idx == i])
tb = bins.astype("datetime64[s]")
ax.semilogy(tb, np.clip(med, FLOOR, None), color="#2370cd", lw=1.5,
            marker="o", ms=2, ls="none")
q = polar_cap(quiet) & np.isfinite(quiet.flux["p1"])
q_med = np.median(quiet.flux["p1"][q])
ax.axhline(max(q_med, FLOOR), color=TXT2, lw=1, ls="--")
ax.text(tb[5], max(q_med, FLOOR) * 1.4, f"quiet-day polar median ({q_med:.2g})",
        color=TXT2, fontsize=9)
ax.set_title("Polar-cap (|lat|>55°, open field lines) >25 MeV flux, MetOp-B + MetOp-C, 10 to 13 Nov 2025 (10-min medians)",
             loc="left", fontsize=11, fontweight="bold")
ax.set_ylabel("flux")
ax.grid(color=GRID, lw=0.5)

fig.suptitle("Same orbit, same chips, very different radiation: what a static map can't see",
             x=0.06, ha="left", fontsize=13, fontweight="bold")
fig.text(0.06, 0.01, "Data: NOAA NCEI POES/MetOp SEM-2 MEPED L1b (MetOp-B, MetOp-C, ~830 km SSO). "
         "Samples with no spectral fit (flag -1) removed.", color=TXT2, fontsize=8)
fig.savefig(OUT / "01_storm_vs_quiet.png", dpi=150, bbox_inches="tight", facecolor="white")

# numbers for the notes
peak = np.nanmax(med)
print(f"quiet polar median {q_med:.3g}; storm 10-min polar peak {peak:.3g}; "
      f"ratio {peak / q_med:.0f}x")
for name, d in [("quiet", quiet), ("storm", storm)]:
    f = d.flux["p1"]; ok = np.isfinite(f)
    frac = np.mean(f[ok] > 1.0)
    print(f"{name}: share of orbit samples with flux > 1: {100*frac:.1f}%")
