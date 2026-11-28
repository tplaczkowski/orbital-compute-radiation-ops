"""Radiation -> chip errors. Upset rates for a TPU and a GPU on the MetOp orbit.

Measured (MetOp-B/C) vs AP8-MAX static map, behind 10 mm Al (Google's assumption).
Run from repo root (needs SpacePy for AP8):  python analysis/03_upset_rates.py
"""
from pathlib import Path
import json
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ocro.poes import read_sem2, polar_cap
from ocro.ap8 import ap8_along_track
from ocro.upsets import TPU, GPU, event_rates, unshadowed_solid_angle

warnings.filterwarnings("ignore")
RAW, OUT = Path("data/raw"), Path("figures")
DAYS = ["20251101", "20251110", "20251111", "20251112", "20251113"]
LABELS = ["1 Nov\n(quiet)", "10 Nov", "11 Nov\n(GLE77)", "12 Nov", "13 Nov"]
STEP = 15                     # 30 s
SHIELD_MM = 10.0
TXT, TXT2, GRID = "#191919", "#666666", "#e6e6e6"
MEAS, MODEL = "#2370cd", "#e8772e"

per_day = {c.name: {"meas": {}, "ap8": {}} for c in (TPU, GPU)}
timeline = []   # (time, TPU UECC rate) measured, storm window

for day in DAYS:
    acc = {c.name: {"meas": {}, "ap8": {}} for c in (TPU, GPU)}
    for sat in ("m01", "m03"):
        d = read_sem2(RAW / f"poes_{sat}_{day}_proc.nc")
        idx = np.arange(0, len(d), STEP)
        idx = idx[np.isfinite(d.flux["p1"][idx]) & np.isfinite(d.flux["p2"][idx])
                  & np.isfinite(d.flux["p3"][idx])
                  & np.isfinite(d.alt[idx])]
        j25m, j50m, j100m = d.flux["p1"][idx], d.flux["p2"][idx], d.flux["p3"][idx]
        pc = polar_cap(d)[idx]                       # solar-particle region: keep hard tail
        om = unshadowed_solid_angle(d.alt[idx])      # Earth blocks ~27% of the sky
        # AP8 is omnidirectional (already includes Earth shadowing); /4pi then x4pi
        a25 = ap8_along_track(d, idx, 25.0) / (4 * np.pi)
        a50 = ap8_along_track(d, idx, 50.0) / (4 * np.pi)
        a100 = ap8_along_track(d, idx, 100.0) / (4 * np.pi)
        a25, a50, a100 = (np.where(a > 0, a, 1e-30) for a in (a25, a50, a100))
        for chip in (TPU, GPU):
            for src, flux3 in {"meas": (j25m, j50m, j100m), "ap8": (a25, a50, a100)}.items():
                kw = dict(trapped=~pc, solid_angle=om) if src == "meas" else {}
                r = event_rates(*flux3, chip, SHIELD_MM, **kw)
                for eff, v in r.items():
                    acc[chip.name][src].setdefault(eff, []).append(v)
        if day != "20251101":
            r = event_rates(j25m, j50m, j100m, TPU, SHIELD_MM, trapped=~pc,
                            solid_angle=om)["HBM uncorrectable (UECC)"]
            timeline.append((d.time[idx], r))
    for chip in (TPU, GPU):
        for src in ("meas", "ap8"):
            for eff, parts in acc[chip.name][src].items():
                per_day[chip.name][src].setdefault(eff, []).append(
                    np.concatenate(parts).mean() * 86400.0)   # events / chip / day

# ---- print table + sanity check vs Google
print(f"Events per chip per day, behind {SHIELD_MM:.0f} mm Al (measured | AP8-MAX)")
for chip in (TPU, GPU):
    print(f"\n{chip.name}")
    for eff in chip.effects:
        m = per_day[chip.name]["meas"][eff]; a = per_day[chip.name]["ap8"][eff]
        print(f"  {eff:28s} " + "  ".join(f"{x:8.3g}|{y:<8.3g}" for x, y in zip(m, a)))
q = per_day[TPU.name]["meas"]["HBM uncorrectable (UECC)"][0] * 365
print(f"\nSanity: quiet-day TPU HBM UECC x 365 = {q:.1f} per chip-year. "
      "Google estimate: ~150 rad/yr / ~50 rad per event = ~3 per chip-year "
      "(different altitude; we exclude cosmic rays).")

Path("results").mkdir(exist_ok=True)
json.dump({"days": DAYS, "shield_mm_al": SHIELD_MM, "events_per_chip_per_day": per_day},
          open("results/03_upset_rates.json", "w"), indent=1)

# ---- figure
plt.rcParams.update({"font.size": 10, "text.color": TXT, "axes.labelcolor": TXT,
                     "xtick.color": TXT2, "ytick.color": TXT2, "axes.edgecolor": GRID})
fig = plt.figure(figsize=(12, 9.5))
gs = fig.add_gridspec(2, 2, height_ratios=[1, 1], hspace=0.5, wspace=0.25)

def bars(ax, chip, eff, title):
    m = per_day[chip.name]["meas"][eff]; a = per_day[chip.name]["ap8"][eff]
    x = np.arange(len(DAYS)); w = 0.38
    ax.bar(x - w/2 - 0.01, m, w, color=MEAS, label="Measured sky")
    ax.bar(x + w/2 + 0.01, a, w, color=MODEL, label="AP8 static map")
    for i in range(len(DAYS)):
        ax.text(x[i] - w/2, m[i] * 1.02, f"{m[i]:.2g}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x, LABELS, fontsize=9)
    ax.set_title(title, loc="left", fontsize=11, fontweight="bold")
    ax.set_ylabel("events per chip per day")
    ax.grid(axis="y", color=GRID, lw=0.5); ax.set_axisbelow(True)

ax = fig.add_subplot(gs[0, 0]); bars(ax, TPU, "HBM uncorrectable (UECC)", "TPU: memory errors ECC can't fix")
ax.legend(frameon=False, loc="upper left")
bars(fig.add_subplot(gs[0, 1]), TPU, "Silent data corruption", "TPU: silent wrong answers")

ax = fig.add_subplot(gs[1, :])
t = np.concatenate([tt for tt, _ in timeline]); r = np.concatenate([rr for _, rr in timeline])
o = np.argsort(t); t, r = t[o], r[o] * 3600.0
hb = t.astype("datetime64[h]")
uh, inv = np.unique(hb, return_inverse=True)
hourly = np.bincount(inv, r) / np.bincount(inv)
base = per_day[TPU.name]["meas"]["HBM uncorrectable (UECC)"][0] / 24
ax.plot(uh, hourly, color=MEAS, lw=1.8, label="Measured sky (hourly mean)")
ax.axhline(base, color=TXT2, ls="--", lw=1)
ax.text(uh[-1], base * 1.12, "quiet-day average", color=TXT2, fontsize=9, ha="right")
ap8_h = np.mean(per_day[TPU.name]["ap8"]["HBM uncorrectable (UECC)"]) / 24
ax.axhline(ap8_h, color=MODEL, lw=1.5)
ax.text(uh[-1], ap8_h * 1.3, "AP8 static map (flat)", color=TXT, fontsize=9, ha="right")
ax.set_title("TPU HBM uncorrectable errors per chip per hour, 10 to 13 Nov 2025",
             loc="left", fontsize=11, fontweight="bold")
ax.set_ylabel("events per chip per hour")
ax.grid(color=GRID, lw=0.5)

fig.suptitle("Radiation to chip errors: errors come in bursts, storms double them, and the static map runs low",
             x=0.06, ha="left", fontsize=13, fontweight="bold")
fig.text(0.06, 0.01,
         "Rates: Weibull cross-sections anchored on Google Trillium 67 MeV proton test (arXiv:2511.19468), "
         "behind 10 mm Al. Flux: NOAA MetOp-B/C SEM-2 (~830 km). Excludes galactic cosmic rays.",
         color=TXT2, fontsize=8)
fig.savefig(OUT / "03_upset_rates.png", dpi=150, bbox_inches="tight", facecolor="white")
