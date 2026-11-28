"""AP9 (the modern static design model) vs what MetOp measured.

AP9 V1.58.001 (AFRL IRENE) was run on Windows along the MetOp-B/C tracks for
1 Nov 2025 at 30 s steps (inputs and outputs in data/ap9/). AP9 is static: the same
mean / percentile map every day, so the Nov 1 run stands for every day here
(the orbits repeat closely; orbit-averages differ by a few %).

Run from repo root:  python analysis/04_ap9_vs_measured.py
"""
from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ocro.poes import read_sem2, polar_cap
from ocro.upsets import TPU, event_rates, unshadowed_solid_angle

RAW, AP9, OUT = Path("data/raw"), Path("data/ap9"), Path("figures")
DAYS = ["20251101", "20251110", "20251111", "20251112", "20251113"]
LABELS = ["1 Nov\n(quiet)", "10 Nov", "11 Nov\n(GLE77)", "12 Nov", "13 Nov"]
EFF = "HBM uncorrectable (UECC)"
STEP, SHIELD_MM = 15, 10.0
TXT, TXT2, GRID = "#191919", "#666666", "#e6e6e6"
MEAS, MODEL = "#2370cd", "#e8772e"


def ap9(sat, kind):
    a = np.loadtxt(AP9 / f"{sat}_{kind}.txt", delimiter=",", comments="#")
    return a   # cols: yr, ddd, gmt, alt, lat, lon, flux@25,50,100,200,400 (omni, #/cm2/s/MeV)


def per_day_rate(day):
    rates, flux25 = [], []
    for sat in ("m01", "m03"):
        d = read_sem2(RAW / f"poes_{sat}_{day}_proc.nc")
        idx = np.arange(0, len(d), STEP)
        f = d.flux
        idx = idx[np.isfinite(f["p1"][idx]) & np.isfinite(f["p2"][idx]) & np.isfinite(f["p3"][idx])]
        om = unshadowed_solid_angle(d.alt[idx])
        r = event_rates(f["p1"][idx], f["p2"][idx], f["p3"][idx], TPU, SHIELD_MM,
                        trapped=~polar_cap(d)[idx], solid_angle=om)[EFF]
        rates.append(r); flux25.append(om * f["p1"][idx])
    return np.concatenate(rates).mean() * 86400, np.concatenate(flux25).mean()


def ap9_rate(kind):
    rates, flux25 = [], []
    for sat in ("m01", "m03"):
        a = ap9(sat, kind)
        j = [np.maximum(a[:, c], 1e-30) / (4 * np.pi) for c in (6, 7, 8)]   # per-sr for event_rates
        rates.append(event_rates(*j, TPU, SHIELD_MM)[EFF]); flux25.append(a[:, 6])
    return np.concatenate(rates).mean() * 86400, np.concatenate(flux25).mean()


meas = {d: per_day_rate(d) for d in DAYS}
model = {k: ap9_rate(k) for k in ("mean_flux", "pctile_flux_50", "pctile_flux_95")}

print("Orbit-average 25 MeV flux (#/cm2/s/MeV): measured quiet %.3g | AP9 mean %.3g, p50 %.3g, p95 %.3g"
      % (meas["20251101"][1], model["mean_flux"][1], model["pctile_flux_50"][1], model["pctile_flux_95"][1]))
print("TPU HBM UECC per chip per day (10 mm Al):")
for d in DAYS:
    m = meas[d][0]
    print(f"  {d}: measured {m:.4f} | x AP9 mean {m/model['mean_flux'][0]:.2f} | x AP9 p95 {m/model['pctile_flux_95'][0]:.2f}")
print("  AP9 mean %.4f, p95 %.4f" % (model["mean_flux"][0], model["pctile_flux_95"][0]))

# SAA location check
for sat in ("m01", "m03"):
    a = ap9(sat, "mean_flux")
    d = read_sem2(RAW / f"poes_{sat}_20251101_proc.nc")
    idx = np.arange(0, len(d), STEP); idx = idx[np.isfinite(d.alt[idx]) & np.isfinite(d.lat[idx])]
    k, km = np.argmax(a[:, 6]), np.nanargmax(d.flux["p1"][idx])
    print(f"  {sat}: AP9 SAA peak ({a[k,4]:.0f}, {a[k,5]:.0f}) vs measured ({d.lat[idx][km]:.0f}, {d.lon[idx][km]:.0f})")

json.dump({"measured_per_day": {d: {"uecc_per_chip_day": v[0], "flux25_orbit_avg": v[1]} for d, v in meas.items()},
           "ap9": {k: {"uecc_per_chip_day": v[0], "flux25_orbit_avg": v[1]} for k, v in model.items()}},
          open("results/04_ap9_vs_measured.json", "w"), indent=1)

# ---- figure
plt.rcParams.update({"font.size": 10, "text.color": TXT, "axes.labelcolor": TXT,
                     "xtick.color": TXT2, "ytick.color": TXT2, "axes.edgecolor": GRID})
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5.2), gridspec_kw={"wspace": 0.28})

# left: quiet-day track, measured vs AP9 mean / p95 (first 6 h, MetOp-B)
a = ap9("m01", "mean_flux"); a95 = ap9("m01", "pctile_flux_95")
d = read_sem2(RAW / "poes_m01_20251101_proc.nc")
idx = np.arange(0, len(d), STEP); idx = idx[np.isfinite(d.alt[idx]) & np.isfinite(d.lat[idx])]
hrs = a[:, 2] / 3600; keep = hrs < 6
m = unshadowed_solid_angle(d.alt[idx]) * d.flux["p1"][idx]
ax1.fill_between(hrs[keep], 0.1, np.clip(a95[keep, 6], 0.1, None), color=MODEL, alpha=0.18, lw=0,
                 label="AP9 up to 95th percentile")
ax1.semilogy(hrs[keep], np.clip(a[keep, 6], 0.1, None), color=MODEL, lw=1.5, label="AP9 mean")
ax1.semilogy(hrs[keep], np.clip(m[keep], 0.1, None), color=MEAS, lw=1.5, label="Measured (MetOp-B)")
ax1.set_ylim(0.1, 3e3); ax1.set_xlim(0, 6)
ax1.set_xlabel("hours into 1 Nov 2025 (UTC)"); ax1.set_ylabel("25 MeV flux (#/cm²·s·MeV)")
ax1.set_title("Quiet day: AP9 matches the SAA passes", loc="left", fontsize=11, fontweight="bold")
ax1.grid(color=GRID, lw=0.5); ax1.legend(frameon=False, loc="upper right", fontsize=9)

# right: daily TPU errors, measured vs AP9 mean and p95
x = np.arange(len(DAYS)); vals = [meas[d][0] for d in DAYS]
ax2.bar(x, vals, 0.6, color=MEAS, label="Measured sky")
for xi, v in zip(x, vals):
    ax2.text(xi, v * 1.02, f"{v:.3f}", ha="center", va="bottom", fontsize=8)
ax2.axhline(model["mean_flux"][0], color=MODEL, lw=1.8, label="AP9 mean")
ax2.axhline(model["pctile_flux_95"][0], color=MODEL, lw=1.5, ls="--", label="AP9 95th percentile")
ax2.set_xticks(x, LABELS, fontsize=9)
ax2.set_ylabel("TPU HBM uncorrectable errors\nper chip per day (10 mm Al)")
ax2.set_title("Storm peak: 2x quiet, 2x above AP9 95th pct", loc="left", fontsize=11, fontweight="bold")
ax2.grid(axis="y", color=GRID, lw=0.5); ax2.set_axisbelow(True)
ax2.legend(frameon=False, loc="upper left", fontsize=9)

fig.suptitle("The modern map gets the average right. It can't tell you when the bad days are.",
             x=0.06, ha="left", fontsize=13, fontweight="bold", y=1.02)
fig.text(0.06, -0.06, "AP9 V1.58.001 (AFRL IRENE), trapped protons, run along MetOp tracks for 1 Nov 2025. "
         "Measured: NOAA SEM-2 MEPED, scaled by the sky not blocked by Earth. Errors: Google Trillium cross-sections.",
         color=TXT2, fontsize=8)
fig.savefig(OUT / "04_ap9_vs_measured.png", dpi=150, bbox_inches="tight", facecolor="white")
