"""Three solar storms, same pipeline: Sept 2017 (GLE72), May 2024 ("Gannon"), Nov 2025 (GLE77).

MetOp-B only (flew in all three). Each storm is compared with a quiet day close to it,
so slow changes (solar cycle, SAA drift) cancel. AP9's 95th percentile (from the
2025 MetOp-B run) is shown as the design reference.
Run from repo root:  python analysis/06_three_storms.py
"""
from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ocro.poes import read_sem2, polar_cap
from ocro.upsets import TPU, event_rates, unshadowed_solid_angle

RAW, OUT = Path("data/raw"), Path("figures")
EFF, STEP, SHIELD_MM = "HBM uncorrectable (UECC)", 15, 10.0
EVENTS = {
    "Sept 2017 (GLE72)": ("20170830", ["20170906", "20170908", "20170910", "20170911"]),
    "May 2024 (Gannon)": ("20240501", ["20240510", "20240511", "20240512"]),
    "Nov 2025 (GLE77)":  ("20251101", ["20251110", "20251111", "20251112", "20251113"]),
}
TXT, TXT2, GRID = "#191919", "#666666", "#e6e6e6"
MEAS, MODEL = "#2370cd", "#e8772e"


def day(d):
    x = read_sem2(RAW / f"poes_m01_{d}_proc.nc"); f = x.flux
    idx = np.arange(0, len(x), STEP)
    idx = idx[np.isfinite(f["p1"][idx]) & np.isfinite(f["p2"][idx]) & np.isfinite(f["p3"][idx])]
    pc = polar_cap(x)[idx]
    r = event_rates(f["p1"][idx], f["p2"][idx], f["p3"][idx], TPU, SHIELD_MM,
                    trapped=~pc, solid_angle=unshadowed_solid_angle(x.alt[idx]))[EFF]
    return dict(rate=r.mean() * 86400, polar_share=r[pc].sum() / r.sum(),
                pc_flux25=float(np.nanmedian(f["p1"][idx][pc])), coverage=idx.size / (86400 / 30))


ap9_p95 = json.load(open("results/04_ap9_vs_measured.json"))["ap9"]["pctile_flux_95"]["uecc_per_chip_day"]
res = {}
for name, (q, storm) in EVENTS.items():
    rq = day(q); rs = {d: day(d) for d in storm}
    res[name] = {"quiet": {q: rq}, "storm": rs}
    print(f"\n{name}: quiet {q} {rq['rate']:.4f}/chip/day (polar median flux {rq['pc_flux25']:.3g})")
    for d, v in rs.items():
        print(f"  {d}: {v['rate']:.4f}  x{v['rate']/rq['rate']:.2f} quiet  polar share {v['polar_share']:.2f}"
              f"  polar flux {v['pc_flux25']:.3g}  coverage {v['coverage']:.2f}")
json.dump(res, open("results/06_three_storms.json", "w"), indent=1)

# ---- figure: storm-day error ratio vs that event's quiet day, with GCR band
plt.rcParams.update({"font.size": 10, "text.color": TXT, "axes.labelcolor": TXT,
                     "xtick.color": TXT2, "ytick.color": TXT2, "axes.edgecolor": GRID})
fig, axes = plt.subplots(1, 3, figsize=(13, 4.6), sharey=True, gridspec_kw={"wspace": 0.08})
for ax, (name, (q, storm)) in zip(axes, EVENTS.items()):
    rq = res[name]["quiet"][q]["rate"]
    days = [q] + storm
    vals = [rq] + [res[name]["storm"][d]["rate"] for d in storm]
    lo = [(v + 0.4/0.6 * rq) / (rq + 0.4/0.6 * rq) for v in vals]       # 40% GCR share
    hi = [v / rq for v in vals]                                            # no GCR
    x = np.arange(len(days))
    for xi, h, l in zip(x, hi, lo):      # taller bar first so both stay visible
        pairs = sorted([(h, MEAS, "no cosmic-ray baseline"), (l, "#9dc8f7", "with 40% cosmic-ray baseline")],
                       reverse=True)
        for v, c, lab in pairs:
            ax.bar(xi, v, 0.6, color=c, label=lab if xi == 0 else None)
    for xi, h in zip(x, hi):
        ax.text(xi, h + 0.03, f"{h:.1f}x", ha="center", fontsize=8)
    ax.axhline(1, color=TXT2, lw=1, ls="--")
    ax.set_xticks(x, [f"{d[4:6]}/{d[6:]}" + ("\nquiet" if d == q else "") for d in days], fontsize=9)
    ax.set_title(name, loc="left", fontsize=11, fontweight="bold")
    ax.grid(axis="y", color=GRID, lw=0.5); ax.set_axisbelow(True)
axes[0].set_ylabel("TPU memory errors vs quiet day")
axes[0].legend(frameon=False, loc="upper left", fontsize=8)
fig.suptitle("Three big space-weather events, same satellite, same method: chip errors vs a quiet day",
             x=0.06, ha="left", fontsize=13, fontweight="bold", y=1.03)
fig.text(0.06, -0.08, "NOAA MetOp-B SEM-2 (~830 km SSO). TPU HBM uncorrectable errors behind 10 mm Al, "
         "Google Trillium cross-sections. Light bars: assumes cosmic rays cause 40% of quiet-day errors.",
         color=TXT2, fontsize=8)
fig.savefig(OUT / "06_three_storms.png", dpi=150, bbox_inches="tight", facecolor="white")
