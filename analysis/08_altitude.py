"""Chip errors vs altitude for dawn-dusk sun-synchronous orbits, 500-2000 km (AP9 + our upset model).

Orbits: propagated with ocro (Vallado J2), inclination from Vallado Eq 11-15; AP9 V1.58.001
run on them (inputs/outputs in data/ap9_altitudes/). Errors: TPU HBM uncorrectable, 10 mm Al.
Storm: the solar-proton contribution measured at 830 km on the GLE77 peak day is added unchanged
at every altitude (polar-cap solar protons arrive along open field lines and barely depend on
altitude in this range; the storm's effect on the trapped belts themselves is NOT modeled).
Run from repo root (after analysis/06):  python analysis/08_altitude.py
"""
from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ocro.poes import read_sem2, polar_cap
from ocro.upsets import TPU, event_rates, event_rates_tabulated, unshadowed_solid_angle

D, OUT = Path("data/ap9_altitudes"), Path("figures")
ALTS = [500, 650, 850, 1000, 1200, 1400, 1600, 1800, 2000]
E = np.array([10, 15, 20, 30, 40, 50, 70, 100, 150, 200, 300, 400, 700, 1000, 2000], float)
EFF, SHIELD = "HBM uncorrectable (UECC)", 10.0
TXT, TXT2, GRID = "#191919", "#666666", "#e6e6e6"
MEAS, MODEL = "#2370cd", "#e8772e"


def load(h, kind):
    return np.loadtxt(D / f"sso_{h}km_{kind}.txt", delimiter=",", comments="#")


# solar-proton (polar-cap) excess on the GLE77 peak day, measured at 830 km, errors/chip/day
def polar_excess(day, quiet="20251101"):
    out = []
    for d in (day, quiet):
        tot, n = 0.0, 0
        for sat in ("m01", "m03"):
            x = read_sem2(f"data/raw/poes_{sat}_{d}_proc.nc"); f = x.flux
            idx = np.arange(0, len(x), 15)
            idx = idx[np.isfinite(f["p1"][idx]) & np.isfinite(f["p2"][idx]) & np.isfinite(f["p3"][idx])]
            pc = polar_cap(x)[idx]
            r = event_rates(f["p1"][idx], f["p2"][idx], f["p3"][idx], TPU, SHIELD, trapped=~pc,
                            solid_angle=unshadowed_solid_angle(x.alt[idx]))[EFF]
            tot += r[pc].sum(); n += r.size
        out.append(tot / n * 86400)
    return out[0] - out[1]

sep = polar_excess("20251111")
# Cosmic rays: roughly altitude-independent over 500-2000 km. Bounded as 10-40% of the measured
# quiet-day rate at 830 km (analysis/05): G = f/(1-f) * quiet.
q830 = json.load(open("results/04_ap9_vs_measured.json"))["measured_per_day"]["20251101"]["uecc_per_chip_day"]
G_LO, G_HI = 0.1 / 0.9 * q830, 0.4 / 0.6 * q830
# Calibration: MetOp's spectrum reads harder than AP9 at 50-100 MeV (analysis/04). If that is an
# instrument effect, the measured storm excess is inflated by the same factor. Lower bound uses it.
ap9_q = json.load(open("results/04_ap9_vs_measured.json"))["ap9"]["mean_flux"]["uecc_per_chip_day"]
CAL = ap9_q / q830
rows = []
for h in ALTS:
    m, p = load(h, "mean_flux"), load(h, "pctile_flux_95")
    rm = event_rates_tabulated(E, m[:, 6:], TPU, SHIELD)[EFF] * 86400      # per-minute rates in /day units
    rp = event_rates_tabulated(E, p[:, 6:], TPU, SHIELD)[EFF] * 86400
    day_mean, day_p95 = rm.mean(), rp.mean()
    s = np.sort(rm)[::-1]
    top10 = s[: len(s) // 10].sum() / s.sum()            # share of errors in the worst 10% of minutes
    busy = np.mean(rm > 0.1 * rm.max())                  # fraction of time above 10% of peak rate
    shadow = unshadowed_solid_angle(h) / unshadowed_solid_angle(830.0)   # Earth blocks more sky lower down
    r_hi = (day_mean + G_LO + sep * shadow) / (day_mean + G_LO)            # little cosmic-ray background
    r_lo = (day_mean + G_HI + sep * shadow * CAL) / (day_mean + G_HI)      # lots of GCR + instrument calibration
    rows.append(dict(alt=h, mean=day_mean, p95=day_p95, top10=top10, busy=busy,
                     storm_ratio_lo=r_lo, storm_ratio_hi=r_hi))
    print(f"{h:5d} km: {day_mean:9.4f} trapped errors/chip/day (p95 {day_p95:9.4f}) | "
          f"{100*top10:5.1f}% in worst 10% of time | GLE77-day ratio {r_lo:4.1f}-{r_hi:4.1f}x")
print(f"solar-proton excess on GLE77 peak day (830 km measured): {sep:.4f} errors/chip/day")
print(f"cosmic-ray background assumed {G_LO:.4f}-{G_HI:.4f} errors/chip/day")
json.dump({"gle77_polar_excess_per_chip_day": sep, "gcr_band_per_chip_day": [G_LO, G_HI], "rows": rows},
          open("results/08_altitude.json", "w"), indent=1)

# ---- figure
plt.rcParams.update({"font.size": 10, "text.color": TXT, "axes.labelcolor": TXT,
                     "xtick.color": TXT2, "ytick.color": TXT2, "axes.edgecolor": GRID})
fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.5, 5), gridspec_kw={"wspace": 0.3})
al = np.array(ALTS); mean = np.array([r["mean"] for r in rows]); p95 = np.array([r["p95"] for r in rows])
a1.fill_between(al, mean, p95, color=MODEL, alpha=0.18, lw=0, label="AP9 mean to 95th percentile")
a1.semilogy(al, mean, color=MODEL, lw=2, marker="o", ms=5, label="AP9 mean (trapped protons)")
a1.axhline(sep, color=MEAS, lw=1.5, ls="--", label="Extra from GLE77 solar protons (peak day)")
a1.set_xlabel("altitude (km), dawn-dusk sun-synchronous"); a1.set_ylabel("TPU memory errors per chip per day")
a1.axhspan(G_LO, G_HI, color=TXT2, alpha=0.12, lw=0, label="Cosmic-ray background (estimate)")
a1.set_title(f"Trapped-proton errors climb ~{round(mean[-1]/mean[0], -2):.0f}x from 500 to 2000 km", loc="left", fontsize=11, fontweight="bold")
a1.grid(color=GRID, lw=0.5, which="both"); a1.legend(frameon=False, fontsize=8.5, loc="upper left")
for name, lo, hi, y in (("Google", 650, 650, 0), ("Starcloud", 600, 850, 1), ("Blue Origin", 500, 1800, 2), ("SpaceX", 500, 2000, 3)):
    yy = mean.min() / 3 / (2.2 ** y)
    a1.plot([lo, hi], [yy, yy], color=TXT2, lw=3 if lo != hi else 0, marker="|" if lo == hi else None, ms=10)
    a1.text(hi + 25, yy, name, va="center", fontsize=8, color=TXT2)

rlo = np.array([r["storm_ratio_lo"] for r in rows]); rhi = np.array([r["storm_ratio_hi"] for r in rows])
ratio = rhi; top = np.array([r["top10"] for r in rows])
a2.fill_between(al, rlo, rhi, color=MEAS, alpha=0.25, lw=0)
a2.plot(al, rhi, color=MEAS, lw=1.5); a2.plot(al, rlo, color=MEAS, lw=1.5)
a2.set_ylabel("storm-day errors / normal-day errors", color=TXT)
a2.set_xlabel("altitude (km)")
a2.set_title("Low orbits: a solar storm is the main event", loc="left", fontsize=11, fontweight="bold")
a2.set_yscale("log"); a2.set_yticks([1, 2, 3, 5, 10]); a2.set_yticklabels(["1x", "2x", "3x", "5x", "10x"])
a2.text(1250, 4.0, "GLE77 peak day vs a normal day\n(band: 10-40% cosmic-ray background)", fontsize=8.5, color=TXT)
a2.grid(color=GRID, lw=0.5)
for x, rt, t in zip(al, ratio, top):
    a2.text(x, rt * 1.08, f"{100*t:.0f}%", ha="center", fontsize=8, color=TXT2)
a2.text(0.98, 0.95, "labels: share of daily errors packed\ninto the worst 10% of the orbit",
        transform=a2.transAxes, ha="right", va="top", fontsize=8, color=TXT2)
a2.set_ylim(0.9, max(ratio) * 1.5)
fig.suptitle("Where you fly decides your radiation problem", x=0.06, ha="left",
             fontsize=13, fontweight="bold", y=1.02)
fig.text(0.06, -0.07, "AP9 V1.58.001 along ocro-propagated SSO orbits (Vallado). TPU HBM uncorrectable errors behind 10 mm Al. "
         "Storm term: GLE77 solar protons measured by MetOp at 830 km; belt changes during storms not modeled.\n"
         "Filed altitude ranges from public FCC filings / Google preprint.", color=TXT2, fontsize=8)
fig.savefig(OUT / "08_altitude.png", dpi=150, bbox_inches="tight", facecolor="white")
