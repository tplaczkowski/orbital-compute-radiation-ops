"""How much do solar-proton storms add to a YEAR of chip errors?

Per-event excess (from analysis/06, MetOp-B, TPU HBM UECC behind 10 mm Al):
  excess = sum over storm days of (rate/quiet - 1), in units of "quiet days of errors".
Event rates (sources in README / audit doc):
  - GLEs: ~0.9 per year long-term (73 in ~80 years); solar cycle 23 had 16, cycle 24 had 2.
  - >100 MeV proton events: 172 in May 1996-Aug 2024 (SOHO/ERNE catalogue), ~6/yr,
    but minor ones did not raise errors in our data (Sept 6-8 2017, May 2024 GLE74).
So the error-doubling class is roughly GLE-like: 0.2/yr (quiet cycle) to 1.5/yr (busy cycle).
Run after analysis/06:  python analysis/07_storm_frequency.py
"""
import json

r = json.load(open("results/06_three_storms.json"))
excess = {}
for name in ("Sept 2017 (GLE72)", "Nov 2025 (GLE77)"):
    q = list(r[name]["quiet"].values())[0]["rate"]
    e0 = sum(max(v["rate"] / q - 1, 0) for v in r[name]["storm"].values())
    G = 0.4 / 0.6 * q                                     # 40% cosmic-ray share
    e40 = sum(max((v["rate"] + G) / (q + G) - 1, 0) for v in r[name]["storm"].values())
    excess[name] = (e0, e40)
    print(f"{name}: extra errors = {e0:.2f} quiet-days (no GCR) / {e40:.2f} (40% GCR)")

lo_e = min(e[1] for e in excess.values()); hi_e = max(e[0] for e in excess.values())
out = {}
for label, rate in (("quiet cycle (0.2/yr)", 0.2), ("long-term avg (0.9/yr)", 0.9), ("busy cycle (1.5/yr)", 1.5)):
    lo, hi = rate * lo_e / 365 * 100, rate * hi_e / 365 * 100
    out[label] = (lo, hi)
    print(f"{label:24s}: storms add {lo:.2f}% to {hi:.2f}% to a year of chip errors")
json.dump({"excess_quiet_days": excess, "annual_pct_added": out},
          open("results/07_storm_frequency.json", "w"), indent=1)
