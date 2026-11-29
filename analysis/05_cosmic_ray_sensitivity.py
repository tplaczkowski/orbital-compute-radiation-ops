"""How much do galactic cosmic rays (GCR) dilute the storm effect?

MEPED can't see GCR heavy ions, so our quiet-day error rate is trapped protons only.
On-orbit memory data from sun-synchronous LEO says most upsets happen in the SAA:
OrbView-2 (~705 km SSO): >80% of SEUs inside the SAA, the rest (GCR + solar) at high
latitude (NASA NEPP flight data report, 2003). ESA Swarm: most errors from SAA protons,
remainder GCR. So we treat the GCR share of quiet-day errors, f, as 10-40% and add a
constant GCR term:  G = f/(1-f) * quiet_proton_rate.

Storm ratio with GCR = (storm_proton + G) / (quiet_proton + G).
(Conservative: real GCR drops a few % during a CME passage (Forbush decrease); ignored.)
Run from repo root after analysis/04:  python analysis/05_cosmic_ray_sensitivity.py
"""
import json

r = json.load(open("results/04_ap9_vs_measured.json"))["measured_per_day"]
q = r["20251101"]["uecc_per_chip_day"]
out = {}
print("GCR share of quiet errors -> storm/quiet error ratio (TPU HBM UECC, 10 mm Al)")
print("  f     10 Nov  11 Nov  12 Nov  13 Nov")
for f in (0.0, 0.1, 0.2, 0.3, 0.4):
    G = f / (1 - f) * q
    row = {d: (r[d]["uecc_per_chip_day"] + G) / (q + G) for d in r if d != "20251101"}
    out[f] = row
    print(f"  {f:.1f}   " + "  ".join(f"{row[d]:6.2f}" for d in sorted(row)))
json.dump(out, open("results/05_cosmic_ray_sensitivity.json", "w"), indent=1)
