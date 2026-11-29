# Radiation Ops for Orbital Compute

How much does space weather raise error rates on AI chips flying in low Earth orbit, and when? Built from real NOAA particle measurements, published chip radiation tests (Google Trillium TPU, NVIDIA GPU) and a Vallado-verified orbit propagator.

**Headline results (real data, 2017–2025):**
- **Solar storms raise chip memory errors to ~2.4× a quiet day** at 830 km, and **1.7–4.2×** at 650 km, where orbital data centers plan to fly.
- **A storm alert alone gets it wrong.** The biggest geomagnetic storm in 20 years (May 2024) *lowered* errors. Only the particle measurement tells you which way a day goes.
- **Over a year, storms are a small share of errors** (under 1% at 830 km, 2–4% at 500–650 km). The value of live data is knowing *which days* to protect a workload, not the annual total.

![Chip errors vs a quiet day across three space-weather events](figures/06_three_storms.png)

**Companion project:** [Satellite Lifetime & Operational Cost Predictor](https://github.com/tplaczkowski/satellite-lifetime-cost-predictor), the same idea for drag: what storms cost in propellant, satellite life and dollars, with a replay of the Feb 2022 Starlink loss. [Live app](https://satellite-lifetime-cost.streamlit.app/). Both projects are written up together in a [technical paper (PDF)](https://github.com/tplaczkowski/satellite-lifetime-cost-predictor/blob/main/docs/space-weather-operator-terms.pdf).

Full findings, with figures and known gaps, are [below](#findings-so-far-real-data-nov-2025).

## Status
| Module | What it does | Verified against |
|---|---|---|
| `ocro.kepler` | Kepler's equation, M ↔ ν | Vallado Ex. 2-1 |
| `ocro.elements` | Position/velocity ↔ orbital elements (incl. circular-orbit special cases) | Vallado Ex. 2-5, 2-6 + 500 random round trips |
| `ocro.frames` | Julian date, GMST, ECI → ECEF → geodetic lat/lon/alt | Vallado Ex. 3-3, 3-5 |
| `ocro.perturbations` | J2 and drag accelerations, exponential atmosphere, J2 secular rates | Vallado Ex. 8-4; J2 = ∇U; analytic drag decay |
| `ocro.propagate` | Cowell propagator (two-body + J2 + drag) | Numerical node drift = Vallado Eq. 9-37 within 1%; energy conserved to 1e-9 |
| `ocro.design` | Sun-synchronous and repeat-groundtrack orbits | Vallado Ex. 11-2, Algorithm 71 |
| `ocro.poes` | Reader for NOAA MetOp SEM-2 proton data (fit-flag and fill handling per NOAA ATBD) | NOAA MEPED OMNI ATBD Table 5 |
| `ocro.ap8` | AP8-MAX along a track (IRBEM via SpacePy, vectorized) | Equals SpacePy single-point call on 40 random points |
| `ocro.upsets` | Flux → chip errors: spectrum (trapped tail shaped like AP9), Al shielding, Weibull cross-sections, Earth shadow; also from tabulated AP9 spectra | PSTAR ranges; 67 MeV → 18 mm Al matches Google; 28 unit tests |

## Findings so far (real data, Nov 2025)
Data: NOAA MetOp-B and MetOp-C (~830 km sun-synchronous), quiet day 1 Nov vs the GLE77 solar storm (11–13 Nov 2025).

| # | Finding | Figure |
|---|---|---|
| 1 | Over the polar caps, >25 MeV protons rose up to ~600× quiet levels; the share of the orbit above 1 flux unit went from 5% to 29%. | `figures/01` |
| 2 | AP8 (the classic static design map) gives the same number every day and puts zero solar protons over the poles. Its South Atlantic Anomaly sits ~10° east of where MetOp measures it today: IRBEM runs AP8 on its original 1960s/70s field model, and the SAA has drifted west since. | `figures/02` |
| 3 | Behind 10 mm Al, chip errors per day were **~2.2×** quiet on the GLE77 peak day and ~1.8× the next day (MetOp-B and MetOp-C differ by ~±10%). About half of peak-day errors came from the polar caps. | `figures/03` |
| 4 | Errors arrive in bursts: SAA passes twice a day, plus storm periods that raise the level in between. That timing is what a live sensor can act on. | `figures/03` |
| 5 | **AP9, the modern static model, matches the quiet day:** orbit-average 25 MeV flux within 2% and the SAA in the right place. So the "static map is 3x low" result is an AP8 artifact, not a general claim. What AP9 can't do is time: peak-day errors were ~2.2× AP9's 95th-percentile level. | `figures/04` |
| 6 | **Cosmic rays dilute but don't erase the storm effect.** Flight memory data from sun-synchronous LEO puts 80%+ of quiet-time upsets in the SAA. With a constant cosmic-ray term worth 10-40% of quiet errors, the GLE77 peak day is **1.7-2.1×** quiet. | `analysis/05` |
| 7 | **Three events, same satellite (MetOp-B):** the two solar-proton storms (GLE72 Sept 2017, GLE77 Nov 2025) raised daily chip errors to **2.3-2.4×** quiet (~1.8× with a 40% cosmic-ray baseline). The May 2024 "Gannon" storm, the biggest *geomagnetic* storm in 20 years, *lowered* them (0.8-1.0×): few solar protons, and the SAA proton flux dropped. A generic "storm alert" gets this wrong; you need the particle measurement. | `figures/06` |
| 8 | **Averaged over a year, storms barely move the total.** Each strong solar-proton event adds ~1-2.5 quiet days' worth of errors; at 0.2-1.5 such events per year that is **~0.1-1% of a year's chip errors** at 830 km and up to ~2-4% at 500-650 km. The value of live data is not in the annual average. | `analysis/07` |
| 9 | **Altitude flips the story.** Along sun-synchronous orbits from 500 to 2000 km (our Vallado propagator + AP9), trapped-proton errors rise ~300×. At low orbits where Google (650 km) and Starcloud (600-850 km) fly, the trapped background is small, so the GLE77 peak day is **1.7-4.2× at 650 km and 1.9-7× at 500 km** (low edge: 40% cosmic rays and MetOp scaled to AP9). At 1500-2000 km the belts dominate and storms add ≤10%, and errors stop being packed into SAA passes (60% vs 100% in the worst 10% of the orbit). | `figures/08` |
| 10 | Absolute rates are uncertain (TPU HBM uncorrectable errors: ~10 per chip-year at 830 km at the default settings, an order of magnitude either way across plausible cross-section shapes); storm-to-quiet ratios are not. Lead with ratios. | `analysis/03` |

**Known gaps (not yet modeled):** galactic cosmic rays modeled only as a 10-40% share of quiet errors from flight data, not computed from first principles (CREME96 would do it properly); measured spectrum is 1.6-2.4x harder than AP9 at 50-100 MeV (instrument response or real, unresolved); possible relativistic-electron contamination of the MEPED omni channels; no public H100 proton data (GPU uses a GTX 1050 crash cross-section, 2.8e-11 cm², 95% CI 1.5–4.8e-11, plus Google's HBM numbers).

## Independent validation
Beyond Vallado's examples, `validation/validate_foundation.py` checks the foundation against other software and real spacecraft (11/11 pass):

| Check | Result |
|---|---|
| GMST vs astropy (IAU-1982), 200 random dates | worst 0.008 arcsec |
| ECEF → geodetic vs astropy WGS-84, 500 random points | worst 1.6 cm |
| Repeat-groundtrack + Sun-sync design vs Landsat 8 / Sentinel-1 / Sentinel-2 | altitude within 5.4 / 0.2 / 0.1 km, inclination within 0.08° |
| J2 propagator vs operational SGP4 (CBERS-2, Vallado verification set) | 0.2 km after 1 orbit, 2.2 km after 24 h |
| Ground track vs skyfield (full TEME→ITRS) | 0.2 m with UT1; 91 m when treating UTC as UT1 |

## Method
All orbital mechanics follow Vallado, *Fundamentals of Astrodynamics and Applications* (4th ed.). Every function cites the algorithm or equation it implements and is tested against Vallado's worked examples. Where the book's printed value is inconsistent with its own equations, the test documents it.

## Run it
```bash
pip install -e ".[dev]"
pytest -v
pip install astropy sgp4 skyfield   # for the independent validation
python validation/validate_foundation.py
pip install spacepy                 # AP8 model, for analysis/02 and 03
# put the NOAA files in data/raw/ (see data/README.md), then:
python analysis/01_storm_vs_quiet.py
python analysis/02_static_map_vs_measured.py
python analysis/03_upset_rates.py
python analysis/04_ap9_vs_measured.py   # uses the AP9 outputs committed in data/ap9/
python analysis/05_cosmic_ray_sensitivity.py
python analysis/06_three_storms.py
python analysis/07_storm_frequency.py
python analysis/08_altitude.py          # uses AP9 outputs in data/ap9_altitudes/
```

## Author
Tom Płaczkowski — aerospace systems engineer, M.S. astrodynamics (Purdue).
