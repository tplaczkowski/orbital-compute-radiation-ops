# Radiation Ops for Orbital Compute

**Question:** Orbital data centers already radiation-test their chips on the ground. What is a *live, in-situ* space-environment sensor worth to them in operations — in compute-hours and dollars per satellite per year?

This repo builds the answer from first principles: real orbits from public FCC filings, real particle measurements from NOAA satellites, published chip radiation data, and an AI-workload simulator that compares three operating policies (no awareness, static radiation map, live sensor).

> 🚧 Work in progress. Headline results will live here.

## Status
| Module | What it does | Verified against |
|---|---|---|
| `ocro.kepler` | Kepler's equation, M ↔ ν | Vallado Ex. 2-1 |
| `ocro.elements` | Position/velocity ↔ orbital elements (incl. circular-orbit special cases) | Vallado Ex. 2-5, 2-6 + 500 random round trips |
| `ocro.frames` | Julian date, GMST, ECI → ECEF → geodetic lat/lon/alt | Vallado Ex. 3-3, 3-5 |
| `ocro.perturbations` | J2 and drag accelerations, exponential atmosphere, J2 secular rates | Vallado Ex. 8-4; J2 = ∇U; analytic drag decay |
| `ocro.propagate` | Cowell propagator (two-body + J2 + drag) | Numerical node drift = Vallado Eq. 9-37 within 1%; energy conserved to 1e-9 |
| `ocro.design` | Sun-synchronous and repeat-groundtrack orbits | Vallado Ex. 11-2, Algorithm 71 |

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
```

## Author
Tom Płaczkowski — aerospace systems engineer, M.S. astrodynamics (Purdue).
