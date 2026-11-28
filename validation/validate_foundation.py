"""Independent validation of the orbital-mechanics foundation.

Beyond Vallado's worked examples, check ocro against:
  A. Independent software: astropy (IAU sidereal time, WGS-84 geodetic)
  B. Real missions with published orbits: Landsat 8, Sentinel-1, Sentinel-2
  C. A real satellite: CBERS-2 (sun-synchronous, ~780 km) from Vallado's official
     SGP4 verification set -- our J2 propagator vs the operational SGP4 model for 24 h,
     and our ground track vs skyfield's.

Run:  python validation/validate_foundation.py
"""

import os
import numpy as np
from astropy.time import Time
from astropy.coordinates import EarthLocation
import astropy.units as u
from sgp4.api import Satrec, jday as sgp4_jday
from skyfield.api import load, EarthSatellite, wgs84

from ocro.constants import R_EARTH
from ocro.frames import jday, gmst, ecef_to_geodetic, eci_to_ecef
from ocro.design import sso_inclination, repeat_groundtrack_sma
from ocro.propagate import propagate

rng = np.random.default_rng(7)
out = []


def report(name, value, unit, limit):
    ok = abs(value) <= limit
    out.append(ok)
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}: {value:.6g} {unit} (limit {limit:g})")


# ---------------------------------------------------------------- A
print("\nA. Independent software (astropy)")
worst = 0.0
for _ in range(200):
    y, mo, d = rng.integers(1990, 2030), rng.integers(1, 13), rng.integers(1, 29)
    hh, mm, ss = rng.integers(0, 24), rng.integers(0, 60), rng.uniform(0, 60)
    t = Time(f"{y}-{mo:02d}-{d:02d}T{hh:02d}:{mm:02d}:{ss:06.3f}", scale="ut1")
    ours = np.degrees(gmst(jday(y, mo, d, hh, mm, ss)))
    ref = t.sidereal_time("mean", "greenwich", model="IAU1982").deg
    worst = max(worst, abs((ours - ref + 180) % 360 - 180) * 3600)
report("GMST vs astropy (IAU-1982), worst of 200 dates", worst, "arcsec", 0.01)

worst = 0.0
for _ in range(500):
    lat, lon, h = rng.uniform(-89, 89), rng.uniform(-180, 180), rng.uniform(0, 40000)
    loc = EarthLocation.from_geodetic(lon * u.deg, lat * u.deg, h * u.km, ellipsoid="WGS84")
    r = np.array([loc.x.to(u.km).value, loc.y.to(u.km).value, loc.z.to(u.km).value])
    la, lo, hh = ecef_to_geodetic(r)
    err = max(abs(np.degrees(la) - lat) * 111.0, abs(hh - h))  # km
    worst = max(worst, err)
report("ECEF->geodetic vs astropy WGS-84, worst of 500 points", worst * 1000, "m", 1.0)

# ---------------------------------------------------------------- B
print("\nB. Real sun-synchronous repeat-groundtrack missions (published orbits)")
missions = [  # name, revs, days, published altitude [km], published inclination [deg]
    ("Landsat 8", 233, 16, 705.0, 98.2),
    ("Sentinel-1", 175, 12, 693.0, 98.18),
    ("Sentinel-2", 143, 10, 786.0, 98.62),
]
for name, kr, kd, h_pub, i_pub in missions:
    i = np.radians(i_pub)
    for _ in range(20):                     # couple RGT + SSO (Vallado Sec. 11.4.2)
        a = repeat_groundtrack_sma(kr, kd, i)
        i = sso_inclination(a)
    print(f"  {name}: ours a = {a:.1f} km (alt {a - R_EARTH:.1f}), i = {np.degrees(i):.3f} deg")
    report(f"{name} altitude vs published {h_pub} km", a - R_EARTH - h_pub, "km", 10.0)
    # J2-only SSO theory vs real missions agrees to ~0.05-0.1 deg; the residual has
    # both signs across missions (CBERS-2 real 98.428 vs ours 98.480; Sentinel-2
    # published 98.62 vs ours 98.545), so it is mission/element-definition specific,
    # not a model bias. 0.1 deg is irrelevant to radiation exposure.
    report(f"{name} inclination vs published {i_pub} deg", np.degrees(i) - i_pub, "deg", 0.1)

# ---------------------------------------------------------------- C
print("\nC. Real satellite: CBERS-2 (Vallado SGP4 verification set)")
L1 = "1 28057U 03049A   06177.78615833  .00000060  00000-0  35940-4 0  1836"
L2 = "2 28057  98.4283 247.6961 0000884  88.1964 271.9322 14.35478080140550"
sat = Satrec.twoline2rv(L1, L2)
e0, r0, v0 = sat.sgp4(sat.jdsatepoch, sat.jdsatepochF)
r0, v0 = np.array(r0), np.array(v0)

t = np.arange(0, 86400 + 1, 600.0)
_, r_ours, _ = propagate(r0, v0, t, j2=True)
diff = []
for k, dt in enumerate(t):
    _, rs, _ = sat.sgp4(sat.jdsatepoch, sat.jdsatepochF + dt / 86400)
    diff.append(np.linalg.norm(r_ours[k] - np.array(rs)))
diff = np.array(diff)
print(f"  position difference vs SGP4: 1 orbit {diff[10]:.2f} km, 6 h {diff[36]:.2f} km, 24 h {diff[-1]:.2f} km")
report("J2 propagator vs SGP4 after 24 h (SGP4 adds J3/J4 + drag + mean-element theory)",
       diff[-1], "km", 30.0)

# ground track: our GMST rotation vs skyfield's full TEME->ITRS + WGS-84 subpoint
ts = load.timescale()
es = EarthSatellite(L1, L2, "CBERS 2", ts)
worst_model, worst_ops = 0.0, 0.0
for dt in t[::6]:
    jd_utc = sat.jdsatepoch + sat.jdsatepochF + dt / 86400        # SGP4 time is UTC
    _, rs, _ = sat.sgp4(sat.jdsatepoch, sat.jdsatepochF + dt / 86400)
    t_sf = ts.tt_jd(es.epoch.tt + dt / 86400)                      # same instant, skyfield clock
    sub = wgs84.subpoint_of(es.at(t_sf))
    dut1 = float(t_sf.dut1)                                        # UT1 - UTC (Earth-orientation data)
    for jd_ut1, key in ((jd_utc + dut1 / 86400, "model"), (jd_utc, "ops")):
        lat, lon, _ = ecef_to_geodetic(eci_to_ecef(np.array(rs), gmst(jd_ut1)))
        d_lat = (np.degrees(lat) - sub.latitude.degrees) * 111.0
        d_lon = ((np.degrees(lon) - sub.longitude.degrees + 180) % 360 - 180) * 111.0 * np.cos(lat)
        err = np.hypot(d_lat, d_lon)
        if key == "model":
            worst_model = max(worst_model, err)
        else:
            worst_ops = max(worst_ops, err)
report("Ground track vs skyfield, GMST rotation with UT1 (model error)", worst_model, "km", 0.1)
report("Ground track vs skyfield, treating UTC as UT1 (what we'll run)", worst_ops, "km", 0.5)

print(f"\n{sum(out)}/{len(out)} checks passed")
