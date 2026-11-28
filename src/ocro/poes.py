"""Reader for NOAA POES/MetOp SEM-2 MEPED L1b processed files.

Source: NOAA NCEI, poes-metop-space-environment-monitor, l1b/v01r00.
File pattern: poes_m01_YYYYMMDD_proc.nc (MetOp-B), poes_m03_... (MetOp-C).

We use the omnidirectional proton channels, which are the ones that matter
for single-event effects in electronics:
    mep_omni_flux_p1  >25 MeV  (differential flux at 25 MeV)
    mep_omni_flux_p2  >50 MeV
    mep_omni_flux_p3  >100 MeV
Units: protons / (cm^2 s sr MeV). Cadence 2 s.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import netCDF4

SAT_NAMES = {"m01": "MetOp-B", "m03": "MetOp-C"}
PROTON_CHANNELS = {"p1": 25.0, "p2": 50.0, "p3": 100.0}  # MeV


@dataclass
class PassData:
    sat: str            # 'MetOp-B'
    time: np.ndarray    # datetime64[ms]
    lat: np.ndarray     # deg
    lon: np.ndarray     # deg, -180..180
    alt: np.ndarray     # km
    L: np.ndarray       # IGRF L-shell
    flux: dict          # channel -> array, NaN where flagged bad

    def __len__(self):
        return self.time.size


def _f(var):
    """netCDF variable -> float array with masked/fill values as NaN."""
    return np.ma.filled(np.ma.asarray(var[:], dtype=float), np.nan)


def polar_cap(d: "PassData", min_abs_lat: float = 55.0) -> np.ndarray:
    """Open field lines or L > 6 at high latitude: where solar protons reach LEO."""
    return (np.abs(d.lat) > min_abs_lat) & (np.isnan(d.L) | (d.L > 6))


def read_sem2(path: str | Path, good_only: bool = True) -> PassData:
    path = Path(path)
    sat_code = path.name.split("_")[1]
    with netCDF4.Dataset(path) as ds:
        t_ms = np.asarray(ds["time"][:], dtype="int64")
        lat, lon, alt = (_f(ds[v]) for v in ("lat", "lon", "alt"))
        # L_IGRF is fill (-1, masked) on open field lines over the poles
        L = _f(ds["L_IGRF"])
        flag = np.asarray(ds["mep_omni_flux_flag_fit"][:].filled(-1))
        flux = {ch: _f(ds[f"mep_omni_flux_{ch}"]) for ch in PROTON_CHANNELS}

    lon = (lon + 180.0) % 360.0 - 180.0
    if good_only:
        # Fit flag (MEPED OMNI ATBD, Table 5): -1 no fit (missing input),
        # 0 piecewise power law (high counts: SAA, SEP), 1/2 single power-law
        # fallbacks (low counts, normal when quiet). Only -1 is unusable.
        bad = (flag == -1)
        for ch in flux:
            flux[ch] = np.where(flux[ch] < 0, np.nan, flux[ch])
        for ch in flux:
            flux[ch] = np.where(bad, np.nan, flux[ch])

    return PassData(
        sat=SAT_NAMES.get(sat_code, sat_code),
        time=t_ms.astype("datetime64[ms]"),
        lat=lat, lon=lon, alt=alt, L=L, flux=flux,
    )


def read_many(paths) -> PassData:
    """Concatenate several daily files (same or different satellites)."""
    parts = [read_sem2(p) for p in sorted(paths)]
    cat = lambda name: np.concatenate([getattr(p, name) for p in parts])
    order = np.argsort(cat("time"), kind="stable")
    return PassData(
        sat="+".join(sorted({p.sat for p in parts})),
        time=cat("time")[order], lat=cat("lat")[order], lon=cat("lon")[order],
        alt=cat("alt")[order], L=cat("L")[order],
        flux={ch: np.concatenate([p.flux[ch] for p in parts])[order]
              for ch in PROTON_CHANNELS},
    )
