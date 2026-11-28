# Data

Raw files are not committed (`data/raw/*.nc` is git-ignored). Download them into `data/raw/`.

**NOAA POES/MetOp SEM-2 MEPED L1b, processed (NCEI, free):**

```
https://www.ncei.noaa.gov/data/poes-metop-space-environment-monitor/access/l1b/v01r00/2025/metop01/poes_m01_YYYYMMDD_proc.nc   # MetOp-B
https://www.ncei.noaa.gov/data/poes-metop-space-environment-monitor/access/l1b/v01r00/2025/metop03/poes_m03_YYYYMMDD_proc.nc   # MetOp-C
```

Days used: 2025-11-01 (quiet), 2025-11-10 to 2025-11-13 (storm, GLE77 on 11 Nov).

Note: NOAA-15/18/19 SEM-2 collection ended 16 June 2025. MetOp-B and MetOp-C are the only
remaining public LEO in-situ energetic-particle monitors in this series.

Fit flag (`mep_omni_flux_flag_fit`, MEPED OMNI ATBD Table 5): -1 no fit (dropped),
0 piecewise power law (high counts), 1/2 single power-law fallbacks (normal when quiet).
