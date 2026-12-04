# WFIP3 data release 2.1.0

This folder holds the script that makes the version 2.1.0 files on the [DOE Wind Data Hub](https://wdh.energy.gov/ds/wfip3/) from the daily files that the `windprof` package writes. It changes metadata and flags, and stores relative humidity above 100 % as 100 %. The docstring of `apply_release_2_1_0.py` lists every change, and each file's `history` attribute gives its own counts.

| File | What it is |
| --- | --- |
| `apply_release_2_1_0.py` | The script: makes the 2.1.0 file from a daily file |
| `verify_release_2_1_0.py` | Checks the new file against the one it was made from: every array is identical except where the listed changes predict a difference |
| `nant_z02_bad_hours.csv` | The periods in which Nantucket's lidar z02 is flagged bad |
| `gcmd_terms/gcmd_terms.json` | The GCMD keywords, platforms and instruments used in the attributes |
| `provenance.zip` | For each site and day, the version and serial number of every input (`provenance/<site>.<day>.json`) |

```bash
unzip provenance.zip
python apply_release_2_1_0.py nant.windprof.z01.c1.20240218.000000.nc out --provenance provenance/nant.20240218.json
python verify_release_2_1_0.py nant.windprof.z01.c1.20240218.000000.nc out/nant.windprof.z01.c1.20240218.000000.nc
```

The script needs `h5py` besides the packages that `windprof` needs. On days with more than 100 raw files from a scanning lidar, about 60 of them were read for `provenance.zip`, so a version that only a few files carry can be missing there.

The script expects the daily files that version 2.0.0 of the package wrote for this campaign, and stops if an attribute it replaces does not hold the text it expects.
