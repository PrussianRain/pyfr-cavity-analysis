# Data

This source release contains **no data files** — no `.csv`, `.txt` samples,
`.png` diagnostics, or `.gif` animations.

The folder is kept for two documentation purposes:

- `howe_tecplot_README.txt` — notes on the Tecplot export format used by the
  Howe/MPT workflow;
- this README.

Large raw/derived data are also not included:

| File | Approx. size | Source |
|---|---|---|
| `wall-p.h5` | 10.6 GB | PyFR `wallsource` plugin |
| `cavity3d-*.pyfrs` | 720 MB | PyFR iLES snapshot |
| `3dcavity.pyfrm` | 69 MB | PyFR mesh |
| `howe.npz` | 10 MB | derived Howe volume data |
| `mpt_slice.csv` | 10 MB | derived MPT slice |
| `howe_tecplot*.dat` | 25 MB each | derived Tecplot export |

See `docs/DATA.md` for schemas and how to generate your own files. Do not
commit large data to the public repository.
