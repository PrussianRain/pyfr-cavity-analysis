# Data formats (no data included)

This is a **source-only** release. It does not include raw data, sample data,
or generated CSV/PNG/GIF/TXT files. The formats below describe what the tools
expect; generate or obtain your own files.

## 1. PyFR solution and mesh files

- `.pyfrs`: PyFR solution snapshots (HDF5).
- `.pyfrm`: PyFR mesh (HDF5).
- The modules locate the mesh by `mesh-uuid` in the solution file; they search
  the solution folder and up to four parent folders for a matching `.pyfrm`.

Generate them with PyFR. Example:

```powershell
pyfr run -b openmp -p 3 mesh.pyfrm config.ini
```

The analysis tools expect PyFR v1-style HDF5 layout (`stats`, `data`,
`codec`, `nodes`, etc.). Check `slice/pyfr_slice_gui.py`,
`Suite/slice_core.py`, `MPT/mpt_core.py`, `Howe/howe_core.py` for the exact
keys used.

## 2. Wall pressure: `wall-p.h5`

Written by `wall/plugin/wallsource.py`; schema:

| Dataset | Shape | Meaning |
|---|---|---|
| `/wall` | `(nt, npts)` | `p - p_ref` at wall Gauss points |
| `/wall_t` | `(nt,)` | sample times |
| `/wall_p` | `(npts, 3)` | Gauss-point coordinates |
| `/wall_dA` | `(npts,)` | area weights |
| `/wall_n` | `(npts, 3)` | outward normals |
| `/wall_q` | `(npts,)` | in-face Gauss index 0..15 |
| `/wall_eidx` | `(npts,)` | global element index |
| `/wall_etype` | `(npts,)` | element type id |

Install the plugin following `wall/plugin/README.txt` and run PyFR to produce
your own file.

## 3. Probe CSV

The probe GUI accepts two CSV layouts.

Full-field probe table (one row per time/point), expected columns:

```
t, x, y, z, rho, u, v, w, p
```

Time series at fixed probes, expected columns:

```
t_s, t_rel_ms, p-101325_pt0_x..._y..._z...[Pa], ...
```

The time-series header encodes probe names and coordinates. Provide your own
CSV; the GUI's `--selftest` also requires a CSV argument.

## 4. COMSOL acoustic field

The Howe GUI expects a COMSOL ASCII export with a header such as:

```
% Model: ...
% Dimension: 2
% Nodes: 17408
...
```

The acoustic pressure/velocity field must be on the same plane as the flow
slice. See `Howe/README.txt` for the expected columns.

## 5. Model outputs

`Model/` scripts write CSV/PNG outputs next to the scripts:

- `LIU_fnp.csv`, `LIU_compare_Q8.csv`, `LIU_compare_Q_scan.csv`;
- `Q_sweep*.csv`, `Q_multi_U_Liu.csv`, `LIU_phi_fit.csv`,
  `LIU_sensitivity.csv`;
- corresponding `.png` figures.

These files are **generated locally** and are not part of the repository.
The experimental points used by `liu_compare_q8.py` are the built-in
`LIU_EXP_D120` code preset (an approximate digitization of Liu 2023
Fig. 14a); use `--exp your_data.csv` for real measurements.

## 6. Data intentionally excluded

| File | Approx. size | Source |
|---|---|---|
| `wall-p.h5` | 10.6 GB | PyFR `wallsource` plugin |
| `cavity3d-*.pyfrs` | 720 MB | PyFR iLES snapshot |
| `3dcavity.pyfrm` | 69 MB | PyFR mesh |
| `howe.npz` | 10 MB | derived Howe volume data |
| `mpt_slice.csv` | 10 MB | derived MPT slice |
| `howe_tecplot*.dat` | 25 MB each | derived Tecplot export |
| `probe3d*.csv` | 0.3-2.6 MB | probe samples |
| `583.29Hz.txt` | 1.2 MB | COMSOL acoustic-field sample |
| `doak3m_*.csv` | 1.4 MB | Doak3M sample |
| `demo_*.png/gif`, `_diag_*.png` | < 3 MB each | GUI/diagnostic previews |
| Model `*.csv/*.png` | < 0.4 MB each | generated model outputs |

Do not commit these to a public repository; use Git LFS or an external data
archive if you need to share them.

## 7. Privacy and licensing

Before publishing data, remove:

- personal paths, user names, machine names;
- unpublished experimental data without consent;
- third-party copyrighted figures/PDFs;
- any API keys, tokens, or credentials.
