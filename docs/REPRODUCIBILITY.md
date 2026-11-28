# Reproducibility

## 1. Environment

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements-lock.txt
```

The lock file lists the exact versions used for the v0.1.0 tests. Use
`requirements.txt` if you prefer compatible ranges.

## 2. Core self-tests

```powershell
python Model\model_core.py --selftest
python Model\q_sweep_core.py
python Model\q_sweep_gui.py --selftest
python Model\model_gui.py --selftest
python Model\claire_figs.py --selftest
python Model\depth_maps.py --selftest
python Model\claire_DU.py --selftest
python MPT\mpt_gui.py --selftest
python MPT\mpt3d_gui.py --selftest
python Alpha\alpha_gui.py --selftest
python Doak3M\doak_gui.py --selftest
python Suite\suite_app.py --selftest
```

Expected: `SELFTEST PASS` / exit code 0. `--smoke` creates and destroys the
Tk windows; it needs a desktop session. `Probe`, `Howe`, `slice`, and `wall`
self-tests require user-supplied data.

## 3. Low-order model figures

From the repository root:

```powershell
python Model\reproduce_liu_fnp.py
python Model\liu_compare_q8.py
python Model\liu_compare_qscan.py
python Model\q_sweep_liu.py
python Model\q_multi_u_liu.py
python Model\phi_fit_liu.py
python Model\sensitivity_liu.py
python Model\claire_figs.py
python Model\depth_maps.py
python Model\claire_DU_all.py
python Model\ourmodel_DU_all.py
python Model\liu_DU_all.py
```

Outputs are written next to the scripts (CSV/PNG) and are **not** committed.
The Q=8 comparison uses the built-in `LIU_EXP_D120` digitization; pass
`--exp your_experiment.csv` to use real data:

```powershell
python Model\liu_compare_q8.py --exp my_exp.csv
python Model\liu_compare_qscan.py --exp my_exp.csv
```

CSV format: two columns `U,f`; a header row is accepted.

## 4. 3D post-processing

These require your own PyFR data and/or acoustic fields (not included):

```powershell
python slice\pyfr_slice_gui.py
python MPT\mpt_gui.py
python Howe\howe_gui.py
python Alpha\alpha_gui.py
python Doak3M\doak_gui.py
python wall\wall_gui.py
python probe\probe_gui.py
```

For `probe`, pass your own CSV. For `Howe`, provide your own COMSOL/field
export. For `wall`, provide your own `wall-p.h5`.

## 5. Random seeds

Time-domain simulations in `Model/model_core.py` accept a `seed`. The default
is `seed=0`; keep it fixed when comparing runs. SPOD/POD/DMD in `slice` use
deterministic linear algebra; any randomness is in the input data.

## 6. Data provenance

This release ships **no data files**. The built-in `LIU_EXP_D120` points are
an approximate digitization of Liu (2023) Fig. 14(a) and should be replaced
with raw measurements for quantitative work. See `docs/DATA.md`.
