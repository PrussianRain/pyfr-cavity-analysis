# Examples

This source release contains **no sample data or generated figures**. The
`Model/` scripts generate their CSV/PNG outputs locally; everything else
expects your own PyFR/CSV/HDF5 data.

## Generate the low-order model figures

```powershell
python Model\reproduce_liu_fnp.py
python Model\liu_compare_q8.py
python Model\liu_compare_qscan.py
python Model\q_sweep_liu.py
python Model\liu_DU_all.py
python Model\ourmodel_DU_all.py
```

Outputs appear next to the scripts:

- `Model/LIU_fnp.png`, `Model/LIU_compare_Q8.png`,
  `Model/LIU_compare_Q_scan.png`, `Model/Q_sweep_Liu.png`;
- `Model/depth_out/LIU/fig07_LIU_stability.png`,
  `fig11_LIU_limitmap.png`, `fig_gcrit_switch.png`,
  `fig_mode_variable.png`;
- `Model/depth_out/OUR/fig07_OUR_stability.png`,
  `fig11_OUR_limitmap.png`.

## Input data you must provide

| Tool | Input |
|---|---|
| `probe/probe_gui.py` | your probe CSV (`t,x,y,z,rho,u,v,w,p` or time-series layout) |
| `Howe/howe_gui.py` | PyFR snapshots + your COMSOL/field export |
| `Doak3M/doak_gui.py` | PyFR snapshots |
| `MPT/mpt_gui.py` | PyFR snapshots |
| `slice/pyfr_slice_gui.py` | `.pyfrs` + `.pyfrm` |
| `wall/wall_gui.py` | `wall-p.h5` |
| `Model/*` | no external data; built-in parameter presets |

The built-in `LIU_EXP_D120` points are an approximate digitization of
Liu (2023) Fig. 14(a). Use `--exp your_data.csv` for real measurements.
