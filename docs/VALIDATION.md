# Validation status

Validation is deliberately mixed: the low-order model has quantitative
self-tests and literature reproduction; the 3D post-processing tools are
validated mainly by internal self-tests and example cases. Read the caveats
before using the numbers in a paper.

## 1. Self-tests in this data-free release

| Command | Status (v0.1.0 test machine) |
|---|---|
| `python Model/model_core.py --selftest` | PASS (10 checks) |
| `python Model/model_gui.py --selftest` | PASS |
| `python Model/q_sweep_core.py` | PASS |
| `python Model/q_sweep_gui.py --selftest` | PASS |
| `python Model/claire_figs.py --selftest` | PASS |
| `python Model/depth_maps.py --selftest` | PASS |
| `python Model/claire_DU.py --selftest` | PASS |
| `python MPT/mpt_gui.py --selftest` | PASS |
| `python MPT/mpt3d_gui.py --selftest` | PASS |
| `python Alpha/alpha_gui.py --selftest` | PASS |
| `python Doak3M/doak_gui.py --selftest` | PASS |
| `python Suite/suite_app.py --selftest` | PASS |
| `python Model/model_gui.py --smoke` | OK |
| `python Model/q_sweep_gui.py --smoke` | OK |
| `python scripts/run_selftests.py --all` | all 12 selected checks pass |

`Probe`, `Howe`, `slice`, and `wall` self-tests require user-supplied CSV /
PyFR / `wall-p.h5` data, which are not included. Their code is present; run
them against your own data. A failure without data is expected, not a release
regression.

## 2. Low-order model

- Bourquard et al. (JFM 2021) reproduction: Fig. 6, 7, 9, 10, 11, 15;
  e.g. U=74 m/s, L=250 mm gives f≈987.6 Hz, growth≈27.8 1/s, B≈120 Pa.
- Liu (JSV 2023) `f_np(U)` reproduction: maximum error about **0.8%** over
  U=14–30 m/s.
- Q=8 comparison (`Model/liu_compare_q8.py`):
  - vs Liu `f_np`: mean 0.19%, max 0.91%;
  - vs the built-in `LIU_EXP_D120` digitization: mean 1.31%, max 4.09%;
  - Liu `f_np` vs the same digitization: mean 1.26%, max 4.12%.
- Q scan (`Model/liu_compare_qscan.py`): the mean error is flat around
  1.22–1.31% for Q≈8–20; the best fixed Q≈16.5 only improves the mean by
  0.09 percentage points while increasing the max error. Q=8–10 is the
  recommended physical range.

## 3. 3D iLES example

The PyFR deck (`workingsheets/AcousticResonace/PyFR计算.pptx`, not included)
reports for D=120 mm, L=80 mm, W=60 mm, U=14.88 m/s:

- `f(0,0,1)` formula: 567 Hz;
- COMSOL: 583.29 Hz;
- experiment (Liu): 585 Hz;
- formula-to-experiment error: 3.17%.

This supports using the experimental `f_e=585 Hz` rather than the 567 Hz
formula value for the D=120 depth-table case.

## 4. Known limitations

- Single-mode, lumped-parameter model; no spanwise/3D mode shape.
- `Q`, `St_s`, `phi`, `sigma_s`, `K_e`, `A_s` are effective/calibrated
  parameters, not first-principles constants.
- Absolute pressure/SPL requires calibration; the model is strongest for
  frequency, growth rate, threshold and mode selection.
- The built-in `LIU_EXP_D120` points are an approximate digitization of a
  published figure; the generated comparison CSV is not shipped.
- The current depth scan assumes `Q` is independent of depth; `Q(D)` is not
  modeled.
- High-Q scans can show root-family switching; use the `Gcrit_n(U)` envelope
  and root tracking rather than a single global `max Re` line.
