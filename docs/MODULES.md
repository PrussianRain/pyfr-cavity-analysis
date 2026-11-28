# Modules

The release keeps the original sibling layout because `Suite/` and `Alpha/`
add `../Howe`, `../MPT`, `../Alpha`, `../probe`, `../wall`, `../Model` to
`sys.path`. Do not flatten the directories unless you also update those
imports.

| Module | Entry point | Purpose | Main inputs | Main outputs |
|---|---|---|---|---|
| `Alpha/` | `alpha_gui.py` | Rossiter alpha from phase budget; edge/formation/distribution decomposition | PyFR `.pyfrs/.pyfrm` | `alpha_edge`, `alpha_net`, phase terms, gamma |
| `Doak3M/` | `doak_gui.py` | Doak three-mode Helmholtz decomposition: vortical `B`, acoustic `-grad psi_A`, thermal `-grad psi_T` | PyFR snapshots | `B/A/T`, `p_A`, `p_H`, spectra, maps |
| `Howe/` | `howe_gui.py` | Howe acoustic power `P_H = -rho0 <(omega x u) . u_a>` and four-term decomposition | PyFR snapshots + COMSOL acoustic field | `P11/P12/P21/P22`, `P_H`, integrals, maps |
| `MPT/` | `mpt_gui.py`, `mpt3d_gui.py` | Linear frequency-domain Doak momentum-potential decomposition | PyFR snapshots | `p_A`, `p_H`, `psi`, maps |
| `Model/` | `model_gui.py`, `q_sweep_gui.py` | Two-port delayed low-order model; Q sweep; modal competition; Claire/Liu validation | Parameters (`f_e`, `Q`, `L`, `W`, `kappa`, `St_s`, `phi`, ...) | stability roots, `Gcrit_n(U)`, D-U maps, limit cycles, CSV/PNG |
| `probe/` | `probe_gui.py` | Probe time series, PSD, SPL, wavelet time-frequency | CSV time series | PSD, SPL, spectrogram, CSV |
| `slice/` | `pyfr_slice_gui.py` | PyFR slice fields, statistics, POD/SPOD/DMD, animations, Howe page | `.pyfrs` + `.pyfrm` | fields, spectra, modes, GIF/PNG |
| `Suite/` | `suite_app.py` | Integrated 11-page GUI reusing the cores above | PyFR snapshots | unified analysis and export |
| `wall/` | `wall_gui.py` | Wall-pressure statistics, maps, PSD, animation | `wall-p.h5` | maps, PSD, CSV/VTU/Tecplot |
| `wall/plugin/` | PyFR plugin | Writes `wall-p.h5` during a PyFR run | PyFR solver | `wall-p.h5` |
| `wall/tools/` | CLI scripts | Live-file snapshot; wall geometry extraction | `wall-p.h5`, `.pyfrm` | snapshot `.h5`, surface geometry |

## Running from source

Each GUI can be launched directly:

```powershell
python Alpha\alpha_gui.py
python Doak3M\doak_gui.py
python Howe\howe_gui.py
python MPT\mpt_gui.py
python MPT\mpt3d_gui.py
python Model\model_gui.py
python Model\q_sweep_gui.py
python probe\probe_gui.py
python slice\pyfr_slice_gui.py
python Suite\suite_app.py
python wall\wall_gui.py
```

Command-line entry points and self-tests are documented in each module's
`README.txt` and in `docs/REPRODUCIBILITY.md`.

## Dependencies

- Core: `numpy`, `scipy`, `matplotlib`, `h5py`, `Pillow`, `tkinter`.
- Optional: `meshio` for some `.vtu` inputs; `python-docx` for
  `Model/make_report_docx.py`.
- `pyfr` is only required by `wall/plugin/wallsource.py`, which is installed
  into a PyFR environment. The analysis GUIs do not import PyFR.
