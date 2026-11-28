# Troubleshooting

## `ModuleNotFoundError: model_core` / `howe_core` / `mpt_core`

Run the GUI from its own directory, or use `Suite/suite_app.py`. The release
preserves the sibling layout because `Suite` and `Alpha` add the adjacent
module directories to `sys.path`.

## `No module named tkinter`

- Windows: reinstall Python with the "tcl/tk and IDLE" option.
- Linux: `sudo apt install python3-tk`.
- macOS: use the python.org installer, not a minimal Homebrew Python.

## `matplotlib` complains about a backend

The GUIs set `TkAgg`. For headless scripts, set:

```python
import matplotlib
matplotlib.use("Agg")
```

The analysis scripts already do this where appropriate.

## Missing `h5py`, `meshio`, `PIL`, or `docx`

```powershell
pip install -r requirements.txt
```

`meshio` is only needed for some `.vtu` inputs; `python-docx` is only needed
for `Model/make_report_docx.py`.

## `pyfr` import error

The analysis GUIs do **not** need PyFR. Only
`wall/plugin/wallsource.py` runs inside a PyFR installation. Install PyFR in
that environment following its own documentation; do not install the plugin
into the analysis virtual environment.

## One-file executable fails to start ("Failed to extract ...")

One-file PyInstaller builds extract to `%TEMP%`. If the system drive is full,
set `TMP`/`TEMP` to a drive with free space before launching, or build a
`--onedir` version. See `docs/BUILD.md`.

## Chinese labels show as boxes

Install a font such as Microsoft YaHei / SimHei, or change the
`font.sans-serif` list in the scripts to a font available on your system.

## Large file / memory errors

- Use 64-bit Python.
- Do not load an entire multi-GB `wall-p.h5` if you only need a few probes;
  use the GUI's selection tools or `wall/tools/wallp_snapshot.py`.
- Close other memory-heavy applications before SPOD/MPT/Howe on large 3D
  boxes.

## Paths with spaces or Chinese characters

Quote paths in PowerShell and prefer absolute paths when using CLI options.
The GUI file dialogs handle Unicode paths.

## High-DPI scaling

Tk may look small on 4K screens. Set the Windows compatibility "Override high
DPI scaling behavior" for `python.exe` or the built executable, or call
`tk scaling` in a local patch.

## I found a numerical artifact / root jump

High-Q scans can switch between cavity-locked and shear-layer roots. Use the
modal-competition page (`Gcrit_n(U)`) and root tracking; do not interpret a
single `max Re` line as one continuous physical branch.
