# Building and packaging

## 1. Source environment

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Tested with Python 3.12.0 on Windows 11. `tkinter` is required for the GUIs.
Linux users may need `sudo apt install python3-tk`.

## 2. Run from source

```powershell
python Suite\suite_app.py
python Model\model_gui.py
python Model\q_sweep_gui.py
python slice\pyfr_slice_gui.py
```

## 3. PyInstaller

Each module includes a `.spec` file. Install PyInstaller:

```powershell
pip install pyinstaller
```

Build one module:

```powershell
cd Model
python -m PyInstaller --noconfirm --clean PyFRModel.spec
copy dist\PyFRModel.exe .
```

Build all modules:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\build_all_exes.ps1
```

The release `.spec` files use `runtime_tmpdir=None`, so one-file executables
extract to the system temporary directory. If your system drive is nearly
full, set `TMP`/`TEMP` to a drive with space before launching the one-file
executable, or edit the spec to use a local `_runtime_tmp` directory.

## 4. UPX

The specs set `upx=False` by default. If UPX is installed and you want smaller
binaries, set `upx=True` in the relevant spec; verify the executable still
starts before distributing it.

## 5. What is not included

- Prebuilt `.exe` files.
- PyFR itself.
- Large `.pyfrs/.pyfrm/.h5/.npz` data.
- The `wall-p.h5` example.

Build locally and distribute binaries as separate release assets if needed.
