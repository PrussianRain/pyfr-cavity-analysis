# -*- mode: python ; coding: utf-8 -*-

import os

HERE = os.path.abspath(SPECPATH)

a = Analysis(
    ['suite_app.py'],
    pathex=[os.path.join(HERE, '..', 'Howe'),
            os.path.join(HERE, '..', 'MPT'),
            os.path.join(HERE, '..', 'Alpha'),
            os.path.join(HERE, '..', 'probe'),
            os.path.join(HERE, '..', 'wall'),
            os.path.join(HERE, '..', 'Model')],
    binaries=[],
    datas=[(os.path.join(HERE, 'PyFRSuite.ico'), '.')],
    hiddenimports=['howe_core', 'mpt_core', 'mpt3d_core', 'alpha_core',
                   'suite_engine', 'flow_core', 'tecplot_core',
                   'slice_core', 'suite_pages_extra', 'probe_gui',
                   'wall_gui', 'model_core'],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=['PyQt5', 'PyQt6', 'PySide6', 'pandas', 'IPython', 'pytest',
              'vtk', 'pyvista', 'tkinter.test', 'test',
              'torch', 'torchvision', 'torchaudio', 'tensorflow',
              'jax', 'jaxlib', 'sklearn'],
    noarchive=False,
    optimize=0,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    [],
    name='PyFRSuite',
    icon=os.path.join(HERE, 'PyFRSuite.ico'),
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    upx_exclude=[],
    runtime_tmpdir=None,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)
