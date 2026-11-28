# -*- mode: python ; coding: utf-8 -*-

import os

HERE = os.path.abspath(SPECPATH)

a = Analysis(
    ['alpha_gui.py'],
    pathex=[os.path.join(HERE, '..', 'Howe'),
            os.path.join(HERE, '..', 'MPT')],
    binaries=[],
    datas=[],
    hiddenimports=['howe_core', 'mpt_core', 'mpt3d_core', 'alpha_core'],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=['PyQt5', 'PyQt6', 'PySide6', 'pandas', 'IPython', 'pytest',
              'vtk', 'pyvista', 'tkinter.test', 'test'],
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
    name='PyFRAlpha',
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
