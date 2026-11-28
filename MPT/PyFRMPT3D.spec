# -*- mode: python ; coding: utf-8 -*-

a = Analysis(
    ['mpt3d_gui.py'],
    pathex=[],
    binaries=[],
    datas=[],
    hiddenimports=['mpt_core', 'mpt3d_core'],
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
    name='PyFRMPT3D',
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
