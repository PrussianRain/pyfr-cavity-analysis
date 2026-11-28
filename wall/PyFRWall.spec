# -*- mode: python ; coding: utf-8 -*-

a = Analysis(
    ['wall_gui.py'],
    pathex=[],
    binaries=[],
    datas=[],
    hiddenimports=['PIL.Image'],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=['PyQt5', 'PyQt6', 'PySide6', 'PySide2', 'pandas', 'IPython',
              'pytest', 'vtk', 'meshio', 'pyvista', 'tkinter.test', 'test',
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
    name='PyFRWall',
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
