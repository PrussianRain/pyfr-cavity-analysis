# -*- mode: python ; coding: utf-8 -*-
#
# PyFRModel 精简打包配置。
# 运行时依赖只有：
#   numpy / scipy.optimize / matplotlib(TkAgg + Agg) / tkinter
# 因此显式排除其它 GUI 工具包、未使用的 matplotlib 后端、
# scipy 未使用子包，以及 pandas/numba/torch 等重型库。
# 注意：不要排除 PIL、fontTools、scipy.sparse/spatial/linalg/special/fft，
#       它们是 TkAgg 显示、字体管理和 scipy.optimize 的运行时依赖。

import os

HERE = os.path.abspath(SPECPATH)

EXCLUDES = [
    # 其它 GUI 工具包（本程序只用 tkinter）
    'PyQt5', 'PyQt6', 'PySide2', 'PySide6', 'wx', 'gi', 'cairo',
    # 交互式 / 笔记本
    'IPython', 'jupyter', 'jupyter_client', 'jupyter_core', 'notebook',
    'ipykernel', 'ipywidgets', 'nbconvert', 'nbformat', 'qtconsole',
    # 测试 / 文档工具
    'pytest', 'nose', 'coverage', 'sphinx', 'docutils', 'jinja2',
    'markupsafe', 'lib2to3',
    'matplotlib.tests', 'matplotlib.testing', 'matplotlib.sphinxext',
    'numpy.tests', 'scipy.tests', 'tkinter.test', 'test',
    # 未使用的 matplotlib 后端（只保留 TkAgg -> Agg）
    'matplotlib.backends.backend_qtagg',
    'matplotlib.backends.backend_qt5agg',
    'matplotlib.backends.backend_qt',
    'matplotlib.backends.backend_qt5',
    'matplotlib.backends.backend_qt6agg',
    'matplotlib.backends.backend_gtk',
    'matplotlib.backends.backend_gtk3',
    'matplotlib.backends.backend_gtk3agg',
    'matplotlib.backends.backend_gtk4',
    'matplotlib.backends.backend_gtk4agg',
    'matplotlib.backends.backend_gtkcairo',
    'matplotlib.backends.backend_wx',
    'matplotlib.backends.backend_wxagg',
    'matplotlib.backends.backend_nbagg',
    'matplotlib.backends.backend_webagg',
    'matplotlib.backends.backend_webagg_core',
    'matplotlib.backends.backend_pdf',
    'matplotlib.backends.backend_ps',
    'matplotlib.backends.backend_svg',
    'matplotlib.backends.backend_pgf',
    'matplotlib.backends.backend_cairo',
    'matplotlib.backends.backend_template',
    'matplotlib.backends.backend_macosx',
    'matplotlib.backends.qt_editor',
    'mpl_toolkits',
    # scipy 中未被 scipy.optimize 使用的子包
    'scipy.signal', 'scipy.io', 'scipy.ndimage', 'scipy.stats',
    'scipy.integrate', 'scipy.interpolate', 'scipy.cluster',
    'scipy.datasets', 'scipy.misc', 'scipy.odr',
    # 未使用的数据/科学计算重型包
    'pandas', 'polars', 'pyarrow', 'numba', 'llvmlite', 'sympy',
    'xarray', 'dask', 'sklearn', 'statsmodels', 'h5py', 'netCDF4',
    'tables', 'astropy', 'cv2', 'skimage', 'imageio', 'bokeh',
    'plotly', 'seaborn',
    # 报告 / 表格（make_report_docx.py 不参与打包）
    'docx', 'pptx', 'openpyxl', 'xlrd', 'reportlab',
    # 网络 / 云 / 数据库
    'requests', 'urllib3', 'bs4', 'lxml', 'yaml', 'sqlalchemy',
    'boto3', 'botocore', 'paramiko', 'redis', 'pymongo',
    # 深度学习 / 3D 可视化
    'tensorflow', 'torch', 'jax', 'keras', 'onnx', 'transformers',
    'vtk', 'pyvista', 'mayavi', 'OpenGL', 'glfw', 'pygame',
]

a = Analysis(
    ['model_gui.py'],
    pathex=[HERE],
    binaries=[],
    datas=[],
    hiddenimports=['model_core'],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=EXCLUDES,
    noarchive=False,
    optimize=1,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    [],
    name='PyFRModel',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,          # 未安装 UPX；关闭以避免无意义的告警
    upx_exclude=[],
    # C: 盘空间紧张，onefile 解压目录固定到 E: 的模型目录下。
    runtime_tmpdir=None,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)
