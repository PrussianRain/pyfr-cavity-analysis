# -*- coding: utf-8 -*-
"""
doak_gui.py —— Doak 动量势三模态（声/涡/热）Helmholtz 分解 图形界面

功能
  1. 读取 .pyfrs/.pyfrm，在 z=const 平面取薄层，插值到规则网格
  2. 频域单频（推荐）或时域逐快照 两种 Doak 三模态分解
  3. 显示 |m'|、|B'|、|∇ψ'|、声/热模态、相位、分量
  4. 剖面、能量占比、诊断（重构误差/散度/连续方程残差）
  5. 导出 PNG / CSV / VTU / NPZ

用法
  python doak_gui.py [--sol 解.pyfrs] [--mesh 网格.pyfrm]
  python doak_gui.py --selftest
  python doak_gui.py --smoke      仅创建/销毁界面（自检）

依赖：numpy、scipy、h5py、matplotlib、tkinter
"""

import argparse
import glob
import os
import queue
import sys
import threading
import time
import traceback

import numpy as np

import matplotlib
matplotlib.use("TkAgg")
matplotlib.rcParams.update({
    "font.sans-serif": ["Microsoft YaHei", "SimHei", "SimSun", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "font.size": 9,
})
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import (FigureCanvasTkAgg,
                                               NavigationToolbar2Tk)

import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import doak_core as dc

SURF, INK1, INK2, MUTED, GRID = (
    "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9")
CMAP_SIGNED = LinearSegmentedColormap.from_list(
    "bwo", ["#2a78d6", SURF, "#eb6834"], N=256)
CMAP_ABS = matplotlib.colormaps["viridis"]
CMAP_PHASE = matplotlib.colormaps["twilight"]

DEFAULT_FOLDER = os.getcwd()

FIELDS_ALL = ["mmag", "Bmag", "Amag", "Tmag", "Umag", "Bx", "By",
              "Ax", "Ay", "Tx", "Ty", "Ux", "Uy", "psi", "psiA",
              "psiT", "pA", "pH", "p", "rho",
              "srcB", "srcA", "srcT", "srcS", "srcTot",
              "divFluxB", "divFluxA", "divFluxT",
              "alpha1x", "alpha1y", "alpha2x", "alpha2y",
              "alpha_x", "alpha_y", "HA", "HT", "HB", "H", "S", "T"]
FIELDS_SCALAR = ["Bx", "By", "Ax", "Ay", "Tx", "Ty", "Ux", "Uy",
                 "psi", "psiA", "psiT", "pA", "pH", "p", "rho",
                 "srcB", "srcA", "srcT", "srcS", "srcTot",
                 "divFluxB", "divFluxA", "divFluxT",
                 "alpha1x", "alpha1y", "alpha2x", "alpha2y",
                 "alpha_x", "alpha_y", "HA", "HT", "HB", "H", "S", "T"]


class ScrollFrame(ttk.Frame):
    def __init__(self, master, width=400, **kw):
        super().__init__(master, **kw)
        self.canvas = tk.Canvas(self, borderwidth=0, highlightthickness=0,
                                width=width, background=SURF)
        vsb = ttk.Scrollbar(self, orient="vertical",
                            command=self.canvas.yview)
        self.canvas.configure(yscrollcommand=vsb.set)
        vsb.pack(side="right", fill="y")
        self.canvas.pack(side="left", fill="both", expand=True)
        self.inner = ttk.Frame(self.canvas)
        self._win = self.canvas.create_window((0, 0), window=self.inner,
                                              anchor="nw")
        self.inner.bind("<Configure>", self._on_inner)
        self.canvas.bind("<Configure>", self._on_canvas)
        self.canvas.bind("<Enter>",
                         lambda e: self.canvas.bind_all("<MouseWheel>",
                                                        self._wheel))
        self.canvas.bind("<Leave>",
                         lambda e: self.canvas.unbind_all("<MouseWheel>"))

    def _on_inner(self, _e=None):
        self.canvas.configure(scrollregion=self.canvas.bbox("all"))

    def _on_canvas(self, e):
        self.canvas.itemconfigure(self._win, width=e.width)

    def _wheel(self, e):
        self.canvas.yview_scroll(int(-e.delta / 120), "units")


class App(tk.Tk):
    def __init__(self, sol=None, mesh=None):
        super().__init__()
        self.title("Doak 三模态 Helmholtz 分解（声 / 涡 / 热）")
        self.geometry("1560x940+30+15")
        self.minsize(1200, 760)
        try:
            self.configure(background=SURF)
            ttk.Style(self).theme_use("vista")
        except Exception:
            pass

        self.mesh = None
        self.mesh_path = ""
        self.folder = ""
        self.paths = []
        self.times = []
        self.data = None
        self.res = None
        self._busy = False
        self._cancel = False
        self._im = None
        self._cb = None
        self.q = queue.Queue()
        self._data_key = None
        self.prog_var = tk.DoubleVar(value=0.0)

        left = ScrollFrame(self, width=410)
        left.pack(side="left", fill="y", padx=(6, 0), pady=6)
        right = ttk.Frame(self)
        right.pack(side="left", fill="both", expand=True, padx=6, pady=6)
        self._build_status(right)
        self._build_tabs(right)
        self._build_controls(left.inner)

        if sol:
            self.folder_var.set(os.path.dirname(os.path.abspath(sol)))
        elif os.path.isdir(DEFAULT_FOLDER):
            self.folder_var.set(DEFAULT_FOLDER)
        self.mesh_var.set(mesh or "")
        self._say("1) 扫描快照  2) 读取流场  3) 设 f0 后运行分解。"
                  "  空腔低马赫建议：频域 + 等熵近似 + 密度源 + 顶边压力节点/侧边零通量。")
        if self.folder_var.get():
            self.after(300, self.scan_folder)
        self.after(120, self._poll)

    # ============================================================ 控件
    def _build_controls(self, par):
        f1 = ttk.LabelFrame(par, text=" 1. 流场数据 ")
        f1.pack(fill="x", padx=4, pady=(4, 6))
        self.folder_var = tk.StringVar()
        self.mesh_var = tk.StringVar()
        self.info_var = tk.StringVar(value="尚未扫描")
        self._row_entry(f1, "解文件夹", self.folder_var, 0, self.choose_folder)
        self._row_entry(f1, "网格 .pyfrm", self.mesh_var, 1, self.choose_mesh)
        b = ttk.Frame(f1)
        b.pack(fill="x", padx=4, pady=2)
        ttk.Button(b, text="扫描快照", command=self.scan_folder).pack(
            side="left")
        ttk.Button(b, text="读取流场", command=self.load_flow).pack(
            side="left", padx=(6, 0))
        ttk.Label(f1, textvariable=self.info_var, foreground=INK2,
                  wraplength=380, justify="left").pack(fill="x", padx=4,
                                                      pady=(2, 4))

        f2 = ttk.LabelFrame(par, text=" 2. 切面与网格 ")
        f2.pack(fill="x", padx=4, pady=(0, 6))
        self.z_var = tk.StringVar(value="30")
        self.h_var = tk.StringVar(value="4")
        self.nx_var = tk.StringVar(value="200")
        self.ny_var = tk.StringVar(value="200")
        self.x0_var = tk.StringVar(value="-10")
        self.x1_var = tk.StringVar(value="90")
        self.y0_var = tk.StringVar(value="-130")
        self.y1_var = tk.StringVar(value="10")
        self.method_var = tk.StringVar(value="idw")
        self.mask_var = tk.BooleanVar(value=True)
        self.cx0_var = tk.StringVar(value="0")
        self.cx1_var = tk.StringVar(value="80")
        self.cy0_var = tk.StringVar(value="-120")
        self.cy1_var = tk.StringVar(value="0")
        self._grid2(f2, "z (mm)", self.z_var, "厚度 (mm)", self.h_var, 0)
        self._grid2(f2, "nx", self.nx_var, "ny", self.ny_var, 1)
        self._grid2(f2, "x min (mm)", self.x0_var, "x max (mm)", self.x1_var, 2)
        self._grid2(f2, "y min (mm)", self.y0_var, "y max (mm)", self.y1_var, 3)
        r = ttk.Frame(f2)
        r.pack(fill="x", padx=4, pady=2)
        ttk.Label(r, text="插值", width=9).pack(side="left")
        ttk.Combobox(r, textvariable=self.method_var, width=10, state="readonly",
                     values=("idw", "linear", "nearest")).pack(side="left")
        ttk.Checkbutton(r, text="几何掩膜", variable=self.mask_var).pack(
            side="left", padx=(10, 0))
        self._grid2(f2, "腔 x0", self.cx0_var, "腔 x1", self.cx1_var, 4)
        self._grid2(f2, "腔 y0", self.cy0_var, "腔 y1", self.cy1_var, 5)
        ttk.Label(f2, text="几何/范围单位 mm；腔体默认 0..80 × -120..0",
                  foreground=MUTED).pack(anchor="w", padx=4, pady=(0, 4))

        f3 = ttk.LabelFrame(par, text=" 3. 分解设置 ")
        f3.pack(fill="x", padx=4, pady=(0, 6))
        self.mode_var = tk.StringVar(value="freq")
        r = ttk.Frame(f3)
        r.pack(fill="x", padx=4, pady=2)
        ttk.Label(r, text="方法", width=9).pack(side="left")
        ttk.Radiobutton(r, text="频域单频（推荐）", value="freq",
                        variable=self.mode_var,
                        command=self._mode_changed).pack(side="left")
        ttk.Radiobutton(r, text="时域逐快照", value="time",
                        variable=self.mode_var,
                        command=self._mode_changed).pack(side="left",
                                                         padx=(8, 0))
        self.f0_var = tk.StringVar(value="554.9")
        self.c0_var = tk.StringVar(value="343")
        self.smooth_var = tk.StringVar(value="1.0")
        self.boundary_var = tk.StringVar(value="顶边 psi'=0 + 侧边零通量")
        self.source_var = tk.StringVar(value="连续性 ∂ρ'/∂t（论文）")
        self.thermal_var = tk.StringVar(value="等熵近似（空腔推荐）")
        r = ttk.Frame(f3)
        r.pack(fill="x", padx=4, pady=2)
        ttk.Label(r, text="f0 (Hz)", width=9).pack(side="left")
        ttk.Entry(r, textvariable=self.f0_var, width=10).pack(side="left")
        ttk.Button(r, text="从 probe3d.csv 估计", command=self.auto_f0).pack(
            side="left", padx=(6, 0))
        self._grid2(f3, "c0 (m/s)", self.c0_var, "平滑 (格点)", self.smooth_var, 0)
        self._combo(f3, "边界", self.boundary_var,
                    ("开口 psi'=0（压力节点）",
                     "顶边 psi'=0 + 侧边零通量",
                     "开口 psi'=0（四边压力节点）",
                     "开口 Neumann（B'n=0，论文远场）",
                     "全 Neumann（封闭）"))
        self._combo(f3, "ψ' 源项", self.source_var,
                    ("连续性 ∂ρ'/∂t（论文）", "动量散度 -∇·m'（离散自洽）"))
        self._combo(f3, "声/热拆分", self.thermal_var,
                    ("等熵近似（空腔推荐）", "Doak 原版（p' 驱动，高马赫）"))
        r = ttk.Frame(f3)
        r.pack(fill="x", padx=4, pady=(4, 2))
        self.run_btn = ttk.Button(r, text="运行分解", command=self.compute)
        self.run_btn.pack(side="left")
        ttk.Button(r, text="取消", command=self.cancel_jobs).pack(
            side="left", padx=(6, 0))
        self.prog_var = tk.DoubleVar(value=0.0)

        f4 = ttk.LabelFrame(par, text=" 4. 显示 ")
        f4.pack(fill="x", padx=4, pady=(0, 6))
        self.stat_var = tk.StringVar(value="abs")
        self.idx_var = tk.IntVar(value=0)
        self.field_var = tk.StringVar(value="pA")
        self.auto_clim = tk.BooleanVar(value=True)
        self.cmin_var = tk.StringVar(value="")
        self.cmax_var = tk.StringVar(value="")
        r = ttk.Frame(f4)
        r.pack(fill="x", padx=4, pady=2)
        ttk.Label(r, text="统计", width=9).pack(side="left")
        self.stat_cb = ttk.Combobox(r, textvariable=self.stat_var, width=12,
                                    state="readonly",
                                    values=("abs", "phase"))
        self.stat_cb.pack(side="left")
        self.stat_cb.bind("<<ComboboxSelected>>", lambda e: self._stat_changed())
        r = ttk.Frame(f4)
        r.pack(fill="x", padx=4, pady=2)
        ttk.Label(r, text="快照", width=9).pack(side="left")
        self.idx_sp = ttk.Spinbox(r, from_=1, to=1, width=7,
                                  textvariable=self.idx_var,
                                  command=self.draw)
        self.idx_sp.pack(side="left")
        ttk.Label(r, text="（时域）", foreground=MUTED).pack(side="left",
                                                            padx=(4, 0))
        r = ttk.Frame(f4)
        r.pack(fill="x", padx=4, pady=2)
        ttk.Label(r, text="场", width=9).pack(side="left")
        self.field_cb = ttk.Combobox(r, width=22, state="readonly")
        self.field_cb.pack(side="left", fill="x", expand=True)
        self.field_cb.bind(
            "<<ComboboxSelected>>",
            lambda e: (self.field_var.set(self._field_key()), self.draw()))
        r = ttk.Frame(f4)
        r.pack(fill="x", padx=4, pady=2)
        ttk.Checkbutton(r, text="自动色标", variable=self.auto_clim).pack(
            side="left")
        ttk.Label(r, text="min").pack(side="left", padx=(8, 2))
        ttk.Entry(r, textvariable=self.cmin_var, width=8).pack(side="left")
        ttk.Label(r, text="max").pack(side="left", padx=(4, 2))
        ttk.Entry(r, textvariable=self.cmax_var, width=8).pack(side="left")
        r = ttk.Frame(f4)
        r.pack(fill="x", padx=4, pady=(4, 2))
        ttk.Button(r, text="重绘", command=self.draw).pack(side="left")
        ttk.Button(r, text="保存 PNG", command=self.save_png).pack(
            side="left", padx=(6, 0))

        f5 = ttk.LabelFrame(par, text=" 5. 导出 ")
        f5.pack(fill="x", padx=4, pady=(0, 6))
        r = ttk.Frame(f5)
        r.pack(fill="x", padx=4, pady=2)
        ttk.Button(r, text="NPZ（全部场）", command=self.save_npz).pack(
            side="left")
        ttk.Button(r, text="CSV（当前场）", command=self.save_csv).pack(
            side="left", padx=(6, 0))
        ttk.Button(r, text="VTU（当前场）", command=self.save_vtu).pack(
            side="left", padx=(6, 0))
        self._mode_changed()

    def _row_entry(self, parent, label, var, row, cmd):
        r = ttk.Frame(parent)
        r.pack(fill="x", padx=4, pady=1)
        ttk.Label(r, text=label, width=11).pack(side="left")
        ttk.Entry(r, textvariable=var).pack(side="left", fill="x",
                                            expand=True)
        ttk.Button(r, text="…", width=3, command=cmd).pack(side="left",
                                                           padx=(2, 0))

    def _grid2(self, parent, l1, v1, l2, v2, row):
        r = ttk.Frame(parent)
        r.pack(fill="x", padx=4, pady=1)
        ttk.Label(r, text=l1, width=11).pack(side="left")
        ttk.Entry(r, textvariable=v1, width=9).pack(side="left")
        ttk.Label(r, text=l2, width=9).pack(side="left", padx=(8, 0))
        ttk.Entry(r, textvariable=v2, width=9).pack(side="left")

    def _combo(self, parent, label, var, values):
        r = ttk.Frame(parent)
        r.pack(fill="x", padx=4, pady=1)
        ttk.Label(r, text=label, width=9).pack(side="left")
        ttk.Combobox(r, textvariable=var, values=values, width=30,
                     state="readonly").pack(side="left", fill="x", expand=True)

    def _build_status(self, parent):
        self.status_var = tk.StringVar(value="就绪")
        bar = ttk.Frame(parent)
        bar.pack(side="bottom", fill="x")
        self.pbar = ttk.Progressbar(bar, variable=self.prog_var, maximum=100)
        self.pbar.pack(side="left", fill="x", expand=True, padx=(0, 6))
        ttk.Label(bar, textvariable=self.status_var, width=42,
                  anchor="e").pack(side="left")

    def _build_tabs(self, parent):
        nb = ttk.Notebook(parent)
        nb.pack(fill="both", expand=True)
        # 云图
        t1 = ttk.Frame(nb)
        nb.add(t1, text="云图")
        self.fig = Figure(figsize=(9, 6.4), dpi=100)
        self.ax = self.fig.add_subplot(111)
        # 固定主图/色标位置：避免每次重绘 colorbar 反复挤压主 axes
        self.fig.subplots_adjust(left=0.10, right=0.86, bottom=0.10,
                                 top=0.92)
        self.cax = self.fig.add_axes([0.88, 0.15, 0.025, 0.70])
        self.canvas = FigureCanvasTkAgg(self.fig, master=t1)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)
        tb = NavigationToolbar2Tk(self.canvas, t1)
        tb.update()
        tb.pack(side="bottom", fill="x")
        self.map_info = tk.StringVar(value="")
        ttk.Label(t1, textvariable=self.map_info, foreground=INK2,
                  anchor="w").pack(side="bottom", fill="x")
        # 诊断
        t2 = ttk.Frame(nb)
        nb.add(t2, text="剖面 / 能量")
        r = ttk.Frame(t2)
        r.pack(side="top", fill="x", padx=4, pady=3)
        self.prof_axis_var = tk.StringVar(value="竖线 x=const")
        self.prof_pos_var = tk.StringVar(value="40")
        ttk.Label(r, text="剖面").pack(side="left")
        ttk.Combobox(r, textvariable=self.prof_axis_var, width=14,
                     state="readonly",
                     values=("竖线 x=const", "横线 y=const")).pack(
            side="left", padx=(4, 0))
        ttk.Label(r, text="位置 (mm)").pack(side="left", padx=(8, 2))
        ttk.Entry(r, textvariable=self.prof_pos_var, width=8).pack(side="left")
        ttk.Button(r, text="重绘", command=self.draw_diag).pack(
            side="left", padx=(6, 0))
        ttk.Button(r, text="导出剖面 CSV", command=self.save_profile).pack(
            side="left", padx=(6, 0))
        self.fig2 = Figure(figsize=(10, 6.2), dpi=100)
        self.canvas2 = FigureCanvasTkAgg(self.fig2, master=t2)
        self.canvas2.get_tk_widget().pack(fill="both", expand=True)
        # 源项
        t2b = ttk.Frame(nb)
        nb.add(t2b, text="源项")
        r = ttk.Frame(t2b)
        r.pack(side="top", fill="x", padx=4, pady=3)
        self.src_field_var = tk.StringVar(value="srcB")
        ttk.Label(r, text="时程场").pack(side="left")
        ttk.Combobox(r, textvariable=self.src_field_var, width=10,
                     state="readonly",
                     values=("srcB", "srcA", "srcT", "srcS", "srcTot",
                             "divFluxB", "divFluxA", "divFluxT")).pack(
            side="left", padx=(4, 0))
        ttk.Button(r, text="重绘", command=self.draw_src).pack(
            side="left", padx=(6, 0))
        ttk.Button(r, text="导出源项 CSV", command=self.save_src_csv).pack(
            side="left", padx=(6, 0))
        self.fig3 = Figure(figsize=(10, 6.2), dpi=100)
        self.canvas3 = FigureCanvasTkAgg(self.fig3, master=t2b)
        self.canvas3.get_tk_widget().pack(fill="both", expand=True)
        # 分离泡 / 相位
        t2c = ttk.Frame(nb)
        nb.add(t2c, text="分离泡 / 相位")
        r = ttk.Frame(t2c)
        r.pack(side="top", fill="x", padx=4, pady=3)
        self.sb_x0 = tk.StringVar(value="50")
        self.sb_x1 = tk.StringVar(value="85")
        self.sb_y0 = tk.StringVar(value="-30")
        self.sb_y1 = tk.StringVar(value="5")
        self.sb_uth = tk.StringVar(value="0.05")
        self.sb_smooth = tk.StringVar(value="1.0")
        self.sb_comp = tk.StringVar(value="最大连通域")
        self.sb_seedx = tk.StringVar(value="75")
        self.sb_seedy = tk.StringVar(value="-5")
        ttk.Label(r, text="ROI x0/x1/y0/y1 (mm)").pack(side="left")
        for v in (self.sb_x0, self.sb_x1, self.sb_y0, self.sb_y1):
            ttk.Entry(r, textvariable=v, width=6).pack(side="left", padx=1)
        ttk.Label(r, text="u阈值").pack(side="left", padx=(8, 1))
        ttk.Entry(r, textvariable=self.sb_uth, width=6).pack(side="left")
        ttk.Label(r, text="平滑").pack(side="left", padx=(6, 1))
        ttk.Entry(r, textvariable=self.sb_smooth, width=5).pack(side="left")
        ttk.Combobox(r, textvariable=self.sb_comp, width=11,
                     state="readonly",
                     values=("最大连通域", "含种子点", "全部反向流")).pack(
            side="left", padx=(6, 0))
        r2 = ttk.Frame(t2c)
        r2.pack(side="top", fill="x", padx=4, pady=3)
        ttk.Label(r2, text="种子 x/y").pack(side="left")
        ttk.Entry(r2, textvariable=self.sb_seedx, width=6).pack(side="left")
        ttk.Entry(r2, textvariable=self.sb_seedy, width=6).pack(side="left")
        self.sb_ref = tk.StringVar(value="腔底 p_A（MPT）")
        ttk.Label(r2, text="参考量").pack(side="left", padx=(10, 1))
        ttk.Combobox(r2, textvariable=self.sb_ref, width=20,
                     state="readonly",
                     values=("腔底 p_A（MPT）", "腔底总压 p",
                             "口部 dm_A/dt")).pack(side="left")
        self.sb_bx0 = tk.StringVar(value="10")
        self.sb_bx1 = tk.StringVar(value="70")
        self.sb_by0 = tk.StringVar(value="-120")
        self.sb_by1 = tk.StringVar(value="-110")
        self.sb_mx0 = tk.StringVar(value="0")
        self.sb_mx1 = tk.StringVar(value="80")
        r3 = ttk.Frame(t2c)
        r3.pack(side="top", fill="x", padx=4, pady=3)
        ttk.Label(r3, text="腔底区 x0/x1/y0/y1").pack(side="left")
        for v in (self.sb_bx0, self.sb_bx1, self.sb_by0, self.sb_by1):
            ttk.Entry(r3, textvariable=v, width=6).pack(side="left", padx=1)
        ttk.Label(r3, text="口部 x0/x1").pack(side="left", padx=(8, 1))
        ttk.Entry(r3, textvariable=self.sb_mx0, width=6).pack(side="left")
        ttk.Entry(r3, textvariable=self.sb_mx1, width=6).pack(side="left")
        ttk.Button(r3, text="计算/更新", command=self.draw_sb).pack(
            side="left", padx=(8, 0))
        ttk.Button(r3, text="导出 CSV", command=self.save_sb_csv).pack(
            side="left", padx=(4, 0))
        r4 = ttk.Frame(t2c)
        r4.pack(side="top", fill="x", padx=4, pady=3)
        self.sb_local_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(r4, text="A_SB 局部加密",
                        variable=self.sb_local_var).pack(side="left")
        self.sb_lnx = tk.StringVar(value="300")
        self.sb_lny = tk.StringVar(value="300")
        ttk.Label(r4, text="局部 nx/ny").pack(side="left", padx=(6, 1))
        ttk.Entry(r4, textvariable=self.sb_lnx, width=6).pack(side="left")
        ttk.Entry(r4, textvariable=self.sb_lny, width=6).pack(side="left")
        ttk.Button(r4, text="读取局部", command=self.load_local_sb).pack(
            side="left", padx=(6, 0))
        self.sb_local_info = tk.StringVar(value="局部：未读取（用全局网格）")
        ttk.Label(r4, textvariable=self.sb_local_info,
                  foreground=MUTED).pack(side="left", padx=(8, 0))
        self.fig4 = Figure(figsize=(10, 6.2), dpi=100)
        self.canvas4 = FigureCanvasTkAgg(self.fig4, master=t2c)
        self.canvas4.get_tk_widget().pack(fill="both", expand=True)
        self.sb_res = None
        self.local_data = None
        self.local_key = None
        # 验证
        t3 = ttk.Frame(nb)
        nb.add(t3, text="验证 / 诊断")
        self.check_txt = tk.Text(t3, wrap="word", font=("Consolas", 10),
                                 background=SURF, foreground=INK1,
                                 relief="flat")
        self.check_txt.pack(fill="both", expand=True, padx=6, pady=6)
        # 说明
        t4 = ttk.Frame(nb)
        nb.add(t4, text="说明")
        help_txt = tk.Text(t4, wrap="word", font=("Microsoft YaHei", 10),
                           background=SURF, foreground=INK1, relief="flat")
        help_txt.pack(fill="both", expand=True, padx=6, pady=6)
        help_txt.insert("1.0", HELP_TEXT)
        help_txt.configure(state="disabled")

    # ============================================================ 线程/进度
    def _post(self, kind, payload=None):
        self.q.put((kind, payload))

    def _poll(self):
        try:
            while True:
                kind, payload = self.q.get_nowait()
                if kind == "prog":
                    frac, msg = payload
                    self.prog_var.set(100.0 * float(frac))
                    self.status_var.set(str(msg))
                elif kind == "loaded":
                    self._on_loaded(payload)
                elif kind == "computed":
                    self._on_computed(payload)
                elif kind == "local":
                    self._on_local_loaded(payload)
                elif kind == "error":
                    self._busy = False
                    self.run_btn.configure(state="normal")
                    self.status_var.set("出错")
                    messagebox.showerror("计算失败", payload)
        except queue.Empty:
            pass
        self.after(100, self._poll)

    def _worker(self, fn):
        if self._busy:
            messagebox.showinfo("忙", "当前任务尚未结束。")
            return
        self._busy = True
        self._cancel = False
        self.prog_var.set(0)
        self.status_var.set("开始…")
        self.run_btn.configure(state="disabled")

        def run():
            try:
                fn()
            except Exception:
                self._post("error", traceback.format_exc())
            finally:
                self._busy = False
        threading.Thread(target=run, daemon=True).start()

    def cancel_jobs(self):
        self._cancel = True
        self.status_var.set("正在取消…")

    # ============================================================ 数据
    def choose_folder(self):
        d = filedialog.askdirectory(initialdir=self.folder_var.get() or ".")
        if d:
            self.folder_var.set(d)
            self.scan_folder()

    def choose_mesh(self):
        p = filedialog.askopenfilename(
            title="选择 .pyfrm", filetypes=[("PyFR mesh", "*.pyfrm")])
        if p:
            self.mesh_var.set(p)

    def scan_folder(self):
        folder = self.folder_var.get().strip()
        if not os.path.isdir(folder):
            messagebox.showwarning("文件夹", "文件夹不存在。")
            return
        self.folder = folder
        self.paths, self.times = dc.scan_solutions(folder)
        if not self.paths:
            self.info_var.set("未找到 .pyfrs")
            return
        t0 = self.times[0]
        t1 = self.times[-1]
        txt = "快照 %d 个" % len(self.paths)
        if t0 is not None and t1 is not None:
            txt += "\nt = %.6f .. %.6f s" % (t0, t1)
            if len(self.times) > 1:
                dts = np.diff([x for x in self.times if x is not None])
                txt += "   Δt≈%.3g s" % float(np.median(dts))
        self.info_var.set(txt)
        if not self.mesh_var.get().strip():
            m = dc.find_mesh_for(self.paths[0])
            if m:
                self.mesh_var.set(m)
        self._say("已扫描 %d 个快照；下一步『读取流场』。" % len(self.paths))

    def _load_params(self):
        z = float(self.z_var.get()) * 1e-3
        h = float(self.h_var.get()) * 1e-3
        nx = int(float(self.nx_var.get()))
        ny = int(float(self.ny_var.get()))
        bounds = (float(self.x0_var.get()) * 1e-3,
                  float(self.x1_var.get()) * 1e-3,
                  float(self.y0_var.get()) * 1e-3,
                  float(self.y1_var.get()) * 1e-3)
        cav = (float(self.cx0_var.get()) * 1e-3,
               float(self.cx1_var.get()) * 1e-3,
               float(self.cy0_var.get()) * 1e-3,
               float(self.cy1_var.get()) * 1e-3,
               0.0, 0.06)
        return dict(z=z, h=h, nx=nx, ny=ny, bounds=bounds,
                    method=self.method_var.get(), mask_cavity=bool(
                        self.mask_var.get()), cav=cav)

    def _load_key(self, p):
        return (tuple(self.paths), p["z"], p["h"], p["nx"], p["ny"],
                p["bounds"], p["method"], p["mask_cavity"], p["cav"])

    def load_flow(self):
        if not self.paths:
            self.scan_folder()
        if not self.paths:
            return
        mesh_path = self.mesh_var.get().strip()
        if not mesh_path or not os.path.isfile(mesh_path):
            mesh_path = dc.find_mesh_for(self.paths[0]) or ""
            self.mesh_var.set(mesh_path)
        if not mesh_path:
            messagebox.showwarning("网格", "找不到 .pyfrm，请手动选择。")
            return
        p = self._load_params()
        key = self._load_key(p)

        def job():
            self._post("prog", (0.01, "读取网格…"))
            mesh = dc.PyFRMesh(mesh_path)
            data = dc.load_series(
                self.paths, mesh, z=p["z"], h=p["h"], bounds=p["bounds"],
                nx=p["nx"], ny=p["ny"], method=p["method"],
                mask_cavity=p["mask_cavity"], cav=p["cav"],
                prog=lambda f, m: self._post("prog", (0.02 + 0.95 * f, m)),
                cancel=lambda: self._cancel)
            data["_key"] = key
            data["_mesh"] = mesh_path
            self._post("loaded", data)

        self._worker(job)

    def _on_loaded(self, data):
        self.data = data
        self._data_key = data.get("_key")
        self.res = None
        n = len(data["times"])
        self.idx_sp.configure(from_=1, to=max(1, n))
        self.idx_var.set(1)
        self._say("流场已读取：%d×%d，%d 快照。可运行分解。"
                  % (data["nx"], data["ny"], n))
        self.status_var.set("流场就绪")
        self.run_btn.configure(state="normal")
        self._clear_map("流场已读取，等待分解")

    def _ensure_data(self):
        if self.data is None:
            self.load_flow()
            return False
        p = self._load_params()
        if self._data_key is not None and self._load_key(p) != self._data_key:
            messagebox.showinfo("参数已改",
                                "切面/网格参数变了，请先重新『读取流场』。")
            return False
        return True

    # ============================================================ 分解
    def _mode_changed(self):
        freq = self.mode_var.get() == "freq"
        self.stat_cb.configure(values=("abs", "phase", "real") if freq
                               else ("inst", "rms", "mean"))
        self.stat_var.set("abs" if freq else "rms")
        self._stat_changed()

    def _stat_changed(self):
        freq = self.mode_var.get() == "freq"
        phase = (self.stat_var.get() == "phase")
        vals = FIELDS_SCALAR if phase else FIELDS_ALL
        key = self.field_var.get()
        if key not in vals:
            for cand in ("pA", "Amag", "Bmag"):
                if cand in vals:
                    key = cand
                    break
            else:
                key = vals[0]
            self.field_var.set(key)
        labels = [("%s  %s" % (k, dc.FIELD_DEFS[k][0])) for k in vals]
        self._field_keys = vals
        self.field_cb.configure(values=labels)
        self.field_cb.set("%s  %s" % (key, dc.FIELD_DEFS[key][0]))

    def compute(self):
        if not self._ensure_data():
            return
        freq = self.mode_var.get() == "freq"
        try:
            f0 = float(self.f0_var.get()) if freq else 0.0
            c0 = float(self.c0_var.get())
            smooth = float(self.smooth_var.get())
        except ValueError:
            messagebox.showwarning("参数", "f0 / c0 / 平滑 必须是数字。")
            return
        bmap = {"开口 psi'=0（压力节点）": "psi0",
                "顶边 psi'=0 + 侧边零通量": "psi0wall",
                "开口 psi'=0（四边压力节点）": "psi0all",
                "开口 Neumann（B'n=0，论文远场）": "open",
                "全 Neumann（封闭）": "closed"}
        smap = {"连续性 ∂ρ'/∂t（论文）": "density",
                "动量散度 -∇·m'（离散自洽）": "divm"}
        tmap = {"等熵近似（空腔推荐）": "isentropic",
                "Doak 原版（p' 驱动，高马赫）": "doak"}
        boundary = bmap.get(self.boundary_var.get(), "open")
        source = smap.get(self.source_var.get(), "density")
        thermal = tmap.get(self.thermal_var.get(), "isentropic")
        data = self.data

        def job():
            if freq:
                res = dc.decompose_freq(
                    data, f0=f0, c0=c0, boundary=boundary, source=source,
                    thermal=thermal, smooth=smooth,
                    prog=lambda f, m: self._post("prog", (f, m)))
            else:
                res = dc.decompose(
                    data, c0=c0, boundary=boundary, source=source,
                    thermal=thermal, smooth=smooth,
                    prog=lambda f, m: self._post("prog", (f, m)),
                    cancel=lambda: self._cancel)
            self._post("computed", res)

        self._worker(job)

    def _on_computed(self, res):
        self.res = res
        self.run_btn.configure(state="normal")
        self._mode_changed()
        self._update_check()
        self.draw()
        self.draw_diag()
        self.draw_src()
        self._say("分解完成。")
        self.status_var.set("分解完成")

    def auto_f0(self):
        folder = self.folder_var.get().strip()
        p = os.path.join(folder, "probe3d.csv")
        if not os.path.isfile(p):
            messagebox.showinfo("probe3d.csv", "该文件夹没有 probe3d.csv。")
            return
        try:
            d = np.genfromtxt(p, delimiter=",", names=True)
            names = d.dtype.names or ()
            if "p" not in names or "t" not in names:
                raise ValueError("需要 t 和 p 列")
            xyz = np.column_stack([d["x"], d["y"], d["z"]])
            # 选腔内方差最大的探针
            keys, inv = np.unique(np.round(xyz, 6), axis=0,
                                  return_inverse=True)
            best, bestv = 0, -1.0
            for k in range(len(keys)):
                m = inv == k
                v = float(np.var(d["p"][m]))
                if v > bestv:
                    best, bestv = k, v
            m = inv == best
            t = d["t"][m]
            pp = d["p"][m] - np.mean(d["p"][m])
            fs = 1.0 / float(np.median(np.diff(t)))
            n = len(pp)
            w = np.hanning(n)
            F = np.fft.rfft(pp * w)
            f = np.fft.rfftfreq(n, d=1.0 / fs)
            P = np.abs(F) ** 2
            ok = (f >= 50) & (f <= min(3000, fs / 2.2))
            if not ok.any():
                raise ValueError("频率范围为空")
            fpk = float(f[ok][np.argmax(P[ok])])
            self.f0_var.set("%.1f" % fpk)
            self._say("probe 谱峰 f0 = %.1f Hz（fs=%.0f Hz）" % (fpk, fs))
        except Exception as e:
            messagebox.showerror("估计 f0", str(e))

    # ============================================================ 显示
    def _clear_map(self, msg=""):
        self.ax.clear()
        self.ax.set_axis_off()
        try:
            self.cax.clear()
        except Exception:
            pass
        self.ax.text(0.5, 0.5, msg, ha="center", va="center",
                     transform=self.ax.transAxes, color=MUTED)
        self.canvas.draw_idle()

    def _field_key(self):
        s = self.field_cb.get()
        if "  " in s:
            s = s.split("  ")[0]
        if s in dc.FIELD_DEFS:
            return s
        return self.field_var.get()

    def _clim(self, Z, kind):
        if not self.auto_clim.get():
            try:
                return float(self.cmin_var.get()), float(self.cmax_var.get())
            except Exception:
                pass
        v = np.nanpercentile(np.abs(Z), 99) if np.isfinite(Z).any() else 1.0
        if not np.isfinite(v) or v <= 0:
            v = 1.0
        if kind == "signed":
            return -v, v
        if kind == "phase":
            return -np.pi, np.pi
        return 0.0, v

    def draw(self):
        if self.res is None:
            self._clear_map("尚无结果")
            return
        res = self.res
        key = self._field_key()
        stat = self.stat_var.get()
        if res.get("mode") != "freq" and stat == "inst":
            idx = max(0, min(int(self.idx_var.get()) - 1,
                             len(res["times"]) - 1))
        else:
            idx = 0
        try:
            scale = 1.0 if stat == "phase" else 1e3
            Z = dc.field_array(res, key, stat=stat, index=idx) * scale
        except Exception:
            self._clear_map("该场不可用")
            return
        gu = res["gu"] * 1e3
        gv = res["gv"] * 1e3
        kind = dc.FIELD_DEFS.get(key, ("", "signed"))[1]
        if stat in ("abs", "rms"):
            kind = "abs"          # 幅值/RMS 非负
        elif stat == "phase":
            kind = "phase"
        cmin, cmax = self._clim(Z, kind)
        self.ax.clear()
        if kind == "phase":
            cmap = CMAP_PHASE
            vmin, vmax = -np.pi, np.pi
            cmin, cmax = -np.pi, np.pi
        elif kind == "signed":
            cmap = CMAP_SIGNED
            vmin, vmax = cmin, cmax
        else:
            cmap = CMAP_ABS
            vmin, vmax = cmin, cmax
        im = self.ax.imshow(Z, origin="lower", extent=[gu[0], gu[-1],
                                                       gv[0], gv[-1]],
                            cmap=cmap, vmin=vmin, vmax=vmax,
                            aspect="equal", interpolation="nearest")
        self.cax.clear()
        self._cb = self.fig.colorbar(im, cax=self.cax)
        # 腔体轮廓
        cav_x = (0.0, 80.0, 80.0, 0.0, 0.0)
        cav_y = (0.0, 0.0, -120.0, -120.0, 0.0)
        self.ax.plot(cav_x, cav_y, color="w", lw=0.8, alpha=0.7)
        self.ax.set_xlabel("x (mm)")
        self.ax.set_ylabel("y (mm)")
        ttl = dc.FIELD_DEFS.get(key, (key, ""))[0]
        st = {"abs": "幅值", "phase": "相位", "real": "实部/周期平均",
              "inst": "瞬时 t=%.6f s"
              % (res["times"][idx] if res.get("times") is not None else 0),
              "rms": "RMS", "mean": "时间平均"}.get(stat, stat)
        self.ax.set_title("%s   [%s]" % (ttl, st))
        # 固定布局：不要 tight_layout，否则 colorbar/长标题会反复改
        # 主 axes 位置，重绘时图像越缩越小。
        self.fig.subplots_adjust(left=0.10, right=0.86, bottom=0.10,
                                 top=0.92)
        self.canvas.draw_idle()
        vmax = np.nanmax(np.abs(Z))
        vmean = np.nanmean(np.abs(Z))
        self.map_info.set("max %.4g   mean %.4g   %s" % (vmax, vmean,
                                                         self._params_line()))
        if self.res.get("mode") != "freq":
            self.idx_sp.configure(state="normal")
        else:
            self.idx_sp.configure(state="disabled")

    def _params_line(self):
        if self.res is None:
            return ""
        d = self.res.get("diag", {})
        s = "N=%s" % d.get("N")
        if self.res.get("mode") == "freq":
            s += "  f0=%.1f Hz" % self.res.get("f0", 0)
        s += "  %s" % ("等熵" if self.res.get("thermal") == "isentropic"
                       else "Doak")
        return s

    def draw_diag(self):
        if self.res is None:
            return
        res = self.res
        self.fig2.clear()
        ax1 = self.fig2.add_subplot(1, 2, 1)
        ax2 = self.fig2.add_subplot(1, 2, 2)
        gu = res["gu"] * 1e3
        gv = res["gv"] * 1e3
        try:
            pos = float(self.prof_pos_var.get())
        except ValueError:
            pos = 40.0
        vertical = self.prof_axis_var.get().startswith("竖线")
        stat = "abs" if res.get("mode") == "freq" else "rms"
        curves = [("mmag", "|m'|", "#0b0b0b"), ("Bmag", "|B'|", "#2a78d6"),
                  ("Amag", "|A|", "#eb6834"), ("Tmag", "|T|", "#2ca02c")]
        if vertical:
            i = int(np.argmin(np.abs(gu - pos)))
            x = gv
            for k, lab, c in curves:
                Z = dc.field_array(res, k, stat=stat)
                ax1.plot(Z[:, i] * 1e3, x, color=c, lw=1.4, label=lab)
            ax1.set_xlabel("动量密度模 ×10³")
            ax1.set_ylabel("y (mm)")
            ax1.set_title("x = %.1f mm" % gu[i])
        else:
            j = int(np.argmin(np.abs(gv - pos)))
            x = gu
            for k, lab, c in curves:
                Z = dc.field_array(res, k, stat=stat)
                ax1.plot(x, Z[j, :] * 1e3, color=c, lw=1.4, label=lab)
            ax1.set_xlabel("x (mm)")
            ax1.set_ylabel("动量密度模 ×10³")
            ax1.set_title("y = %.1f mm" % gv[j])
        ax1.legend(fontsize=8)
        ax1.grid(alpha=0.25)

        d = res.get("diag", {})
        vals = [d.get("frac_B", 0), d.get("frac_A", 0), d.get("frac_T", 0)]
        ax2.bar(["B' 涡", "A 声", "T 热"], vals,
                color=["#2a78d6", "#eb6834", "#2ca02c"])
        ax2.set_ylabel("能量占比（B+A+T 归一）")
        ax2.set_title("模态能量占比")
        for i, v in enumerate(vals):
            ax2.text(i, v, "%.4g" % v, ha="center", va="bottom", fontsize=8)
        ax2.grid(axis="y", alpha=0.25)
        self.fig2.tight_layout()
        self.canvas2.draw_idle()

    # ============================================================ 源项
    def draw_src(self):
        if self.res is None:
            return
        res = self.res
        d = (res.get("diag") or {}).get("tfe", {})
        self.fig3.clear()
        ax1 = self.fig3.add_subplot(1, 2, 1)
        ax2 = self.fig3.add_subplot(1, 2, 2)
        names = ["srcB", "srcA", "srcT", "srcS", "srcTot"]
        labs = ["-B'·α'", "-A·α'", "-T·α'", "熵耗散", "总和"]
        vals = [float(d.get(k, 0.0)) for k in names]
        ax1.bar(labs, vals, color=["#2a78d6", "#eb6834", "#2ca02c",
                                   "#9467bd", "#0b0b0b"])
        ax1.axhline(0, color=MUTED, lw=0.6)
        ax1.set_ylabel("体积积分 (W/m)")
        ax1.set_title("TFE 源项积分")
        for i, v in enumerate(vals):
            ax1.text(i, v, "%.3g" % v, ha="center",
                     va="bottom" if v >= 0 else "top", fontsize=8)
        ax1.grid(axis="y", alpha=0.25)
        ax1.tick_params(axis="x", labelsize=8)

        key = self.src_field_var.get()
        if res.get("mode") != "freq" and key in res.get("inst", {}):
            A = res["inst"][key]
            m = res["mask"]
            vals_t = np.nansum(A[:, m], axis=1) * res["dx"] * res["dy"]
            ax2.plot(res["times"], vals_t, color="#0b0b0b", lw=1.4)
            ax2.axhline(0, color=MUTED, lw=0.6)
            ax2.set_xlabel("t (s)")
            ax2.set_ylabel("∫ %s dA (W/m)" % key)
            ax2.set_title("源项体积积分时程")
            ax2.grid(alpha=0.25)
        else:
            ax2.axis("off")
            txt = ("单频：源项已取周期平均 0.5 Re(a b*)\n"
                   "通量散度也为周期平均。\n\n"
                   "H 闭合误差 / |H'| = %.3g\n"
                   "源项积分：\n  涡 %.3g\n  声 %.3g\n  热 %.3g\n"
                   "  熵 %.3g\n  总和 %.3g"
                   % (d.get("H_closure", float("nan")),
                      d.get("srcB", 0), d.get("srcA", 0),
                      d.get("srcT", 0), d.get("srcS", 0),
                      d.get("srcTot", 0)))
            ax2.text(0.02, 0.98, txt, va="top", ha="left",
                     transform=ax2.transAxes, fontsize=9)
        self.fig3.tight_layout()
        self.canvas3.draw_idle()

    def save_src_csv(self):
        if self.res is None:
            return
        p = self._askpath(".csv", [("CSV", "*.csv")])
        if not p:
            return
        res = self.res
        d = (res.get("diag") or {}).get("tfe", {})
        with open(p, "w", encoding="utf-8-sig") as f:
            if res.get("mode") == "freq":
                f.write("term,integral_W_per_m\n")
                for k in ("srcB", "srcA", "srcT", "srcS", "srcTot",
                          "divFluxB", "divFluxA", "divFluxT"):
                    f.write("%s,%.9g\n" % (k, d.get(k, 0.0)))
            else:
                key = self.src_field_var.get()
                A = res["inst"][key]
                m = res["mask"]
                vals = np.nansum(A[:, m], axis=1) * res["dx"] * res["dy"]
                f.write("t_s,%s_integral_W_per_m\n" % key)
                for t, v in zip(res["times"], vals):
                    f.write("%.9g,%.9g\n" % (t, v))
        self._say("已写 %s" % p)

    # ============================================================ 分离泡/相位
    def _sb_roi_mm(self):
        return (float(self.sb_x0.get()), float(self.sb_x1.get()),
                float(self.sb_y0.get()), float(self.sb_y1.get()))

    def _sb_local_key(self, roi, lnx, lny):
        p = self._load_params()
        return (tuple(self.paths), p["z"], p["h"], int(lnx), int(lny),
                p["method"], p["mask_cavity"], p["cav"],
                tuple(float(v) for v in roi))

    def load_local_sb(self):
        if not self.paths:
            messagebox.showinfo("局部加密", "请先扫描快照。")
            return
        mesh_path = self.mesh_var.get().strip()
        if not mesh_path or not os.path.isfile(mesh_path):
            mesh_path = dc.find_mesh_for(self.paths[0]) or ""
            self.mesh_var.set(mesh_path)
        if not mesh_path:
            messagebox.showwarning("局部加密", "找不到 .pyfrm。")
            return
        try:
            roi = self._sb_roi_mm()
            lnx = int(float(self.sb_lnx.get()))
            lny = int(float(self.sb_lny.get()))
            if lnx < 20 or lny < 20:
                raise ValueError("局部 nx/ny 至少 20。")
        except ValueError as e:
            messagebox.showwarning("局部加密", str(e))
            return
        p = self._load_params()
        rkey = self._sb_local_key(roi, lnx, lny)
        if self.local_data is not None and self.local_key == rkey:
            self._say("局部网格已就绪。")
            return
        bounds = tuple(v * 1e-3 for v in roi)

        def job():
            self._post("prog", (0.01, "局部加密：读取网格…"))
            mesh = dc.PyFRMesh(mesh_path)
            data = dc.load_series(
                self.paths, mesh, z=p["z"], h=p["h"], bounds=bounds,
                nx=lnx, ny=lny, method=p["method"],
                mask_cavity=p["mask_cavity"], cav=p["cav"],
                keep=("u",),
                prog=lambda f, m: self._post("prog", (0.02 + 0.95 * f, m)),
                cancel=lambda: self._cancel)
            data["_local_key"] = rkey
            self._post("local", data)

        self._worker(job)

    def _on_local_loaded(self, data):
        self.local_data = data
        self.local_key = data.get("_local_key")
        dx = data["dx"] * 1e3
        dy = data["dy"] * 1e3
        self.sb_local_info.set("局部：%d×%d，dx=%.3g，dy=%.3g mm"
                               % (data["nx"], data["ny"], dx, dy))
        self.sb_local_var.set(True)
        self.run_btn.configure(state="normal")
        self._say("分离泡局部网格就绪：dx=%.3g mm，dy=%.3g mm"
                  % (dx, dy))
        if self.res is not None:
            self.draw_sb()
        else:
            self._clear_sb("局部网格就绪；请先运行分解以取 p_A/dm_A 参考")

    def _clear_sb(self, msg):
        self.fig4.clear()
        ax = self.fig4.add_subplot(111)
        ax.set_axis_off()
        ax.text(0.5, 0.5, msg, ha="center", va="center",
                transform=ax.transAxes, color=MUTED)
        self.canvas4.draw_idle()

    def draw_sb(self):
        if self.data is None:
            messagebox.showinfo("分离泡", "请先读取流场。")
            return
        try:
            roi = (float(self.sb_x0.get()), float(self.sb_x1.get()),
                   float(self.sb_y0.get()), float(self.sb_y1.get()))
            uth = float(self.sb_uth.get())
            sm = float(self.sb_smooth.get())
            cmap = {"最大连通域": "largest", "含种子点": "seed",
                    "全部反向流": "all"}
            comp = cmap.get(self.sb_comp.get(), "largest")
            seed = (float(self.sb_seedx.get()), float(self.sb_seedy.get()))
            lnx = int(float(self.sb_lnx.get()))
            lny = int(float(self.sb_lny.get()))
            use_local = (self.sb_local_var.get() and
                         self.local_data is not None and
                         self.local_key == self._sb_local_key(roi, lnx, lny))
            data_sb = self.local_data if use_local else self.data
            sb = dc.separation_bubble_area(
                data_sb, roi, uth=uth, smooth=sm, component=comp,
                seed_mm=seed)
            if use_local:
                self._say("A_SB 使用局部网格 dx=%.3g mm，dy=%.3g mm"
                          % (data_sb["dx"] * 1e3, data_sb["dy"] * 1e3))
            elif self.sb_local_var.get() and self.local_data is not None:
                self._say("局部网格与当前 ROI/参数不匹配，本次用全局网格；"
                          "请重新『读取局部』。")
            kind = self.sb_ref.get()
            if kind == "腔底总压 p":
                ref, times, rlab, runit = dc.bottom_pressure_series(
                    self.data, None,
                    (float(self.sb_bx0.get()), float(self.sb_bx1.get()),
                     float(self.sb_by0.get()), float(self.sb_by1.get())),
                    kind="p")
            elif kind == "腔底 p_A（MPT）":
                if self.res is None:
                    raise ValueError("p_A 需要先运行分解。")
                ref, times, rlab, runit = dc.bottom_pressure_series(
                    self.data, self.res,
                    (float(self.sb_bx0.get()), float(self.sb_bx1.get()),
                     float(self.sb_by0.get()), float(self.sb_by1.get())),
                    kind="pA")
            else:
                if self.res is None:
                    raise ValueError("dm_A/dt 需要先运行分解。")
                f0 = (float(self.res.get("f0", 0.0))
                      if self.res.get("mode") == "freq"
                      else float(self.f0_var.get()))
                ref, times, rlab, runit = dc.mouth_mass_flow_derivative(
                    self.data, self.res, f0,
                    (float(self.sb_mx0.get()), float(self.sb_mx1.get())),
                    0.0)
            f0 = (float(self.res.get("f0", 0.0))
                  if self.res is not None and self.res.get("mode") == "freq"
                  else float(self.f0_var.get()))
            ana = dc.tone_phase_analysis(times, sb["area"], ref, f0)
            src_ana = {}
            if self.res is not None and self.res.get("mode") != "freq":
                for k in ("srcB", "srcA"):
                    try:
                        ss = dc.roi_mean_series(self.data, self.res, k, roi)
                        src_ana[k] = dc.tone_phase_analysis(
                            times, sb["area"], ss, f0)
                    except Exception:
                        pass
            self.sb_res = dict(sb=sb, ref=ref, times=times, ana=ana,
                               src_ana=src_ana, ref_label=rlab,
                               ref_unit=runit, f0=f0, roi=roi)
        except Exception:
            tb = traceback.format_exc()
            self._last_error = tb
            try:
                print(tb)
            except Exception:
                pass
            messagebox.showerror("分离泡/相位", tb)
            return

        self.fig4.clear()
        ax1 = self.fig4.add_subplot(1, 3, 1)
        ax2 = self.fig4.add_subplot(1, 3, 2)
        ax3 = self.fig4.add_subplot(1, 3, 3)
        t = times
        a = sb["area"]
        b = ref
        sa = np.std(a) if np.std(a) > 0 else (np.max(np.abs(a)) or 1.0)
        sbb = np.std(b) if np.std(b) > 0 else (np.max(np.abs(b)) or 1.0)
        ax1.plot(t, a / sa, color="#eb6834", lw=1.2,
                 label="A_SB / std")
        ax1.plot(t, b / sbb, color="#2a78d6", lw=1.0,
                 label="%s / std" % rlab)
        ax1.set_xlabel("t (s)")
        ax1.set_ylabel("归一化")
        ax1.set_title("时程（f0=%.1f Hz）" % f0)
        ax1.legend(fontsize=8)
        ax1.grid(alpha=0.25)

        ax2.plot(ana["phase_deg"], ana["a_phase"], color="#eb6834",
                 lw=1.5, label="A_SB")
        ax2.plot(ana["phase_deg"], ana["b_phase"], color="#2a78d6",
                 lw=1.5, label=rlab)
        ax2.set_xlabel("相位 (deg)")
        ax2.set_ylabel("归一化")
        ax2.set_title("相位平均")
        ax2.legend(fontsize=8)
        ax2.grid(alpha=0.25)
        ax2.set_xlim(0, 360)

        ax3.scatter(a / sa, b / sbb, s=8, color="#52514e", alpha=0.5)
        ax3.axhline(0, color=MUTED, lw=0.5)
        ax3.axvline(0, color=MUTED, lw=0.5)
        ax3.set_xlabel("A_SB / std")
        ax3.set_ylabel("%s / std" % rlab)
        dphi = np.degrees(ana["dphi"])
        dphi = (dphi + 180.0) % 360.0 - 180.0
        txt = ("A_SB 幅值 %.4g m²\n%s 幅值 %.4g %s\n"
               "相位差 %.1f°\n带通相关 %.3f\n相干 γ² %.3f\n带宽 ±%.1f Hz"
               % (ana["ampA"], rlab, ana["ampB"], runit, dphi,
                  ana["corr"], ana["coh"], ana["bw"]))
        for k in ("srcB", "srcA"):
            a2 = (self.sb_res or {}).get("src_ana", {}).get(k)
            if a2 is not None:
                dp = np.degrees(a2["dphi"])
                dp = (dp + 180.0) % 360.0 - 180.0
                txt += "\n%s vs A_SB: Δ%.1f°, r %.2f" % (k, dp, a2["corr"])
        if self.res is not None and self.res.get("mode") == "freq":
            txt += "\n(频域源项为周期平均，无时域相位)"
        ax3.text(0.03, 0.97, txt, transform=ax3.transAxes, va="top",
                 fontsize=8)
        ax3.set_title("相位关系")
        ax3.grid(alpha=0.25)
        self.fig4.tight_layout()
        self.canvas4.draw_idle()
        self._say("分离泡：A_SB 幅值 %.4g m²，相位差 %.1f°，相关 %.2f"
                  % (ana["ampA"], dphi, ana["corr"]))

    def save_sb_csv(self):
        if self.sb_res is None:
            return
        p = self._askpath(".csv", [("CSV", "*.csv")])
        if not p:
            return
        d = self.sb_res
        ana = d["ana"]
        with open(p, "w", encoding="utf-8-sig") as f:
            f.write("# f0_Hz=%.6g dphi_deg=%.6g corr=%.6g coh=%.6g "
                    "ampA_m2=%.6g ampB=%s\n"
                    % (d["f0"], np.degrees(ana["dphi"]), ana["corr"],
                       ana["coh"], ana["ampA"], ana["ampB"]))
            f.write("t_s,A_SB_m2,%s\n" % d["ref_label"])
            for t, a, b in zip(d["times"], d["sb"]["area"], d["ref"]):
                f.write("%.9g,%.9g,%.9g\n" % (t, a, b))
        self._say("已写 %s" % p)

    # ============================================================ 验证
    def _update_check(self):
        res = self.res
        if res is None:
            return
        d = res["diag"]
        lines = []
        lines.append("方法：%s" % ("频域单频" if res.get("mode") == "freq"
                                   else "时域逐快照"))
        if res.get("mode") == "freq":
            lines.append("f0 = %.3f Hz，N = %d，T = %.4g s，df ≈ %.2f Hz，"
                         "f0*T ≈ %.2f 周期"
                         % (res["f0"], d["N"], d.get("span", float("nan")),
                            d.get("df", float("nan")),
                            d.get("cycles", float("nan"))))
            if np.isfinite(d.get("cycles", np.nan)) and d["cycles"] < 5:
                lines.append("⚠ 记录长度不足 5 个周期：单频 DFT 的幅值/"
                             "相位不可靠，请增加快照或改用更长时间序列。")
        else:
            lines.append("N = %d，Δt ≈ %.4g s" % (d["N"], d.get("dt_med")))
        lines.append("c0 = %.1f m/s，边界 = %s，源项 = %s，声/热 = %s"
                     % (d.get("c0", 0), d.get("boundary"),
                        d.get("source"), d.get("thermal")))
        lines.append("")
        lines.append("重构 |B+A+T-m| / |m| : %.2e   （应为机器零）"
                     % d.get("recon_rel_err", float("nan")))
        lines.append("离散散度 |div B|·h / |B| : %.3g   （含插值/模板误差）"
                     % d.get("divB_rel", float("nan")))
        if "continuity_rel" in d:
            lines.append("连续方程残差 / |∂ρ'/∂t| : %.3g   （低马赫大项相消，"
                         "数值上通常很大）" % d["continuity_rel"])
        lines.append("")
        lines.append("能量：B %.4g   A %.4g   T %.4g   m %.4g"
                     % (d.get("energy_B", 0), d.get("energy_A", 0),
                        d.get("energy_T", 0), d.get("energy_M", 0)))
        lines.append("占比：B %.4g   A %.4g   T %.4g"
                     % (d.get("frac_B", 0), d.get("frac_A", 0),
                        d.get("frac_T", 0)))
        tf = d.get("tfe") or {}
        lines.append("")
        lines.append("TFE 源项（体积积分，W/m）：")
        lines.append("  涡 -B'·α' %.3g   声 -A·α' %.3g   热 -T·α' %.3g"
                     % (tf.get("srcB", 0), tf.get("srcA", 0),
                        tf.get("srcT", 0)))
        lines.append("  熵耗散 +(ρT)'∂S'/∂t %.3g   总和 %.3g"
                     % (tf.get("srcS", 0), tf.get("srcTot", 0)))
        lines.append("  通量散度：B %.3g   A %.3g   T %.3g"
                     % (tf.get("divFluxB", 0), tf.get("divFluxA", 0),
                        tf.get("divFluxT", 0)))
        if "balance_rel" in tf:
            lines.append("  TFE 收支残差 / |源项| = %.3g（2D、忽略粘性、"
                         "H 一阶拆分）" % tf["balance_rel"])
        lines.append("  H'_A+H'_T+H'_B 与 H' 的闭合误差 = %.3g"
                     % tf.get("H_closure", float("nan")))
        lines.append("")
        # 警示
        try:
            if res.get("mode") == "freq":
                am = float(np.nanmax(dc.field_array(res, "Amag")))
                tm = float(np.nanmax(dc.field_array(res, "Tmag")))
                um = float(np.nanmax(dc.field_array(res, "Umag")))
            else:
                am = float(np.nanmax(dc.field_array(res, "Amag", "rms")))
                tm = float(np.nanmax(dc.field_array(res, "Tmag", "rms")))
                um = float(np.nanmax(dc.field_array(res, "Umag", "rms")))
            if res.get("thermal") == "doak" and um > 0 and \
                    max(am, tm) > 3.0 * um:
                lines.append("⚠ Doak 声/热拆分出现强相消：max(|A|,|T|) = "
                             "%.3g，而 |A+T| 只有 %.3g。" % (max(am, tm), um))
                lines.append("  说明 p' 不是等熵声压（低马赫空腔常见），"
                             "A、T 单独看没有意义；")
                lines.append("  请改用『等熵近似』，或只在近声场解读。")
        except Exception:
            pass
        lines.append("")
        lines.append("读法建议：")
        lines.append("· 等熵近似下 A = -∇ψ'（总无旋/声学动量），T=0；")
        lines.append("· Doak 原版下 A 由 p' 驱动、T = ψ-ψ_A；高马赫射流"
                     "有效，低马赫空腔会大项相消；")
        lines.append("· B' 集中在剪切层/涡结构；A 在腔口与腔内驻波结构。")
        self.check_txt.configure(state="normal")
        self.check_txt.delete("1.0", "end")
        self.check_txt.insert("1.0", "\n".join(lines))
        self.check_txt.configure(state="disabled")

    # ============================================================ 导出
    def _out_name(self, ext):
        base = "doak3m"
        if self.res is not None:
            if self.res.get("mode") == "freq":
                base += "_f%.1f" % self.res.get("f0", 0)
            else:
                base += "_time"
            base += "_%s" % self.res.get("thermal", "doak")
        return base + ext

    def _askpath(self, ext, types):
        return filedialog.asksaveasfilename(
            defaultextension=ext, filetypes=types,
            initialfile=self._out_name(ext))

    def save_png(self):
        p = self._askpath(".png", [("PNG", "*.png")])
        if p:
            self.fig.savefig(p, dpi=160)

    def save_csv(self):
        if self.res is None:
            return
        p = self._askpath(".csv", [("CSV", "*.csv")])
        if not p:
            return
        key = self._field_key()
        stat = self.stat_var.get()
        idx = max(0, int(self.idx_var.get()) - 1) if stat == "inst" else 0
        dc.write_csv(p, self.res, key, stat=stat, index=idx)
        self._say("已写 %s" % p)

    def save_vtu(self):
        if self.res is None:
            return
        p = self._askpath(".vtu", [("VTU", "*.vtu")])
        if not p:
            return
        stat = self.stat_var.get()
        idx = max(0, int(self.idx_var.get()) - 1) if stat == "inst" else 0
        dc.write_vtu(p, self.res, stat=stat, index=idx)
        self._say("已写 %s" % p)

    def save_npz(self):
        if self.res is None:
            return
        p = self._askpath(".npz", [("NPZ", "*.npz")])
        if not p:
            return
        res = self.res
        out = dict(gu=res["gu"], gv=res["gv"], mask=res["mask"],
                   dx=res["dx"], dy=res["dy"], diag=str(res["diag"]))
        if res.get("mode") == "freq":
            out["f0"] = res["f0"]
            for k, v in res["hat"].items():
                out["hat_" + k] = v
        else:
            out["times"] = res["times"]
            for k, v in res["inst"].items():
                out["inst_" + k] = v
            for k, v in res["rms"].items():
                out["rms_" + k] = v
            for k, v in res["mean"].items():
                out["mean_" + k] = v
        np.savez_compressed(p, **out)
        self._say("已写 %s" % p)

    def save_profile(self):
        if self.res is None:
            return
        p = self._askpath(".csv", [("CSV", "*.csv")])
        if not p:
            return
        res = self.res
        try:
            pos = float(self.prof_pos_var.get())
        except ValueError:
            return
        gu = res["gu"] * 1e3
        gv = res["gv"] * 1e3
        stat = "abs" if res.get("mode") == "freq" else "rms"
        vertical = self.prof_axis_var.get().startswith("竖线")
        keys = ["mmag", "Bmag", "Amag", "Tmag"]
        with open(p, "w", encoding="utf-8-sig") as f:
            if vertical:
                i = int(np.argmin(np.abs(gu - pos)))
                f.write("y_mm," + ",".join(keys) + "\n")
                cols = [dc.field_array(res, k, stat=stat)[:, i] * 1e3
                        for k in keys]
                for j, y in enumerate(gv):
                    f.write("%.6g," % y + ",".join("%.9g" % c[j]
                                                   for c in cols) + "\n")
            else:
                j = int(np.argmin(np.abs(gv - pos)))
                f.write("x_mm," + ",".join(keys) + "\n")
                cols = [dc.field_array(res, k, stat=stat)[j, :] * 1e3
                        for k in keys]
                for i, x in enumerate(gu):
                    f.write("%.6g," % x + ",".join("%.9g" % c[i]
                                                   for c in cols) + "\n")
        self._say("已写 %s" % p)

    # ============================================================ 状态
    def _say(self, txt, clear=False):
        self.status_var.set(txt)

    def destroy(self):
        try:
            super().destroy()
        except Exception:
            pass


HELP_TEXT = """Doak 动量势三模态（Helmholtz）分解

1. 方法
   Doak 把动量密度分解为
       ρu = B̄ + B' − ∇ψ'
   B̄、B' 无散（涡/水动力），ψ' 为无旋标量势。
   连续性给出
       ∇²ψ' = ∂ρ'/∂t
   声/热拆分（Doak 原版）：
       ∇²ψ'_A = (1/c²) ∂p'/∂t,   ψ'_T = ψ' − ψ'_A
   于是
       B' = (ρu)' + ∇ψ'        涡模态
       −∇ψ'_A                  声模态
       −∇ψ'_T                  热/熵模态

2. 两种运行方式
   · 频域单频：对全部快照做 f0 的 Hann 窗 DFT，解一次复 Poisson。
     对空腔共振最稳，推荐。
   · 时域逐快照：每个快照用 ∂ρ'/∂t 解 Poisson。论文射流
     （M=1.3）的做法；低马赫空腔里 ∂ρ'/∂t 是大项相消的小量，
     插值噪声会被放大，只宜作对照。

3. 为什么低马赫空腔推荐“等熵近似”
   空腔 M≈0.04，p' 主要来自剪切层水动力压力，而不是等熵声压。
   Doak 原版用 p' 驱动 ψ'_A，会得到巨大的 ψ'_A 与 ψ'_T 相消
   （|A|、|T| 远大于 |A+T|），单独看没有物理意义。
   等熵近似取 ψ'_A = ψ'、ψ'_T = 0，即把总无旋模态当作声学模态，
   对应 p_A = iωψ'（与已有线性 MPT 一致），在低马赫下更稳健。
   若研究高马赫射流/强熵梯度，再切回 Doak 原版。

4. 边界条件
   · 固体壁面：Neumann ∂ψ/∂n=0（不可穿透）。
   · 外边界（截断域）：
       psi0wall: 顶边 ψ'=0（口部压力节点），侧边零通量。
                 **截断域空腔推荐**：不会在侧边/底板角点注入
                 人工法向通量，也不会出现右边界假亮斑。
       psi0all : 四条外边 ψ'=0（压力节点）。也可以，侧边是
                 压力释放而不是刚性；对腔体模态影响很小。
       psi0    : 只顶边 ψ'=0，左右边 Neumann ∂ψ/∂n=−m'_n。
                 只适合左右边界确实在远场、且 m'_n 可靠；
                 若边界穿过剪切层，会出现边界驱动的假亮斑。
       open    : 所有开口边 Neumann ∂ψ/∂n=−m'_n（论文远场
                 B'_n=0 弱形式）；同样要求边界在远场。
       closed  : 全 Neumann 0（封闭腔数值对照）。
   · ψ'_A 在开口边取 ψ'_A=ψ'（远场温度脉动忽略，热分量为 0）。

   为什么 -m'_n 也会出角点/边界亮斑：
     它不是数值角点 bug，而是边界假设问题。若边界穿过剪切层，
     m'_n 很大，条件 ∂ψ/∂n=-m'_n 会强迫一个很强的无旋响应；
     在边界与底板交点尤其明显（|A| 和 |pA| 同点冒尖）。
     把边界移到真远场、或用 psi0wall/psi0all、或加辐射/海绵
     边界才是正确做法；只把角点磨圆不能修好。

5. 快照长度
   频域单频分解本质是 f0 的复幅值拟合。记录至少需要
   f0*T ≳ 5 个周期；8 个快照、Δt=0.25 ms 只有约 1.4 个
   556 Hz 周期，幅值/相位会明显受窗和噪声影响。看诊断页的
   “f0*T”提示；不足时请用更长的快照序列。

5. 读图
   · |B'| 跟随剪切层卷起、涡结构、腔内湍流；
   · |A| 为无旋/声学部分，应呈腔口辐射与腔内驻波；
   · |T| 只有在 Doak 原版且确有熵源时才明显；
   · p_A = iωψ'_A（频域）或 ∂ψ'_A/∂t（时域），p_H = p - p_A，
     可与 分析程序/data/mpt_slice.csv 的 pa/ph 直接对照；
   · 能量占比以 B+A+T 归一，避免离散交叉项导致 >1。

6. 诊断
   · 重构误差应为机器零（三模态相加 = m'）；
   · div B 是离散残差，含插值/模板误差，不是物理散度；
   · 时域的“连续方程残差”在低马赫下通常很大，属正常。

7. TFE 源项（论文 §7–9）
   H = cp T + |u|^2/2，H' 为总脉动焓。
   alpha' = (omega x u)' - (T grad S)'（忽略粘性）
   alpha1 = (omega x u)'，alpha2 = -(T grad S)'
   源项：
     -B'·alpha'        涡/湍流产生项
     -A·alpha'         声模态与加速度的相互作用（A=-grad psi_A）
     -Tvec·alpha'      热模态相互作用
     +(rhoT)' dS'/dt   熵产生/热扩散耗散
   通量散度：
     div(H' B')、div(H' A)、div(H' T)
   H' 的一阶拆分：
     H'_A = (p'/rho)(1-M^2) - (c/rho) M·grad psi_A
     H'_T = c^2/(gamma-1) (S'/cp)[1+(gamma-1)M^2]
     H'_B = (c/rho) M·B'
   频域下二次量（源项、通量）取周期平均 0.5 Re(a b*)；
   时域下可看瞬时/RMS/时间平均和体积积分时程。
   注意：源项含速度/熵的空间梯度，对插值噪声非常敏感；
   建议 smooth=1–2，并只在远离壁面的内区解读。

8. 分离泡 / 相位
   A_SB(t) = ROI 内 u<-u_th 连通域的面积（默认取最大连通域）。
   参考量可选腔底 p_A、腔底总压 p、或口部 dm_A/dt。
   在 f0 处给出：
     A_SB 幅值与相位、参考量幅值与相位、相位差；
     带通相关 corr、解析信号相干 γ²；
     相位平均波形（按 f0 折叠）。
   局部加密：勾选“A_SB 局部加密”，填局部 nx/ny，点“读取局部”。
   只重读 ROI 切片并在局部细网格上算 A_SB；不影响全局 MPT。
   局部网格与 ROI/z/h/插值/腔体参数绑定，改了要重读。
   用途：检验下游角点分离泡呼吸是否与声压/声质量流率锁相。
   注意：A_SB 是运动学指标，不是源项；相关不等于因果。
   若 A_SB 领先声压/源项约 1/4 周期，更像“泡驱动声”；反之像
   “声驱动泡”。要更强证据，需同时看角点处 srcB/srcA 的相位。
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sol", default=None)
    ap.add_argument("--mesh", default=None)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        base = (os.path.dirname(sys.executable)
                if getattr(sys, "frozen", False) else os.path.dirname(__file__))
        ok = dc.selftest(os.path.join(base, "DOAK_selftest.log"))
        print("SELFTEST", "PASS" if ok else "FAIL")
        return 0 if ok else 1
    app = App(sol=args.sol, mesh=args.mesh)
    if args.smoke:
        app.update()
        app.after(200, app.destroy)
        app.mainloop()
        print("SMOKE OK")
        return 0
    app.mainloop()
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:
        base = (os.path.dirname(sys.executable)
                if getattr(sys, "frozen", False) else os.path.dirname(__file__))
        try:
            with open(os.path.join(base, "DOAK_error.log"), "w",
                      encoding="utf-8") as f:
                f.write(traceback.format_exc())
        except Exception:
            pass
        raise
