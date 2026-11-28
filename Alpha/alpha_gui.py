# -*- coding: utf-8 -*-
"""
alpha_gui.py —— Rossiter 相位延迟 α 的测量与机理分解（独立版）

流程
  1) 选 .pyfrs/.pyfrm，读 2D 切面或 3D 盒子快照；
  2) 用 MPT 算口部 q_H(x)（Δ²ψ=iωρ̂，p_A=iωψ）；
  3) 相位预算：
       φ_rec  = arg q_H(0) − arg p_ref
       φ_form = [φ(L) − φ(0)] − k̄L        （非均匀对流残差）
       φ_dist = arg∫q_H dx − arg q_H(L)   （积分干涉，诊断用）
       α_edge = (φ_rec + φ_form)/2π
       α_eff  = n − (fL/U∞)(Ma + 1/κ)
  4) 耦合修正：R_d=f_e/f_a，n_p=round(R_d)，γ_n=n_p/R_d−1。

用法
  python alpha_gui.py [--sol ...] [--mesh ...]
  python alpha_gui.py --selftest
"""

import argparse
import glob
import multiprocessing as mp
import os
import re
import sys
import time
import traceback
import warnings

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(HERE)
for _p in (os.path.join(BASE, "Howe"), os.path.join(BASE, "MPT")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
import matplotlib
matplotlib.use("TkAgg")
matplotlib.rcParams.update({
    "font.sans-serif": ["Microsoft YaHei", "SimHei", "SimSun", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "font.size": 9,
})
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import (FigureCanvasTkAgg,
                                               NavigationToolbar2Tk)
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import howe_core as hc
import mpt_core as mc
import mpt3d_core as m3
import alpha_core as ac

SURF, INK1, INK2, MUTED, GRID = (
    "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9")
COL_A, COL_B, COL_C = "#2a78d6", "#eb6834", "#3a9d5d"
CMAP_ABS = matplotlib.colormaps["viridis"]
CMAP_PHASE = matplotlib.colormaps["twilight"]


class ScrollFrame(ttk.Frame):
    def __init__(self, master, width=380, **kw):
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
        self.inner.bind("<Configure>", lambda e: self.canvas.configure(
            scrollregion=self.canvas.bbox("all")))
        self.canvas.bind("<Configure>", lambda e: self.canvas.itemconfigure(
            self._win, width=e.width))
        self.canvas.bind("<Enter>", lambda e: self.canvas.bind_all(
            "<MouseWheel>", self._wheel))
        self.canvas.bind("<Leave>", lambda e: self.canvas.unbind_all(
            "<MouseWheel>"))

    def _wheel(self, e):
        self.canvas.yview_scroll(int(-e.delta / 120), "units")


class App(tk.Tk):
    def __init__(self, sol=None, mesh=None):
        super().__init__()
        self.title("Rossiter α 测量与机理分解（独立版）")
        self.geometry("1520x920+30+20")
        self.minsize(1180, 720)
        try:
            self.configure(background=SURF)
            ttk.Style(self).theme_use("vista")
        except Exception:
            pass

        self.mesh = None
        self.meta = None
        self.folder = ""
        self.files = []
        self.good = None
        self.key = None
        self.mpt = None
        self.res = None
        self.modal = None
        self.gamma_loc = None
        self.edge = None
        self._mpt_key = None
        self._mpt_f0 = None
        self._mpt_dim = None
        self._busy = False
        self._cancel = False

        self._build_menu()
        left = ScrollFrame(self, width=400)
        left.pack(side="left", fill="y", padx=(8, 4), pady=8)
        right = ttk.Frame(self)
        right.pack(side="left", fill="both", expand=True, padx=(0, 8),
                   pady=8)
        self._build_status(right)
        self._build_display(right)
        self._build_controls(left.inner)
        self.sol_var.set(sol or "")
        self.mesh_var.set(mesh or "")
        self._say("选择 .pyfrs → 读取快照 → 计算 α。")
        if sol:
            self.after(250, self.load_flow)

    # ================================================================ 布局
    def _build_menu(self):
        m = tk.Menu(self)
        fm = tk.Menu(m, tearoff=False)
        fm.add_command(label="选择解文件…", command=self.choose_sol)
        fm.add_command(label="选择网格…", command=self.choose_mesh)
        fm.add_command(label="读取元数据", command=self.load_flow)
        fm.add_separator()
        fm.add_command(label="退出", command=self.destroy)
        m.add_cascade(label="文件", menu=fm)
        am = tk.Menu(m, tearoff=False)
        am.add_command(label="读取快照", command=self.read_snaps)
        am.add_command(label="计算 α", command=self.compute)
        am.add_separator()
        am.add_command(label="导出 CSV…", command=self.save_csv)
        am.add_command(label="导出 NPZ…", command=self.save_npz)
        m.add_cascade(label="分析", menu=am)
        hm = tk.Menu(m, tearoff=False)
        hm.add_command(label="说明", command=self._help)
        m.add_cascade(label="帮助", menu=hm)
        self.config(menu=m)

    def _build_status(self, par):
        f = ttk.Frame(par)
        f.pack(side="bottom", fill="x", pady=(6, 0))
        self.pbar = ttk.Progressbar(f, mode="determinate")
        self.pbar.pack(side="left", fill="x", expand=True)
        self.plbl = ttk.Label(f, text="就绪", foreground=MUTED, width=52,
                              anchor="w")
        self.plbl.pack(side="left", padx=(8, 0))
        ttk.Button(f, text="取消", width=6,
                   command=lambda: setattr(self, "_cancel", True)).pack(
            side="left", padx=(6, 0))
        wrap = ttk.Frame(par)
        wrap.pack(side="bottom", fill="x", pady=(4, 0))
        self.log = tk.Text(wrap, height=5, relief="flat", background=SURF,
                           foreground=INK2, font=("Consolas", 9))
        self.log.configure(state="disabled")
        self.log.pack(fill="x")

    def _build_display(self, par):
        self.nb = ttk.Notebook(par)
        self.nb.pack(fill="both", expand=True)
        f1 = ttk.Frame(self.nb)
        self.nb.add(f1, text="  口部相位  ")
        self.fig_ph = Figure(figsize=(9.4, 7.0), dpi=100, facecolor=SURF)
        self.can_ph = FigureCanvasTkAgg(self.fig_ph, master=f1)
        tb = NavigationToolbar2Tk(self.can_ph, f1, pack_toolbar=False)
        tb.update()
        tb.pack(side="bottom", fill="x")
        self.can_ph.get_tk_widget().pack(fill="both", expand=True)
        self.ax_ph = self.fig_ph.add_subplot(111)
        self.ax_ph.set_facecolor(SURF)
        self.ax_ph.text(0.5, 0.5, "读取快照后点『计算 α』",
                        transform=self.ax_ph.transAxes, ha="center",
                        va="center", color=MUTED)
        self.ax_ph.set_axis_off()

        f2 = ttk.Frame(self.nb)
        self.nb.add(f2, text="  α 分解  ")
        self.fig_a = Figure(figsize=(9.4, 7.0), dpi=100, facecolor=SURF)
        self.can_a = FigureCanvasTkAgg(self.fig_a, master=f2)
        tb2 = NavigationToolbar2Tk(self.can_a, f2, pack_toolbar=False)
        tb2.update()
        tb2.pack(side="bottom", fill="x")
        self.can_a.get_tk_widget().pack(fill="both", expand=True)
        self.ax_a = self.fig_a.add_subplot(111)
        self.ax_a.set_facecolor(SURF)
        self.ax_a.text(0.5, 0.5, "计算后显示相位预算",
                       transform=self.ax_a.transAxes, ha="center",
                       va="center", color=MUTED)
        self.ax_a.set_axis_off()
        self.can_ph.draw_idle()
        self.can_a.draw_idle()

        f3 = ttk.Frame(self.nb)
        self.nb.add(f3, text="  κ 模态  ")
        self.fig_m = Figure(figsize=(9.4, 7.0), dpi=100, facecolor=SURF)
        self.can_m = FigureCanvasTkAgg(self.fig_m, master=f3)
        tb3 = NavigationToolbar2Tk(self.can_m, f3, pack_toolbar=False)
        tb3.update()
        tb3.pack(side="bottom", fill="x")
        self.can_m.get_tk_widget().pack(fill="both", expand=True)
        self.ax_m = self.fig_m.add_subplot(111)
        self.ax_m.set_facecolor(SURF)
        self.ax_m.text(0.5, 0.5, "读取快照后点『计算 κ 模态』",
                       transform=self.ax_m.transAxes, ha="center",
                       va="center", color=MUTED)
        self.ax_m.set_axis_off()
        self.can_m.draw_idle()

        fg = ttk.Frame(self.nb)
        self.nb.add(fg, text="  γ 定位  ")
        self.fig_g = Figure(figsize=(9.4, 7.6), dpi=100, facecolor=SURF)
        self.can_g = FigureCanvasTkAgg(self.fig_g, master=fg)
        tb4 = NavigationToolbar2Tk(self.can_g, fg, pack_toolbar=False)
        tb4.update()
        tb4.pack(side="bottom", fill="x")
        self.can_g.get_tk_widget().pack(fill="both", expand=True)
        self.ax_g = self.fig_g.add_subplot(111)
        self.ax_g.set_facecolor(SURF)
        self.ax_g.text(0.5, 0.5, "先算 κ 模态，再点『计算 γ 定位』",
                       transform=self.ax_g.transAxes, ha="center",
                       va="center", color=MUTED)
        self.ax_g.set_axis_off()
        self.can_g.draw_idle()

        fe = ttk.Frame(self.nb)
        self.nb.add(fe, text="  边缘力  ")
        self.fig_e = Figure(figsize=(9.4, 6.8), dpi=100, facecolor=SURF)
        self.can_e = FigureCanvasTkAgg(self.fig_e, master=fe)
        tb5 = NavigationToolbar2Tk(self.can_e, fe, pack_toolbar=False)
        tb5.update()
        tb5.pack(side="bottom", fill="x")
        self.can_e.get_tk_widget().pack(fill="both", expand=True)
        self.ax_e = self.fig_e.add_subplot(111)
        self.ax_e.set_facecolor(SURF)
        self.ax_e.text(0.5, 0.5, "读取快照后点『计算边缘力』",
                       transform=self.ax_e.transAxes, ha="center",
                       va="center", color=MUTED)
        self.ax_e.set_axis_off()
        self.can_e.draw_idle()

    def _build_controls(self, par):
        f1 = ttk.LabelFrame(par, text=" 1. 文件 ")
        f1.pack(fill="x", padx=4, pady=(4, 6))
        self.sol_var = tk.StringVar()
        self.mesh_var = tk.StringVar()
        for r, (lab, var, cmd) in enumerate((
                ("解 .pyfrs", self.sol_var, self.choose_sol),
                ("网格 .pyfrm", self.mesh_var, self.choose_mesh))):
            ttk.Label(f1, text=lab).grid(row=2 * r, column=0, sticky="w",
                                         padx=6, pady=(6 if r == 0 else 3, 0))
            ttk.Entry(f1, textvariable=var, width=42).grid(
                row=2 * r + 1, column=0, columnspan=2, sticky="we",
                padx=6, pady=(2, 0))
            ttk.Button(f1, text="浏览…", width=8, command=cmd).grid(
                row=2 * r + 1, column=2, padx=(0, 6), pady=(2, 0))
        b = ttk.Frame(f1)
        b.grid(row=4, column=0, columnspan=3, sticky="we", padx=6,
               pady=(8, 6))
        ttk.Button(b, text="读取元数据", width=11,
                   command=self.load_flow).pack(side="left")
        self.file_lbl = ttk.Label(b, text="", foreground=MUTED)
        self.file_lbl.pack(side="left", padx=8)

        f2 = ttk.LabelFrame(par, text=" 2. 快照 ")
        f2.pack(fill="x", padx=4, pady=6)
        r = ttk.Frame(f2)
        r.pack(fill="x", padx=6, pady=(6, 2))
        ttk.Label(r, text="维度").pack(side="left")
        self.dim_var = tk.StringVar(value="3D")
        ttk.Combobox(r, textvariable=self.dim_var, width=6, state="readonly",
                     values=["2D", "3D"]).pack(side="left", padx=4)
        ttk.Label(r, text="插值").pack(side="left", padx=(8, 0))
        self.interp_var = tk.StringVar(value="3D-IDW")
        ttk.Combobox(r, textvariable=self.interp_var, width=9,
                     state="readonly",
                     values=["3D-IDW", "线性", "最近"]).pack(side="left",
                                                            padx=3)
        # 2D
        r = ttk.Frame(f2)
        r.pack(fill="x", padx=6, pady=2)
        ttk.Label(r, text="2D z[mm]").pack(side="left")
        self.z_var = tk.StringVar(value="30")
        ttk.Entry(r, textvariable=self.z_var, width=6).pack(side="left",
                                                            padx=2)
        ttk.Label(r, text="厚度").pack(side="left", padx=(4, 0))
        self.h_var = tk.StringVar(value="1.0")
        ttk.Entry(r, textvariable=self.h_var, width=5).pack(side="left",
                                                            padx=2)
        ttk.Label(r, text="nx").pack(side="left", padx=(4, 0))
        self.nx2_var = tk.StringVar(value="400")
        ttk.Entry(r, textvariable=self.nx2_var, width=5).pack(side="left",
                                                              padx=2)
        ttk.Label(r, text="ny").pack(side="left", padx=(4, 0))
        self.ny2_var = tk.StringVar(value="400")
        ttk.Entry(r, textvariable=self.ny2_var, width=5).pack(side="left",
                                                              padx=2)
        # 3D
        r = ttk.Frame(f2)
        r.pack(fill="x", padx=6, pady=2)
        ttk.Label(r, text="3D nx").pack(side="left")
        self.nx3_var = tk.StringVar(value="120")
        ttk.Entry(r, textvariable=self.nx3_var, width=5).pack(side="left",
                                                              padx=2)
        ttk.Label(r, text="ny").pack(side="left", padx=(4, 0))
        self.ny3_var = tk.StringVar(value="120")
        ttk.Entry(r, textvariable=self.ny3_var, width=5).pack(side="left",
                                                              padx=2)
        ttk.Label(r, text="nz").pack(side="left", padx=(4, 0))
        self.nz3_var = tk.StringVar(value="40")
        ttk.Entry(r, textvariable=self.nz3_var, width=5).pack(side="left",
                                                              padx=2)
        bb = ttk.Frame(f2)
        bb.pack(fill="x", padx=6, pady=2)
        self.b = {}
        for k, lab, val in (("xmin", "xmin", "-10"), ("xmax", "xmax", "90"),
                            ("ymin", "ymin", "-130"), ("ymax", "ymax", "10"),
                            ("zmin", "zmin", "0"), ("zmax", "zmax", "60")):
            ttk.Label(bb, text=lab).pack(side="left")
            v = tk.StringVar(value=val)
            self.b[k] = v
            ttk.Entry(bb, textvariable=v, width=5).pack(side="left", padx=1)
        self.mask_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(f2, text="屏蔽腔外固体", variable=self.mask_var
                        ).pack(anchor="w", padx=6, pady=2)
        b = ttk.Frame(f2)
        b.pack(fill="x", padx=6, pady=(2, 6))
        ttk.Button(b, text="读取快照", width=11,
                   command=self.read_snaps).pack(side="left")
        self.snap_lbl = ttk.Label(b, text="", foreground=MUTED)
        self.snap_lbl.pack(side="left", padx=8)

        f3 = ttk.LabelFrame(par, text=" 3. 公共参数（α / κ 共用） ")
        f3.pack(fill="x", padx=4, pady=6)
        r = ttk.Frame(f3)
        r.pack(fill="x", padx=6, pady=(6, 2))
        ttk.Label(r, text="f0 [Hz]").pack(side="left")
        self.f0_var = tk.StringVar(value="558.6")
        ttk.Entry(r, textvariable=self.f0_var, width=8).pack(side="left",
                                                             padx=2)
        ttk.Label(r, text="U∞").pack(side="left", padx=(4, 0))
        self.u_var = tk.StringVar(value="14.88")
        ttk.Entry(r, textvariable=self.u_var, width=7).pack(side="left",
                                                            padx=2)
        ttk.Button(r, text="从解读 M", width=9,
                   command=self.read_mach).pack(side="left", padx=2)
        r = ttk.Frame(f3)
        r.pack(fill="x", padx=6, pady=2)
        ttk.Label(r, text="c [m/s]").pack(side="left")
        self.c_var = tk.StringVar(value="340.3")
        ttk.Entry(r, textvariable=self.c_var, width=6).pack(side="left",
                                                            padx=2)
        ttk.Label(r, text="L [mm]").pack(side="left", padx=(4, 0))
        self.L_var = tk.StringVar(value="80")
        ttk.Entry(r, textvariable=self.L_var, width=5).pack(side="left",
                                                            padx=2)
        ttk.Label(r, text="D [mm]").pack(side="left", padx=(4, 0))
        self.D_var = tk.StringVar(value="120")
        ttk.Entry(r, textvariable=self.D_var, width=5).pack(side="left",
                                                            padx=2)
        r = ttk.Frame(f3)
        r.pack(fill="x", padx=6, pady=2)
        ttk.Label(r, text="口部 y [mm]").pack(side="left")
        self.y_var = tk.StringVar(value="0")
        ttk.Entry(r, textvariable=self.y_var, width=5).pack(side="left",
                                                            padx=2)
        ttk.Label(r, text="参考").pack(side="left", padx=(4, 0))
        self.ref_var = tk.StringVar(value="唇口 u_a")
        ttk.Combobox(r, textvariable=self.ref_var, width=11,
                     state="readonly",
                     values=["腔底 p_A", "唇口 p_A", "唇口总压 p",
                             "唇口 u_a"]).pack(side="left", padx=2)
        r = ttk.Frame(f3)
        r.pack(fill="x", padx=6, pady=2)
        ttk.Label(r, text="f_e [Hz]").pack(side="left")
        self.fe_var = tk.StringVar(value="585")
        ttk.Entry(r, textvariable=self.fe_var, width=6).pack(side="left",
                                                            padx=2)
        ttk.Label(r, text="n").pack(side="left", padx=(4, 0))
        self.n_var = tk.StringVar(value="5")
        ttk.Entry(r, textvariable=self.n_var, width=4).pack(side="left",
                                                            padx=2)
        self.nauto_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(r, text="n 自动", variable=self.nauto_var).pack(
            side="left", padx=4)
        self.prop_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(f3, text="参考取腔底时扣除 ωD/c",
                        variable=self.prop_var).pack(anchor="w", padx=6,
                                                     pady=2)

        f4 = ttk.LabelFrame(par, text=" 4. κ 模态（先定 κ） ")
        f4.pack(fill="x", padx=4, pady=6)
        r = ttk.Frame(f4)
        r.pack(fill="x", padx=6, pady=(6, 2))
        ttk.Label(r, text="场").pack(side="left")
        self.md_field_var = tk.StringVar(value="ω_z（展向涡量）")
        ttk.Combobox(r, textvariable=self.md_field_var, width=15,
                     state="readonly",
                     values=["v（竖向速度）", "ω_z（展向涡量）",
                             "p_H（水动力压力）"]).pack(side="left", padx=3)
        ttk.Label(r, text="方法").pack(side="left", padx=(4, 0))
        self.md_method_var = tk.StringVar(value="DMD（推荐）")
        ttk.Combobox(r, textvariable=self.md_method_var, width=11,
                     state="readonly",
                     values=["DMD（推荐）", "f0 复幅值"]).pack(
            side="left", padx=3)
        r = ttk.Frame(f4)
        r.pack(fill="x", padx=6, pady=2)
        ttk.Label(r, text="x0 [mm]").pack(side="left")
        self.md_x0_var = tk.StringVar(value="10")
        ttk.Entry(r, textvariable=self.md_x0_var, width=5).pack(
            side="left", padx=2)
        ttk.Label(r, text="x1").pack(side="left", padx=(2, 0))
        self.md_x1_var = tk.StringVar(value="80")
        ttk.Entry(r, textvariable=self.md_x1_var, width=5).pack(
            side="left", padx=2)
        ttk.Label(r, text="z 中面").pack(side="left", padx=(4, 0))
        self.md_z_var = tk.StringVar(value="30")
        ttk.Entry(r, textvariable=self.md_z_var, width=5).pack(
            side="left", padx=2)
        ttk.Label(r, text="rank").pack(side="left", padx=(4, 0))
        self.md_rank_var = tk.StringVar(value="40")
        ttk.Entry(r, textvariable=self.md_rank_var, width=4).pack(
            side="left", padx=2)
        self.md_span_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(f4, text="3D 展向平均（推荐，先平均 u,v 再求 ω_z）",
                        variable=self.md_span_var).pack(anchor="w", padx=6,
                                                        pady=2)
        r = ttk.Frame(f4)
        r.pack(fill="x", padx=6, pady=2)
        self.md_auto_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(r, text="y 自动（能量最大行 ±12 mm）",
                        variable=self.md_auto_var).pack(side="left")
        r = ttk.Frame(f4)
        r.pack(fill="x", padx=6, pady=2)
        ttk.Label(r, text="ymin [mm]").pack(side="left")
        self.md_y0_var = tk.StringVar(value="-20")
        ttk.Entry(r, textvariable=self.md_y0_var, width=5).pack(
            side="left", padx=2)
        ttk.Label(r, text="ymax").pack(side="left", padx=(2, 0))
        self.md_y1_var = tk.StringVar(value="5")
        ttk.Entry(r, textvariable=self.md_y1_var, width=5).pack(
            side="left", padx=2)
        r = ttk.Frame(f4)
        r.pack(fill="x", padx=6, pady=(2, 0))
        ttk.Button(r, text="计算 κ 模态", width=12,
                   command=self.compute_modal).pack(side="left")
        ttk.Button(r, text="导出 NPZ", width=8,
                   command=self.save_modal).pack(side="left", padx=4)
        self.md_lbl = ttk.Label(f4, text="", foreground=INK2,
                                wraplength=370, justify="left",
                                font=("Consolas", 8))
        self.md_lbl.pack(anchor="w", padx=6, pady=(2, 6))

        f5 = ttk.LabelFrame(par, text=" 5. γ 定位（相位失配沿 x） ")
        f5.pack(fill="x", padx=4, pady=6)
        r = ttk.Frame(f5)
        r.pack(fill="x", padx=6, pady=(6, 2))
        ttk.Label(r, text="x0 [mm]").pack(side="left")
        self.gl_x0_var = tk.StringVar(value="10")
        ttk.Entry(r, textvariable=self.gl_x0_var, width=5).pack(
            side="left", padx=2)
        ttk.Label(r, text="x1").pack(side="left", padx=(2, 0))
        self.gl_x1_var = tk.StringVar(value="80")
        ttk.Entry(r, textvariable=self.gl_x1_var, width=5).pack(
            side="left", padx=2)
        ttk.Label(r, text="行阈值").pack(side="left", padx=(4, 0))
        self.gl_thr_var = tk.StringVar(value="0.15")
        ttk.Entry(r, textvariable=self.gl_thr_var, width=5).pack(
            side="left", padx=2)
        r = ttk.Frame(f5)
        r.pack(fill="x", padx=6, pady=(2, 0))
        ttk.Button(r, text="计算 γ 定位", width=12,
                   command=self.compute_gamma_loc).pack(side="left")
        ttk.Button(r, text="导出 CSV", width=8,
                   command=self.save_gamma_loc).pack(side="left", padx=4)
        self.gl_lbl = ttk.Label(f5, text="", foreground=INK2,
                                wraplength=370, justify="left",
                                font=("Consolas", 8))
        self.gl_lbl.pack(anchor="w", padx=6, pady=(2, 6))

        f6 = ttk.LabelFrame(par, text=" 6. α 计算（用上面的 κ） ")
        f6.pack(fill="x", padx=4, pady=6)
        r = ttk.Frame(f6)
        r.pack(fill="x", padx=6, pady=(6, 2))
        ttk.Label(r, text="κ 来源").pack(side="left")
        self.k_src_var = tk.StringVar(value="模态法（用第 4 节）")
        ttk.Combobox(r, textvariable=self.k_src_var, width=18,
                     state="readonly",
                     values=["模态法（用第 4 节）",
                             "q_H 相位（自动）"]).pack(side="left", padx=4)
        ttk.Button(f6, text="计算 α", width=16,
                   command=self.compute).pack(pady=(4, 2))
        self.info_lbl = ttk.Label(f6, text="", foreground=INK2,
                                  wraplength=370, justify="left",
                                  font=("Consolas", 8))
        self.info_lbl.pack(anchor="w", padx=6, pady=(2, 6))

        def _ksrc_changed(*_a):
            try:
                self.info_lbl.configure(
                    text="κ 来源已改：请重新计算 α（当前显示为旧结果）")
            except Exception:
                pass
        self.k_src_var.trace_add("write", _ksrc_changed)

        f7 = ttk.LabelFrame(par, text=" 7. 边缘力（发射相位） ")
        f7.pack(fill="x", padx=4, pady=6)
        r = ttk.Frame(f7)
        r.pack(fill="x", padx=6, pady=(6, 2))
        ttk.Label(r, text="δ [mm]").pack(side="left")
        self.ef_delta_var = tk.StringVar(value="4")
        ttk.Entry(r, textvariable=self.ef_delta_var, width=5).pack(
            side="left", padx=2)
        self.ef_span_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(r, text="3D 展向平均",
                        variable=self.ef_span_var).pack(side="left", padx=4)
        r = ttk.Frame(f7)
        r.pack(fill="x", padx=6, pady=(2, 0))
        ttk.Button(r, text="计算边缘力", width=12,
                   command=self.compute_edge).pack(side="left")
        ttk.Button(r, text="导出 CSV", width=8,
                   command=self.save_edge).pack(side="left", padx=4)
        self.ef_lbl = ttk.Label(f7, text="", foreground=INK2,
                                wraplength=370, justify="left",
                                font=("Consolas", 8))
        self.ef_lbl.pack(anchor="w", padx=6, pady=(2, 6))

    # ================================================================ 工具
    def _say(self, txt, clear=False):
        try:
            self.log.configure(state="normal")
            if clear:
                self.log.delete("1.0", "end")
            self.log.insert("end", txt.rstrip() + "\n")
            self.log.see("end")
            self.log.configure(state="disabled")
        except Exception:
            pass

    def _status(self, txt):
        try:
            self.plbl.configure(text=txt)
        except Exception:
            pass

    def _prog(self, frac, msg):
        frac = max(0.0, min(1.0, float(frac)))
        try:
            self.pbar.configure(maximum=1000, value=int(frac * 1000))
        except Exception:
            pass
        self._status("%s · %.0f%%" % (msg, frac * 100))
        try:
            self.update_idletasks()
        except Exception:
            pass

    @staticmethod
    def _num(s, d=None):
        return hc._fnum(s, d)

    def _help(self):
        messagebox.showinfo(
            "说明",
            "α 分解：\n"
            "  φ_rec  = arg q_H(0) − arg p_ref\n"
            "  φ_form = [φ(L)−φ(0)] − k̄L（非均匀对流残差）\n"
            "  φ_dist = arg∫q_H − arg q_H(L)（积分干涉，诊断）\n"
            "  α_edge = (φ_rec+φ_form)/2π\n"
            "  α_eff  = n − (fL/U∞)(Ma+1/κ)\n"
            "  R_d=f_e/f_a, γ_n=n_p/R_d−1\n"
            "q_H 由 MPT 的 ψ 与 ρv 得到：q_A=−∂ψ/∂y，q_H=ρv+∂ψ/∂y。")

    # ================================================================ 文件
    def choose_sol(self):
        p = filedialog.askopenfilename(
            title="选择 .pyfrs", filetypes=[("PyFR 解", "*.pyfrs"),
                                            ("所有文件", "*.*")])
        if p:
            self.sol_var.set(p)
            m = hc.find_mesh_for(p, self.mesh_var.get() or None)
            if m:
                self.mesh_var.set(m)
            self.load_flow()

    def choose_mesh(self):
        p = filedialog.askopenfilename(
            title="选择 .pyfrm", filetypes=[("PyFR 网格", "*.pyfrm"),
                                            ("所有文件", "*.*")])
        if p:
            self.mesh_var.set(p)
            self.load_flow()

    def load_flow(self):
        sol = self.sol_var.get().strip()
        if not sol or not os.path.isfile(sol):
            messagebox.showinfo("提示", "请选择 .pyfrs。")
            return
        mesh = self.mesh_var.get().strip() or hc.find_mesh_for(sol)
        if not mesh or not os.path.isfile(mesh):
            messagebox.showwarning("提示", "找不到 .pyfrm。")
            return
        try:
            self.mesh = hc.PyFRMesh(mesh)
            self.meta = hc.PyFRSolution(sol, self.mesh)
            self.mesh_var.set(mesh)
            self.folder = os.path.dirname(os.path.abspath(sol))
            self.files = sorted(glob.glob(os.path.join(self.folder,
                                                       "*.pyfrs")))
            self.good = self.key = None
            self.mpt = self.res = None
            self._mpt_key = self._mpt_f0 = self._mpt_dim = None
            self.modal = None
            self.gamma_loc = None
            self.edge = None
            self.file_lbl.configure(text="%d 个 .pyfrs" % len(self.files))
            self._say("已读取：%s" % os.path.basename(sol))
            self._status("就绪")
        except Exception:
            tb = traceback.format_exc(limit=4)
            self._say("读取失败：\n" + tb)
            messagebox.showerror("读取失败", tb)

    def read_mach(self):
        try:
            import h5py
            with hc._h5open(self.meta.path) as f:
                cfg = f["config"][()].decode(errors="replace")
            m = re.search(r"^\s*M\s*=\s*([0-9eE+\-.]+)", cfg,
                          re.MULTILINE)
            if not m:
                raise ValueError("config 里没有 M")
            U = float(m.group(1)) * self._num(self.c_var.get(), 340.3)
            self.u_var.set("%.3f" % U)
            self._say("由 config 得 M=%.5f → U∞=%.3f m/s"
                      % (float(m.group(1)), U), clear=False)
        except Exception as e:
            messagebox.showwarning("读取 M", str(e))

    # ================================================================ 参数
    def _params2d(self):
        b = [self._num(self.b[k].get(), None)
             for k in ("xmin", "xmax", "ymin", "ymax")]
        if any(v is None for v in b):
            raise ValueError("2D 范围不完整。")
        return dict(pos=self._num(self.z_var.get(), 30) * 1e-3,
                    h=max(1e-6, self._num(self.h_var.get(), 1.0) * 1e-3),
                    nx=int(np.clip(self._num(self.nx2_var.get(), 400),
                                   32, 2000)),
                    ny=int(np.clip(self._num(self.ny2_var.get(), 400),
                                   32, 2000)),
                    bounds=tuple(v * 1e-3 for v in b),
                    method={"3D-IDW": "idw", "线性": "linear",
                            "最近": "nearest"}.get(self.interp_var.get(),
                                                   "idw"),
                    mask=bool(self.mask_var.get()), positions=None)

    def _params3d(self):
        b = [self._num(self.b[k].get(), None)
             for k in ("xmin", "xmax", "ymin", "ymax", "zmin", "zmax")]
        if any(v is None for v in b):
            raise ValueError("3D 范围不完整。")
        return dict(nx=int(np.clip(self._num(self.nx3_var.get(), 120),
                                   20, 600)),
                    ny=int(np.clip(self._num(self.ny3_var.get(), 120),
                                   20, 600)),
                    nz=int(np.clip(self._num(self.nz3_var.get(), 40),
                                   8, 300)),
                    bounds=tuple(v * 1e-3 for v in b),
                    method={"3D-IDW": "idw", "最近": "nearest"}.get(
                        self.interp_var.get(), "idw"),
                    mask=True)

    def _key(self):
        if self.dim_var.get() == "2D":
            p = self._params2d()
            return ("2D", os.path.abspath(self.mesh.path), p["pos"],
                    p["h"], p["nx"], p["ny"], p["bounds"], p["method"],
                    p["mask"], tuple(self.files))
        p = self._params3d()
        return ("3D", os.path.abspath(self.mesh.path), p["nx"], p["ny"],
                p["nz"], p["bounds"], p["method"], tuple(self.files))

    # ================================================================ 读取
    def _load(self):
        if self.mesh is None:
            raise ValueError("先读取元数据。")
        key = self._key()
        if self.good is not None and self.key == key:
            self._say("复用已读入的快照（%d 个）。" % len(self.good),
                      clear=False)
            return self.good
        dim = self.dim_var.get()
        p = self._params2d() if dim == "2D" else self._params3d()
        jobs = [dict(path=f, **p) for f in self.files]
        n = len(jobs)
        self._cancel = False
        nproc = mc.auto_nproc(n)
        self.pbar.configure(maximum=n, value=0)
        self._say("读取 %d 个 %s 快照（%s）…"
                  % (n, dim, "并行 %d" % nproc if nproc > 1 else "串行"))

        def on_done(k, nn, r):
            self.pbar.configure(value=min(float(nn),
                                          float(self.pbar["value"]) + 1))
            self._status("读取 %d/%d" % (k + 1, nn))
            try:
                self.update()
            except Exception:
                pass

        kw = dict(mesh=self.mesh, mesh_path=self.mesh.path, nproc=nproc,
                  on_done=on_done, should_cancel=lambda: self._cancel,
                  on_msg=lambda s: self._say(s, clear=False))
        if dim == "2D":
            res = hc.map_jobs(jobs, **kw)
        else:
            res = mc.map_jobs(jobs, job_fn=m3.volume_job, **kw)
        good = []
        for r in res:
            if r and r.get("ok") and np.isfinite(r.get("t", np.nan)):
                good.append(r)
        good.sort(key=lambda r: r["t"])
        if len(good) < 4:
            raise ValueError("有效快照不足（%d 个）。" % len(good))
        self.good, self.key = good, key
        self.mpt = self.res = None
        self._mpt_key = self._mpt_f0 = self._mpt_dim = None
        self.modal = None
        self.gamma_loc = None
        self.edge = None
        for w, s in ((getattr(self, "md_lbl", None),
                      "快照/网格已变：请重新计算 κ 模态"),
                     (getattr(self, "gl_lbl", None), ""),
                     (getattr(self, "ef_lbl", None), ""),
                     (getattr(self, "info_lbl", None), "")):
            if w is None:
                continue
            try:
                w.configure(text=s)
            except Exception:
                pass
        return good

    def read_snaps(self):
        if self._busy:
            return
        self._busy = True
        t0 = time.time()
        try:
            good = self._load()
            self.snap_lbl.configure(
                text="%d 个，%.1f s" % (len(good), time.time() - t0))
        except Exception:
            tb = traceback.format_exc(limit=4)
            self._say("读取失败：\n" + tb)
            messagebox.showerror("读取失败", tb)
        finally:
            self._busy = False
            self._status("就绪")

    # ================================================================ 计算
    def compute(self):
        if self._busy:
            return
        try:
            f0 = self._num(self.f0_var.get(), None)
            U = self._num(self.u_var.get(), None)
            c = self._num(self.c_var.get(), 340.3)
            L = self._num(self.L_var.get(), 80.0) * 1e-3
            D = self._num(self.D_var.get(), 120.0) * 1e-3
            y = self._num(self.y_var.get(), 0.0) * 1e-3
            fe = self._num(self.fe_var.get(), 0.0)
            n = int(self._num(self.n_var.get(), 0))
            if f0 is None or f0 <= 0 or U is None or U <= 0:
                raise ValueError("f0/U∞ 必须是正数。")
            ref = {"腔底 p_A": "base_pa", "唇口 p_A": "lip_pa",
                   "唇口总压 p": "lip_p",
                   "唇口 u_a": "lip_ua"}[self.ref_var.get()]
            use_modal = self.k_src_var.get().startswith("模态")
            k_override = None
        except Exception as e:
            messagebox.showwarning("参数", str(e))
            return
        self._busy = True
        t0 = time.time()
        try:
            good = self._load()
            dim = self.dim_var.get()
            if use_modal:
                md = getattr(self, "modal", None)
                if md is None:
                    raise ValueError(
                        "先在第 4 节计算 κ 模态，或把 κ 来源改回 q_H 相位。")
                if md.get("key") != self.key:
                    raise ValueError(
                        "模态 κ 不是当前这批快照算的（快照/网格已变）；"
                        "请先重新计算 κ 模态。")
                if md.get("dim") != dim or abs(md["f0"] - f0) > 1e-6:
                    raise ValueError(
                        "模态 κ 与当前维度/f0 不一致：请重新计算 κ 模态。")
                k_override = md["k"]
            if (self.mpt is not None and self._mpt_key == self.key and
                    self._mpt_dim == dim and self._mpt_f0 is not None and
                    abs(self._mpt_f0 - f0) < 1e-9):
                mpt = self.mpt
                self._say("复用已算的 MPT（%s，f0=%.2f）" % (dim, f0),
                          clear=False)
            else:
                self.pbar.configure(maximum=1000, value=0)
                self._say("计算 MPT（%s）…" % dim)
                if dim == "2D":
                    mpt = mc.compute_mpt(good, f0, prog=self._prog)
                else:
                    mpt = m3.compute_mpt3d(good, f0, prog=self._prog)
                self.mpt = mpt
                self._mpt_key = self.key
                self._mpt_f0 = float(f0)
                self._mpt_dim = dim
            self._say("相位预算…")
            r = ac.compute_from_mpt(mpt, f0, U, c, L, D, dim=dim,
                                    y_mouth=y, ref=ref,
                                    subtract_prop=bool(self.prop_var.get()),
                                    k_override=k_override)
            self.res = r
            kappa = r["kappa"]
            if self.nauto_var.get() and fe and fe > 0:
                Rd, np_, gam = ac.coupled_gamma(fe, r["fa"], None)
                self.n_var.set("%d" % np_)
                n = np_
            else:
                Rd = fe / r["fa"] if fe and fe > 0 else float("nan")
                np_ = n
                gam = (float(n) / Rd - 1.0) if np.isfinite(Rd) and Rd > 0 \
                    else float("nan")
            aeff = ac.alpha_eff(n, f0, L, U, c, kappa)
            r["n"] = n
            r["alpha_eff"] = aeff
            r["Rd"] = Rd
            r["np"] = np_
            r["gamma"] = gam
            r["closure"] = aeff - r["alpha_edge"]
            self._draw_phase()
            self._draw_alpha()
            ksrc = "模态" if k_override is not None else "q_H"
            self.info_lbl.configure(text=(
                "κ=%.3f（%s）  Uc=%.2f m/s  α_edge=%.3f  α_net=%.3f\n"
                "α_eff(n=%d)=%.3f  R_d=%.3f  n_p=%s  γ=%.3f\n"
                "闭合差 α_eff−α_edge=%.3f（含边缘发射）\n"
                "φ_rec=%.0f°  φ_form=%.0f°  φ_dist=%.0f°"
                % (kappa, ksrc, r["Uc"], r["alpha_edge"], r["alpha_net"],
                   n, aeff, Rd, ("%d" % np_) if np_ else "-", gam,
                   r["closure"],
                   np.rad2deg(r["phi_rec"]), np.rad2deg(r["phi_form"]),
                   np.rad2deg(r["phi_dist"]))))
            if self.edge is not None:
                a_e = (self.edge.get("alpha_emit_h")
                       if np.isfinite(self.edge.get("alpha_emit_h",
                                                    np.nan))
                       else self.edge.get("alpha_emit"))
                if a_e is not None and np.isfinite(a_e):
                    txt2 = (self.info_lbl.cget("text") +
                            "\n含边缘力：α_eff−α_edge−α_emit=%.3f"
                            % (aeff - r["alpha_edge"] - a_e))
                    self.info_lbl.configure(text=txt2)
            self._say("完成：κ=%.3f，α_edge=%.3f，α_eff=%.3f，用时 %.1f s"
                      % (kappa, r["alpha_edge"], aeff, time.time() - t0),
                      clear=False)
        except Exception:
            tb = traceback.format_exc(limit=4)
            self._say("计算失败：\n" + tb)
            messagebox.showerror("计算失败", tb)
        finally:
            self._busy = False
            self._status("就绪")

    # ================================================================ 绘图
    def _draw_phase(self):
        r = self.res
        if r is None:
            return
        x = r["x"] * 1e3
        self.fig_ph.clf()
        gs = self.fig_ph.add_gridspec(3, 1, height_ratios=[1, 1.15, 1],
                                      hspace=0.42)
        ax1 = self.fig_ph.add_subplot(gs[0])
        ax2 = self.fig_ph.add_subplot(gs[1], sharex=ax1)
        ax3 = self.fig_ph.add_subplot(gs[2], sharex=ax1)
        for ax in (ax1, ax2, ax3):
            ax.set_facecolor(SURF)
            ax.grid(color=GRID, lw=0.6)
            ax.axvspan(0, r["L"] * 1e3, color="#000000", alpha=0.04, lw=0)
        ax1.plot(x, r["amp"], "-", color=COL_A, lw=1.8)
        ax1.set_ylabel("|q_H|")
        ax1.set_title("口部水动力质量流率 q_H(x)   f0=%.1f Hz   y=%.1f mm"
                      % (r["f0"], r["y_mouth"] * 1e3), fontsize=9)
        ax2.plot(x, r["phi"], "-", color=INK1, lw=1.5, label="φ(x)")
        k, b = r["kbar_fit"]
        ax2.plot(x, k * r["x"] + b, "--", color=COL_B, lw=1.2,
                 label="k̄ 线性拟合")
        ax2.set_ylabel("φ [rad]")
        ax2.legend(loc="best", fontsize=7, frameon=False)
        ax3.plot(x, r["Uc_loc"], "-", color=COL_C, lw=1.6)
        ax3.axhline(r["Uc"], color=MUTED, ls="--", lw=1.0,
                    label="Uc_avg=%.2f" % r["Uc"])
        ax3.set_ylabel("U_c(x) [m/s]")
        ax3.set_xlabel("x [mm]")
        ax3.legend(loc="best", fontsize=7, frameon=False)
        self.can_ph.draw_idle()

    def _draw_alpha(self):
        r = self.res
        if r is None:
            return
        self.fig_a.clf()
        gs = self.fig_a.add_gridspec(2, 1, height_ratios=[1, 1.2],
                                     hspace=0.45)
        ax1 = self.fig_a.add_subplot(gs[0])
        ax2 = self.fig_a.add_subplot(gs[1])
        for ax in (ax1, ax2):
            ax.set_facecolor(SURF)
            ax.grid(color=GRID, lw=0.6, axis="y")
        names = ["φ_rec", "φ_form", "φ_dist"]
        vals = np.rad2deg([r["phi_rec"], r["phi_form"], r["phi_dist"]])
        ax1.bar(names, vals, color=[COL_A, COL_B, MUTED], width=0.55)
        for i, v in enumerate(vals):
            ax1.text(i, v, "%.0f°" % v, ha="center",
                     va="bottom" if v >= 0 else "top", fontsize=8)
        ax1.axhline(0, color=INK1, lw=0.8)
        ax1.set_ylabel("相位项 [°]")
        ax1.set_title("相位预算   κ=%.3f   Uc=%.2f m/s"
                      % (r["kappa"], r["Uc"]), fontsize=9)

        names2 = ["α_edge", "α_net", "α_eff"]
        vals2 = [r["alpha_edge"], r["alpha_net"], r["alpha_eff"]]
        ax2.bar(names2, vals2, color=[COL_A, MUTED, COL_B], width=0.55)
        for i, v in enumerate(vals2):
            ax2.text(i, v, "%.3f" % v, ha="center",
                     va="bottom" if v >= 0 else "top", fontsize=8)
        ax2.axhline(0, color=INK1, lw=0.8)
        if np.isfinite(r["gamma"]):
            ax2.axhline(r["gamma"], color=COL_C, ls="--", lw=1.0,
                        label="γ_n=%.3f" % r["gamma"])
            ax2.legend(loc="best", fontsize=8, frameon=False)
        ax2.set_ylabel("α（周期数）")
        ax2.set_title("α 对比   n=%d   R_d=%.3f"
                      % (r["n"], r["Rd"]), fontsize=9)
        self.can_a.draw_idle()

    # ================================================================ κ 模态
    def compute_modal(self):
        if self._busy:
            return
        try:
            f0 = self._num(self.f0_var.get(), None)
            U = self._num(self.u_var.get(), None)
            L = self._num(self.L_var.get(), 80.0) * 1e-3
            x0 = self._num(self.md_x0_var.get(), 10.0) * 1e-3
            x1 = self._num(self.md_x1_var.get(), 80.0) * 1e-3
            y0 = self._num(self.md_y0_var.get(), -20.0) * 1e-3
            y1 = self._num(self.md_y1_var.get(), 5.0) * 1e-3
            zmid = self._num(self.md_z_var.get(), 30.0) * 1e-3
            rank = int(np.clip(self._num(self.md_rank_var.get(), 40),
                               2, 200))
            field = self.md_field_var.get()
            method = self.md_method_var.get()
            if f0 is None or f0 <= 0 or U is None or U <= 0:
                raise ValueError("f0/U∞ 必须是正数。")
            if x1 <= x0:
                raise ValueError("x1 必须大于 x0。")
        except Exception as e:
            messagebox.showwarning("参数", str(e))
            return
        self._busy = True
        try:
            good = self._load()
            dim = self.dim_var.get()
            if field.startswith("p_H"):
                if self.mpt is None:
                    raise ValueError("先计算 MPT（同维度）。")
                ph = np.asarray(self.mpt["ph"])
                x = np.asarray(self.mpt["gu"], float)
                y = np.asarray(self.mpt["gv"], float)
                if ph.ndim == 3:
                    gw = np.asarray(self.mpt["gw"], float)
                    kz = int(np.argmin(np.abs(gw - zmid)))
                    mode = ph[:, :, kz]
                else:
                    mode = ph
                i0 = int(np.argmin(np.abs(x - x0)))
                i1 = int(np.argmin(np.abs(x - x1)))
                i0, i1 = min(i0, i1), max(i0, i1)
                if i1 - i0 < 10:
                    raise ValueError("x 区间太窄。")
                if self.md_auto_var.get():
                    e = np.nanmean(np.abs(mode[:, i0:i1 + 1]) ** 2, axis=1)
                    jm = int(np.nanargmax(e))
                    yb0, yb1 = y[jm] - 0.012, y[jm] + 0.012
                else:
                    yb0, yb1 = y0, y1
                j0 = int(np.argmin(np.abs(y - yb0)))
                j1 = int(np.argmin(np.abs(y - yb1)))
                j0, j1 = min(j0, j1), max(j0, j1)
                mode = mode[j0:j1 + 1, i0:i1 + 1]
                x, y = x[i0:i1 + 1], y[j0:j1 + 1]
                times = np.arange(2)
                growth = float("nan")
                mu = 0j
                method_used = "p_H 复幅值"
            else:
                fkey = "v" if field.startswith("v") else "wz"
                data, times, x, y = ac.slice_series(
                    good, fkey, z_mid=zmid, dim=dim,
                    span_avg=bool(self.md_span_var.get())
                    if dim == "3D" else False)
                i0 = int(np.argmin(np.abs(x - x0)))
                i1 = int(np.argmin(np.abs(x - x1)))
                i0, i1 = min(i0, i1), max(i0, i1)
                if i1 - i0 < 10:
                    raise ValueError("x 区间太窄。")
                if self.md_auto_var.get():
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", RuntimeWarning)
                        e = np.nanmean(
                            np.abs(data[:, :, i0:i1 + 1]) ** 2,
                            axis=(0, 2))
                    jm = int(np.nanargmax(e))
                    yb0, yb1 = y[jm] - 0.012, y[jm] + 0.012
                else:
                    yb0, yb1 = y0, y1
                j0 = int(np.argmin(np.abs(y - yb0)))
                j1 = int(np.argmin(np.abs(y - yb1)))
                j0, j1 = min(j0, j1), max(j0, j1)
                if j1 - j0 < 3:
                    raise ValueError("y 区间太窄。")
                data = data[:, j0:j1 + 1, i0:i1 + 1]
                xc = x[i0:i1 + 1]
                yc = y[j0:j1 + 1]
                if method.startswith("DMD"):
                    mode, mu, om_, growth, ki = ac.dmd_mode(
                        data, times, f0, rank=rank)
                    method_used = ("DMD（rank=%d）" % rank)
                else:
                    mode = ac.phasor_mode(data, times, f0)
                    growth = float("nan")
                    mu = 0j
                    method_used = "f0 复幅值"
                x, y = xc, yc

            k_rows, ks, ws, sd = ac.fit_wavenumber(
                mode, x, y, x[0], x[-1], yband=None, wthr=0.15)
            try:
                pl = ac.phase_localization(mode, x, y, wthr=0.15)
                k = float(pl["k_fit"])
                rows_avg = int(pl["nrows"])
            except Exception:
                k = float(k_rows)
                rows_avg = len(ks)
            Uc = 2.0 * np.pi * f0 / abs(k)
            kappa = Uc / U
            self.modal = dict(mode=mode, x=x, y=y, k=k, k_rows=k_rows,
                              k_avg=k, k_diff=float(k_rows - k),
                              Uc=Uc, kappa=kappa, sd=sd,
                              nrows=len(ks), rows_avg=rows_avg,
                              field=field, method=method_used,
                              growth=growth, mu=mu, f0=f0, Uinf=U,
                              dim=dim, key=self.key)
            self._draw_modal()
            self.nb.select(2)
            if not (0.2 <= kappa <= 1.0):
                self._say("警告：κ=%.3f 不在 0.2–1.0，可能 ROI/场选错；"
                          "优先用 ω_z，v 可能被声速度污染。" % kappa,
                          clear=False)
            if method.startswith("DMD"):
                note = ("DMD: |mu|=%.5f  growth=%.2f 1/s"
                        % (abs(mu), growth))
            elif field.startswith("p_H"):
                note = "p_H 复幅值"
            else:
                note = "f0 复幅值"
            self.md_lbl.configure(
                text=("%s / %s\nk=%.1f（平均Φ）  k_rows=%.1f±%.1f  "
                      "Uc=%.2f m/s  κ=%.3f  (rows=%d/%d)\n%s"
                      % (field, method_used, k, k_rows, sd, Uc, kappa,
                         len(ks), rows_avg, note)))
            # 分段 κ
            msg = ["κ 模态：k=%.1f（平均Φ），k_rows=%.1f，Uc=%.2f，"
                   "κ=%.3f（SD %.3f）"
                   % (k, k_rows, Uc, kappa, sd)]
            nb = 3
            edges = np.linspace(x[0], x[-1], nb + 1)
            for a, b in zip(edges[:-1], edges[1:]):
                try:
                    kk, _, _, sdd = ac.fit_wavenumber(
                        mode, x, y, a, b, yband=None, wthr=0.15)
                    uu = 2 * np.pi * f0 / abs(kk)
                    msg.append("  x=%.0f-%.0f mm: κ=%.3f"
                               % (a * 1e3, b * 1e3, uu / U))
                except Exception:
                    pass
            self._say("\n".join(msg), clear=False)
        except Exception:
            tb = traceback.format_exc(limit=4)
            self._say("κ 模态失败：\n" + tb)
            messagebox.showerror("κ 模态失败", tb)
        finally:
            self._busy = False
            self._status("就绪")

    def _draw_modal(self):
        m = self.modal
        if m is None:
            return
        mode = m["mode"]
        amp = np.abs(mode)
        ang = np.angle(mode)
        ang = np.where(amp > 0.2 * np.nanmax(amp), ang, np.nan)
        x = m["x"] * 1e3
        y = m["y"] * 1e3
        self.fig_m.clf()
        gs = self.fig_m.add_gridspec(2, 1, height_ratios=[1, 1],
                                     hspace=0.35)
        ax1 = self.fig_m.add_subplot(gs[0])
        ax2 = self.fig_m.add_subplot(gs[1])
        ext = [x[0], x[-1], y[0], y[-1]]
        im1 = ax1.imshow(amp, origin="lower", aspect="auto",
                         extent=ext, cmap=CMAP_ABS,
                         interpolation="nearest")
        self.fig_m.colorbar(im1, ax=ax1, pad=0.01, fraction=0.03)
        ax1.set_title("%s  |mode|   κ=%.3f  Uc=%.2f m/s"
                      % (m["field"], m["kappa"], m["Uc"]), fontsize=9)
        ax1.set_ylabel("y [mm]")
        im2 = ax2.imshow(ang, origin="lower", aspect="auto",
                         extent=ext, cmap=CMAP_PHASE,
                         vmin=-np.pi, vmax=np.pi,
                         interpolation="nearest")
        self.fig_m.colorbar(im2, ax=ax2, pad=0.01, fraction=0.03)
        ax2.set_title("phase [rad]   %s" % m["method"], fontsize=9)
        ax2.set_xlabel("x [mm]")
        ax2.set_ylabel("y [mm]")
        self.ax_m = ax1
        self.can_m.draw_idle()

    def save_modal(self):
        if getattr(self, "modal", None) is None:
            messagebox.showinfo("提示", "先计算 κ 模态。")
            return
        m = self.modal
        p = self._ask("kappa_modal_f%.1f.npz" % m["f0"], "npz",
                      [("NPZ", "*.npz")])
        if not p:
            return
        np.savez_compressed(
            p, mode_re=np.real(m["mode"]), mode_im=np.imag(m["mode"]),
            x=m["x"], y=m["y"], k=m["k"], Uc=m["Uc"],
            kappa=m["kappa"], sd=m["sd"], growth=m["growth"],
            mu=m["mu"], f0=m["f0"], Uinf=m["Uinf"],
            field=m["field"], method=m["method"])
        self._say("已保存 %s" % p, clear=False)

    # ================================================================ γ 定位
    def compute_gamma_loc(self):
        if self._busy:
            return
        if self.modal is None:
            messagebox.showinfo("提示", "先在第 4 节计算 κ 模态。")
            return
        if self.modal.get("key") != self.key:
            messagebox.showinfo("提示",
                                "模态不是当前快照算的，请重算 κ 模态。")
            return
        try:
            x0 = self._num(self.gl_x0_var.get(), 10.0) * 1e-3
            x1 = self._num(self.gl_x1_var.get(), 80.0) * 1e-3
            thr = float(np.clip(self._num(self.gl_thr_var.get(), 0.15),
                                0.02, 0.8))
            if x1 <= x0:
                raise ValueError("x1 必须大于 x0。")
            x = np.asarray(self.modal["x"], float)
            i0 = int(np.argmin(np.abs(x - x0)))
            i1 = int(np.argmin(np.abs(x - x1)))
            i0, i1 = min(i0, i1), max(i0, i1)
            if i1 - i0 < 10:
                raise ValueError("x 区间太窄。")
            L = self._num(self.L_var.get(), 80.0) * 1e-3
            D = self._num(self.D_var.get(), 120.0) * 1e-3
            f0 = self._num(self.f0_var.get(), 558.6)
            c = self._num(self.c_var.get(), 340.3)
            y0m = self._num(self.y_var.get(), 0.0) * 1e-3
            ref_key = {"腔底 p_A": "base_pa", "唇口 p_A": "lip_pa",
                       "唇口总压 p": "lip_p",
                       "唇口 u_a": "lip_ua"}[self.ref_var.get()]
            p_ref = None
            ref_used = self.ref_var.get()
            if self.mpt is not None and self._mpt_key == self.key:
                try:
                    p_ref = ac.reference_phasor(
                        self.mpt, self.dim_var.get(), ref_key,
                        f0=f0, c=c, L=L, D=D, y_mouth=y0m,
                        subtract_prop=bool(self.prop_var.get()))
                except Exception:
                    p_ref = None
            if p_ref is None or abs(p_ref) < 1e-12:
                # 没有 MPT 时退回时域腔底压力（不需要 MPT）
                try:
                    bs = ac.base_pressure_series(
                        self.good, L=L,
                        span_avg=bool(self.md_span_var.get())
                        if self.dim_var.get() == "3D" else False)
                    p_ref = ac.series_phasor(bs["chi"], bs["times"], f0)
                    ref_used = "腔底 p（时域）"
                except Exception:
                    p_ref = None
                    ref_used = "无（α_edge 不可用）"
            k_ref = self.modal.get("k")
            r = ac.phase_localization(
                self.modal["mode"][:, i0:i1 + 1], x[i0:i1 + 1],
                self.modal["y"], wthr=thr, k_ref=k_ref, p_ref=p_ref)
            U = self._num(self.u_var.get(), 14.88)
            c = self._num(self.c_var.get(), 340.3)
            fe = self._num(self.fe_var.get(), 0.0)
            n = int(self._num(self.n_var.get(), 5))
            kappa = self.modal.get("kappa", float("nan"))
            gam_det = float("nan")
            Rd = float("nan")
            if fe and fe > 0 and np.isfinite(kappa) and kappa > 0:
                Ma = U / c
                fa = U / (L * (Ma + 1.0 / kappa))
                Rd = fe / fa
                gam_det = float(n) / Rd - 1.0
            r["gamma_detune"] = gam_det
            r["Rd"] = Rd
            r["n"] = n
            self.gamma_loc = r
            self._draw_gamma_loc()
            self.nb.select(3)
            xs = r["x"]
            gc = r["gamma_cum"]
            edges = np.linspace(xs[0], xs[-1], 4)
            gv = np.interp(edges, xs, gc)
            bins = np.diff(gv)
            extra = ""
            if np.isfinite(r["phi_lip"]):
                extra = ("\n模态(参考=%s): φ_lip=%.0f°  φ_edge=%.0f°  "
                         "α_edge=%.3f  k_fit−k_used=%.1f"
                         % (ref_used, np.rad2deg(r["phi_lip"]),
                            np.rad2deg(r["phi_edge"]),
                            r["alpha_edge_loc"], r["k_diff"]))
            if np.isfinite(r.get("gamma_detune", np.nan)):
                extra += ("\nγ_detune=%.3f（R_d=%.2f, n=%d）"
                          % (r["gamma_detune"], r["Rd"], r["n"]))
            if self.res is not None:
                extra += ("\nq_H 账本: φ_rec=%.0f° α_edge=%.3f α_eff=%.3f"
                          % (np.rad2deg(self.res["phi_rec"]),
                             self.res["alpha_edge"],
                             self.res["alpha_eff"]))
            self.gl_lbl.configure(text=(
                "γ_total=%.3f（%.0f°）  peak x=%.1f mm  rows=%d\n"
                "分段 Δγ: %.0f–%.0f: %.3f | %.0f–%.0f: %.3f | "
                "%.0f–%.0f: %.3f%s"
                % (r["gamma_total"], r["gamma_total"] * 360,
                   r["x_peak"] * 1e3, r["nrows"],
                   edges[0] * 1e3, edges[1] * 1e3, bins[0],
                   edges[1] * 1e3, edges[2] * 1e3, bins[1],
                   edges[2] * 1e3, edges[3] * 1e3, bins[2], extra)))
            self._say("γ 定位：γ_total=%.3f，peak x=%.1f mm，"
                      "γ' 峰=%.4f /m"
                      % (r["gamma_total"], r["x_peak"] * 1e3,
                         r["gl_peak"]), clear=False)
        except Exception:
            tb = traceback.format_exc(limit=4)
            self._say("γ 定位失败：\n" + tb)
            messagebox.showerror("γ 定位失败", tb)

    def _draw_gamma_loc(self):
        r = self.gamma_loc
        if r is None:
            return
        x = r["x"] * 1e3
        self.fig_g.clf()
        gs = self.fig_g.add_gridspec(5, 1, height_ratios=[1, 1, 1, 1, 1],
                                     hspace=0.55)
        axs = [self.fig_g.add_subplot(gs[i]) for i in range(5)]
        for ax in axs:
            ax.set_facecolor(SURF)
            ax.grid(color=GRID, lw=0.6)
        axs[0].plot(x, r["amp"], color=COL_A, lw=1.6)
        axs[0].set_ylabel("|ω̂|")
        axs[0].set_title("模态幅值（核心行加权）   γ_total=%.3f"
                         % r["gamma_total"], fontsize=9)
        axs[1].plot(x, r["phi"], color=INK1, lw=1.4, label="Φ(x)")
        axs[1].plot(x, r["k"] * (r["x"] - r["x"][0]), "--",
                    color=COL_B, lw=1.0, label="k̄ 线性")
        axs[1].set_ylabel("Φ [rad]")
        axs[1].legend(loc="best", fontsize=7, frameon=False)
        axs[2].plot(x, r["k_loc"], color=COL_C, lw=1.4,
                    label="k_loc")
        axs[2].axhline(r["k"], color=MUTED, ls="--", lw=1.0,
                       label="k=%.1f（fit %.1f）" % (r["k"],
                                                    r["k_fit"]))
        axs[2].set_ylabel("k [rad/m]")
        axs[2].legend(loc="best", fontsize=7, frameon=False)
        axs[3].plot(x, r["gamma_loc"], color=COL_B, lw=1.4)
        axs[3].axhline(0, color=INK1, lw=0.8)
        axs[3].axvline(r["x_peak"] * 1e3, color=COL_A, ls=":", lw=1.0)
        axs[3].set_ylabel("γ'(x) [1/m]")
        axs[3].set_title("γ 密度：峰在 x=%.1f mm" %
                         (r["x_peak"] * 1e3), fontsize=8)
        axs[4].plot(x, r["gamma_cum"], color=INK1, lw=1.8)
        axs[4].axhline(0, color=GRID, lw=0.8)
        axs[4].set_ylabel("γ_cum")
        axs[4].set_xlabel("x [mm]")
        self.ax_g = axs[0]
        self.can_g.draw_idle()

    def save_gamma_loc(self):
        if getattr(self, "gamma_loc", None) is None:
            messagebox.showinfo("提示", "先计算 γ 定位。")
            return
        r = self.gamma_loc
        p = self._ask("gamma_loc_f%.1f.csv" % self.modal["f0"], "csv",
                      [("CSV", "*.csv")])
        if not p:
            return
        with open(p, "w", encoding="utf-8", newline="\n") as fh:
            fh.write("# gamma localization | gamma_total=%.6f | "
                     "peak_x=%.6f m | kbar=%.6f | rows=%d\n"
                     % (r["gamma_total"], r["x_peak"], r["k"],
                        r["nrows"]))
            fh.write("x_mm,amp,phi_rad,k_loc,gamma_loc,gamma_cum\n")
            np.savetxt(fh, np.column_stack([
                r["x"] * 1e3, r["amp"], r["phi"], r["k_loc"],
                r["gamma_loc"], r["gamma_cum"]]),
                delimiter=",", fmt="%.9g", comments="")
        self._say("已保存 %s" % p, clear=False)

    # ================================================================ 边缘力
    def compute_edge(self):
        if self._busy:
            return
        if self.good is None:
            messagebox.showinfo("提示", "先读取快照。")
            return
        try:
            L = self._num(self.L_var.get(), 80.0) * 1e-3
            delta = max(1e-4, self._num(self.ef_delta_var.get(), 4.0)
                        * 1e-3)
            f0 = self._num(self.f0_var.get(), 558.6)
            span = bool(self.ef_span_var.get())
            ef = ac.edge_force_series(self.good, L=L, delta=delta,
                                      span_avg=span)
            Fhat = ac.series_phasor(ef["F"], ef["times"], f0)
            bs = ac.base_pressure_series(self.good, L=L, span_avg=span)
            chi_hat = ac.series_phasor(bs["chi"], bs["times"], f0)
            phi_Fchi = float(np.angle(Fhat * np.conj(chi_hat)))
            ph_mode = float("nan")
            alpha_emit = float("nan")
            zc = None
            if self.modal is not None and self.modal.get("key") == self.key:
                mode = self.modal["mode"]
                xm = np.asarray(self.modal["x"], float)
                msk = xm >= xm[-1] - 0.004
                if msk.sum() >= 2:
                    Ms = mode[:, msk]
                    ws = np.abs(Ms) ** 2
                    zs = Ms / np.maximum(np.abs(Ms), 1e-30)
                    zr = np.nansum(ws * zs, axis=1) / np.maximum(
                        np.nansum(ws, axis=1), 1e-30)
                    zc = np.nansum(np.nansum(ws, axis=1) * zr) / max(
                        np.nansum(ws), 1e-30)
                    ph_mode = float(np.angle(zc))
                    alpha_emit = float(ac._wrap_half(
                        np.angle(Fhat * np.conj(zc)) / (2 * np.pi)))
            phi_Fw = (float(ac._wrap_pi(np.angle(Fhat * np.conj(zc))))
                      if zc is not None else float("nan"))
            # 扣掉 f0 声学部分（用 MPT 的 p_A 在同一区域积分）
            FH = Fhat
            FA = 0j
            phi_Fw_h = float("nan")
            alpha_emit_h = float("nan")
            if self.mpt is not None and self._mpt_key == self.key:
                try:
                    gu = np.asarray(self.good[0]["gu"], float)
                    idn = (gu >= L) & (gu <= L + delta)
                    icv = (gu >= L - delta) & (gu < L)
                    pa = np.asarray(self.mpt["pa"])
                    if pa.ndim == 3:
                        with warnings.catch_warnings():
                            warnings.simplefilter("ignore", RuntimeWarning)
                            pa = np.nanmean(pa, axis=2)
                    pA_up = np.nanmean(pa[ef["jup"], idn])
                    pA_dn = np.nanmean(pa[ef["jdn"], icv])
                    FA = complex(pA_dn - pA_up)
                    FH = Fhat - FA
                    if zc is not None:
                        phi_Fw_h = float(ac._wrap_pi(
                            np.angle(FH * np.conj(zc))))
                        alpha_emit_h = float(ac._wrap_half(
                            phi_Fw_h / (2 * np.pi)))
                except Exception:
                    pass
            ef.update(Fhat=Fhat, FH=FH, FA=FA, chi_hat=chi_hat,
                      phi_Fchi=phi_Fchi,
                      phi_Fomega=phi_Fw, alpha_emit=alpha_emit,
                      phi_Fomega_h=phi_Fw_h,
                      alpha_emit_h=alpha_emit_h)
            self.edge = ef
            self._draw_edge()
            self.nb.select(4)
            txt = ("|F|=%.3g Pa  ∠F=%.0f°  φ_Fχ=%.0f°"
                   % (abs(Fhat), np.rad2deg(np.angle(Fhat)),
                      np.rad2deg(phi_Fchi)))
            if np.isfinite(alpha_emit):
                txt += ("\nφ_Fω=%.0f°  α_emit=%.3f"
                        % (np.rad2deg(ef["phi_Fomega"]), alpha_emit))
                if np.isfinite(ef.get("alpha_emit_h", np.nan)):
                    txt += ("\n|F_H|=%.3g Pa  φ_Fω_h=%.0f°  "
                            "α_emit_h=%.3f"
                            % (abs(ef["FH"]),
                               np.rad2deg(ef["phi_Fomega_h"]),
                               ef["alpha_emit_h"]))
                if self.gamma_loc is not None:
                    txt += ("  [模态 α_edge=%.3f，仅对照]" %
                            self.gamma_loc["alpha_edge_loc"])
                if self.res is not None:
                    a_use = (ef["alpha_emit_h"]
                             if np.isfinite(ef.get("alpha_emit_h",
                                                   np.nan)) else alpha_emit)
                    # 闭合必须用 q_H 账本的 α_edge（与 α_eff 同场/同参考）
                    resid = (self.res["alpha_eff"] -
                             self.res["alpha_edge"] - a_use)
                    txt += ("\n闭合(q_H): α_eff−α_edge−α_emit=%.3f"
                            % resid)
                elif self.gamma_loc is not None:
                    a_use = alpha_emit
                    resid = (self.res["alpha_eff"]
                             if self.res is not None else float("nan"))
                    txt += "\n（先算 α 才能用 q_H α_edge 闭合）"
            self.ef_lbl.configure(text=txt)
            self._say("边缘力：|F|=%.3g Pa，φ_Fχ=%.0f°，α_emit=%.3f"
                      % (abs(Fhat), np.rad2deg(phi_Fchi), alpha_emit),
                      clear=False)
        except Exception:
            tb = traceback.format_exc(limit=4)
            self._say("边缘力失败：\n" + tb)
            messagebox.showerror("边缘力失败", tb)

    def _draw_edge(self):
        ef = self.edge
        if ef is None:
            return
        t = np.asarray(ef["times"], float)
        t = (t - t[0]) * 1e3
        F = np.asarray(ef["F"], float)
        # 参考时域：用复幅值重建 χ(t) 仅供相位示意
        om = 2 * np.pi * self._num(self.f0_var.get(), 558.6)
        chi_t = np.real(ef["chi_hat"] * np.exp(1j * om *
                                               (np.asarray(ef["times"], float)
                                                - ef["times"][0])))
        self.fig_e.clf()
        gs = self.fig_e.add_gridspec(2, 1, height_ratios=[1.3, 1],
                                     hspace=0.45)
        ax1 = self.fig_e.add_subplot(gs[0])
        ax2 = self.fig_e.add_subplot(gs[1])
        for ax in (ax1, ax2):
            ax.set_facecolor(SURF)
            ax.grid(color=GRID, lw=0.6)
        m = max(np.nanmax(np.abs(F)), 1e-30)
        ax1.plot(t, F / m, color=COL_A, lw=1.2, label="F_edge")
        ax1.plot(t, chi_t / max(np.nanmax(np.abs(chi_t)), 1e-30),
                 color=COL_B, lw=1.0, label="χ(t)")
        ax1.set_xlabel("t [ms]")
        ax1.set_ylabel("归一化")
        ax1.legend(loc="best", fontsize=7, frameon=False)
        ax1.set_title("边缘非定常力与腔底压力   f0=%.1f Hz"
                      % self._num(self.f0_var.get(), 558.6), fontsize=9)
        labs, vals = ["φ_Fχ"], [np.rad2deg(ef["phi_Fchi"])]
        if np.isfinite(ef.get("phi_Fomega", np.nan)):
            labs.append("φ_Fω")
            vals.append(np.rad2deg(ef["phi_Fomega"]))
        ax2.bar(labs, vals, color=[COL_B, COL_C][:len(labs)], width=0.5)
        for i, v in enumerate(vals):
            ax2.text(i, v, "%.0f°" % v, ha="center",
                     va="bottom" if v >= 0 else "top", fontsize=8)
        ax2.axhline(0, color=INK1, lw=0.8)
        ax2.set_ylabel("相位 [°]")
        ax2.set_title("边缘相位", fontsize=8)
        self.ax_e = ax1
        self.can_e.draw_idle()

    def save_edge(self):
        if getattr(self, "edge", None) is None:
            messagebox.showinfo("提示", "先计算边缘力。")
            return
        ef = self.edge
        p = self._ask("edge_force_f%.1f.csv"
                      % self._num(self.f0_var.get(), 558.6), "csv",
                      [("CSV", "*.csv")])
        if not p:
            return
        with open(p, "w", encoding="utf-8", newline="\n") as fh:
            fh.write("# edge force | |F|=%.6g Pa | phi_Fchi=%.6f rad | "
                     "phi_Fomega=%.6f rad | alpha_emit=%.6f\n"
                     % (abs(ef["Fhat"]), ef["phi_Fchi"],
                        ef.get("phi_Fomega", np.nan),
                        ef.get("alpha_emit", np.nan)))
            fh.write("t_s,F_Pa,chi_hat_re,chi_hat_im\n")
            np.savetxt(fh, np.column_stack([
                ef["times"], ef["F"],
                np.full(len(ef["F"]), ef["chi_hat"].real),
                np.full(len(ef["F"]), ef["chi_hat"].imag)]),
                delimiter=",", fmt="%.9g", comments="")
        self._say("已保存 %s" % p, clear=False)

    # ================================================================ 导出
    def _ask(self, name, ext, types):
        return filedialog.asksaveasfilename(
            initialfile=name, defaultextension="." + ext, filetypes=types)

    def save_csv(self):
        r = self.res
        if r is None:
            messagebox.showinfo("提示", "先计算 α。")
            return
        p = self._ask("alpha_qH_f%.1f.csv" % r["f0"], "csv",
                      [("CSV", "*.csv")])
        if not p:
            return
        with open(p, "w", encoding="utf-8", newline="\n") as fh:
            fh.write("# alpha ledger | f0=%.6f | U=%.4f | c=%.4f | "
                     "L=%.6f | kappa=%.6f | phi_rec=%.6f | "
                     "phi_form=%.6f | phi_dist=%.6f | alpha_edge=%.6f | "
                     "alpha_eff=%.6f\n"
                     % (r["f0"], r["Uinf"], r["c"], r["L"], r["kappa"],
                        r["phi_rec"], r["phi_form"], r["phi_dist"],
                        r["alpha_edge"], r["alpha_eff"]))
            fh.write("x_mm,qH_abs,qH_phase_rad,Uc_local_mps\n")
            np.savetxt(fh, np.column_stack([
                r["x"] * 1e3, r["amp"], r["phi"], r["Uc_loc"]]),
                delimiter=",", fmt="%.9g", comments="")
        self._say("已保存 %s" % p, clear=False)

    def save_npz(self):
        r = self.res
        if r is None:
            messagebox.showinfo("提示", "先计算 α。")
            return
        p = self._ask("alpha_f%.1f.npz" % r["f0"], "npz",
                      [("NPZ", "*.npz")])
        if not p:
            return
        np.savez_compressed(
            p, x=r["x"], qH_re=np.real(r["qH"]), qH_im=np.imag(r["qH"]),
            phi=r["phi"], Uc_loc=r["Uc_loc"],
            kappa=r["kappa"], Uc=r["Uc"], phi_rec=r["phi_rec"],
            phi_form=r["phi_form"], phi_dist=r["phi_dist"],
            alpha_edge=r["alpha_edge"], alpha_net=r["alpha_net"],
            alpha_eff=r["alpha_eff"], closure=r.get("closure", np.nan),
            n=r["n"], Rd=r["Rd"],
            gamma=r["gamma"], f0=r["f0"], Uinf=r["Uinf"], c=r["c"],
            L=r["L"], p_ref=r["p_ref"])
        self._say("已保存 %s" % p, clear=False)

    def destroy(self):
        for fn in (mc.shutdown_pool, hc.shutdown_pool):
            try:
                fn()
            except Exception:
                pass
        super().destroy()


def selftest():
    import contextlib
    import io
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        ok = ac.selftest()
    txt = buf.getvalue()
    try:
        print(txt)
    except Exception:
        pass
    base = (os.path.dirname(os.path.abspath(sys.executable))
            if getattr(sys, "frozen", False) else HERE)
    try:
        with open(os.path.join(base, "ALPHA_selftest.log"), "w",
                  encoding="utf-8", newline="\n") as fh:
            fh.write(txt)
    except Exception:
        pass
    return ok


def _install_exchook():
    def hook(etype, exc, tb):
        txt = "".join(traceback.format_exception(etype, exc, tb))
        base = (os.path.dirname(os.path.abspath(sys.executable))
                if getattr(sys, "frozen", False) else HERE)
        try:
            with open(os.path.join(base, "ALPHA_error.log"), "w",
                      encoding="utf-8", newline="\n") as fh:
                fh.write(txt)
        except Exception:
            pass
        try:
            messagebox.showerror("PyFRAlpha 错误", txt[-3000:])
        except Exception:
            pass
    sys.excepthook = hook


def smoke(sol=None, mesh=None):
    """小网格真实数据冒烟测试（验证打包后进程池与计算链）。"""
    import contextlib
    import glob
    import io
    buf = io.StringIO()
    ok = True
    try:
        with contextlib.redirect_stdout(buf):
            sol = os.path.abspath(sol)
            folder = os.path.dirname(sol)
            files = sorted(glob.glob(os.path.join(folder, "*.pyfrs")))[:8]
            print("files:", len(files))
            if len(files) < 4:
                raise ValueError("smoke 需要至少 4 个快照")
            m = hc.PyFRMesh(mesh)
            meta = hc.PyFRSolution(sol, m)
            p2 = dict(pos=0.03, h=1e-3, nx=40, ny=40,
                      bounds=(-0.01, 0.09, -0.13, 0.01), method="idw",
                      mask=True, positions=None)
            jobs = [dict(path=f, **p2) for f in files]
            res = hc.map_jobs(jobs, mesh=meta, mesh_path=m.path, nproc=2)
            good = sorted([r for r in res if r and r.get("ok")],
                          key=lambda r: r["t"])
            print("2D snapshots:", len(good))
            mpt = mc.compute_mpt(good, 558.6)
            r = ac.compute_from_mpt(mpt, 558.6, 14.88, 340.3, 0.08, 0.12,
                                    dim="2D", ref="lip_ua")
            print("2D kappa=%.3f alpha_edge=%.3f alpha_eff=%.3f"
                  % (r["kappa"], r["alpha_edge"],
                     ac.alpha_eff(5, 558.6, 0.08, 14.88, 340.3,
                                  r["kappa"])))
            # 模态法 κ（ω_z，DMD）
            data, tt, xx, yy = ac.slice_series(good, "wz", dim="2D")
            i0 = int(np.argmin(np.abs(xx - 0.02)))
            i1 = int(np.argmin(np.abs(xx - 0.075)))
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                ee = np.nanmean(np.abs(data[:, :, i0:i1 + 1]) ** 2,
                               axis=(0, 2))
            jm = int(np.nanargmax(ee))
            j0 = int(np.argmin(np.abs(yy - (yy[jm] - 0.012))))
            j1 = int(np.argmin(np.abs(yy - (yy[jm] + 0.012))))
            dc = data[:, j0:j1 + 1, i0:i1 + 1]
            md, mu, om_, gr, ki = ac.dmd_mode(dc, tt, 558.6,
                                              rank=min(6, len(tt) - 2))
            kk, _, _, sdd = ac.fit_wavenumber(
                md, xx[i0:i1 + 1], yy[j0:j1 + 1], xx[i0], xx[i1],
                yband=None, wthr=0.15)
            Um = 2 * np.pi * 558.6 / abs(kk)
            print("2D modal wz DMD: Uc=%.2f kappa=%.3f sd=%.1f"
                  % (Um, Um / 14.88, sdd))
            gl = ac.phase_localization(md, xx[i0:i1 + 1],
                                       yy[j0:j1 + 1], wthr=0.15)
            print("2D gamma loc: total=%.3f peak=%.1f mm"
                  % (gl["gamma_total"], gl["x_peak"] * 1e3))
            ef = ac.edge_force_series(good, L=0.08, delta=0.004)
            Fh = ac.series_phasor(ef["F"], ef["times"], 558.6)
            print("2D edge force: |F|=%.3g Pa phase=%.0f deg"
                  % (abs(Fh), np.rad2deg(np.angle(Fh))))
            p3 = dict(nx=30, ny=36, nz=10,
                      bounds=(-0.01, 0.09, -0.13, 0.01, 0.0, 0.06),
                      method="idw", mask=True)
            jobs3 = [dict(path=f, **p3) for f in files]
            res3 = mc.map_jobs(jobs3, mesh=meta, mesh_path=m.path,
                               nproc=2, job_fn=m3.volume_job)
            good3 = sorted([r for r in res3 if r and r.get("ok")],
                           key=lambda r: r["t"])
            print("3D snapshots:", len(good3))
            mpt3 = m3.compute_mpt3d(good3, 558.6)
            r3 = ac.compute_from_mpt(mpt3, 558.6, 14.88, 340.3, 0.08,
                                     0.12, dim="3D", ref="lip_ua")
            print("3D kappa=%.3f alpha_edge=%.3f alpha_eff=%.3f"
                  % (r3["kappa"], r3["alpha_edge"],
                     ac.alpha_eff(5, 558.6, 0.08, 14.88, 340.3,
                                  r3["kappa"])))
    except Exception:
        ok = False
        buf.write("\n" + traceback.format_exc())
    txt = buf.getvalue()
    try:
        print(txt)
    except Exception:
        pass
    base = (os.path.dirname(os.path.abspath(sys.executable))
            if getattr(sys, "frozen", False) else HERE)
    try:
        with open(os.path.join(base, "ALPHA_smoke.log"), "w",
                  encoding="utf-8", newline="\n") as fh:
            fh.write(txt)
    except Exception:
        pass
    return ok


def main():
    mp.freeze_support()
    _install_exchook()
    ap = argparse.ArgumentParser()
    ap.add_argument("--sol", default=None)
    ap.add_argument("--mesh", default=None)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    a, _ = ap.parse_known_args()
    if a.selftest:
        sys.exit(0 if selftest() else 1)
    if a.smoke:
        if not a.sol or not a.mesh:
            print("--smoke 需要 --sol 和 --mesh")
            sys.exit(2)
        sys.exit(0 if smoke(a.sol, a.mesh) else 1)
    app = App(a.sol, a.mesh)
    app.mainloop()


if __name__ == "__main__":
    main()
