# -*- coding: utf-8 -*-
"""
mpt3d_gui.py —— 三维 Doak MPT（线性频域）压力分解界面

与二维版相同的方法，但在完整三维盒子里：
  · 取 x/y/z 范围内的所有 DG 解点，插值到 nx×ny×nz 网格；
  · f0 的 ρ̂、p̂；
  · 三维 Poisson：∇²ψ̂=iωρ̂，p̂_A=iωψ̂，p̂_H=p̂−p̂_A。
显示任意 z / y / x 切片；导出 3D VTU/NPZ。

用法：python mpt3d_gui.py [--sol ...] [--mesh ...]
      python mpt3d_gui.py --selftest
"""

import argparse
import glob
import multiprocessing as mp
import os
import sys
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
from tkinter import ttk, filedialog, messagebox, simpledialog

import mpt_core as m2
import mpt3d_core as m3

SURF, INK1, INK2, MUTED, GRID = (
    "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9")
CMAP_SIGNED = LinearSegmentedColormap.from_list(
    "bwo", ["#2a78d6", SURF, "#eb6834"], N=256)
CMAP_ABS = matplotlib.colormaps["viridis"]
CMAP_PHASE = matplotlib.colormaps["twilight"]


class ScrollFrame(ttk.Frame):
    def __init__(self, master, width=410, **kw):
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
        self.title("压力分解 MPT 3D（Doak 线性频域）")
        self.geometry("1560x920+30+20")
        self.minsize(1200, 740)
        try:
            self.configure(background=SURF)
            ttk.Style(self).theme_use("vista")
        except Exception:
            pass

        self.mesh = None
        self.meta = None
        self.folder = ""
        self.files = []
        self.res = None
        self.fig14_res = None
        self._cache = None
        self._busy = False
        self._cancel = False
        self._last_ui = 0.0
        self._im = None
        self._cbar = None

        left = ScrollFrame(self, width=410)
        left.pack(side="left", fill="y", padx=(6, 0), pady=6)
        right = ttk.Frame(self)
        right.pack(side="left", fill="both", expand=True, padx=6, pady=6)
        self._build_status(right)
        self._build_display(right)
        self._build_controls(left.inner)

        self.sol_var.set(sol or "")
        self.mesh_var.set(mesh or "")
        self._say("选择 .pyfrs → 读取流场 → 计算 MPT 3D。")
        if sol:
            self.after(250, self.load_flow)

    # ============================================================ 控件
    def _build_controls(self, par):
        f1 = ttk.LabelFrame(par, text=" 1. 流场数据 ")
        f1.pack(fill="x", padx=4, pady=(4, 6))
        self.sol_var = tk.StringVar()
        self.mesh_var = tk.StringVar()
        for r, (lab, var, cmd) in enumerate((
                ("解文件 .pyfrs", self.sol_var, self.choose_sol),
                ("网格 .pyfrm", self.mesh_var, self.choose_mesh))):
            ttk.Label(f1, text=lab).grid(row=2 * r, column=0, sticky="w",
                                         padx=6, pady=(6 if r == 0 else 3, 0))
            ttk.Entry(f1, textvariable=var, width=40).grid(
                row=2 * r + 1, column=0, columnspan=2, sticky="we",
                padx=6, pady=(2, 0))
            ttk.Button(f1, text="浏览…", width=8, command=cmd).grid(
                row=2 * r + 1, column=2, padx=(0, 6), pady=(2, 0))
        row = ttk.Frame(f1)
        row.grid(row=4, column=0, columnspan=3, sticky="we", padx=6,
                 pady=(8, 6))
        ttk.Button(row, text="读取流场", width=11,
                   command=self.load_flow).pack(side="left")
        ttk.Button(row, text="快照数", width=8,
                   command=self.refresh_files).pack(side="left", padx=4)
        self.nfile_lbl = ttk.Label(f1, text="", foreground=MUTED)
        self.nfile_lbl.grid(row=5, column=0, columnspan=3, sticky="w",
                            padx=6, pady=(0, 6))
        f1.columnconfigure(0, weight=1)
        f1.columnconfigure(1, weight=1)

        f2 = ttk.LabelFrame(par, text=" 2. 三维盒子与网格 ")
        f2.pack(fill="x", padx=4, pady=6)
        self.bounds_var = {}
        for k, lab in (("xmin", "x min [mm]"), ("xmax", "x max [mm]"),
                       ("ymin", "y min [mm]"), ("ymax", "y max [mm]"),
                       ("zmin", "z min [mm]"), ("zmax", "z max [mm]")):
            self.bounds_var[k] = tk.StringVar()
            rr = ttk.Frame(f2)
            rr.pack(fill="x", padx=6, pady=1)
            ttk.Label(rr, text=lab, width=12).pack(side="left")
            ttk.Entry(rr, textvariable=self.bounds_var[k], width=14).pack(
                side="left", padx=4)
        r = ttk.Frame(f2)
        r.pack(fill="x", padx=6, pady=(4, 2))
        ttk.Label(r, text="nx").pack(side="left")
        self.nx_var = tk.StringVar(value="120")
        ttk.Entry(r, textvariable=self.nx_var, width=6).pack(side="left",
                                                             padx=3)
        ttk.Label(r, text="ny").pack(side="left", padx=(8, 0))
        self.ny_var = tk.StringVar(value="120")
        ttk.Entry(r, textvariable=self.ny_var, width=6).pack(side="left",
                                                             padx=3)
        ttk.Label(r, text="nz").pack(side="left", padx=(8, 0))
        self.nz_var = tk.StringVar(value="40")
        ttk.Entry(r, textvariable=self.nz_var, width=6).pack(side="left",
                                                             padx=3)
        ttk.Label(r, text="插值").pack(side="left", padx=(8, 0))
        self.interp_var = tk.StringVar(value="3D-IDW")
        ttk.Combobox(r, textvariable=self.interp_var, width=10,
                     state="readonly",
                     values=["3D-IDW", "最近"]).pack(side="left", padx=3)
        br = ttk.Frame(f2)
        br.pack(fill="x", padx=6, pady=(3, 0))
        ttk.Button(br, text="聚焦腔体", width=9,
                   command=self._focus_cavity).pack(side="left")
        self.res_lbl = ttk.Label(f2, text="", foreground=MUTED)
        self.res_lbl.pack(anchor="w", padx=6, pady=(2, 0))
        self.mask_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(f2, text="屏蔽腔外固体（y<0 且腔外为 NaN）",
                        variable=self.mask_var).pack(anchor="w", padx=6,
                                                     pady=(2, 6))
        for v in (self.nx_var, self.ny_var, self.nz_var,
                  *self.bounds_var.values()):
            v.trace_add("write", lambda *a: self._update_res())

        f3 = ttk.LabelFrame(par, text=" 3. MPT 设置 ")
        f3.pack(fill="x", padx=4, pady=6)
        r = ttk.Frame(f3)
        r.pack(fill="x", padx=6, pady=(6, 2))
        ttk.Label(r, text="f0 [Hz]").pack(side="left")
        self.f0_var = tk.StringVar(value="554.9")
        self.f0_cb = ttk.Combobox(r, textvariable=self.f0_var, width=10)
        self.f0_cb.pack(side="left", padx=4)
        ttk.Button(r, text="流场谱峰", width=9,
                   command=self.auto_f0).pack(side="left")
        r = ttk.Frame(f3)
        r.pack(fill="x", padx=6, pady=2)
        ttk.Label(r, text="c0 [m/s]").pack(side="left")
        self.c_var = tk.StringVar(value="343")
        ttk.Entry(r, textvariable=self.c_var, width=7).pack(side="left",
                                                            padx=4)
        ttk.Label(r, text="ρ0 [kg/m³]").pack(side="left", padx=(8, 0))
        self.rho_var = tk.StringVar(value="1.225")
        ttk.Entry(r, textvariable=self.rho_var, width=7).pack(side="left",
                                                             padx=4)
        r = ttk.Frame(f3)
        r.pack(fill="x", padx=6, pady=2)
        ttk.Label(r, text="顶部边界").pack(side="left")
        self.bc_var = tk.StringVar(value="无反射（Sommerfeld）")
        ttk.Combobox(
            r, textvariable=self.bc_var, width=32, state="readonly",
            values=["p_A=0（开口）", "全 Neumann（封闭）",
                    "无反射（Sommerfeld）",
                    "远场 Neumann + 入口 Dirichlet（文献）"]).pack(
            side="left", padx=4)
        r = ttk.Frame(f3)
        r.pack(fill="x", padx=6, pady=2)
        ttk.Label(r, text="MPT 方法").pack(side="left")
        self.method_var = tk.StringVar(value="完整线性（S_H+S_A）")
        ttk.Combobox(
            r, textvariable=self.method_var, width=22, state="readonly",
            values=["完整线性（S_H+S_A）", "密度源（快速）"]).pack(
            side="left", padx=4)
        ttk.Label(f3, text="顶部 Dirichlet 或一阶 Sommerfeld 无反射；"
                           "其余外边界/固体壁面 Neumann。\n"
                           "完整线性多解 ψ_A 与 S_H/S_A 的 Poisson，约慢 3–4 倍。",
                  foreground=MUTED).pack(anchor="w", padx=6, pady=(0, 4))

        f4 = ttk.LabelFrame(par, text=" 4. 计算 ")
        f4.pack(fill="x", padx=4, pady=6)
        ttk.Button(f4, text="计算 MPT 3D", width=20,
                   command=self.compute).pack(pady=(6, 3))
        self.info_lbl = ttk.Label(f4, text="", foreground=INK2,
                                  wraplength=390, justify="left")
        self.info_lbl.pack(anchor="w", padx=6, pady=(0, 6))

        f5 = ttk.LabelFrame(par, text=" 5. 相位同步（口部 v ↔ 腔底 χ） ")
        f5.pack(fill="x", padx=4, pady=6)
        r5 = ttk.Frame(f5)
        r5.pack(fill="x", padx=6, pady=(6, 2))
        ttk.Label(r5, text="口部 y [mm]").pack(side="left")
        self.ps_y_var = tk.StringVar(value="0")
        ttk.Entry(r5, textvariable=self.ps_y_var, width=7).pack(
            side="left", padx=3)
        ttk.Label(r5, text="参考 χ").pack(side="left", padx=(8, 0))
        self.ps_ref_var = tk.StringVar(value="腔底 p_A")
        ttk.Combobox(r5, textvariable=self.ps_ref_var, width=11,
                     state="readonly",
                     values=["腔底 p_A", "腔底总压 p"]).pack(side="left",
                                                           padx=3)
        self.ps_span_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(f5, text="展向平均 v̂",
                        variable=self.ps_span_var).pack(anchor="w", padx=6,
                                                        pady=2)
        r5b = ttk.Frame(f5)
        r5b.pack(fill="x", padx=6, pady=(2, 6))
        ttk.Button(r5b, text="计算/更新", width=10,
                   command=self.compute_phase_sync).pack(side="left")
        ttk.Button(r5b, text="导出 CSV", width=9,
                   command=self.save_phase_sync).pack(side="left", padx=4)
        self.ps_lbl = ttk.Label(f5, text="", foreground=MUTED,
                                wraplength=390, justify="left",
                                font=("Consolas", 8))
        self.ps_lbl.pack(anchor="w", padx=6, pady=(0, 4))

        f6 = ttk.LabelFrame(par, text=" 6. 口部质量流率（ṁ_A / ṁ_H） ")
        f6.pack(fill="x", padx=4, pady=6)
        r6 = ttk.Frame(f6)
        r6.pack(fill="x", padx=6, pady=(6, 2))
        ttk.Label(r6, text="口部 y [mm]").pack(side="left")
        self.mf_y_var = tk.StringVar(value="0")
        ttk.Entry(r6, textvariable=self.mf_y_var, width=7).pack(
            side="left", padx=3)
        ttk.Label(r6, text="参考 χ").pack(side="left", padx=(8, 0))
        self.mf_ref_var = tk.StringVar(value="腔底 p_A")
        ttk.Combobox(r6, textvariable=self.mf_ref_var, width=11,
                     state="readonly",
                     values=["腔底 p_A", "腔底总压 p"]).pack(side="left",
                                                           padx=3)
        r6b = ttk.Frame(f6)
        r6b.pack(fill="x", padx=6, pady=(2, 6))
        ttk.Button(r6b, text="计算/更新", width=10,
                   command=self.compute_mouth_flux).pack(side="left")
        ttk.Button(r6b, text="导出 NPZ", width=9,
                   command=self.save_mouth_flux).pack(side="left", padx=4)
        self.mf_lbl = ttk.Label(f6, text="", foreground=MUTED,
                                wraplength=390, justify="left",
                                font=("Consolas", 8))
        self.mf_lbl.pack(anchor="w", padx=6, pady=(0, 4))

        f7 = ttk.LabelFrame(par, text=" 7. Fig.14 多频相位（f1/f2/f3） ")
        f7.pack(fill="x", padx=4, pady=6)
        r7 = ttk.Frame(f7)
        r7.pack(fill="x", padx=6, pady=(6, 2))
        ttk.Label(r7, text="口部 y [mm]").pack(side="left")
        self.f14_y_var = tk.StringVar(value="0")
        ttk.Entry(r7, textvariable=self.f14_y_var, width=6).pack(
            side="left", padx=3)
        ttk.Label(r7, text="参考 χ").pack(side="left", padx=(8, 0))
        self.f14_ref_var = tk.StringVar(value="腔底总压 p（快）")
        ttk.Combobox(r7, textvariable=self.f14_ref_var, width=15,
                     state="readonly",
                     values=["腔底总压 p（快）",
                             "腔底 p_A（逐频 MPT，慢）"]).pack(
            side="left", padx=3)
        self.f14_span_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(f7, text="展向平均 v̂",
                        variable=self.f14_span_var).pack(anchor="w", padx=6,
                                                        pady=2)
        r7b = ttk.Frame(f7)
        r7b.pack(fill="x", padx=6, pady=2)
        for lab, var, default in (("f1", "f14_f1_var", "554.9"),
                                  ("f2", "f14_f2_var", "1109.8"),
                                  ("f3", "f14_f3_var", "1664.7")):
            setattr(self, var, tk.StringVar(value=default))
            ttk.Label(r7b, text=lab + " [Hz]").pack(side="left")
            ttk.Entry(r7b, textvariable=getattr(self, var), width=8).pack(
                side="left", padx=(2, 8))
        r7c = ttk.Frame(f7)
        r7c.pack(fill="x", padx=6, pady=(2, 6))
        ttk.Button(r7c, text="按 f0 谐波填充", width=13,
                   command=self.fill_f14_harmonics).pack(side="left")
        ttk.Button(r7c, text="计算/更新", width=10,
                   command=self.compute_fig14).pack(side="left", padx=4)
        ttk.Button(r7c, text="导出 CSV", width=9,
                   command=self.save_fig14).pack(side="left")
        self.f14_lbl = ttk.Label(f7, text="", foreground=MUTED,
                                 wraplength=390, justify="left",
                                 font=("Consolas", 8))
        self.f14_lbl.pack(anchor="w", padx=6, pady=(0, 4))

    def _build_display(self, par):
        top = ttk.Frame(par)
        top.pack(fill="x", pady=(0, 4))
        ttk.Label(top, text="显示").pack(side="left")
        self.field_var = tk.StringVar(value="|p_A|")
        self.field_cb = ttk.Combobox(
            top, textvariable=self.field_var, width=14, state="readonly",
            values=["|p_A|", "|p_H|", "|p|", "p_A 实部", "p_H 实部",
                    "p 实部", "p_A 相位", "p_H 相位", "|p_A|/|p|",
                    "p_A(θ)", "p_H(θ)", "p(θ)"])
        self.field_cb.pack(side="left", padx=4)
        self.field_cb.bind("<<ComboboxSelected>>", lambda e: self.draw())
        ttk.Label(top, text="切片").pack(side="left", padx=(10, 0))
        self.plane_var = tk.StringVar(value="z（x–y）")
        self.plane_cb = ttk.Combobox(
            top, textvariable=self.plane_var, width=11, state="readonly",
            values=["z（x–y）", "y（x–z）", "x（z–y）"])
        self.plane_cb.pack(side="left", padx=4)
        self.plane_cb.bind("<<ComboboxSelected>>", lambda e: self.draw())
        ttk.Label(top, text="位置 [mm]").pack(side="left", padx=(6, 0))
        self.slice_var = tk.StringVar(value="")
        ttk.Entry(top, textvariable=self.slice_var, width=7).pack(
            side="left", padx=3)
        ttk.Button(top, text="中间", width=5,
                   command=self._slice_mid).pack(side="left")
        ttk.Label(top, text="色标 min").pack(side="left", padx=(10, 0))
        self.cmin_var = tk.StringVar()
        ttk.Entry(top, textvariable=self.cmin_var, width=7).pack(
            side="left", padx=3)
        ttk.Label(top, text="max").pack(side="left")
        self.cmax_var = tk.StringVar()
        ttk.Entry(top, textvariable=self.cmax_var, width=7).pack(
            side="left", padx=3)
        ttk.Button(top, text="自动", width=5,
                   command=self._auto_clim).pack(side="left", padx=4)

        ph = ttk.Frame(par)
        ph.pack(fill="x", pady=(0, 4))
        ttk.Label(ph, text="相位 θ").pack(side="left")
        self.theta_var = tk.DoubleVar(value=0.0)
        self.theta_scale = ttk.Scale(ph, from_=0, to=360,
                                     variable=self.theta_var,
                                     command=self._theta_moved)
        self.theta_scale.pack(side="left", fill="x", expand=True, padx=6)
        self.theta_lbl = ttk.Label(ph, text="0°", width=5)
        self.theta_lbl.pack(side="left")
        ttk.Label(ph, text="（用于 p_A(θ)/p_H(θ)/p(θ)；p(θ)=Re(p̂e^{iθ})）",
                  foreground=MUTED).pack(side="left", padx=(6, 0))

        exp = ttk.Frame(par)
        exp.pack(fill="x", pady=(0, 4))
        for txt, cmd in (("导出 PNG", self.save_png),
                         ("导出切片 CSV", self.save_slice_csv),
                         ("导出 3D VTU", self.save_vtu)):
            ttk.Button(exp, text=txt, width=12, command=cmd).pack(
                side="left", padx=3)
        exp2 = ttk.Frame(par)
        exp2.pack(fill="x", pady=(0, 4))
        for txt, cmd in (("导出 NPZ", self.save_npz),
                         ("导出剖面 CSV", self.save_profile),
                         ("导出相位序列", self.save_phase_series)):
            ttk.Button(exp2, text=txt, width=12, command=cmd).pack(
                side="left", padx=3)

        self.nb = ttk.Notebook(par)
        self.nb.pack(fill="both", expand=True)
        fmap = ttk.Frame(self.nb)
        self.nb.add(fmap, text="  切片云图  ")
        self.fig = Figure(figsize=(9.0, 6.5), dpi=100, facecolor=SURF)
        self.can = FigureCanvasTkAgg(self.fig, master=fmap)
        tb = NavigationToolbar2Tk(self.can, fmap, pack_toolbar=False)
        tb.update()
        tb.pack(side="bottom", fill="x")
        self.can.get_tk_widget().pack(fill="both", expand=True)
        self.ax = self.fig.add_subplot(111)
        self.ax.set_facecolor(SURF)
        self.ax.text(0.5, 0.5, "读取流场后点『计算 MPT 3D』",
                     transform=self.ax.transAxes, ha="center", va="center",
                     color=MUTED)
        self.ax.set_axis_off()

        fprof = ttk.Frame(self.nb)
        self.nb.add(fprof, text="  深度剖面  ")
        self.fig_p = Figure(figsize=(9.0, 6.5), dpi=100, facecolor=SURF)
        self.can_p = FigureCanvasTkAgg(self.fig_p, master=fprof)
        tb2 = NavigationToolbar2Tk(self.can_p, fprof, pack_toolbar=False)
        tb2.update()
        tb2.pack(side="bottom", fill="x")
        self.can_p.get_tk_widget().pack(fill="both", expand=True)
        self.ax_p = self.fig_p.add_subplot(111)
        self.ax_p.set_facecolor(SURF)
        self.ax_p.text(0.5, 0.5, "计算后显示 x=40 mm、z=中面的剖面",
                       transform=self.ax_p.transAxes, ha="center",
                       va="center", color=MUTED)
        self.ax_p.set_axis_off()
        self.can.draw_idle()
        self.can_p.draw_idle()

        fs = ttk.Frame(self.nb)
        self.nb.add(fs, text="  相位同步  ")
        self.fig_s = Figure(figsize=(9.0, 6.5), dpi=100, facecolor=SURF)
        self.can_s = FigureCanvasTkAgg(self.fig_s, master=fs)
        tb3 = NavigationToolbar2Tk(self.can_s, fs, pack_toolbar=False)
        tb3.update()
        tb3.pack(side="bottom", fill="x")
        self.can_s.get_tk_widget().pack(fill="both", expand=True)
        self.ax_s = self.fig_s.add_subplot(111)
        self.ax_s.set_facecolor(SURF)
        self.ax_s.text(0.5, 0.5, "计算 MPT 后显示口部 |v̂(x)| 与 cosΔΦ(x)",
                       transform=self.ax_s.transAxes, ha="center",
                       va="center", color=MUTED)
        self.ax_s.set_axis_off()
        self.can_s.draw_idle()

        f14 = ttk.Frame(self.nb)
        self.nb.add(f14, text="  Fig.14 多频  ")
        self.fig14 = Figure(figsize=(10.0, 8.0), dpi=100, facecolor=SURF)
        self.can14 = FigureCanvasTkAgg(self.fig14, master=f14)
        tb14 = NavigationToolbar2Tk(self.can14, f14, pack_toolbar=False)
        tb14.update()
        tb14.pack(side="bottom", fill="x")
        self.can14.get_tk_widget().pack(fill="both", expand=True)
        ax0 = self.fig14.add_subplot(111)
        ax0.set_facecolor(SURF)
        ax0.text(0.5, 0.5,
                 "计算后显示 Fig.14：|v̂(x,f1/2/3)| 与 cos(Φv−Φχ)",
                 transform=ax0.transAxes, ha="center", va="center",
                 color=MUTED)
        ax0.set_axis_off()
        self.can14.draw_idle()

        fm = ttk.Frame(self.nb)
        self.nb.add(fm, text="  口部通量  ")
        self.fig_m = Figure(figsize=(9.0, 7.0), dpi=100, facecolor=SURF)
        self.can_m = FigureCanvasTkAgg(self.fig_m, master=fm)
        tb4 = NavigationToolbar2Tk(self.can_m, fm, pack_toolbar=False)
        tb4.update()
        tb4.pack(side="bottom", fill="x")
        self.can_m.get_tk_widget().pack(fill="both", expand=True)
        self.ax_m = self.fig_m.add_subplot(111)
        self.ax_m.set_facecolor(SURF)
        self.ax_m.text(0.5, 0.5, "计算 MPT 后显示口部 q_A(x,θ)、q_H(x,θ)",
                       transform=self.ax_m.transAxes, ha="center",
                       va="center", color=MUTED)
        self.ax_m.set_axis_off()
        self.can_m.draw_idle()

    def _build_status(self, par):
        f = ttk.LabelFrame(par, text=" 信息 / 日志 ")
        f.pack(side="bottom", fill="x", pady=(6, 0))
        prow = ttk.Frame(f)
        prow.pack(fill="x", padx=6, pady=(6, 2))
        self.pbar = ttk.Progressbar(prow, mode="determinate")
        self.pbar.pack(side="left", fill="x", expand=True)
        self.plbl = ttk.Label(prow, text="就绪", foreground=MUTED,
                              width=40, anchor="w")
        self.plbl.pack(side="left", padx=(8, 0))
        ttk.Button(prow, text="取消", width=6,
                   command=self.cancel_jobs).pack(side="left", padx=(6, 0))
        wrap = ttk.Frame(f)
        wrap.pack(fill="x", padx=6, pady=(2, 6))
        self.log = tk.Text(wrap, height=6, width=40, wrap="none",
                           relief="flat", background=SURF, foreground=INK2,
                           font=("Consolas", 9))
        ys = ttk.Scrollbar(wrap, orient="vertical", command=self.log.yview)
        self.log.configure(yscrollcommand=ys.set)
        ys.pack(side="right", fill="y")
        self.log.pack(side="left", fill="both", expand=True)
        self.log.configure(state="disabled")

    # ============================================================ 日志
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

    def _msg_pump(self, s):
        """日志 + 立刻处理一次窗口消息，用于长任务的心跳。"""
        self._say(s, clear=False)
        try:
            self.update()
        except Exception:
            pass

    def _prog(self, frac, msg):
        """计算阶段的进度条 + 状态文字（0..1）。"""
        frac = max(0.0, min(1.0, float(frac)))
        try:
            self.pbar.configure(maximum=1000, value=int(frac * 1000))
        except Exception:
            pass
        self._status("%s · %.0f%%" % (msg, frac * 100.0))
        # update() 会处理 WM_PAINT/输入消息；update_idletasks() 只处理
        # idle 任务，Windows 仍可能把窗口标成“未响应”。这里限频 20 Hz。
        now = time.time()
        if now - getattr(self, "_last_ui", 0.0) >= 0.05:
            self._last_ui = now
            try:
                self.update()
            except Exception:
                pass
        else:
            try:
                self.update_idletasks()
            except Exception:
                pass

    def cancel_jobs(self):
        self._cancel = True
        self._say("已请求取消…")

    # ============================================================ 文件
    def choose_sol(self):
        p = filedialog.askopenfilename(
            title="选择 .pyfrs", filetypes=[("PyFR 解", "*.pyfrs"),
                                           ("所有文件", "*.*")])
        if not p:
            return
        self.sol_var.set(p)
        m = m2.find_mesh_for(p, self.mesh_var.get() or None)
        if m:
            self.mesh_var.set(m)
        self.load_flow()

    def choose_mesh(self):
        p = filedialog.askopenfilename(
            title="选择 .pyfrm", filetypes=[("PyFR 网格", "*.pyfrm"),
                                           ("所有文件", "*.*")])
        if p:
            self.mesh_var.set(p)

    def refresh_files(self):
        if not self.meta:
            return
        self.files = sorted(glob.glob(os.path.join(self.folder, "*.pyfrs")))
        self.nfile_lbl.configure(
            text="同目录 .pyfrs：%d 个（%s）"
                 % (len(self.files), self.folder))

    def load_flow(self):
        sol = self.sol_var.get().strip()
        if not sol or not os.path.isfile(sol):
            messagebox.showinfo("提示", "请选择 .pyfrs 解文件。")
            return
        mesh = self.mesh_var.get().strip() or m2.find_mesh_for(sol)
        if not mesh or not os.path.isfile(mesh):
            messagebox.showwarning(
                "提示", "找不到 .pyfrm 网格（解文件里没有网格）。")
            return
        try:
            self._status("读取网格与解元数据…")
            self.mesh = m2.PyFRMesh(mesh)
            self.meta = m2.PyFRSolution(sol, self.mesh)
            self.mesh_var.set(mesh)
            self.folder = os.path.dirname(os.path.abspath(sol))
            self._cache = None
            self.res = None
            self.refresh_files()
            if not any(self.bounds_var[k].get() for k in
                       ("xmin", "xmax", "ymin", "ymax", "zmin", "zmax")):
                self._focus_cavity()
            self._say("已读取流场：%s" % os.path.basename(sol))
            self._say(self.mesh.summary(), clear=False)
            self._status("就绪")
        except Exception:
            tb = traceback.format_exc(limit=4)
            self._say("读取流场失败：\n" + tb)
            messagebox.showerror("读取失败", tb)

    # ============================================================ 参数
    def _focus_cavity(self):
        vals = (m2.CAV[0] - m2.MARGIN, m2.CAV[1] + m2.MARGIN,
                m2.CAV[2] - m2.MARGIN, m2.CAV[3] + m2.MARGIN,
                m2.CAV[4], m2.CAV[5])
        for k, v in zip(("xmin", "xmax", "ymin", "ymax", "zmin", "zmax"),
                        vals):
            self.bounds_var[k].set("%.2f" % (v * 1e3))
        self._update_res()

    def _update_res(self):
        try:
            x0 = m2._fnum(self.bounds_var["xmin"].get(), None)
            x1 = m2._fnum(self.bounds_var["xmax"].get(), None)
            y0 = m2._fnum(self.bounds_var["ymin"].get(), None)
            y1 = m2._fnum(self.bounds_var["ymax"].get(), None)
            z0 = m2._fnum(self.bounds_var["zmin"].get(), None)
            z1 = m2._fnum(self.bounds_var["zmax"].get(), None)
            nx = m2._fnum(self.nx_var.get(), None)
            ny = m2._fnum(self.ny_var.get(), None)
            nz = m2._fnum(self.nz_var.get(), None)
            if None in (x0, x1, y0, y1, z0, z1, nx, ny, nz):
                return
            self.res_lbl.configure(
                text="网格 ≈ %.2f × %.2f × %.2f mm（%d×%d×%d）"
                     % ((x1 - x0) / max(nx - 1, 1),
                        (y1 - y0) / max(ny - 1, 1),
                        (z1 - z0) / max(nz - 1, 1),
                        nx, ny, nz))
        except Exception:
            pass

    def _params(self):
        b = [m2._fnum(self.bounds_var[k].get(), None)
             for k in ("xmin", "xmax", "ymin", "ymax", "zmin", "zmax")]
        if any(v is None for v in b):
            raise ValueError("x/y/z 范围不完整。")
        if b[0] >= b[1] or b[2] >= b[3] or b[4] >= b[5]:
            raise ValueError("范围必须 min < max。")
        nx = int(np.clip(m2._fnum(self.nx_var.get(), 120), 20, 600))
        ny = int(np.clip(m2._fnum(self.ny_var.get(), 120), 20, 600))
        nz = int(np.clip(m2._fnum(self.nz_var.get(), 40), 8, 300))
        bounds = tuple(v * 1e-3 for v in b)
        method = {"3D-IDW": "idw", "最近": "nearest"}.get(
            self.interp_var.get(), "idw")
        return dict(nx=nx, ny=ny, nz=nz, bounds=bounds, method=method,
                    mask=bool(self.mask_var.get()))

    def _job_key(self, p):
        return (os.path.abspath(self.mesh.path), p["nx"], p["ny"], p["nz"],
                p["bounds"], p["method"], p["mask"], tuple(self.files))

    def _load_snapshots(self, p):
        key = self._job_key(p)
        if self._cache is not None and self._cache["key"] == key:
            self._say("复用已读入的 3D 快照（%d 个）。"
                      % len(self._cache["good"]), clear=True)
            return self._cache["good"]
        self.files = sorted(glob.glob(os.path.join(self.folder, "*.pyfrs")))
        if len(self.files) < 4:
            raise ValueError("同目录至少需要 4 个 .pyfrs。")
        jobs = [dict(path=fn, **p) for fn in self.files]
        n = len(jobs)
        self._cancel = False
        nproc = m2.auto_nproc(n)
        self._say("读取 %d 个 3D 快照：%s…"
                  % (n, "并行 %d 进程" % nproc if nproc > 1 else "串行"),
                  clear=True)
        self.pbar.configure(maximum=n, value=0)
        t0 = time.time()

        def on_done(k, nn, r):
            v = min(float(self.pbar["maximum"]),
                    float(self.pbar["value"]) + 1.0)
            self.pbar.configure(value=v)
            self._status("读取 3D 快照 %d/%d · %.1f s"
                         % (v, nn, time.time() - t0))
            self._say("[%d/%d] %s"
                      % (v, nn, os.path.basename(jobs[k]["path"])),
                      clear=False)
            try:
                self.update()
            except Exception:
                pass

        res = m2.map_jobs(jobs, mesh=self.mesh, mesh_path=self.mesh.path,
                          nproc=nproc, on_done=on_done,
                          should_cancel=lambda: self._cancel,
                          on_msg=self._msg_pump,
                          job_fn=m3.volume_job)
        good = []
        for fn, r in zip(self.files, res):
            if not r or not r.get("ok"):
                msg = ((r or {}).get("error") or "未知错误").strip()
                self._say("  跳过 %s：%s" % (os.path.basename(fn),
                                            msg.splitlines()[-1]),
                          clear=False)
                continue
            if not np.isfinite(r.get("t", np.nan)):
                continue
            good.append(r)
        if len(good) < 4:
            raise ValueError("有效快照不足（%d 个）。" % len(good))
        good.sort(key=lambda r: r["t"])
        self._cache = dict(key=key, good=good)
        self._say("3D 快照读取完成：%d/%d 有效，用时 %.1f s"
                  % (len(good), n, time.time() - t0), clear=False)
        return good

    def auto_f0(self):
        if self.meta is None or self.mesh is None:
            messagebox.showinfo("提示", "先读取流场。")
            return
        try:
            p = self._params()
            good = self._load_snapshots(p)
            gu = np.asarray(good[0]["gu"], float)
            gv = np.asarray(good[0]["gv"], float)
            gw = np.asarray(good[0]["gw"], float)
            rx = (m2.CAV[0] + m2.CAV[1]) / 2
            ry = m2.CAV[2] + 0.01
            rz = 0.5 * (m2.CAV[4] + m2.CAV[5])
            i = int(np.argmin(np.abs(gu - rx)))
            j = int(np.argmin(np.abs(gv - ry)))
            k = int(np.argmin(np.abs(gw - rz)))
            series = np.array([float(np.asarray(r["Z"]["p"])[j, i, k])
                               for r in good])
            times = np.array([r["t"] for r in good])
            peak, f, amp = m2.spectrum_peak(series, times, 50, 5000)
            if peak is None:
                raise ValueError("谱峰计算失败。")
            self.f0_var.set("%.2f" % peak)
            self.f0_cb.configure(values=["%.2f" % x for x in f
                                         if 50 <= x <= 5000][::max(
                                             1, len(f) // 400)])
            self._say("腔底参考点谱峰：%.2f Hz" % peak, clear=False)
        except Exception:
            tb = traceback.format_exc(limit=4)
            self._say("谱峰失败：\n" + tb)
            messagebox.showerror("谱峰失败", tb)

    # ============================================================ 计算
    def compute(self):
        if self._busy:
            return
        if self.meta is None or self.mesh is None:
            messagebox.showinfo("提示", "先读取流场（.pyfrs + .pyfrm）。")
            return
        try:
            p = self._params()
            f0 = m2._fnum(self.f0_var.get(), None)
            if f0 is None or f0 <= 0:
                raise ValueError("f0 必须是正数。")
            c0 = m2._fnum(self.c_var.get(), 343.0)
            rho0 = m2._fnum(self.rho_var.get(), 1.225)
            bc = self.bc_var.get()
            top_bc = ("dirichlet" if bc.startswith("p_A=0")
                      else "neumann" if bc.startswith("全")
                      else "farfield" if bc.startswith("远场")
                      else "radiation")
            top = bool(top_bc == "dirichlet")
            full = self.method_var.get().startswith("完整")
        except Exception as e:
            messagebox.showwarning("参数不完整", str(e))
            return
        self.files = sorted(glob.glob(os.path.join(self.folder, "*.pyfrs")))
        if len(self.files) < 4:
            messagebox.showinfo("提示", "同目录至少需要 4 个 .pyfrs。")
            return
        npts = p["nx"] * p["ny"] * p["nz"]
        est = len(self.files) * 5 * npts * 4 / 2**30
        note = ("\n⚠ 3D 快照常驻内存约 %.1f GB" % est) if est > 1.0 else ""
        if not messagebox.askyesno(
                "MPT 3D 压力分解",
                "f0 = %.1f Hz，c0 = %.0f，ρ0 = %.3g\n"
                "快照 %d 个，网格 %d×%d×%d（%.0f 万点）\n"
                "盒子：x %.0f..%.0f，y %.0f..%.0f，z %.0f..%.0f mm\n"
                "顶部边界：%s   方法：%s%s\n\n"
                "解 3D Poisson → p_A、p_H。"
                % (f0, c0, rho0, len(self.files), p["nx"], p["ny"],
                   p["nz"], npts / 1e4,
                   p["bounds"][0] * 1e3, p["bounds"][1] * 1e3,
                   p["bounds"][2] * 1e3, p["bounds"][3] * 1e3,
                   p["bounds"][4] * 1e3, p["bounds"][5] * 1e3,
                   self.bc_var.get(), self.method_var.get(), note)):
            return
        self._busy = True
        t0 = time.time()
        try:
            good = self._load_snapshots(p)
            self.pbar.configure(maximum=1000, value=0)
            self._status("准备计算…")
            self._say("计算 3D MPT：f0=%.2f Hz，N=%d，网格 %d×%d×%d…"
                      % (f0, len(good), p["nx"], p["ny"], p["nz"]))
            self.update()
            if full:
                res = m3.full_linear_mpt3d(
                    good, f0, rho0=rho0, c0=c0, top_dirichlet=top,
                    top_dirichlet_pH=False, top_bc=top_bc,
                    prog=self._prog)
            else:
                res = m3.compute_mpt3d(good, f0, rho0=rho0, c0=c0,
                                       top_dirichlet=top, top_bc=top_bc,
                                       prog=self._prog)
            self.pbar.configure(value=1000)
            self.res = res
            self._slice_mid()
            self.draw()
            self.draw_profile()
            try:
                self.compute_phase_sync(switch=False, quiet=True)
            except Exception:
                pass
            try:
                self.compute_mouth_flux(switch=False, quiet=True)
            except Exception:
                pass
            self._report(res, time.time() - t0)
        except Exception:
            tb = traceback.format_exc(limit=4)
            self._say("MPT 3D 失败：\n" + tb)
            messagebox.showerror("MPT 3D 失败", tb)
        finally:
            self._busy = False
            self._status("就绪")

    def _report(self, res, secs):
        pa = np.abs(res["pa"])
        ph = np.abs(res["ph"])
        p = np.abs(res["hat"]["p"])
        valid = res["valid"]
        a_max = float(np.nanmax(pa[valid]))
        h_max = float(np.nanmax(ph[valid]))
        p_max = float(np.nanmax(p[valid]))
        prof = res["prof"]
        yv = prof["y"]
        pav = np.abs(prof["pa"])
        if np.isfinite(pav).any():
            node = yv[int(np.nanargmin(pav))] * 1e3
            anti = yv[int(np.nanargmax(pav))] * 1e3
        else:
            node = anti = float("nan")
        txt = ("N=%d   Δf=%.1f Hz   f0=%.1f Hz   顶部 %s\n"
               "|p|max=%.3g Pa   |p_A|max=%.3g Pa   |p_H|max=%.3g Pa\n"
               "声能占比 ∫|p_A|²/∫|p|² = %.3f\n"
               "剖面 x=40 mm, z=中面：节点 y≈%.1f mm，腹点 y≈%.1f mm\n"
               "方法：%s   用时 %.1f s"
               % (res["N"], res["fs"] / res["N"], res["f0"],
                  {"dirichlet": "p_A=0", "neumann": "Neumann",
                   "radiation": "无反射"}.get(
                       res.get("top_bc", "dirichlet"), "?"),
                  p_max, a_max, h_max, res["acoustic_ratio"],
                  node, anti, res.get("src", ""), secs))
        if "residual" in res:
            txt += "\n|p_A+p_H−p|/|p|max = %.3g" % res["residual"]
        self.info_lbl.configure(text=txt)
        self._say("MPT 3D 完成：|p_A|max=%.3g，|p_H|max=%.3g，"
                  "声能占比 %.3f，用时 %.1f s"
                  % (a_max, h_max, res["acoustic_ratio"], secs),
                  clear=False)

    # ============================================================ 切片
    def _slice_mid(self):
        r = self.res
        if r is None:
            return
        plane = self.plane_var.get()[0]
        if plane == "z":
            v = 0.5 * (r["gw"][0] + r["gw"][-1])
        elif plane == "y":
            v = 0.5 * (r["gv"][0] + r["gv"][-1])
        else:
            v = 0.5 * (r["gu"][0] + r["gu"][-1])
        self.slice_var.set("%.1f" % (v * 1e3))
        self.draw()

    def _slice(self):
        r = self.res
        plane = self.plane_var.get()[0]
        pos = m2._fnum(self.slice_var.get(), None)
        if pos is None:
            pos = 0.0
        pos *= 1e-3
        if plane == "z":
            k = int(np.argmin(np.abs(r["gw"] - pos)))
            X, Y = r["gu"], r["gv"]
            f = lambda a: a[:, :, k]          # (ny,nx): 行 y，列 x
            xl, yl = "x [mm]", "y [mm]"
            pos = r["gw"][k]
        elif plane == "y":
            j = int(np.argmin(np.abs(r["gv"] - pos)))
            X, Y = r["gu"], r["gw"]
            f = lambda a: a[j, :, :].T        # (nz,nx): 行 z，列 x
            xl, yl = "x [mm]", "z [mm]"
            pos = r["gv"][j]
        else:
            i = int(np.argmin(np.abs(r["gu"] - pos)))
            X, Y = r["gw"], r["gv"]
            f = lambda a: a[:, i, :]          # (ny,nz): 行 y，列 z
            xl, yl = "z [mm]", "y [mm]"
            pos = r["gu"][i]
        return plane, pos, X, Y, f, xl, yl

    def _field_slice(self, f):
        r = self.res
        k = self.field_var.get()
        if k == "|p_A|":
            return np.abs(f(r["pa"])), "|p_A|  [Pa]", "abs"
        if k == "|p_H|":
            return np.abs(f(r["ph"])), "|p_H|  [Pa]", "abs"
        if k == "|p|":
            return np.abs(f(r["hat"]["p"])), "|p|  [Pa]", "abs"
        if k == "p_A 实部":
            return np.real(f(r["pa"])), "p_A 实部  [Pa]", "signed"
        if k == "p_H 实部":
            return np.real(f(r["ph"])), "p_H 实部  [Pa]", "signed"
        if k == "p 实部":
            return np.real(f(r["hat"]["p"])), "p 实部  [Pa]", "signed"
        if k == "p_A 相位":
            z = np.angle(f(r["pa"]))
            a = np.abs(f(r["pa"]))
            z[a < 0.02 * np.nanmax(a)] = np.nan
            return z, "p_A 相位  [rad]", "phase"
        if k == "p_H 相位":
            z = np.angle(f(r["ph"]))
            a = np.abs(f(r["ph"]))
            z[a < 0.02 * np.nanmax(a)] = np.nan
            return z, "p_H 相位  [rad]", "phase"
        if k == "|p_A|/|p|":
            with np.errstate(invalid="ignore", divide="ignore"):
                z = np.abs(f(r["pa"])) / np.maximum(
                    np.abs(f(r["hat"]["p"])), 1e-30)
            return z, "|p_A|/|p|", "abs"
        if k in ("p_A(θ)", "p_H(θ)", "p(θ)"):
            th = float(self.theta_var.get())
            e = np.exp(1j * np.deg2rad(th))
            src = {"p_A(θ)": r["pa"], "p_H(θ)": r["ph"],
                   "p(θ)": r["hat"]["p"]}[k]
            return (np.real(f(src) * e), "%s  θ=%.0f°  [Pa]"
                    % (k, th), "signed")
        return np.abs(f(r["pa"])), "|p_A|  [Pa]", "abs"

    def _lim(self, Z, kind):
        cmin = m2._fnum(self.cmin_var.get(), None)
        cmax = m2._fnum(self.cmax_var.get(), None)
        if cmin is not None and cmax is not None and cmax > cmin:
            return cmin, cmax
        v = Z[np.isfinite(Z)]
        if v.size == 0:
            return -1, 1
        if kind == "phase":
            return -np.pi, np.pi
        if kind == "abs":
            hi = float(np.percentile(v, 99.5))
            if self.field_var.get() == "|p_A|/|p|":
                return 0.0, max(1.0, hi)
            return 0.0, hi if hi > 0 else 1.0
        a = float(np.percentile(np.abs(v), 99.5))
        a = a if a > 0 else 1.0
        return -a, a

    def draw(self):
        if self.res is None:
            return
        plane, pos, X, Y, f, xl, yl = self._slice()
        Z, lab, kind = self._field_slice(f)
        Zm = np.ma.masked_invalid(Z)
        vmin, vmax = self._lim(Z, kind)
        self.fig.clf()
        self._cbar = None
        self._im = None
        self.ax = self.fig.add_axes([0.10, 0.10, 0.72, 0.80])
        self.ax.set_facecolor(SURF)
        cmap = (CMAP_PHASE if kind == "phase"
                else CMAP_ABS if kind == "abs" else CMAP_SIGNED)
        im = self.ax.imshow(Zm, origin="lower", aspect="equal",
                            extent=[X[0] * 1e3, X[-1] * 1e3,
                                    Y[0] * 1e3, Y[-1] * 1e3],
                            cmap=cmap, vmin=vmin, vmax=vmax,
                            interpolation="nearest")
        self._im = im
        cax = self.fig.add_axes([0.845, 0.15, 0.022, 0.70])
        cb = self.fig.colorbar(im, cax=cax)
        cb.ax.tick_params(labelsize=8)
        self.ax.set_xlabel(xl)
        self.ax.set_ylabel(yl)
        self.ax.set_title("%s   %s=%.1f mm   f0=%.1f Hz   N=%d"
                          % (lab, plane, pos * 1e3, self.res["f0"],
                             self.res["N"]))
        self._cbar = cb
        self.can.draw_idle()

    def draw_profile(self):
        if self.res is None:
            return
        prof = self.res["prof"]
        y = prof["y"] * 1e3
        self.fig_p.clf()
        ax = self.fig_p.add_axes([0.11, 0.12, 0.84, 0.78])
        ax.set_facecolor(SURF)
        ax.plot(np.abs(prof["pa"]), y, "-", color="#2a78d6", lw=1.8,
                label="|p_A|")
        ax.plot(np.abs(prof["ph"]), y, "-", color="#eb6834", lw=1.4,
                label="|p_H|")
        ax.plot(np.abs(prof["p"]), y, "--", color=MUTED, lw=1.0,
                label="|p|")
        ax.axhline(0.0, color=GRID, lw=0.8, ls=":")
        ax.set_xlabel("声压幅值 [Pa]")
        ax.set_ylabel("y [mm]")
        ax.set_title("x=40 mm, z=中面 的幅值剖面   f0=%.1f Hz"
                     % self.res["f0"])
        ax.legend(loc="best", fontsize=8, frameon=False)
        ax.grid(color=GRID, lw=0.6)
        self.ax_p = ax
        self.can_p.draw_idle()

    # ============================================================ 相位同步
    def compute_phase_sync(self, switch=True, quiet=False):
        if self.res is None:
            if not quiet:
                messagebox.showinfo("提示", "先计算 MPT 3D。")
            return
        try:
            y = m2._fnum(self.ps_y_var.get(), 0.0) * 1e-3
            ref = ("pa" if self.ps_ref_var.get().startswith("腔底 p_A")
                   else "p")
            ps = m3.phase_sync3d(
                self.res, y_mouth=y, ref=ref,
                span_avg=bool(self.ps_span_var.get()))
        except Exception as e:
            if not quiet:
                messagebox.showwarning("相位同步", str(e))
            return
        self.res["phasesync"] = ps
        self.draw_phase_sync()
        self.ps_lbl.configure(text=(
            "y=%.1f mm（第 %d 行），χ 取 y=%.1f mm 腔底平均；"
            "|χ|=%.3g Pa，∠χ=%.0f°\n"
            "腔口 cosΔΦ 均值=%.2f，cos>0.5 占比=%.0f%%，|v̂|峰 x=%.1f mm"
            % (ps["y_used"] * 1e3, ps["j_mouth"], ps["base_y"] * 1e3,
               ps["chi_abs"], np.rad2deg(ps["chi_phase"]),
               ps["cos_mean"], 100.0 * ps["frac_inphase"],
               ps["x_peak"] * 1e3)))
        if switch:
            try:
                self.nb.select(2)
            except Exception:
                pass
        if not quiet:
            self._say("相位同步：cos 均值 %.2f，同相占比 %.0f%%"
                      % (ps["cos_mean"], 100 * ps["frac_inphase"]),
                      clear=False)

    def draw_phase_sync(self):
        ps = (self.res or {}).get("phasesync")
        if ps is None:
            return
        x = ps["x"] * 1e3
        self.fig_s.clf()
        gs = self.fig_s.add_gridspec(2, 1, height_ratios=[1.25, 1.0],
                                     hspace=0.10)
        ax1 = self.fig_s.add_subplot(gs[0])
        ax2 = self.fig_s.add_subplot(gs[1], sharex=ax1)
        for ax in (ax1, ax2):
            ax.set_facecolor(SURF)
            ax.grid(color=GRID, lw=0.6)
            ax.axvspan(ps["cav_x"][0] * 1e3, ps["cav_x"][1] * 1e3,
                       color="#000000", alpha=0.04, lw=0)
        ax1.plot(x, ps["V_abs"], "-", color="#2a78d6", lw=1.8)
        ax1.set_ylabel("|v̂|  [m/s]")
        ax1.set_title(
            "口部竖向速度与腔底%s的相位同步   f0=%.1f Hz   y=%.1f mm"
            % ("声压 p_A" if ps["ref"] == "pa" else "总压 p",
               self.res["f0"], ps["y_used"] * 1e3), fontsize=9)
        ax2.axhspan(0.0, 1.02, color="#2a78d6", alpha=0.06, lw=0)
        ax2.axhspan(-1.02, 0.0, color="#eb6834", alpha=0.06, lw=0)
        ax2.plot(x, ps["cosdiff"], "-", color="#0b0b0b", lw=1.4)
        ax2.axhline(0.0, color=MUTED, lw=0.8)
        ax2.set_ylim(-1.05, 1.05)
        ax2.set_ylabel("cos ΔΦ")
        ax2.set_xlabel("x [mm]")
        ax2.text(0.01, 0.92, "同相（声场驱动）", transform=ax2.transAxes,
                 fontsize=8, color="#2a78d6", va="top")
        ax2.text(0.01, 0.08, "反相", transform=ax2.transAxes,
                 fontsize=8, color="#eb6834", va="bottom")
        self.ax_s = ax1
        self.can_s.draw_idle()

    def save_phase_sync(self):
        ps = (self.res or {}).get("phasesync")
        if ps is None:
            messagebox.showinfo("提示", "先点『计算/更新』。")
            return
        p = filedialog.asksaveasfilename(
            initialfile="MPT3D_phase_sync_f%.1f.csv" % self.res["f0"],
            defaultextension=".csv", filetypes=[("CSV", "*.csv")])
        if not p:
            return
        ok = np.isfinite(ps["V_abs"])
        data = np.column_stack([
            ps["x"][ok] * 1e3, ps["V_abs"][ok],
            np.rad2deg(ps["V_phase"][ok]),
            ps["dphi_deg"][ok], ps["cosdiff"][ok]])
        with open(p, "w", encoding="utf-8", newline="\n") as fh:
            fh.write("# 相位同步 | f0=%.6f Hz | y=%.6f m | ref=%s | "
                     "chi=%.6g%+.6gj Pa | chi_y=%.6f m\n"
                     % (self.res["f0"], ps["y_used"], ps["ref"],
                        ps["chi"].real, ps["chi"].imag, ps["base_y"]))
            fh.write("x_mm,v_abs,v_phase_deg,dphi_deg,cos_dphi\n")
            np.savetxt(fh, data, delimiter=",", fmt="%.7g",
                       comments="")
        self._say("已保存 %s" % p, clear=False)

    # ============================================================ Fig.14 多频
    def fill_f14_harmonics(self):
        f0 = m2._fnum(self.f0_var.get(), 0.0)
        if f0 <= 0:
            messagebox.showinfo("提示", "先设 f0。")
            return
        self.f14_f1_var.set("%.2f" % f0)
        self.f14_f2_var.set("%.2f" % (2.0 * f0))
        self.f14_f3_var.set("%.2f" % (3.0 * f0))
        self.f14_lbl.configure(text="已按 f1=f0, f2=2f0, f3=3f0 填充。")

    def _f14_freqs(self):
        fs = []
        for var in (self.f14_f1_var, self.f14_f2_var, self.f14_f3_var):
            f = m2._fnum(var.get(), None)
            if f is None or f <= 0:
                raise ValueError("f1/f2/f3 必须是正数。")
            fs.append(float(f))
        return np.array(fs, float)

    def compute_fig14(self):
        if self._busy:
            return
        if not self.files:
            messagebox.showinfo("提示", "先选择 .pyfrs 并读取流场。")
            return
        self._busy = True
        try:
            freqs = self._f14_freqs()
            p = self._params()
            c0 = m2._fnum(self.c_var.get(), 343.0)
            rho0 = m2._fnum(self.rho_var.get(), 1.225)
            bc = self.bc_var.get()
            top_bc = ("dirichlet" if bc.startswith("p_A=0")
                      else "neumann" if bc.startswith("全")
                      else "farfield" if bc.startswith("远场")
                      else "radiation")
            top = bool(top_bc == "dirichlet")
            full = self.method_var.get().startswith("完整")
            self._status("Fig.14：读取快照…")
            good = self._load_snapshots(p)
            t = np.array([r["t"] for r in good], float)
            dt = float(np.median(np.diff(t))) if t.size > 1 else 1.0
            if np.any(freqs >= 0.5 / dt):
                raise ValueError("f_i 必须小于 Nyquist（%.1f Hz）。"
                                 % (0.5 / dt))
            y = m2._fnum(self.f14_y_var.get(), 0.0) * 1e-3
            span = bool(self.f14_span_var.get())
            ref = ("pa" if self.f14_ref_var.get().startswith("腔底 p_A")
                   else "p")
            pa_list = None
            if ref == "pa":
                pa_list = []
                for i, f in enumerate(freqs):
                    self._status("Fig.14：逐频 p_A %d/3（%.1f Hz）…"
                                 % (i + 1, f))
                    if full:
                        rr = m3.full_linear_mpt3d(
                            good, f, rho0=rho0, c0=c0,
                            top_dirichlet=top, top_bc=top_bc,
                            prog=self._prog)
                    else:
                        rr = m3.compute_mpt3d(
                            good, f, rho0=rho0, c0=c0,
                            top_dirichlet=top, top_bc=top_bc,
                            prog=self._prog)
                    pa_list.append(rr)
            ps = m3.phase_sync_multi3d(
                good, freqs, y_mouth=y, span_avg=span,
                ref=ref, pa_list=pa_list, prog=self._prog)
            self.fig14_res = ps
            self.draw_fig14()
            self.f14_lbl.configure(text=(
                "y=%.1f mm（第 %d 行），χ=%s，%s\n"
                "f = %s Hz；参考 |χ| = %s Pa"
                % (ps["y_used"] * 1e3, ps["j_mouth"],
                   "腔底 p_A" if ref == "pa" else "腔底总压 p",
                   "展向平均" if span else "中面",
                   ", ".join("%.1f" % f for f in freqs),
                   ", ".join("%.3g" % a for a in ps["chi_abs"]))))
            self._prog(1.0, "Fig.14 完成")
            self._say("Fig.14 多频相位完成：f=%s Hz"
                      % ", ".join("%.1f" % f for f in freqs), clear=False)
        except Exception as e:
            messagebox.showwarning("Fig.14 失败", str(e))
            self._say("Fig.14 失败：" + str(e), clear=False)
        finally:
            self._busy = False
            self._status("就绪")

    def draw_fig14(self):
        ps = getattr(self, "fig14_res", None)
        if ps is None:
            return
        self.fig14.clf()
        gs = self.fig14.add_gridspec(3, 2, hspace=0.36, wspace=0.18)
        Lc = max(ps["cav_x"][1] - ps["cav_x"][0], 1e-9)
        xr = ps["x"] / Lc
        for i, f in enumerate(ps["freqs"]):
            axL = self.fig14.add_subplot(gs[i, 0])
            axR = self.fig14.add_subplot(gs[i, 1])
            for ax in (axL, axR):
                ax.set_facecolor(SURF)
                ax.grid(color=GRID, lw=0.6)
                ax.axvspan(0.0, 1.0, color="#000000", alpha=0.03, lw=0)
            m = np.isfinite(ps["V_abs"][i]) & (xr >= 0.0) & (xr <= 1.0)
            axL.plot(xr[m], ps["V_abs"][i][m], "-", color="#2a78d6",
                     lw=1.6)
            axL.set_ylabel("|V|  [m/s]")
            axL.set_title("f = %.1f Hz" % f, fontsize=9)
            if i == 2:
                axL.set_xlabel(r"$x_s=x/L$")
            axR.axhspan(0.0, 1.02, color="#2a78d6", alpha=0.06, lw=0)
            axR.axhspan(-1.02, 0.0, color="#eb6834", alpha=0.06, lw=0)
            axR.plot(xr[m], ps["cosdiff"][i][m], "-", color="#0b0b0b",
                     lw=1.3)
            axR.axhline(0.0, color=MUTED, lw=0.8)
            axR.set_ylim(-1.05, 1.05)
            axR.set_ylabel(r"$\cos(\Phi_v-\Phi_\chi)$")
            if i == 2:
                axR.set_xlabel(r"$x_s=x/L$")
            if i == 0:
                axR.text(0.01, 0.94, "in-phase", transform=axR.transAxes,
                         fontsize=7, color="#2a78d6", va="top")
                axR.text(0.01, 0.06, "out-of-phase",
                         transform=axR.transAxes, fontsize=7,
                         color="#eb6834", va="bottom")
        self.fig14.suptitle(
            "Ho & Kim Fig.14: mouth V vs cavity-bottom chi   "
            "y=%.1f mm   %s" % (
                ps["y_used"] * 1e3,
                "span-averaged" if ps["span_avg"] else "mid-z"),
            fontsize=9)
        self.can14.draw_idle()

    def save_fig14(self):
        ps = getattr(self, "fig14_res", None)
        if ps is None:
            messagebox.showinfo("提示", "先点『计算/更新』。")
            return
        p = filedialog.asksaveasfilename(
            initialfile="MPT3D_Fig14_phase.csv",
            defaultextension=".csv", filetypes=[("CSV", "*.csv")])
        if not p:
            return
        rows = []
        Lc = max(ps["cav_x"][1] - ps["cav_x"][0], 1e-9)
        for i, f in enumerate(ps["freqs"]):
            for k, x in enumerate(ps["x"]):
                rows.append((f, x / Lc, ps["V_abs"][i, k],
                             np.rad2deg(ps["V_phase"][i, k]),
                             ps["dphi_deg"][i, k],
                             ps["cosdiff"][i, k]))
        data = np.asarray(rows, float)
        with open(p, "w", encoding="utf-8", newline="\n") as fh:
            fh.write("# Fig.14 多频相位 | y=%.6f m | ref=%s | "
                     "chi=%s\n" % (
                         ps["y_used"], ps["ref"],
                         ",".join("%.6g%+.6gj" % (c.real, c.imag)
                                  for c in ps["chi"])))
            fh.write("f_Hz,x_over_L,v_abs,v_phase_deg,"
                     "dphi_deg,cos_dphi\n")
            np.savetxt(fh, data, delimiter=",", fmt="%.7g",
                       comments="")
        self._say("已保存 %s" % p, clear=False)

    # ============================================================ 口部质量流率
    def compute_mouth_flux(self, switch=True, quiet=False):
        if self.res is None:
            if not quiet:
                messagebox.showinfo("提示", "先计算 MPT 3D。")
            return
        try:
            y = m2._fnum(self.mf_y_var.get(), 0.0) * 1e-3
            ref = ("pa" if self.mf_ref_var.get().startswith("腔底 p_A")
                   else "p")
            mf = m3.mouth_flux3d(self.res, y_mouth=y, ref=ref)
        except Exception as e:
            if not quiet:
                messagebox.showwarning("口部通量", str(e))
            return
        om = 2.0 * np.pi * self.res["f0"]
        mf["omega"] = om
        self.res["mouthflux"] = mf
        self.draw_mouth_flux()
        dphi = np.angle(1j * om * mf["m_a"] * np.conj(mf["chi"]))
        self.mf_lbl.configure(text=(
            "y=%.1f mm，腔面 %.0f–%.0f mm，z 展向 %.0f mm\n"
            "ṁ_A=%.3g kg/s（∠%.0f°）  ṁ_H=%.3g kg/s（∠%.0f°）  "
            "|ṁ_A|/|ṁ_H|=%.2f\n"
            "dm_A/dt 与 χ 相位差=%.0f°，cos=%.2f"
            % (mf["y_used"] * 1e3, mf["cav_x"][0] * 1e3,
               mf["cav_x"][1] * 1e3, mf["zspan"] * 1e3,
               abs(mf["m_a"]), np.rad2deg(np.angle(mf["m_a"])),
               abs(mf["m_h"]), np.rad2deg(np.angle(mf["m_h"])),
               abs(mf["m_a"]) / max(abs(mf["m_h"]), 1e-30),
               np.rad2deg(dphi), np.cos(dphi))))
        if switch:
            try:
                self.nb.select(3)
            except Exception:
                pass
        if not quiet:
            self._say("口部通量：|ṁ_A|=%.3g，|ṁ_H|=%.3g kg/s"
                      % (abs(mf["m_a"]), abs(mf["m_h"])), clear=False)

    def draw_mouth_flux(self):
        mf = (self.res or {}).get("mouthflux")
        if mf is None:
            return
        om = mf["omega"]
        th = np.linspace(0.0, 360.0, 73)
        e = np.exp(1j * np.deg2rad(th))
        xmm = mf["x"] * 1e3
        Qa = np.real(np.outer(e, mf["Qa"]))     # (nθ, nx)
        Qh = np.real(np.outer(e, mf["Qh"]))
        self.fig_m.clf()
        gs = self.fig_m.add_gridspec(3, 1, height_ratios=[1.0, 1.0, 0.95],
                                     hspace=0.55)
        ax1 = self.fig_m.add_subplot(gs[0])
        ax2 = self.fig_m.add_subplot(gs[1])
        ax3 = self.fig_m.add_subplot(gs[2])
        for ax, Z, lab in ((ax1, Qa, "q_A = −∂ψ/∂y（声学）"),
                           (ax2, Qh, "q_H = B_y（水动力）")):
            ax.set_facecolor(SURF)
            v = np.abs(Z[np.isfinite(Z)])
            a = float(np.percentile(v, 99.5)) if v.size else 1.0
            a = a if a > 0 else 1.0
            im = ax.imshow(Z, origin="lower", aspect="auto",
                           extent=[xmm[0], xmm[-1], 0, 360],
                           cmap=CMAP_SIGNED, vmin=-a, vmax=a,
                           interpolation="nearest")
            cb = self.fig_m.colorbar(im, ax=ax, pad=0.01, fraction=0.03)
            cb.ax.tick_params(labelsize=7)
            ax.set_ylabel("θ [°]")
            ax.set_title("%s   ∫dz  [kg/(m·s)]   f0=%.1f Hz"
                         % (lab, mf["f0"]), fontsize=8)
        ax2.set_xlabel("x [mm]")
        ax1.set_xticklabels([])
        dma = np.real(1j * om * mf["m_a"] * e)
        dmh = np.real(1j * om * mf["m_h"] * e)
        chi = np.real(mf["chi"] * e)

        def nrm(a):
            m = np.nanmax(np.abs(a))
            return a / m if m > 0 else a
        ax3.set_facecolor(SURF)
        ax3.plot(th, nrm(dma), "-", color="#2a78d6", lw=1.7,
                 label="dm_A/dt")
        ax3.plot(th, nrm(dmh), "-", color="#eb6834", lw=1.4,
                 label="dm_H/dt")
        ax3.plot(th, nrm(chi), "--", color=MUTED, lw=1.2, label="χ")
        ax3.axhline(0, color=GRID, lw=0.8)
        ax3.set_xlim(0, 360)
        ax3.set_xlabel("θ [°]")
        ax3.set_ylabel("归一化")
        ax3.legend(loc="best", fontsize=7, frameon=False, ncol=3)
        ax3.grid(color=GRID, lw=0.6)
        ax3.set_title("力学平衡：dm_A/dt ∝ χ（曲线按各自最大值归一化）",
                      fontsize=8)
        for ax in (ax1, ax2, ax3):
            ax.grid(False)
        self.ax_m = ax1
        self.can_m.draw_idle()

    def save_mouth_flux(self):
        mf = (self.res or {}).get("mouthflux")
        if mf is None:
            messagebox.showinfo("提示", "先点『计算/更新』。")
            return
        p = filedialog.asksaveasfilename(
            initialfile="MPT3D_mouth_flux_f%.1f.npz" % mf["f0"],
            defaultextension=".npz",
            filetypes=[("NPZ", "*.npz")])
        if not p:
            return
        th = np.arange(0.0, 360.0, 5.0)
        e = np.exp(1j * np.deg2rad(th))
        np.savez_compressed(
            p, theta_deg=th, x_mm=mf["x"] * 1e3,
            qA_map=np.real(np.outer(e, mf["Qa"])),
            qH_map=np.real(np.outer(e, mf["Qh"])),
            qA_hat=mf["Qa"], qH_hat=mf["Qh"],
            m_a=mf["m_a"], m_h=mf["m_h"], chi=mf["chi"],
            f0=mf["f0"], y_m=float(mf["y_used"]),
            base_y=float(mf["base_y"]), cav_x=np.asarray(mf["cav_x"]),
            omega=float(mf["omega"]))
        self._say("已保存 %s" % p, clear=False)

    def _auto_clim(self):
        self.cmin_var.set("")
        self.cmax_var.set("")
        self.draw()

    def _theta_moved(self, _v=None):
        th = float(self.theta_var.get())
        try:
            self.theta_lbl.configure(text="%.0f°" % th)
        except Exception:
            pass
        if self.res is not None and self.field_var.get() in (
                "p_A(θ)", "p_H(θ)", "p(θ)"):
            self.draw()

    # ============================================================ 导出
    def _out_name(self, ext):
        f0 = m2._fnum(self.f0_var.get(), 0.0)
        return "MPT3D_f%.1f.%s" % (f0, ext)

    def _askpath(self, ext, types):
        return filedialog.asksaveasfilename(
            initialfile=self._out_name(ext), defaultextension="." + ext,
            filetypes=types)

    def save_png(self):
        if self.res is None:
            return
        p = self._askpath("png", [("PNG", "*.png")])
        if p:
            self.fig.savefig(p, dpi=180, facecolor=SURF)
            self._say("已保存 %s" % p, clear=False)

    def save_slice_csv(self):
        if self.res is None:
            return
        p = self._askpath("csv", [("CSV", "*.csv")])
        if p:
            plane, pos, X, Y, f, _, _ = self._slice()
            pa = f(self.res["pa"])
            ph = f(self.res["ph"])
            pp = f(self.res["hat"]["p"])
            XX, YY = np.meshgrid(X, Y)
            cols = [XX.ravel() * 1e3, YY.ravel() * 1e3,
                    np.real(pa).ravel(), np.imag(pa).ravel(),
                    np.real(ph).ravel(), np.imag(ph).ravel(),
                    np.real(pp).ravel(), np.imag(pp).ravel()]
            hdr = ["x_mm", "y_mm", "pa_re", "pa_im", "ph_re", "ph_im",
                   "p_re", "p_im"]
            with open(p, "w", encoding="utf-8", newline="\n") as fh:
                fh.write("# MPT3D slice %s=%.6f m | f0=%.6f Hz | N=%d\n"
                         % (plane, pos, self.res["f0"], self.res["N"]))
                fh.write(",".join(hdr) + "\n")
                np.savetxt(fh, np.column_stack(cols), delimiter=",",
                           fmt="%.7g", comments="")
            self._say("已保存 %s" % p, clear=False)

    def save_vtu(self):
        if self.res is None:
            return
        p = self._askpath("vtu", [("VTU", "*.vtu")])
        if p:
            r = self.res
            GU, GV, GW = np.meshgrid(r["gu"], r["gv"], r["gw"])
            xyz = np.column_stack([GU.ravel(), GV.ravel(), GW.ravel()])
            fields = {}
            for name, a in (("pa_re", np.real(r["pa"])),
                            ("pa_im", np.imag(r["pa"])),
                            ("ph_re", np.real(r["ph"])),
                            ("ph_im", np.imag(r["ph"])),
                            ("p_re", np.real(r["hat"]["p"])),
                            ("p_im", np.imag(r["hat"]["p"])),
                            ("pa_abs", np.abs(r["pa"])),
                            ("ph_abs", np.abs(r["ph"]))):
                fields[name] = a.ravel()
            n, m = m2.write_vtu(p, xyz, fields, None)
            self._say("已保存 %s（%d 点，点云）" % (p, n), clear=False)

    def save_npz(self):
        if self.res is None:
            return
        p = self._askpath("npz", [("NPZ", "*.npz")])
        if p:
            r = self.res
            np.savez_compressed(
                p, gu=r["gu"], gv=r["gv"], gw=r["gw"],
                pa_re=np.real(r["pa"]), pa_im=np.imag(r["pa"]),
                ph_re=np.real(r["ph"]), ph_im=np.imag(r["ph"]),
                p_re=np.real(r["hat"]["p"]), p_im=np.imag(r["hat"]["p"]),
                f0=r["f0"], N=r["N"], c0=r["c0"], rho0=r["rho0"],
                acoustic_ratio=r["acoustic_ratio"])
            self._say("已保存 %s" % p, clear=False)

    def save_phase_series(self):
        """一个周期 N 个相位：p_A(θ)、p_H(θ)、p(θ) 的 NPZ + PNG/GIF。

        由 f0 复幅值重建：p(θ)=Re(p̂ e^{iθ})，θ=0 对应 DFT 时间原点。
        """
        if self.res is None:
            messagebox.showinfo("提示", "先计算 MPT 3D。")
            return
        r = self.res
        n = simpledialog.askinteger(
            "相位序列", "一个周期分成几个相位？", initialvalue=8,
            minvalue=2, maxvalue=72, parent=self)
        if not n:
            return
        d = filedialog.askdirectory(title="选择相位序列输出文件夹",
                                    parent=self)
        if not d:
            return
        est = n * 3 * np.prod(r["pa"].shape) * 4 / 2 ** 30
        if est > 1.5 and not messagebox.askyesno(
                "相位序列",
                "内存中需要约 %.1f GB（%d 相位 × 3 场）。继续？"
                % (est, n), parent=self):
            return
        th = np.arange(n) * 360.0 / n
        e = np.exp(1j * np.deg2rad(th))
        shape = (n,) + tuple(r["pa"].shape)
        pa = np.empty(shape, np.float32)
        ph = np.empty(shape, np.float32)
        pp = np.empty(shape, np.float32)
        for k in range(n):
            pa[k] = np.real(r["pa"] * e[k])
            ph[k] = np.real(r["ph"] * e[k])
            pp[k] = np.real(r["hat"]["p"] * e[k])
            self._prog(0.5 * (k + 1) / n, "相位数据 %d/%d" % (k + 1, n))
        np.savez_compressed(
            os.path.join(d, "phase_series.npz"),
            theta_deg=th, pa=pa, ph=ph, p=pp,
            gu=r["gu"], gv=r["gv"], gw=r["gw"],
            f0=r["f0"], N=r["N"], c0=r["c0"], rho0=r["rho0"])
        self._say("相位数据：phase_series.npz（%d 相位）" % n, clear=False)

        if messagebox.askyesno(
                "相位序列",
                "同时导出当前切片/显示场的 %d 张 PNG 帧和 GIF？" % n,
                parent=self):
            th0 = float(self.theta_var.get())
            frames = []
            for k in range(n):
                self.theta_var.set(th[k])
                self.theta_lbl.configure(text="%.0f°" % th[k])
                self.draw()
                self.update_idletasks()
                fn = os.path.join(d, "phase_%03d.png" % k)
                self.fig.savefig(fn, dpi=140, facecolor=SURF)
                frames.append(fn)
                self._prog(0.5 + 0.5 * (k + 1) / n,
                           "相位图 %d/%d" % (k + 1, n))
            self.theta_var.set(th0)
            self.theta_lbl.configure(text="%.0f°" % th0)
            self.draw()
            try:
                from PIL import Image
                ims = [Image.open(f).convert("RGB") for f in frames]
                ims[0].save(os.path.join(d, "phase_series.gif"),
                            save_all=True, append_images=ims[1:],
                            duration=200, loop=0)
                for im in ims:
                    im.close()
            except Exception:
                pass
        self.pbar.configure(value=1000)
        self._status("相位序列已导出 · %s" % d)
        self._say("已导出相位序列：%s" % d, clear=False)

    def save_profile(self):
        if self.res is None:
            return
        p = self._askpath("csv", [("CSV", "*.csv")])
        if p:
            prof = self.res["prof"]
            y = prof["y"]
            data = np.column_stack([
                y, np.abs(prof["pa"]), np.real(prof["pa"]),
                np.imag(prof["pa"]), np.abs(prof["ph"]),
                np.real(prof["ph"]), np.imag(prof["ph"]),
                np.abs(prof["p"])])
            with open(p, "w", encoding="utf-8", newline="\n") as fh:
                fh.write("# MPT3D profile x=0.04, z=mid | f0=%.6f Hz | "
                         "N=%d\n" % (self.res["f0"], self.res["N"]))
                fh.write("y_m,pa_abs,pa_re,pa_im,ph_abs,ph_re,ph_im,p_abs\n")
                np.savetxt(fh, data, delimiter=",", fmt="%.9g",
                           comments="")
            self._say("已保存 %s" % p, clear=False)

    def destroy(self):
        m2.shutdown_pool()
        super().destroy()


def _install_exchook():
    def hook(etype, exc, tb):
        txt = "".join(traceback.format_exception(etype, exc, tb))
        base = (os.path.dirname(os.path.abspath(sys.executable))
                if getattr(sys, "frozen", False)
                else os.path.dirname(os.path.abspath(__file__)))
        try:
            with open(os.path.join(base, "MPT3D_error.log"), "w",
                      encoding="utf-8", newline="\n") as fh:
                fh.write(txt)
        except Exception:
            pass
        try:
            import tkinter.messagebox as mb
            mb.showerror("PyFRMPT3D 错误", txt[-3000:])
        except Exception:
            pass
    sys.excepthook = hook


def main():
    mp.freeze_support()
    _install_exchook()
    ap = argparse.ArgumentParser()
    ap.add_argument("--sol", default=None)
    ap.add_argument("--mesh", default=None)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("file", nargs="?")
    a = ap.parse_args()
    if a.selftest:
        import contextlib
        import io
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            ok = m3.mpt3d_selftest()
            ok = m3.full_linear_selftest() and ok
        txt = buf.getvalue()
        try:
            print(txt)
        except Exception:
            pass
        base = (os.path.dirname(os.path.abspath(sys.executable))
                if getattr(sys, "frozen", False)
                else os.path.dirname(os.path.abspath(__file__)))
        try:
            with open(os.path.join(base, "MPT3D_selftest.log"), "w",
                      encoding="utf-8", newline="\n") as fh:
                fh.write(txt)
        except Exception:
            pass
        sys.exit(0 if ok else 1)
    app = App(a.sol or a.file, a.mesh)
    app.mainloop()


if __name__ == "__main__":
    main()
