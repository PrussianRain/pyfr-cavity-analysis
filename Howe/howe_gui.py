# -*- coding: utf-8 -*-
"""
howe_gui.py —— Howe 涡声类比独立分析界面（z 平面 x–y）

功能
  1. 读取同目录所有 .pyfrs + .pyfrm，在 z=const 薄层上取 u,v,p,ρ
  2. 时间平均 U0,V0 + f0 复幅值 û,v̂,p̂（Hann 窗 DFT）
  3. 声场来源：
       · 总压 f0 分量
       · COMSOL 声压 p_a（由 u_a = i∇p_a/(ωρ0) 求声速度）
       · COMSOL 直接导出的 u_a、v_a
       · MPT 声压 p_A（密度源 / 完整线性 S_H+S_A，由同一批快照算出）
  4. 计算 Howe 四项 P11/P12/P21/P22 与 P_H，以及 ∫P⁺、∫P⁻、∫|P|、R
  5. 瞬时 P_H(θ) 播放、PNG/CSV/VTU/Tecplot/NPZ/GIF 导出；
     沿 x 分段积分 CSV（含累计 net）

用法
  python howe_gui.py [--sol 解.pyfrs] [--mesh 网格.pyfrm] [--comsol 声场.txt]
  python howe_gui.py --selftest [声场文件]

依赖：numpy、scipy、h5py、matplotlib、tkinter
"""

import argparse
import glob
import multiprocessing as mp
import os
import re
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
from tkinter import ttk, filedialog, messagebox

import howe_core as hc

# ---------------------------------------------------------------- 外观
SURF, INK1, INK2, MUTED, GRID = (
    "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9")
CMAP_SIGNED = LinearSegmentedColormap.from_list(
    "bwo", ["#2a78d6", SURF, "#eb6834"], N=256)
CMAP_ABS = matplotlib.colormaps["viridis"]

CURRENT = {"zh": "当前"}


def _mm(v):
    return "%.1f" % (v * 1e3)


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
        self.canvas.bind("<Enter>", lambda e: self.canvas.bind_all(
            "<MouseWheel>", self._wheel))
        self.canvas.bind("<Leave>", lambda e: self.canvas.unbind_all(
            "<MouseWheel>"))

    def _on_inner(self, _e=None):
        self.canvas.configure(scrollregion=self.canvas.bbox("all"))

    def _on_canvas(self, e):
        self.canvas.itemconfigure(self._win, width=e.width)

    def _wheel(self, e):
        self.canvas.yview_scroll(int(-e.delta / 120), "units")


class App(tk.Tk):
    def __init__(self, sol=None, mesh=None, comsol=None):
        super().__init__()
        self.title("Howe 涡声类比分析（独立版）")
        self.geometry("1560x930+30+20")
        self.minsize(1200, 760)
        try:
            self.configure(background=SURF)
            ttk.Style(self).theme_use("vista")
        except Exception:
            pass

        self.mesh = None
        self.meta = None
        self.folder = ""
        self.files = []
        self.cs = None
        self.res = None
        self.multi = None
        self.colmap = None
        self._cache = None
        self._busy = False
        self._cancel = False
        self._im = None
        self._cbar = None
        self._play_job = None
        self._playing = False
        self._inst_lim = None
        self._view_inst = False

        left = ScrollFrame(self, width=408)
        left.pack(side="left", fill="y", padx=(6, 0), pady=6)
        right = ttk.Frame(self)
        right.pack(side="left", fill="both", expand=True, padx=6, pady=6)
        self._build_status(right)
        self._build_display(right)
        self._build_controls(left.inner)

        self.sol_var.set(sol or "")
        self.mesh_var.set(mesh or "")
        self.comsol_var.set(comsol or "")
        self._say("选择 .pyfrs 后点『读取流场』；COMSOL 声场文件可单独读取。")
        if sol:
            self.after(250, self.load_flow)
        if comsol:
            self.after(500, self.read_comsol_file)

    # ============================================================ 控件
    def _build_controls(self, par):
        # ---- 1. 数据
        f1 = ttk.LabelFrame(par, text=" 1. 流场数据（PyFR） ")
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
                            padx=6, pady=(0, 4))
        self.file_lbl = ttk.Label(f1, text="", foreground=MUTED, wraplength=380,
                                  font=("Consolas", 8))
        self.file_lbl.grid(row=6, column=0, columnspan=3, sticky="w",
                           padx=6, pady=(0, 6))
        f1.columnconfigure(0, weight=1)
        f1.columnconfigure(1, weight=1)

        # ---- 2. 切面与网格
        f2 = ttk.LabelFrame(par, text=" 2. 切面与网格（z 平面） ")
        f2.pack(fill="x", padx=4, pady=6)
        r = ttk.Frame(f2)
        r.pack(fill="x", padx=6, pady=(6, 2))
        ttk.Label(r, text="z 位置 [mm]").pack(side="left")
        self.pos_var = tk.StringVar(value="30.0")
        ttk.Entry(r, textvariable=self.pos_var, width=8).pack(side="left",
                                                            padx=4)
        ttk.Label(r, text="厚度 [mm]").pack(side="left", padx=(8, 0))
        self.h_var = tk.StringVar(value="2.0")
        ttk.Entry(r, textvariable=self.h_var, width=6).pack(side="left",
                                                           padx=4)
        r = ttk.Frame(f2)
        r.pack(fill="x", padx=6, pady=2)
        self.multi_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(r, text="多截面", variable=self.multi_var,
                        command=self._toggle_multi).pack(side="left")
        ttk.Label(r, text="z 列表 [mm]").pack(side="left", padx=(5, 0))
        self.zlist_var = tk.StringVar(value="10,20,30,40,50")
        ttk.Entry(r, textvariable=self.zlist_var, width=18).pack(
            side="left", padx=3)
        self.spanavg_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(r, text="展向平均", variable=self.spanavg_var).pack(
            side="left", padx=(4, 0))

        r = ttk.Frame(f2)
        r.pack(fill="x", padx=6, pady=2)
        ttk.Label(r, text="nx").pack(side="left")
        self.nx_var = tk.StringVar(value="400")
        ttk.Entry(r, textvariable=self.nx_var, width=6).pack(side="left",
                                                            padx=3)
        ttk.Label(r, text="ny").pack(side="left", padx=(8, 0))
        self.ny_var = tk.StringVar(value="400")
        ttk.Entry(r, textvariable=self.ny_var, width=6).pack(side="left",
                                                            padx=3)
        ttk.Label(r, text="插值").pack(side="left", padx=(8, 0))
        self.interp_var = tk.StringVar(value="3D-IDW（去纹理）")
        ttk.Combobox(r, textvariable=self.interp_var, width=14, state="readonly",
                     values=["3D-IDW（去纹理）", "线性", "最近"]).pack(
            side="left", padx=3)

        r = ttk.Frame(f2)
        r.pack(fill="x", padx=6, pady=2)
        ttk.Label(r, text="切片平滑 [mm]").pack(side="left")
        self.smooth_var = tk.StringVar(value="0.5")
        ttk.Entry(r, textvariable=self.smooth_var, width=6).pack(
            side="left", padx=4)
        ttk.Label(r, text="0=不平滑；腔口竖条纹建议 0.5–1",
                  foreground=MUTED).pack(side="left", padx=4)

        self.bounds_var = {
            "xmin": tk.StringVar(), "xmax": tk.StringVar(),
            "ymin": tk.StringVar(), "ymax": tk.StringVar()}
        for i, (k, lab) in enumerate((("xmin", "x min [mm]"),
                                      ("xmax", "x max [mm]"),
                                      ("ymin", "y min [mm]"),
                                      ("ymax", "y max [mm]"))):
            rr = ttk.Frame(f2)
            rr.pack(fill="x", padx=6, pady=1)
            ttk.Label(rr, text=lab, width=12).pack(side="left")
            ttk.Entry(rr, textvariable=self.bounds_var[k], width=14).pack(
                side="left", padx=4)
        br = ttk.Frame(f2)
        br.pack(fill="x", padx=6, pady=(3, 0))
        ttk.Button(br, text="聚焦腔体", width=9,
                   command=self._focus_cavity).pack(side="left")
        self.follow_comsol = tk.BooleanVar(value=False)
        ttk.Checkbutton(br, text="范围跟随 COMSOL 全区域",
                        variable=self.follow_comsol,
                        command=self._follow_changed).pack(side="left",
                                                           padx=6)
        self.res_lbl = ttk.Label(f2, text="", foreground=MUTED)
        self.res_lbl.pack(anchor="w", padx=6, pady=(2, 0))
        self.mask_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(f2, text="屏蔽腔外固体（y<0 且腔外为 NaN）",
                        variable=self.mask_var).pack(anchor="w", padx=6,
                                                     pady=(2, 6))
        for v in (self.nx_var, self.ny_var, *self.bounds_var.values()):
            v.trace_add("write", lambda *a: self._update_res())

        # ---- 3. 声场
        f3 = ttk.LabelFrame(par, text=" 3. 声场（p_a / u_a） ")
        f3.pack(fill="x", padx=4, pady=6)
        self.comsol_var = tk.StringVar()
        r = ttk.Frame(f3)
        r.pack(fill="x", padx=6, pady=(6, 2))
        ttk.Label(r, text="声源").pack(side="left")
        self.pa_var = tk.StringVar(value="总压 f0 分量")
        self.pa_cb = ttk.Combobox(
            r, textvariable=self.pa_var, width=30, state="readonly",
            values=["总压 f0 分量",
                    "COMSOL 声压（由 p 求 u_a）",
                    "COMSOL 声压（直接用 u,v）",
                    "MPT 声压（密度源）",
                    "MPT 声压（完整线性 S_H+S_A）"])
        self.pa_cb.pack(side="left", padx=4)
        r = ttk.Frame(f3)
        r.pack(fill="x", padx=6, pady=2)
        ttk.Label(r, text="COMSOL 文件").pack(side="left")
        ttk.Entry(r, textvariable=self.comsol_var, width=30).pack(
            side="left", padx=4)
        ttk.Button(r, text="浏览…", width=7,
                   command=self.choose_comsol).pack(side="left")
        r = ttk.Frame(f3)
        r.pack(fill="x", padx=6, pady=2)
        ttk.Button(r, text="读取 COMSOL", width=13,
                   command=self.read_comsol_file).pack(side="left")
        ttk.Button(r, text="列映射…", width=9,
                   command=self.colmap_dialog).pack(side="left", padx=4)
        self.comsol_lbl = ttk.Label(f3, text="", foreground=MUTED,
                                    wraplength=380, font=("Consolas", 8))
        self.comsol_lbl.pack(anchor="w", padx=6, pady=(2, 0))
        self.align_lbl = ttk.Label(f3, text="", foreground=MUTED,
                                   wraplength=380, font=("Consolas", 8))
        self.align_lbl.pack(anchor="w", padx=6, pady=(0, 4))

        r = ttk.Frame(f3)
        r.pack(fill="x", padx=6, pady=2)
        ttk.Label(r, text="f0 [Hz]").pack(side="left")
        self.f0_var = tk.StringVar(value="554.9")
        self.f0_cb = ttk.Combobox(r, textvariable=self.f0_var, width=10)
        self.f0_cb.pack(side="left", padx=4)
        ttk.Button(r, text="流场谱峰", width=9,
                   command=self.auto_f0).pack(side="left")
        r = ttk.Frame(f3)
        r.pack(fill="x", padx=6, pady=2)
        ttk.Label(r, text="ρ0 [kg/m³]").pack(side="left")
        self.rho_var = tk.StringVar(value="1.225")
        ttk.Entry(r, textvariable=self.rho_var, width=7).pack(side="left",
                                                             padx=4)
        ttk.Label(r, text="c0 [m/s]").pack(side="left", padx=(6, 0))
        self.c_var = tk.StringVar(value="343")
        ttk.Entry(r, textvariable=self.c_var, width=6).pack(side="left",
                                                            padx=4)
        ttk.Label(r, text="展向 [mm]").pack(side="left", padx=(6, 0))
        self.span_var = tk.StringVar(value="60")
        ttk.Entry(r, textvariable=self.span_var, width=6).pack(side="left",
                                                               padx=4)

        r = ttk.Frame(f3)
        r.pack(fill="x", padx=6, pady=2)
        ttk.Label(r, text="COMSOL 平滑 [mm]").pack(side="left")
        self.csmooth_var = tk.StringVar(value="4.0")
        ttk.Entry(r, textvariable=self.csmooth_var, width=6).pack(
            side="left", padx=4)
        ttk.Label(r, text="0=不平滑；COMSOL 网格粗时用 3–5 mm",
                  foreground=MUTED).pack(side="left")

        r = ttk.Frame(f3)
        r.pack(fill="x", padx=6, pady=2)
        self.mpt_top = tk.BooleanVar(value=True)
        ttk.Checkbutton(r, text="MPT 顶部 p_A=0（开口）",
                        variable=self.mpt_top).pack(side="left")
        ttk.Label(r, text="MPT 由同一批快照算 p_A，无需 COMSOL/标定",
                  foreground=MUTED).pack(side="left", padx=6)

        self.align_auto = tk.BooleanVar(value=True)
        ttk.Checkbutton(f3, text="自动对齐腔体（COMSOL → PyFR 坐标）",
                        variable=self.align_auto).pack(anchor="w", padx=6,
                                                       pady=(3, 0))
        r = ttk.Frame(f3)
        r.pack(fill="x", padx=6, pady=2)
        ttk.Label(r, text="dx [mm]").pack(side="left")
        self.dx_var = tk.StringVar(value="0")
        ttk.Entry(r, textvariable=self.dx_var, width=7).pack(side="left",
                                                            padx=3)
        ttk.Label(r, text="dy [mm]").pack(side="left", padx=(8, 0))
        self.dy_var = tk.StringVar(value="0")
        ttk.Entry(r, textvariable=self.dy_var, width=7).pack(side="left",
                                                            padx=3)
        ttk.Label(r, text="缩放").pack(side="left", padx=(8, 0))
        self.scale_var = tk.StringVar(value="1")
        ttk.Entry(r, textvariable=self.scale_var, width=6).pack(side="left",
                                                               padx=3)

        r = ttk.Frame(f3)
        r.pack(fill="x", padx=6, pady=4)
        ttk.Label(r, text="标定").pack(side="left")
        self.calib_var = tk.StringVar(value="幅值+相位（推荐）")
        ttk.Combobox(r, textvariable=self.calib_var, width=16,
                     state="readonly",
                     values=["幅值+相位（推荐）", "仅相位", "不标定（相对）"]).pack(
            side="left", padx=4)
        r = ttk.Frame(f3)
        r.pack(fill="x", padx=6, pady=(0, 6))
        ttk.Label(r, text="参考点 x,y [mm]").pack(side="left")
        self.refx_var = tk.StringVar(value="40")
        self.refy_var = tk.StringVar(value="-110")
        ttk.Entry(r, textvariable=self.refx_var, width=6).pack(side="left",
                                                              padx=3)
        ttk.Entry(r, textvariable=self.refy_var, width=6).pack(side="left")

        # ---- 4. 计算
        f4 = ttk.LabelFrame(par, text=" 4. 计算 ")
        f4.pack(fill="x", padx=4, pady=6)
        ttk.Button(f4, text="计算 Howe 声功率", width=22,
                   command=self.compute).pack(pady=(6, 3))
        self.info_lbl = ttk.Label(f4, text="", foreground=INK2,
                                  wraplength=380, justify="left")
        self.info_lbl.pack(anchor="w", padx=6, pady=(0, 6))

    def _build_display(self, par):
        top = ttk.Frame(par)
        top.pack(fill="x", pady=(0, 4))
        ttk.Label(top, text="显示").pack(side="left")
        self.field_var = tk.StringVar(value="P_H")
        self.field_cb = ttk.Combobox(
            top, textvariable=self.field_var, width=18, state="readonly",
            values=["P_H", "P11", "P12", "P21", "P22", "P1", "P2",
                    "|P_H|", "沿 x 源汇分区", "展向截面比较",
                    "p_a 实部", "|p_a|",
                    "p_H（MPT）实部", "|p_H（MPT）|",
                    "u_a 实部", "v_a 实部", "u_a x/y 双联图", "|u_a|",
                    "ω′ 实部", "|ω′|", "Ω0（时均涡量）", "U0", "V0"])
        self.field_cb.pack(side="left", padx=4)
        self.field_cb.bind("<<ComboboxSelected>>", self._field_changed)
        ttk.Label(top, text="色标 min").pack(side="left", padx=(10, 0))
        self.cmin_var = tk.StringVar()
        ttk.Entry(top, textvariable=self.cmin_var, width=8).pack(side="left",
                                                                padx=3)
        ttk.Label(top, text="max").pack(side="left")
        self.cmax_var = tk.StringVar()
        ttk.Entry(top, textvariable=self.cmax_var, width=8).pack(side="left",
                                                                padx=3)
        ttk.Button(top, text="自动色标", width=8,
                   command=self._auto_clim).pack(side="left", padx=4)

        self.inst_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(top, text="瞬时 P(t)", variable=self.inst_var,
                        command=self._toggle_inst).pack(side="left",
                                                        padx=(12, 2))
        self.play_btn = ttk.Button(top, text="播放", width=6,
                                   command=self.play_pause)
        self.play_btn.pack(side="left", padx=2)
        ttk.Label(top, text="fps").pack(side="left", padx=(6, 0))
        self.fps_var = tk.StringVar(value="8")
        ttk.Entry(top, textvariable=self.fps_var, width=4).pack(side="left",
                                                               padx=2)
        ttk.Label(top, text="步长°").pack(side="left", padx=(6, 0))
        self.step_var = tk.StringVar(value="10")
        ttk.Entry(top, textvariable=self.step_var, width=4).pack(side="left",
                                                                padx=2)
        self.phase_var = tk.DoubleVar(value=0.0)
        self.phase = ttk.Scale(top, from_=0, to=360, variable=self.phase_var,
                               command=self._phase_moved)
        self.phase.pack(side="left", fill="x", expand=True, padx=6)
        self.phase_lbl = ttk.Label(top, text="0°", width=5)
        self.phase_lbl.pack(side="left")

        exp = ttk.Frame(par)
        exp.pack(fill="x", pady=(0, 4))
        for txt, cmd in (("导出 PNG", self.save_png),
                         ("导出 CSV", self.save_csv),
                         ("导出 VTU", self.save_vtu),
                         ("导出 Tecplot", self.save_tecplot),
                         ("导出 NPZ", self.save_npz),
                         ("导出 GIF", self.save_gif),
                         ("导出积分 CSV", self.save_integrals),
                         ("x 分段积分", self.save_xbins)):
            ttk.Button(exp, text=txt, width=11, command=cmd).pack(
                side="left", padx=3)

        diag = ttk.Frame(par)
        diag.pack(fill="x", pady=(0, 4))
        ttk.Label(diag, text="显示平滑 [mm]").pack(side="left")
        self.dsm_var = tk.StringVar(value="0")
        ttk.Entry(diag, textvariable=self.dsm_var, width=5).pack(
            side="left", padx=3)
        ttk.Label(diag, text="x 分箱 [mm]").pack(side="left", padx=(10, 0))
        self.xbin_var = tk.StringVar(value="10")
        ttk.Entry(diag, textvariable=self.xbin_var, width=5).pack(
            side="left", padx=3)
        ttk.Label(diag, text="（平滑只影响显示；分段积分用原始 P_H）",
                  foreground=MUTED).pack(side="left", padx=(6, 0))

        probe = ttk.Frame(par)
        probe.pack(fill="x", pady=(0, 4))
        ttk.Label(probe, text="查询点 x,y [mm]").pack(side="left")
        self.probe_x_var = tk.StringVar(value="40")
        self.probe_y_var = tk.StringVar(value="-110")
        ttk.Entry(probe, textvariable=self.probe_x_var, width=7).pack(
            side="left", padx=3)
        ttk.Entry(probe, textvariable=self.probe_y_var, width=7).pack(
            side="left", padx=3)
        ttk.Button(probe, text="查询该点", width=10,
                   command=self.probe_point).pack(side="left", padx=6)
        self.inst_no1 = tk.BooleanVar(value=False)
        ttk.Checkbutton(probe, text="瞬时去一阶项",
                        variable=self.inst_no1,
                        command=self._toggle_no1).pack(side="left",
                                                       padx=(8, 0))
        ttk.Label(probe, text="（把 P_H、Ω0、ω′、u_a 等一起打印到日志）",
                  foreground=MUTED).pack(side="left")

        self.fig = Figure(figsize=(9.2, 6.9), dpi=100, facecolor=SURF)
        self.can = FigureCanvasTkAgg(self.fig, master=par)
        tb = NavigationToolbar2Tk(self.can, par, pack_toolbar=False)
        tb.update()
        tb.pack(side="bottom", fill="x")
        self.can.get_tk_widget().pack(fill="both", expand=True)
        self.ax = self.fig.add_subplot(111)
        self.ax.set_facecolor(SURF)
        self.ax.text(0.5, 0.5, "读取流场与声场后点『计算 Howe 声功率』",
                     transform=self.ax.transAxes, ha="center", va="center",
                     color=MUTED)
        self.ax.set_axis_off()
        self.can.draw_idle()

    def _build_status(self, par):
        f = ttk.LabelFrame(par, text=" 信息 / 日志 ")
        f.pack(side="bottom", fill="x", pady=(6, 0))
        prow = ttk.Frame(f)
        prow.pack(fill="x", padx=6, pady=(6, 2))
        self.pbar = ttk.Progressbar(prow, mode="determinate")
        self.pbar.pack(side="left", fill="x", expand=True)
        self.plbl = ttk.Label(prow, text="就绪", foreground=MUTED, width=40,
                              anchor="w")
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

    # ============================================================ 日志/状态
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
        """MPT 计算阶段的进度条 + 状态文字（0..1）。"""
        frac = max(0.0, min(1.0, float(frac)))
        try:
            self.pbar.configure(maximum=1000, value=int(frac * 1000))
        except Exception:
            pass
        self._status("%s%s · %.0f%%"
                     % (getattr(self, "_mpt_prefix", ""), msg,
                        frac * 100.0))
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

    def choose_comsol(self):
        p = filedialog.askopenfilename(
            title="选择 COMSOL 声场",
            filetypes=[("COMSOL 文本/VTU/NPZ", "*.txt *.csv *.vtu *.npz"),
                       ("所有文件", "*.*")])
        if p:
            self.comsol_var.set(p)
            self.read_comsol_file()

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
        mesh = self.mesh_var.get().strip() or hc.find_mesh_for(sol)
        if not mesh or not os.path.isfile(mesh):
            messagebox.showwarning(
                "提示", "找不到 .pyfrm 网格（解文件里没有网格）。\n"
                        "请手动选择网格文件。")
            return
        try:
            self._status("读取网格与解元数据…")
            self.mesh = hc.PyFRMesh(mesh)
            self.meta = hc.PyFRSolution(sol, self.mesh)
            self.mesh_var.set(mesh)
            self.folder = os.path.dirname(os.path.abspath(sol))
            self._cache = None
            self.res = None
            self.refresh_files()
            self.file_lbl.configure(
                text="解：%s\n网格：%s"
                     % (os.path.basename(sol), os.path.basename(mesh)))
            b = self.mesh.bounds
            if not any(self.bounds_var[k].get() for k in
                       ("xmin", "xmax", "ymin", "ymax")):
                # 与 slice 的『聚焦腔体』一致：腔体 + 10 mm 留白
                x0 = hc.CAV[0] - hc.MARGIN
                x1 = hc.CAV[1] + hc.MARGIN
                y0 = hc.CAV[2] - hc.MARGIN
                y1 = hc.CAV[3] + hc.MARGIN
                for k, v in (("xmin", x0), ("xmax", x1),
                             ("ymin", y0), ("ymax", y1)):
                    self.bounds_var[k].set("%.2f" % (v * 1e3))
            self._update_res()
            if self.follow_comsol.get() and self.cs is not None:
                self._set_bounds_from_comsol()
                self._update_res()
            self._say("已读取流场：%s" % os.path.basename(sol))
            self._say(self.mesh.summary(), clear=False)
            self._status("就绪")
            if self.cs is not None:
                self._suggest_align()
        except Exception:
            tb = traceback.format_exc(limit=4)
            self._say("读取流场失败：\n" + tb)
            messagebox.showerror("读取失败", tb)

    def read_comsol_file(self):
        p = self.comsol_var.get().strip()
        if not p or not os.path.isfile(p):
            messagebox.showinfo("提示", "请选择 COMSOL 声场文件。")
            return
        try:
            self._status("读取 COMSOL…")
            self.cs = hc.read_comsol(p, self.colmap)
            self._cache = None
            cs = self.cs
            f = cs.get("freq")
            # 读了 COMSOL 声场，默认就用它（可再切回总压）
            if self.pa_var.get() == "总压 f0 分量":
                self.pa_var.set("COMSOL 声压（由 p 求 u_a）")
            self.comsol_lbl.configure(
                text="%d 点  x %.3f..%.3f  y %.3f..%.3f m\n"
                     "p 实部 %.3g..%.3g Pa   本征频率 %s"
                     % (cs["n"], cs["x"].min(), cs["x"].max(),
                        cs["y"].min(), cs["y"].max(),
                        np.nanmin(np.real(cs["p"])),
                        np.nanmax(np.real(cs["p"])),
                        ("%.2f Hz" % f) if f else "未识别"))
            self.align_lbl.configure(text="")
            if f and not self.f0_var.get().strip():
                self.f0_var.set("%.2f" % f)
            self._suggest_align()
            if self.follow_comsol.get():
                self._set_bounds_from_comsol()
            self._say("已读取 COMSOL：%s" % os.path.basename(p))
            if cs.get("names"):
                self._say("  列名：%s" % " ".join(cs["names"]), clear=False)
            self._status("就绪")
        except Exception:
            tb = traceback.format_exc(limit=4)
            self._say("读取 COMSOL 失败：\n" + tb)
            messagebox.showerror("COMSOL 读取失败", tb)

    def _toggle_multi(self):
        if self.multi_var.get():
            self._say("多截面：每个快照只读一次文件，取 z 列表的多个平面；"
                      "勾『展向平均』显示平均场，不勾则显示最接近"
                      "『z 位置』的单个平面。", clear=False)

    def _focus_cavity(self):
        """范围取腔体 + MARGIN（与 slice 的『聚焦腔体』一致）。"""
        vals = (hc.CAV[0] - hc.MARGIN, hc.CAV[1] + hc.MARGIN,
                hc.CAV[2] - hc.MARGIN, hc.CAV[3] + hc.MARGIN)
        for k, v in zip(("xmin", "xmax", "ymin", "ymax"), vals):
            self.bounds_var[k].set("%.2f" % (v * 1e3))
        self._update_res()
        self._say("范围已聚焦腔体：x %.0f..%.0f mm，y %.0f..%.0f mm"
                  % tuple(v * 1e3 for v in vals), clear=False)

    def _follow_changed(self):
        if not self.follow_comsol.get():
            return
        if self.cs is None:
            messagebox.showinfo("提示", "先读取 COMSOL 声场文件，"
                                        "或取消“范围跟随 COMSOL 全区域”。")
            self.follow_comsol.set(False)
            return
        self._set_bounds_from_comsol()
        self._update_res()
        self._say("范围已设为 COMSOL 全区域；看腔体核心请点『聚焦腔体』。",
                  clear=False)

    def _update_res(self):
        try:
            x0 = hc._fnum(self.bounds_var["xmin"].get(), None)
            x1 = hc._fnum(self.bounds_var["xmax"].get(), None)
            y0 = hc._fnum(self.bounds_var["ymin"].get(), None)
            y1 = hc._fnum(self.bounds_var["ymax"].get(), None)
            nx = hc._fnum(self.nx_var.get(), None)
            ny = hc._fnum(self.ny_var.get(), None)
            if None in (x0, x1, y0, y1, nx, ny) or nx < 2 or ny < 2:
                return
            dx = (x1 - x0) / (nx - 1)
            dy = (y1 - y0) / (ny - 1)
            self.res_lbl.configure(
                text="网格 ≈ %.3f × %.3f mm（%d×%d）" % (dx, dy, nx, ny))
        except Exception:
            pass

    def _set_bounds_from_comsol(self):
        cs = self.cs
        if cs is None:
            return
        dx, dy, sc = self._align()
        xs = np.asarray(cs["x"], float) * sc + dx
        ys = np.asarray(cs["y"], float) * sc + dy
        ok = np.isfinite(xs) & np.isfinite(ys)
        if ok.sum() < 4:
            return
        for k, v in (("xmin", np.nanmin(xs[ok])), ("xmax", np.nanmax(xs[ok])),
                     ("ymin", np.nanmin(ys[ok])), ("ymax", np.nanmax(ys[ok]))):
            self.bounds_var[k].set("%.2f" % (v * 1e3))
        self._update_res()

    def _suggest_align(self):
        if self.cs is None or not self.align_auto.get():
            return
        dx, dy, good, msg = hc.suggest_alignment(self.cs)
        self.dx_var.set("%.2f" % (dx * 1e3))
        self.dy_var.set("%.2f" % (dy * 1e3))
        self.align_lbl.configure(text=msg)
        self._say("  " + msg, clear=False)
        if self.follow_comsol.get():
            self._set_bounds_from_comsol()

    def _align(self):
        dx = hc._fnum(self.dx_var.get(), 0.0) * 1e-3
        dy = hc._fnum(self.dy_var.get(), 0.0) * 1e-3
        sc = hc._fnum(self.scale_var.get(), 1.0)
        return dx, dy, sc

    def colmap_dialog(self):
        win = tk.Toplevel(self)
        win.title("COMSOL 列映射（1 基列号，0=不用）")
        win.geometry("380x340")
        vars_ = {}
        rows = [("x", "x 列"), ("y", "y 列"), ("z", "z 列"),
                ("p", "p 实部/幅值列"), ("p_im", "p 虚部/相位列"),
                ("u", "u 实部列"), ("u_im", "u 虚部列"),
                ("v", "v 实部列"), ("v_im", "v 虚部列"),
                ("w", "w 实部列"), ("w_im", "w 虚部列")]
        for i, (k, lab) in enumerate(rows):
            ttk.Label(win, text=lab).grid(row=i, column=0, sticky="w",
                                          padx=8, pady=2)
            v = tk.StringVar(value=str((self.colmap or {}).get(k, "")))
            vars_[k] = v
            ttk.Entry(win, textvariable=v, width=8).grid(row=i, column=1,
                                                          sticky="w", padx=6)
        ttk.Label(win, text="模式").grid(row=len(rows), column=0, sticky="w",
                                         padx=8, pady=4)
        mode = tk.StringVar(value=(self.colmap or {}).get("mode", "自动"))
        ttk.Combobox(win, textvariable=mode, width=10, state="readonly",
                     values=["自动", "real", "reim", "ampphase"]).grid(
            row=len(rows), column=1, sticky="w", padx=6)
        ttk.Label(win, text="相位单位").grid(row=len(rows) + 1, column=0,
                                             sticky="w", padx=8, pady=4)
        punit = tk.StringVar(
            value=(self.colmap or {}).get("phase_unit", "自动"))
        ttk.Combobox(win, textvariable=punit, width=10, state="readonly",
                     values=["自动", "deg", "rad"]).grid(
            row=len(rows) + 1, column=1, sticky="w", padx=6)

        def ok():
            cm = {}
            for k, v in vars_.items():
                s = v.get().strip()
                if s:
                    cm[k] = int(float(s))
            if mode.get() != "自动":
                cm["mode"] = mode.get()
            if punit.get() != "自动":
                cm["phase_unit"] = punit.get()
            self.colmap = cm or None
            win.destroy()
            self.read_comsol_file()

        ttk.Button(win, text="应用并重读", command=ok).grid(
            row=len(rows) + 2, column=0, columnspan=2, pady=8)

    # ============================================================ 参数
    def _params(self):
        pos = hc._fnum(self.pos_var.get(), None)
        h = hc._fnum(self.h_var.get(), None)
        if pos is None or h is None:
            raise ValueError("z 位置/厚度不是有效数字。")
        pos *= 1e-3
        h *= 1e-3
        if h <= 0:
            raise ValueError("厚度必须为正。")
        nx = int(np.clip(hc._fnum(self.nx_var.get(), 400), 32, 2000))
        ny = int(np.clip(hc._fnum(self.ny_var.get(), 400), 32, 2000))
        b = [hc._fnum(self.bounds_var[k].get(), None)
             for k in ("xmin", "xmax", "ymin", "ymax")]
        if any(v is None for v in b):
            raise ValueError("x/y 范围不完整。")
        bounds = (b[0] * 1e-3, b[1] * 1e-3, b[2] * 1e-3, b[3] * 1e-3)
        method = {"3D-IDW（去纹理）": "idw", "线性": "linear",
                  "最近": "nearest"}.get(self.interp_var.get(), "idw")
        positions = None
        if bool(self.multi_var.get()):
            vals = []
            for s in re.split(r"[,，;；\s]+", self.zlist_var.get()):
                if not s.strip():
                    continue
                v = hc._fnum(s, None)
                if v is None:
                    raise ValueError("z 列表里有非数字：%s" % s)
                vals.append(v * 1e-3)
            if len(vals) < 2:
                raise ValueError("多截面至少需要两个 z 位置。")
            positions = vals
        return dict(pos=pos, h=h, nx=nx, ny=ny, bounds=bounds,
                    method=method, mask=bool(self.mask_var.get()),
                    positions=positions)

    def _f0(self):
        f0 = hc._fnum(self.f0_var.get(), None)
        if f0 is None or f0 <= 0:
            raise ValueError("f0 必须是正数。")
        return f0

    def _calib_mode(self):
        return {"幅值+相位（推荐）": "amp_phase", "仅相位": "phase",
                "不标定（相对）": "none"}.get(self.calib_var.get(),
                                              "amp_phase")

    # ============================================================ 读取快照
    def _job_key(self, p):
        return (os.path.abspath(self.mesh.path), p["pos"], p["h"], p["nx"],
                p["ny"], p["bounds"], p["method"], p["mask"],
                tuple(p.get("positions") or ()), tuple(self.files))

    def _load_snapshots(self, p, progress=True):
        key = self._job_key(p)
        if self._cache is not None and self._cache["key"] == key:
            self._say("复用已读入的快照（%d 个）。"
                      % len(self._cache["good"]), clear=True)
            return self._cache["good"]
        self.files = sorted(glob.glob(os.path.join(self.folder, "*.pyfrs")))
        if len(self.files) < 4:
            raise ValueError("同目录至少需要 4 个 .pyfrs。")
        jobs = [dict(path=fn, pos=p["pos"], h=p["h"], nx=p["nx"],
                     ny=p["ny"], bounds=p["bounds"], method=p["method"],
                     mask=p["mask"],
                     positions=p.get("positions")) for fn in self.files]
        n = len(jobs)
        self._cancel = False
        nproc = hc.auto_nproc(n)
        th_note = ("并行 %d 进程（本机 %d 逻辑核）" % (nproc, hc._CPU)
                   if nproc > 1 else "串行")
        self._say("读取 %d 个快照：%s…" % (n, th_note), clear=True)
        self.pbar.configure(maximum=n, value=0)
        t0 = time.time()

        def on_done(k, nn, r):
            v = min(float(self.pbar["maximum"]),
                    float(self.pbar["value"]) + 1.0)
            self.pbar.configure(value=v)
            self._status("读取快照 %d/%d · %.1f s"
                         % (self.pbar["value"], nn, time.time() - t0))
            self._say("[%d/%d] %s"
                      % (self.pbar["value"], nn,
                         os.path.basename(jobs[k]["path"])), clear=False)
            try:
                self.update()
            except Exception:
                pass

        res = hc.map_jobs(jobs, mesh=self.mesh, mesh_path=self.mesh.path,
                          nproc=nproc, on_done=on_done,
                          should_cancel=lambda: self._cancel,
                          on_msg=lambda s: self._say(s, clear=False))
        good = []
        for fn, r in zip(self.files, res):
            if not r or not r.get("ok"):
                msg = ((r or {}).get("error") or "未知错误").strip()
                self._say("  跳过 %s：%s" % (os.path.basename(fn),
                                            msg.splitlines()[-1]),
                          clear=False)
                continue
            if not np.isfinite(r.get("t", np.nan)):
                self._say("  跳过 %s：缺少时间 tcurr"
                          % os.path.basename(fn), clear=False)
                continue
            good.append(r)
        if len(good) < 4:
            raise ValueError("有效快照不足（%d 个）。" % len(good))
        good.sort(key=lambda r: r["t"])
        self._cache = dict(key=key, good=good)
        self._say("快照读取完成：%d/%d 有效，用时 %.1f s"
                  % (len(good), n, time.time() - t0), clear=False)
        return good

    # ============================================================ f0
    def _snap_plane(self, r, k=0):
        """单截面结果直接返回；多截面结果返回第 k 个平面。"""
        if "planes" in r:
            pls = r.get("planes") or []
            return pls[k] if 0 <= k < len(pls) else None
        return r

    def _snap_Z(self, r, key, k=0):
        pl = self._snap_plane(r, k)
        return None if pl is None else pl["Z"][key]

    def auto_f0(self):
        """用参考点压力时程的谱峰定 f0（需要先读入快照）。"""
        if self.meta is None or self.mesh is None:
            messagebox.showinfo("提示", "先读取流场。")
            return
        try:
            p = self._params()
            good = self._load_snapshots(p)
            pl0 = self._snap_plane(good[0], 0)
            if pl0 is None:
                raise ValueError("第一个展向平面没有数据。")
            gu = np.asarray(pl0["gu"], float)
            gv = np.asarray(pl0["gv"], float)
            rx = hc._fnum(self.refx_var.get(), 40.0) * 1e-3
            ry = hc._fnum(self.refy_var.get(), -110.0) * 1e-3
            i = int(np.argmin(np.abs(gu - rx)))
            j = int(np.argmin(np.abs(gv - ry)))
            series, times = [], []
            for r in good:
                z = self._snap_Z(r, "p", 0)
                if z is None:
                    continue
                series.append(float(np.asarray(z)[j, i]))
                times.append(r["t"])
            series = np.array(series)
            times = np.array(times)
            peak, f, amp = hc.spectrum_peak(series, times, 50, 5000)
            if peak is None:
                raise ValueError("谱峰计算失败（有效点太少）。")
            self.f0_var.set("%.2f" % peak)
            self.f0_cb.configure(values=["%.2f" % x for x in f
                                         if 50 <= x <= 5000][::max(
                                             1, len(f) // 400)])
            self._say("参考点 (%.0f, %.0f) mm 谱峰：%.2f Hz"
                      % (rx * 1e3, ry * 1e3, peak), clear=False)
            self._status("f0 = %.2f Hz" % peak)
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
            f0 = self._f0()
            rho0 = hc._fnum(self.rho_var.get(), 1.225)
            c0 = hc._fnum(self.c_var.get(), 343.0)
            span = max(1e-6, hc._fnum(self.span_var.get(), 60.0) * 1e-3)
            csmooth = max(0.0, min(20.0, hc._fnum(
                self.csmooth_var.get(), 4.0)))
            smooth_mm = max(0.0, min(20.0, hc._fnum(
                self.smooth_var.get(), 0.5)))
            pa_choice = self.pa_var.get()
            if pa_choice.startswith("MPT"):
                pa_kind = "mpt_full" if "完整" in pa_choice else "mpt"
            elif pa_choice.startswith("COMSOL"):
                pa_kind = "comsol"
            else:
                pa_kind = "total"
            comsol_vel = pa_choice.endswith("u,v）")
            if pa_kind == "comsol" and self.cs is None:
                messagebox.showinfo("提示", "请先读取 COMSOL 声场文件。")
                return
            mpt_top = bool(self.mpt_top.get())
            dx, dy, sc = self._align()
            calib = self._calib_mode()
            ref = (hc._fnum(self.refx_var.get(), 40.0) * 1e-3,
                   hc._fnum(self.refy_var.get(), -110.0) * 1e-3)
        except Exception as e:
            messagebox.showwarning("参数不完整", str(e))
            return
        self.files = sorted(glob.glob(os.path.join(self.folder, "*.pyfrs")))
        if len(self.files) < 4:
            messagebox.showinfo("提示", "同目录至少需要 4 个 .pyfrs。")
            return
        npl = len(p["positions"]) if p.get("positions") else 1
        est = (len(self.files) * 4 * p["nx"] * p["ny"] * 4 / 2**30 * npl)
        note = ("\n⚠ 快照常驻内存约 %.1f GB" % est) if est > 1.0 else ""
        zdesc = ("z 列表 %s mm（%s）"
                 % (self.zlist_var.get(),
                    "展向平均" if self.spanavg_var.get() else "取最近截面")
                 if npl > 1 else "z = %.2f mm" % (p["pos"] * 1e3))
        extra = ("COMSOL 平滑 %.1f mm" % csmooth
                 if pa_kind in ("comsol", "total") else
                 "MPT 2D 求解（%d×%d，约 %d 次 Poisson）"
                 % (p["ny"], p["nx"],
                    4 if pa_kind == "mpt_full" else 1))
        if smooth_mm > 0:
            extra += "，切片平滑 %.2f mm" % smooth_mm
        if not messagebox.askyesno(
                "Howe 声功率",
                "f0 = %.1f Hz，ρ0 = %.3g，c0 = %.0f，展向 %.0f mm\n"
                "快照 %d 个，网格 %d×%d，%s，%s\n"
                "声场：%s%s\n\n计算 P11/P12/P21/P22 与 P_H。"
                % (f0, rho0, c0, span * 1e3, len(self.files), p["nx"],
                   p["ny"], zdesc, extra, pa_choice, note)):
            return
        self._busy = True
        t0 = time.time()
        try:
            good = self._load_snapshots(p)
            self._status("计算 Howe…")
            self._say("计算 Howe：f0=%.2f Hz，N=%d…" % (f0, len(good)))
            self.update()
            if pa_kind == "comsol" and csmooth <= 0:
                self._say("提示：COMSOL 网格约 3.7 mm（p90 7.3 mm），"
                          "不平滑时 u_a 会有三角面片；建议 3–5 mm。",
                          clear=False)

            mpt_prog = self._prog if pa_kind in ("mpt", "mpt_full") else None
            if mpt_prog is not None:
                self.pbar.configure(maximum=1000, value=0)

            def run(g):
                return hc.compute_from_flow(
                    g, f0, pa_kind=pa_kind, rho0=rho0, c0=c0, span=span,
                    cs=self.cs, align=(dx, dy, sc), calib_mode=calib,
                    ref_xy=ref, comsol_velocity=comsol_vel,
                    comsol_smooth_mm=csmooth,
                    mpt_top_dirichlet=mpt_top, smooth_mm=smooth_mm,
                    prog=mpt_prog)

            self.multi = None
            if p.get("positions"):
                npl = len(good[0]["planes"])
                per = []
                for k in range(npl):
                    gg = []
                    for r in good:
                        pls = r.get("planes") or []
                        pl = pls[k] if k < len(pls) else None
                        if pl is None:
                            continue
                        gg.append(dict(t=r["t"], gu=pl["gu"], gv=pl["gv"],
                                       Z=pl["Z"]))
                    if len(gg) < 4:
                        self._say("  z=%.1f mm 有效快照不足，跳过"
                                  % (good[0]["planes"][k]["pos"] * 1e3),
                                  clear=False)
                        continue
                    self._mpt_prefix = ("z=%.0f mm "
                                        % (good[0]["planes"][k]["pos"] * 1e3))
                    rr = run(gg)
                    rr["z"] = good[0]["planes"][k]["pos"]
                    per.append((rr["z"], rr))
                if not per:
                    raise ValueError("多截面没有足够的有效平面。")
                gavg = []
                for r in good:
                    pls = r.get("planes") or []
                    if len(pls) != npl or any(pl is None for pl in pls):
                        continue
                    Z = {}
                    for k in ("u", "v", "p", "rho"):
                        st = np.stack([pl["Z"][k] for pl in pls])
                        cnt = np.sum(np.isfinite(st), axis=0)
                        summ = np.nansum(st, axis=0)
                        with np.errstate(invalid="ignore", divide="ignore"):
                            Z[k] = np.where(cnt > 0,
                                            summ / np.maximum(cnt, 1),
                                            np.nan)
                    gavg.append(dict(t=r["t"], gu=pls[0]["gu"],
                                     gv=pls[0]["gv"], Z=Z))
                if len(gavg) < 4:
                    raise ValueError("展向平均的有效快照不足。")
                self._mpt_prefix = "展向平均 "
                res_avg = run(gavg)
                self._mpt_prefix = ""
                self.multi = dict(planes=per, avg=res_avg)
                if bool(self.spanavg_var.get()):
                    res = res_avg
                else:
                    res = min(per, key=lambda x: abs(x[0] - p["pos"]))[1]
                self._say("展向截面比较（各平面独立标定）：", clear=False)
                for z, rr in per:
                    st = rr["ph_stats"]
                    Rs = ("∞" if not np.isfinite(st["R"])
                          else "%.3g" % st["R"])
                    dom = max(("P11", "P12", "P21", "P22"),
                              key=lambda q: abs(rr["ints"][q]))
                    self._say("  z=%5.1f mm  P_H=% .3e W  R=%s  %s=%.3e W"
                              % (z * 1e3, rr["ints"]["PH"], Rs, dom,
                                 rr["ints"][dom]), clear=False)
                phs = np.array([rr["ints"]["PH"] for _, rr in per])
                self._say("  展向平均：P_H=%.3e W；各面范围 %.3e .. %.3e W"
                          % (res_avg["ints"]["PH"], phs.min(), phs.max()),
                          clear=False)
            else:
                res = run(good)
            self.res = res
            self._inst_lim = None
            self._view_inst = bool(self.inst_var.get())
            self.draw()
            self._report(res, time.time() - t0)
        except Exception:
            tb = traceback.format_exc(limit=4)
            self._say("Howe 计算失败：\n" + tb)
            messagebox.showerror("Howe 失败", tb)
        finally:
            self._busy = False
            self._mpt_prefix = ""
            self._status("就绪")

    def _report(self, res, secs):
        st = res["ph_stats"]
        ints = res["ints"]
        dom = max(("P11", "P12", "P21", "P22"),
                  key=lambda k: abs(ints[k]))
        Rs = "∞" if not np.isfinite(st["R"]) else "%.3g" % st["R"]
        scl = ("—（MPT 无需标定）" if res.get("mpt") is not None
               else "%.3g" % abs(res["scale"]))
        txt = ("N=%d   Δf=%.1f Hz   %s\n"
               "P_H = %.3g W   ∫P⁺=%.3g  ∫P⁻=%.3g  ∫|P|=%.3g W   R=%s\n"
               "主导项 %s = %.3g W   |标定| = %s   用时 %.1f s"
               % (res["N"], res["fs"] / res["N"], res["src"], ints["PH"],
                  st["pos"], st["neg"], st["abs"], Rs, dom, ints[dom],
                  scl, secs))
        m = res.get("mpt")
        if m is not None:
            txt += ("\nMPT：%s，声能占比 ∫|p_A|²/∫|p|²=%.3g"
                    % ("完整线性 S_H+S_A" if m["mode"] == "full"
                       else "密度源",
                       m["ratio"]))
            if m.get("residual") is not None:
                txt += "，p_A+p_H−p 残差=%.3g" % m["residual"]
            txt += "，顶部%s" % ("p_A=0" if m["top_dirichlet"]
                                 else "全 Neumann")
        if res["ref_idx"] is not None:
            j, i = res["ref_idx"]
            txt += ("\n参考点 (%.1f, %.1f) mm  p_a=%.3g Pa"
                    % (res["gu"][i] * 1e3, res["gv"][j] * 1e3,
                       abs(res["pa"][j, i])))
        if getattr(self, "multi", None):
            txt += ("\n展向：%d 个截面%s"
                    % (len(self.multi["planes"]),
                       "（展向平均显示）" if self.spanavg_var.get()
                       else "（取最近截面）"))
        self.info_lbl.configure(text=txt)
        self._say("Howe 完成：P_H=%.3g W，∫P⁺=%.3g，∫P⁻=%.3g，"
                  "∫|P|=%.3g W，R=%s，主导 %s=%.3g W，用时 %.1f s"
                  % (ints["PH"], st["pos"], st["neg"], st["abs"], Rs,
                     dom, ints[dom], secs), clear=False)

    def probe_point(self):
        """查询最近网格点的 P_H 各项与 Ω0、ω′、u_a，用来核对腔内色块来源。"""
        if self.res is None:
            messagebox.showinfo("提示", "先计算 Howe。")
            return
        res = self.res
        x = hc._fnum(self.probe_x_var.get(), None)
        y = hc._fnum(self.probe_y_var.get(), None)
        if x is None or y is None:
            messagebox.showwarning("提示", "查询点坐标不是有效数字。")
            return
        i = int(np.argmin(np.abs(res["gu"] - x * 1e-3)))
        j = int(np.argmin(np.abs(res["gv"] - y * 1e-3)))
        H = res["H"]

        def c(v):
            v = complex(v)
            return "%.3g%+.3gj" % (v.real, v.imag)

        inside = (hc.CAV[0] <= res["gu"][i] <= hc.CAV[1] and
                  hc.CAV[2] <= res["gv"][j] <= hc.CAV[3])
        txt = ("查询点 (%.1f, %.1f) mm → 最近网格 (%.1f, %.1f) mm，%s\n"
               "  P11=%.3e  P12=%.3e  P21=%.3e  P22=%.3e  P_H=%.3e W/m³\n"
               "  Ω0=%.3e s⁻¹   ω′=%s s⁻¹   |ω′|=%.3e\n"
               "  U0=%.3e  V0=%.3e m/s   û=%s  v̂=%s m/s\n"
               "  p_a=%s Pa   u_a=%s  v_a=%s m/s   |u_a|=%.3e"
               % (res["gu"][i] * 1e3, res["gv"][j] * 1e3,
                  res["gu"][i] * 1e3, res["gv"][j] * 1e3,
                  "腔内" if inside else "腔外/主流",
                  H["P11"][j, i], H["P12"][j, i], H["P21"][j, i],
                  H["P22"][j, i], H["PH"][j, i], res["om0"][j, i],
                  c(res["what"][j, i]), abs(res["what"][j, i]),
                  res["U0"][j, i], res["V0"][j, i],
                  c(res["u_hat"][j, i]), c(res["v_hat"][j, i]),
                  c(res["pa"][j, i]), c(res["ua"][j, i]),
                  c(res["va"][j, i]),
                  float(np.sqrt(abs(res["ua"][j, i]) ** 2 +
                                abs(res["va"][j, i]) ** 2))))
        m = res.get("mpt")
        if m is not None:
            txt += ("\n  MPT: p_H=%s Pa" % c(m["ph"][j, i]))
        self._say(txt, clear=False)

    # ============================================================ 绘图
    def _field(self):
        res = self.res
        if res is None:
            return None, "（无结果）", False
        k = self.field_var.get()
        H = res["H"]
        if k == "P_H":
            return H["PH"], "P_H  [W/m³]", True
        if k in ("P11", "P12", "P21", "P22", "P1", "P2"):
            return H[k], "%s  [W/m³]" % k, True
        if k == "|P_H|":
            return np.abs(H["PH"]), "|P_H|  [W/m³]", False
        if k == "p_a 实部":
            return np.real(res["pa"]), "p_a 实部  [Pa]", True
        if k == "|p_a|":
            return np.abs(res["pa"]), "|p_a|  [Pa]", False
        if k in ("p_H（MPT）实部", "|p_H（MPT）|"):
            m = res.get("mpt")
            if m is None:
                return None, "（未选 MPT 声源）", False
            if k.startswith("|"):
                return np.abs(m["ph"]), "|p_H（MPT）|  [Pa]", False
            return np.real(m["ph"]), "p_H（MPT）实部  [Pa]", True
        if k == "u_a 实部":
            return np.real(res["ua"]), "u_a 实部  [m/s]", True
        if k == "v_a 实部":
            return np.real(res["va"]), "v_a 实部  [m/s]", True
        if k == "|u_a|":
            return (np.sqrt(np.abs(res["ua"]) ** 2 +
                            np.abs(res["va"]) ** 2),
                    "|u_a|  [m/s]", False)
        if k == "ω′ 实部":
            return np.real(res["what"]), "ω′ 实部  [1/s]", True
        if k == "|ω′|":
            return np.abs(res["what"]), "|ω′|  [1/s]", False
        if k == "Ω0（时均涡量）":
            return res["om0"], "Ω0（时均涡量）  [1/s]", True
        if k == "U0":
            return res["U0"], "U0  [m/s]", True
        if k == "V0":
            return res["V0"], "V0  [m/s]", True
        return H["PH"], "P_H  [W/m³]", True

    def _lim(self, Z, sym):
        cmin = hc._fnum(self.cmin_var.get(), None)
        cmax = hc._fnum(self.cmax_var.get(), None)
        if cmin is not None and cmax is not None and cmax > cmin:
            return cmin, cmax
        v = Z[np.isfinite(Z)]
        if v.size == 0:
            return -1, 1
        if sym:
            a = float(np.percentile(np.abs(v), 99.5))
            a = a if a > 0 else float(np.abs(v).max() or 1)
            return -a, a
        lo, hi = float(np.percentile(v, 1)), float(np.percentile(v, 99.5))
        if hi <= lo:
            hi = lo + 1e-12
        return lo, hi

    def draw(self):
        if self.res is None:
            return
        res = self.res
        # 整图重建：同时清掉所有坐标轴和色标，避免任何叠加
        self.fig.clf()
        self._cbar = None
        self._im = None
        self._inst_ready = False
        if self.field_var.get() == "u_a x/y 双联图":
            self._draw_ua_pair(res)
            return
        if self.field_var.get() == "沿 x 源汇分区":
            self._draw_x_profile(res)
            return
        if self.field_var.get() == "展向截面比较":
            self._draw_z_compare()
            return
        Z, lab, sym = self._field()
        if Z is None:
            self.ax = self.fig.add_axes([0.10, 0.10, 0.80, 0.80])
            self.ax.set_axis_off()
            self.ax.text(0.5, 0.5, lab, ha="center", va="center",
                         fontsize=12, color=INK2)
            self.can.draw_idle()
            return
        if self._view_inst and self.inst_var.get() and \
                self.field_var.get() == "P_H":
            no1 = bool(self.inst_no1.get())
            Z = hc.instant_howe(res, self.phase_var.get(),
                                remove_first_order=no1)
            lab = ("瞬时 P_H%s(θ=%.0f°)  [W/m³]\n%s"
                   % ("（去一阶项）" if no1 else "",
                      self.phase_var.get(),
                      "已减去 ρ0Ω0(V0u_a−U0v_a)；周期平均仍为静态 P_H"
                      if no1 else
                      "含 Ω0·u_a 一阶振荡项，周期平均见静态 P_H"))
        dsm = hc._fnum(self.dsm_var.get(), 0.0)
        if dsm and dsm > 0:
            Z = hc.smooth_field(Z, res["gu"], res["gv"], dsm)
            lab += "  (显示平滑 %.1f mm)" % dsm
        GU, GV = np.meshgrid(res["gu"] * 1e3, res["gv"] * 1e3)
        Zm = np.ma.masked_invalid(Z)
        vmin, vmax = self._lim(Z, sym)
        # 用显式 add_axes：等比例图像会在框内居中，色标固定在最右侧，
        # 避免 colorbar(ax=...) 把主图挤到右边、留下大片空白。
        self.ax = self.fig.add_axes([0.10, 0.10, 0.72, 0.80])
        self.ax.set_facecolor(SURF)
        im = self.ax.imshow(Zm, origin="lower", aspect="equal",
                            extent=[GU.min(), GU.max(), GV.min(), GV.max()],
                            cmap=CMAP_SIGNED if sym else CMAP_ABS,
                            vmin=vmin, vmax=vmax, interpolation="nearest")
        self._im = im
        cax = self.fig.add_axes([0.845, 0.15, 0.022, 0.70])
        cb = self.fig.colorbar(im, cax=cax)
        cb.ax.tick_params(labelsize=8)
        self.ax.set_xlabel("x [mm]")
        self.ax.set_ylabel("y [mm]")
        self.ax.set_title("%s   f0=%.1f Hz   N=%d"
                          % (lab, res["f0"], res["N"]))
        self.ax.grid(False)
        self.can.draw_idle()
        self._cbar = cb

    def _draw_ua_pair(self, res):
        """u_a 的 x、y 分量并排显示（同一对称色标）。"""
        ua = np.real(res["ua"])
        va = np.real(res["va"])
        GU, GV = np.meshgrid(res["gu"] * 1e3, res["gv"] * 1e3)
        ext = [GU.min(), GU.max(), GV.min(), GV.max()]
        vu = np.nanpercentile(np.abs(ua), 99.5) if np.isfinite(ua).any() else 0
        vv = np.nanpercentile(np.abs(va), 99.5) if np.isfinite(va).any() else 0
        a = max(float(vu), float(vv), 1e-12)
        boxes = (([0.05, 0.10, 0.37, 0.80], [0.435, 0.15, 0.016, 0.70]),
                 ([0.54, 0.10, 0.37, 0.80], [0.925, 0.15, 0.016, 0.70]))
        for k, (Z, lab) in enumerate((
                (ua, "u_a,x 实部  [m/s]"),
                (va, "u_a,y 实部  [m/s]"))):
            ax = self.fig.add_axes(boxes[k][0])
            ax.set_facecolor(SURF)
            im = ax.imshow(np.ma.masked_invalid(Z), origin="lower",
                           aspect="equal", extent=ext, cmap=CMAP_SIGNED,
                           vmin=-a, vmax=a, interpolation="nearest")
            cax = self.fig.add_axes(boxes[k][1])
            cb = self.fig.colorbar(im, cax=cax)
            cb.ax.tick_params(labelsize=8)
            ax.set_xlabel("x [mm]")
            ax.set_ylabel("y [mm]")
            ax.set_title(lab)
            if k == 0:
                self.ax = ax
        self.fig.suptitle("u_a = i·grad(p_a)/(ωρ0)   f0=%.1f Hz   N=%d"
                          "（两图同一色标）" % (res["f0"], res["N"]),
                          fontsize=10, y=0.97)
        self.can.draw_idle()

    def _field_changed(self, _e=None):
        k = self.field_var.get()
        if k in ("P11", "P21", "P1", "P2"):
            self._say("提示：P11 与 P21（以及 P1/P2）不是独立的声源项——"
                      "纯声场下它们可以很大但相互抵消；只有 P_H 是净源。",
                      clear=False)
        self.draw()

    def _xbin_stats(self, res, bin_mm):
        """沿 x 分箱的 ∫P_H、∫P⁺、∫P⁻、R（用原始 P_H，不做显示平滑）。"""
        gu, gv = res["gu"], res["gv"]
        dx = float(gu[1] - gu[0])
        dy = float(gv[1] - gv[0])
        dA = dx * dy * res["span"]
        GU, GV = np.meshgrid(gu, gv)
        Z = res["H"]["PH"]
        valid = res["valid"] & np.isfinite(Z)
        bw = max(1e-6, float(bin_mm) * 1e-3)
        n = max(1, int(np.ceil((gu[-1] - gu[0]) / bw)))
        edges = np.linspace(gu[0], gu[-1], n + 1)
        rows, cum = [], 0.0
        for k in range(n):
            hi_ok = GU <= edges[k + 1] if k == n - 1 else GU < edges[k + 1]
            m = valid & (GU >= edges[k]) & hi_ok
            v = Z[m]
            pos = float(v[v > 0].sum() * dA)
            neg = float(v[v < 0].sum() * dA)
            ab = float(np.abs(v).sum() * dA)
            net = pos + neg
            cum += net
            R = (ab / abs(net)) if abs(net) > 1e-12 * max(ab, 1e-300) \
                else float("inf")
            rows.append(dict(x0=float(edges[k]), x1=float(edges[k + 1]),
                             xc=0.5 * float(edges[k] + edges[k + 1]),
                             net=net, pos=pos, neg=neg, abs=ab, R=R,
                             cum=cum, n=int(m.sum())))
        return rows

    def _draw_x_profile(self, res):
        """沿 x 分箱的净源汇柱状图 + 累计曲线。"""
        rows = self._xbin_stats(res, hc._fnum(self.xbin_var.get(), 10.0))
        xc = np.array([0.5 * (r["x0"] + r["x1"]) * 1e3 for r in rows])
        net = np.array([r["net"] for r in rows])
        w = 0.82 * (rows[0]["x1"] - rows[0]["x0"]) * 1e3
        self.fig.clf()
        self._cbar = None
        self._im = None
        self._inst_ready = False
        ax1 = self.fig.add_axes([0.10, 0.56, 0.82, 0.34])
        ax1.set_facecolor(SURF)
        colors = ["#eb6834" if v >= 0 else "#2a78d6" for v in net]
        ax1.bar(xc, net, width=w, color=colors, edgecolor="white",
                linewidth=0.5)
        ax1.axhline(0.0, color=INK2, lw=0.8)
        ax1.set_ylabel("净 ∫P_H  [W]")
        ax1.set_title("每个 x 分箱的净声功率（红=源，蓝=汇）", fontsize=10)
        ax1.set_xlim(res["gu"][0] * 1e3, res["gu"][-1] * 1e3)
        ax1.grid(axis="y", color=GRID, lw=0.6)
        ax2 = self.fig.add_axes([0.10, 0.12, 0.82, 0.30])
        ax2.set_facecolor(SURF)
        cum = np.cumsum(net)
        ax2.plot(xc, cum, "-o", color=INK2, lw=1.6, ms=4,
                 markerfacecolor=SURF, markeredgewidth=1.2)
        ax2.axhline(0.0, color=MUTED, lw=0.8, ls="--")
        ax2.set_xlabel("x [mm]")
        ax2.set_ylabel("累计 ∫P_H  [W]")
        ax2.set_title("沿程累计：斜率 > 0 为净源，< 0 为净汇", fontsize=10)
        ax2.set_xlim(res["gu"][0] * 1e3, res["gu"][-1] * 1e3)
        ax2.grid(color=GRID, lw=0.6)
        st = res["ph_stats"]
        Rs = "∞" if not np.isfinite(st["R"]) else "%.3g" % st["R"]
        self.fig.suptitle(
            "P_H 沿 x 分区   f0=%.1f Hz   N=%d   总净=%.3g W   R=%s"
            % (res["f0"], res["N"], res["ints"]["PH"], Rs), fontsize=10)
        self.ax = ax1
        self.can.draw_idle()

    def _draw_z_compare(self):
        """各 z 截面的 P_H 与 R 对比。"""
        m = getattr(self, "multi", None)
        self.fig.clf()
        self._cbar = None
        self._im = None
        self._inst_ready = False
        if not m or not m.get("planes"):
            ax = self.fig.add_axes([0.10, 0.10, 0.82, 0.80])
            ax.set_axis_off()
            ax.text(0.5, 0.5,
                    "先勾『多截面』并计算，才能比较展向截面",
                    transform=ax.transAxes, ha="center", va="center",
                    color=MUTED)
            self.ax = ax
            self.can.draw_idle()
            return
        z = np.array([p[0] for p in m["planes"]]) * 1e3
        ph = np.array([p[1]["ints"]["PH"] for p in m["planes"]])
        R = np.array([p[1]["ph_stats"]["R"] for p in m["planes"]])
        ax1 = self.fig.add_axes([0.10, 0.56, 0.82, 0.34])
        ax1.set_facecolor(SURF)
        cols = ["#eb6834" if v >= 0 else "#2a78d6" for v in ph]
        ax1.bar(z, ph, width=0.7 * (z[1] - z[0] if len(z) > 1 else 5),
                color=cols, edgecolor="white", linewidth=0.5)
        ax1.axhline(0.0, color=INK2, lw=0.8)
        avg = (m.get("avg") or {}).get("ints", {}).get("PH")
        if avg is not None:
            ax1.axhline(avg, color=MUTED, lw=1.0, ls="--",
                        label="展向平均 %.3e W" % avg)
            ax1.legend(loc="best", fontsize=8, frameon=False)
        ax1.set_xlabel("z [mm]")
        ax1.set_ylabel("P_H  [W]")
        ax1.set_title("各 z 截面的净 ∫P_H（红=源，蓝=汇）", fontsize=10)
        ax1.grid(axis="y", color=GRID, lw=0.6)
        ax2 = self.fig.add_axes([0.10, 0.12, 0.82, 0.30])
        ax2.set_facecolor(SURF)
        ok = np.isfinite(R) & (R > 0)
        ax2.plot(z[ok], R[ok], "-o", color=INK2, lw=1.6, ms=4,
                 markerfacecolor=SURF, markeredgewidth=1.2)
        ax2.set_xlabel("z [mm]")
        ax2.set_ylabel("R = ∫|P|/|∫P|")
        ax2.set_title("各 z 截面的抵消比 R", fontsize=10)
        if ok.sum() >= 2:
            ax2.set_yscale("log")
        ax2.grid(color=GRID, lw=0.6)
        self.fig.suptitle("展向截面比较   f0=%.1f Hz   N=%d"
                          % (m["planes"][0][1]["f0"],
                             m["planes"][0][1]["N"]), fontsize=10)
        self.ax = ax1
        self.can.draw_idle()

    def _write_xbin_csv(self, path, res=None, bin_mm=None):
        """沿 x 分箱的 ∫P_H 积分表；返回箱数。"""
        res = res if res is not None else self.res
        bin_mm = (hc._fnum(self.xbin_var.get(), 10.0)
                  if bin_mm is None else float(bin_mm))
        rows = self._xbin_stats(res, bin_mm)
        gu, gv = res["gu"], res["gv"]
        dA = float(gu[1] - gu[0]) * float(gv[1] - gv[0]) * res["span"]
        with open(path, "w", encoding="utf-8", newline="\n") as fh:
            fh.write("# P_H x-bins | f0=%.6f Hz | N=%d | bin=%.3f mm | "
                     "span=%.6g m | dA=%.9g m^2 | source=%s\n"
                     % (res["f0"], res["N"], bin_mm, res["span"], dA,
                        res["src"]))
            fh.write("x_center_mm,x0_mm,x1_mm,net_W,pos_W,neg_W,abs_W,R,"
                     "cum_net_W,npts\n")
            for r in rows:
                Rs = "inf" if not np.isfinite(r["R"]) else "%.9g" % r["R"]
                fh.write("%.3f,%.3f,%.3f,%.9g,%.9g,%.9g,%.9g,%s,%.9g,%d\n"
                         % (r["xc"] * 1e3, r["x0"] * 1e3, r["x1"] * 1e3,
                            r["net"], r["pos"], r["neg"], r["abs"], Rs,
                            r["cum"], r["n"]))
        return len(rows)

    def save_xbins(self):
        if self.res is None:
            messagebox.showinfo("提示", "先计算 Howe。")
            return
        p = self._askpath("csv", [("CSV", "*.csv")])
        if not p:
            return
        n = self._write_xbin_csv(p)
        self._say("已保存 x 分段积分 %s（%d 箱）" % (p, n), clear=False)

    def _auto_clim(self):
        self.cmin_var.set("")
        self.cmax_var.set("")
        self.draw()

    def _phase_moved(self, _v=None):
        ph = float(self.phase_var.get())
        try:
            self.phase_lbl.configure(text="%.0f°" % ph)
        except Exception:
            pass
        if self.inst_var.get() and self.res is not None and \
                self.field_var.get() == "P_H":
            self._view_inst = True
            self._draw_inst(ph)

    def _draw_inst(self, ph):
        res = self.res
        no1 = bool(self.inst_no1.get())
        Z = hc.instant_howe(res, ph, remove_first_order=no1)
        vmin, vmax = self._inst_lim or self._calc_inst_lim()
        self._inst_lim = (vmin, vmax)
        Zm = np.ma.masked_invalid(Z)
        title = ("瞬时 P_H%s(θ=%.0f°)   f0=%.1f Hz   N=%d\n"
                 "%s"
                 % ("（去一阶项）" if no1 else "", ph, res["f0"],
                    res["N"],
                    "已减去 ρ0Ω0(V0u_a−U0v_a)；周期平均仍为静态 P_H"
                    if no1 else
                    "含 Ω0·u_a 一阶振荡项，周期平均见静态 P_H"))
        if getattr(self, "_inst_ready", False) and self._im is not None:
            # 只更新数据，避免每帧重建坐标轴/色标（播放才跟得上）
            self._im.set_data(Zm)
            self._im.set_clim(vmin, vmax)
            self.ax.set_title(title, fontsize=9)
            self.can.draw_idle()
            return
        # 全量重画：整图重建，避免色标/双联子图残留
        self.fig.clf()
        self._cbar = None
        self.ax = self.fig.add_axes([0.10, 0.10, 0.72, 0.80])
        self.ax.set_facecolor(SURF)
        im = self.ax.imshow(Zm, origin="lower", aspect="equal",
                            extent=[res["gu"][0] * 1e3, res["gu"][-1] * 1e3,
                                    res["gv"][0] * 1e3, res["gv"][-1] * 1e3],
                            cmap=CMAP_SIGNED, vmin=vmin, vmax=vmax,
                            interpolation="nearest")
        self._im = im
        cax = self.fig.add_axes([0.845, 0.15, 0.022, 0.70])
        self._cbar = self.fig.colorbar(im, cax=cax)
        self.ax.set_xlabel("x [mm]")
        self.ax.set_ylabel("y [mm]")
        self.ax.set_title(title, fontsize=9)
        self.can.draw_idle()
        self._inst_ready = True

    def _calc_inst_lim(self):
        a = 1e-12
        no1 = bool(self.inst_no1.get())
        for ph in range(0, 360, 45):
            zz = hc.instant_howe(self.res, ph,
                                 remove_first_order=no1)[self.res["valid"]]
            if zz.size:
                a = max(a, float(np.percentile(np.abs(zz), 99.5)))
        return -a, a

    def _toggle_no1(self):
        self._inst_lim = None
        if self.res is None:
            return
        if self.inst_var.get() and self.field_var.get() == "P_H":
            self._draw_inst(float(self.phase_var.get()))
        else:
            self.draw()
        if self.inst_no1.get():
            self._say("瞬时图已减去 ρ0Ω0(V0u_a−U0v_a)（一阶振荡项，均值 0）；"
                      "剩下的主要是涡量相关部分，周期平均仍为静态 P_H。",
                      clear=False)

    def _toggle_inst(self):
        self._inst_lim = None
        if self.inst_var.get():
            if self.field_var.get() != "P_H":
                self.field_var.set("P_H")
            self._view_inst = True
            self._say("提示：瞬时 P_H 含 Ω0·u_a 等一阶振荡项，随相位正负"
                      "变化、一个周期平均为 0；判断净声源/声汇请看静态 P_H。",
                      clear=False)
            self.draw()
        else:
            self._view_inst = False
            self.draw()

    def play_pause(self):
        if self._playing:
            self._pause()
        else:
            self.play()

    def play(self):
        if self.res is None:
            messagebox.showinfo("提示", "先计算 Howe。")
            return
        if not self.inst_var.get():
            self.inst_var.set(True)
            self._toggle_inst()
        if self.field_var.get() != "P_H":
            self.field_var.set("P_H")
        self._playing = True
        self.play_btn.configure(text="暂停")
        self._play_tick()

    def _pause(self):
        self._playing = False
        self.play_btn.configure(text="播放")
        if self._play_job is not None:
            try:
                self.after_cancel(self._play_job)
            except Exception:
                pass
            self._play_job = None

    def _play_tick(self):
        if not self._playing or self.res is None:
            return
        fps = max(1.0, min(60.0, hc._fnum(self.fps_var.get(), 8.0)))
        step = max(1.0, hc._fnum(self.step_var.get(), 10.0))
        ph = (float(self.phase_var.get()) + step) % 360.0
        self.phase_var.set(ph)
        self.phase_lbl.configure(text="%.0f°" % ph)
        self._view_inst = True
        self._draw_inst(ph)
        self._play_job = self.after(int(1000.0 / fps), self._play_tick)

    # ============================================================ 导出
    def _out_name(self, ext):
        if self.res is None:
            return "HOWE." + ext
        return "HOWE_f%.1f_z%+.1fmm.%s" % (
            self.res["f0"], hc._fnum(self.pos_var.get(), 0.0), ext)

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

    def _all_fields(self):
        r = self.res
        H = r["H"]
        out = {
            "P11": H["P11"], "P12": H["P12"], "P21": H["P21"],
            "P22": H["P22"], "P1": H["P1"], "P2": H["P2"],
            "PH": H["PH"],
            "pa_re": np.real(r["pa"]), "pa_im": np.imag(r["pa"]),
            "ua_re": np.real(r["ua"]), "ua_im": np.imag(r["ua"]),
            "va_re": np.real(r["va"]), "va_im": np.imag(r["va"]),
            "what_re": np.real(r["what"]), "what_im": np.imag(r["what"]),
            "U0": r["U0"], "V0": r["V0"], "om0": r["om0"]}
        if r.get("mpt") is not None:
            out["pH_MPT_re"] = np.real(r["mpt"]["ph"])
            out["pH_MPT_im"] = np.imag(r["mpt"]["ph"])
        return out

    def save_csv(self):
        if self.res is None:
            return
        p = self._askpath("csv", [("CSV", "*.csv")])
        if p:
            r = self.res
            GU, GV = np.meshgrid(r["gu"], r["gv"])
            cols = [GU.ravel(), GV.ravel(),
                    np.full(GU.size, hc._fnum(self.pos_var.get(), 0.0))]
            hdr = ["x_mm", "y_mm", "z_mm"]
            for k, v in self._all_fields().items():
                cols.append(np.asarray(v, float).ravel())
                hdr.append(k)
            with open(p, "w", encoding="utf-8", newline="\n") as fh:
                fh.write("# Howe | f0=%.6f Hz | N=%d | rho0=%.6g | "
                         "span=%.6g m | source=%s\n"
                         % (r["f0"], r["N"], r["rho0"], r["span"], r["src"]))
                fh.write(",".join(hdr) + "\n")
                np.savetxt(fh, np.column_stack(cols), delimiter=",",
                           fmt="%.7g", comments="")
            self._say("已保存 %s（%d 点）" % (p, GU.size), clear=False)

    def save_npz(self):
        if self.res is None:
            return
        p = self._askpath("npz", [("NPZ", "*.npz")])
        if p:
            r = self.res
            d = {k: v for k, v in self._all_fields().items()}
            d.update(gu=r["gu"], gv=r["gv"], f0=r["f0"], N=r["N"],
                     rho0=r["rho0"], c0=r["c0"], span=r["span"],
                     src=r["src"], scale=r["scale"])
            np.savez_compressed(p, **d)
            self._say("已保存 %s" % p, clear=False)

    def save_vtu(self):
        if self.res is None:
            return
        p = self._askpath("vtu", [("VTU", "*.vtu")])
        if p:
            r = self.res
            z = hc._fnum(self.pos_var.get(), 0.0) * 1e-3
            GU, GV = np.meshgrid(r["gu"], r["gv"])
            xyz = np.column_stack([GU.ravel(), GV.ravel(),
                                   np.full(GU.size, z)])
            fields = {k: np.asarray(v, float).ravel()
                      for k, v in self._all_fields().items()}
            tris = hc.grid_tris(r["gu"], r["gv"], r["valid"])
            n, m = hc.write_vtu(p, xyz, fields, tris)
            self._say("已保存 %s（%d 点，%d 三角）" % (p, n, m), clear=False)

    def save_tecplot(self):
        if self.res is None:
            return
        p = self._askpath("dat", [("Tecplot ASCII", "*.dat"),
                                  ("所有文件", "*.*")])
        if not p:
            return
        try:
            r = self.res
            z = hc._fnum(self.pos_var.get(), 0.0) * 1e-3
            GU, GV = np.meshgrid(r["gu"], r["gv"])
            xyz = np.column_stack([GU.ravel(), GV.ravel(),
                                   np.full(GU.size, z)])
            fields = {k: np.asarray(v, float).ravel()
                      for k, v in self._all_fields().items()}
            tris = hc.grid_tris(r["gu"], r["gv"], r["valid"])
            title = ("Howe | f0=%.6f Hz | N=%d | rho0=%.6g | "
                     "c0=%.6g | span=%.6g m | plane z=%.3f mm | "
                     "source=%s"
                     % (r["f0"], r["N"], r["rho0"], r["c0"], r["span"],
                        z * 1e3, r["src"]))
            n, m, nf = hc.write_tecplot(
                p, xyz, fields, tris, title=title,
                zone="Howe z=%+.1f mm" % (z * 1e3))
            extra = ""
            try:
                xp = os.path.splitext(p)[0] + "_xbin.csv"
                nb = self._write_xbin_csv(xp, r)
                extra = "；x 分段积分 %s（%d 箱）" % (xp, nb)
            except Exception as e:
                extra = "；x 分段积分失败：%s" % e
            self._say("已保存 %s（%d 点，%d 三角，%d 个场）%s"
                      % (p, n, m, nf, extra), clear=False)
        except Exception:
            tb = traceback.format_exc(limit=4)
            self._say("Tecplot 导出失败：\n" + tb, clear=False)
            messagebox.showerror("Tecplot 导出失败", tb)

    def save_integrals(self):
        if self.res is None:
            return
        p = self._askpath("csv", [("CSV", "*.csv")])
        if p:
            r = self.res
            H = r["H"]
            dA = r["dA"]
            keys = ("P11", "P12", "P21", "P22", "P1", "P2", "PH")
            with open(p, "w", encoding="utf-8", newline="\n") as fh:
                fh.write("# Howe integrals | f0=%.6f Hz | N=%d | rho0=%.6g | "
                         "c0=%.6g | span=%.6g m | source=%s\n"
                         % (r["f0"], r["N"], r["rho0"], r["c0"], r["span"],
                            r["src"]))
                fh.write("term,pos_W,neg_W,abs_W,net_W,R\n")
                for k in keys:
                    st = hc.howe_integrals(H[k][r["valid"]], dA)
                    Rs = ("inf" if not np.isfinite(st["R"])
                          else "%.9g" % st["R"])
                    fh.write("%s,%.9g,%.9g,%.9g,%.9g,%s\n"
                             % (k, st["pos"], st["neg"], st["abs"],
                                st["net"], Rs))
                fh.write("# scale=%.9g%+.9gj\n" % (r["scale"].real,
                                                  r["scale"].imag))
            self._say("已保存 %s" % p, clear=False)

    def save_gif(self):
        if self.res is None:
            return
        from matplotlib.animation import FuncAnimation, PillowWriter
        p = self._askpath("gif", [("GIF", "*.gif")])
        if not p:
            return
        try:
            fps = max(1.0, min(30.0, hc._fnum(self.fps_var.get(), 8.0)))
            frames = np.arange(0, 360, 15)
            vmin, vmax = self._calc_inst_lim()
            self._inst_lim = (vmin, vmax)

            def upd(k):
                self._draw_inst(float(frames[k]))
                return ()

            ani = FuncAnimation(self.fig, upd, frames=len(frames),
                                interval=1000.0 / fps, repeat=False)
            ani.save(p, writer=PillowWriter(fps=fps), dpi=100)
            self._say("已保存 %s（%d 帧）" % (p, len(frames)), clear=False)
            self.draw()
        except Exception:
            tb = traceback.format_exc(limit=3)
            self._say("GIF 导出失败：\n" + tb)
            messagebox.showerror("GIF 导出失败", tb)

    # ============================================================ 关闭
    def destroy(self):
        self._pause()
        hc.shutdown_pool()
        super().destroy()


def _install_exchook():
    """打包成窗口程序后，未捕获异常写到 exe 旁的 HOWE_error.log。"""
    def hook(etype, exc, tb):
        txt = "".join(traceback.format_exception(etype, exc, tb))
        base = (os.path.dirname(os.path.abspath(sys.executable))
                if getattr(sys, "frozen", False)
                else os.path.dirname(os.path.abspath(__file__)))
        try:
            with open(os.path.join(base, "HOWE_error.log"), "w",
                      encoding="utf-8", newline="\n") as fh:
                fh.write(txt)
        except Exception:
            pass
        try:
            import tkinter.messagebox as mb
            mb.showerror("PyFRHowe 错误", txt[-3000:])
        except Exception:
            pass
    sys.excepthook = hook


def main():
    mp.freeze_support()
    _install_exchook()
    ap = argparse.ArgumentParser(add_help=True)
    ap.add_argument("--sol", default=None)
    ap.add_argument("--mesh", default=None)
    ap.add_argument("--comsol", default=None)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("file", nargs="?")
    a = ap.parse_args()
    if a.selftest:
        import contextlib
        import io
        arg = a.comsol or a.file
        if not arg:
            cand = os.path.join(os.getcwd(), "583.29Hz.txt")
            arg = cand if os.path.isfile(cand) else None
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            ok = hc.selftest(arg)
        txt = buf.getvalue()
        try:
            print(txt)
        except Exception:
            pass
        base = (os.path.dirname(os.path.abspath(sys.executable))
                if getattr(sys, "frozen", False)
                else os.path.dirname(os.path.abspath(__file__)))
        try:
            with open(os.path.join(base, "HOWE_selftest.log"), "w",
                      encoding="utf-8", newline="\n") as fh:
                fh.write(txt)
        except Exception:
            pass
        sys.exit(0 if ok else 1)
    app = App(a.sol or a.file, a.mesh, a.comsol)
    app.mainloop()


if __name__ == "__main__":
    main()
