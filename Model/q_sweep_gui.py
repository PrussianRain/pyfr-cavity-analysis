# -*- coding: utf-8 -*-
"""Q 扫描 UI：高 Q 腔体频率牵引 / 模态选择 / 极限环。

页：
  1. 固定 U：Q 扫描
  2. 多 Q：U 扫描
  3. 极限环 / 时域
  4. 论文变深度
  5. 耦合判据
  6. Liu 验证
  7. 模态竞争（Gcrit_n(U) 主导模态）

用法:
    python q_sweep_gui.py
    python q_sweep_gui.py --smoke
    python q_sweep_gui.py --selftest
"""
import argparse
import os
import queue
import sys
import threading
import traceback

import numpy as np

import matplotlib
matplotlib.use("TkAgg")
matplotlib.rcParams.update({
    "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "font.size": 9,
})
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import (FigureCanvasTkAgg,
                                               NavigationToolbar2Tk)

import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import model_core as mc
import q_sweep_core as qs

SURF = "#fcfcfb"
INK2 = "#52514e"
MUTED = "#898781"


class ScrollFrame(ttk.Frame):
    def __init__(self, master, width=390, **kw):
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
        self.canvas.bind("<Leave>", lambda e: self.canvas.unbind_all(
            "<MouseWheel>"))

    def _on_inner(self, _e=None):
        self.canvas.configure(scrollregion=self.canvas.bbox("all"))

    def _on_canvas(self, e):
        self.canvas.itemconfigure(self._win, width=e.width)

    def _wheel(self, e):
        self.canvas.yview_scroll(int(-e.delta / 120), "units")


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Q 扫描：高 Q 腔体频率牵引 / 模态选择 / 极限环")
        self.geometry("1440x920+30+15")
        self.minsize(1120, 740)
        try:
            self.configure(background=SURF)
            ttk.Style(self).theme_use("vista")
        except Exception:
            pass

        self.q = queue.Queue()
        self._busy = False
        self.fixed_res = None
        self.multi_res = None
        self.lc_res = None
        self.lc_scan_res = None
        self.depth_res = None
        self.liu_res = None
        self.modes_res = None
        self.liu_exp = list(qs.LIU_EXP_D120)

        left = ScrollFrame(self, width=390)
        left.pack(side="left", fill="y", padx=(6, 0), pady=6)
        right = ttk.Frame(self)
        right.pack(side="left", fill="both", expand=True, padx=6, pady=6)
        self._build_status(right)
        self._build_tabs(right)
        self._build_controls(left.inner)
        self.after(100, self._poll)
        self._say("选工况 →『固定 U Q 扫描』/『多 Q U 扫描』/『仿真极限环』。")

    # ================================================================ 控件
    def _build_controls(self, par):
        f1 = ttk.LabelFrame(par, text=" 1. 工况 ")
        f1.pack(fill="x", padx=4, pady=(4, 6))
        self.preset = tk.StringVar(value="订正工况 585/15")
        r = ttk.Frame(f1)
        r.pack(fill="x", padx=4, pady=2)
        ttk.Label(r, text="预设", width=8).pack(side="left")
        cb = ttk.Combobox(r, textvariable=self.preset, width=24,
                          state="readonly",
                          values=("订正工况 585/15", "Liu D=120",
                                  "当前空腔 554.9 Hz",
                                  "论文变深度 D=70–120", "自定义"))
        cb.pack(side="left")
        cb.bind("<<ComboboxSelected>>", self.apply_preset)
        self.use_liu = tk.BooleanVar(value=True)
        ttk.Checkbutton(f1, text="Liu 逐模态 St_s/phi（按 n 自动取）",
                        variable=self.use_liu).pack(anchor="w", padx=4)

        # 订正工况（2026-11-26）：f_e=585 Hz, L=80 mm, U=15 m/s。
        # 配套 Liu D=120：W=80 mm, c=340.3, kappa=0.61, Q0=10；
        # U=15 时 R_d=5.25 -> n=5，St_s=3.0327, phi=18.308 deg。
        self.f_e = tk.StringVar(value="585")
        self.Lmm = tk.StringVar(value="80")
        self.Wmm = tk.StringVar(value="80")
        self.c = tk.StringVar(value="340.3")
        self.kappa = tk.StringVar(value="0.61")
        self.U = tk.StringVar(value="15")
        self.St = tk.StringVar(value="3.0327")
        self.phi = tk.StringVar(value="18.308")
        self.Q0 = tk.StringVar(value="10")
        self.nbr = tk.StringVar(value="0")
        self.eps = tk.StringVar(value="0.10")
        self._pair(f1, "f_e (Hz)", self.f_e, "L (mm)", self.Lmm)
        self._pair(f1, "W (mm)", self.Wmm, "c (m/s)", self.c)
        self._pair(f1, "kappa", self.kappa, "U (m/s)", self.U)
        self._pair(f1, "St_s", self.St, "phi (°)", self.phi)
        self._pair(f1, "Q0(参考)", self.Q0, "分支 n(0=auto)", self.nbr)
        self._pair(f1, "G eps", self.eps, "", tk.StringVar())
        self.D_mm = tk.StringVar(value="120")
        self.depth_exp = tk.BooleanVar(value=True)
        r = ttk.Frame(f1)
        r.pack(fill="x", padx=4, pady=1)
        ttk.Label(r, text="论文 D (mm)", width=12).pack(side="left")
        ttk.Entry(r, textvariable=self.D_mm, width=9).pack(side="left")
        ttk.Checkbutton(r, text="用实验 f_e", variable=self.depth_exp).pack(
            side="left", padx=(6, 0))
        ttk.Button(r, text="按 D 更新", command=self.update_depth_case).pack(
            side="left", padx=(6, 0))

        f2 = ttk.LabelFrame(par, text=" 2. 固定 U：Q 扫描 ")
        f2.pack(fill="x", padx=4, pady=(0, 6))
        self.qmin = tk.StringVar(value="5")
        self.qmax = tk.StringVar(value="300")
        self.nq = tk.StringVar(value="40")
        self.qlog = tk.BooleanVar(value=True)
        self._pair(f2, "Q min", self.qmin, "Q max", self.qmax)
        r = ttk.Frame(f2)
        r.pack(fill="x", padx=4, pady=1)
        ttk.Label(r, text="Q 点数", width=8).pack(side="left")
        ttk.Entry(r, textvariable=self.nq, width=8).pack(side="left")
        ttk.Checkbutton(r, text="对数间隔", variable=self.qlog).pack(
            side="left", padx=(8, 0))
        ttk.Button(f2, text="计算固定 U Q 扫描",
                   command=self.run_fixed).pack(fill="x", padx=4, pady=4)

        f3 = ttk.LabelFrame(par, text=" 3. 多 Q：U 扫描 ")
        f3.pack(fill="x", padx=4, pady=(0, 6))
        self.umin = tk.StringVar(value="14")
        self.umax = tk.StringVar(value="30")
        self.ustep = tk.StringVar(value="0.5")
        self.qlist = tk.StringVar(value="5, 10, 20, 50, 100, 300")
        self._pair(f3, "U min", self.umin, "U max", self.umax)
        self._pair(f3, "U step", self.ustep, "", tk.StringVar())
        r = ttk.Frame(f3)
        r.pack(fill="x", padx=4, pady=1)
        ttk.Label(r, text="Q 列表").pack(side="left")
        ttk.Entry(r, textvariable=self.qlist).pack(side="left", fill="x",
                                                   expand=True)
        ttk.Button(f3, text="计算多 Q U 扫描",
                   command=self.run_multi).pack(fill="x", padx=4, pady=4)

        f3b = ttk.LabelFrame(par, text=" 4. 论文变深度：U 扫描 ")
        f3b.pack(fill="x", padx=4, pady=(0, 6))
        self.dlist = tk.StringVar(
            value="120, 110, 100, 90, 80, 70")
        self.Q_depth = tk.StringVar(value="100")
        rq = ttk.Frame(f3b)
        rq.pack(fill="x", padx=4, pady=1)
        ttk.Label(rq, text="Q", width=12).pack(side="left")
        ttk.Entry(rq, textvariable=self.Q_depth, width=9).pack(side="left")
        r = ttk.Frame(f3b)
        r.pack(fill="x", padx=4, pady=1)
        ttk.Label(r, text="D 列表").pack(side="left")
        ttk.Entry(r, textvariable=self.dlist).pack(side="left", fill="x",
                                                    expand=True)
        ttk.Label(f3b, text="U 范围/步长用第 3 节；f_e/κ 由论文表 1、图 42 取。",
                  foreground=MUTED, wraplength=360).pack(
            anchor="w", padx=4, pady=(0, 2))
        ttk.Button(f3b, text="计算变深度 U 扫描",
                   command=self.run_depth).pack(fill="x", padx=4, pady=4)

        f4 = ttk.LabelFrame(par, text=" 5. 极限环 / 时域 ")
        f4.pack(fill="x", padx=4, pady=(0, 6))
        self.Q_lc = tk.StringVar(value="100")
        self.U_lc = tk.StringVar(value="20")
        self.T_lc = tk.StringVar(value="0.20")
        self.dt_lc = tk.StringVar(value="2e-5")
        self.pt_lc = tk.StringVar(value="150")
        self.np_lc = tk.StringVar(value="0")
        self.seed_lc = tk.StringVar(value="0")
        self._pair(f4, "Q", self.Q_lc, "U (m/s)", self.U_lc)
        self._pair(f4, "T (s)", self.T_lc, "dt (s)", self.dt_lc)
        self._pair(f4, "目标 p_rms", self.pt_lc, "噪声 p", self.np_lc)
        self._pair(f4, "seed", self.seed_lc, "", tk.StringVar())
        r = ttk.Frame(f4)
        r.pack(fill="x", padx=4, pady=2)
        ttk.Button(r, text="仿真当前 Q/U",
                   command=self.run_lc).pack(side="left")
        ttk.Button(r, text="Q–幅值扫描",
                   command=self.run_lc_scan).pack(side="left", padx=(6, 0))
        ttk.Label(f4, text="幅值扫描使用第 3 节的 Q 列表。",
                  foreground=MUTED).pack(anchor="w", padx=4, pady=(0, 4))

        f5 = ttk.LabelFrame(par, text=" 6. 导出 ")
        f5.pack(fill="x", padx=4, pady=(0, 6))
        r = ttk.Frame(f5)
        r.pack(fill="x", padx=4, pady=2)
        ttk.Button(r, text="CSV（当前页）", command=self.save_csv).pack(
            side="left")
        ttk.Button(r, text="PNG（当前页）", command=self.save_png).pack(
            side="left", padx=(6, 0))
        f6 = ttk.LabelFrame(par, text=" 7. Liu 验证（固定 Liu 参数）")
        f6.pack(fill="x", padx=4, pady=(0, 6))
        ttk.Label(f6, text="D=120, L=W=80 mm, f_e=585 Hz, kappa=0.61；"
                           "逐模态 Q/St/phi 用 Liu 表。",
                  foreground=MUTED, wraplength=360).pack(
            anchor="w", padx=4, pady=(2, 2))
        r = ttk.Frame(f6)
        r.pack(fill="x", padx=4, pady=2)
        ttk.Button(r, text="计算 Liu 验证",
                   command=self.run_liu_validate).pack(side="left")
        ttk.Button(r, text="载入实验 CSV",
                   command=self.load_liu_exp).pack(side="left", padx=(6, 0))
        self.liu_exp_info = tk.StringVar(
            value="实验：内置 Fig.14(a) 近似数字化")
        ttk.Label(f6, textvariable=self.liu_exp_info,
                  foreground=MUTED, wraplength=360).pack(
            anchor="w", padx=4, pady=(0, 4))

        f7 = ttk.LabelFrame(par, text=" 8. 模态竞争 ")
        f7.pack(fill="x", padx=4, pady=(0, 6))
        r = ttk.Frame(f7)
        r.pack(fill="x", padx=4, pady=2)
        ttk.Label(r, text="阶数 n", width=8).pack(side="left")
        self.nmodes = tk.StringVar(value="3, 4, 5, 6")
        ttk.Entry(r, textvariable=self.nmodes, width=16).pack(side="left")
        ttk.Button(f7, text="计算 G_n(U)（主导模态）",
                   command=self.run_modes).pack(fill="x", padx=4, pady=2)
        ttk.Label(f7, text="U 用第 3 节；逐阶算 Gcrit_n，最低者为主导；"
                           "Gop=Gcrit_n(1+eps)。",
                  foreground=MUTED, wraplength=360).pack(
            anchor="w", padx=4, pady=(0, 4))

        ttk.Label(par, text="Q 是逐模态拟合值的灵敏度变量；"
                            "Liu 的 Q0≈7.6–10。",
                  foreground=MUTED, wraplength=360).pack(
            anchor="w", padx=6, pady=(0, 6))

    def _pair(self, parent, l1, v1, l2, v2):
        r = ttk.Frame(parent)
        r.pack(fill="x", padx=4, pady=1)
        ttk.Label(r, text=l1, width=12).pack(side="left")
        ttk.Entry(r, textvariable=v1, width=9).pack(side="left")
        if l2:
            ttk.Label(r, text=l2, width=13).pack(side="left", padx=(8, 0))
            ttk.Entry(r, textvariable=v2, width=9).pack(side="left")

    def _build_status(self, par):
        bar = ttk.Frame(par)
        bar.pack(side="bottom", fill="x")
        self.pbar = ttk.Progressbar(bar, maximum=100)
        self.pbar.pack(side="left", fill="x", expand=True, padx=(0, 6))
        self.status = tk.StringVar(value="就绪")
        ttk.Label(bar, textvariable=self.status, width=46,
                  anchor="e").pack(side="left")
        self.log = tk.Text(par, height=4, relief="flat", background=SURF,
                           foreground=INK2, font=("Consolas", 9))
        self.log.configure(state="disabled")
        self.log.pack(side="bottom", fill="x", pady=(4, 0))

    def _build_tabs(self, par):
        self.nb = ttk.Notebook(par)
        self.nb.pack(fill="both", expand=True)

        self.fig1 = Figure(figsize=(10.2, 6.6), dpi=100, facecolor=SURF)
        t1 = ttk.Frame(self.nb)
        self.nb.add(t1, text=" 固定 U：Q 扫描 ")
        self.can1 = FigureCanvasTkAgg(self.fig1, master=t1)
        self.can1.get_tk_widget().pack(fill="both", expand=True)
        tb = NavigationToolbar2Tk(self.can1, t1)
        tb.update()
        tb.pack(side="bottom", fill="x")

        self.fig2 = Figure(figsize=(10.2, 6.6), dpi=100, facecolor=SURF)
        t2 = ttk.Frame(self.nb)
        self.nb.add(t2, text=" 多 Q：U 扫描 ")
        self.can2 = FigureCanvasTkAgg(self.fig2, master=t2)
        self.can2.get_tk_widget().pack(fill="both", expand=True)
        tb = NavigationToolbar2Tk(self.can2, t2)
        tb.update()
        tb.pack(side="bottom", fill="x")

        self.fig3 = Figure(figsize=(10.2, 6.6), dpi=100, facecolor=SURF)
        t3 = ttk.Frame(self.nb)
        self.nb.add(t3, text=" 极限环 / 时域 ")
        self.can3 = FigureCanvasTkAgg(self.fig3, master=t3)
        self.can3.get_tk_widget().pack(fill="both", expand=True)
        tb = NavigationToolbar2Tk(self.can3, t3)
        tb.update()
        tb.pack(side="bottom", fill="x")

        self.fig4 = Figure(figsize=(10.2, 6.6), dpi=100, facecolor=SURF)
        t4 = ttk.Frame(self.nb)
        self.nb.add(t4, text=" 论文变深度 ")
        self.can4 = FigureCanvasTkAgg(self.fig4, master=t4)
        self.can4.get_tk_widget().pack(fill="both", expand=True)
        tb = NavigationToolbar2Tk(self.can4, t4)
        tb.update()
        tb.pack(side="bottom", fill="x")

        self.fig5 = Figure(figsize=(10.2, 6.6), dpi=100, facecolor=SURF)
        t5 = ttk.Frame(self.nb)
        self.nb.add(t5, text=" 耦合判据 ")
        self.can5 = FigureCanvasTkAgg(self.fig5, master=t5)
        self.can5.get_tk_widget().pack(fill="both", expand=True)
        tb = NavigationToolbar2Tk(self.can5, t5)
        tb.update()
        tb.pack(side="bottom", fill="x")

        self.fig6 = Figure(figsize=(10.2, 6.6), dpi=100, facecolor=SURF)
        t6 = ttk.Frame(self.nb)
        self.nb.add(t6, text=" Liu 验证 ")
        self.can6 = FigureCanvasTkAgg(self.fig6, master=t6)
        self.can6.get_tk_widget().pack(fill="both", expand=True)
        tb = NavigationToolbar2Tk(self.can6, t6)
        tb.update()
        tb.pack(side="bottom", fill="x")

        self.fig7 = Figure(figsize=(10.2, 6.6), dpi=100, facecolor=SURF)
        t7 = ttk.Frame(self.nb)
        self.nb.add(t7, text=" 模态竞争 ")
        self.can7 = FigureCanvasTkAgg(self.fig7, master=t7)
        self.can7.get_tk_widget().pack(fill="both", expand=True)
        tb = NavigationToolbar2Tk(self.can7, t7)
        tb.update()
        tb.pack(side="bottom", fill="x")

        for fig, can in ((self.fig1, self.can1), (self.fig2, self.can2),
                         (self.fig3, self.can3), (self.fig4, self.can4),
                         (self.fig5, self.can5), (self.fig6, self.can6),
                         (self.fig7, self.can7)):
            self._placeholder(fig, can)

    def _placeholder(self, fig, can):
        fig.clear()
        ax = fig.add_subplot(111)
        ax.set_axis_off()
        ax.text(0.5, 0.5, "待计算", ha="center", va="center",
                transform=ax.transAxes, color=MUTED)
        can.draw_idle()

    # ================================================================ 预设
    def apply_preset(self, _e=None):
        name = self.preset.get()
        if name.startswith("订正"):
            vals = dict(f_e=585, Lmm=80, Wmm=80, c=340.3, kappa=0.61,
                        U=15, St=3.0327, phi=18.308, Q0=10, nbr=0)
            self.umin.set("10"); self.umax.set("30"); self.ustep.set("0.5")
            self.qlist.set("5, 10, 20, 50, 100, 300")
            self.use_liu.set(True)
        elif name.startswith("Liu"):
            vals = dict(f_e=585, Lmm=80, Wmm=80, c=340.3, kappa=0.61,
                        U=20, St=2.4314, phi=14.22, Q0=10, nbr=0)
            self.umin.set("14"); self.umax.set("30"); self.ustep.set("0.5")
            self.qlist.set("5, 10, 20, 50, 100, 300")
            self.use_liu.set(True)
        elif name.startswith("当前"):
            vals = dict(f_e=554.9, Lmm=120, Wmm=30, c=343.0, kappa=0.60,
                        U=15, St=0.40, phi=5.73, Q0=30, nbr=8)
            self.umin.set("10"); self.umax.set("25"); self.ustep.set("0.5")
            self.qlist.set("5, 10, 20, 50, 100, 300")
            self.use_liu.set(False)
        elif name.startswith("论文变深度"):
            vals = dict(Lmm=80, Wmm=60, c=343.0, U=20, St=0.40,
                        phi=0.0, Q0=10, nbr=0)
            self.umin.set("10"); self.umax.set("35"); self.ustep.set("1")
            self.qlist.set("5, 10, 20, 50, 100, 300")
            self.Q_depth.set("100")
            self.use_liu.set(False)
            for k, v in vals.items():
                getattr(self, k).set(str(v))
            self.update_depth_case()
            self._say("已载入论文变深度预设")
            return
        else:
            return
        for k, v in vals.items():
            getattr(self, k).set(str(v))
        self._say("已载入预设：%s" % name)

    def update_depth_case(self):
        """按论文表 1 / 图 42 更新当前深度的 f_e、kappa。"""
        try:
            D = int(float(self.D_mm.get()))
            case = qs.depth_case(D, use_exp=bool(self.depth_exp.get()))
        except Exception as e:
            messagebox.showwarning("深度", str(e))
            return
        self.f_e.set("%.3f" % case["f_e"])
        self.kappa.set("%.4f" % case["kappa"])
        self.Lmm.set("%.1f" % (case["L"] * 1e3))
        self.Wmm.set("%.1f" % (case["W"] * 1e3))
        self._say("D=%d mm：f_e=%.1f Hz，kappa=%.3f"
                  % (D, case["f_e"], case["kappa"]))

    # ================================================================ 参数
    def _case(self):
        def f(var, name):
            try:
                return float(var.get())
            except ValueError:
                raise ValueError("%s 不是数字" % name)

        return dict(
            name=self.preset.get(),
            f_e=f(self.f_e, "f_e"),
            L=f(self.Lmm, "L") * 1e-3,
            W=f(self.Wmm, "W") * 1e-3,
            c=f(self.c, "c"),
            kappa=f(self.kappa, "kappa"),
            U=f(self.U, "U"),
            St_s=f(self.St, "St_s"),
            phi_deg=f(self.phi, "phi"),
            Q0=f(self.Q0, "Q0"),
            use_liu=bool(self.use_liu.get()),
        )

    def _q_list(self):
        txt = self.qlist.get().replace("，", ",").replace(";", ",")
        vals = [float(x) for x in txt.replace(",", " ").split() if x]
        if not vals:
            raise ValueError("Q 列表为空")
        return np.array(vals, float)

    # ================================================================ 线程
    def _post(self, kind, payload=None):
        self.q.put((kind, payload))

    def _poll(self):
        try:
            while True:
                kind, payload = self.q.get_nowait()
                if kind == "prog":
                    frac, msg = payload
                    self.pbar["value"] = 100.0 * float(frac)
                    self.status.set(str(msg))
                elif kind == "fixed":
                    self.fixed_res = payload
                    self._draw_fixed()
                    self.status.set("固定 U Q 扫描完成")
                elif kind == "multi":
                    self.multi_res = payload
                    self._draw_multi()
                    self.status.set("多 Q U 扫描完成")
                elif kind == "lc":
                    self.lc_res = payload
                    self._draw_lc()
                    self.status.set("极限环仿真完成")
                elif kind == "lcscan":
                    self.lc_scan_res = payload
                    self._draw_lc()
                    self.status.set("Q–幅值扫描完成")
                elif kind == "depth":
                    self.depth_res = payload
                    self._draw_depth()
                    self._draw_coupling()
                    self.status.set("变深度 U 扫描完成")
                elif kind == "liuval":
                    self.liu_res = payload
                    self._draw_liu_validate()
                    self.status.set("Liu 验证完成")
                elif kind == "modes":
                    self.modes_res = payload
                    self._draw_modes()
                    self.status.set("模态竞争计算完成")
                elif kind == "err":
                    messagebox.showerror("计算失败", payload)
                    self.status.set("出错")
        except queue.Empty:
            pass
        self.after(100 if self._busy else 200, self._poll)

    def _run(self, fn):
        if self._busy:
            messagebox.showinfo("忙", "当前任务尚未结束。")
            return
        self._busy = True
        self.pbar["value"] = 0
        self.status.set("开始…")

        def work():
            try:
                fn()
            except Exception:
                self._post("err", traceback.format_exc())
            finally:
                self._busy = False

        threading.Thread(target=work, daemon=True).start()
        self.after(50, self._poll)

    def _prog(self, frac, msg):
        self._post("prog", (frac, msg))

    # ================================================================ 计算
    def run_fixed(self):
        try:
            case = self._case()
            qmin = float(self.qmin.get())
            qmax = float(self.qmax.get())
            nq = int(float(self.nq.get()))
            if qmin <= 0 or qmax <= qmin or nq < 3:
                raise ValueError("Q 范围/点数不合法")
            Qs = (np.geomspace(qmin, qmax, nq) if self.qlog.get()
                  else np.linspace(qmin, qmax, nq))
            nbr = int(float(self.nbr.get()))
            eps = float(self.eps.get())
            use_liu = bool(self.use_liu.get())
        except Exception as e:
            messagebox.showwarning("参数", str(e))
            return

        def job():
            res = qs.fixed_q_sweep(case, Qs, case["U"], use_liu=use_liu,
                                   n_override=nbr, eps=eps,
                                   prog=self._prog)
            self._post("fixed", res)

        self._run(job)

    def run_multi(self):
        try:
            case = self._case()
            umin = float(self.umin.get())
            umax = float(self.umax.get())
            ustep = float(self.ustep.get())
            if ustep <= 0 or umax <= umin:
                raise ValueError("U 范围/步长不合法")
            U = np.arange(umin, umax + 0.5 * ustep, ustep)
            Qs = self._q_list()
            nbr = int(float(self.nbr.get()))
            eps = float(self.eps.get())
            use_liu = bool(self.use_liu.get())
        except Exception as e:
            messagebox.showwarning("参数", str(e))
            return

        def job():
            res = qs.multi_q_u_sweep(case, U, Qs, use_liu=use_liu,
                                     n_override=nbr, eps=eps,
                                     prog=self._prog)
            self._post("multi", res)

        self._run(job)

    def run_depth(self):
        try:
            txt = self.dlist.get().replace("，", ",").replace(";", ",")
            Ds = [int(float(x)) for x in txt.replace(",", " ").split() if x]
            if not Ds:
                raise ValueError("深度列表为空")
            umin = float(self.umin.get())
            umax = float(self.umax.get())
            ustep = float(self.ustep.get())
            if ustep <= 0 or umax <= umin:
                raise ValueError("U 范围/步长不合法")
            U = np.arange(umin, umax + 0.5 * ustep, ustep)
            Q = float(self.Q_depth.get())
            use_exp = bool(self.depth_exp.get())
            St = float(self.St.get())
            phi = float(self.phi.get())
            eps = float(self.eps.get())
        except Exception as e:
            messagebox.showwarning("参数", str(e))
            return

        def job():
            res = qs.depth_u_scan(
                Ds, U, Q, use_exp=use_exp, St_s=St, phi_deg=phi,
                eps=eps, prog=self._prog)
            self._post("depth", res)

        self._run(job)

    # ================================================================ 极限环
    def run_lc(self):
        try:
            case = self._case()
            Q = float(self.Q_lc.get())
            u = float(self.U_lc.get())
            T = float(self.T_lc.get())
            dt = float(self.dt_lc.get())
            target = float(self.pt_lc.get())
            noise = float(self.np_lc.get())
            seed = int(float(self.seed_lc.get()))
            nbr = int(float(self.nbr.get()))
            use_liu = bool(self.use_liu.get())
            n, St, phi, ft = qs.mode_for_u(u, case, use_liu, nbr)
        except Exception as e:
            messagebox.showwarning("参数", str(e))
            return

        def job():
            p, G, gc = qs._param(Q, u, case, St, phi, n, 0.10)
            r = mc.delayed_simulate(
                p, T=T, dt=dt, seed=seed, noise_p=noise,
                target_p=(target if target > 0 else None))
            n0 = len(r["p"]) // 2
            r["p_rms"] = mc.rms(r["p"][n0:])
            r["a_rms"] = mc.rms(np.abs(r["a"][n0:]))
            r.update(Q=Q, U=u, n=n, f_e=case["f_e"], case=case, G=G)
            self._post("lc", r)

        self._run(job)

    def run_lc_scan(self):
        try:
            case = self._case()
            u = float(self.U_lc.get())
            T = float(self.T_lc.get())
            dt = float(self.dt_lc.get())
            target = float(self.pt_lc.get())
            noise = float(self.np_lc.get())
            seed = int(float(self.seed_lc.get()))
            nbr = int(float(self.nbr.get()))
            use_liu = bool(self.use_liu.get())
            Qs = self._q_list()
        except Exception as e:
            messagebox.showwarning("参数", str(e))
            return

        def job():
            out = {k: [] for k in ("Q", "p_rms", "a_rms", "beta", "n")}
            for i, Q in enumerate(Qs):
                self._prog((i + 0.5) / len(Qs), "Q=%.3g" % Q)
                n, St, phi, ft = qs.mode_for_u(u, case, use_liu, nbr)
                p, G, gc = qs._param(Q, u, case, St, phi, n, 0.10)
                r = mc.delayed_simulate(
                    p, T=T, dt=dt, seed=seed, noise_p=noise,
                    target_p=(target if target > 0 else None))
                n0 = len(r["p"]) // 2
                out["Q"].append(Q)
                out["p_rms"].append(mc.rms(r["p"][n0:]))
                out["a_rms"].append(mc.rms(np.abs(r["a"][n0:])))
                out["beta"].append(r["beta_s"])
                out["n"].append(n)
            out = {k: np.asarray(v, float) for k, v in out.items()}
            out.update(U=u, f_e=case["f_e"], case=case)
            self._post("lcscan", out)

        self._run(job)

    # ================================================================ 绘图
    @staticmethod
    def _broken(u, y, n):
        """在模态阶数变化处插入 NaN，避免跨分支斜线。"""
        u = np.asarray(u, float)
        y = np.asarray(y, float)
        n = np.asarray(n, float)
        order = np.argsort(u)
        u, y, n = u[order], y[order], n[order]
        uu, yy = [], []
        for i in range(len(u)):
            if i > 0 and n[i] != n[i - 1]:
                uu.append(0.5 * (u[i - 1] + u[i]))
                yy.append(np.nan)
            uu.append(u[i])
            yy.append(y[i])
        return np.asarray(uu), np.asarray(yy)

    def _draw_fixed(self):
        r = self.fixed_res
        if r is None:
            return
        fig = self.fig1
        fig.clear()
        ax1 = fig.add_subplot(2, 2, 1)
        ax2 = fig.add_subplot(2, 2, 2)
        ax3 = fig.add_subplot(2, 2, 3)
        ax4 = fig.add_subplot(2, 2, 4)
        Q = r["Q"]
        fc = r["f_cav"]
        fd = r["f_dom"]
        fe = r["f_e"]
        ft = r.get("f_target", np.nan)

        ax1.semilogx(Q, fc, "o-", ms=3, color="#1f5fa8",
                     label="cavity branch n=%d" % r["n_branch"])
        if np.isfinite(fd).any():
            ax1.semilogx(Q, fd, "s--", ms=3, color="#b3402a",
                         label="dominant")
        ax1.axhline(fe, color="k", lw=0.8, ls=":", label="f_e")
        if np.isfinite(ft):
            ax1.axhline(ft, color="#2ca02c", lw=0.8, ls="--",
                        label="f_target")
        ax1.set_xlabel("Q")
        ax1.set_ylabel("frequency (Hz)")
        ax1.set_title("固定 U=%.2f m/s：f(Q)" % r["u_fix"])
        ax1.grid(alpha=0.3, which="both")
        ax1.legend(fontsize=7)

        ax2.semilogx(Q, r["growth_cav"], "o-", ms=3, color="#1f5fa8",
                     label="cavity")
        ax2.semilogx(Q, r["growth_dom"], "s--", ms=3, color="#b3402a",
                     label="dominant")
        ax2.axhline(0, color="0.4", lw=0.8)
        ax2.set_xlabel("Q")
        ax2.set_ylabel("Re(lambda) (1/s)")
        ax2.set_title("growth(Q)")
        ax2.grid(alpha=0.3, which="both")
        ax2.legend(fontsize=7)

        m = np.isfinite(fc)
        ax3.loglog(1.0 / Q[m], np.abs(fc[m] - fe) + 1e-9, "o", ms=4,
                   color="#2ca02c")
        if m.sum() > 4:
            coef = np.polyfit(1.0 / Q[m], np.abs(fc[m] - fe), 1)
            xx = np.linspace(0, 1.0 / Q.min(), 50)
            ax3.loglog(xx, np.abs(np.polyval(coef, xx)) + 1e-9, "k--",
                       lw=1, label="linear fit")
        ax3.set_xlabel("1/Q")
        ax3.set_ylabel("|f_cav - f_e| (Hz)")
        ax3.set_title("高 Q 牵引：偏差 ~ 1/Q")
        ax3.grid(alpha=0.3, which="both")
        ax3.legend(fontsize=7)

        ax4.semilogx(Q, r["alpha"], "o-", ms=3, color="#9467bd")
        ax4.axhline(0, color="0.4", lw=0.8)
        ax4.set_xlabel("Q")
        ax4.set_ylabel("alpha = n - R_d")
        ax4.set_title("等效相位延迟 alpha(Q)")
        ax4.grid(alpha=0.3, which="both")

        fig.suptitle("%s：固定 U=%.2f m/s，f_e=%.1f Hz"
                     % (r["case"].get("name", ""), r["u_fix"], fe))
        fig.tight_layout()
        self.can1.draw_idle()

    def _draw_multi(self):
        r = self.multi_res
        if r is None:
            return
        fig = self.fig2
        fig.clear()
        ax1 = fig.add_subplot(1, 2, 1)
        ax2 = fig.add_subplot(1, 2, 2)
        Qs = np.unique(r["Q"])
        colors = matplotlib.colormaps["viridis"](
            np.linspace(0.05, 0.92, len(Qs)))
        for Q, col in zip(Qs, colors):
            m = np.abs(r["Q"] - Q) < 1e-9
            uu, ff = self._broken(r["U"][m], r["f_dom"][m], r["n"][m])
            _, gg = self._broken(r["U"][m], r["growth_dom"][m],
                                 r["n"][m])
            ax1.plot(uu, ff, "-o", ms=3, lw=1.4, color=col,
                     label="Q=%.4g" % Q)
            ax2.plot(uu, gg, "-", lw=1.4, color=col,
                     label="Q=%.4g" % Q)
        ft = r.get("f_target", None)
        if ft is not None and np.isfinite(ft).any():
            m = np.isfinite(ft)
            uu, ff = self._broken(r["U"][m], ft[m], r["n"][m])
            ax1.plot(uu, ff, "k--", lw=1.6, label="Liu f_np")
        ax1.axhline(r["case"]["f_e"], color="0.4", lw=0.8, ls=":")
        ax1.set_xlabel("U (m/s)")
        ax1.set_ylabel("frequency (Hz)")
        ax1.set_title("主导频率 f_dom(U)")
        ax1.grid(alpha=0.3)
        ax1.legend(fontsize=7, ncol=2)

        ax2.axhline(0, color="0.4", lw=0.8)
        ax2.set_xlabel("U (m/s)")
        ax2.set_ylabel("Re(lambda) (1/s)")
        ax2.set_title("主导分支增长率")
        ax2.grid(alpha=0.3)
        ax2.legend(fontsize=7, ncol=2)
        c = r["case"]
        fig.suptitle(
            "%s | f_e=%.1f L=%.0f W=%.0f kappa=%.3f "
            "St=%.4g phi=%.2f use_liu=%s | %d 条 Q 曲线"
            % (c.get("name", ""), c.get("f_e", np.nan),
               c.get("L", np.nan) * 1e3, c.get("W", np.nan) * 1e3,
               c.get("kappa", np.nan), c.get("St_s", np.nan),
               c.get("phi_deg", np.nan), c.get("use_liu", False),
               len(Qs)))
        fig.tight_layout()
        self.can2.draw_idle()

    def _draw_depth(self):
        r = self.depth_res
        if r is None:
            return
        fig = self.fig4
        fig.clear()
        ax1 = fig.add_subplot(1, 2, 1)
        ax2 = fig.add_subplot(1, 2, 2)
        Ds = np.unique(r["D"])
        colors = matplotlib.colormaps["plasma"](
            np.linspace(0.08, 0.88, len(Ds)))
        for D, col in zip(Ds, colors):
            m = r["D"] == D
            u = r["U"][m]
            uu, ft = self._broken(u, r["f_target"][m], r["n"][m])
            ax1.plot(uu, ft, "-", lw=1.4, color=col,
                     label="D=%.0f mm" % D)
            ax1.axhline(float(r["f_e"][m][0]), color=col, lw=0.7,
                        ls="--")
        ax1.set_xlabel("U (m/s)")
        ax1.set_ylabel("frequency (Hz)")
        ax1.set_title("变深度：Rossiter alpha=0（实线）与 f_e（虚线）")
        ax1.grid(alpha=0.3)
        ax1.legend(fontsize=7, ncol=2)

        fe = []
        ka = []
        for D in Ds:
            c = qs.depth_case(D, use_exp=bool(r.get("use_exp", True)))
            fe.append(c["f_e"])
            ka.append(c["kappa"])
        ax2.plot(Ds, fe, "o-", color="#1f5fa8", label="f_e")
        ax2.set_xlabel("D (mm)")
        ax2.set_ylabel("f_e (Hz)", color="#1f5fa8")
        ax2.grid(alpha=0.3)
        ax3 = ax2.twinx()
        ax3.plot(Ds, ka, "s--", color="#b3402a", label="kappa")
        ax3.set_ylabel("kappa", color="#b3402a")
        ax2.set_title("论文表 1 / 图 42：f_e(D)、kappa(D)")
        h1, l1 = ax2.get_legend_handles_labels()
        h2, l2 = ax3.get_legend_handles_labels()
        ax2.legend(h1 + h2, l1 + l2, fontsize=7, loc="best")

        fig.suptitle("论文变深度：L=80 mm, W=60 mm, Q=%.4g"
                     % r.get("Q", np.nan))
        fig.tight_layout()
        self.can4.draw_idle()

    def _draw_coupling(self):
        r = self.depth_res
        fig = self.fig5
        fig.clear()
        if r is None:
            self._placeholder(fig, self.can5)
            return
        ax1 = fig.add_subplot(1, 2, 1)
        ax2 = fig.add_subplot(1, 2, 2)
        Ds = np.unique(r["D"])
        Us = np.unique(r["U"])
        colors = matplotlib.colormaps["plasma"](
            np.linspace(0.08, 0.88, len(Ds)))
        Q = float(r.get("Q", np.nan))
        LAM = np.full((len(Ds), len(Us)), np.nan)
        for i, D in enumerate(Ds):
            m = r["D"] == D
            u = r["U"][m]
            fe = r["f_e"][m]
            ft = r["f_target"][m]
            lam = 1.0 / (1.0 + (2.0 * Q * (ft - fe) /
                                np.maximum(fe, 1e-9)) ** 2)
            for uu, lv in zip(u, lam):
                j = int(np.argmin(np.abs(Us - uu)))
                LAM[i, j] = lv
            uu, ll = self._broken(u, lam, r["n"][m])
            ax1.plot(uu, ll, "-o", ms=3, lw=1.3, color=colors[i],
                     label="D=%.0f mm" % D)
        ax1.axhline(0.5, color="k", lw=0.8, ls="--")
        ax1.set_xlabel("U (m/s)")
        ax1.set_ylabel("coupling index Λ")
        ax1.set_ylim(0.0, 1.05)
        ax1.set_title("Λ = 1 / [1 + (2Q(f_target-f_e)/f_e)^2]")
        ax1.grid(alpha=0.3)
        ax1.legend(fontsize=7, ncol=2)

        X, Y = np.meshgrid(Us, Ds)
        im = ax2.pcolormesh(X, Y, LAM, shading="auto",
                            cmap="RdYlGn", vmin=0.0, vmax=1.0)
        if np.isfinite(LAM).any():
            try:
                ax2.contour(X, Y, np.nan_to_num(LAM, nan=0.0),
                            levels=[0.5], colors="k", linewidths=1.0)
            except Exception:
                pass
        ax2.set_xlabel("U (m/s)")
        ax2.set_ylabel("D (mm)")
        ax2.set_title("耦合判据图：Λ>0.5 为耦合区（黑线）")
        fig.colorbar(im, ax=ax2, shrink=0.85, label="Λ")
        ax2.grid(alpha=0.2)

        fig.suptitle("耦合判据：Q=%.4g；Λ>0.5 等价于 |f_target-f_e| < f_e/(2Q)"
                     % Q)
        fig.tight_layout()
        self.can5.draw_idle()

    # ================================================================ Liu 验证
    def run_liu_validate(self):
        try:
            umin = float(self.umin.get())
            umax = float(self.umax.get())
            ustep = float(self.ustep.get())
            if ustep <= 0 or umax <= umin:
                raise ValueError("U 范围/步长不合法")
            U = np.arange(umin, umax + 0.5 * ustep, ustep)
        except Exception as e:
            messagebox.showwarning("参数", str(e))
            return

        def job():
            res = qs.liu_validate(U, exp=self.liu_exp)
            self._post("liuval", res)

        self._run(job)

    # ================================================================ 模态竞争
    @staticmethod
    def _parse_ns(txt):
        vals = []
        for part in txt.replace("，", ",").replace(";", " ").replace(
                ",", " ").split():
            if "-" in part and not part.startswith("-"):
                a, b = part.split("-", 1)
                vals.extend(range(int(float(a)), int(float(b)) + 1))
            else:
                vals.append(int(float(part)))
        vals = sorted(set(n for n in vals if n > 0))
        if not vals:
            raise ValueError("模态阶数列表为空")
        return vals

    def run_modes(self):
        try:
            case = self._case()
            umin = float(self.umin.get())
            umax = float(self.umax.get())
            ustep = float(self.ustep.get())
            if ustep <= 0 or umax <= umin:
                raise ValueError("U 范围/步长不合法")
            U = np.arange(umin, umax + 0.5 * ustep, ustep)
            ns = self._parse_ns(self.nmodes.get())
            use_liu = bool(self.use_liu.get())
            Q = float(self.Q0.get())
            eps = float(self.eps.get())
        except Exception as e:
            messagebox.showwarning("参数", str(e))
            return

        def job():
            res = qs.mode_gain_scan(
                case, U, ns=ns, use_liu=use_liu, Q=Q, eps=eps,
                prog=self._prog)
            self._post("modes", res)

        self._run(job)

    def load_liu_exp(self):
        p = filedialog.askopenfilename(
            title="Liu 实验 CSV（U,f_exp 或 U,f）",
            filetypes=[("CSV", "*.csv"), ("Text", "*.txt"),
                       ("All", "*.*")])
        if not p:
            return
        try:
            d = np.genfromtxt(p, delimiter=",", names=True,
                              encoding="utf-8-sig")
            names = [n.lower() for n in (d.dtype.names or ())]
            ucol = next((n for n in d.dtype.names
                         if n.lower() in ("u", "u_inf", "u∞", "velocity")),
                        None)
            fcol = next((n for n in d.dtype.names
                         if n.lower() in ("f_exp", "f", "f_np",
                                          "frequency")), None)
            if ucol is None or fcol is None:
                raise ValueError("需要 U 和 f/f_exp 列")
            uu = np.asarray(d[ucol], float)
            ff = np.asarray(d[fcol], float)
        except Exception:
            d = np.loadtxt(p, delimiter=",", skiprows=1)
            if d.ndim != 2 or d.shape[1] < 2:
                messagebox.showerror("载入实验", "无法解析 CSV，至少两列 U,f")
                return
            uu, ff = d[:, 0], d[:, 1]
        m = np.isfinite(uu) & np.isfinite(ff)
        self.liu_exp = list(zip(uu[m], ff[m]))
        self.liu_exp_info.set("实验：%s（%d 点）"
                              % (os.path.basename(p), int(m.sum())))
        self._say("已载入 Liu 实验 %d 点。" % int(m.sum()))
        if self.liu_res is not None:
            self.run_liu_validate()

    def _draw_liu_validate(self):
        r = self.liu_res
        fig = self.fig6
        fig.clear()
        if r is None:
            self._placeholder(fig, self.can6)
            return
        ax1 = fig.add_subplot(1, 2, 1)
        ax2 = fig.add_subplot(1, 2, 2)
        u = r["U"]
        ft = r["f_target"]
        fm = r["f_model"]
        fexp = r["f_exp"]
        ax1.plot(u, fm, "-o", ms=3, lw=1.5, color="#1f5fa8",
                 label="model")
        ax1.plot(u, ft, "k--", lw=1.2, label="Liu f_np (Eq.14)")
        me = np.isfinite(fexp)
        ax1.plot(u[me], fexp[me], "s", ms=4, color="#b3402a",
                 label="Liu experiment (Fig.14a)")
        ax1.set_xlabel("U (m/s)")
        ax1.set_ylabel("frequency (Hz)")
        ax1.set_title("Liu D=120：模型 vs 公式 vs 实验")
        ax1.grid(alpha=0.3)
        ax1.legend(fontsize=8)

        err_t = 100.0 * (fm - ft) / ft
        err_e = 100.0 * (fm - fexp) / fexp
        ax2.axhline(0, color="0.4", lw=0.8)
        ax2.plot(u, err_t, "-", lw=1.2, color="k", label="model vs f_np")
        ax2.plot(u[me], err_e[me], "s-", ms=3, lw=1.2,
                 color="#b3402a", label="model vs experiment")
        ax2.set_xlabel("U (m/s)")
        ax2.set_ylabel("error (%)")
        ax2.set_title("误差")
        ax2.grid(alpha=0.3)
        ax2.legend(fontsize=8)

        fig.suptitle("Liu 验证：D=120, L=W=80 mm, f_e=585 Hz, "
                     "kappa=0.61；逐模态 Q/St/phi")
        fig.tight_layout()
        self.can6.draw_idle()

    # ================================================================ 模态竞争
    @staticmethod
    def _mode_bands(ax, u, dn, colors):
        """按主导阶数给 U 轴加背景带；切换点画竖线。"""
        u = np.asarray(u, float)
        dn = np.asarray(dn, float)
        if u.size == 0:
            return
        i = 0
        while i < u.size:
            j = i
            while j + 1 < u.size and dn[j + 1] == dn[i]:
                j += 1
            x0 = u[i] if i == 0 else 0.5 * (u[i - 1] + u[i])
            x1 = u[j] if j == u.size - 1 else 0.5 * (u[j] + u[j + 1])
            n = int(dn[i])
            col = colors.get(n, "0.6") if n > 0 else "0.85"
            ax.axvspan(x0, x1, color=col, alpha=0.10, lw=0)
            if i > 0:
                ax.axvline(0.5 * (u[i - 1] + u[i]), color="0.35",
                           lw=0.8, ls=":")
            i = j + 1

    def _draw_modes(self):
        r = self.modes_res
        fig = self.fig7
        fig.clear()
        if r is None:
            self._placeholder(fig, self.can7)
            return
        ax1 = fig.add_subplot(2, 2, 1)
        ax2 = fig.add_subplot(2, 2, 2)
        ax3 = fig.add_subplot(2, 2, 3)
        ax4 = fig.add_subplot(2, 2, 4)
        ns = [int(n) for n in r["ns"]]
        cmap = matplotlib.colormaps["tab10"]
        colors = {n: cmap(i % 10) for i, n in enumerate(ns)}

        # (a) Gcrit_n(U) + 主导包络 + 背景带
        self._mode_bands(ax1, r["dom_u"], r["dom_n"], colors)
        for n in ns:
            m = r["n"] == n
            if not np.isfinite(r["Gcrit"][m]).any():
                continue
            ax1.semilogy(r["U"][m], r["Gcrit"][m], "-o", ms=3, lw=1.3,
                         color=colors[n], label="n=%d" % n)
        ax1.semilogy(r["dom_u"], r["dom_G"], "k--", lw=1.8,
                     label="主导包络")
        ax1.set_xlabel("U (m/s)")
        ax1.set_ylabel(r"$G_{\rm crit}$")
        ax1.set_title("各阶临界增益 Gcrit_n(U)")
        ax1.grid(alpha=0.3, which="both")
        ax1.legend(fontsize=7, ncol=2)

        # (b) 相对主导分支的增益比
        dom = np.full(r["Gcrit"].shape, np.nan)
        for i, u in enumerate(r["U"]):
            j = int(np.argmin(np.abs(r["dom_u"] - u)))
            dom[i] = r["dom_G"][j]
        with np.errstate(invalid="ignore", divide="ignore"):
            ratio = r["Gcrit"] / dom
        for n in ns:
            m = r["n"] == n
            if not np.isfinite(ratio[m]).any():
                continue
            ax2.semilogy(r["U"][m], ratio[m], "-o", ms=3, lw=1.3,
                         color=colors[n], label="n=%d" % n)
        ax2.axhline(1.0, color="k", lw=0.9, ls="--")
        ax2.set_xlabel("U (m/s)")
        ax2.set_ylabel(r"$G_{{\rm crit},n}/G_{{\rm crit},dom}$")
        ax2.set_title("相对增益（=1 即主导）")
        ax2.grid(alpha=0.3, which="both")
        ax2.legend(fontsize=7, ncol=2)

        # (c) 当前 U 的各阶 Gcrit / Gop 柱状图
        u0 = float(r["case"].get("U", r["dom_u"][0]))
        j0 = int(np.argmin(np.abs(r["dom_u"] - u0)))
        u0 = float(r["dom_u"][j0])
        m0 = np.abs(r["U"] - u0) < 1e-9
        ns0 = r["n"][m0]
        gc0 = r["Gcrit"][m0]
        gop0 = r["Gop"][m0]
        order = np.argsort(ns0)
        ns0, gc0, gop0 = ns0[order], gc0[order], gop0[order]
        if np.isfinite(gc0).any():
            base = max(1e-12, np.nanmin(gc0) * 0.5)
            xs = np.arange(ns0.size)
            bars = ax3.bar(xs, gc0 - base, bottom=base,
                           color=[colors[int(n)] for n in ns0],
                           alpha=0.85, width=0.62)
            dn0 = int(r["dom_n"][j0])
            for k, n in enumerate(ns0.astype(int)):
                if n == dn0:
                    bars[k].set_edgecolor("k")
                    bars[k].set_linewidth(2.0)
            ax3.plot(xs, gop0, "_", ms=14, mew=2, color="k",
                     label=r"$G_{op}=G_{crit}(1+\epsilon)$")
            for k, (g, go) in enumerate(zip(gc0, gop0)):
                if np.isfinite(g):
                    ax3.text(k, g * 1.35, "%.2e" % g, ha="center",
                             va="bottom", fontsize=7, rotation=90)
            ax3.set_yscale("log")
            ax3.set_ylim(base, np.nanmax(gc0) * 4)
            ax3.set_xticks(xs)
            ax3.set_xticklabels([str(int(n)) for n in ns0])
            ax3.legend(fontsize=7, loc="upper right")
        ax3.set_xlabel("模态阶数 n")
        ax3.set_ylabel("增益")
        ax3.set_title("U=%.1f m/s：各阶增益（黑框=主导）" % u0)
        ax3.grid(alpha=0.3, axis="y", which="both")

        # (d) 各阶临界分支频率
        self._mode_bands(ax4, r["dom_u"], r["dom_n"], colors)
        for n in ns:
            m = r["n"] == n
            if not np.isfinite(r["f"][m]).any():
                continue
            ax4.plot(r["U"][m], r["f"][m], "-o", ms=3, lw=1.3,
                     color=colors[n], label="n=%d" % n)
        ax4.axhline(float(r["case"]["f_e"]), color="0.4", lw=0.9,
                    ls=":", label="f_e")
        ax4.set_xlabel("U (m/s)")
        ax4.set_ylabel("临界分支频率 (Hz)")
        ax4.set_title("各阶分支频率 f_n(U)")
        ax4.grid(alpha=0.3)
        ax4.legend(fontsize=7, ncol=2)

        c = r["case"]
        fig.suptitle(
            "%s | 模态竞争：最低 Gcrit 者为主导，eps=%.2f | "
            "f_e=%.1f L=%.0f W=%.0f kappa=%.3f"
            % (c.get("name", ""), r["eps"], c.get("f_e", np.nan),
               c.get("L", np.nan) * 1e3, c.get("W", np.nan) * 1e3,
               c.get("kappa", np.nan)))
        fig.tight_layout()
        self.can7.draw_idle()

    def _draw_lc(self):
        fig = self.fig3
        fig.clear()
        ax1 = fig.add_subplot(2, 2, 1)
        ax2 = fig.add_subplot(2, 2, 2)
        ax3 = fig.add_subplot(2, 2, 3)
        ax4 = fig.add_subplot(2, 2, 4)
        r = self.lc_res
        if r is not None:
            n2 = len(r["p"]) // 2
            t = r["t"][n2:]
            p = r["p"][n2:]
            env = r["env"][n2:]
            ax1.plot(t, p, lw=0.9, color="#1f5fa8", label="p(t)")
            ax1.plot(t, env, lw=1.4, color="#b3402a",
                     label="envelope")
            ax1.plot(t, -env, lw=1.4, color="#b3402a")
            ax1.set_xlabel("t (s)")
            ax1.set_ylabel("p (Pa)")
            ax1.set_title("Q=%.4g, U=%.2f m/s：p(t)（后半段）"
                          % (r["Q"], r["U"]))
            ax1.grid(alpha=0.25)
            ax1.legend(fontsize=7)

            ax2.plot(p, r["pd"][n2:], lw=0.8, color="#2ca02c")
            ax2.set_xlabel("p (Pa)")
            ax2.set_ylabel("dp/dt (Pa/s)")
            ax2.set_title("极限环相图（后半段）")
            ax2.grid(alpha=0.25)

            f, P = mc.welch(p - np.mean(p), fs=1.0 / r["dt"],
                            nperseg=min(2048, max(64, len(p) // 4)))
            m = f > 0
            ax3.loglog(f[m], P[m] + 1e-30, color="#9467bd", lw=1.2)
            ax3.axvline(r["f_e"], color="k", lw=0.8, ls=":")
            ax3.set_xlabel("f (Hz)")
            ax3.set_ylabel("PSD")
            ax3.set_title("p 的谱（点线 f_e=%.1f Hz）" % r["f_e"])
            ax3.grid(alpha=0.25, which="both")
        else:
            for ax in (ax1, ax2, ax3):
                ax.set_axis_off()
                ax.text(0.5, 0.5, "待仿真", transform=ax.transAxes,
                        ha="center", va="center", color=MUTED)

        sc = self.lc_scan_res
        if sc is not None:
            ax4.semilogx(sc["Q"], sc["p_rms"], "o-",
                         color="#eb6834", label="p_rms")
            ax4.set_xlabel("Q")
            ax4.set_ylabel("p_rms (Pa)")
            ax4.set_title("极限环幅值 vs Q（U=%.2f）" % sc["U"])
            ax4.grid(alpha=0.25, which="both")
            ax4.legend(fontsize=7)
        elif r is not None:
            ax4.axis("off")
            ax4.text(0.03, 0.95,
                     "p_rms = %.3g Pa\na_rms = %.3g\nbeta_s = %.4g\n"
                     "Q = %.4g\nU = %.2f m/s\nn = %d"
                     % (r["p_rms"], r["a_rms"], r["beta_s"],
                        r["Q"], r["U"], r["n"]),
                     transform=ax4.transAxes, va="top")
        else:
            ax4.set_axis_off()
            ax4.text(0.5, 0.5, "待 Q–幅值扫描", transform=ax4.transAxes,
                     ha="center", va="center", color=MUTED)

        name = (r["case"].get("name", "") if r else
                (sc["case"].get("name", "") if sc else ""))
        fig.suptitle("%s：极限环 / 时域" % name)
        fig.tight_layout()
        self.can3.draw_idle()

    # ================================================================ 导出
    def _savepath(self, ext, types):
        return filedialog.asksaveasfilename(
            defaultextension=ext, filetypes=types,
            initialfile="Q_sweep" + ext)

    def save_csv(self):
        idx = self.nb.index(self.nb.select())
        p = self._savepath(".csv", [("CSV", "*.csv")])
        if not p:
            return
        if idx == 0:
            r = self.fixed_res
            if r is None:
                return
            with open(p, "w", encoding="utf-8-sig") as f:
                f.write("Q,G,f_crit,f_cav,growth_cav,f_dom,"
                        "growth_dom,alpha,n\n")
                for i in range(len(r["Q"])):
                    f.write("%.9g,%.9g,%.9g,%.9g,%.9g,%.9g,%.9g,"
                            "%.9g,%.0f\n"
                            % (r["Q"][i], r["G"][i], r["f_crit"][i],
                               r["f_cav"][i], r["growth_cav"][i],
                               r["f_dom"][i], r["growth_dom"][i],
                               r["alpha"][i], r["n"][i]))
        elif idx == 1:
            r = self.multi_res
            if r is None:
                return
            with open(p, "w", encoding="utf-8-sig") as f:
                f.write("Q,U,n,f_target,f_cav,f_dom,growth_dom,n_dom\n")
                for i in range(len(r["Q"])):
                    f.write("%.9g,%.9g,%.0f,%.9g,%.9g,%.9g,%.9g,%.0f\n"
                            % (r["Q"][i], r["U"][i], r["n"][i],
                               r["f_target"][i], r["f_cav"][i],
                               r["f_dom"][i], r["growth_dom"][i],
                               r["n_dom"][i]))
        elif idx == 2:
            sc = self.lc_scan_res
            r = self.lc_res
            if sc is not None:
                with open(p, "w", encoding="utf-8-sig") as f:
                    f.write("Q,p_rms,a_rms,beta_s,n\n")
                    for i in range(len(sc["Q"])):
                        f.write("%.9g,%.9g,%.9g,%.9g,%.0f\n"
                                % (sc["Q"][i], sc["p_rms"][i],
                                   sc["a_rms"][i], sc["beta"][i],
                                   sc["n"][i]))
            elif r is not None:
                with open(p, "w", encoding="utf-8-sig") as f:
                    f.write("t,p,env\n")
                    for t, pp, ee in zip(r["t"], r["p"], r["env"]):
                        f.write("%.9g,%.9g,%.9g\n" % (t, pp, ee))
            else:
                return
        elif idx == 3:
            r = self.depth_res
            if r is None:
                return
            with open(p, "w", encoding="utf-8-sig") as f:
                f.write("D,kappa,f_e,U,n,f_target,f_cav,f_dom,"
                        "growth_dom,n_dom\n")
                for i in range(len(r["D"])):
                    f.write("%.0f,%.6g,%.9g,%.9g,%.0f,%.9g,%.9g,"
                            "%.9g,%.9g,%.0f\n"
                            % (r["D"][i], r["kappa"][i], r["f_e"][i],
                               r["U"][i], r["n"][i], r["f_target"][i],
                               r["f_cav"][i], r["f_dom"][i],
                               r["growth_dom"][i], r["n_dom"][i]))
        elif idx == 4:
            r = self.depth_res
            if r is None:
                return
            Q = float(r.get("Q", np.nan))
            with open(p, "w", encoding="utf-8-sig") as f:
                f.write("D,U,f_e,f_target,f_dom,coupling_index,"
                        "detuning_over_linewidth\n")
                for i in range(len(r["D"])):
                    fe = r["f_e"][i]
                    ft = r["f_target"][i]
                    lam = 1.0 / (1.0 + (2.0 * Q * (ft - fe) /
                                        max(fe, 1e-9)) ** 2)
                    det = (abs(ft - fe) /
                           max(fe / max(Q, 1e-9), 1e-9))
                    f.write("%.0f,%.9g,%.9g,%.9g,%.9g,%.9g,%.9g\n"
                            % (r["D"][i], r["U"][i], fe, ft,
                               r["f_dom"][i], lam, det))
        elif idx == 5:
            r = self.liu_res
            if r is None:
                return
            with open(p, "w", encoding="utf-8-sig") as f:
                f.write("U,n,Q,St_s,phi_deg,f_target,f_model,growth,f_exp\n")
                for i in range(len(r["U"])):
                    f.write("%.9g,%.0f,%.9g,%.9g,%.9g,%.9g,%.9g,%.9g,%.9g\n"
                            % (r["U"][i], r["n"][i], r["Q"][i],
                               r["St_s"][i], r["phi_deg"][i],
                               r["f_target"][i], r["f_model"][i],
                               r["growth"][i], r["f_exp"][i]))
        elif idx == 6:
            r = self.modes_res
            if r is None:
                return
            with open(p, "w", encoding="utf-8-sig") as f:
                f.write("U,n,Gcrit,Gop,f,alpha,gamma,Rd,Q,dominant\n")
                for i in range(len(r["U"])):
                    j = int(np.argmin(np.abs(r["dom_u"] - r["U"][i])))
                    dg = r["dom_G"][j]
                    isd = 1 if (np.isfinite(dg) and
                                np.isfinite(r["Gcrit"][i]) and
                                abs(r["Gcrit"][i] - dg) <=
                                1e-12 * max(1.0, abs(dg))) else 0
                    f.write("%.9g,%.0f,%.9g,%.9g,%.9g,%.9g,%.9g,"
                            "%.9g,%.9g,%.0f\n"
                            % (r["U"][i], r["n"][i], r["Gcrit"][i],
                               r["Gop"][i], r["f"][i], r["alpha"][i],
                               r["gamma"][i], r["Rd"][i], r["Q"][i],
                               isd))
        self.status.set("已写 %s" % p)

    def save_png(self):
        idx = self.nb.index(self.nb.select())
        p = self._savepath(".png", [("PNG", "*.png")])
        if not p:
            return
        (self.fig1 if idx == 0 else
         self.fig2 if idx == 1 else
         self.fig3 if idx == 2 else
         self.fig4 if idx == 3 else
         self.fig5 if idx == 4 else
         self.fig6 if idx == 5 else self.fig7).savefig(p, dpi=160)
        self.status.set("已写 %s" % p)

    def _say(self, text):
        self.status.set(str(text)[:80])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        ok = qs.selftest()
        print("SELFTEST", "PASS" if ok else "FAIL")
        return 0 if ok else 1
    app = App()
    if args.smoke:
        app.update()
        r = qs.mode_gain_scan(
            app._case(), np.array([14.0, 15.0, 16.0]), ns=(4, 5, 6),
            use_liu=bool(app.use_liu.get()), Q=float(app.Q0.get()),
            eps=float(app.eps.get()))
        app.modes_res = r
        app._draw_modes()
        app.update()
        app.after(250, app.destroy)
        app.mainloop()
        try:
            print("SMOKE OK")
        except Exception:
            pass
        # 冻结 onefile 下 Tk 的 after 回调可能让子进程滞留；
        # smoke 是一次性测试，直接退出，保证进程和 _MEI 目录被清理。
        os._exit(0)
    app.mainloop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
