# -*- coding: utf-8 -*-
"""
model_gui.py —— 深腔流声耦合动力学模型（独立版界面）

页面
  1 稳定性/根轨迹 : 复本征值、临界增益分支
  2 锁频与 α      : f(U)、R_d、n、γ、α、相位预算
  3 时域/极限环   : p(t)、包络、PSD、|a|(t)
  4 涡—边缘相位   : 最近距离 ≠ 辐射峰
  5 参数提取      : 从 Alpha NPZ / 手工量提取 f_a、R_d、κ、α
  6 文献双振子    : Bourquard & Noiray (2021) 的稳定性/分岔图
  7 Liu f_np 复现 : 逐模态参数复现 Liu (2023) 的 f_np(U) 锯齿
  8 说明

用法
  python model_gui.py
  python model_gui.py --selftest
"""

import argparse
import os
import sys
import time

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

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import model_core as mc

SURF, INK1, INK2, MUTED, GRID = (
    "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9")
COL_A, COL_B, COL_C, COL_D = "#2a78d6", "#eb6834", "#3a9d5d", "#8a5cd6"
TWOPI = 2.0 * np.pi

# Liu (2023) D=120 mm 逐模态动力学参数 (Q, St_s, phi_r=phi_e [deg])
LIU_MODE = {
    3: (7.5704, 1.8725, 6.782),
    4: (10.0000, 2.4314, 14.220),
    5: (10.0000, 3.0327, 18.308),
    6: (10.0000, 3.5260, 58.930),
}


def liu_target(U, f_e, L, c, kappa):
    """Liu (2023) Eq. (9)/(13)/(14): n_p, f_a, R_d, gamma, f_np."""
    U = float(U)
    M = U / c
    fa = U / (L * (M + 1.0 / kappa))
    Rd = f_e / fa
    n = int(round(Rd))
    gam = n / Rd - 1.0
    return n, fa, Rd, gam, fa * (n - gam)


class ScrollFrame(ttk.Frame):
    def __init__(self, master, width=430, **kw):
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
    def __init__(self):
        super().__init__()
        self.title("深腔流声耦合动力学模型（Bourquard–Noiray 框架 + 两端口延迟）")
        self.geometry("1580x960+20+10")
        self.minsize(1220, 760)
        try:
            self.configure(background=SURF)
            ttk.Style(self).theme_use("vista")
        except Exception:
            pass

        self.p = None
        self.roots = None
        self.root = None
        self.pb = None
        self.branch = None
        self.branches = None
        self.sweep = None
        self.bmap = None
        self.sim = None
        self.vr = None
        self.paper = None
        self.extract = None
        self.liu = None
        self.alpha_data = None
        self._busy = False

        self._build_menu()
        left = ScrollFrame(self, width=430)
        left.pack(side="left", fill="y", padx=(8, 4), pady=8)
        right = ttk.Frame(self)
        right.pack(side="left", fill="both", expand=True, padx=(0, 8),
                   pady=8)
        self._build_status(right)
        self._build_display(right)
        self._build_controls(left.inner)
        self._say("先设工况 →『线性根』；再『扫描 U』/『时域』。"
                  "高 Q 时选 Q≥100，模态才会锁在 f_e 附近。")

    # ================================================================ 菜单
    def _build_menu(self):
        m = tk.Menu(self)
        fm = tk.Menu(m, tearoff=False)
        fm.add_command(label="导入 Alpha NPZ…", command=self.load_alpha)
        fm.add_command(label="导出结果 NPZ…", command=self.save_npz)
        fm.add_command(label="导出当前图 PNG…", command=self.save_png)
        fm.add_separator()
        fm.add_command(label="退出", command=self.destroy)
        m.add_cascade(label="文件", menu=fm)
        cm = tk.Menu(m, tearoff=False)
        cm.add_command(label="线性根/稳定性", command=self.compute_linear)
        cm.add_command(label="扫描 U", command=self.compute_sweep)
        cm.add_command(label="时域仿真", command=self.compute_time)
        cm.add_command(label="涡—边缘相位", command=self.compute_vortex)
        cm.add_separator()
        cm.add_command(label="文献双振子", command=self.compute_paper)
        cm.add_command(label="Liu f_np 复现", command=self.compute_liu)
        m.add_cascade(label="计算", menu=cm)
        hm = tk.Menu(m, tearoff=False)
        hm.add_command(label="模型说明", command=lambda: self.nb.select(7))
        m.add_cascade(label="帮助", menu=hm)
        self.config(menu=m)

    # ================================================================ 状态
    def _build_status(self, par):
        f = ttk.Frame(par)
        f.pack(side="bottom", fill="x", pady=(6, 0))
        self.pbar = ttk.Progressbar(f, mode="determinate")
        self.pbar.pack(side="left", fill="x", expand=True)
        self.plbl = ttk.Label(f, text="就绪", foreground=MUTED, width=42,
                              anchor="w")
        self.plbl.pack(side="left", padx=(8, 0))
        self.info_lbl = ttk.Label(par, text="", foreground=INK2,
                                  anchor="w", justify="left", wraplength=1050)
        self.info_lbl.pack(side="bottom", fill="x", pady=(2, 0))
        wrap = ttk.Frame(par)
        wrap.pack(side="bottom", fill="x", pady=(4, 0))
        self.log = tk.Text(wrap, height=4, relief="flat", background=SURF,
                           foreground=INK2, font=("Consolas", 9))
        self.log.configure(state="disabled")
        self.log.pack(fill="x")

    def _say(self, text, clear=False):
        self.log.configure(state="normal")
        if clear:
            self.log.delete("1.0", "end")
        self.log.insert("end", time.strftime("%H:%M:%S ") + str(text) + "\n")
        self.log.see("end")
        self.log.configure(state="disabled")
        self._status(str(text)[:80])

    def _info(self, text):
        self.info_lbl.configure(text=text)

    def _status(self, text):
        self.plbl.configure(text=text)

    def _prog(self, frac, text=None):
        self.pbar["value"] = float(np.clip(frac, 0, 1)) * 100
        if text:
            self._status(text)
        self.update_idletasks()

    # ================================================================ 显示
    def _build_display(self, par):
        self.nb = ttk.Notebook(par)
        self.nb.pack(fill="both", expand=True)
        self.figs = {}
        self.cans = {}
        names = ["  稳定性/根轨迹  ", "  锁频与 α  ", "  时域/极限环  ",
                 "  涡—边缘相位  ", "  参数提取  ", "  文献双振子  ",
                 "  Liu f_np 复现  ", "  说明  "]
        for i, name in enumerate(names):
            fr = ttk.Frame(self.nb)
            self.nb.add(fr, text=name)
            if i == 7:
                self._build_help(fr)
                continue
            fig = Figure(figsize=(10.2, 7.2), dpi=100, facecolor=SURF)
            can = FigureCanvasTkAgg(fig, master=fr)
            tb = NavigationToolbar2Tk(can, fr, pack_toolbar=False)
            tb.update()
            tb.pack(side="bottom", fill="x")
            can.get_tk_widget().pack(fill="both", expand=True)
            self.figs[i] = fig
            self.cans[i] = can
            ax = fig.add_subplot(111)
            ax.set_facecolor(SURF)
            ax.text(0.5, 0.5, "待计算", transform=ax.transAxes,
                    ha="center", va="center", color=MUTED)
            ax.set_axis_off()
            can.draw_idle()

    def _build_help(self, fr):
        t = tk.Text(fr, wrap="word", relief="flat", background=SURF,
                    foreground=INK2, font=("Microsoft YaHei", 10), padx=16,
                    pady=12)
        t.pack(fill="both", expand=True)
        t.insert("end", HELP_TEXT)
        t.configure(state="disabled")

    # ================================================================ 控件
    def _lab(self, par, text, row, var, width=12, unit=""):
        ttk.Label(par, text=text).grid(row=row, column=0, sticky="w",
                                       padx=(2, 4), pady=2)
        e = ttk.Entry(par, textvariable=var, width=width)
        e.grid(row=row, column=1, sticky="w", pady=2)
        if unit:
            ttk.Label(par, text=unit, foreground=MUTED).grid(
                row=row, column=2, sticky="w", padx=(3, 0))
        return e

    def _sec(self, par, text):
        lf = ttk.LabelFrame(par, text=text)
        lf.pack(fill="x", padx=2, pady=(8, 2))
        return lf

    def _build_controls(self, par):
        # 订正默认工况（2026-11-25）：f_e=585 Hz, L=80 mm, U=15 m/s。
        # 配套按 Liu D=120：W=80 mm, c=340.3, kappa=0.61, Q=10,
        # St_s=3.0327, phi=18.308 deg（R_d=5.25 -> n=5）。
        # 旧默认：554.9 Hz, L=120 mm, W=30 mm, c=343, U=36, Q=150。
        self.u_var = tk.StringVar(value="15")
        self.c_var = tk.StringVar(value="340.3")
        self.L_var = tk.StringVar(value="80")
        self.W_var = tk.StringVar(value="80")
        self.rho_var = tk.StringVar(value="1.2")
        self.fe_var = tk.StringVar(value="585")
        self.Q_var = tk.StringVar(value="10")
        self.kappa_var = tk.StringVar(value="0.61")
        self.St_var = tk.StringVar(value="3.0327")
        self.mode_var = tk.StringVar(value="1")

        self.sig_var = tk.StringVar(value="-50")
        self.beta_var = tk.StringVar(value="1e-2")
        self.Ke_var = tk.StringVar(value="1.0")
        self.G_var = tk.StringVar(value="auto")
        self.eps_var = tk.StringVar(value="0.30")
        self.phir_var = tk.StringVar(value="18.308")
        self.phie_var = tk.StringVar(value="18.308")
        self.edge_var = tk.BooleanVar(value=False)
        self.n_var = tk.StringVar(value="5")

        self.u1_var = tk.StringVar(value="10")
        self.u2_var = tk.StringVar(value="30")
        self.nu_var = tk.StringVar(value="21")

        self.T_var = tk.StringVar(value="0.30")
        self.dt_var = tk.StringVar(value="2e-5")
        self.ptgt_var = tk.StringVar(value="120")
        self.np_var = tk.StringVar(value="0")
        self.na_var = tk.StringVar(value="0")
        self.nsig_var = tk.StringVar(value="0")
        self.seed_var = tk.StringVar(value="0")
        self.cal_var = tk.BooleanVar(value=True)

        self.tc_var = tk.StringVar(value="0.006")
        self.uc_var = tk.StringVar(value="20")
        self.h_var = tk.StringVar(value="15")
        self.wv_var = tk.StringVar(value="1.5")
        self.deriv_var = tk.BooleanVar(value=True)

        self.f0x_var = tk.StringVar(value="585")
        self.Ux_var = tk.StringVar(value="15")
        self.Lx_var = tk.StringVar(value="80")
        self.kx_var = tk.StringVar(value="0.61")
        self.fex_var = tk.StringVar(value="585")
        self.Qx_var = tk.StringVar(value="10")

        self.pU_var = tk.StringVar(value="74")
        self.pL_var = tk.StringVar(value="250")
        self.pW_var = tk.StringVar(value="30")
        self.pc_var = tk.StringVar(value="345")
        self.pmode_var = tk.StringVar(value="3")
        self.palpha_var = tk.StringVar(value="40")

        # 1 工况
        lf = self._sec(par, "1. 工况 / 腔体")
        self._lab(lf, "U∞", 0, self.u_var, unit="m/s")
        self._lab(lf, "c", 1, self.c_var, unit="m/s")
        self._lab(lf, "L（腔深/口长）", 2, self.L_var, unit="mm")
        self._lab(lf, "W（口部展向）", 3, self.W_var, unit="mm")
        self._lab(lf, "ρ", 4, self.rho_var, unit="kg/m³")
        self._lab(lf, "f_e（未耦合）", 5, self.fe_var, unit="Hz")
        self._lab(lf, "Q（腔体）", 6, self.Q_var)
        self._lab(lf, "κ=U_c/U∞", 7, self.kappa_var)
        self._lab(lf, "St_s=f_s W/U", 8, self.St_var)
        self._lab(lf, "声模态阶数", 9, self.mode_var)

        # 2 模型
        lf = self._sec(par, "2. 两端口模型")
        self._lab(lf, "σ_s（剪切层增长）", 0, self.sig_var, unit="rad/s")
        self._lab(lf, "β_s（饱和）", 1, self.beta_var)
        self._lab(lf, "K_e（边缘散射）", 2, self.Ke_var)
        self._lab(lf, "G=K_eK_r（auto/值）", 3, self.G_var)
        self._lab(lf, "ε（高于阈值）", 4, self.eps_var)
        self._lab(lf, "φ_r（唇口）", 5, self.phir_var, unit="deg")
        self._lab(lf, "φ_e（边缘）", 6, self.phie_var, unit="deg")
        ttk.Checkbutton(lf, text="边缘源 ∝ da/dt（+90°）",
                        variable=self.edge_var).grid(
            row=7, column=0, columnspan=3, sticky="w", pady=2)
        ttk.Label(lf, text="分支 n").grid(row=8, column=0, sticky="w")
        ttk.Combobox(lf, textvariable=self.n_var, width=10,
                     values=["自动"] + [str(i) for i in range(1, 9)],
                     state="readonly").grid(row=8, column=1, sticky="w")

        bf = ttk.Frame(par)
        bf.pack(fill="x", padx=2, pady=(6, 2))
        ttk.Button(bf, text="线性根/稳定性", command=self.compute_linear).pack(
            fill="x", pady=2)
        ttk.Button(bf, text="扫描 U", command=self.compute_sweep).pack(
            fill="x", pady=2)
        ttk.Button(bf, text="时域仿真", command=self.compute_time).pack(
            fill="x", pady=2)
        ttk.Button(bf, text="涡—边缘相位", command=self.compute_vortex).pack(
            fill="x", pady=2)

        # 扫描 U
        lf = self._sec(par, "3. 扫描 U")
        self._lab(lf, "U 从", 0, self.u1_var, unit="m/s")
        self._lab(lf, "到", 1, self.u2_var, unit="m/s")
        self._lab(lf, "点数", 2, self.nu_var)

        # 时域
        lf = self._sec(par, "4. 时域")
        self._lab(lf, "T", 0, self.T_var, unit="s")
        self._lab(lf, "dt", 1, self.dt_var, unit="s")
        self._lab(lf, "目标 p_rms", 2, self.ptgt_var, unit="Pa")
        self._lab(lf, "加性噪声 p", 3, self.np_var)
        self._lab(lf, "加性噪声 a", 4, self.na_var)
        self._lab(lf, "σ_s 乘性噪声", 5, self.nsig_var, unit="rad/s")
        self._lab(lf, "seed", 6, self.seed_var)
        ttk.Checkbutton(lf, text="按目标幅值标定 β_s",
                        variable=self.cal_var).grid(
            row=7, column=0, columnspan=3, sticky="w")

        # 涡
        lf = self._sec(par, "5. 涡—边缘")
        self._lab(lf, "t_c（最近距离）", 0, self.tc_var, unit="s")
        self._lab(lf, "U_c", 1, self.uc_var, unit="m/s")
        self._lab(lf, "h（横向偏置）", 2, self.h_var, unit="mm")
        self._lab(lf, "涡宽", 3, self.wv_var, unit="ms")
        ttk.Checkbutton(lf, text="边缘力取 dF/dt", variable=self.deriv_var).grid(
            row=4, column=0, columnspan=3, sticky="w")

        # 提取
        lf = self._sec(par, "6. 从 Alpha / 手工提取")
        self._lab(lf, "f0（耦合音调）", 0, self.f0x_var, unit="Hz")
        self._lab(lf, "U∞", 1, self.Ux_var, unit="m/s")
        self._lab(lf, "L", 2, self.Lx_var, unit="mm")
        self._lab(lf, "κ", 3, self.kx_var)
        self._lab(lf, "f_e", 4, self.fex_var, unit="Hz")
        self._lab(lf, "Q", 5, self.Qx_var)
        ttk.Button(lf, text="导入 Alpha NPZ…", command=self.load_alpha).grid(
            row=6, column=0, columnspan=2, sticky="w", pady=2)
        ttk.Button(lf, text="计算提取参数", command=self.compute_extract).grid(
            row=7, column=0, columnspan=2, sticky="w", pady=2)
        ttk.Button(lf, text="把提取值填入模型", command=self.apply_extract).grid(
            row=8, column=0, columnspan=2, sticky="w", pady=2)

        # 文献
        lf = self._sec(par, "7. 文献双振子（JFM 2021）")
        self._lab(lf, "U", 0, self.pU_var, unit="m/s")
        self._lab(lf, "L", 1, self.pL_var, unit="mm")
        self._lab(lf, "W", 2, self.pW_var, unit="mm")
        self._lab(lf, "c", 3, self.pc_var, unit="m/s")
        self._lab(lf, "mode", 4, self.pmode_var)
        self._lab(lf, "α（=ω_a/2Q）", 5, self.palpha_var, unit="rad/s")
        ttk.Button(lf, text="计算文献图", command=self.compute_paper).grid(
            row=6, column=0, columnspan=2, sticky="w", pady=2)

        # 8 Liu f_np 复现
        lf = self._sec(par, "8. Liu f_np 复现（D=120）")
        ttk.Label(lf, text="固定：L=80 mm, W=80 mm, f_e=585 Hz, κ=0.61；"
                           "按 U∞ 自动选 n_p",
                  foreground=MUTED, wraplength=410, justify="left").grid(
            row=0, column=0, columnspan=3, sticky="w", pady=(0, 4))
        ttk.Button(lf, text="载入当前 U 的模态参数",
                   command=self.apply_liu_preset).grid(
            row=1, column=0, columnspan=2, sticky="w", pady=2)
        ttk.Button(lf, text="计算 f_np(U) 曲线",
                   command=self.compute_liu).grid(
            row=2, column=0, columnspan=2, sticky="w", pady=2)

        ttk.Label(par, text="提示：Q 低（~30）时 487 Hz 分支可能比 555 Hz 增长快；"
                            "高 Q 才会锁在 f_e。",
                  foreground=MUTED, wraplength=410,
                  justify="left").pack(anchor="w", padx=4, pady=(8, 2))

    # ================================================================ 读取
    @staticmethod
    def _num(var, default=None):
        s = var.get().strip()
        if not s:
            if default is None:
                raise ValueError("空值")
            return float(default)
        return float(s)

    def _read_delay(self):
        U = self._num(self.u_var)
        c = self._num(self.c_var)
        L = self._num(self.L_var) * 1e-3
        W = self._num(self.W_var) * 1e-3
        rho = self._num(self.rho_var)
        fe = self._num(self.fe_var)
        Q = self._num(self.Q_var)
        kap = self._num(self.kappa_var)
        St = self._num(self.St_var)
        sig = self._num(self.sig_var)
        beta = self._num(self.beta_var)
        Ke = self._num(self.Ke_var)
        eps = self._num(self.eps_var)
        phr = np.deg2rad(self._num(self.phir_var))
        phe = np.deg2rad(self._num(self.phie_var))
        nsel = None if self.n_var.get().startswith("自动") else \
            int(self.n_var.get())
        p = mc.delayed_params(
            f_e=fe, Q=Q, L=L, c=c, U=U, kappa=kap, St_s=St, W=W, rho=rho,
            sigma_s=sig, beta_s=beta, K_e=Ke, phi_r=phr, phi_e=phe,
            edge_deriv=bool(self.edge_var.get()))
        gtxt = self.G_var.get().strip().lower()
        if gtxt in ("", "auto", "自动"):
            G, b = mc.auto_gain(p, n=nsel, eps=eps, prefer_f=fe)
            p["G"] = G
            p["K_r"] = G / Ke if Ke else 0.0
        else:
            G = float(gtxt)
            p["G"] = G
            p["K_r"] = G / Ke if Ke else 0.0
            br = mc.delayed_critical_gain(p)
            b = min(br, key=lambda d: abs(d["f"] - fe)) if br else None
        self.branches = mc.delayed_critical_gain(p)
        if b is None and self.branches:
            b = min(self.branches, key=lambda d: abs(d["f"] - fe))
        self.branch = b
        return p

    # ================================================================ 线性
    def compute_linear(self):
        if self._busy:
            return
        self._busy = True
        try:
            self._status("求闭环复根…")
            self._prog(0.1)
            p = self._read_delay()
            roots = mc.delayed_roots(p, nscan=1800, verbose=False)
            self.p = p
            self.roots = roots
            self.root = mc.delayed_dominant(p, nscan=1400)
            if self.root is None:
                raise ValueError("没有找到闭环根；检查参数或增大 ε。")
            self.pb = mc.delayed_phase_budget(p, self.root)
            self._prog(0.7)
            self._draw_stability()
            self._draw_phase()
            self._prog(1.0, "线性根完成")
            b = self.branch
            self._info(
                "G=%.4g（G_crit=%.4g, n=%s）｜根 f=%.1f Hz, growth=%.2f 1/s"
                "｜φ_extra=%.1f°, α=%.3f, R_d=%.3f, n=%d, γ=%.3f｜"
                "f_e=%.1f, f_a=%.1f Hz" % (
                    p["G"], (b["G"] if b else np.nan),
                    (b["n"] if b else "?"),
                    self.root.imag / TWOPI, self.root.real,
                    np.rad2deg(self.pb["phi_extra"]), self.pb["alpha"],
                    self.pb["Rd"], self.pb["n"], self.pb["gamma"],
                    p["f_e"], 1.0 / p["tau"]))
            self._say("根：f=%.2f Hz, growth=%.2f；α=%.3f，γ=%.3f" % (
                self.root.imag / TWOPI, self.root.real,
                self.pb["alpha"], self.pb["gamma"]))
        except Exception as e:
            messagebox.showwarning("计算失败", str(e))
            self._say("失败：" + str(e))
        finally:
            self._busy = False
            self._status("就绪")

    def _prep(self, fig, nrow=1, ncol=1, **kw):
        fig.clf()
        kw.pop("figsize", None)   # 图幅在 Figure 构造时已定
        axes = []
        for i in range(nrow * ncol):
            ax = fig.add_subplot(nrow, ncol, i + 1, **kw)
            ax.set_facecolor(SURF)
            ax.grid(color=GRID, lw=0.6, alpha=0.8)
            ax.tick_params(colors=INK2, labelsize=8)
            for sp in ax.spines.values():
                sp.set_color(GRID)
            axes.append(ax)
        return axes

    def _draw_stability(self):
        fig = self.figs[0]
        ax1, ax2 = self._prep(fig, 1, 2, figsize=(10.2, 7.2))
        roots = self.roots or []
        if roots:
            re = [z.real for z in roots]
            im = [z.imag / TWOPI for z in roots]
            ax1.scatter(re, im, s=28, c=COL_A, zorder=3,
                        label="闭环根")
            if self.root is not None:
                ax1.scatter([self.root.real], [self.root.imag / TWOPI],
                            s=110, marker="*", c=COL_B, zorder=4,
                            label="主根")
        ax1.axvline(0, color=MUTED, lw=1, ls="--")
        ax1.set_xlabel("growth  Re λ  [1/s]")
        ax1.set_ylabel("频率  Im λ/2π  [Hz]")
        ax1.set_title("复本征值（右半平面=不稳定）", color=INK1)
        ax1.legend(loc="best", fontsize=8)

        br = self.branches or []
        if br:
            f = np.array([d["f"] for d in br])
            g = np.array([d["G"] for d in br])
            ax2.semilogy(g, f, "o-", color=COL_C, lw=1.5, ms=5)
            for d in br:
                ax2.annotate("n=%d" % d["n"], (d["G"], d["f"]),
                             textcoords="offset points", xytext=(4, 4),
                             fontsize=7, color=INK2)
            if self.branch is not None:
                ax2.scatter([self.branch["G"]], [self.branch["f"]],
                            s=90, marker="*", c=COL_B, zorder=4)
            ax2.axhline(self.p["f_e"], color=COL_A, ls="--", lw=1,
                        label="f_e")
            ax2.set_xlabel("临界环路增益  G_crit")
            ax2.set_ylabel("分支频率 [Hz]")
            ax2.set_title("相位分支与临界增益", color=INK1)
            ax2.legend(fontsize=8)
        else:
            ax2.text(0.5, 0.5, "无临界分支", transform=ax2.transAxes,
                     ha="center", va="center", color=MUTED)
            ax2.set_axis_off()
        fig.tight_layout()
        self.cans[0].draw_idle()

    def _draw_phase(self):
        fig = self.figs[1]
        ax1, ax2, ax3, ax4 = self._prep(fig, 2, 2, figsize=(10.2, 7.2))
        bm = self.bmap
        if bm is not None and len(bm.get("U", [])):
            U, f, nn = bm["U"], bm["f"], bm["n"]
            sc = ax1.scatter(U, f, c=nn, cmap="tab10", s=22, alpha=0.85,
                             zorder=3)
            uu, idx = np.unique(U, return_index=True)
            ax1.plot(uu, bm["f_e"][idx], "--", color=MUTED, lw=1.1,
                     label="f_e")
            ax1.plot(uu, bm["f_a"][idx], ":", color=COL_B, lw=1.3,
                     label="f_a=1/τ")
            if self.root is not None and self.p is not None:
                ax1.scatter([self.p["U"]], [self.root.imag / TWOPI], s=130,
                            marker="*", c=COL_D, zorder=5,
                            label="当前根")
            ax1.set_xlabel("U∞ [m/s]")
            ax1.set_ylabel("f [Hz]")
            ax1.set_title("相位分支图（颜色=n；星=当前根）", color=INK1)
            ax1.legend(fontsize=8, loc="best")
            cb = fig.colorbar(sc, ax=ax1, pad=0.01)
            cb.set_label("Rossiter n", fontsize=8)
            cb.ax.tick_params(labelsize=7)

            aa = mc.wrap_pi(bm["alpha"])
            ax2.scatter(U, aa, c=nn, cmap="tab10", s=20, alpha=0.85)
            ax2.axhline(0, color=MUTED, lw=0.8)
            if self.pb is not None and self.p is not None:
                ax2.scatter([self.p["U"]],
                            [mc.wrap_pi(self.pb["alpha"])],
                            s=130, marker="*", c=COL_D, zorder=5)
            ax2.set_xlabel("U∞ [m/s]")
            ax2.set_ylabel("α（周期，折到 ±0.5）")
            ax2.set_title("Rossiter α（模型分支）", color=INK1)

            ax3.scatter(U, bm["gamma"], c=nn, cmap="tab10", s=20,
                        alpha=0.85)
            ax3.axhline(0, color=MUTED, lw=0.8)
            if self.pb is not None and self.p is not None:
                ax3.scatter([self.p["U"]], [self.pb["gamma"]], s=130,
                            marker="*", c=COL_D, zorder=5)
            ax3.set_xlabel("U∞ [m/s]")
            ax3.set_ylabel("γ = n/R_d − 1")
            ax3.set_title("失谐 γ", color=INK1)
        else:
            for ax in (ax1, ax2, ax3):
                ax.text(0.5, 0.5, "点『扫描 U』", transform=ax.transAxes,
                        ha="center", va="center", color=MUTED)
                ax.set_axis_off()
        # 相位预算
        pb = self.pb
        if pb is not None:
            names = ["φ_c", "φ_s", "φ_r", "φ_e", "φ_d", "φ_prop"]
            vals = [np.rad2deg(mc.wrap_rad(pb["phi_c"])),
                    np.rad2deg(mc.wrap_rad(pb["phi_s"])),
                    np.rad2deg(mc.wrap_rad(pb["phi_r"])),
                    np.rad2deg(mc.wrap_rad(pb["phi_e"])),
                    np.rad2deg(mc.wrap_rad(pb["phi_d"])),
                    np.rad2deg(mc.wrap_rad(pb["phi_prop"]))]
            cols = [COL_A, COL_B, COL_C, COL_D, "#d4a017", MUTED]
            ax4.bar(names, vals, color=cols)
            ax4.axhline(0, color=INK2, lw=0.8)
            ax4.set_ylabel("deg（折到 ±180°）")
            ax4.set_title("环路相位预算（主根；完整 −ωτ 含整数周期）",
                          color=INK1, fontsize=9)
            ax4.tick_params(axis="x", labelsize=8)
        else:
            ax4.text(0.5, 0.5, "先算线性根", transform=ax4.transAxes,
                     ha="center", va="center", color=MUTED)
            ax4.set_axis_off()
        fig.tight_layout()
        self.cans[1].draw_idle()

    # ================================================================ 扫描
    def compute_sweep(self):
        if self._busy:
            return
        self._busy = True
        try:
            p = self._read_delay()
            u1 = self._num(self.u1_var)
            u2 = self._num(self.u2_var)
            nu = max(3, int(self._num(self.nu_var)))
            Us = np.linspace(u1, u2, nu)
            self._prog(0.05, "扫描 U（相位分支图）…")
            bm = mc.branch_map(p, Us)
            self.bmap = bm
            self.sweep = None
            self.p = p
            self._prog(0.8)
            self._draw_phase()
            if self.root is not None:
                self._draw_stability()
            self._prog(1.0, "扫描完成")
            if len(bm["U"]):
                self._info("分支图：%d 个 U × %d 条分支；f=%.0f–%.0f Hz。"
                           "粗线/星为当前工作点附近分支。" % (
                               len(Us), len(bm["U"]) // max(len(Us), 1),
                               np.min(bm["f"]), np.max(bm["f"])))
            self._say("扫描 U 完成（分支图）")
        except Exception as e:
            messagebox.showwarning("扫描失败", str(e))
            self._say("扫描失败：" + str(e))
        finally:
            self._busy = False
            self._status("就绪")

    # ================================================================ 时域
    def compute_time(self):
        if self._busy:
            return
        self._busy = True
        try:
            p = self._read_delay()
            T = self._num(self.T_var)
            dt = self._num(self.dt_var)
            tgt = self._num(self.ptgt_var)
            sim = mc.delayed_simulate(
                p, T=T, dt=dt, seed=int(self._num(self.seed_var)),
                noise_p=self._num(self.np_var),
                noise_a=self._num(self.na_var),
                sigma_noise=self._num(self.nsig_var),
                target_p=(tgt if tgt > 0 else None),
                calibrate=bool(self.cal_var.get()))
            self.sim = sim
            self.p = p
            self._prog(0.8)
            self._draw_time()
            self._prog(1.0, "时域完成")
            self._info("p_rms=%.1f Pa（目标 %.1f），β_s=%.3e，"
                       "a_rms=%.3e；T=%.2f s, dt=%.1e" % (
                           sim["p_rms"], tgt, sim["beta_s"], sim["a_rms"],
                           T, dt))
            self._say("时域：p_rms=%.1f Pa, β_s=%.3e" % (
                sim["p_rms"], sim["beta_s"]))
        except Exception as e:
            messagebox.showwarning("时域失败", str(e))
            self._say("时域失败：" + str(e))
        finally:
            self._busy = False
            self._status("就绪")

    def _draw_time(self):
        fig = self.figs[2]
        ax1, ax2, ax3 = self._prep(fig, 3, 1, figsize=(10.2, 7.2))
        s = self.sim
        t = s["t"]
        ax1.plot(t, s["p"], color=COL_A, lw=1.0, label="p(t)")
        ax1.plot(t, s["env"], color=COL_B, lw=1.4, label="包络")
        ax1.plot(t, -s["env"], color=COL_B, lw=1.4)
        ax1.set_xlabel("t [s]")
        ax1.set_ylabel("p [Pa]")
        ax1.set_title("口部声压与包络", color=INK1)
        ax1.legend(fontsize=8, loc="best")
        fs = 1.0 / s["dt"]
        f, S = mc.welch(s["p"], fs=fs, nperseg=min(8192, len(t) // 4))
        ax2.semilogy(f, S + 1e-30, color=COL_A, lw=1.0)
        if self.p is not None:
            ax2.axvline(self.p["f_e"], color=MUTED, ls="--", lw=1,
                        label="f_e")
            if self.root is not None:
                ax2.axvline(self.root.imag / TWOPI, color=COL_B, ls=":",
                            lw=1, label="f_model")
        ax2.set_xlim(0, min(fs / 2, 3 * (self.p["f_e"] if self.p else 1000)))
        ax2.set_xlabel("f [Hz]")
        ax2.set_ylabel("PSD [Pa²/Hz]")
        ax2.set_title("声压谱", color=INK1)
        ax2.legend(fontsize=8)
        ax3.plot(t, np.abs(s["a"]), color=COL_C, lw=1.0, label="|a(t)|")
        ax3.plot(t, s["env_a"], color=COL_D, lw=1.0, label="|a| 包络")
        ax3.set_xlabel("t [s]")
        ax3.set_ylabel("|a| [m/s]")
        ax3.set_title("剪切层复幅值", color=INK1)
        ax3.legend(fontsize=8)
        fig.tight_layout()
        self.cans[2].draw_idle()

    # ================================================================ 涡
    def compute_vortex(self):
        if self._busy:
            return
        self._busy = True
        try:
            fe = self._num(self.fe_var)
            Q = self._num(self.Q_var)
            tc = self._num(self.tc_var)
            Uc = self._num(self.uc_var)
            h = self._num(self.h_var) * 1e-3
            w = self._num(self.wv_var) * 1e-3
            tmax = max(2.2 * tc, tc + 0.01)
            t = np.linspace(0, tmax, 2401)
            vr = mc.vortex_radiation(t, tc=tc, f_e=fe, Q=Q, Uc=Uc,
                                     L=self._num(self.L_var) * 1e-3,
                                     h=h, width=w,
                                     edge_deriv=bool(self.deriv_var.get()))
            self.vr = vr
            self._prog(0.8)
            self._draw_vortex()
            self._prog(1.0, "涡相位完成")
            self._info("t_c=%.4f s，t_peak=%.4f s，延迟 Δt=%.4f s（%.2f°）"
                       % (vr["tc"], vr["t_peak"], vr["delay"],
                          np.rad2deg(vr["phase"])))
            self._say("涡—边缘：Δt=%.4f s，相位 %.1f°" % (
                vr["delay"], np.rad2deg(vr["phase"])))
        except Exception as e:
            messagebox.showwarning("涡相位失败", str(e))
            self._say("失败：" + str(e))
        finally:
            self._busy = False
            self._status("就绪")

    def _draw_vortex(self):
        fig = self.figs[3]
        ax1, ax2, ax3 = self._prep(fig, 3, 1, figsize=(10.2, 7.2))
        v = self.vr
        t = v["t"]
        ax1.plot(t * 1e3, v["dist"] * 1e3, color=COL_A, lw=1.5)
        ax1.axvline(v["tc"] * 1e3, color=MUTED, ls="--", lw=1,
                    label="最近距离")
        ax1.set_xlabel("t [ms]")
        ax1.set_ylabel("距离 [mm]")
        ax1.set_title("涡—角点距离", color=INK1)
        ax1.legend(fontsize=8)
        ax2.plot(t * 1e3, v["F"], color=COL_C, lw=1.2, label="F(t)~Γ")
        ax2.plot(t * 1e3, v["S"] / max(np.max(np.abs(v["S"])), 1e-30),
                color=COL_B, lw=1.2, label="dF/dt（归一）")
        ax2.axvline(v["tc"] * 1e3, color=MUTED, ls="--", lw=1)
        ax2.set_xlabel("t [ms]")
        ax2.set_ylabel("归一")
        ax2.set_title("边缘力与导数", color=INK1)
        ax2.legend(fontsize=8)
        ax3.plot(t * 1e3, v["p_far"], color=COL_A, lw=1.5)
        ax3.axvline(v["tc"] * 1e3, color=MUTED, ls="--", lw=1,
                    label="t_c")
        ax3.axvline(v["t_peak"] * 1e3, color=COL_B, ls=":", lw=1.5,
                    label="p_far 峰")
        ax3.set_xlabel("t [ms]")
        ax3.set_ylabel("p_far [a.u.]")
        ax3.set_title("腔体滤波后的辐射压力", color=INK1)
        ax3.legend(fontsize=8)
        fig.tight_layout()
        self.cans[3].draw_idle()

    # ================================================================ 提取
    def load_alpha(self):
        p = filedialog.askopenfilename(
            title="选择 Alpha 导出的 NPZ",
            filetypes=[("NPZ", "*.npz"), ("All", "*.*")])
        if not p:
            return
        try:
            d = mc.load_alpha_npz(p)
            self.alpha_data = d
            if "f0" in d:
                self.f0x_var.set("%.3f" % d["f0"])
            if "Uinf" in d:
                self.Ux_var.set("%.3f" % d["Uinf"])
            if "L" in d:
                self.Lx_var.set("%.1f" % (d["L"] * 1e3))
            if "kappa" in d:
                self.kx_var.set("%.4f" % d["kappa"])
            self._say("已载入 Alpha NPZ：%s" % os.path.basename(p))
            self.compute_extract()
        except Exception as e:
            messagebox.showwarning("读取失败", str(e))

    def compute_extract(self):
        try:
            d = dict(self.alpha_data or {})
            d.setdefault("f0", self._num(self.f0x_var))
            d.setdefault("Uinf", self._num(self.Ux_var))
            d.setdefault("L", self._num(self.Lx_var) * 1e-3)
            d.setdefault("kappa", self._num(self.kx_var))
            d.setdefault("c", self._num(self.c_var))
            ex = mc.extract_from_alpha(
                d, f_e=self._num(self.fex_var), Q=self._num(self.Qx_var),
                W=self._num(self.W_var) * 1e-3,
                mode=int(self._num(self.mode_var)),
                L=self._num(self.Lx_var) * 1e-3,
                U=self._num(self.Ux_var), c=self._num(self.c_var),
                kappa=self._num(self.kx_var))
            self.extract = ex
            self._prog(0.8)
            self._draw_extract()
            self._prog(1.0, "提取完成")
            self._info("f0=%.1f, f_e=%.1f, f_a=%.1f Hz｜R_d=%.3f, n=%d, "
                       "γ=%.3f, α=n−R_d=%.3f｜Alpha α_edge=%.3f, α_eff=%.3f"
                       % (ex["f0"], ex["f_e"], ex["f_a"], ex["Rd"], ex["n"],
                          ex["gamma"], ex["alpha"], ex["alpha_edge"],
                          ex["alpha_eff"]))
            self._say("提取：R_d=%.3f, γ=%.3f, α=%.3f" % (
                ex["Rd"], ex["gamma"], ex["alpha"]))
        except Exception as e:
            messagebox.showwarning("提取失败", str(e))

    def _draw_extract(self):
        fig = self.figs[4]
        ax1, ax2 = self._prep(fig, 1, 2, figsize=(10.2, 7.2))
        ex = self.extract
        if ex is None:
            return
        names = ["α_edge\n(Alpha)", "α_eff\n(Alpha)", "α = n−R_d\n(模型)"]
        vals = [ex["alpha_edge"], ex["alpha_eff"], ex["alpha"]]
        cols = [COL_A, COL_B, COL_C]
        ax1.bar(names, vals, color=cols)
        ax1.axhline(0, color=INK2, lw=0.8)
        ax1.set_ylabel("α")
        ax1.set_title("α 对照", color=INK1)
        ax1.tick_params(axis="x", labelsize=8)

        rows = [
            ("f0 耦合音调", "%.2f Hz" % ex["f0"]),
            ("f_e 未耦合", "%.2f Hz" % ex["f_e"]),
            ("f_a=1/(τ_c+τ_a)", "%.2f Hz" % ex["f_a"]),
            ("τ_c=L/(κU)", "%.4f ms" % (ex["tau_c"] * 1e3)),
            ("τ_a=L/c", "%.4f ms" % (ex["tau_a"] * 1e3)),
            ("R_d=f0/f_a", "%.4f" % ex["Rd"]),
            ("n=round(R_d)", "%d" % ex["n"]),
            ("γ=n/R_d−1", "%.4f" % ex["gamma"]),
            ("α=n−R_d", "%.4f" % ex["alpha"]),
            ("α_edge (Alpha)", "%.4f" % ex["alpha_edge"]),
            ("α_eff (Alpha)", "%.4f" % ex["alpha_eff"]),
            ("φ_rec", "%.2f°" % np.rad2deg(ex["phi_rec"])),
            ("φ_form", "%.2f°" % np.rad2deg(ex["phi_form"])),
            ("κ", "%.4f" % ex["kappa"]),
            ("Q", "%.1f" % ex["Q"]),
        ]
        ax2.set_axis_off()
        ax2.set_title("提取参数", color=INK1)
        for i, (k, v) in enumerate(rows):
            y = 0.96 - i * 0.064
            ax2.text(0.02, y, k, transform=ax2.transAxes, fontsize=9,
                     color=INK2)
            ax2.text(0.62, y, v, transform=ax2.transAxes, fontsize=9,
                     color=INK1, family="Consolas")
        fig.tight_layout()
        self.cans[4].draw_idle()

    def apply_extract(self):
        ex = self.extract
        if ex is None:
            messagebox.showinfo("提示", "先计算提取参数。")
            return
        self.u_var.set("%.3f" % ex["U"])
        self.L_var.set("%.1f" % (ex["L"] * 1e3))
        self.fe_var.set("%.3f" % ex["f_e"])
        self.kappa_var.set("%.4f" % ex["kappa"])
        if ex["Q"] and np.isfinite(ex["Q"]):
            self.Q_var.set("%.1f" % ex["Q"])
        if ex["n"]:
            self.n_var.set(str(ex["n"]))
        self._say("已把提取值填入模型（U/L/f_e/κ/Q/n）。")

    # ================================================================ 文献
    def compute_paper(self):
        if self._busy:
            return
        self._busy = True
        try:
            U = self._num(self.pU_var)
            L = self._num(self.pL_var) * 1e-3
            W = self._num(self.pW_var) * 1e-3
            c = self._num(self.pc_var)
            mode = int(self._num(self.pmode_var))
            al = self._num(self.palpha_var)
            p = mc.paper_params(U, L, W=W, c=c, mode=mode, alpha=al)
            ev, co = mc.paper_eigs(p)
            lc = mc.paper_limit_cycle(p)
            self._prog(0.2)
            # 分岔 B(L)
            Ls = np.linspace(0.20, 0.27, 22)
            B, F = mc.paper_bifurcation(U, Ls, W=W, c=c, mode=mode, alpha=al)
            self._prog(0.55)
            # 稳定性图
            Us = np.linspace(45, 80, 26)
            Lm = np.linspace(0.18, 0.28, 22)
            G, Fm = mc.paper_stability_map(Us, Lm, W=W, c=c, mode=mode,
                                           alpha=al)
            self._prog(0.9)
            self.paper = dict(p=p, ev=ev, co=co, lc=lc, Ls=Ls, B=B, Fb=F,
                              Us=Us, Lm=Lm, G=G, Fm=Fm)
            self._draw_paper()
            self._prog(1.0, "文献图完成")
            g, f, _ = mc.paper_growth(p)
            self._info("文献点 U=%.1f, L=%.0f mm：f=%.1f Hz, growth=%.2f "
                       "1/s；极限环 B=%s Pa" % (
                           U, L * 1e3, f / TWOPI, g,
                           ("%.1f" % lc["B"]) if lc else "无"))
            self._say("文献：f=%.1f Hz, growth=%.2f, B=%s" % (
                f / TWOPI, g, ("%.1f" % lc["B"]) if lc else "无"))
        except Exception as e:
            messagebox.showwarning("文献图失败", str(e))
            self._say("失败：" + str(e))
        finally:
            self._busy = False
            self._status("就绪")

    def _draw_paper(self):
        fig = self.figs[5]
        ax1, ax2, ax3, ax4 = self._prep(fig, 2, 2, figsize=(10.2, 7.2))
        ax4.set_axis_off()
        d = self.paper
        ev = d["ev"]
        ax1.scatter(ev.real, ev.imag / TWOPI, s=30, c=COL_A)
        ax1.axvline(0, color=MUTED, ls="--", lw=1)
        ax1.set_xlabel("Re λ [1/s]")
        ax1.set_ylabel("Im λ/2π [Hz]")
        ax1.set_title("文献双振子本征值", color=INK1)
        ax2.plot(d["Ls"] * 1e3, d["B"], "-o", color=COL_B, ms=3)
        ax2.set_xlabel("L [mm]")
        ax2.set_ylabel("极限环 B [Pa]")
        ax2.set_title("分岔图（U=%.0f m/s）" % self._num(self.pU_var),
                      color=INK1)
        # 稳定性图
        G = d["G"]
        vmax = np.nanmax(np.abs(G))
        im = ax3.contourf(d["Us"], d["Lm"] * 1e3, G,
                          levels=np.linspace(-vmax, vmax, 21),
                          cmap="RdBu_r")
        ax3.contour(d["Us"], d["Lm"] * 1e3, G, levels=[0.0],
                    colors="k", linewidths=1.2)
        fig.colorbar(im, ax=ax3, label="Re λ [1/s]")
        ax3.set_xlabel("U [m/s]")
        ax3.set_ylabel("L [mm]")
        ax3.set_title("稳定性图（黑线 Re λ=0）", color=INK1)
        fig.tight_layout()
        self.cans[5].draw_idle()

    # ================================================================ Liu
    def apply_liu_preset(self):
        """把当前 U 对应的 Liu 逐模态参数填进左栏。"""
        try:
            U = self._num(self.u_var)
            n, fa, Rd, gam, ft = liu_target(U, 585.0, 0.080, 340.3, 0.61)
            if n not in LIU_MODE:
                messagebox.showinfo(
                    "Liu 预设",
                    "当前 U=%.2f m/s 对应 n_p=%d，超出预设表（3–6）。"
                    % (U, n))
                return
            Q, St, ph = LIU_MODE[n]
            # 固定 Liu D=120 mm 构型
            self.c_var.set("340.3")
            self.L_var.set("80")
            self.W_var.set("80")
            self.fe_var.set("585")
            self.kappa_var.set("0.61")
            self.Q_var.set("%.4f" % Q)
            self.St_var.set("%.4f" % St)
            self.phir_var.set("%.3f" % ph)
            self.phie_var.set("%.3f" % ph)
            self.G_var.set("auto")
            self.eps_var.set("0.10")
            self.sig_var.set("-50")
            self.beta_var.set("1e-2")
            self.mode_var.set("1")
            self._info(
                "Liu 预设：U=%.2f, n_p=%d, R_d=%.3f, γ=%.3f｜"
                "Q=%.4f, St_s=%.4f, φ_r=φ_e=%.3f°｜目标 f_np=%.1f Hz"
                % (U, n, Rd, gam, Q, St, ph, ft))
            self._say("已填 Liu n_p=%d 参数（Q=%.3f, St=%.3f, φ=%.2f°）"
                      % (n, Q, St, ph))
        except Exception as e:
            messagebox.showwarning("Liu 预设失败", str(e))

    def compute_liu(self):
        if self._busy:
            return
        self._busy = True
        try:
            # 这一页固定为 Liu D=120 mm 构型；逐模态参数表只对这组值有效
            c, L, W = 340.3, 0.080, 0.080
            fe, kap = 585.0, 0.61
            rho, sig, beta = 1.2, -50.0, 1.0e-2
            Us = np.arange(14.0, 30.01, 0.5)
            target = np.full(Us.size, np.nan)
            model = np.full(Us.size, np.nan)
            gamma = np.full(Us.size, np.nan)
            nsel = np.zeros(Us.size, dtype=int)
            growth = np.full(Us.size, np.nan)
            self._status("Liu f_np 扫描…")
            for k, u in enumerate(Us):
                n, fa, Rd, gam, ft = liu_target(u, fe, L, c, kap)
                nsel[k] = n
                gamma[k] = gam
                target[k] = ft
                if n not in LIU_MODE:
                    continue
                Q, St, ph = LIU_MODE[n]
                p = mc.delayed_params(
                    f_e=fe, Q=Q, U=u, c=c, L=L, W=W, kappa=kap,
                    St_s=St, rho=rho, sigma_s=sig, beta_s=beta,
                    phi_r=np.deg2rad(ph), phi_e=np.deg2rad(ph), mode=1)
                G, _ = mc.auto_gain(p, eps=0.10)
                p["G"] = G
                p["K_r"] = G / p["K_e"] if p["K_e"] else 0.0
                z = mc.delayed_dominant(p, nscan=1200)
                if z is not None:
                    model[k] = z.imag / TWOPI
                    growth[k] = z.real
                self._prog((k + 1.0) / Us.size)
            self.liu = dict(U=Us, target=target, model=model, gamma=gamma,
                            n=nsel, growth=growth, c=c, L=L, W=W,
                            fe=fe, kappa=kap)
            self._draw_liu()
            ok = np.isfinite(model)
            if np.any(ok):
                err = 100.0 * (model[ok] - target[ok]) / target[ok]
                imax = np.argmax(np.abs(err))
                self._info(
                    "Liu f_np：%d/%d 点，max|err|=%.2f%% @ U=%.1f m/s"
                    "｜n_p=%d, f_target=%.1f, f_model=%.1f｜"
                    "f_e=%.0f, L=%.0f mm, κ=%.2f"
                    % (ok.sum(), Us.size, np.nanmax(np.abs(err)),
                       Us[ok][imax], nsel[ok][imax], target[ok][imax],
                       model[ok][imax], fe, L * 1e3, kap))
                self._say("Liu f_np：max|err|=%.2f%%" %
                          np.nanmax(np.abs(err)))
            else:
                self._info("Liu f_np：没有有效根，检查参数。")
            self._prog(1.0, "Liu 复现完成")
        except Exception as e:
            messagebox.showwarning("Liu 计算失败", str(e))
            self._say("失败：" + str(e))
        finally:
            self._busy = False
            self._status("就绪")

    def _draw_liu(self):
        fig = self.figs[6]
        ax1, ax2 = self._prep(fig, 2, 1, figsize=(10.2, 7.2))
        d = self.liu
        U = d["U"]
        ax1.plot(U, d["target"], "k--", lw=1.6,
                 label="Liu f_np (Eq. 14)")
        ax1.plot(U, d["model"], "o-", ms=3.0, lw=1.3, color=COL_A,
                 label="delayed model")
        ax1.set_ylabel("f_np [Hz]")
        ax1.set_title("Liu f_np(U) 复现：D=120 mm, L=80 mm, "
                      "f_e=%.0f Hz, κ=%.2f" % (d["fe"], d["kappa"]),
                      color=INK1)
        ax1.grid(alpha=0.3)
        ax1.legend(loc="best")
        ax2.plot(U, d["gamma"], "s-", ms=3.0, lw=1.2, color=COL_B,
                 label=r"$\gamma_{np}=n_p/R_d-1$")
        ax2.axhline(0.0, color=MUTED, lw=0.8)
        ax2.set_xlabel(r"$U_\infty$ [m/s]")
        ax2.set_ylabel(r"$\gamma_{np}$")
        ax2.grid(alpha=0.3)
        ax2.legend(loc="best")
        fig.tight_layout()
        self.cans[6].draw_idle()

    # ================================================================ 导出
    def save_npz(self):
        if self.root is None and self.sim is None and self.extract is None:
            messagebox.showinfo("提示", "还没有结果。")
            return
        p = filedialog.asksaveasfilename(
            defaultextension=".npz", filetypes=[("NPZ", "*.npz")])
        if not p:
            return
        out = {}
        if self.p is not None:
            out.update({("p_" + k): v for k, v in self.p.items()
                        if isinstance(v, (int, float, bool, np.floating))})
        if self.root is not None:
            out["root_re"] = self.root.real
            out["root_im"] = self.root.imag
        if self.pb is not None:
            out.update({("pb_" + k): v for k, v in self.pb.items()})
        if self.sweep is not None:
            out.update({("sw_" + k): v for k, v in self.sweep.items()})
        if self.sim is not None:
            out.update({("sim_" + k): v for k, v in self.sim.items()})
        if self.extract is not None:
            out.update({("ex_" + k): v for k, v in self.extract.items()})
        np.savez_compressed(p, **out)
        self._say("已保存 %s" % p)

    def save_png(self):
        i = self.nb.index(self.nb.select())
        if i not in self.figs:
            return
        p = filedialog.asksaveasfilename(
            defaultextension=".png", filetypes=[("PNG", "*.png")])
        if not p:
            return
        self.figs[i].savefig(p, dpi=160, facecolor=SURF)
        self._say("已保存 %s" % p)


HELP_TEXT = """深腔流声耦合动力学模型（独立版）
================================================

一、两套模型
------------
A. 文献双振子（Bourquard, Faure-Beaulieu & Noiray, JFM 909 (2021) A19）
   腔体导纳 A(s)=rho c u/p = -γ s/(s²+2αs+ω_a²)
   口部阻抗 Z(s)=p/(rho c u)=n(s²+2ms+ω_l²)/(s²+2ds+ω_r²)
   消去 u 得
     u''+2αu'+ω_a²u = -γ p'
     p''+2βp'+ω_r²p = μu'+σu
   其中 β=(2d+nγ)/2, μ=2n(m-α), σ=n(ω_l²-ω_a²)。
   非线性：d=d1+d2|p|, m=m1+m3p²，得到超临界 Hopf 与极限环。
   这套模型可复现文献的稳定性边界、频率、B≈150 Pa 和噪声间歇。
   本程序的“文献双振子”页在 U=74 m/s, L=250 mm, W=30 mm, c=345 m/s,
   mode=3, α=40 时给出 f≈987.6 Hz, growth≈+27.8 1/s, B≈120 Pa。

B. 两端口 + 延迟（主模型）
   腔体：p''+(ω_e/Q)p'+ω_e²p = S_e(t)
   剪切层：a'=[σ_s+iω_s-β_s|a|²]a + S_r(t)
   唇口感受性：S_r=K_r ω_e p(t-τ_r)/(rho c) e^{iφ_r}
   边缘散射：  S_e=rho c ω_e² K_e a(t-τ_e) e^{iφ_e}
              （勾选“边缘源 ∝ da/dt”时多一个 iω/ω_e，即 +90°）
   τ_e=L/(κU∞)，τ_r=L/c，G=K_eK_r。
   线性化闭环：
     (ω_e²-λ²+iλω_e/Q)(λ-σ_s-iω_s)
       = (G/2)ω_e³(λ/ω_e)^q e^{i(φ_r+φ_e)} e^{-λτ}
   复根 λ=growth+iω 给频率牵引、增长率和锁频窗口。
   相位预算：
     φ_extra=φ_c+φ_s+φ_r+φ_e+qπ/2
     φ_extra-ωτ=2πn
     α=wrap(-φ_extra/2π)=n-R_d (mod 1)
   所以 α 不是经验常数，而是腔体阻抗相位+剪切层相位+端口相位
   在锁定频率上的等效值；γ=n/R_d-1 是同一件事的失谐写法。

二、为什么“最近距离 ≠ 辐射峰”
------------------------------
涡到角点的距离在 t_c 最小；边缘力 F~Γ(t) 或 dΓ/dt，
再经过腔体二阶滤波（相位 φ_Z(ω)）。三者相加：
  t_peak - t_c ≈ (90°(若取导数) + φ_Z)/(2π f)
所以辐射峰可以明显晚于最近距离。本程序第 4 页直接画距离、F、dF/dt、
p_far 与两个时刻标记。

三、参数怎么取
--------------
f_e：未耦合腔体声共振（腔底谱峰/实验/几何 c/(4L_eff)），不要用耦合后的音调。
Q  ：腔体品质因数；高 Q 深腔取 100–300。Q 低时非 f_e 分支可能增长更快。
κ  ：用 Alpha 模块的模态 κ（ω_z/v 的 DMD 或 f0 复幅值）。
σ_s：剪切层线性增长率，负值（线性稳定）；由锁频窗口/增长率标定。
β_s：饱和系数；勾“按目标幅值标定”后由目标 p_rms 反推。
G  ：环路增益；auto 时取 G_crit(1+ε)，ε 控制离阈值多远。
φ_r, φ_e：由 Alpha 的 φ_rec/edge force 相位或实验标定。
τ_e, τ_r：默认 L/(κU∞) 与 L/c；这是 Rossiter 的“对流+声传播”。

四、α 的读法
------------
α_model=n-R_d 是模型锁频后的分数相位；Alpha 的 α_edge 是 q_H 账本。
两者不必相等：前者是整个闭环（含腔体储能/阻抗）的等效相位，
后者只含唇口+对流非均匀项。比较它们就能看出“腔体阻抗贡献了多少 α”。
高 Q、锁频窗口内 α 非零；窗口外应趋于 0。

五、Liu f_np 复现
-----------------
Liu (2023) 的 γ 用声共振 f_e，不是模型锁频 f：
  R_d=f_e/f_a, n_p=round(R_d), γ_np=n_p/R_d-1,
  f_np=f_a[n_p-γ_np]  (Eq. 14)
本页用两端口延迟模型逐模态拟合 f_np(U)：
  n_p=3: Q=7.5704, St=1.8725, φ=6.782°
  n_p=4: Q=10.000, St=2.4314, φ=14.220°
  n_p=5: Q=10.000, St=3.0327, φ=18.308°
  n_p=6: Q=10.000, St=3.5260, φ=58.930°
固定 L=80 mm, W=80 mm, f_e=585 Hz, κ=0.61, c=340.3。
U=14–30 m/s 全段 max|err|≈0.8%，模态切换处两者一起锯齿跳变。
注意：这是逐模态拟合；Q 是有效阻尼（7.6–10），不是纯声学 Q。

六、噪声与间歇
--------------
时域页的加性噪声和 σ_s 乘性噪声对应文献的 ξ 与 χ。
当 |σ_s/σ_noise|~O(1) 且 |σ_s τ_noise|~O(1) 时会出现间歇：
p 的 PDF 有中心峰（间歇安静）或重尾（阵发高幅）。

六、自检
--------
python model_core.py --selftest
python model_gui.py --selftest
"""


def selftest():
    import contextlib
    import io
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        ok = mc.selftest()
    print(buf.getvalue())
    base = os.path.dirname(os.path.abspath(sys.argv[0]))
    try:
        with open(os.path.join(base, "MODEL_selftest.log"), "w",
                  encoding="utf-8") as fh:
            fh.write(buf.getvalue())
    except Exception:
        pass
    return ok


def smoke():
    """无交互跑一遍所有页面，验证冻结 exe 的 Tk/绘图/计算。"""
    import traceback
    base = os.path.dirname(os.path.abspath(sys.argv[0]))
    log = open(os.path.join(base, "MODEL_smoke.log"), "w",
               encoding="utf-8")

    def w(s):
        log.write(str(s) + "\n")
        log.flush()

    app = None
    try:
        w("start")
        app = App()
        w("App created")
        app.withdraw()
        app.update()
        w("withdraw/update")
        app.compute_linear()
        app.update()
        w("linear")
        app.compute_sweep()
        app.update()
        w("sweep")
        app.compute_time()
        app.update()
        w("time")
        app.compute_vortex()
        app.update()
        w("vortex")
        app.compute_extract()
        app.update()
        w("extract")
        app.compute_paper()
        app.update()
        w("paper")
        app.compute_liu()
        app.update()
        w("liu")
        for i in range(7):
            app.figs[i].savefig(
                os.path.join(base, "MODEL_smoke_%d.png" % i),
                dpi=70, facecolor=SURF)
        w("SMOKE OK")
    except Exception:
        w(traceback.format_exc())
    finally:
        try:
            if app is not None:
                app.destroy()
        except Exception:
            pass
        log.close()
    print("SMOKE DONE")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        raise SystemExit(0 if selftest() else 1)
    if args.smoke:
        smoke()
        return
    app = App()
    app.mainloop()


if __name__ == "__main__":
    main()

