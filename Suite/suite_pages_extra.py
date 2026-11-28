# -*- coding: utf-8 -*-
"""Suite 扩展页：切片分析 / 探针 / 壁面压力 / 动力学模型。

只被主进程的 App 继承；计算引擎子进程不会导入本模块，因此这里可以
安全地在方法内部延迟导入 matplotlib 和各独立程序的计算模块。
"""
import glob
import os
import sys
import threading
import time
import traceback

import numpy as np
import tkinter as tk
from tkinter import ttk, filedialog, messagebox, simpledialog

import slice_core as sc

SURF, INK1, INK2, MUTED, GRID = (
    "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9")
C4 = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#8f6bbd", "#d84a79"]
TWOPI = 2.0 * np.pi

SL_AXES = ["Z（x–y）", "Y（x–z）", "X（y–z）"]
SL_AXIS = {"Z（x–y）": 2, "Y（x–z）": 1, "X（y–z）": 0}


def _fnum(s, default=None):
    try:
        v = float(str(s).strip())
        return v if np.isfinite(v) else default
    except Exception:
        return default


def _hann_dft(seq, times, f0):
    """对时间序列做 Hann 窗单频复幅值（峰值）。seq: (N,ny,nx)。"""
    t = np.asarray(times, float)
    if len(t) != len(seq) or len(t) < 2:
        raise ValueError("时序列长度不一致。")
    w = np.hanning(len(t))
    e = np.exp(-2j * np.pi * float(f0) * t)
    A = np.asarray(seq, float)
    acc = np.nansum(A * w[:, None, None] * e[:, None, None], axis=0)
    return 2.0 * acc / max(float(w.sum()), 1e-30)


class ExtraPagesMixin:
    # ================================================================ 初始化
    def _extra_init(self):
        self._sl_mesh = None
        self._sl_mesh_path = ""
        self._sl_key = None
        self._sl_seq = None
        self._sl_stats = None
        self._sl_stats_key = None
        self._sl_modal = None
        self._sl_modal_key = None
        self._sl_howe = None
        self._sl_anim = None
        self._sl_anim_job = 0
        self._sl_play = False
        self._sl_after = None
        self._pr_data = None
        self._pr_key = None
        self._pr_cache = {}
        self._wl_data = None
        self._wl_stat = None
        self._wl_after = None
        self._wl_play = False
        self._wl_sel = -1
        self._md = {}

    # ---------------------------------------------------------------- 小工具
    def _mpl(self):
        import suite_app as sa
        return sa

    def _fig_tab(self, nb, title):
        sa = self._mpl()
        fr = ttk.Frame(nb)
        nb.add(fr, text=title)
        fig = sa.Figure(figsize=(9.6, 7.0), dpi=100, facecolor=sa.SURF)
        can = sa.FigureCanvasTkAgg(fig, master=fr)
        tb = sa.NavigationToolbar2Tk(can, fr, pack_toolbar=False)
        tb.update()
        tb.pack(side="bottom", fill="x")
        can.get_tk_widget().pack(fill="both", expand=True)
        can.draw_idle()
        return fig, can

    def _clean_ax(self, ax):
        sa = self._mpl()
        ax.set_facecolor(sa.SURF)
        ax.grid(color=sa.GRID, lw=0.6, alpha=0.8)
        ax.tick_params(colors=sa.INK2, labelsize=8)
        for sp in ax.spines.values():
            sp.set_color(sa.GRID)

    def _placeholder(self, fig, text):
        sa = self._mpl()
        fig.clf()
        ax = fig.add_subplot(111)
        ax.set_facecolor(sa.SURF)
        ax.text(0.5, 0.5, text, transform=ax.transAxes, ha="center",
                va="center", color=sa.MUTED)
        ax.set_axis_off()

    def _save_fig(self, fig, default, dpi=170):
        p = filedialog.asksaveasfilename(
            defaultextension=".png", initialfile=default,
            filetypes=[("PNG", "*.png")])
        if p:
            fig.savefig(p, dpi=dpi, facecolor=self._mpl().SURF)
            self._say("已保存 %s" % p, clear=False)

    # ================================================================ 切片页
    def _page_slice(self):
        page = ttk.Frame(self.nb)
        self.nb.add(page, text="  ③ 切片分析  ")
        left = self._mpl().ScrollFrame(page, width=440)
        left.pack(side="left", fill="y", padx=(4, 6), pady=4)
        par = left.inner

        f = ttk.LabelFrame(par, text=" 1. 数据 / 截面 ")
        f.pack(fill="x", padx=4, pady=(4, 6))
        self.sl_data_lbl = ttk.Label(
            f, text="使用 ① 页的解文件与网格；同目录全部 .pyfrs。",
            foreground=MUTED, wraplength=400)
        self.sl_data_lbl.pack(anchor="w", padx=6, pady=(5, 2))
        r = ttk.Frame(f)
        r.pack(fill="x", padx=6, pady=2)
        ttk.Label(r, text="方向").pack(side="left")
        self.sl_axis_var = tk.StringVar(value="Z（x–y）")
        ttk.Combobox(r, textvariable=self.sl_axis_var, width=10,
                     state="readonly", values=SL_AXES).pack(side="left", padx=3)
        ttk.Label(r, text="位置").pack(side="left", padx=(8, 0))
        self.sl_pos_var = tk.StringVar(value="30")
        ttk.Entry(r, textvariable=self.sl_pos_var, width=8).pack(
            side="left", padx=2)
        ttk.Label(r, text="mm").pack(side="left")
        r = ttk.Frame(f)
        r.pack(fill="x", padx=6, pady=2)
        ttk.Label(r, text="厚度 ±").pack(side="left")
        self.sl_h_var = tk.StringVar(value="1.0")
        ttk.Entry(r, textvariable=self.sl_h_var, width=7).pack(
            side="left", padx=2)
        ttk.Label(r, text="mm").pack(side="left")
        ttk.Label(r, text="网格").pack(side="left", padx=(8, 0))
        self.sl_nx_var = tk.StringVar(value="300")
        self.sl_ny_var = tk.StringVar(value="300")
        ttk.Entry(r, textvariable=self.sl_nx_var, width=6).pack(
            side="left", padx=2)
        ttk.Label(r, text="×").pack(side="left")
        ttk.Entry(r, textvariable=self.sl_ny_var, width=6).pack(
            side="left", padx=2)
        r = ttk.Frame(f)
        r.pack(fill="x", padx=6, pady=2)
        ttk.Label(r, text="插值").pack(side="left")
        self.sl_interp_var = ttk.Combobox(
            r, width=10, state="readonly",
            values=["3D-IDW", "线性", "最近"])
        self.sl_interp_var.set("3D-IDW")
        self.sl_interp_var.pack(side="left", padx=3)
        self.sl_mask_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(r, text="屏蔽腔外固体", variable=self.sl_mask_var
                        ).pack(side="left", padx=4)
        r = ttk.Frame(f)
        r.pack(fill="x", padx=6, pady=2)
        ttk.Label(r, text="平滑 σ").pack(side="left")
        self.sl_sig_var = tk.StringVar(value="0.4")
        ttk.Entry(r, textvariable=self.sl_sig_var, width=6).pack(
            side="left", padx=2)
        ttk.Label(r, text="mm").pack(side="left")
        ttk.Label(r, text="并行").pack(side="left", padx=(8, 0))
        self.sl_nproc_var = tk.StringVar(value="0")
        ttk.Entry(r, textvariable=self.sl_nproc_var, width=4).pack(
            side="left", padx=2)
        ttk.Label(r, text="0=自动", foreground=MUTED).pack(side="left")
        r = ttk.Frame(f)
        r.pack(fill="x", padx=6, pady=(2, 5))
        ttk.Button(r, text="读取/分析截面", width=14,
                   command=self._sl_load_click).pack(side="left")
        ttk.Button(r, text="聚焦腔体", width=9,
                   command=self._sl_focus).pack(side="left", padx=3)
        ttk.Button(r, text="全区域", width=8,
                   command=self._sl_full).pack(side="left")

        g = ttk.LabelFrame(par, text=" 2. 显示范围 [mm]（留空=自动） ")
        g.pack(fill="x", padx=4, pady=6)
        r = ttk.Frame(g)
        r.pack(fill="x", padx=6, pady=(5, 2))
        ttk.Label(r, text="水平").pack(side="left")
        self.sl_umin_var = tk.StringVar()
        self.sl_umax_var = tk.StringVar()
        ttk.Entry(r, textvariable=self.sl_umin_var, width=8).pack(
            side="left", padx=2)
        ttk.Label(r, text="–").pack(side="left")
        ttk.Entry(r, textvariable=self.sl_umax_var, width=8).pack(
            side="left", padx=2)
        r = ttk.Frame(g)
        r.pack(fill="x", padx=6, pady=(0, 5))
        ttk.Label(r, text="竖直").pack(side="left")
        self.sl_vmin_var = tk.StringVar()
        self.sl_vmax_var = tk.StringVar()
        ttk.Entry(r, textvariable=self.sl_vmin_var, width=8).pack(
            side="left", padx=2)
        ttk.Label(r, text="–").pack(side="left")
        ttk.Entry(r, textvariable=self.sl_vmax_var, width=8).pack(
            side="left", padx=2)

        d = ttk.LabelFrame(par, text=" 3. 场显示 ")
        d.pack(fill="x", padx=4, pady=6)
        r = ttk.Frame(d)
        r.pack(fill="x", padx=6, pady=(5, 2))
        ttk.Label(r, text="变量").pack(side="left")
        self.sl_var_var = tk.StringVar(value=sc.FIELD_LABEL["p_pinf"])
        ttk.Combobox(r, textvariable=self.sl_var_var, width=18,
                     state="readonly",
                     values=[lab for _, lab, _ in sc.FIELDS]).pack(
            side="left", padx=2)
        ttk.Label(r, text="模式").pack(side="left", padx=(6, 0))
        self.sl_mode_var = tk.StringVar(value="瞬时")
        ttk.Combobox(r, textvariable=self.sl_mode_var, width=7,
                     state="readonly",
                     values=["瞬时", "时均", "TKE"]).pack(
            side="left", padx=2)
        r = ttk.Frame(d)
        r.pack(fill="x", padx=6, pady=2)
        self.sl_snap_var = tk.IntVar(value=0)
        self.sl_snap_scale = ttk.Scale(
            r, from_=0, to=0, variable=self.sl_snap_var,
            command=lambda v: self._sl_draw_field())
        self.sl_snap_scale.pack(side="left", fill="x", expand=True, padx=2)
        self.sl_snap_lbl = ttk.Label(r, text="0", width=7)
        self.sl_snap_lbl.pack(side="left")
        r = ttk.Frame(d)
        r.pack(fill="x", padx=6, pady=2)
        ttk.Label(r, text="色图").pack(side="left")
        self.sl_cmap_var = tk.StringVar(value="蓝-白-橙（双极）")
        ttk.Combobox(r, textvariable=self.sl_cmap_var, width=15,
                     state="readonly",
                     values=["蓝-白-橙（双极）", "蓝-橙（两级）",
                             "viridis", "magma", "cividis", "Blues",
                             "RdBu_r", "coolwarm"]).pack(
            side="left", padx=2)
        self.sl_equal_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(r, text="等比例", variable=self.sl_equal_var
                        ).pack(side="left", padx=3)
        r = ttk.Frame(d)
        r.pack(fill="x", padx=6, pady=(2, 5))
        ttk.Label(r, text="色标").pack(side="left")
        self.sl_cmin_var = tk.StringVar()
        self.sl_cmax_var = tk.StringVar()
        ttk.Entry(r, textvariable=self.sl_cmin_var, width=8).pack(
            side="left", padx=2)
        ttk.Label(r, text="–").pack(side="left")
        ttk.Entry(r, textvariable=self.sl_cmax_var, width=8).pack(
            side="left", padx=2)
        ttk.Button(r, text="自动", width=5,
                   command=self._sl_auto_clim).pack(side="left", padx=3)
        ttk.Button(r, text="显示", width=7,
                   command=self._sl_draw_field).pack(side="left", padx=2)

        m = ttk.LabelFrame(par, text=" 4. 模态分解 ")
        m.pack(fill="x", padx=4, pady=6)
        r = ttk.Frame(m)
        r.pack(fill="x", padx=6, pady=(5, 2))
        ttk.Label(r, text="方法").pack(side="left")
        self.sl_meth_var = tk.StringVar(value="POD")
        ttk.Combobox(r, textvariable=self.sl_meth_var, width=7,
                     state="readonly",
                     values=["POD", "SPOD", "DMD"]).pack(
            side="left", padx=2)
        ttk.Label(r, text="阶/秩").pack(side="left", padx=(6, 0))
        self.sl_nm_var = tk.StringVar(value="10")
        ttk.Entry(r, textvariable=self.sl_nm_var, width=5).pack(
            side="left", padx=2)
        self.sl_demean_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(r, text="去均值", variable=self.sl_demean_var
                        ).pack(side="left", padx=3)
        r = ttk.Frame(m)
        r.pack(fill="x", padx=6, pady=2)
        ttk.Label(r, text="SPOD 块长").pack(side="left")
        self.sl_nfft_var = tk.StringVar(value="0")
        ttk.Entry(r, textvariable=self.sl_nfft_var, width=5).pack(
            side="left", padx=2)
        ttk.Label(r, text="重叠%").pack(side="left", padx=(4, 0))
        self.sl_ov_var = tk.StringVar(value="50")
        ttk.Entry(r, textvariable=self.sl_ov_var, width=4).pack(
            side="left", padx=2)
        ttk.Button(m, text="计算模态", width=11,
                   command=self._sl_modal_compute).pack(anchor="w",
                                                        padx=6, pady=2)
        r = ttk.Frame(m)
        r.pack(fill="x", padx=6, pady=2)
        ttk.Label(r, text="模态/阶").pack(side="left")
        self.sl_sel_var = tk.IntVar(value=0)
        self.sl_sel_scale = ttk.Scale(
            r, from_=0, to=0, variable=self.sl_sel_var,
            command=lambda v: self._sl_modal_sel())
        self.sl_sel_scale.pack(side="left", fill="x", expand=True, padx=2)
        self.sl_sel_lbl = ttk.Label(r, text="0", width=6)
        self.sl_sel_lbl.pack(side="left")
        r = ttk.Frame(m)
        r.pack(fill="x", padx=6, pady=2)
        ttk.Label(r, text="SPOD 频率").pack(side="left")
        self.sl_freq_var = tk.StringVar()
        self.sl_freq_cb = ttk.Combobox(
            r, textvariable=self.sl_freq_var, width=10, state="readonly")
        self.sl_freq_cb.pack(side="left", padx=2)
        self.sl_freq_cb.bind("<<ComboboxSelected>>",
                             lambda e: self._sl_freq_sel())
        r = ttk.Frame(m)
        r.pack(fill="x", padx=6, pady=2)
        ttk.Label(r, text="分量").pack(side="left")
        self.sl_comp_var = tk.StringVar(value="实部")
        ttk.Combobox(r, textvariable=self.sl_comp_var, width=7,
                     state="readonly",
                     values=["实部", "虚部", "幅值", "相位"]).pack(
            side="left", padx=2)
        ttk.Button(r, text="显示模态", width=10,
                   command=self._sl_draw_modal).pack(side="left", padx=2)
        ttk.Button(r, text="导出模态 CSV", width=12,
                   command=self._sl_export_modal_csv).pack(
            side="left", padx=2)
        self.sl_modal_lbl = ttk.Label(m, text="", foreground=MUTED,
                                      wraplength=400)
        self.sl_modal_lbl.pack(anchor="w", padx=6, pady=(0, 5))

        a = ttk.LabelFrame(par, text=" 5. 动画 / 重构 ")
        a.pack(fill="x", padx=4, pady=6)
        r = ttk.Frame(a)
        r.pack(fill="x", padx=6, pady=(5, 2))
        ttk.Label(r, text="来源").pack(side="left")
        self.sl_anim_src = tk.StringVar(value="瞬时序列")
        ttk.Combobox(r, textvariable=self.sl_anim_src, width=12,
                     state="readonly",
                     values=["瞬时序列", "POD 重构", "DMD 重构",
                             "SPOD 重构"]).pack(side="left", padx=2)
        ttk.Label(r, text="帧数").pack(side="left", padx=(6, 0))
        self.sl_frames_var = tk.StringVar(value="24")
        ttk.Entry(r, textvariable=self.sl_frames_var, width=5).pack(
            side="left", padx=2)
        r = ttk.Frame(a)
        r.pack(fill="x", padx=6, pady=2)
        ttk.Label(r, text="使用模态/频率（可多选）").pack(anchor="w")
        self.sl_use_list = tk.Listbox(
            r, selectmode="extended", height=5, exportselection=False,
            font=("Consolas", 8), background=SURF, foreground=INK2,
            relief="flat", highlightthickness=1)
        self.sl_use_list.pack(fill="x", pady=2)
        r = ttk.Frame(a)
        r.pack(fill="x", padx=6, pady=2)
        ttk.Label(r, text="每频取前 N 阶").pack(side="left")
        self.sl_rank_var = tk.StringVar(value="1")
        ttk.Entry(r, textvariable=self.sl_rank_var, width=4).pack(
            side="left", padx=2)
        ttk.Label(r, text="±邻带").pack(side="left", padx=(4, 0))
        self.sl_band_var = tk.StringVar(value="1")
        ttk.Entry(r, textvariable=self.sl_band_var, width=4).pack(
            side="left", padx=2)
        self.sl_addmean_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(r, text="叠加时均", variable=self.sl_addmean_var
                        ).pack(side="left", padx=3)
        r = ttk.Frame(a)
        r.pack(fill="x", padx=6, pady=2)
        ttk.Button(r, text="构建动画", width=9,
                   command=self._sl_anim_build).pack(side="left")
        self.sl_play_btn = ttk.Button(r, text="播放", width=6,
                                      command=self._sl_anim_play)
        self.sl_play_btn.pack(side="left", padx=3)
        ttk.Button(r, text="上一帧", width=7,
                   command=lambda: self._sl_anim_step(-1)).pack(side="left")
        ttk.Button(r, text="下一帧", width=7,
                   command=lambda: self._sl_anim_step(1)).pack(
            side="left", padx=2)
        self.sl_loop_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(a, text="循环", variable=self.sl_loop_var).pack(
            anchor="w", padx=6)
        r = ttk.Frame(a)
        r.pack(fill="x", padx=6, pady=2)
        ttk.Label(r, text="fps").pack(side="left")
        self.sl_fps_var = tk.StringVar(value="8")
        ttk.Entry(r, textvariable=self.sl_fps_var, width=4).pack(
            side="left", padx=2)
        ttk.Button(r, text="导出 GIF", width=9,
                   command=self._sl_anim_gif).pack(side="left", padx=4)
        self.sl_anim_scale = ttk.Scale(
            a, from_=0, to=0, command=lambda v: self._sl_anim_show(
                int(float(v))))
        self.sl_anim_scale.pack(fill="x", padx=6, pady=(2, 6))
        self.sl_anim_lbl = ttk.Label(a, text="", foreground=MUTED)
        self.sl_anim_lbl.pack(anchor="w", padx=6, pady=(0, 5))

        h = ttk.LabelFrame(par, text=" 6. Howe 声功率（面内） ")
        h.pack(fill="x", padx=4, pady=6)
        r = ttk.Frame(h)
        r.pack(fill="x", padx=6, pady=(5, 2))
        ttk.Label(r, text="f0").pack(side="left")
        self.sl_hf0_var = tk.StringVar()
        ttk.Entry(r, textvariable=self.sl_hf0_var, width=8).pack(
            side="left", padx=2)
        ttk.Button(r, text="用 ① 页 f0", width=10,
                   command=lambda: self.sl_hf0_var.set(
                       self.f0_var.get())).pack(side="left", padx=2)
        ttk.Label(r, text="ρ0").pack(side="left", padx=(4, 0))
        self.sl_hrho_var = tk.StringVar(value="1.225")
        ttk.Entry(r, textvariable=self.sl_hrho_var, width=6).pack(
            side="left", padx=2)
        r = ttk.Frame(h)
        r.pack(fill="x", padx=6, pady=2)
        ttk.Label(r, text="声压源").pack(side="left")
        self.sl_hsrc_var = tk.StringVar(value="总压 f0")
        ttk.Combobox(r, textvariable=self.sl_hsrc_var, width=14,
                     state="readonly",
                     values=["总压 f0", "SPOD p 模态"]).pack(
            side="left", padx=2)
        ttk.Label(r, text="展向").pack(side="left", padx=(4, 0))
        self.sl_hspan_var = tk.StringVar(value="60")
        ttk.Entry(r, textvariable=self.sl_hspan_var, width=5).pack(
            side="left", padx=2)
        ttk.Label(r, text="mm").pack(side="left")
        r = ttk.Frame(h)
        r.pack(fill="x", padx=6, pady=2)
        ttk.Button(r, text="计算 Howe", width=11,
                   command=self._sl_howe_compute).pack(side="left")
        ttk.Label(r, text="显示").pack(side="left", padx=(6, 0))
        self.sl_hvar_var = tk.StringVar(value="PH")
        self.sl_hvar_cb = ttk.Combobox(
            r, textvariable=self.sl_hvar_var, width=7, state="readonly",
            values=["PH", "P11", "P12", "P21", "P22", "P1", "P2", "om0"])
        self.sl_hvar_cb.pack(side="left", padx=2)
        self.sl_hvar_cb.bind("<<ComboboxSelected>>",
                             lambda e: self._sl_draw_howe())
        ttk.Button(r, text="导出 CSV", width=9,
                   command=self._sl_export_howe_csv).pack(
            side="left", padx=3)
        self.sl_howe_lbl = ttk.Label(h, text="", foreground=MUTED,
                                     wraplength=400, justify="left")
        self.sl_howe_lbl.pack(anchor="w", padx=6, pady=(0, 5))

        e = ttk.LabelFrame(par, text=" 7. 导出 ")
        e.pack(fill="x", padx=4, pady=6)
        r = ttk.Frame(e)
        r.pack(fill="x", padx=6, pady=(5, 2))
        ttk.Button(r, text="当前图 PNG", width=11,
                   command=self._sl_export_png).pack(side="left")
        ttk.Button(r, text="当前场 CSV", width=11,
                   command=self._sl_export_csv).pack(side="left", padx=3)
        ttk.Button(r, text="原始点 VTU", width=11,
                   command=self._sl_export_vtu).pack(side="left")
        r = ttk.Frame(e)
        r.pack(fill="x", padx=6, pady=(2, 5))
        ttk.Button(r, text="批量导出本目录", width=14,
                   command=self._sl_batch_export).pack(side="left")
        ttk.Button(r, text="模态谱 CSV", width=11,
                   command=self._sl_export_spec_csv).pack(
            side="left", padx=3)

        right = ttk.Frame(page)
        right.pack(side="left", fill="both", expand=True, pady=4)
        self.sl_nb = ttk.Notebook(right)
        self.sl_nb.pack(fill="both", expand=True)
        self.sl_fig_field, self.sl_can_field = self._fig_tab(
            self.sl_nb, "  瞬时场  ")
        self.sl_fig_stat, self.sl_can_stat = self._fig_tab(
            self.sl_nb, "  统计量  ")
        self.sl_fig_modal, self.sl_can_modal = self._fig_tab(
            self.sl_nb, "  模态分解  ")
        self.sl_fig_anim, self.sl_can_anim = self._fig_tab(
            self.sl_nb, "  动画·重构  ")
        self.sl_fig_howe, self.sl_can_howe = self._fig_tab(
            self.sl_nb, "  Howe 声功率  ")
        for fig, txt in ((self.sl_fig_field, "读取截面后显示流场"),
                         (self.sl_fig_stat, "计算时均 / TKE"),
                         (self.sl_fig_modal, "计算 POD/SPOD/DMD"),
                         (self.sl_fig_anim, "构建瞬时或模态重构动画"),
                         (self.sl_fig_howe, "计算 Howe 四项")):
            self._placeholder(fig, txt)
        self._sl_sync_axis()

    # ---------------------------------------------------------------- 参数
    def _sl_axis(self):
        return SL_AXIS.get(self.sl_axis_var.get(), 2)

    def _sl_params(self):
        axis = self._sl_axis()
        pos = _fnum(self.sl_pos_var.get(), None)
        h = _fnum(self.sl_h_var.get(), None)
        if pos is None or h is None or h <= 0:
            raise ValueError("截面位置/厚度不合法。")
        nx = int(np.clip(_fnum(self.sl_nx_var.get(), 300), 32, 1200))
        ny = int(np.clip(_fnum(self.sl_ny_var.get(), 300), 32, 1200))
        vals = [_fnum(v.get(), None) for v in
                (self.sl_umin_var, self.sl_umax_var,
                 self.sl_vmin_var, self.sl_vmax_var)]
        if all(v is None for v in vals):
            bounds = None
        else:
            umin = vals[0] if vals[0] is not None else -np.inf
            umax = vals[1] if vals[1] is not None else np.inf
            vmin = vals[2] if vals[2] is not None else -np.inf
            vmax = vals[3] if vals[3] is not None else np.inf
            bounds = (umin * 1e-3, umax * 1e-3, vmin * 1e-3, vmax * 1e-3)
        method = {"3D-IDW": "idw", "线性": "linear",
                  "最近": "nearest"}.get(self.sl_interp_var.get(), "idw")
        return dict(axis=axis, pos=pos * 1e-3, h=h * 1e-3,
                    nx=nx, ny=ny, bounds=bounds, method=method,
                    mask=bool(self.sl_mask_var.get()),
                    sigma=_fnum(self.sl_sig_var.get(), 0.0),
                    nproc=int(max(0, _fnum(self.sl_nproc_var.get(), 0))),
                    mesh_path=self.mesh_var.get().strip(),
                    files=list(self.files))

    def _sl_key_of(self, p, what=""):
        return (os.path.abspath(self.mesh_var.get()), p["axis"], p["pos"],
                p["h"], p["nx"], p["ny"], p["bounds"], p["method"],
                p["mask"], tuple(self.files), what)

    def _sl_focus(self):
        b = sc.CAV
        m = sc.MARGIN
        ax = self._sl_axis()
        if ax == 2:
            rng = (b[0] - m, b[1] + m, b[2] - m, b[3] + m)
        elif ax == 1:
            rng = (b[0] - m, b[1] + m, b[4] - m, b[5] + m)
        else:
            rng = (b[2] - m, b[3] + m, b[4] - m, b[5] + m)
        for v, x in zip((self.sl_umin_var, self.sl_umax_var,
                         self.sl_vmin_var, self.sl_vmax_var), rng):
            v.set("%.2f" % (x * 1e3))

    def _sl_full(self):
        for v in (self.sl_umin_var, self.sl_umax_var,
                  self.sl_vmin_var, self.sl_vmax_var):
            v.set("")

    def _sl_sync_axis(self):
        ax = self._sl_axis()
        if ax == 2:
            self.sl_pos_var.set("30")
        elif ax == 1:
            self.sl_pos_var.set("30")
        else:
            self.sl_pos_var.set("40")

    # ---------------------------------------------------------------- 读取
    def _sl_mesh_obj(self):
        path = self.mesh_var.get().strip()
        if not path or not os.path.isfile(path):
            raise ValueError("先读取网格（.pyfrm）。")
        if self._sl_mesh is None or self._sl_mesh_path != path:
            self._sl_mesh = sc.PyFRMesh(path)
            self._sl_mesh_path = path
        return self._sl_mesh

    def _sl_jobs(self, p, var="p_pinf", what="field", grad=True):
        files = p.get("files") or self.files
        return [dict(path=fn, axis=p["axis"], pos=p["pos"], h=p["h"],
                     bounds=p["bounds"], nx=p["nx"], ny=p["ny"],
                     method=p["method"], mask=p["mask"], grad=bool(grad),
                     var=var, what=what,
                     mesh_path=p.get("mesh_path", ""),
                     nproc=p.get("nproc", 0)) for fn in files]

    def _sl_run_jobs(self, jobs, tag):
        if not jobs:
            raise ValueError("同目录没有 .pyfrs。")
        mesh_path = jobs[0].get("mesh_path", "")
        nproc = int(jobs[0].get("nproc", 0) or 0)
        if nproc <= 0:
            nproc = max(1, min(16, (os.cpu_count() or 4)))
        nproc = min(nproc, len(jobs))
        out = [None] * len(jobs)
        if getattr(sys, "frozen", False):
            # onefile 冻结版的 spawn 进程池在部分机器上无法启动；
            # 切片改用串行（结果逐位相同，只是慢一些）。
            mesh = sc.PyFRMesh(mesh_path)
            for k, j in enumerate(jobs):
                try:
                    out[k] = sc._slice_job(j, mesh=mesh)
                except Exception:
                    out[k] = dict(ok=False,
                                  error=traceback.format_exc(limit=2))
                self._prog(0.02 + 0.9 * (k + 1) / len(jobs),
                           "%s %d/%d" % (tag, k + 1, len(jobs)))
            return out
        threads = max(1, (os.cpu_count() or 4) // max(nproc, 1))
        pool = sc.get_pool(mesh_path, nproc, threads)
        futs = [pool.submit(sc._slice_job, j) for j in jobs]
        for k, fu in enumerate(futs):
            try:
                out[k] = fu.result()
            except Exception:
                out[k] = dict(ok=False, error=traceback.format_exc(limit=2))
            self._prog(0.02 + 0.9 * (k + 1) / len(jobs),
                       "%s %d/%d" % (tag, k + 1, len(jobs)))
        return out

    def _sl_load_field(self, p, var, tag="读取截面"):
        jobs = self._sl_jobs(p, var, "field", True)
        res = self._sl_run_jobs(jobs, tag)
        good = []
        for j, r in zip(jobs, res):
            if not r or not r.get("ok"):
                self._say("  跳过 %s" % os.path.basename(j["path"]),
                          clear=False)
                continue
            good.append(r)
        if len(good) < 2:
            raise ValueError("有效截面不足 2 个。")
        good.sort(key=lambda r: r["t"])
        return good

    def _sl_load_tke(self, p, tag="读取统计场"):
        jobs = self._sl_jobs(p, "u", "tke", True)
        res = self._sl_run_jobs(jobs, tag)
        good = []
        for j, r in zip(jobs, res):
            if not r or not r.get("ok"):
                continue
            good.append(r)
        if len(good) < 2:
            raise ValueError("有效截面不足 2 个。")
        good.sort(key=lambda r: r["t"])
        return good

    def _sl_load_howe(self, p, tag="读取 Howe 场"):
        jobs = self._sl_jobs(p, "u", "howe", True)
        res = self._sl_run_jobs(jobs, tag)
        good = []
        for j, r in zip(jobs, res):
            if not r or not r.get("ok"):
                continue
            good.append(r)
        if len(good) < 4:
            raise ValueError("Howe 至少需要 4 个截面。")
        good.sort(key=lambda r: r["t"])
        return good

    def _sl_load_click(self):
        if self._busy:
            return
        try:
            p = self._sl_params()
            self._sl_mesh_obj()
        except Exception as e:
            messagebox.showwarning("参数", str(e))
            return
        var = self._sl_var_key()
        self._sl_load_async(p, var,
                            lambda good: self._sl_data_done(good, p, var),
                            "读取切片")

    def _sl_load_async(self, p, var, on_done, tag):
        def fn():
            return self._sl_load_field(p, var, tag)
        self._run_async(fn, on_done,
                        lambda tb: self._show_error(tag + "失败", tb), tag)

    def _sl_data_done(self, good, p, var):
        self._sl_key = self._sl_key_of(p, var)
        self._sl_seq = dict(good=good, var=var, p=p,
                            times=np.array([r["t"] for r in good], float),
                            gu=np.asarray(good[0]["gu"], float),
                            gv=np.asarray(good[0]["gv"], float),
                            frames=[np.asarray(r["Z"], float) for r in good])
        self._sl_stats = None
        self._sl_stats_key = None
        self._sl_modal = None
        self._sl_howe = None
        n = len(good)
        self.sl_snap_scale.configure(to=max(0, n - 1))
        self.sl_snap_var.set(0)
        self.sl_snap_lbl.configure(text="1/%d" % n)
        self.sl_data_lbl.configure(
            text="%s：%d 个截面，%d×%d；%s=%.1f mm"
            % (sc.AXIS_NAME[p["axis"]].upper(), n, p["nx"], p["ny"],
               sc.AXIS_NAME[p["axis"]], p["pos"] * 1e3))
        self._say("切片读取完成：%s，%d 个快照，%d×%d"
                  % (sc.AXIS_NAME[p["axis"]].upper(), n, p["nx"], p["ny"]),
                  clear=False)
        self._sl_draw_field()

    def _sl_var_key(self):
        lab = self.sl_var_var.get()
        for k, v, _ in sc.FIELDS:
            if v == lab:
                return k
        return "p_pinf"

    def _sl_ensure_seq(self):
        p = self._sl_params()
        var = self._sl_var_key()
        if (self._sl_seq is not None and self._sl_key ==
                self._sl_key_of(p, var)):
            return self._sl_seq, p, var
        good = self._sl_load_field(p, var, "读取场序列")
        self._sl_key = self._sl_key_of(p, var)
        self._sl_seq = dict(good=good, var=var, p=p,
                            times=np.array([r["t"] for r in good], float),
                            gu=np.asarray(good[0]["gu"], float),
                            gv=np.asarray(good[0]["gv"], float),
                            frames=[np.asarray(r["Z"], float) for r in good])
        return self._sl_seq, p, var

    # ---------------------------------------------------------------- 统计
    def _sl_stats_async(self):
        if self._busy:
            return
        try:
            p = self._sl_params()
        except Exception as e:
            messagebox.showwarning("参数", str(e))
            return
        key = self._sl_key_of(p, "tke")

        def fn():
            return self._sl_load_tke(p)
        self._run_async(
            fn, lambda good: self._sl_stats_done(good, p, key),
            lambda tb: self._show_error("统计失败", tb), "统计")

    def _sl_stats_done(self, good, p, key):
        u = np.array([np.asarray(r["Z"]["u"], float) for r in good])
        v = np.array([np.asarray(r["Z"]["v"], float) for r in good])
        w = np.array([np.asarray(r["Z"]["w"], float) for r in good])
        pr = np.array([np.asarray(r["Z"]["p"], float) for r in good])
        um, vm, wm, pm = u.mean(0), v.mean(0), w.mean(0), pr.mean(0)
        up, vp, wp, pp = u - um, v - vm, w - wm, pr - pm
        st = dict(u_mean=um, v_mean=vm, w_mean=wm, p_mean=pm,
                  u_rms=np.sqrt((up ** 2).mean(0)),
                  v_rms=np.sqrt((vp ** 2).mean(0)),
                  w_rms=np.sqrt((wp ** 2).mean(0)),
                  p_rms=np.sqrt((pp ** 2).mean(0)),
                  tke=0.5 * ((up ** 2).mean(0) + (vp ** 2).mean(0) +
                             (wp ** 2).mean(0)))
        self._sl_stats = dict(p=p, key=key, st=st,
                              gu=np.asarray(good[0]["gu"], float),
                              gv=np.asarray(good[0]["gv"], float))
        self._sl_stats_key = key
        self._say("时均/TKE 完成（N=%d）" % len(good), clear=False)
        self._sl_draw_stat()

    # ---------------------------------------------------------------- 绘图
    def _sl_cmap(self):
        import matplotlib
        name = self.sl_cmap_var.get()
        if name == "蓝-白-橙（双极）":
            from matplotlib.colors import LinearSegmentedColormap
            return LinearSegmentedColormap.from_list(
                "bwo_sl", ["#2a78d6", SURF, "#eb6834"], N=256)
        if name == "蓝-橙（两级）":
            from matplotlib.colors import LinearSegmentedColormap
            return LinearSegmentedColormap.from_list(
                "bo_sl", ["#2a78d6", "#eb6834"], N=256)
        return matplotlib.colormaps.get_cmap(name)

    def _sl_clim(self, a, signed=False):
        c0 = _fnum(self.sl_cmin_var.get(), None)
        c1 = _fnum(self.sl_cmax_var.get(), None)
        if c0 is not None and c1 is not None and c1 > c0:
            return c0, c1
        x = a[np.isfinite(a)]
        if x.size == 0:
            return (-1, 1) if signed else (0, 1)
        if signed:
            hi = float(np.percentile(np.abs(x), 99.5))
            hi = hi if hi > 0 else 1.0
            return -hi, hi
        lo = float(np.percentile(x, 0.5))
        hi = float(np.percentile(x, 99.5))
        if hi <= lo:
            hi = lo + 1.0
        return lo, hi

    def _sl_current_array(self):
        mode = self.sl_mode_var.get()
        var = self._sl_var_key()
        if mode == "瞬时":
            if self._sl_seq is None:
                return None, "", ""
            k = int(np.clip(self.sl_snap_var.get(), 0,
                            len(self._sl_seq["frames"]) - 1))
            a = np.array(self._sl_seq["frames"][k], float)
            lab = sc.FIELD_LABEL.get(self._sl_seq["var"],
                                     self._sl_seq["var"])
            meta = "t=%.5f s，快照 %d/%d" % (
                self._sl_seq["times"][k], k + 1,
                len(self._sl_seq["frames"]))
        else:
            if self._sl_stats is None:
                return None, "", ""
            a = np.asarray(self._sl_stats["st"].get(var,
                           np.full_like(self._sl_stats["gu"][None, :],
                                        np.nan)), float)
            lab = sc.FIELD_LABEL.get(var, var)
            meta = ("时均" if mode == "时均" else "TKE") + \
                "（N=%d）" % len(self._sl_stats["st"]["u_mean"])
        sig = _fnum(self.sl_sig_var.get(), 0.0)
        if sig and sig > 0:
            a = sc.smooth_2d(a, self._sl_gu(), self._sl_gv(), sig)
        return a, lab, meta

    def _sl_gu(self):
        if self._sl_seq is not None:
            return self._sl_seq["gu"]
        if self._sl_stats is not None:
            return self._sl_stats["gu"]
        return np.array([0.0, 1.0])

    def _sl_gv(self):
        if self._sl_seq is not None:
            return self._sl_seq["gv"]
        if self._sl_stats is not None:
            return self._sl_stats["gv"]
        return np.array([0.0, 1.0])

    def _sl_auto_clim(self):
        self.sl_cmin_var.set("")
        self.sl_cmax_var.set("")
        self._sl_draw_field()

    def _sl_draw_field(self):
        mode = self.sl_mode_var.get()
        if mode in ("时均", "TKE") and self._sl_stats is None:
            self._sl_stats_async()
            return
        a, lab, meta = self._sl_current_array()
        if a is None:
            self._placeholder(self.sl_fig_field,
                              "先读取截面，或切到已有统计的变量")
            self.sl_can_field.draw_idle()
            return
        signed = self._sl_var_key() not in ("tke", "u_rms", "v_rms",
                                            "w_rms", "p_rms", "umag",
                                            "T", "Mach", "omega_mag",
                                            "strain_mag", "rho")
        vmin, vmax = self._sl_clim(a, signed)
        gu = self._sl_gu() * 1e3
        gv = self._sl_gv() * 1e3
        fig = self.sl_fig_field
        fig.clf()
        ax = fig.add_axes([0.09, 0.10, 0.75, 0.82])
        self._clean_ax(ax)
        im = ax.imshow(np.ma.masked_invalid(a), origin="lower",
                       aspect=("equal" if self.sl_equal_var.get() else "auto"),
                       extent=[gu[0], gu[-1], gv[0], gv[-1]],
                       cmap=self._sl_cmap(), vmin=vmin, vmax=vmax,
                       interpolation="nearest")
        cax = fig.add_axes([0.855, 0.15, 0.022, 0.70])
        cb = fig.colorbar(im, cax=cax)
        cb.ax.tick_params(labelsize=8)
        ax.set_xlabel("%s [mm]" % sc.AXIS_NAME[
            sc.AXIS_INFO[self._sl_axis()][1]])
        ax.set_ylabel("%s [mm]" % sc.AXIS_NAME[
            sc.AXIS_INFO[self._sl_axis()][2]])
        ax.set_title("%s   %s" % (lab, meta), fontsize=9)
        self.sl_can_field.draw_idle()
        n = len(self._sl_seq["frames"]) if self._sl_seq else 0
        if n:
            self.sl_snap_lbl.configure(
                text="%d/%d" % (self.sl_snap_var.get() + 1, n))

    def _sl_draw_stat(self):
        if self._sl_stats is None:
            self._placeholder(self.sl_fig_stat, "点『显示』时若模式为时均/TKE，会先计算统计")
            self.sl_can_stat.draw_idle()
            return
        st = self._sl_stats["st"]
        gu = self._sl_stats["gu"] * 1e3
        gv = self._sl_stats["gv"] * 1e3
        fig = self.sl_fig_stat
        fig.clf()
        names = [("u_mean", "u_mean"), ("v_mean", "v_mean"),
                 ("w_mean", "w_mean"), ("u_rms", "u_rms"),
                 ("v_rms", "v_rms"), ("w_rms", "w_rms"),
                 ("p_rms", "p_rms"), ("tke", "TKE")]
        for i, (k, lab) in enumerate(names):
            ax = fig.add_subplot(2, 4, i + 1)
            self._clean_ax(ax)
            a = st[k]
            signed = k.endswith("_mean")
            vmin, vmax = self._sl_clim(a, signed)
            im = ax.imshow(np.ma.masked_invalid(a), origin="lower",
                           aspect="equal",
                           extent=[gu[0], gu[-1], gv[0], gv[-1]],
                           cmap=self._sl_cmap(), vmin=vmin, vmax=vmax)
            ax.set_title(lab, fontsize=8)
            ax.tick_params(labelsize=6)
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02
                         ).ax.tick_params(labelsize=6)
        fig.suptitle("时均 / RMS / TKE（N=%d）" %
                     len(st["u_mean"]), fontsize=10)
        fig.tight_layout()
        self.sl_can_stat.draw_idle()

    # ---------------------------------------------------------------- 模态
    def _sl_modal_compute(self):
        if self._busy:
            return
        try:
            p = self._sl_params()
            var = self._sl_var_key()
            meth = self.sl_meth_var.get()
            nm = int(np.clip(_fnum(self.sl_nm_var.get(), 10), 1, 200))
            nfft = int(max(0, _fnum(self.sl_nfft_var.get(), 0)))
            ov = float(np.clip(_fnum(self.sl_ov_var.get(), 50), 0, 95))
            demean = bool(self.sl_demean_var.get())
        except Exception as e:
            messagebox.showwarning("参数", str(e))
            return

        def fn():
            good = self._sl_load_field(p, var, "模态读取")
            times = np.array([r["t"] for r in good], float)
            frames = [np.asarray(r["Z"], float) for r in good]
            valid = np.isfinite(frames[0])
            for a in frames[1:]:
                valid &= np.isfinite(a)
            if int(valid.sum()) < 10:
                raise ValueError("有效网格点太少。")
            X = np.array([a[valid] for a in frames]).T
            gs = sc.make_grid_meta(p["axis"], p["pos"], p["h"],
                                   np.asarray(good[0]["gu"], float),
                                   np.asarray(good[0]["gv"], float),
                                   masked=p["mask"])
            m = sc.ModalResult(
                meth, var, gs, valid, X, times,
                dict(nmodes=nm, nfft=nfft, overlap=ov, demean=demean),
                progress=lambda a, b: self._prog(
                    0.1 + 0.85 * a / max(1, b), "SPOD %d/%d" % (a, b)))
            return m

        self._run_async(
            fn, self._sl_modal_done,
            lambda tb: self._show_error("模态失败", tb), "模态分解")

    def _sl_modal_done(self, m):
        self._sl_modal = m
        self.sl_sel_scale.configure(to=max(0, m.nm - 1))
        self.sl_sel_var.set(0)
        if m.method == "SPOD":
            vals = ["%.2f" % f for f in m.freqs]
            self.sl_freq_cb.configure(values=vals)
            self.sl_freq_var.set(vals[m.freq_index])
        else:
            self.sl_freq_cb.configure(values=[])
            self.sl_freq_var.set("")
        self.sl_modal_lbl.configure(text=m.summary())
        self._sl_fill_use_list()
        self._sl_draw_modal()

    def _sl_fill_use_list(self):
        m = self._sl_modal
        self.sl_use_list.delete(0, "end")
        if m is None:
            return
        if m.method == "SPOD":
            for i, f in enumerate(m.freqs):
                self.sl_use_list.insert("end", "%3d  f=%.2f Hz  λ=%.3g"
                                        % (i, f, m.eig[i, 0]))
        elif m.method == "POD":
            for i in range(m.nm):
                self.sl_use_list.insert(
                    "end", "%3d  POD %d  能量 %.2f%%"
                    % (i, i + 1, 100.0 * m.energy[i]))
        else:
            for i in range(m.nm):
                self.sl_use_list.insert(
                    "end", "%3d  DMD %d  f=%+.2f Hz  growth=%+.1f 1/s"
                    % (i, i + 1, m.freq[i], m.growth[i]))
        # 默认选当前模态/最大频率
        if m.method == "SPOD":
            self.sl_use_list.selection_set(m.freq_index)
        else:
            self.sl_use_list.selection_set(0)

    def _sl_modal_sel(self):
        m = self._sl_modal
        if m is None:
            return
        i = int(np.clip(self.sl_sel_var.get(), 0, m.nm - 1))
        if m.method == "SPOD":
            m.rank_index = i
        else:
            m.mode_index = i
        self.sl_sel_lbl.configure(text="%d/%d" % (i + 1, m.nm))
        self.sl_modal_lbl.configure(text=m.current_mode()[1])
        self._sl_draw_modal()

    def _sl_freq_sel(self):
        m = self._sl_modal
        if m is None or m.method != "SPOD":
            return
        try:
            f = float(self.sl_freq_var.get())
        except Exception:
            return
        m.freq_index = int(np.argmin(np.abs(m.freqs - f)))
        m.rank_index = 0
        self.sl_sel_var.set(0)
        self.sl_modal_lbl.configure(text=m.current_mode()[1])
        self._sl_draw_modal()

    def _sl_draw_modal(self):
        m = self._sl_modal
        if m is None:
            return
        comp = {"实部": "real", "虚部": "imag",
                "幅值": "abs", "相位": "phase"}.get(
                    self.sl_comp_var.get(), "real")
        Z, lab = m.mode_grid(comp)
        if comp == "phase":
            vmin, vmax = -np.pi, np.pi
        elif comp == "abs":
            vmin, vmax = self._sl_clim(Z, False)
        else:
            vmin, vmax = self._sl_clim(Z, True)
        gu = np.asarray(m.gs.gu, float) * 1e3
        gv = np.asarray(m.gs.gv, float) * 1e3
        fig = self.sl_fig_modal
        fig.clf()
        ax = fig.add_axes([0.09, 0.10, 0.52, 0.82])
        self._clean_ax(ax)
        cmap = self._mpl().CMAP_PHASE if comp == "phase" else self._sl_cmap()
        im = ax.imshow(np.ma.masked_invalid(Z), origin="lower",
                       aspect="equal",
                       extent=[gu[0], gu[-1], gv[0], gv[-1]],
                       cmap=cmap, vmin=vmin, vmax=vmax)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02
                     ).ax.tick_params(labelsize=7)
        ax.set_title("%s   %s" % (sc.FIELD_LABEL.get(m.var, m.var), lab),
                     fontsize=9)
        ax2 = fig.add_axes([0.68, 0.14, 0.28, 0.72])
        self._clean_ax(ax2)
        x, y, c, xl, yl, mx, my, title = m.spectrum()
        ax2.plot(x, y, "-", color=C4[0], lw=1.4)
        ax2.plot([mx], [my], "o", color=C4[1], ms=5)
        ax2.set_xlabel(xl)
        ax2.set_ylabel(yl)
        ax2.set_title(title, fontsize=8)
        if m.method == "SPOD":
            ax2.set_xlim(0, min(np.nanmax(x), 4000))
        fig.tight_layout()
        self.sl_can_modal.draw_idle()
        self.sl_modal_lbl.configure(text=lab)

    # ---------------------------------------------------------------- 动画
    def _sl_anim_sel_indices(self):
        return list(self.sl_use_list.curselection())

    def _sl_anim_build(self):
        if self._busy:
            return
        src = self.sl_anim_src.get()
        try:
            nf = int(np.clip(_fnum(self.sl_frames_var.get(), 24), 2, 400))
            fps = float(np.clip(_fnum(self.sl_fps_var.get(), 8), 1, 60))
        except Exception as e:
            messagebox.showwarning("参数", str(e))
            return
        sel = self._sl_anim_sel_indices()
        rank = int(max(1, _fnum(self.sl_rank_var.get(), 1)))
        band = int(max(0, _fnum(self.sl_band_var.get(), 1)))
        addmean = bool(self.sl_addmean_var.get())
        m = self._sl_modal
        seq = self._sl_seq

        p0 = None
        var0 = None
        if src == "瞬时序列":
            try:
                p0 = self._sl_params()
                var0 = self._sl_var_key()
            except Exception as e:
                messagebox.showwarning("参数", str(e))
                return

        def fn():
            gu = gv = mask = times = None
            frames = []
            if src == "瞬时序列":
                p = p0
                var = var0
                good = self._sl_load_field(p, var, "动画读取")
                times = np.array([r["t"] for r in good], float)
                gu = np.asarray(good[0]["gu"], float)
                gv = np.asarray(good[0]["gv"], float)
                arrs = [np.asarray(r["Z"], float) for r in good]
                idx = np.linspace(0, len(arrs) - 1, nf).round().astype(int)
                frames = [arrs[i] for i in idx]
                times = times[idx]
                mask = np.isfinite(frames[0])
            else:
                if m is None:
                    raise ValueError("先在『模态分解』里计算对应方法。")
                if src == "POD 重构" and m.method != "POD":
                    raise ValueError("当前模态不是 POD。")
                if src == "DMD 重构" and m.method != "DMD":
                    raise ValueError("当前模态不是 DMD。")
                if src == "SPOD 重构" and m.method != "SPOD":
                    raise ValueError("当前模态不是 SPOD。")
                gu = np.asarray(m.gs.gu, float)
                gv = np.asarray(m.gs.gv, float)
                mask = m.valid
                t = np.linspace(m.times[0], m.times[-1], nf)
                if src == "SPOD 重构":
                    if not sel:
                        raise ValueError("至少选择一个 SPOD 频率。")
                    ks = []
                    for i in sel:
                        ks.extend(range(max(1, i - band),
                                        min(len(m.freqs) - 1, i + band) + 1))
                    ks = sorted(set(ks))
                    rec, cols = m.spod_reconstruct(
                        ks, ranks=rank,
                        progress=lambda a, b: self._prog(
                            0.05 + 0.9 * a / max(1, b), "SPOD 重构"))
                    if len(cols) == 0:
                        raise ValueError("SPOD 重构没有有效时间点。")
                    t = m.times[np.asarray(cols)]
                    frames = []
                    for j in range(rec.shape[1]):
                        Z = np.full(mask.shape, np.nan, float)
                        Z[mask] = rec[:, j]
                        if addmean:
                            Z[mask] += m.mean
                        frames.append(Z)
                else:
                    modes = sel if sel else list(range(m.nm))
                    for tt in t:
                        x = m.reconstruct(tt, modes)
                        Z = np.full(mask.shape, np.nan, float)
                        Z[mask] = x
                        frames.append(Z)
                    times = t
            return dict(frames=frames, times=np.asarray(times, float),
                        gu=gu, gv=gv, mask=mask, fps=fps,
                        label="%s  %d 帧" % (src, len(frames)))

        self._run_async(fn, self._sl_anim_done,
                        lambda tb: self._show_error("动画构建失败", tb),
                        "构建动画")

    def _sl_anim_done(self, d):
        self._sl_anim = d
        self._sl_anim["index"] = 0
        allv = np.concatenate([a[np.isfinite(a)].ravel()[:20000]
                               for a in d["frames"]])
        hi = float(np.percentile(np.abs(allv), 99.5)) if allv.size else 1.0
        self._sl_anim["clim"] = (-hi, hi)
        self.sl_anim_scale.configure(to=max(0, len(d["frames"]) - 1))
        self.sl_anim_scale.set(0)
        self.sl_anim_lbl.configure(text=d["label"])
        self._sl_anim_show(0)
        self._sl_anim_play_start()

    def _sl_anim_show(self, i):
        if getattr(self, "_sl_anim_guard", False):
            return
        d = self._sl_anim
        if d is None:
            return
        self._sl_anim_guard = True
        try:
            i = int(np.clip(i, 0, len(d["frames"]) - 1))
            d["index"] = i
            a = d["frames"][i]
            gu = np.asarray(d["gu"], float) * 1e3
            gv = np.asarray(d["gv"], float) * 1e3
            fig = self.sl_fig_anim
            fig.clf()
            ax = fig.add_axes([0.09, 0.10, 0.75, 0.82])
            self._clean_ax(ax)
            im = ax.imshow(np.ma.masked_invalid(a), origin="lower",
                           aspect="equal",
                           extent=[gu[0], gu[-1], gv[0], gv[-1]],
                           cmap=self._sl_cmap(), vmin=d["clim"][0],
                           vmax=d["clim"][1], interpolation="nearest")
            cax = fig.add_axes([0.855, 0.15, 0.022, 0.70])
            cb = fig.colorbar(im, cax=cax)
            cb.ax.tick_params(labelsize=8)
            ts = np.atleast_1d(np.asarray(d.get("times"), float))
            tt = (float(ts[i]) if ts.size > i else 0.0)
            ax.set_title("%s   帧 %d/%d   t=%.5f s"
                         % (d["label"], i + 1, len(d["frames"]), tt),
                         fontsize=9)
            ax.set_xlabel("horizontal [mm]")
            ax.set_ylabel("vertical [mm]")
            self.sl_can_anim.draw_idle()
            self.sl_anim_scale.set(i)
            self.sl_anim_lbl.configure(
                text="%s   帧 %d/%d" % (d["label"], i + 1,
                                         len(d["frames"])))
        finally:
            self._sl_anim_guard = False

    def _sl_anim_play(self):
        if self._sl_anim is None:
            return
        self._sl_play_btn.configure(text="暂停" if not self._sl_play else "播放")
        self._sl_play = not self._sl_play
        if self._sl_play:
            self._sl_play_start()

    def _sl_anim_play_start(self):
        if self._sl_after is not None:
            try:
                self.after_cancel(self._sl_after)
            except Exception:
                pass
            self._sl_after = None
        if self._sl_anim is None:
            return
        self._sl_play = True
        self.sl_play_btn.configure(text="暂停")

        def tick():
            if not self._sl_play or self._sl_anim is None:
                self._sl_after = None
                return
            i = self._sl_anim["index"] + 1
            if i >= len(self._sl_anim["frames"]):
                if not self.sl_loop_var.get():
                    self._sl_play = False
                    self.sl_play_btn.configure(text="播放")
                    self._sl_after = None
                    return
                i = 0
            self._sl_anim_show(i)
            fps = max(1.0, float(self._sl_anim.get("fps", 8)))
            self._sl_after = self.after(int(1000.0 / fps), tick)
        self._sl_after = self.after(1, tick)

    def _sl_anim_step(self, d):
        if self._sl_anim is None:
            return
        self._sl_play = False
        self.sl_play_btn.configure(text="播放")
        self._sl_anim_show(self._sl_anim["index"] + d)

    def _sl_anim_gif(self):
        d = self._sl_anim
        if d is None:
            messagebox.showinfo("提示", "先构建动画。")
            return
        p = filedialog.asksaveasfilename(
            defaultextension=".gif", initialfile="slice_anim.gif",
            filetypes=[("GIF", "*.gif")])
        if not p:
            return
        try:
            from PIL import Image
        except Exception:
            messagebox.showwarning("GIF", "需要 Pillow。")
            return
        sa = self._mpl()
        self._status("导出 GIF…")
        ims = []
        gu = np.asarray(d["gu"], float) * 1e3
        gv = np.asarray(d["gv"], float) * 1e3
        for i, a in enumerate(d["frames"]):
            fig = sa.Figure(figsize=(6.8, 5.2), dpi=100, facecolor=sa.SURF)
            ax = fig.add_axes([0.12, 0.12, 0.70, 0.78])
            self._clean_ax(ax)
            im = ax.imshow(np.ma.masked_invalid(a), origin="lower",
                           aspect="equal",
                           extent=[gu[0], gu[-1], gv[0], gv[-1]],
                           cmap=self._sl_cmap(), vmin=d["clim"][0],
                           vmax=d["clim"][1])
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
            ax.set_title("%s  帧 %d/%d" % (d["label"], i + 1,
                                            len(d["frames"])), fontsize=9)
            fig.canvas.draw()
            buf = np.asarray(fig.canvas.buffer_rgba())
            ims.append(Image.fromarray(buf).convert("RGB"))
            self._prog((i + 1) / len(d["frames"]), "GIF %d/%d"
                       % (i + 1, len(d["frames"])))
        ims[0].save(p, save_all=True, append_images=ims[1:],
                    duration=int(1000.0 / max(1.0, d.get("fps", 8))),
                    loop=0)
        self._say("已保存 %s" % p, clear=False)

    # ---------------------------------------------------------------- Howe
    def _sl_howe_compute(self):
        if self._busy:
            return
        try:
            p = self._sl_params()
            if p["axis"] != 2:
                raise ValueError("Howe 二维涡声类比只适用于 Z（x–y）平面。")
            f0 = _fnum(self.sl_hf0_var.get(), None)
            if f0 is None:
                f0 = _fnum(self.f0_var.get(), None)
            if f0 is None or f0 <= 0:
                raise ValueError("填写 f0。")
            rho0 = float(max(_fnum(self.sl_hrho_var.get(), 1.225), 1e-9))
            span = float(max(_fnum(self.sl_hspan_var.get(), 60.0), 0.0)) * 1e-3
            src = self.sl_hsrc_var.get()
            var = "p_pinf"
        except Exception as e:
            messagebox.showwarning("参数", str(e))
            return

        def fn():
            good = self._sl_load_howe(p, "Howe 读取")
            times = np.array([r["t"] for r in good], float)
            U = np.array([np.asarray(r["Z"]["u"], float) for r in good])
            V = np.array([np.asarray(r["Z"]["v"], float) for r in good])
            P = np.array([np.asarray(r["Z"]["p"], float) for r in good])
            U0 = np.nanmean(U, axis=0)
            V0 = np.nanmean(V, axis=0)
            uh = _hann_dft(U, times, f0)
            vh = _hann_dft(V, times, f0)
            if src.startswith("SPOD"):
                frames = [np.asarray(r["Z"], float) for r in good]
                valid = np.isfinite(frames[0])
                for a in frames[1:]:
                    valid &= np.isfinite(a)
                X = np.array([a[valid] for a in frames]).T
                gs = sc.make_grid_meta(p["axis"], p["pos"], p["h"],
                                       np.asarray(good[0]["gu"], float),
                                       np.asarray(good[0]["gv"], float),
                                       masked=p["mask"])
                m = sc.ModalResult("SPOD", "p", gs, valid, X, times,
                                   dict(nmodes=1, nfft=0, overlap=50,
                                        demean=True))
                m.freq_index = int(np.argmin(np.abs(m.freqs - f0)))
                v = m.current_mode()[0]
                pa = np.full(valid.shape, np.nan, complex)
                pa[valid] = v
            else:
                pa = _hann_dft(P, times, f0)
            gu = np.asarray(good[0]["gu"], float)
            gv = np.asarray(good[0]["gv"], float)
            dx = float(gu[1] - gu[0])
            dy = float(gv[1] - gv[0])
            th = sc.howe_terms(pa, uh, vh, U0, V0, rho0, f0, dx, dy)
            dA = dx * dy * max(span, dx)
            ints = {}
            for k in ("P11", "P12", "P21", "P22", "P1", "P2", "PH"):
                ints[k] = sc.howe_integrals(th[k], dA)
            return dict(th=th, ints=ints, gu=gu, gv=gv, f0=f0, N=len(good),
                        pa=pa, src=src, span=span,
                        label="Howe  %s  f0=%.2f Hz  N=%d"
                              % (src, f0, len(good)))

        self._run_async(fn, self._sl_howe_done,
                        lambda tb: self._show_error("Howe 失败", tb), "Howe")

    def _sl_howe_done(self, d):
        self._sl_howe = d
        self.sl_howe_lbl.configure(
            text="f0=%.2f Hz  N=%d  ∫PH=%.3e W\n∫P+=%.3e  ∫P-=%.3e  "
                 "∫|P|=%.3e  R=%.3g"
                 % (d["f0"], d["N"], d["ints"]["PH"]["net"],
                    d["ints"]["PH"]["pos"], d["ints"]["PH"]["neg"],
                    d["ints"]["PH"]["abs"], d["ints"]["PH"]["R"]))
        self._sl_draw_howe()

    def _sl_draw_howe(self):
        d = self._sl_howe
        if d is None:
            return
        key = self.sl_hvar_var.get()
        Z = d["th"].get(key)
        if Z is None:
            return
        gu = d["gu"] * 1e3
        gv = d["gv"] * 1e3
        vmin, vmax = self._sl_clim(Z, True)
        fig = self.sl_fig_howe
        fig.clf()
        ax = fig.add_axes([0.08, 0.10, 0.48, 0.82])
        self._clean_ax(ax)
        im = ax.imshow(np.ma.masked_invalid(Z), origin="lower",
                       aspect="equal",
                       extent=[gu[0], gu[-1], gv[0], gv[-1]],
                       cmap=self._sl_cmap(), vmin=vmin, vmax=vmax)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02
                     ).ax.tick_params(labelsize=7)
        ax.set_title("%s  [W/m³]   %s" % (key, d["label"]), fontsize=9)
        ax.set_xlabel("horizontal [mm]")
        ax.set_ylabel("vertical [mm]")
        ax2 = fig.add_axes([0.64, 0.55, 0.32, 0.36])
        self._clean_ax(ax2)
        names = ["P11", "P12", "P21", "P22"]
        vals = [d["ints"][k]["net"] for k in names]
        ax2.bar(names, vals, color=C4[:4])
        ax2.axhline(0, color=INK2, lw=0.8)
        ax2.set_title("四项积分 [W]", fontsize=8)
        ax3 = fig.add_axes([0.64, 0.10, 0.32, 0.36])
        self._clean_ax(ax3)
        ax3.axis("off")
        y = 0.95
        for k in ("PH", "P1", "P2"):
            it = d["ints"][k]
            ax3.text(0.02, y, "%s  净=%+.3e 正=%.3e 负=%.3e R=%.3g"
                     % (k, it["net"], it["pos"], it["neg"], it["R"]),
                     transform=ax3.transAxes, fontsize=7, color=INK2,
                     family="Consolas")
            y -= 0.14
        self.sl_can_howe.draw_idle()

    # ---------------------------------------------------------------- 导出
    def _sl_export_png(self):
        i = self.sl_nb.index(self.sl_nb.select())
        fig = [self.sl_fig_field, self.sl_fig_stat, self.sl_fig_modal,
               self.sl_fig_anim, self.sl_fig_howe][i]
        self._save_fig(fig, "slice_%d.png" % i, 180)

    def _sl_export_csv(self):
        a, lab, meta = self._sl_current_array()
        if a is None:
            return
        p = filedialog.asksaveasfilename(
            defaultextension=".csv", initialfile="slice.csv",
            filetypes=[("CSV", "*.csv")])
        if not p:
            return
        gu = self._sl_gu() * 1e3
        gv = self._sl_gv() * 1e3
        GU, GV = np.meshgrid(gu, gv)
        with open(p, "w", encoding="utf-8", newline="\n") as fh:
            fh.write("# %s  %s\n" % (lab, meta))
            fh.write("u_mm,v_mm,value\n")
            np.savetxt(fh, np.column_stack([GU.ravel(), GV.ravel(),
                                            a.ravel()]),
                       delimiter=",", fmt="%.9g", comments="")
        self._say("已保存 %s" % p, clear=False)

    def _sl_export_vtu(self):
        # 用当前截面参数重新取原始点（VTU 保留 DG 解点）
        try:
            p = self._sl_params()
        except Exception as e:
            messagebox.showwarning("参数", str(e))
            return
        pth = filedialog.asksaveasfilename(
            defaultextension=".vtu", initialfile="slice.vtu",
            filetypes=[("VTU", "*.vtu")])
        if not pth:
            return
        try:
            mesh = self._sl_mesh_obj()
            k = 0
            if self._sl_seq is not None and self._sl_seq.get("good"):
                k = int(np.clip(self.sl_snap_var.get(), 0,
                                len(self._sl_seq["good"]) - 1))
                fn = self._sl_seq["good"][k].get("path") or self.files[k]
            else:
                fn = self.files[0]
            sol = sc.PyFRSolution(fn, mesh)
            sl = sol.slice(mesh, p["axis"], p["pos"], p["h"],
                           p["bounds"], grad=True)
            gs = sl.grid(p["nx"], p["ny"], p["bounds"],
                         p["method"], p["mask"])
            n, m = sc.write_vtu(pth, gs.raw_xyz, gs.raw_fields, gs.tris)
            self._say("已保存 %s（%d 点，%d 面）" % (pth, n, m), clear=False)
        except Exception:
            self._show_error("VTU 导出失败", traceback.format_exc(limit=4))

    def _sl_export_modal_csv(self):
        m = self._sl_modal
        if m is None:
            return
        mu = {"实部": "real", "虚部": "imag",
              "幅值": "abs", "相位": "phase"}.get(
                  self.sl_comp_var.get(), "real")
        Z, lab = m.mode_grid(mu)
        p = filedialog.asksaveasfilename(
            defaultextension=".csv", initialfile="modal.csv",
            filetypes=[("CSV", "*.csv")])
        if not p:
            return
        guid = np.asarray(m.gs.gu) * 1e3
        gvid = np.asarray(m.gs.gv) * 1e3
        GU, GV = np.meshgrid(guid, gvid)
        with open(p, "w", encoding="utf-8", newline="\n") as fh:
            fh.write("# %s  %s\n" % (m.label(), mu))
            fh.write("u_mm,v_mm,real,imag,abs,phase\n")
            A = {}
            for comp in ("real", "imag", "abs", "phase"):
                A[comp] = m.mode_grid(comp)[0].ravel()
            np.savetxt(fh, np.column_stack([
                GU.ravel(), GV.ravel(), A["real"], A["imag"],
                A["abs"], A["phase"]]), delimiter=",", fmt="%.9g",
                comments="")
        self._say("已保存 %s" % p, clear=False)

    def _sl_export_spec_csv(self):
        m = self._sl_modal
        if m is None:
            return
        p = filedialog.asksaveasfilename(
            defaultextension=".csv", initialfile="modal_spectrum.csv",
            filetypes=[("CSV", "*.csv")])
        if not p:
            return
        x, y, c, xl, yl, mx, my, title = m.spectrum()
        with open(p, "w", encoding="utf-8", newline="\n") as fh:
            hdr = [xl, yl] + ([c] if c is not None else [])
            fh.write(",".join(hdr) + "\n")
            cols = [x, y] + ([c] if c is not None else [])
            np.savetxt(fh, np.column_stack(cols), delimiter=",",
                       fmt="%.9g", comments="")
        self._say("已保存 %s" % p, clear=False)

    def _sl_export_howe_csv(self):
        d = self._sl_howe
        if d is None:
            return
        p = filedialog.asksaveasfilename(
            defaultextension=".csv", initialfile="howe_slice.csv",
            filetypes=[("CSV", "*.csv")])
        if not p:
            return
        gu = d["gu"] * 1e3
        gv = d["gv"] * 1e3
        GU, GV = np.meshgrid(gu, gv)
        keys = ("P11", "P12", "P21", "P22", "P1", "P2", "PH")
        cols = [GU.ravel(), GV.ravel()] + [
            np.asarray(d["th"][k]).ravel() for k in keys]
        with open(p, "w", encoding="utf-8", newline="\n") as fh:
            fh.write("# %s\n" % d["label"])
            fh.write(",".join(["x_mm", "y_mm"] + list(keys)) + "\n")
            np.savetxt(fh, np.column_stack(cols), delimiter=",",
                       fmt="%.9g", comments="")
        self._say("已保存 %s" % p, clear=False)

    def _sl_batch_export(self):
        if self._busy:
            return
        try:
            p = self._sl_params()
        except Exception as e:
            messagebox.showwarning("参数", str(e))
            return
        out = filedialog.askdirectory(title="选择批量导出目录")
        if not out:
            return
        var = self._sl_var_key()
        csv_on = messagebox.askyesno("批量导出", "同时写 CSV？", parent=self)
        vtu_on = messagebox.askyesno("批量导出", "同时写 VTU？", parent=self)
        if not csv_on and not vtu_on:
            return
        jobs = []
        for fn in self.files:
            jobs.append(dict(path=fn, axis=p["axis"], pos=p["pos"],
                             h=p["h"], bounds=p["bounds"], nx=p["nx"],
                             ny=p["ny"], method=p["method"],
                             mask=p["mask"], grad=True, var=var,
                             what="batch", out=out, csv=csv_on,
                             vtu=vtu_on, sigma=_fnum(
                                 self.sl_sig_var.get(), 0.0),
                             mesh_path=p["mesh_path"],
                             nproc=p["nproc"]))
        self._run_async(
            lambda: self._sl_run_jobs(jobs, "批量导出"),
            lambda res: self._say("批量导出完成：%d 个文件 → %s"
                                  % (sum(1 for r in res if r and r.get("ok")),
                                     out), clear=False),
            lambda tb: self._show_error("批量导出失败", tb), "批量导出")

    # ================================================================ 探针页
    def _page_probe(self):
        self.pr_wlog_var = tk.BooleanVar(value=True)
        self.pr_tspl_var = tk.BooleanVar(value=False)
        page = ttk.Frame(self.nb)
        self.nb.add(page, text="  ⑧ 测点 / 探针  ")
        left = self._mpl().ScrollFrame(page, width=390)
        left.pack(side="left", fill="y", padx=(4, 6), pady=4)
        par = left.inner

        f = ttk.LabelFrame(par, text=" 1. 数据文件 ")
        f.pack(fill="x", padx=4, pady=(4, 6))
        r = ttk.Frame(f)
        r.pack(fill="x", padx=6, pady=(5, 2))
        self.pr_path_var = tk.StringVar()
        ttk.Entry(r, textvariable=self.pr_path_var, width=30).pack(
            side="left", fill="x", expand=True)
        ttk.Button(r, text="…", width=3,
                   command=self._pr_choose).pack(side="left", padx=2)
        r = ttk.Frame(f)
        r.pack(fill="x", padx=6, pady=(0, 5))
        ttk.Button(r, text="读取", width=8,
                   command=self._pr_load).pack(side="left")
        ttk.Button(r, text="重新绘图", width=10,
                   command=self._pr_draw_all).pack(side="left", padx=3)
        self.pr_info = ttk.Label(f, text="probe3d.csv：时序 + PSD + SPL + 小波",
                                 foreground=MUTED, wraplength=360)
        self.pr_info.pack(anchor="w", padx=6, pady=(0, 5))

        f = ttk.LabelFrame(par, text=" 2. 测点 / 物理量 ")
        f.pack(fill="x", padx=4, pady=6)
        r = ttk.Frame(f)
        r.pack(fill="x", padx=6, pady=(5, 2))
        ttk.Label(r, text="物理量").pack(side="left")
        self.pr_qty_var = tk.StringVar(value="p      [Pa]")
        ttk.Combobox(r, textvariable=self.pr_qty_var, width=14,
                     state="readonly",
                     values=[lab for _, lab in [
                         ("p", "p      [Pa]"), ("u", "u      [m/s]"),
                         ("v", "v      [m/s]"), ("w", "w      [m/s]"),
                         ("rho", "rho    [kg/m³]")]]).pack(
            side="left", padx=3)
        ttk.Label(r, text="布局").pack(side="left", padx=(6, 0))
        self.pr_layout_var = tk.StringVar(value="分格")
        ttk.Combobox(r, textvariable=self.pr_layout_var, width=6,
                     state="readonly",
                     values=["分格", "叠图"]).pack(side="left", padx=2)
        r = ttk.Frame(f)
        r.pack(fill="x", padx=6, pady=2)
        self.pr_list = tk.Listbox(
            r, selectmode="extended", height=6, exportselection=False,
            font=("Consolas", 8), background=SURF, foreground=INK2,
            relief="flat", highlightthickness=1)
        self.pr_list.pack(side="left", fill="x", expand=True)
        sb = ttk.Scrollbar(r, orient="vertical", command=self.pr_list.yview)
        sb.pack(side="right", fill="y")
        self.pr_list.configure(yscrollcommand=sb.set)
        r = ttk.Frame(f)
        r.pack(fill="x", padx=6, pady=(0, 5))
        ttk.Button(r, text="全选", width=6,
                   command=lambda: self.pr_list.selection_set(
                       0, "end")).pack(side="left")
        ttk.Button(r, text="全不选", width=7,
                   command=lambda: self.pr_list.selection_clear(
                       0, "end")).pack(side="left", padx=3)

        f = ttk.LabelFrame(par, text=" 3. 时间范围（相对首样本，ms） ")
        f.pack(fill="x", padx=4, pady=6)
        r = ttk.Frame(f)
        r.pack(fill="x", padx=6, pady=(5, 2))
        ttk.Label(r, text="起").pack(side="left")
        self.pr_t0_var = tk.StringVar()
        ttk.Entry(r, textvariable=self.pr_t0_var, width=8).pack(
            side="left", padx=2)
        ttk.Label(r, text="止").pack(side="left", padx=(5, 0))
        self.pr_t1_var = tk.StringVar()
        ttk.Entry(r, textvariable=self.pr_t1_var, width=8).pack(
            side="left", padx=2)
        r = ttk.Frame(f)
        r.pack(fill="x", padx=6, pady=(0, 5))
        ttk.Button(r, text="全段", width=6,
                   command=self._pr_full).pack(side="left")
        ttk.Button(r, text="前 50%", width=8,
                   command=lambda: self._pr_frac(0, .5)).pack(
            side="left", padx=3)
        ttk.Button(r, text="后 50%", width=8,
                   command=lambda: self._pr_frac(.5, 1)).pack(side="left")
        ttk.Button(r, text="峰值±20", width=9,
                   command=self._pr_peak).pack(side="left", padx=3)

        f = ttk.LabelFrame(par, text=" 4. PSD / SPL / 小波设置 ")
        f.pack(fill="x", padx=4, pady=6)
        r = ttk.Frame(f)
        r.pack(fill="x", padx=6, pady=(5, 2))
        ttk.Label(r, text="窗").pack(side="left")
        self.pr_win_var = tk.StringVar(value="Hann")
        ttk.Combobox(r, textvariable=self.pr_win_var, width=8,
                     state="readonly",
                     values=["Hann", "Hamming", "Blackman", "矩形"]).pack(
            side="left", padx=2)
        ttk.Label(r, text="分块").pack(side="left", padx=(5, 0))
        self.pr_nseg_var = tk.StringVar(value="1")
        ttk.Entry(r, textvariable=self.pr_nseg_var, width=4).pack(
            side="left", padx=2)
        ttk.Label(r, text="重叠%").pack(side="left", padx=(4, 0))
        self.pr_ov_var = tk.StringVar(value="50")
        ttk.Entry(r, textvariable=self.pr_ov_var, width=4).pack(
            side="left", padx=2)
        r = ttk.Frame(f)
        r.pack(fill="x", padx=6, pady=2)
        ttk.Label(r, text="校正").pack(side="left")
        self.pr_dm_var = tk.StringVar(value="去均值")
        ttk.Combobox(r, textvariable=self.pr_dm_var, width=7,
                     state="readonly",
                     values=["去均值", "去趋势", "不去"]).pack(
            side="left", padx=2)
        ttk.Label(r, text="补零×").pack(side="left", padx=(4, 0))
        self.pr_pad_var = tk.StringVar(value="1")
        ttk.Entry(r, textvariable=self.pr_pad_var, width=4).pack(
            side="left", padx=2)
        ttk.Label(r, text="PSD上限").pack(side="left", padx=(4, 0))
        self.pr_fmax_var = tk.StringVar(value="0")
        ttk.Entry(r, textvariable=self.pr_fmax_var, width=6).pack(
            side="left", padx=2)
        r = ttk.Frame(f)
        r.pack(fill="x", padx=6, pady=2)
        ttk.Label(r, text="纵轴").pack(side="left")
        self.pr_unit_var = tk.StringVar(value="dB")
        ttk.Combobox(r, textvariable=self.pr_unit_var, width=5,
                     state="readonly", values=["dB", "线性"]).pack(
            side="left", padx=2)
        ttk.Label(r, text="横轴").pack(side="left", padx=(5, 0))
        self.pr_fx_var = tk.StringVar(value="对数")
        ttk.Combobox(r, textvariable=self.pr_fx_var, width=5,
                     state="readonly", values=["对数", "线性"]).pack(
            side="left", padx=2)
        ttk.Label(r, text="参考").pack(side="left", padx=(4, 0))
        self.pr_pref_var = tk.StringVar(value="2e-5")
        ttk.Entry(r, textvariable=self.pr_pref_var, width=7).pack(
            side="left", padx=2)
        r = ttk.Frame(f)
        r.pack(fill="x", padx=6, pady=2)
        self.pr_aw_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(r, text="SPL A 计权", variable=self.pr_aw_var
                        ).pack(side="left")
        ttk.Label(r, text="倍频程").pack(side="left", padx=(5, 0))
        self.pr_oct_var = tk.StringVar(value="1/3")
        ttk.Combobox(r, textvariable=self.pr_oct_var, width=5,
                     state="readonly", values=["1/3", "1/1"]).pack(
            side="left", padx=2)
        ttk.Label(r, text="带限").pack(side="left", padx=(5, 0))
        self.pr_spl1_var = tk.StringVar(value="20")
        ttk.Entry(r, textvariable=self.pr_spl1_var, width=6).pack(
            side="left", padx=2)
        ttk.Label(r, text="–").pack(side="left")
        self.pr_spl2_var = tk.StringVar(value="20000")
        ttk.Entry(r, textvariable=self.pr_spl2_var, width=7).pack(
            side="left", padx=2)
        r = ttk.Frame(f)
        r.pack(fill="x", padx=6, pady=2)
        ttk.Checkbutton(r, text="时序画 SPL 包络",
                        variable=self.pr_tspl_var).pack(side="left")
        ttk.Label(r, text="窗").pack(side="left", padx=(6, 0))
        self.pr_tsplw_var = tk.StringVar(value="5")
        ttk.Entry(r, textvariable=self.pr_tsplw_var, width=5).pack(
            side="left", padx=2)
        ttk.Label(r, text="ms", foreground=MUTED).pack(side="left")
        r = ttk.Frame(f)
        r.pack(fill="x", padx=6, pady=2)
        ttk.Label(r, text="小波 ω0").pack(side="left")
        self.pr_om0_var = tk.StringVar(value="6")
        ttk.Entry(r, textvariable=self.pr_om0_var, width=4).pack(
            side="left", padx=2)
        ttk.Label(r, text="频点").pack(side="left", padx=(4, 0))
        self.pr_nf_var = tk.StringVar(value="120")
        ttk.Entry(r, textvariable=self.pr_nf_var, width=5).pack(
            side="left", padx=2)
        ttk.Label(r, text="f").pack(side="left", padx=(4, 0))
        self.pr_wf1_var = tk.StringVar(value="40")
        ttk.Entry(r, textvariable=self.pr_wf1_var, width=5).pack(
            side="left", padx=2)
        ttk.Label(r, text="–").pack(side="left")
        self.pr_wf2_var = tk.StringVar(value="4000")
        ttk.Entry(r, textvariable=self.pr_wf2_var, width=6).pack(
            side="left", padx=2)
        ttk.Checkbutton(f, text="小波对数频率 + 峰值脊线",
                        variable=self.pr_wlog_var).pack(
            anchor="w", padx=6, pady=(0, 5))

        f = ttk.LabelFrame(par, text=" 5. 坐标范围（当前页） ")
        f.pack(fill="x", padx=4, pady=6)
        for i, (lab, v1, v2) in enumerate((
                ("X", None, None), ("Y", None, None))):
            r = ttk.Frame(f)
            r.pack(fill="x", padx=6, pady=2)
            ttk.Label(r, text=lab + " min").pack(side="left")
            if lab == "X":
                self.pr_xmin_var = tk.StringVar()
                self.pr_xmax_var = tk.StringVar()
                v1, v2 = self.pr_xmin_var, self.pr_xmax_var
            else:
                self.pr_ymin_var = tk.StringVar()
                self.pr_ymax_var = tk.StringVar()
                v1, v2 = self.pr_ymin_var, self.pr_ymax_var
            ttk.Entry(r, textvariable=v1, width=8).pack(side="left", padx=2)
            ttk.Label(r, text="max").pack(side="left")
            ttk.Entry(r, textvariable=v2, width=8).pack(side="left", padx=2)
        r = ttk.Frame(f)
        r.pack(fill="x", padx=6, pady=(0, 5))
        ttk.Button(r, text="应用", width=6,
                   command=self._pr_apply_axes).pack(side="left")
        ttk.Button(r, text="取当前", width=7,
                   command=self._pr_read_axes).pack(side="left", padx=3)
        ttk.Button(r, text="清空", width=6,
                   command=self._pr_clear_axes).pack(side="left")

        f = ttk.LabelFrame(par, text=" 6. 导出 ")
        f.pack(fill="x", padx=4, pady=(6, 10))
        r = ttk.Frame(f)
        r.pack(fill="x", padx=6, pady=(5, 5))
        ttk.Button(r, text="当前图 PNG", width=12,
                   command=self._pr_png).pack(side="left")
        ttk.Button(r, text="当前页 CSV", width=11,
                   command=self._pr_csv).pack(side="left", padx=3)

        right = ttk.Frame(page)
        right.pack(side="left", fill="both", expand=True, pady=4)
        self.pr_nb = ttk.Notebook(right)
        self.pr_nb.pack(fill="both", expand=True)
        self.pr_fig_t, self.pr_can_t = self._fig_tab(self.pr_nb,
                                                     "  时序信号  ")
        self.pr_fig_p, self.pr_can_p = self._fig_tab(self.pr_nb, "  PSD  ")
        self.pr_fig_s, self.pr_can_s = self._fig_tab(self.pr_nb, "  SPL  ")
        self.pr_fig_w, self.pr_can_w = self._fig_tab(
            self.pr_nb, "  小波时频  ")
        for fig, txt in ((self.pr_fig_t, "读取 probe CSV 后显示时序"),
                         (self.pr_fig_p, "PSD"),
                         (self.pr_fig_s, "SPL"),
                         (self.pr_fig_w, "Morlet 小波时频")):
            self._placeholder(fig, txt)
        self._pr_find_default()

    def _pr_find_default(self):
        here = os.path.dirname(os.path.abspath(__file__))
        cand = []
        for d in (here, getattr(self, "folder", ""), os.getcwd()):
            if d:
                cand.extend(sorted(glob.glob(os.path.join(d, "probe*.csv"))))
        if cand:
            self.pr_path_var.set(cand[0])

    def _pr_choose(self):
        p = filedialog.askopenfilename(
            title="选择 probe CSV", filetypes=[("CSV", "*.csv"),
                                               ("所有文件", "*.*")])
        if p:
            self.pr_path_var.set(p)

    def _pr_load(self):
        if self._busy:
            return
        path = self.pr_path_var.get().strip()
        if not path or not os.path.isfile(path):
            messagebox.showinfo("提示", "先选择 probe CSV。")
            return
        import probe_gui as pg

        def fn():
            return pg.ProbeData(path)
        self._run_async(fn, self._pr_loaded,
                        lambda tb: self._show_error("probe 读取失败", tb),
                        "读取 probe")

    def _pr_loaded(self, d):
        self._pr_data = d
        self._pr_cache = {}
        self.pr_info.configure(text=d.summary())
        self.pr_list.delete(0, "end")
        for s in d.series:
            self.pr_list.insert("end", "%s  (%+.1f, %+.1f, %+.1f) mm"
                                % (s["label"], s["xyz"][0] * 1e3,
                                   s["xyz"][1] * 1e3, s["xyz"][2] * 1e3))
        n = min(len(d.series), 6)
        for i in range(n):
            self.pr_list.selection_set(i)
        self._pr_full()
        self._say("probe 已读取：%d 测点，fs=%.2f kHz"
                  % (len(d.series), d.fs / 1e3), clear=False)
        self._pr_draw_all()

    def _pr_selected(self):
        d = self._pr_data
        if d is None:
            return []
        idx = list(self.pr_list.curselection())
        if not idx:
            idx = [0]
        return [d.series[i] for i in idx if i < len(d.series)]

    def _pr_qty(self):
        lab = self.pr_qty_var.get()
        for k, v in [("p", "p      [Pa]"), ("u", "u      [m/s]"),
                     ("v", "v      [m/s]"), ("w", "w      [m/s]"),
                     ("rho", "rho    [kg/m³]")]:
            if v == lab:
                return k
        return "p"

    def _pr_unit(self):
        return {"p": "Pa", "u": "m/s", "v": "m/s",
                "w": "m/s", "rho": "kg/m³"}.get(self._pr_qty(), "")

    def _pr_pref(self):
        return max(abs(_fnum(self.pr_pref_var.get(), 2e-5)), 1e-300)

    def _pr_window(self):
        d = self._pr_data
        if d is None:
            return 0.0, 1.0
        a = _fnum(self.pr_t0_var.get(), 0.0)
        b = _fnum(self.pr_t1_var.get(), (d.t1 - d.t0) * 1e3)
        a = max(0.0, min(a, (d.t1 - d.t0) * 1e3))
        b = max(a + 1e-6, min(b, (d.t1 - d.t0) * 1e3))
        return a, b

    def _pr_full(self):
        d = self._pr_data
        if d is None:
            return
        self.pr_t0_var.set("0")
        self.pr_t1_var.set("%.3f" % ((d.t1 - d.t0) * 1e3))

    def _pr_frac(self, a, b):
        d = self._pr_data
        if d is None:
            return
        T = (d.t1 - d.t0) * 1e3
        self.pr_t0_var.set("%.3f" % (a * T))
        self.pr_t1_var.set("%.3f" % (b * T))
        self._pr_draw_all()

    def _pr_peak(self):
        d = self._pr_data
        if d is None:
            return
        s = self._pr_selected()[0]
        y = s["q"][self._pr_qty()]
        k = int(np.argmax(np.abs(y - np.mean(y))))
        t = s["rel"][k]
        self.pr_t0_var.set("%.3f" % max(0.0, t - 20.0))
        self.pr_t1_var.set("%.3f" % (t + 20.0))
        self._pr_draw_all()

    def _pr_draw_all(self):
        if self._pr_data is None:
            return
        try:
            self._pr_draw_time()
            self._pr_draw_psd()
            self._pr_draw_spl()
            self._pr_draw_wave()
        except Exception:
            self._show_error("probe 绘图失败", traceback.format_exc(limit=4))

    def _pr_psd_one(self, s):
        import probe_gui as pg
        q = self._pr_qty()
        lo, hi = self._pr_window()
        m = (s["rel"] >= lo) & (s["rel"] <= hi)
        x = s["q"][q][m]
        if len(x) < 32:
            raise ValueError("样本太少")
        nseg = int(max(1, _fnum(self.pr_nseg_var.get(), 1)))
        ov = float(np.clip(_fnum(self.pr_ov_var.get(), 50), 0, 95))
        pad = int(max(1, _fnum(self.pr_pad_var.get(), 1)))
        f, P, info = pg.psd_welch(
            x, s["fs"], self.pr_win_var.get(), nseg, ov,
            self.pr_dm_var.get(), pad=pad)
        return f, P, info, m.sum()

    def _pr_draw_time(self):
        sa = self._mpl()
        d = self._pr_data
        sel = self._pr_selected()
        fig = self.pr_fig_t
        fig.clf()
        if not sel:
            self._placeholder(fig, "没有选中测点")
            self.pr_can_t.draw_idle()
            return
        q = self._pr_qty()
        lo, hi = self._pr_window()
        stacked = self.pr_layout_var.get() == "分格"
        n = len(sel) if stacked else 1
        for j, s in enumerate(sel):
            ax = fig.add_subplot(n, 1, j + 1) if stacked else \
                fig.add_subplot(1, 1, 1)
            self._clean_ax(ax)
            m = (s["rel"] >= lo) & (s["rel"] <= hi)
            ax.plot(s["rel"][m], s["q"][q][m], lw=0.9,
                    color=C4[j % len(C4)], label=s["label"])
            if self.pr_tspl_var.get():
                x = np.asarray(s["q"][q][m], float)
                win = max(3, int(_fnum(self.pr_tsplw_var.get(), 5.0)
                                 * s["fs"] / 1e3))
                win = min(win, max(3, len(x)))
                k = np.ones(win) / win
                rr = np.sqrt(np.convolve(x * x, k, mode="same"))
                dbv = 20 * np.log10(np.maximum(rr, 1e-30) /
                                    self._pr_pref())
                ax2 = ax.twinx()
                ax2.plot(s["rel"][m], dbv, color=MUTED, lw=0.9, ls="--")
                ax2.set_ylabel("SPL [dB]", fontsize=7, color=MUTED)
                ax2.tick_params(labelsize=7, colors=MUTED)
            if stacked:
                ax.set_title("%s  (%+.1f, %+.1f, %+.1f) mm"
                             % (s["label"], s["xyz"][0] * 1e3,
                                s["xyz"][1] * 1e3, s["xyz"][2] * 1e3),
                             loc="left", fontsize=8)
            else:
                ax.legend(fontsize=7, frameon=False)
            ax.set_ylabel("%s [%s]" % (q, self._pr_unit()), fontsize=8)
        ax.set_xlabel("t − t0 [ms]")
        fig.suptitle("%s   %s   窗口 %.1f–%.1f ms"
                     % (d.name, q, lo, hi), fontsize=10)
        fig.tight_layout()
        self.pr_can_t.draw_idle()

    def _pr_draw_psd(self):
        d = self._pr_data
        sel = self._pr_selected()
        fig = self.pr_fig_p
        fig.clf()
        if not sel:
            self._placeholder(fig, "没有选中测点")
            self.pr_can_p.draw_idle()
            return
        q = self._pr_qty()
        pref = self._pr_pref()
        unit = self._pr_unit()
        logx = self.pr_fx_var.get() == "对数"
        db = self.pr_unit_var.get() == "dB"
        fmax = _fnum(self.pr_fmax_var.get(), 0.0)
        cache = []
        for j, s in enumerate(sel):
            try:
                f, P, info, n = self._pr_psd_one(s)
            except Exception:
                continue
            y = 10 * np.log10(np.maximum(P, 1e-300) / pref ** 2) if db else P
            ax = fig.add_subplot(len(sel), 1, j + 1)
            self._clean_ax(ax)
            ax.plot(f[1:], y[1:], lw=0.9, color=C4[j % len(C4)],
                    label="%s  N=%d" % (s["label"], n))
            if db:
                try:
                    import probe_gui as pg
                    pk = pg.find_peaks(f, y, ntop=3,
                                       fmin=40.0,
                                       fmax=(fmax if fmax > 0 else None))
                    for fi, yi in pk:
                        ax.plot([fi], [yi], "v", color=C4[1], ms=4)
                        ax.text(fi, yi + 1.5, "%.0f" % fi, fontsize=7,
                                ha="center", color=C4[1])
                except Exception:
                    pass
            if logx:
                ax.set_xscale("log")
                ax.set_xlim(20, (min(fmax, s["fs"] / 2) if fmax > 0
                                 else s["fs"] / 2))
            ax.set_ylabel("PSD [%s²/Hz]" % unit, fontsize=8)
            ax.legend(fontsize=7, frameon=False)
            cache.append((s["label"], f, y))
        if cache:
            fig.axes[-1].set_xlabel("f [Hz]")
        fig.suptitle("%s   窗 %s   分块 %s   重叠 %s%%   %s"
                     % (d.name, self.pr_win_var.get(),
                        self.pr_nseg_var.get(), self.pr_ov_var.get(),
                        "dB" if db else "线性"), fontsize=10)
        fig.tight_layout()
        self.pr_can_p.draw_idle()
        self._pr_cache["psd"] = cache

    def _pr_bands(self, fs):
        lo = max(20.0, _fnum(self.pr_spl1_var.get(), 20.0))
        hi = min(_fnum(self.pr_spl2_var.get(), fs / 2), fs / 2)
        third = self.pr_oct_var.get() != "1/1"
        step = 2 ** (1 / 3) if third else 2.0
        fc = []
        f = 20.0
        while f <= hi:
            if f >= lo:
                fc.append(f)
            f *= step
        return np.asarray(fc), lo, hi

    def _pr_draw_spl(self):
        d = self._pr_data
        sel = self._pr_selected()
        fig = self.pr_fig_s
        fig.clf()
        if not sel:
            self._placeholder(fig, "没有选中测点")
            self.pr_can_s.draw_idle()
            return
        import probe_gui as pg
        pref = self._pr_pref()
        aw = bool(self.pr_aw_var.get())
        cache = []
        for j, s in enumerate(sel):
            try:
                f, P, info, n = self._pr_psd_one(s)
            except Exception:
                continue
            fc, lo, hi = self._pr_bands(s["fs"])
            third = self.pr_oct_var.get() != "1/1"
            half = 2 ** (1 / 6) if third else 2 ** 0.5
            levels = []
            for c in fc:
                levels.append(pg.band_total(f, P, pref, c / half,
                                            c * half, aw))
            levels = np.asarray(levels)
            total = pg.band_total(f, P, pref, lo, hi, aw)
            ax = fig.add_subplot(len(sel), 1, j + 1)
            self._clean_ax(ax)
            ax.bar(fc, levels, width=fc * (half - 1.0 / half),
                   color=C4[j % len(C4)], alpha=0.8, label=s["label"])
            ax.axhline(total, color=C4[1], ls="--", lw=1.0,
                       label="总级 %.1f %s" % (
                           total, "dB(A)" if aw else "dB"))
            ax.set_xscale("log")
            ax.set_xlim(max(20, lo), hi)
            ax.set_ylabel("SPL [%s]" % ("dB(A)" if aw else "dB"),
                          fontsize=8)
            ax.legend(fontsize=7, frameon=False)
            cache.append((s["label"], fc, levels, total))
        if cache:
            fig.axes[-1].set_xlabel("1/3 倍频程中心频率 [Hz]")
        fig.suptitle("%s   %s   频带 %.0f–%.0f Hz"
                     % (d.name, "A 计权" if aw else "不计权",
                        _fnum(self.pr_spl1_var.get(), 20),
                        _fnum(self.pr_spl2_var.get(), 20000)), fontsize=10)
        fig.tight_layout()
        self.pr_can_s.draw_idle()
        self._pr_cache["spl"] = cache

    def _pr_draw_wave(self):
        d = self._pr_data
        sel = self._pr_selected()
        fig = self.pr_fig_w
        fig.clf()
        if not sel:
            self._placeholder(fig, "没有选中测点")
            self.pr_can_w.draw_idle()
            return
        import probe_gui as pg
        s = sel[0]
        lo, hi = self._pr_window()
        q = self._pr_qty()
        m = (s["rel"] >= lo) & (s["rel"] <= hi)
        x = s["q"][q][m]
        tms = s["rel"][m]
        if len(x) < 32:
            self._placeholder(fig, "样本太少")
            self.pr_can_w.draw_idle()
            return
        f1 = max(1.0, _fnum(self.pr_wf1_var.get(), 40))
        f2 = min(s["fs"] / 2, max(f1 * 1.01,
                                 _fnum(self.pr_wf2_var.get(), 4000)))
        nf = int(np.clip(_fnum(self.pr_nf_var.get(), 120), 8, 2000))
        logf = bool(self.pr_wlog_var.get())
        freqs = pg.freq_grid(f1, f2, nf, logf)
        W = pg.morlet_cwt(x, s["fs"],
                          freqs, omega0=_fnum(self.pr_om0_var.get(), 6.0))
        A = np.abs(W)
        db = self.pr_unit_var.get() == "dB"
        if db:
            Z = 20 * np.log10(np.maximum(A, 1e-300) /
                              max(_fnum(self.pr_pref_var.get(), 2e-5),
                                  1e-300))
            zl = "dB re %.3g %s" % (self._pr_pref(), self._pr_unit())
        else:
            Z = A
            zl = "|W| [%s]" % self._pr_unit()
        ax = fig.add_subplot(111)
        self._clean_ax(ax)
        fe = pg.freq_edges(freqs, logf)
        te = np.empty(len(tms) + 1)
        if len(tms) > 1:
            te[1:-1] = 0.5 * (tms[:-1] + tms[1:])
            te[0] = tms[0] - 0.5 * (tms[1] - tms[0])
            te[-1] = tms[-1] + 0.5 * (tms[-1] - tms[-2])
        else:
            te[:] = [tms[0] - .5, tms[0] + .5]
        lo_z = float(np.percentile(Z, 1))
        hi_z = float(np.percentile(Z, 99.5))
        import matplotlib
        im = ax.pcolormesh(te, fe, Z, shading="auto",
                           cmap=matplotlib.colormaps["viridis"],
                           vmin=lo_z, vmax=hi_z)
        ax.set_yscale("log" if logf else "linear")
        ax.set_ylim(f1, f2)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02,
                     label=zl)
        ax.set_xlabel("t − t0 [ms]")
        ax.set_ylabel("f [Hz]")
        ax.set_title("Morlet 小波  %s  q=%s  ω0=%.1f"
                     % (s["label"], q, _fnum(self.pr_om0_var.get(), 6.0)),
                     fontsize=9)
        fig.tight_layout()
        self.pr_can_w.draw_idle()

    def _pr_cur_fig(self):
        i = self.pr_nb.index(self.pr_nb.select())
        return [self.pr_fig_t, self.pr_fig_p, self.pr_fig_s,
                self.pr_fig_w][i]

    def _pr_apply_axes(self):
        fig = self._pr_cur_fig()
        x0 = _fnum(self.pr_xmin_var.get(), None)
        x1 = _fnum(self.pr_xmax_var.get(), None)
        y0 = _fnum(self.pr_ymin_var.get(), None)
        y1 = _fnum(self.pr_ymax_var.get(), None)
        for ax in fig.axes:
            if x0 is not None and x1 is not None and x1 > x0:
                ax.set_xlim(x0, x1)
            if y0 is not None and y1 is not None and y1 > y0:
                ax.set_ylim(y0, y1)
        fig.canvas.draw_idle()

    def _pr_read_axes(self):
        fig = self._pr_cur_fig()
        if not fig.axes:
            return
        ax = fig.axes[0]
        self.pr_xmin_var.set("%.6g" % ax.get_xlim()[0])
        self.pr_xmax_var.set("%.6g" % ax.get_xlim()[1])
        self.pr_ymin_var.set("%.6g" % ax.get_ylim()[0])
        self.pr_ymax_var.set("%.6g" % ax.get_ylim()[1])

    def _pr_clear_axes(self):
        for v in (self.pr_xmin_var, self.pr_xmax_var,
                  self.pr_ymin_var, self.pr_ymax_var):
            v.set("")
        self._pr_draw_all()

    def _pr_png(self):
        i = self.pr_nb.index(self.pr_nb.select())
        fig = [self.pr_fig_t, self.pr_fig_p, self.pr_fig_s,
               self.pr_fig_w][i]
        self._save_fig(fig, "probe_%d.png" % i, 180)

    def _pr_csv(self):
        idx = self.pr_nb.index(self.pr_nb.select())
        p = filedialog.asksaveasfilename(
            defaultextension=".csv", initialfile="probe.csv",
            filetypes=[("CSV", "*.csv")])
        if not p:
            return
        if idx == 0:
            sel = self._pr_selected()
            lo, hi = self._pr_window()
            q = self._pr_qty()
            with open(p, "w", encoding="utf-8", newline="\n") as fh:
                fh.write("t_ms," + ",".join(s["label"] for s in sel) + "\n")
                if sel:
                    t = sel[0]["rel"][(sel[0]["rel"] >= lo) &
                                      (sel[0]["rel"] <= hi)]
                    cols = [t]
                    for s in sel:
                        m = (s["rel"] >= lo) & (s["rel"] <= hi)
                        cols.append(s["q"][q][m])
                    n = min(len(c) for c in cols)
                    np.savetxt(fh, np.column_stack([c[:n] for c in cols]),
                               delimiter=",", fmt="%.9g", comments="")
        elif idx == 1:
            cache = self._pr_cache.get("psd", [])
            with open(p, "w", encoding="utf-8", newline="\n") as fh:
                fh.write("# probe PSD\n")
                if cache:
                    n = min(len(c[1]) for c in cache)
                    fh.write("f_Hz," + ",".join(c[0] for c in cache) + "\n")
                    np.savetxt(fh, np.column_stack(
                        [cache[0][1][:n]] + [c[2][:n] for c in cache]),
                        delimiter=",", fmt="%.9g", comments="")
        elif idx == 2:
            cache = self._pr_cache.get("spl", [])
            with open(p, "w", encoding="utf-8", newline="\n") as fh:
                fh.write("# probe 1/3 octave SPL\n")
                if cache:
                    fh.write("fc_Hz," + ",".join(c[0] for c in cache) +
                             ",total\n")
                    fc = cache[0][1]
                    cols = [fc] + [c[2] for c in cache] + \
                        [np.full(len(fc), c[3]) for c in cache]
                    np.savetxt(fh, np.column_stack(cols), delimiter=",",
                               fmt="%.9g", comments="")
        else:
            d = self._pr_data
            sel = self._pr_selected()
            if not sel:
                return
            import probe_gui as pg
            s = sel[0]
            lo, hi = self._pr_window()
            m = (s["rel"] >= lo) & (s["rel"] <= hi)
            x = s["q"][self._pr_qty()][m]
            f1 = max(1.0, _fnum(self.pr_wf1_var.get(), 40))
            f2 = min(s["fs"] / 2, max(f1 * 1.01,
                                     _fnum(self.pr_wf2_var.get(), 4000)))
            freqs = pg.freq_grid(f1, f2,
                                 int(np.clip(_fnum(self.pr_nf_var.get(),
                                                   120), 8, 2000)),
                                 bool(self.pr_wlog_var.get()))
            W = pg.morlet_cwt(x, s["fs"], freqs,
                              omega0=_fnum(self.pr_om0_var.get(), 6.0))
            with open(p, "w", encoding="utf-8", newline="\n") as fh:
                fh.write("f_Hz,t_ms,abs\n")
                FF, TT = np.meshgrid(freqs, s["rel"][m], indexing="ij")
                np.savetxt(fh, np.column_stack([FF.ravel(), TT.ravel(),
                                                np.abs(W).ravel()]),
                           delimiter=",", fmt="%.6g", comments="")
        self._say("已保存 %s" % p, clear=False)

    # ================================================================ 壁面页
    def _page_wall(self):
        page = ttk.Frame(self.nb)
        self.nb.add(page, text="  ⑨ 壁面压力  ")
        left = self._mpl().ScrollFrame(page, width=410)
        left.pack(side="left", fill="y", padx=(4, 6), pady=4)
        par = left.inner

        f = ttk.LabelFrame(par, text=" 1. wall-p.h5 ")
        f.pack(fill="x", padx=4, pady=(4, 6))
        r = ttk.Frame(f)
        r.pack(fill="x", padx=6, pady=(5, 2))
        self.wl_path_var = tk.StringVar()
        ttk.Entry(r, textvariable=self.wl_path_var, width=30).pack(
            side="left", fill="x", expand=True)
        ttk.Button(r, text="…", width=3,
                   command=self._wl_choose).pack(side="left", padx=2)
        r = ttk.Frame(f)
        r.pack(fill="x", padx=6, pady=(0, 5))
        ttk.Button(r, text="读取", width=7,
                   command=self._wl_load).pack(side="left")
        ttk.Button(r, text="重新统计", width=9,
                   command=self._wl_stats).pack(side="left", padx=3)
        self.wl_info = ttk.Label(f, text="选择 wall-p.h5 后读取",
                                 foreground=MUTED, wraplength=380)
        self.wl_info.pack(anchor="w", padx=6, pady=(0, 5))

        f = ttk.LabelFrame(par, text=" 2. 统计 / 频率 ")
        f.pack(fill="x", padx=4, pady=6)
        r = ttk.Frame(f)
        r.pack(fill="x", padx=6, pady=(5, 2))
        ttk.Label(r, text="f0").pack(side="left")
        self.wl_f0_var = tk.StringVar(value="0")
        ttk.Entry(r, textvariable=self.wl_f0_var, width=8).pack(
            side="left", padx=2)
        ttk.Label(r, text="Hz（0=自动谱峰）", foreground=MUTED).pack(
            side="left")
        r = ttk.Frame(f)
        r.pack(fill="x", padx=6, pady=2)
        ttk.Label(r, text="频带").pack(side="left")
        self.wl_bands_var = tk.StringVar(
            value="60-150,150-280,280-400,400-520,520-660,660-800")
        ttk.Entry(r, textvariable=self.wl_bands_var, width=36).pack(
            side="left", padx=2)
        ttk.Label(f, text="格式：60-150,150-280,…（Hz）",
                  foreground=MUTED).pack(anchor="w", padx=6, pady=(0, 5))
        self.wl_stat_lbl = ttk.Label(f, text="尚未统计", foreground=MUTED,
                                     wraplength=380)
        self.wl_stat_lbl.pack(anchor="w", padx=6, pady=(0, 5))

        f = ttk.LabelFrame(par, text=" 3. 显示 ")
        f.pack(fill="x", padx=4, pady=6)
        r = ttk.Frame(f)
        r.pack(fill="x", padx=6, pady=(5, 2))
        ttk.Label(r, text="变量").pack(side="left")
        self.wl_var_var = tk.StringVar(value="p_rms")
        ttk.Combobox(r, textvariable=self.wl_var_var, width=14,
                     state="readonly",
                     values=["p_rms", "p_rms_dB", "p_mean",
                             "m1", "m2", "m3", "m4", "m5", "m6",
                             "amp", "phase", "region"]).pack(
            side="left", padx=2)
        r = ttk.Frame(f)
        r.pack(fill="x", padx=6, pady=2)
        ttk.Label(r, text="色标").pack(side="left")
        self.wl_cmin_var = tk.StringVar()
        self.wl_cmax_var = tk.StringVar()
        ttk.Entry(r, textvariable=self.wl_cmin_var, width=8).pack(
            side="left", padx=2)
        ttk.Label(r, text="–").pack(side="left")
        ttk.Entry(r, textvariable=self.wl_cmax_var, width=8).pack(
            side="left", padx=2)
        ttk.Button(r, text="自动", width=5,
                   command=lambda: (self.wl_cmin_var.set(""),
                                    self.wl_cmax_var.set(""),
                                    self._wl_draw())).pack(side="left")
        ttk.Button(f, text="显示分布", width=11,
                   command=self._wl_draw).pack(anchor="w", padx=6,
                                               pady=(2, 5))

        f = ttk.LabelFrame(par, text=" 4. 选点 ")
        f.pack(fill="x", padx=4, pady=6)
        self.wl_sel_lbl = ttk.Label(f, text="在分布图上单击选点",
                                    foreground=MUTED, wraplength=380)
        self.wl_sel_lbl.pack(anchor="w", padx=6, pady=(5, 2))
        r = ttk.Frame(f)
        r.pack(fill="x", padx=6, pady=(0, 5))
        ttk.Button(r, text="清除", width=6,
                   command=self._wl_clear_sel).pack(side="left")
        ttk.Button(r, text="点时程/频谱", width=12,
                   command=self._wl_draw_point).pack(side="left", padx=3)

        f = ttk.LabelFrame(par, text=" 5. 点时程 / PSD / 时频 ")
        f.pack(fill="x", padx=4, pady=6)
        r = ttk.Frame(f)
        r.pack(fill="x", padx=6, pady=(5, 2))
        ttk.Label(r, text="窗").pack(side="left")
        self.wl_win_var = tk.StringVar(value="Hann")
        ttk.Combobox(r, textvariable=self.wl_win_var, width=8,
                     state="readonly",
                     values=["Hann", "Hamming", "Blackman", "矩形"]).pack(
            side="left", padx=2)
        ttk.Label(r, text="分块").pack(side="left", padx=(4, 0))
        self.wl_nseg_var = tk.StringVar(value="4")
        ttk.Entry(r, textvariable=self.wl_nseg_var, width=4).pack(
            side="left", padx=2)
        ttk.Label(r, text="重叠%").pack(side="left", padx=(4, 0))
        self.wl_ov_var = tk.StringVar(value="50")
        ttk.Entry(r, textvariable=self.wl_ov_var, width=4).pack(
            side="left", padx=2)
        r = ttk.Frame(f)
        r.pack(fill="x", padx=6, pady=2)
        ttk.Label(r, text="校正").pack(side="left")
        self.wl_dm_var = tk.StringVar(value="去均值")
        ttk.Combobox(r, textvariable=self.wl_dm_var, width=7,
                     state="readonly",
                     values=["去均值", "去趋势", "不去"]).pack(
            side="left", padx=2)
        ttk.Label(r, text="时频段长").pack(side="left", padx=(4, 0))
        self.wl_seg_var = tk.StringVar(value="128")
        ttk.Entry(r, textvariable=self.wl_seg_var, width=5).pack(
            side="left", padx=2)
        ttk.Label(r, text="重叠%").pack(side="left", padx=(4, 0))
        self.wl_sov_var = tk.StringVar(value="75")
        ttk.Entry(r, textvariable=self.wl_sov_var, width=4).pack(
            side="left", padx=2)
        r = ttk.Frame(f)
        r.pack(fill="x", padx=6, pady=2)
        ttk.Label(r, text="补零×").pack(side="left")
        self.wl_pad_var = tk.StringVar(value="1")
        ttk.Entry(r, textvariable=self.wl_pad_var, width=4).pack(
            side="left", padx=2)
        ttk.Label(r, text="PSD 上限").pack(side="left", padx=(6, 0))
        self.wl_fmax_var = tk.StringVar(value="0")
        ttk.Entry(r, textvariable=self.wl_fmax_var, width=6).pack(
            side="left", padx=2)
        ttk.Label(r, text="Hz（0=fs/2）", foreground=MUTED).pack(
            side="left")
        ttk.Button(f, text="应用并重画", width=11,
                   command=self._wl_draw_point).pack(anchor="w", padx=6,
                                                     pady=(2, 5))

        f = ttk.LabelFrame(par, text=" 6. 动画 ")
        f.pack(fill="x", padx=4, pady=6)
        r = ttk.Frame(f)
        r.pack(fill="x", padx=6, pady=(5, 2))
        ttk.Label(r, text="区域").pack(side="left")
        self.wl_anim_panel_var = tk.StringVar()
        self.wl_anim_cb = ttk.Combobox(
            r, textvariable=self.wl_anim_panel_var, width=24,
            state="readonly")
        self.wl_anim_cb.pack(side="left", padx=2)
        r = ttk.Frame(f)
        r.pack(fill="x", padx=6, pady=2)
        ttk.Label(r, text="fps").pack(side="left")
        self.wl_fps_var = tk.StringVar(value="12")
        ttk.Entry(r, textvariable=self.wl_fps_var, width=4).pack(
            side="left", padx=2)
        self.wl_loop_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(r, text="循环", variable=self.wl_loop_var).pack(
            side="left", padx=4)
        self.wl_play_btn = ttk.Button(r, text="播放", width=6,
                                      command=self._wl_play)
        self.wl_play_btn.pack(side="left", padx=3)
        ttk.Button(r, text="上一帧", width=7,
                   command=lambda: self._wl_step(-1)).pack(side="left")
        ttk.Button(r, text="下一帧", width=7,
                   command=lambda: self._wl_step(1)).pack(side="left",
                                                          padx=2)
        r = ttk.Frame(f)
        r.pack(fill="x", padx=6, pady=2)
        ttk.Label(r, text="GIF 帧数").pack(side="left")
        self.wl_gifn_var = tk.StringVar(value="40")
        ttk.Entry(r, textvariable=self.wl_gifn_var, width=5).pack(
            side="left", padx=2)
        ttk.Button(r, text="导出 GIF", width=9,
                   command=self._wl_gif).pack(side="left", padx=4)
        self.wl_anim_scale = ttk.Scale(
            f, from_=0, to=0, command=lambda v: self._wl_anim_show(
                int(float(v))))
        self.wl_anim_scale.pack(fill="x", padx=6, pady=(2, 5))
        self.wl_anim_lbl = ttk.Label(f, text="", foreground=MUTED)
        self.wl_anim_lbl.pack(anchor="w", padx=6, pady=(0, 5))

        f = ttk.LabelFrame(par, text=" 7. 导出 ")
        f.pack(fill="x", padx=4, pady=(6, 10))
        r = ttk.Frame(f)
        r.pack(fill="x", padx=6, pady=(5, 2))
        ttk.Button(r, text="当前图 PNG", width=11,
                   command=self._wl_png).pack(side="left")
        ttk.Button(r, text="壁面点表 CSV", width=12,
                   command=self._wl_csv_points).pack(side="left", padx=3)
        r = ttk.Frame(f)
        r.pack(fill="x", padx=6, pady=(2, 5))
        ttk.Button(r, text="点时程 CSV", width=11,
                   command=self._wl_csv_series).pack(side="left")
        ttk.Button(r, text="壁面 VTU", width=10,
                   command=self._wl_vtu).pack(side="left", padx=3)

        right = ttk.Frame(page)
        right.pack(side="left", fill="both", expand=True, pady=4)
        self.wl_nb = ttk.Notebook(right)
        self.wl_nb.pack(fill="both", expand=True)
        self.wl_fig_dist, self.wl_can_dist = self._fig_tab(
            self.wl_nb, "  壁面分布  ")
        self.wl_fig_pt, self.wl_can_pt = self._fig_tab(
            self.wl_nb, "  点时程 / 频谱  ")
        self.wl_fig_anim, self.wl_can_anim = self._fig_tab(
            self.wl_nb, "  瞬时动画  ")
        for fig, txt in ((self.wl_fig_dist, "读取 wall-p.h5 后显示六平面"),
                         (self.wl_fig_pt, "在分布图上单击选点"),
                         (self.wl_fig_anim, "选择区域后播放")):
            self._placeholder(fig, txt)
        self.wl_can_dist.mpl_connect("button_press_event", self._wl_click)
        self._wl_find_default()

    def _wl_find_default(self):
        cand = []
        for d in (getattr(self, "folder", ""), os.getcwd(),
                  os.path.dirname(os.path.abspath(__file__))):
            if d:
                cand.extend(sorted(glob.glob(os.path.join(d, "*.h5"))))
        if cand:
            self.wl_path_var.set(cand[0])

    def _wl_choose(self):
        p = filedialog.askopenfilename(
            title="选择 wall-p.h5", filetypes=[("HDF5", "*.h5"),
                                               ("所有文件", "*.*")])
        if p:
            self.wl_path_var.set(p)

    def _wl_load(self):
        if self._busy:
            return
        path = self.wl_path_var.get().strip()
        if not path or not os.path.isfile(path):
            messagebox.showinfo("提示", "先选择 wall-p.h5。")
            return
        import wall_gui as wg

        def fn():
            return wg.WallData(path, progress=lambda a, b: self._prog(
                0.02 + 0.5 * a, "读取壁压 %s" % b))
        self._run_async(fn, self._wl_loaded,
                        lambda tb: self._show_error("壁压读取失败", tb),
                        "读取壁压")

    def _wl_loaded(self, d):
        self._wl_data = d
        self.wl_info.configure(text=d.summary())
        vals = [p.label for p in d.panels]
        self.wl_anim_cb.configure(values=vals)
        if vals:
            self.wl_anim_panel_var.set(vals[0])
        self.wl_anim_scale.configure(to=max(0, d.nt - 1))
        self.wl_anim_scale.set(0)
        self._say("壁压已读取：%d 点 × %d 时次" % (d.npts, d.nt),
                  clear=False)
        # 优先读缓存，否则自动统计
        bands = self._wl_bands()
        st = d.load_stats(f0=_fnum(self.wl_f0_var.get(), 0) or None,
                          bands=bands)
        if st is not None:
            self._wl_stats_done(st)
        else:
            self._wl_stats()

    def _wl_bands(self):
        out = []
        for tok in self.wl_bands_var.get().replace(";", ",").split(","):
            tok = tok.strip()
            if not tok:
                continue
            try:
                a, b = tok.split("-")
                out.append((float(a), float(b)))
            except Exception:
                pass
        return out or None

    def _wl_stats(self):
        if self._busy or self._wl_data is None:
            return
        d = self._wl_data
        f0 = _fnum(self.wl_f0_var.get(), 0.0) or None
        bands = self._wl_bands()

        def fn():
            return d.compute_stats(
                f0=f0, bands=bands,
                progress=lambda a, b: self._prog(0.05 + 0.85 * a, b))
        self._run_async(fn, self._wl_stats_done,
                        lambda tb: self._show_error("壁压统计失败", tb),
                        "壁压统计")

    def _wl_stats_done(self, st):
        self._wl_stat = st
        d = self._wl_data
        self.wl_stat_lbl.configure(
            text="f0=%.2f Hz   N=%d   频带 %s"
                 % (st["f0"], st["nt"],
                    ",".join("%.0f–%.0f" % tuple(b) for b in st["bands"])))
        self._say("壁压统计完成：f0=%.2f Hz" % st["f0"], clear=False)
        # 自动选 RMS 最大点
        self._wl_sel = int(np.argmax(st["rms"]))
        self._wl_draw()
        self._wl_draw_point()

    def _wl_values(self):
        st = self._wl_stat
        if st is None:
            return None
        d = self._wl_data
        key = self.wl_var_var.get()
        if key == "p_rms":
            return np.asarray(st["rms"], float)
        if key == "p_rms_dB":
            return 20.0 * np.log10(np.maximum(st["rms"], 1e-30) / 2e-5)
        if key == "p_mean":
            return np.asarray(st["mean"], float) + d.p_ref
        if key.startswith("m") and key[1:].isdigit():
            i = int(key[1:]) - 1
            if 0 <= i < st["band"].shape[0]:
                return np.asarray(st["band"][i], float)
        if key == "amp":
            return np.asarray(st["amp"], float)
        if key == "phase":
            a = np.asarray(st["amp"], float)
            ph = np.asarray(st["phase"], float).copy()
            hi = np.percentile(a[np.isfinite(a)], 99.0) if np.any(
                np.isfinite(a)) else 0.0
            ph[a < 0.1 * hi] = np.nan
            return ph
        if key == "region":
            return np.asarray(d.region, float)
        return None

    def _wl_draw(self):
        if self._wl_data is None or self._wl_stat is None:
            return
        d = self._wl_data
        vals = self._wl_values()
        key = self.wl_var_var.get()
        if vals is None:
            return
        fig = self.wl_fig_dist
        fig.clf()
        n = len(d.panels)
        ncol = 3
        nrow = int(np.ceil(n / ncol))
        vmin = _fnum(self.wl_cmin_var.get(), None)
        vmax = _fnum(self.wl_cmax_var.get(), None)
        for k, pan in enumerate(d.panels):
            ax = fig.add_subplot(nrow, ncol, k + 1)
            self._clean_ax(ax)
            a = pan.binned(vals[pan.idx],
                           cat=(key == "region"))
            if key == "phase":
                vmn, vmx = -180, 180
            elif key == "region":
                vmn, vmx = 0, 4
            elif vmin is not None and vmax is not None and vmax > vmin:
                vmn, vmx = vmin, vmax
            else:
                x = a[np.isfinite(a)]
                if key in ("p_mean", "phase"):
                    hi = float(np.percentile(np.abs(x), 99.5))
                    vmn, vmx = -hi, hi
                else:
                    vmn = float(np.percentile(x, 0.5))
                    vmx = float(np.percentile(x, 99.5))
            im = ax.imshow(np.ma.masked_invalid(a), origin="lower",
                           aspect="auto", extent=pan.extent_mm(),
                           cmap=("twilight" if key == "phase" else
                                 self._mpl().CMAP_ABS),
                           vmin=vmn, vmax=vmx)
            pan.ax = ax
            ax.set_title(pan.label, fontsize=7)
            ax.tick_params(labelsize=6)
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02
                         ).ax.tick_params(labelsize=5)
        fig.suptitle("壁面 %s   f0=%.1f Hz   N=%d"
                     % (key, self._wl_stat["f0"], d.nt), fontsize=10)
        fig.tight_layout()
        self.wl_can_dist.draw_idle()

    def _wl_click(self, ev):
        d = self._wl_data
        if d is None or ev.inaxes is None:
            return
        for pan in d.panels:
            if pan.ax is ev.inaxes:
                q = np.array([[ev.xdata * 1e-3, ev.ydata * 1e-3]])
                dist, loc = pan.tree.query(q)
                gi = int(pan.idx[int(loc[0])])
                self._wl_sel = gi
                self._wl_draw_point()
                return

    def _wl_clear_sel(self):
        self._wl_sel = -1
        self.wl_sel_lbl.configure(text="在分布图上单击选点")

    def _wl_sel_info(self):
        d = self._wl_data
        if d is None or self._wl_sel < 0:
            return None
        i = int(np.clip(self._wl_sel, 0, d.npts - 1))
        st = self._wl_stat
        txt = ("点 %d   xyz=(%.1f, %.1f, %.1f) mm   面 %d   区域 %s"
               % (i, d.X[i, 0] * 1e3, d.X[i, 1] * 1e3,
                  d.X[i, 2] * 1e3, d.qidx[i] // 16,
                  {0: "其他", 1: "腔壁", 2: "前唇", 3: "后唇",
                   4: "口周围条"}.get(int(d.region[i]), "?")))
        if st is not None:
            txt += ("\np_mean=%.3g Pa   p_rms=%.3g Pa   amp(f0)=%.3g Pa"
                    % (st["mean"][i] + d.p_ref, st["rms"][i],
                       st["amp"][i]))
        return i, txt

    def _wl_draw_point(self):
        d = self._wl_data
        if d is None:
            return
        si = self._wl_sel_info()
        if si is None:
            self._placeholder(self.wl_fig_pt, "在左侧分布图上单击选点")
            self.wl_can_pt.draw_idle()
            return
        i, txt = si
        self.wl_sel_lbl.configure(text=txt)
        import wall_gui as wg
        p = d.read_series(i)
        t = (d.t - d.t[0]) * 1e3
        st = self._wl_stat
        if st is not None:
            p = p - st["mean"][i]
        nseg = int(max(1, _fnum(self.wl_nseg_var.get(), 4)))
        ov = float(np.clip(_fnum(self.wl_ov_var.get(), 50), 0, 95))
        pad = int(max(1, _fnum(self.wl_pad_var.get(), 1)))
        f, P, info = wg.psd_welch(
            p, d.fs, self.wl_win_var.get(), nseg, ov,
            self.wl_dm_var.get(), pad=pad)
        nperseg = int(max(8, _fnum(self.wl_seg_var.get(), 128)))
        nov = float(np.clip(_fnum(self.wl_sov_var.get(), 75), 0, 95))
        f2, tt, S = wg.short_time_psd(
            p, d.fs, nperseg, nov / 100.0, self.wl_win_var.get(),
            self.wl_dm_var.get())
        fig = self.wl_fig_pt
        fig.clf()
        ax1 = fig.add_subplot(3, 1, 1)
        self._clean_ax(ax1)
        ax1.plot(t, p, lw=0.8, color=C4[0])
        ax1.set_xlabel("t [ms]")
        ax1.set_ylabel("p′ [Pa]")
        ax1.set_title(txt.splitlines()[0], fontsize=8)
        ax2 = fig.add_subplot(3, 1, 2)
        self._clean_ax(ax2)
        L = 10 * np.log10(np.maximum(P, 1e-300) / 2e-5 ** 2)
        ax2.plot(f[1:], L[1:], lw=0.8, color=C4[1])
        fm = _fnum(self.wl_fmax_var.get(), 0.0)
        ax2.set_xlim(20, min(d.fs / 2, fm) if fm > 0 else d.fs / 2)
        ax2.set_xscale("log")
        ax2.set_xlabel("f [Hz]")
        ax2.set_ylabel("PSD [dB re 20 µPa²/Hz]")
        ax2.set_title("%s 窗，%d 段，df=%.2f Hz"
                      % (self.wl_win_var.get(), info["nseg"], info["df"]),
                      fontsize=8)
        ax3 = fig.add_subplot(3, 1, 3)
        self._clean_ax(ax3)
        if S.size:
            SdB = 10 * np.log10(np.maximum(S, 1e-300) / 2e-5 ** 2)
            im = ax3.pcolormesh(tt * 1e3, f2, SdB, shading="auto",
                                cmap=self._mpl().CMAP_ABS,
                                vmin=np.percentile(SdB, 5),
                                vmax=np.percentile(SdB, 99.5))
            fig.colorbar(im, ax=ax3, fraction=0.046, pad=0.02,
                         label="dB")
        ax3.set_ylim(0, min(d.fs / 2, 5000))
        ax3.set_xlabel("t [ms]")
        ax3.set_ylabel("f [Hz]")
        ax3.set_title("时频", fontsize=8)
        fig.tight_layout()
        self.wl_can_pt.draw_idle()

    def _wl_anim_panel(self):
        d = self._wl_data
        lab = self.wl_anim_panel_var.get()
        for p in d.panels:
            if p.label == lab:
                return p
        return d.panels[0] if d.panels else None

    def _wl_anim_show(self, k):
        if getattr(self, "_wl_anim_guard", False):
            return
        d = self._wl_data
        if d is None:
            return
        pan = self._wl_anim_panel()
        if pan is None:
            return
        self._wl_anim_guard = True
        try:
            k = int(np.clip(k, 0, d.nt - 1))
            self._wl_anim_k = k
            raw = d.read_frame(k)
            st = self._wl_stat
            a = raw - (st["mean"] if st is not None else raw.mean())
            a = pan.binned(a[pan.idx])
            if st is not None and np.asarray(st["rms"]).ndim > 0:
                hi = 2.5 * float(np.percentile(
                    np.asarray(st["rms"])[pan.idx], 99))
            else:
                hi = 3.0 * float(np.nanstd(a))
            hi = hi if hi > 0 else 1.0
            fig = self.wl_fig_anim
            fig.clf()
            ax = fig.add_subplot(111)
            self._clean_ax(ax)
            im = ax.imshow(np.ma.masked_invalid(a), origin="lower",
                           aspect="auto", extent=pan.extent_mm(),
                           cmap=self._mpl().CMAP_SIGNED, vmin=-hi,
                           vmax=hi)
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02,
                         label="p′ [Pa]")
            ax.set_title("%s   帧 %d/%d   t=%.4f s"
                         % (pan.label, k + 1, d.nt, d.t[k]), fontsize=9)
            fig.tight_layout()
            self.wl_can_anim.draw_idle()
            self.wl_anim_scale.set(k)
            self.wl_anim_lbl.configure(text="帧 %d/%d" % (k + 1, d.nt))
        finally:
            self._wl_anim_guard = False

    def _wl_play(self):
        if self._wl_data is None:
            return
        self._wl_play = not self._wl_play
        self.wl_play_btn.configure(
            text="暂停" if self._wl_play else "播放")
        if self._wl_play:
            if self._wl_after is not None:
                try:
                    self.after_cancel(self._wl_after)
                except Exception:
                    pass

            def tick():
                if not self._wl_play or self._wl_data is None:
                    self._wl_after = None
                    return
                k = getattr(self, "_wl_anim_k", 0) + 1
                if k >= self._wl_data.nt:
                    if not self.wl_loop_var.get():
                        self._wl_play = False
                        self.wl_play_btn.configure(text="播放")
                        self._wl_after = None
                        return
                    k = 0
                self._wl_anim_show(k)
                fps = max(1.0, _fnum(self.wl_fps_var.get(), 12))
                self._wl_after = self.after(int(1000.0 / fps), tick)
            self._wl_after = self.after(1, tick)

    def _wl_step(self, dd):
        if self._wl_data is None:
            return
        self._wl_play = False
        self.wl_play_btn.configure(text="播放")
        self._wl_anim_show(getattr(self, "_wl_anim_k", 0) + dd)

    def _wl_gif(self):
        d = self._wl_data
        if d is None:
            return
        pan = self._wl_anim_panel()
        if pan is None:
            return
        p = filedialog.asksaveasfilename(
            defaultextension=".gif", initialfile="wall_anim.gif",
            filetypes=[("GIF", "*.gif")])
        if not p:
            return
        try:
            from PIL import Image
        except Exception:
            messagebox.showwarning("GIF", "需要 Pillow。")
            return
        sa = self._mpl()
        n = int(np.clip(_fnum(self.wl_gifn_var.get(), 40), 2, min(300,
                                                                  d.nt)))
        idx = np.linspace(0, d.nt - 1, n).round().astype(int)
        st = self._wl_stat
        ims = []
        for j, k in enumerate(idx):
            raw = d.read_frame(k)
            a = raw - (st["mean"] if st is not None else raw.mean())
            a = pan.binned(a[pan.idx])
            if st is not None and np.asarray(st["rms"]).ndim > 0:
                hi = 2.5 * float(np.percentile(
                    np.asarray(st["rms"])[pan.idx], 99))
            else:
                hi = 3.0 * float(np.nanstd(a))
            fig = sa.Figure(figsize=(6.4, 4.6), dpi=100, facecolor=sa.SURF)
            ax = fig.add_subplot(111)
            self._clean_ax(ax)
            im = ax.imshow(np.ma.masked_invalid(a), origin="lower",
                           aspect="auto", extent=pan.extent_mm(),
                           cmap=sa.CMAP_SIGNED, vmin=-hi, vmax=hi)
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
            ax.set_title("%s  t=%.4f s" % (pan.label, d.t[k]), fontsize=9)
            fig.tight_layout()
            fig.canvas.draw()
            ims.append(Image.fromarray(
                np.asarray(fig.canvas.buffer_rgba())).convert("RGB"))
            self._prog((j + 1) / n, "GIF %d/%d" % (j + 1, n))
        ims[0].save(p, save_all=True, append_images=ims[1:],
                    duration=int(1000.0 / max(1.0,
                                              _fnum(self.wl_fps_var.get(),
                                                    12))), loop=0)
        self._say("已保存 %s" % p, clear=False)

    def _wl_png(self):
        i = self.wl_nb.index(self.wl_nb.select())
        fig = [self.wl_fig_dist, self.wl_fig_pt, self.wl_fig_anim][i]
        self._save_fig(fig, "wall_%d.png" % i, 180)

    def _wl_csv_points(self):
        d = self._wl_data
        st = self._wl_stat
        if d is None or st is None:
            return
        p = filedialog.asksaveasfilename(
            defaultextension=".csv", initialfile="wall_points.csv",
            filetypes=[("CSV", "*.csv")])
        if not p:
            return
        cols = [d.X[:, 0], d.X[:, 1], d.X[:, 2]]
        hdr = ["x_m", "y_m", "z_m"]
        for nm, a in (("dA", d.dA), ("region", d.region),
                      ("p_mean", st["mean"] + d.p_ref),
                      ("p_rms", st["rms"]),
                      ("p_rms_dB", 20 * np.log10(
                          np.maximum(st["rms"], 1e-30) / 2e-5)),
                      ("amp_f0", st["amp"]), ("phase_f0", st["phase"])):
            cols.append(a)
            hdr.append(nm)
        for i in range(st["band"].shape[0]):
            cols.append(st["band"][i])
            hdr.append("m%d" % (i + 1))
        with open(p, "w", encoding="utf-8", newline="\n") as fh:
            fh.write("# f0=%.6f Hz  p_ref=%.6g Pa\n" % (st["f0"], d.p_ref))
            fh.write(",".join(hdr) + "\n")
            np.savetxt(fh, np.column_stack(cols), delimiter=",",
                       fmt="%.9g", comments="")
        self._say("已保存 %s" % p, clear=False)

    def _wl_csv_series(self):
        d = self._wl_data
        if d is None or self._wl_sel < 0:
            messagebox.showinfo("提示", "先选点。")
            return
        p = filedialog.asksaveasfilename(
            defaultextension=".csv", initialfile="wall_point.csv",
            filetypes=[("CSV", "*.csv")])
        if not p:
            return
        i = int(np.clip(self._wl_sel, 0, d.npts - 1))
        x = d.read_series(i)
        st = self._wl_stat
        if st is not None:
            x = x - st["mean"][i]
        with open(p, "w", encoding="utf-8", newline="\n") as fh:
            fh.write("t_s,p_pa\n")
            np.savetxt(fh, np.column_stack([d.t, x]), delimiter=",",
                       fmt="%.9g", comments="")
        self._say("已保存 %s" % p, clear=False)

    def _wl_vtu(self):
        d = self._wl_data
        st = self._wl_stat
        if d is None or st is None:
            return
        import wall_gui as wg
        p = filedialog.asksaveasfilename(
            defaultextension=".vtu", initialfile="wall.vtu",
            filetypes=[("VTU", "*.vtu")])
        if not p:
            return
        try:
            xyz, quads = wg.face_quads(d.X, d.dA)
            fields = dict(p_mean=st["mean"] + d.p_ref, p_rms=st["rms"],
                          p_rms_dB=20 * np.log10(
                              np.maximum(st["rms"], 1e-12) / 2e-5),
                          amp_f0=st["amp"], phase_f0=st["phase"],
                          region=d.region.astype(np.float32))
            for i in range(st["band"].shape[0]):
                fields["m%d_rms" % (i + 1)] = st["band"][i]
            n, m = wg.write_vtu(p, xyz, quads, fields, "wall")
            self._say("已保存 %s（%d 点，%d 面）" % (p, n, m), clear=False)
        except Exception:
            self._show_error("壁面 VTU 失败", traceback.format_exc(limit=4))

    # ================================================================ 模型页
    def _md_core(self):
        import model_core
        return model_core

    def _page_model(self):
        page = ttk.Frame(self.nb)
        self.nb.add(page, text="  ⑩ 动力学模型  ")
        left = self._mpl().ScrollFrame(page, width=430)
        left.pack(side="left", fill="y", padx=(4, 6), pady=4)
        par = left.inner

        def sec(text):
            lf = ttk.LabelFrame(par, text=text)
            lf.pack(fill="x", padx=4, pady=(5, 3))
            return lf

        def row(lf, label, var, unit="", width=10):
            r = ttk.Frame(lf)
            r.pack(fill="x", padx=6, pady=1)
            ttk.Label(r, text=label, width=17).pack(side="left")
            ttk.Entry(r, textvariable=var, width=width).pack(
                side="left", padx=2)
            if unit:
                ttk.Label(r, text=unit, foreground=MUTED).pack(side="left")

        self.md_u_var = tk.StringVar(value="36")
        self.md_c_var = tk.StringVar(value="343")
        self.md_L_var = tk.StringVar(value="120")
        self.md_W_var = tk.StringVar(value="30")
        self.md_rho_var = tk.StringVar(value="1.2")
        self.md_fe_var = tk.StringVar(value="554.9")
        self.md_Q_var = tk.StringVar(value="150")
        self.md_kappa_var = tk.StringVar(value="0.60")
        self.md_St_var = tk.StringVar(value="0.40")
        self.md_mode_var = tk.StringVar(value="1")
        self.md_sig_var = tk.StringVar(value="-50")
        self.md_beta_var = tk.StringVar(value="1e-2")
        self.md_Ke_var = tk.StringVar(value="1.0")
        self.md_G_var = tk.StringVar(value="auto")
        self.md_eps_var = tk.StringVar(value="0.30")
        self.md_phir_var = tk.StringVar(value="0")
        self.md_phie_var = tk.StringVar(value="0")
        self.md_edge_var = tk.BooleanVar(value=False)
        self.md_n_var = tk.StringVar(value="自动")
        self.md_u1_var = tk.StringVar(value="20")
        self.md_u2_var = tk.StringVar(value="70")
        self.md_nu_var = tk.StringVar(value="21")
        self.md_T_var = tk.StringVar(value="0.30")
        self.md_dt_var = tk.StringVar(value="2e-5")
        self.md_ptgt_var = tk.StringVar(value="120")
        self.md_np_var = tk.StringVar(value="0")
        self.md_na_var = tk.StringVar(value="0")
        self.md_nsig_var = tk.StringVar(value="0")
        self.md_seed_var = tk.StringVar(value="0")
        self.md_cal_var = tk.BooleanVar(value=True)
        self.md_tc_var = tk.StringVar(value="0.006")
        self.md_uc_var = tk.StringVar(value="20")
        self.md_h_var = tk.StringVar(value="15")
        self.md_wv_var = tk.StringVar(value="1.5")
        self.md_deriv_var = tk.BooleanVar(value=True)
        self.md_f0x_var = tk.StringVar(value="554.9")
        self.md_Ux_var = tk.StringVar(value="36")
        self.md_Lx_var = tk.StringVar(value="120")
        self.md_kx_var = tk.StringVar(value="0.60")
        self.md_fex_var = tk.StringVar(value="554.9")
        self.md_Qx_var = tk.StringVar(value="150")
        self.md_pU_var = tk.StringVar(value="74")
        self.md_pL_var = tk.StringVar(value="250")
        self.md_pW_var = tk.StringVar(value="30")
        self.md_pc_var = tk.StringVar(value="345")
        self.md_pmode_var = tk.StringVar(value="3")
        self.md_palpha_var = tk.StringVar(value="40")

        lf = sec(" 1. 工况 / 腔体 ")
        row(lf, "U∞", self.md_u_var, "m/s")
        row(lf, "c", self.md_c_var, "m/s")
        row(lf, "L（腔深/口长）", self.md_L_var, "mm")
        row(lf, "W（口部展向）", self.md_W_var, "mm")
        row(lf, "ρ", self.md_rho_var, "kg/m³")
        row(lf, "f_e（未耦合）", self.md_fe_var, "Hz")
        row(lf, "Q（腔体）", self.md_Q_var)
        row(lf, "κ=U_c/U∞", self.md_kappa_var)
        row(lf, "St_s=f_s W/U", self.md_St_var)
        row(lf, "声模态阶数", self.md_mode_var)

        lf = sec(" 2. 两端口模型 ")
        row(lf, "σ_s", self.md_sig_var, "rad/s")
        row(lf, "β_s", self.md_beta_var)
        row(lf, "K_e", self.md_Ke_var)
        row(lf, "G=K_eK_r", self.md_G_var)
        row(lf, "ε", self.md_eps_var)
        row(lf, "φ_r", self.md_phir_var, "deg")
        row(lf, "φ_e", self.md_phie_var, "deg")
        ttk.Checkbutton(lf, text="边缘源 ∝ da/dt（+90°）",
                        variable=self.md_edge_var).pack(
            anchor="w", padx=6, pady=2)
        r = ttk.Frame(lf)
        r.pack(fill="x", padx=6, pady=(0, 5))
        ttk.Label(r, text="分支 n", width=17).pack(side="left")
        ttk.Combobox(r, textvariable=self.md_n_var, width=8,
                     values=["自动"] + [str(i) for i in range(1, 9)],
                     state="readonly").pack(side="left")
        for txt, cmd in (("线性根 / 稳定性", self._md_linear),
                         ("扫描 U", self._md_sweep),
                         ("时域仿真", self._md_time),
                         ("涡—边缘相位", self._md_vortex)):
            ttk.Button(lf, text=txt, command=cmd).pack(
                fill="x", padx=6, pady=2)

        lf = sec(" 3. 扫描 U ")
        row(lf, "U 从", self.md_u1_var, "m/s")
        row(lf, "到", self.md_u2_var, "m/s")
        row(lf, "点数", self.md_nu_var)

        lf = sec(" 4. 时域 ")
        row(lf, "T", self.md_T_var, "s")
        row(lf, "dt", self.md_dt_var, "s")
        row(lf, "目标 p_rms", self.md_ptgt_var, "Pa")
        row(lf, "加性噪声 p", self.md_np_var)
        row(lf, "加性噪声 a", self.md_na_var)
        row(lf, "σ_s 乘性噪声", self.md_nsig_var, "rad/s")
        row(lf, "seed", self.md_seed_var)
        ttk.Checkbutton(lf, text="按目标幅值标定 β_s",
                        variable=self.md_cal_var).pack(
            anchor="w", padx=6, pady=(0, 5))

        lf = sec(" 5. 涡—边缘 ")
        row(lf, "t_c（最近距离）", self.md_tc_var, "s")
        row(lf, "U_c", self.md_uc_var, "m/s")
        row(lf, "h（横向偏置）", self.md_h_var, "mm")
        row(lf, "涡宽", self.md_wv_var, "ms")
        ttk.Checkbutton(lf, text="边缘力取 dF/dt",
                        variable=self.md_deriv_var).pack(
            anchor="w", padx=6, pady=(0, 5))

        lf = sec(" 6. 参数提取 ")
        row(lf, "f0（耦合音调）", self.md_f0x_var, "Hz")
        row(lf, "U∞", self.md_Ux_var, "m/s")
        row(lf, "L", self.md_Lx_var, "mm")
        row(lf, "κ", self.md_kx_var)
        row(lf, "f_e", self.md_fex_var, "Hz")
        row(lf, "Q", self.md_Qx_var)
        ttk.Button(lf, text="导入 Alpha NPZ…",
                   command=self._md_load_alpha).pack(
            anchor="w", padx=6, pady=2)
        ttk.Button(lf, text="计算提取参数",
                   command=self._md_extract).pack(
            anchor="w", padx=6, pady=2)
        ttk.Button(lf, text="把提取值填入模型",
                   command=self._md_apply_extract).pack(
            anchor="w", padx=6, pady=(2, 5))

        lf = sec(" 7. 文献双振子（JFM 2021） ")
        row(lf, "U", self.md_pU_var, "m/s")
        row(lf, "L", self.md_pL_var, "mm")
        row(lf, "W", self.md_pW_var, "mm")
        row(lf, "c", self.md_pc_var, "m/s")
        row(lf, "mode", self.md_pmode_var)
        row(lf, "α（=ω_a/2Q）", self.md_palpha_var, "rad/s")
        ttk.Button(lf, text="计算文献图",
                   command=self._md_paper).pack(
            anchor="w", padx=6, pady=(2, 5))

        lf = sec(" 8. Liu f_np 复现（D=120） ")
        ttk.Label(lf, text="固定：L=80 mm, W=80 mm, f_e=585 Hz, κ=0.61；"
                           "按 U∞ 自动选 n_p",
                  foreground=MUTED, wraplength=400,
                  justify="left").pack(anchor="w", padx=6, pady=3)
        ttk.Button(lf, text="载入当前 U 的模态参数",
                   command=self._md_liu_preset).pack(
            anchor="w", padx=6, pady=2)
        ttk.Button(lf, text="计算 f_np(U) 曲线",
                   command=self._md_liu).pack(
            anchor="w", padx=6, pady=(2, 5))

        ttk.Label(par, text="两端口模型给频率/相位/增长率/定性幅值；"
                            "定量声压仍用 Howe/MPT/LES。",
                  foreground=MUTED, wraplength=400,
                  justify="left").pack(anchor="w", padx=6, pady=(2, 8))

        right = ttk.Frame(page)
        right.pack(side="left", fill="both", expand=True, pady=4)
        self.md_nb = ttk.Notebook(right)
        self.md_nb.pack(fill="both", expand=True)
        names = ["  稳定性/根轨迹  ", "  锁频与 α  ", "  时域/极限环  ",
                 "  涡—边缘相位  ", "  参数提取  ", "  文献双振子  ",
                 "  Liu f_np 复现  ", "  说明  "]
        self.md_figs = []
        self.md_cans = []
        for nm in names[:-1]:
            fig, can = self._fig_tab(self.md_nb, nm)
            self._placeholder(fig, "待计算")
            self.md_figs.append(fig)
            self.md_cans.append(can)
        helpf = ttk.Frame(self.md_nb)
        self.md_nb.add(helpf, text=names[-1])
        txt = tk.Text(helpf, wrap="word", relief="flat", background=SURF,
                      foreground=INK2, font=("Microsoft YaHei", 10),
                      padx=14, pady=12)
        txt.pack(fill="both", expand=True)
        txt.insert("end", self._md_help())
        txt.configure(state="disabled")
        self.md_info = ttk.Label(par, text="", foreground=INK2,
                                 wraplength=400, justify="left")
        self.md_info.pack(anchor="w", padx=6, pady=(2, 6))

    @staticmethod
    def _md_help():
        return """深腔流声耦合动力学模型
================================
A. 文献双振子（Bourquard et al., JFM 909 (2021) A19）
   u''+2αu'+ω_a²u = -γp'
   p''+2βp'+ω_r²p = μu'+σu
   非线性 d=d1+d2|p|, m=m1+m3p²，得到 Hopf、极限环、噪声间歇。

B. 两端口 + 延迟（主模型）
   腔体：p''+(ω_e/Q)p'+ω_e²p = S_e
   剪切层：a'=[σ_s+iω_s-β_s|a|²]a + S_r
   S_r=K_r ω_e p(t-τ_r)/(ρc)e^{iφ_r}
   S_e=ρc ω_e² K_e a(t-τ_e)e^{iφ_e}（勾选导数时 ×iω/ω_e）
   τ_e=L/(κU∞), τ_r=L/c, G=K_eK_r
   闭环：(ω_e²-λ²+iλω_e/Q)(λ-σ_s-iω_s)
          = (G/2)ω_e³(λ/ω_e)^q e^{i(φ_r+φ_e)}e^{-λτ}
   α=n-R_d 是锁频后的分数相位；γ=n/R_d-1 是失谐写法。

参数怎么取
  f_e：未耦合腔体声共振（不要用耦合后的音调）。
  Q：腔体品质因数；深腔高 Q 取 100–300。
  κ：Alpha 模块的 ω_z/v 模态拟合值，取下游发展段。
  σ_s：剪切层线性增长率（负值稳定）。
  β_s：饱和系数；勾选后按目标 p_rms 标定。
  G：环路增益；auto=G_crit(1+ε)。
  φ_r/φ_e：由 Alpha 的 φ_rec/边缘力相位或实验标定。

Liu f_np
  R_d=f_e/f_a, n_p=round(R_d), γ_np=n_p/R_d-1,
  f_np=f_a(n_p-γ_np)。逐模态参数表只对 D=120/L=80/W=80/
  f_e=585/κ=0.61 有效；Q 为有效阻尼，不是纯声学 Q。

注意
  单模态集中参数；不含空间模态形状，不给定量声压。
  α 跨 n 分支会跳 1；比较时固定 n 或固定参考。
"""

    @staticmethod
    def _md_num(var, default=None):
        s = var.get().strip()
        if not s:
            if default is None:
                raise ValueError("空值")
            return float(default)
        return float(s)

    def _md_read_delay(self):
        mc = self._md_core()
        U = self._md_num(self.md_u_var)
        c = self._md_num(self.md_c_var)
        L = self._md_num(self.md_L_var) * 1e-3
        W = self._md_num(self.md_W_var) * 1e-3
        rho = self._md_num(self.md_rho_var)
        fe = self._md_num(self.md_fe_var)
        Q = self._md_num(self.md_Q_var)
        kap = self._md_num(self.md_kappa_var)
        St = self._md_num(self.md_St_var)
        sig = self._md_num(self.md_sig_var)
        beta = self._md_num(self.md_beta_var)
        Ke = self._md_num(self.md_Ke_var)
        eps = self._md_num(self.md_eps_var)
        phr = np.deg2rad(self._md_num(self.md_phir_var))
        phe = np.deg2rad(self._md_num(self.md_phie_var))
        nsel = None if self.md_n_var.get().startswith("自动") else \
            int(self.md_n_var.get())
        p = mc.delayed_params(
            f_e=fe, Q=Q, L=L, c=c, U=U, kappa=kap, St_s=St, W=W,
            rho=rho, sigma_s=sig, beta_s=beta, K_e=Ke, phi_r=phr,
            phi_e=phe, edge_deriv=bool(self.md_edge_var.get()))
        gtxt = self.md_G_var.get().strip().lower()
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
        branches = mc.delayed_critical_gain(p)
        if b is None and branches:
            b = min(branches, key=lambda d: abs(d["f"] - fe))
        return p, branches, b

    def _md_linear(self):
        if self._busy:
            return
        mc = self._md_core()
        try:
            p, branches, b = self._md_read_delay()
        except Exception as e:
            messagebox.showwarning("参数", str(e))
            return
        d = self._md

        def fn():
            roots = mc.delayed_roots(p, nscan=1800)
            root = mc.delayed_dominant(p, nscan=1400)
            pb = mc.delayed_phase_budget(p, root) if root is not None else None
            return dict(p=p, branches=branches, branch=b, roots=roots,
                        root=root, pb=pb)
        self._run_async(
            fn, lambda r: self._md_linear_done(r),
            lambda tb: self._show_error("线性根失败", tb), "线性根")

    def _md_linear_done(self, r):
        self._md.update(r)
        self._md_draw_stability(0)
        self._md_draw_sweep(1)
        p, root, pb, b = r["p"], r["root"], r["pb"], r["branch"]
        if root is None:
            self.md_info.configure(text="没有找到闭环根。")
            return
        self.md_info.configure(text=(
            "G=%.4g（G_crit=%.4g, n=%s）｜根 f=%.1f Hz，growth=%.2f 1/s"
            "｜φ_extra=%.1f°, α=%.3f, R_d=%.3f, n=%d, γ=%.3f"
            % (p["G"], (b["G"] if b else np.nan),
               (b["n"] if b else "?"), root.imag / TWOPI, root.real,
               np.rad2deg(pb["phi_extra"]), pb["alpha"], pb["Rd"],
               pb["n"], pb["gamma"])))
        self._say("根：f=%.2f Hz，growth=%.2f，α=%.3f"
                  % (root.imag / TWOPI, root.real, pb["alpha"]),
                  clear=False)

    def _md_prep(self, fig, nr=1, nc=1):
        fig.clf()
        axs = []
        for i in range(nr * nc):
            ax = fig.add_subplot(nr, nc, i + 1)
            self._clean_ax(ax)
            axs.append(ax)
        return axs

    def _md_draw_stability(self, idx):
        if "roots" not in self._md:
            return
        fig = self.md_figs[idx]
        ax1, ax2 = self._md_prep(fig, 1, 2)
        roots = self._md.get("roots") or []
        if roots:
            ax1.scatter([z.real for z in roots],
                        [z.imag / TWOPI for z in roots],
                        s=24, c=C4[0])
            r = self._md.get("root")
            if r is not None:
                ax1.scatter([r.real], [r.imag / TWOPI], s=110,
                            marker="*", c=C4[1])
        ax1.axvline(0, color=MUTED, ls="--", lw=1)
        ax1.set_xlabel("growth Re λ [1/s]")
        ax1.set_ylabel("f [Hz]")
        ax1.set_title("闭环复本征值", fontsize=9)
        br = self._md.get("branches") or []
        if br:
            ax2.semilogy([b["G"] for b in br], [b["f"] for b in br],
                         "o-", color=C4[2], ms=4)
            for b in br:
                ax2.annotate("n=%d" % b["n"], (b["G"], b["f"]),
                             xytext=(4, 4), textcoords="offset points",
                             fontsize=7)
            b = self._md.get("branch")
            if b:
                ax2.scatter([b["G"]], [b["f"]], s=90, marker="*",
                            c=C4[1])
            ax2.set_xlabel("G_crit")
            ax2.set_ylabel("分支 f [Hz]")
            ax2.set_title("相位分支与临界增益", fontsize=9)
        fig.tight_layout()
        self.md_cans[idx].draw_idle()

    def _md_draw_sweep(self, idx):
        fig = self.md_figs[idx]
        axs = self._md_prep(fig, 2, 2)
        bm = self._md.get("bmap")
        if bm is not None and len(bm.get("U", [])):
            U, f, nn = bm["U"], bm["f"], bm["n"]
            axs[0].scatter(U, f, c=nn, cmap="tab10", s=18)
            axs[0].set_xlabel("U∞ [m/s]")
            axs[0].set_ylabel("f [Hz]")
            axs[0].set_title("相位分支图（颜色=n）", fontsize=9)
            aa = self._md_core().wrap_pi(bm["alpha"])
            axs[1].scatter(U, aa, c=nn, cmap="tab10", s=16)
            axs[1].axhline(0, color=MUTED, lw=0.8)
            axs[1].set_xlabel("U∞ [m/s]")
            axs[1].set_ylabel("α（周期）")
            axs[1].set_title("Rossiter α", fontsize=9)
            axs[2].scatter(U, bm["gamma"], c=nn, cmap="tab10", s=16)
            axs[2].axhline(0, color=MUTED, lw=0.8)
            axs[2].set_xlabel("U∞ [m/s]")
            axs[2].set_ylabel("γ")
            axs[2].set_title("失谐 γ", fontsize=9)
        else:
            axs[0].text(0.5, 0.5, "点『扫描 U』", transform=axs[0].transAxes,
                        ha="center", va="center", color=MUTED)
            axs[0].set_axis_off()
        pb = self._md.get("pb")
        if pb is not None:
            names = ["φ_c", "φ_s", "φ_r", "φ_e", "φ_d", "φ_prop"]
            mk = self._md_core()
            vals = [np.rad2deg(mk.wrap_rad(pb[k])) for k in
                    ("phi_c", "phi_s", "phi_r", "phi_e", "phi_d",
                     "phi_prop")]
            axs[3].bar(names, vals, color=C4)
            axs[3].axhline(0, color=INK2, lw=0.8)
            axs[3].set_ylabel("deg")
            axs[3].set_title("环路相位预算", fontsize=9)
        fig.tight_layout()
        self.md_cans[idx].draw_idle()

    def _md_sweep(self):
        if self._busy:
            return
        mc = self._md_core()
        try:
            p, _, _ = self._md_read_delay()
            Us = np.linspace(self._md_num(self.md_u1_var),
                             self._md_num(self.md_u2_var),
                             max(3, int(self._md_num(self.md_nu_var))))
        except Exception as e:
            messagebox.showwarning("参数", str(e))
            return

        def fn():
            return mc.branch_map(p, Us)
        self._run_async(
            fn, lambda bm: (self._md.update(bmap=bm, p=p),
                            self._md_draw_sweep(1),
                            self._say("扫描 U 完成", clear=False)),
            lambda tb: self._show_error("扫描失败", tb), "扫描 U")

    def _md_time(self):
        if self._busy:
            return
        mc = self._md_core()
        try:
            p, _, _ = self._md_read_delay()
            T = self._md_num(self.md_T_var)
            dt = self._md_num(self.md_dt_var)
            tgt = self._md_num(self.md_ptgt_var)
            args = dict(T=T, dt=dt,
                        seed=int(self._md_num(self.md_seed_var)),
                        noise_p=self._md_num(self.md_np_var),
                        noise_a=self._md_num(self.md_na_var),
                        sigma_noise=self._md_num(self.md_nsig_var),
                        target_p=(tgt if tgt > 0 else None),
                        calibrate=bool(self.md_cal_var.get()))
        except Exception as e:
            messagebox.showwarning("参数", str(e))
            return

        def fn():
            return mc.delayed_simulate(p, **args)
        self._run_async(
            fn, lambda sim: self._md_time_done(sim, p),
            lambda tb: self._show_error("时域失败", tb), "时域")

    def _md_time_done(self, sim, p):
        mc = self._md_core()
        self._md.update(sim=sim, p=p)
        fig = self.md_figs[2]
        axs = self._md_prep(fig, 3, 1)
        t = sim["t"]
        axs[0].plot(t, sim["p"], color=C4[0], lw=0.8, label="p(t)")
        axs[0].plot(t, sim["env"], color=C4[1], lw=1.2, label="包络")
        axs[0].plot(t, -sim["env"], color=C4[1], lw=1.2)
        axs[0].set_xlabel("t [s]")
        axs[0].set_ylabel("p [Pa]")
        axs[0].legend(fontsize=7, frameon=False)
        fs = 1.0 / sim["dt"]
        f, S = mc.welch(sim["p"], fs=fs,
                        nperseg=min(8192, max(64, len(t) // 4)))
        axs[1].semilogy(f, S + 1e-30, color=C4[0], lw=0.8)
        axs[1].axvline(p["f_e"], color=MUTED, ls="--", lw=1,
                       label="f_e")
        axs[1].set_xlim(0, min(fs / 2, 3 * p["f_e"]))
        axs[1].set_xlabel("f [Hz]")
        axs[1].set_ylabel("PSD")
        axs[1].legend(fontsize=7, frameon=False)
        axs[2].plot(t, np.abs(sim["a"]), color=C4[2], lw=0.8,
                    label="|a(t)|")
        axs[2].plot(t, sim["env_a"], color=C4[3], lw=1.0,
                    label="|a| 包络")
        axs[2].set_xlabel("t [s]")
        axs[2].set_ylabel("|a|")
        axs[2].legend(fontsize=7, frameon=False)
        fig.tight_layout()
        self.md_cans[2].draw_idle()
        self.md_info.configure(
            text="p_rms=%.1f Pa（目标 %.1f），β_s=%.3e，a_rms=%.3e"
                 % (sim["p_rms"], _fnum(self.md_ptgt_var.get(), 0),
                    sim["beta_s"], sim["a_rms"]))
        self._say("时域：p_rms=%.1f Pa" % sim["p_rms"], clear=False)

    def _md_vortex(self):
        if self._busy:
            return
        mc = self._md_core()
        try:
            fe = self._md_num(self.md_fe_var)
            Q = self._md_num(self.md_Q_var)
            tc = self._md_num(self.md_tc_var)
            Uc = self._md_num(self.md_uc_var)
            h = self._md_num(self.md_h_var) * 1e-3
            w = self._md_num(self.md_wv_var) * 1e-3
            L = self._md_num(self.md_L_var) * 1e-3
            tmax = max(2.2 * tc, tc + 0.01)
            t = np.linspace(0, tmax, 2401)
            vr = mc.vortex_radiation(
                t, tc=tc, f_e=fe, Q=Q, Uc=Uc, L=L, h=h, width=w,
                edge_deriv=bool(self.md_deriv_var.get()))
        except Exception as e:
            messagebox.showwarning("涡相位失败", str(e))
            return
        self._md["vr"] = vr
        fig = self.md_figs[3]
        axs = self._md_prep(fig, 3, 1)
        t = vr["t"]
        axs[0].plot(t * 1e3, vr["dist"] * 1e3, color=C4[0], lw=1.3)
        axs[0].axvline(vr["tc"] * 1e3, color=MUTED, ls="--", lw=1)
        axs[0].set_ylabel("距离 [mm]")
        axs[1].plot(t * 1e3, vr["F"], color=C4[2], lw=1.1, label="F(t)")
        axs[1].plot(t * 1e3, vr["S"] / max(np.max(np.abs(vr["S"])),
                                          1e-30), color=C4[1], lw=1.0,
                    label="dF/dt")
        axs[1].axvline(vr["tc"] * 1e3, color=MUTED, ls="--", lw=1)
        axs[1].legend(fontsize=7, frameon=False)
        axs[2].plot(t * 1e3, vr["p_far"], color=C4[0], lw=1.3)
        axs[2].axvline(vr["tc"] * 1e3, color=MUTED, ls="--", lw=1,
                       label="t_c")
        axs[2].axvline(vr["t_peak"] * 1e3, color=C4[1], ls=":", lw=1.4,
                       label="p_far 峰")
        axs[2].legend(fontsize=7, frameon=False)
        axs[2].set_xlabel("t [ms]")
        axs[2].set_ylabel("p_far")
        fig.tight_layout()
        self.md_cans[3].draw_idle()
        self.md_info.configure(
            text="t_c=%.4f s，t_peak=%.4f s，Δt=%.4f s（%.1f°）"
                 % (vr["tc"], vr["t_peak"], vr["delay"],
                    np.rad2deg(vr["phase"])))
        self._say("涡—边缘：Δt=%.4f s" % vr["delay"], clear=False)

    def _md_load_alpha(self):
        p = filedialog.askopenfilename(
            title="选择 Alpha NPZ", filetypes=[("NPZ", "*.npz"),
                                               ("所有文件", "*.*")])
        if not p:
            return
        try:
            d = self._md_core().load_alpha_npz(p)
            self._md["alpha_data"] = d
            for key, var in (("f0", self.md_f0x_var),
                             ("Uinf", self.md_Ux_var),
                             ("kappa", self.md_kx_var)):
                if key in d:
                    var.set("%.4g" % float(d[key]))
            if "L" in d:
                self.md_Lx_var.set("%.2f" % (float(d["L"]) * 1e3))
            self._say("已载入 Alpha NPZ：%s" % os.path.basename(p),
                      clear=False)
            self._md_extract()
        except Exception:
            self._show_error("Alpha NPZ 读取失败",
                             traceback.format_exc(limit=4))

    def _md_extract(self):
        mc = self._md_core()
        try:
            d = dict(self._md.get("alpha_data") or {})
            d.setdefault("f0", self._md_num(self.md_f0x_var))
            d.setdefault("Uinf", self._md_num(self.md_Ux_var))
            d.setdefault("L", self._md_num(self.md_Lx_var) * 1e-3)
            d.setdefault("kappa", self._md_num(self.md_kx_var))
            d.setdefault("c", self._md_num(self.md_c_var))
            ex = mc.extract_from_alpha(
                d, f_e=self._md_num(self.md_fex_var),
                Q=self._md_num(self.md_Qx_var),
                W=self._md_num(self.md_W_var) * 1e-3,
                mode=int(self._md_num(self.md_mode_var)),
                L=self._md_num(self.md_Lx_var) * 1e-3,
                U=self._md_num(self.md_Ux_var),
                c=self._md_num(self.md_c_var),
                kappa=self._md_num(self.md_kx_var))
        except Exception:
            self._show_error("参数提取失败", traceback.format_exc(limit=4))
            return
        self._md["extract"] = ex
        fig = self.md_figs[4]
        ax1, ax2 = self._md_prep(fig, 1, 2)
        names = ["α_edge\n(Alpha)", "α_eff\n(Alpha)", "α=n−R_d\n(模型)"]
        vals = [ex["alpha_edge"], ex["alpha_eff"], ex["alpha"]]
        ax1.bar(names, vals, color=C4[:3])
        ax1.axhline(0, color=INK2, lw=0.8)
        ax1.set_ylabel("α")
        ax1.set_title("α 对照", fontsize=9)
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
        for i, (k, v) in enumerate(rows):
            y = 0.96 - i * 0.064
            ax2.text(0.02, y, k, transform=ax2.transAxes, fontsize=8,
                     color=INK2)
            ax2.text(0.62, y, v, transform=ax2.transAxes, fontsize=8,
                     color=INK1, family="Consolas")
        fig.tight_layout()
        self.md_cans[4].draw_idle()
        self.md_info.configure(
            text="R_d=%.3f，n=%d，γ=%.3f，α=%.3f"
                 % (ex["Rd"], ex["n"], ex["gamma"], ex["alpha"]))

    def _md_apply_extract(self):
        ex = self._md.get("extract")
        if ex is None:
            messagebox.showinfo("提示", "先计算提取参数。")
            return
        self.md_u_var.set("%.3f" % ex["U"])
        self.md_L_var.set("%.1f" % (ex["L"] * 1e3))
        self.md_fe_var.set("%.3f" % ex["f_e"])
        self.md_kappa_var.set("%.4f" % ex["kappa"])
        if ex["Q"] and np.isfinite(ex["Q"]):
            self.md_Q_var.set("%.1f" % ex["Q"])
        if ex["n"]:
            self.md_n_var.set(str(ex["n"]))
        self._say("已把提取值填入模型（U/L/f_e/κ/Q/n）。", clear=False)

    def _md_paper(self):
        if self._busy:
            return
        mc = self._md_core()
        try:
            U = self._md_num(self.md_pU_var)
            L = self._md_num(self.md_pL_var) * 1e-3
            W = self._md_num(self.md_pW_var) * 1e-3
            c = self._md_num(self.md_pc_var)
            mode = int(self._md_num(self.md_pmode_var))
            al = self._md_num(self.md_palpha_var)
            p = mc.paper_params(U, L, W=W, c=c, mode=mode, alpha=al)
        except Exception as e:
            messagebox.showwarning("参数", str(e))
            return

        def fn():
            ev, co = mc.paper_eigs(p)
            lc = mc.paper_limit_cycle(p)
            Ls = np.linspace(0.20, 0.27, 22)
            B, F = mc.paper_bifurcation(U, Ls, W=W, c=c, mode=mode,
                                        alpha=al)
            Us = np.linspace(45, 80, 26)
            Lm = np.linspace(0.18, 0.28, 22)
            G, Fm = mc.paper_stability_map(Us, Lm, W=W, c=c, mode=mode,
                                           alpha=al)
            return dict(p=p, ev=ev, co=co, lc=lc, Ls=Ls, B=B, Us=Us,
                        Lm=Lm, G=G)
        self._run_async(fn, self._md_paper_done,
                        lambda tb: self._show_error("文献图失败", tb),
                        "文献双振子")

    def _md_paper_done(self, d):
        self._md["paper"] = d
        fig = self.md_figs[5]
        ax1, ax2, ax3 = self._md_prep(fig, 1, 3)
        ev = d["ev"]
        ax1.scatter(ev.real, ev.imag / TWOPI, s=26, c=C4[0])
        ax1.axvline(0, color=MUTED, ls="--", lw=1)
        ax1.set_xlabel("Re λ [1/s]")
        ax1.set_ylabel("Im λ/2π [Hz]")
        ax1.set_title("文献双振子本征值", fontsize=9)
        ax2.plot(d["Ls"] * 1e3, d["B"], "-o", ms=3, color=C4[1])
        ax2.set_xlabel("L [mm]")
        ax2.set_ylabel("极限环 B [Pa]")
        ax2.set_title("分岔图", fontsize=9)
        G = d["G"]
        vmax = np.nanmax(np.abs(G)) if np.isfinite(G).any() else 1.0
        im = ax3.contourf(d["Us"], d["Lm"] * 1e3, G,
                          levels=np.linspace(-vmax, vmax, 21),
                          cmap="RdBu_r")
        ax3.contour(d["Us"], d["Lm"] * 1e3, G, levels=[0.0],
                    colors="k", linewidths=1.1)
        fig.colorbar(im, ax=ax3, label="Re λ [1/s]")
        ax3.set_xlabel("U [m/s]")
        ax3.set_ylabel("L [mm]")
        ax3.set_title("稳定性图（黑线 Re λ=0）", fontsize=9)
        fig.tight_layout()
        self.md_cans[5].draw_idle()
        g, f, _ = self._md_core().paper_growth(d["p"])
        lc = d["lc"]
        self.md_info.configure(
            text="U=%.1f, L=%.0f mm：f=%.1f Hz，growth=%.2f 1/s；"
                 "极限环 B=%s Pa"
                 % (self._md_num(self.md_pU_var),
                    self._md_num(self.md_pL_var), f / TWOPI, g,
                    ("%.1f" % lc["B"]) if lc else "无"))

    @staticmethod
    def _md_liu_mode():
        return {3: (7.5704, 1.8725, 6.782),
                4: (10.0000, 2.4314, 14.220),
                5: (10.0000, 3.0327, 18.308),
                6: (10.0000, 3.5260, 58.930)}

    @staticmethod
    def _md_liu_target(U, f_e, L, c, kappa):
        U = float(U)
        M = U / c
        fa = U / (L * (M + 1.0 / kappa))
        Rd = f_e / fa
        n = int(round(Rd))
        gam = n / Rd - 1.0
        return n, fa, Rd, gam, fa * (n - gam)

    def _md_liu_preset(self):
        try:
            U = self._md_num(self.md_u_var)
            n, fa, Rd, gam, ft = self._md_liu_target(
                U, 585.0, 0.080, 340.3, 0.61)
            tab = self._md_liu_mode()
            if n not in tab:
                messagebox.showinfo(
                    "Liu 预设", "U=%.2f 对应 n_p=%d，超出预设表（3–6）。"
                    % (U, n))
                return
            Q, St, ph = tab[n]
            for var, val in ((self.md_c_var, "340.3"),
                             (self.md_L_var, "80"),
                             (self.md_W_var, "80"),
                             (self.md_fe_var, "585"),
                             (self.md_kappa_var, "0.61"),
                             (self.md_Q_var, "%.4f" % Q),
                             (self.md_St_var, "%.4f" % St),
                             (self.md_phir_var, "%.3f" % ph),
                             (self.md_phie_var, "%.3f" % ph),
                             (self.md_G_var, "auto"),
                             (self.md_eps_var, "0.10"),
                             (self.md_sig_var, "-50"),
                             (self.md_beta_var, "1e-2"),
                             (self.md_mode_var, "1")):
                var.set(val)
            self.md_info.configure(
                text="Liu 预设：U=%.2f，n_p=%d，R_d=%.3f，γ=%.3f；"
                     "Q=%.4f，St=%.4f，φ=%.3f°；目标 f_np=%.1f Hz"
                     % (U, n, Rd, gam, Q, St, ph, ft))
        except Exception:
            self._show_error("Liu 预设失败", traceback.format_exc(limit=4))

    def _md_liu(self):
        if self._busy:
            return
        mc = self._md_core()
        Us = np.arange(14.0, 30.01, 0.5)

        def fn():
            c, L, W = 340.3, 0.080, 0.080
            fe, kap = 585.0, 0.61
            rho, sig, beta = 1.2, -50.0, 1.0e-2
            tab = self._md_liu_mode()
            target = np.full(Us.size, np.nan)
            model = np.full(Us.size, np.nan)
            gamma = np.full(Us.size, np.nan)
            nsel = np.zeros(Us.size, dtype=int)
            growth = np.full(Us.size, np.nan)
            for k, u in enumerate(Us):
                n, fa, Rd, gam, ft = self._md_liu_target(u, fe, L, c, kap)
                nsel[k] = n
                gamma[k] = gam
                target[k] = ft
                if n not in tab:
                    continue
                Q, St, ph = tab[n]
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
                self._prog((k + 1.0) / Us.size, "Liu %d/%d" % (k + 1,
                                                                Us.size))
            return dict(U=Us, target=target, model=model, gamma=gamma,
                        n=nsel, growth=growth, c=c, L=L, W=W,
                        fe=fe, kappa=kap)
        self._run_async(fn, self._md_liu_done,
                        lambda tb: self._show_error("Liu 计算失败", tb),
                        "Liu")

    def _md_liu_done(self, d):
        self._md["liu"] = d
        fig = self.md_figs[6]
        ax1, ax2 = self._md_prep(fig, 2, 1)
        U = d["U"]
        ax1.plot(U, d["target"], "k--", lw=1.5, label="Liu f_np (Eq.14)")
        ax1.plot(U, d["model"], "o-", ms=3, lw=1.2, color=C4[0],
                 label="delayed model")
        ax1.set_ylabel("f_np [Hz]")
        ax1.legend(fontsize=8, frameon=False)
        ax1.set_title("Liu f_np(U) 复现  D=120 mm, L=80 mm, "
                      "f_e=585 Hz, κ=0.61", fontsize=9)
        ax2.plot(U, d["gamma"], "s-", ms=3, lw=1.1, color=C4[1],
                 label="γ_np")
        ax2.axhline(0, color=MUTED, lw=0.8)
        ax2.set_xlabel("U∞ [m/s]")
        ax2.set_ylabel("γ_np")
        ax2.legend(fontsize=8, frameon=False)
        fig.tight_layout()
        self.md_cans[6].draw_idle()
        ok = np.isfinite(d["model"])
        if ok.any():
            err = 100.0 * (d["model"][ok] - d["target"][ok]) / \
                d["target"][ok]
            self.md_info.configure(
                text="Liu f_np：max|err|=%.2f%% @ U=%.1f m/s"
                     % (np.nanmax(np.abs(err)), U[ok][np.argmax(
                         np.abs(err))]))
        self._say("Liu f_np 复现完成", clear=False)

    def _md_export_npz(self):
        d = self._md
        if not d:
            messagebox.showinfo("提示", "还没有结果。")
            return
        p = filedialog.asksaveasfilename(
            defaultextension=".npz", initialfile="model.npz",
            filetypes=[("NPZ", "*.npz")])
        if not p:
            return
        out = {}
        for k, v in d.items():
            if isinstance(v, dict):
                for kk, vv in v.items():
                    try:
                        arr = np.asarray(vv)
                    except Exception:
                        continue
                    if arr.dtype == object:
                        continue
                    out["%s_%s" % (k, kk)] = arr
            elif isinstance(v, (int, float, bool, np.floating,
                                np.integer, np.ndarray)):
                out[k] = np.asarray(v)
        np.savez_compressed(p, **out)
        self._say("已保存 %s" % p, clear=False)

    def _md_export_png(self):
        i = self.md_nb.index(self.md_nb.select())
        if i < len(self.md_figs):
            self._save_fig(self.md_figs[i], "model_%d.png" % i, 160)
