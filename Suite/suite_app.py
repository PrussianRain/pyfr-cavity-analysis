# -*- coding: utf-8 -*-
"""
suite_app.py —— PyFR 深腔流声综合分析（统一入口）

数据流（左侧流程栏实时显示状态）：

    流场 .pyfrs + .pyfrm
      ├─ 2D 切面 ─→ MPT-2D ─→ Howe 涡声类比
      │                 └──→ 口部耦合（相位同步 / 质量流率）
      └─ 3D 盒子 ─→ MPT-3D ─→ 口部耦合 / 相位序列

页面
  1 流场数据   2 流场/模态   3 切片分析（X/Y/Z）
  4 MPT 分解   5 口部耦合     6 Howe
  7 反馈/α     8 测点/探针    9 壁面压力
  10 动力学模型 11 导出

用法
  python suite_app.py [--sol 解.pyfrs] [--mesh 网格.pyfrm]
  python suite_app.py --selftest

依赖：numpy、scipy、h5py、matplotlib、tkinter。
"""

import argparse
import glob
import multiprocessing as mp
import os
import queue
import sys
import threading
import time
import traceback
import warnings

APP_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.dirname(APP_DIR)
for _p in (os.path.join(BASE_DIR, "Howe"), os.path.join(BASE_DIR, "MPT"),
           os.path.join(BASE_DIR, "Alpha"), os.path.join(BASE_DIR, "probe"),
           os.path.join(BASE_DIR, "wall"), os.path.join(BASE_DIR, "Model")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
# multiprocessing spawn 的子进程会 import 本模块作为 __mp_main__；
# 冻结 onefile 子进程的 _MEI 里不一定有 matplotlib 的 data，
# 引擎进程又完全不需要画图，所以在子进程里跳过 matplotlib。
_ENGINE_CHILD = mp.current_process().name != "MainProcess"
if _ENGINE_CHILD:
    matplotlib = None
    LinearSegmentedColormap = None
    Figure = None
    FigureCanvasTkAgg = None
    NavigationToolbar2Tk = None
else:
    import matplotlib
    matplotlib.use("TkAgg")
    matplotlib.rcParams.update({
        "font.sans-serif": ["Microsoft YaHei", "SimHei", "SimSun",
                            "DejaVu Sans"],
        "axes.unicode_minus": False,
        "font.size": 9,
    })
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_tkagg import (FigureCanvasTkAgg,
                                                   NavigationToolbar2Tk)
import tkinter as tk
from tkinter import ttk, filedialog, messagebox, simpledialog

import howe_core as hc
import mpt_core as mc
import mpt3d_core as m3
import alpha_core as ac
import suite_engine as se
import flow_core as fc
import tecplot_core as tc
import slice_core as sc

if not _ENGINE_CHILD:
    from suite_pages_extra import ExtraPagesMixin
else:
    class ExtraPagesMixin:
        pass

SURF, INK1, INK2, MUTED, GRID = (
    "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9")
ACCENT = "#1f6fb2"
if _ENGINE_CHILD:
    CMAP_SIGNED = CMAP_ABS = CMAP_PHASE = None
else:
    CMAP_SIGNED = LinearSegmentedColormap.from_list(
        "bwo", ["#2a78d6", SURF, "#eb6834"], N=256)
    CMAP_ABS = matplotlib.colormaps["viridis"]
    CMAP_PHASE = matplotlib.colormaps["twilight"]

PAGES = ("① 流场数据", "② 流场 / 模态", "③ 切片分析", "④ MPT 分解",
         "⑤ 口部耦合", "⑥ Howe", "⑦ 反馈 / α", "⑧ 测点 / 探针",
         "⑨ 壁面压力", "⑩ 动力学模型", "⑪ 导出")

FLOW_FIELDS = (
    ("p", "p [Pa]"), ("p_pinf", "p′ [Pa]"), ("rho", "rho [kg/m³]"),
    ("u", "u [m/s]"), ("v", "v [m/s]"), ("umag", "|U| [m/s]"),
    ("omega_z", "ω_z [1/s]"), ("strain_mag", "|S| [1/s]"),
    ("Q", "Q (2D) [1/s²]"), ("T", "T [K]"),
    ("tke", "TKE [m²/s²]"), ("u_mean", "u_mean [m/s]"),
    ("v_mean", "v_mean [m/s]"), ("u_rms", "u_rms [m/s]"),
    ("v_rms", "v_rms [m/s]"), ("p_mean", "p_mean [Pa]"),
    ("p_rms", "p_rms [Pa]"))
FLOW_LABEL = {k: lab for k, lab in FLOW_FIELDS}
FLOW_KEYS = [k for k, _ in FLOW_FIELDS]


class ScrollFrame(ttk.Frame):
    def __init__(self, master, width=360, **kw):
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


class App(ExtraPagesMixin, tk.Tk):
    def __init__(self, sol=None, mesh=None):
        super().__init__()
        self.title("PyFR 深腔流声综合分析（流场 · MPT · Howe · 壁面 · 模型）")
        try:
            ico = os.path.join(
                getattr(sys, "_MEIPASS", APP_DIR), "PyFRSuite.ico")
            self.iconbitmap(ico)
        except Exception:
            pass
        self.geometry("1580x940+20+20")
        self.minsize(1220, 760)
        try:
            self.configure(background=SURF)
            self._style_ui()
        except Exception:
            pass

        # ---- 会话状态（数据流节点）
        self.mesh = None
        self.meta = None
        self.folder = ""
        self.files = []
        self.good2d = None
        self.key2d = None
        self.good3d = None
        self.key3d = None
        self.mpt2 = None          # mc.compute_mpt 返回
        self.mpt3 = None          # m3.compute_mpt3d / full_linear 返回
        self.mpt2_f0 = None
        self.mpt3_f0 = None
        self.mpt_spod = None
        self.mpt_spod_f0 = None
        self.howe_f0 = None
        self.howe = None          # hc.compute_from_flow 返回
        self.sync = None          # 相位同步结果
        self.flux = None          # 口部通量结果
        self.fig14_res = None     # 多频 Fig.14 结果
        self.flow_modal = None    # POD/SPOD/DMD 结果
        self.flow_modal_var = ""
        self.flow_modal_method = ""
        self._flow_mean_key = None
        self._flow_mean = None
        self._flow_job = 0
        self.fb = None            # 反馈/α 链结果
        self.cs = None            # COMSOL 数据
        self._cs_path = ""
        self._busy = False
        self._cancel = False
        self._last_ui = 0.0
        self._ui_q = queue.Queue()
        self._worker = None
        self._engine = None
        self._job_q = None
        self._res_q = None
        self._prog_q = None
        self._pending = {}
        self._sent_keys = set()
        self._eng_threads = []
        self._im = None
        self._cbar = None
        self._mpt_fig_owner = None
        if hasattr(self, "_extra_init"):
            self._extra_init()

        self._build_menu()
        self._build_body()
        self.sol_var.set(sol or "")
        self.mesh_var.set(mesh or "")
        self._say("选择 .pyfrs（自动匹配 .pyfrm）→ 读取 2D/3D 快照 → 计算分析。")
        self._refresh_sidebar()
        self.after(50, self._poll_ui)
        if sol:
            self.after(250, self.load_flow)

    # ================================================================ 布局
    def _style_ui(self):
        st = ttk.Style(self)
        try:
            st.theme_use("clam")
        except Exception:
            pass
        st.configure(".", background=SURF, foreground=INK1,
                     font=("Microsoft YaHei", 9))
        st.configure("TFrame", background=SURF)
        st.configure("TLabel", background=SURF, foreground=INK2)
        st.configure("TButton", padding=(9, 4), relief="flat",
                     background="#f1f0ea", foreground=INK1,
                     bordercolor=GRID, lightcolor="#f1f0ea",
                     darkcolor=GRID)
        st.map("TButton",
               background=[("active", "#e4e3db"), ("pressed", "#d8d7ce")],
               foreground=[("disabled", MUTED)])
        st.configure("Accent.TButton", background=ACCENT,
                     foreground="#ffffff", bordercolor=ACCENT)
        st.map("Accent.TButton",
               background=[("active", "#175d96"), ("pressed", "#124b79")])
        st.configure("TLabelframe", background=SURF, bordercolor=GRID,
                     relief="solid", borderwidth=1)
        st.configure("TLabelframe.Label", background=SURF,
                     foreground=ACCENT,
                     font=("Microsoft YaHei", 9, "bold"))
        st.configure("TNotebook", background=SURF, borderwidth=0,
                     tabmargins=(4, 4, 4, 0))
        st.configure("TNotebook.Tab", padding=(14, 7),
                     background="#efeee8", foreground=INK2,
                     font=("Microsoft YaHei", 9, "bold"))
        st.map("TNotebook.Tab",
               background=[("selected", SURF)],
               foreground=[("selected", ACCENT)],
               expand=[("selected", (1, 1, 1, 0))])
        st.configure("TEntry", fieldbackground="#ffffff",
                     bordercolor=GRID, lightcolor=GRID, darkcolor=GRID)
        st.configure("TCombobox", fieldbackground="#ffffff",
                     background="#f1f0ea", bordercolor=GRID,
                     arrowcolor=INK2)
        st.configure("TCheckbutton", background=SURF, foreground=INK2)
        st.configure("TRadiobutton", background=SURF, foreground=INK2)
        st.configure("Horizontal.TProgressbar", background=ACCENT,
                     troughcolor="#e9e8e1", bordercolor=GRID)
        st.configure("TScale", background=SURF, troughcolor="#e9e8e1")

    def _build_menu(self):
        m = tk.Menu(self)
        fm = tk.Menu(m, tearoff=False)
        fm.add_command(label="选择解文件…", command=self.choose_sol)
        fm.add_command(label="选择网格…", command=self.choose_mesh)
        fm.add_command(label="重新读取元数据", command=self.load_flow)
        fm.add_separator()
        fm.add_command(label="退出", command=self.destroy)
        m.add_cascade(label="文件", menu=fm)

        dm = tk.Menu(m, tearoff=False)
        dm.add_command(label="读取 2D 切面快照", command=self.read2d)
        dm.add_command(label="读取 3D 盒子快照", command=self.read3d)
        dm.add_separator()
        dm.add_command(label="清除 2D 缓存", command=self.clear2d)
        dm.add_command(label="清除 3D 缓存", command=self.clear3d)
        m.add_cascade(label="数据", menu=dm)

        am = tk.Menu(m, tearoff=False)
        am.add_command(label="计算 MPT（当前维度）", command=self.compute_mpt)
        am.add_command(label="计算 Howe", command=self.compute_howe)
        am.add_command(label="更新相位同步", command=self.compute_sync)
        am.add_command(label="更新 Fig.14 多频", command=self.compute_fig14)
        am.add_command(label="更新口部质量流率", command=self.compute_flux)
        am.add_command(label="计算反馈链（κ→γ→α）",
                       command=self.compute_feedback)
        m.add_cascade(label="分析", menu=am)

        vm = tk.Menu(m, tearoff=False)
        for i, name in enumerate(PAGES):
            vm.add_command(label=name, command=lambda i=i: self._goto(i))
        m.add_cascade(label="视图", menu=vm)

        em = tk.Menu(m, tearoff=False)
        em.add_command(label="保存当前图 PNG…", command=self.export_png)
        em.add_command(label="导出 MPT NPZ…", command=self.export_mpt_npz)
        em.add_command(label="导出 MPT 3D VTU…", command=self.export_mpt_vtu)
        em.add_command(label="导出 MPT 剖面 CSV…",
                       command=self.export_mpt_profile)
        em.add_command(label="导出 MPT 相位 PNG/GIF…",
                       command=self.export_phase_gif)
        em.add_command(label="导出当前流场 CSV…",
                       command=self.export_flow_csv)
        em.add_command(label="导出模态谱 CSV…",
                       command=self.export_modal_csv)
        em.add_separator()
        em.add_command(label="切片：当前场 CSV…", command=self._sl_export_csv)
        em.add_command(label="切片：原始点 VTU…",
                       command=self._sl_export_vtu)
        em.add_command(label="切片：动画 GIF…", command=self._sl_anim_gif)
        em.add_command(label="探针：当前页 CSV…", command=self._pr_csv)
        em.add_command(label="壁面：点表 CSV…", command=self._wl_csv_points)
        em.add_command(label="壁面：VTU…", command=self._wl_vtu)
        em.add_command(label="模型：结果 NPZ…", command=self._md_export_npz)
        em.add_separator()
        em.add_command(label="Tecplot：流场…", command=self.export_tec_flow)
        em.add_command(label="Tecplot：MPT 切片…", command=self.export_tec_mpt)
        em.add_command(label="Tecplot：Howe…", command=self.export_tec_howe)
        em.add_command(label="Tecplot：模态…", command=self.export_tec_mode)
        em.add_command(label="Tecplot：耦合通量…",
                       command=self.export_tec_flux)
        em.add_command(label="导出 Howe NPZ…", command=self.export_howe_npz)
        em.add_command(label="导出耦合 CSV…", command=self.export_couple_csv)
        em.add_separator()
        em.add_command(label="保存综合报告…", command=self.export_report)
        m.add_cascade(label="导出", menu=em)

        hm = tk.Menu(m, tearoff=False)
        hm.add_command(label="数据流说明", command=self._help_flow)
        hm.add_command(label="关于", command=self._about)
        m.add_cascade(label="帮助", menu=hm)
        self.config(menu=m)

    def _build_body(self):
        left = ttk.Frame(self)
        left.pack(side="left", fill="y", padx=(8, 4), pady=8)
        self._build_sidebar(left)

        right = ttk.Frame(self)
        right.pack(side="left", fill="both", expand=True, padx=(0, 8),
                   pady=8)
        self._build_status(right)

        self.nb = ttk.Notebook(right)
        self.nb.pack(fill="both", expand=True)
        self._page_data()
        self._page_flow()
        self._page_slice()
        self._page_mpt()
        self._page_couple()
        self._page_howe()
        self._page_feedback()
        self._page_probe()
        self._page_wall()
        self._page_model()
        self._page_export()
        self.nb.bind("<<NotebookTabChanged>>", lambda e: self._refresh_sidebar())
        for v in ([self.f0_var, self.z_var, self.h_var, self.nx2_var,
                   self.ny2_var, self.nx3_var, self.ny3_var, self.nz3_var]
                  + list(self.b2.values()) + list(self.b3.values())):
            try:
                v.trace_add("write", lambda *a: self._refresh_sidebar())
            except Exception:
                pass

    def _build_sidebar(self, par):
        ttk.Label(par, text="流 程 / 状 态",
                  font=("Microsoft YaHei", 10, "bold")).pack(
            anchor="w", pady=(0, 4))
        self.side = tk.Text(par, width=34, height=9, relief="flat",
                            background=SURF, foreground=INK2,
                            font=("Consolas", 9), cursor="arrow")
        self.side.pack(fill="x")
        self.side.configure(state="disabled")
        ttk.Separator(par, orient="horizontal").pack(fill="x", pady=8)
        ttk.Label(par, text="页 面", font=("Microsoft YaHei", 10, "bold")
                  ).pack(anchor="w", pady=(0, 4))
        for i, name in enumerate(PAGES):
            ttk.Button(par, text=name, width=30,
                       command=lambda i=i: self._goto(i)).pack(
                anchor="w", pady=2)
        ttk.Separator(par, orient="horizontal").pack(fill="x", pady=8)
        ttk.Label(par, text="当前会话", font=("Microsoft YaHei", 10, "bold")
                  ).pack(anchor="w", pady=(0, 2))
        self.sess_lbl = ttk.Label(par, text="（未读取）", foreground=MUTED,
                                  wraplength=240, justify="left")
        self.sess_lbl.pack(anchor="w")

    def _build_status(self, par):
        f = ttk.Frame(par)
        f.pack(side="bottom", fill="x", pady=(6, 0))
        self.pbar = ttk.Progressbar(f, mode="determinate")
        self.pbar.pack(side="left", fill="x", expand=True)
        self.plbl = ttk.Label(f, text="就绪", foreground=MUTED, width=52,
                              anchor="w")
        self.plbl.pack(side="left", padx=(8, 0))
        ttk.Button(f, text="取消", width=6,
                   command=self._cancel_all).pack(side="left", padx=(6, 0))

    # ================================================================ 通用
    def _goto(self, i):
        try:
            self.nb.select(i)
        except Exception:
            pass

    def _status(self, txt):
        try:
            self.plbl.configure(text=txt)
        except Exception:
            pass

    def _apply_prog(self, frac, msg):
        frac = max(0.0, min(1.0, float(frac)))
        try:
            self.pbar.configure(maximum=1000, value=int(frac * 1000))
        except Exception:
            pass
        self._status("%s · %.0f%%" % (msg, frac * 100.0))
        now = time.time()
        if now - getattr(self, "_last_ui", 0.0) >= 0.05:
            self._last_ui = now
            try:
                self.update()
            except Exception:
                pass

    def _prog(self, frac, msg):
        """可从工作线程调用：工作线程只入队，主线程负责刷 UI。"""
        if threading.current_thread() is not threading.main_thread():
            self._ui_q.put(("prog", float(frac), str(msg)))
            return
        self._apply_prog(frac, msg)

    def _spawn_worker(self, fn, on_done, on_error=None, name="计算"):
        def work():
            try:
                res = fn()
                self._ui_q.put(("done", on_done, res))
            except Exception:
                self._ui_q.put(("error", on_error, traceback.format_exc()))

        self._worker = threading.Thread(target=work, daemon=True,
                                        name=name)
        self._worker.start()

    def _run_async(self, fn, on_done, on_error=None, name="计算"):
        """后台线程执行 fn()，完成后把回调交给主线程。"""
        if self._busy:
            return False
        self._busy = True
        self._status("%s…" % name)
        self._spawn_worker(fn, on_done, on_error, name)
        return True

    def _poll_ui(self):
        try:
            while True:
                item = self._ui_q.get_nowait()
                kind = item[0]
                if kind == "prog":
                    self._apply_prog(item[1], item[2])
                elif kind == "log":
                    self._say(item[1], clear=False)
                elif kind == "done":
                    cb, res = item[1], item[2]
                    self._busy = False
                    self._cancel = False
                    try:
                        if cb is not None:
                            cb(res)
                    except Exception:
                        tb = traceback.format_exc(limit=4)
                        self._say("完成回调失败：\n" + tb)
                        messagebox.showerror("回调失败", tb)
                    self._status("就绪")
                    self._refresh_sidebar()
                elif kind == "error":
                    cb, tb = item[1], item[2]
                    self._busy = False
                    self._cancel = False
                    self._status("失败")
                    self._say("计算失败：\n" + tb)
                    if cb is not None:
                        try:
                            cb(tb)
                        except Exception:
                            pass
                    else:
                        messagebox.showerror("计算失败", tb)
        except queue.Empty:
            pass
        except Exception:
            # 轮询本身不能把 GUI 打死
            pass
        if (self._busy and self._engine is not None
                and not self._engine.is_alive() and self._pending):
            self._busy = False
            self._cancel = False
            self._pending.clear()
            self._status("计算引擎已退出")
            self._say("计算引擎异常退出（无结果返回）。", clear=False)
        try:
            self.after(50, self._poll_ui)
        except Exception:
            pass

    # ---------------------------------------------------------------- 进程引擎
    def _ensure_engine(self):
        if self._engine is not None and self._engine.is_alive():
            return
        ctx = mp.get_context("spawn")
        self._job_q = ctx.Queue()
        self._res_q = ctx.Queue()
        self._prog_q = ctx.Queue()
        self._pending = {}
        self._sent_keys = set()
        self._engine = ctx.Process(
            target=se.engine_main,
            args=(self._job_q, self._res_q, self._prog_q),
            daemon=True)
        self._engine.start()

        def drain_res():
            while True:
                try:
                    kind, jid, payload = self._res_q.get(timeout=0.2)
                except Exception:
                    continue
                cb = self._pending.pop(jid, None)
                if kind == "done":
                    self._ui_q.put(("done", cb, payload))
                else:
                    self._ui_q.put(("error", cb, payload))

        def drain_prog():
            while True:
                try:
                    frac, msg = self._prog_q.get(timeout=0.2)
                except Exception:
                    continue
                self._ui_q.put(("prog", frac, msg))

        for fn in (drain_res, drain_prog):
            t = threading.Thread(target=fn, daemon=True)
            t.start()
            self._eng_threads.append(t)

    def _run_process(self, kind, payload, on_done, key=None, good=None):
        """把重计算交给独立进程；主线程只轮询队列。"""
        # compute_mpt() 在读取阶段会先置 _busy=True，然后才调用这里；
        # 所以只有“已经有一个引擎任务 pending”时才拒绝重复提交。
        if self._busy and self._pending:
            self._say("已有计算/读取在进行（busy=True），本次点击忽略。",
                      clear=False)
            return False
        self._busy = True
        self._say("准备独立计算引擎：%s…" % kind, clear=False)
        self._prog(0.01, "准备计算引擎…")
        try:
            self._ensure_engine()
        except Exception:
            tb = traceback.format_exc(limit=4)
            self._busy = False
            self._status("引擎启动失败")
            self._say("计算引擎启动失败：\n" + tb, clear=False)
            messagebox.showerror("计算引擎启动失败", tb)
            return False
        jid = int(time.time() * 1e6) ^ id(payload)
        self._pending[jid] = on_done
        job = dict(payload)
        job.update(kind=kind, id=jid, key=key)
        send_good = good is not None and key not in self._sent_keys
        if send_good:
            job["good"] = good
            self._sent_keys.add(key)
        self._say("提交到独立计算引擎：%s…" % kind, clear=False)
        self._prog(0.02, "提交计算引擎…")
        if send_good:
            self._say("首次向引擎传输快照（大数组，可能需一会儿）…",
                      clear=False)
        try:
            self._job_q.put(job)
        except Exception:
            tb = traceback.format_exc(limit=4)
            self._busy = False
            self._pending.pop(jid, None)
            self._sent_keys.discard(key)
            self._status("提交失败")
            self._say("提交计算引擎失败：\n" + tb, clear=False)
            messagebox.showerror("提交失败", tb)
            return False
        self._status("等待计算引擎启动/返回…")
        return True

    def _msg_pump(self, s):
        self._say(s, clear=False)
        try:
            self.update()
        except Exception:
            pass

    def _say(self, txt, clear=False):
        for w in (getattr(self, "log", None),
                  getattr(self, "exp_log", None)):
            if w is None:
                continue
            try:
                w.configure(state="normal")
                if clear:
                    w.delete("1.0", "end")
                w.insert("end", txt.rstrip() + "\n")
                w.see("end")
                w.configure(state="disabled")
            except Exception:
                pass

    def _cancel_all(self):
        self._cancel = True
        self._flow_job += 1
        self._say("已请求取消…")
        # 引擎进程里的 MPT/Howe/Fig14 无法通过共享变量打断；
        # 直接 terminate，下一次计算重新起引擎。
        if self._engine is not None and self._engine.is_alive():
            try:
                self._engine.terminate()
                self._engine.join(timeout=2.0)
            except Exception:
                pass
            self._say("已终止计算引擎。", clear=False)
        self._engine = None
        self._job_q = self._res_q = self._prog_q = None
        self._pending.clear()
        self._sent_keys.clear()
        self._busy = False
        try:
            self.flow_calc_btn.configure(state="normal")
        except Exception:
            pass
        try:
            self.pbar.configure(value=0)
        except Exception:
            pass
        self._status("已取消")

    @staticmethod
    def _num(s, default=None):
        return hc._fnum(s, default)

    def _stale2d(self):
        if self.good2d is None:
            return False
        try:
            return self._key2d(self._params2d()) != self.key2d
        except Exception:
            return False

    def _stale3d(self):
        if self.good3d is None:
            return False
        try:
            return self._key3d(self._params3d()) != self.key3d
        except Exception:
            return False

    def _f0_now(self):
        return self._num(self.f0_var.get(), None)

    def _refresh_sidebar(self):
        if not hasattr(self, "side"):
            return
        f0 = self._f0_now()
        st2, st3 = self._stale2d(), self._stale3d()

        def same_f0(v):
            return f0 is not None and v is not None and abs(v - f0) < 1e-9

        def icon(done, stale=False):
            if not done:
                return "·"
            return "!" if stale else "✓"
        m2ok = self.mpt2 is not None and not st2 and same_f0(self.mpt2_f0)
        m3ok = self.mpt3 is not None and not st3 and same_f0(self.mpt3_f0)
        hwok = self.howe is not None and not st2 and same_f0(self.howe_f0)
        sd = (self.sync or self.flux or {}).get("dim")
        cp2 = (self.sync is not None or self.flux is not None) and sd == "2D"
        cp3 = (self.sync is not None or self.flux is not None) and sd == "3D"
        lines = [
            "数据流",
            " 流场        %s" % icon(self.meta is not None),
            " ├ 2D 快照   %s" % icon(self.good2d is not None, st2),
            " │  └ MPT-2D %s" % icon(m2ok),
            " │     ├ Howe %s" % icon(hwok),
            " │     └ 耦合 %s" % icon(cp2, st2),
            " └ 3D 快照   %s" % icon(self.good3d is not None, st3),
            "     └ MPT-3D %s" % icon(m3ok),
            "        └ 耦合 %s" % icon(cp3, st3),
            " 反馈 / α    %s" % icon(self.fb is not None),
        ]
        if st2 or st3 or (self.mpt2 is not None and not m2ok) or \
                (self.mpt3 is not None and not m3ok):
            lines.append(" ! = 参数已改，需重算/重读")
        self.side.configure(state="normal")
        self.side.delete("1.0", "end")
        self.side.insert("end", "\n".join(lines))
        self.side.configure(state="disabled")
        if self.meta is None:
            s = "（未读取）"
        else:
            s = "%s\n%d 个 .pyfrs" % (os.path.basename(self.meta.path),
                                      len(self.files))
            if self.good2d is not None:
                s += "\n2D %d 快照" % len(self.good2d)
            if self.good3d is not None:
                s += "\n3D %d 快照" % len(self.good3d)
        try:
            self.sess_lbl.configure(text=s)
        except Exception:
            pass

    def _help_flow(self):
        messagebox.showinfo(
            "数据流 / 页面",
            "1) ① 选 .pyfrs；按 mesh-uuid 自动找 .pyfrm，读 2D/3D。\n"
            "2) ② 流场/模态：z 平面快速显示、POD/SPOD/DMD/SPOD-MPT。\n"
            "3) ③ 切片分析：任意 X/Y/Z 面、w/Mach/涡量、统计、\n"
            "   模态、瞬时/重构动画、Howe、CSV/VTU/GIF/批量导出。\n"
            "4) ④ MPT：密度源/完整线性，2D/3D，p_A/p_H/p；\n"
            "   ⑤ 口部耦合；⑥ Howe；⑦ 反馈/α。\n"
            "5) ⑧ 探针 probe CSV（时序/PSD/SPL/小波）。\n"
            "6) ⑨ 壁面 wall-p.h5（六平面、点选、动画、VTU）。\n"
            "7) ⑩ 动力学模型（两端口+延迟、文献双振子、Liu f_np）。\n"
            "所有结果都在 ⑪ 导出页统一保存。")

    def _about(self):
        messagebox.showinfo(
            "关于", "PyFR 深腔流声综合分析\n"
                    "流场/切片 · MPT · 口部耦合 · Howe · α\n"
                    "探针 · 壁面压力 · 动力学模型\n"
                    "2026-11-13")

    # ================================================================ 文件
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
            self.load_flow()

    def load_flow(self):
        sol = self.sol_var.get().strip()
        if not sol or not os.path.isfile(sol):
            messagebox.showinfo("提示", "请选择 .pyfrs 解文件。")
            return
        mesh = self.mesh_var.get().strip() or hc.find_mesh_for(sol)
        if not mesh or not os.path.isfile(mesh):
            messagebox.showwarning("提示", "找不到 .pyfrm（解里没有网格）。")
            return
        try:
            self._status("读取网格与元数据…")
            self.mesh = hc.PyFRMesh(mesh)
            self.meta = hc.PyFRSolution(sol, self.mesh)
            self.mesh_var.set(mesh)
            self.folder = os.path.dirname(os.path.abspath(sol))
            self.files = sorted(glob.glob(os.path.join(self.folder,
                                                       "*.pyfrs")))
            self.good2d = self.good3d = None
            self.key2d = self.key3d = None
            self.mpt2 = self.mpt3 = self.howe = None
            self.mpt2_f0 = self.mpt3_f0 = self.howe_f0 = None
            self.sync = self.flux = self.fb = None
            self._set_farfield_defaults()
            self.file_lbl.configure(
                text="同目录 %d 个 .pyfrs；%s"
                     % (len(self.files), self.mesh.summary().split("\n")[0]))
            self._say("已读取：%s" % os.path.basename(sol))
            self._say(self.mesh.summary(), clear=False)
            self._refresh_sidebar()
            self._status("就绪")
        except Exception:
            tb = traceback.format_exc(limit=4)
            self._say("读取失败：\n" + tb)
            messagebox.showerror("读取失败", tb)

    def _set_farfield_defaults(self):
        """按腔体 + 0.5λ 自动设默认远场框，并夹到网格范围。"""
        if not hasattr(self, "b2"):
            return
        if self.mesh is None:
            messagebox.showinfo("远场范围", "先读取流场元数据和网格。")
            return
        try:
            f0 = self._num(self.f0_var.get(), 554.9)
            c0 = self._num(self.c_var.get(), 343.0)
        except Exception:
            f0, c0 = 554.9, 343.0
        if f0 <= 0 or c0 <= 0:
            messagebox.showwarning("远场范围", "f0 / c0 必须为正数。")
            return
        lam = c0 / f0
        margin = 0.5 * lam
        b = np.asarray(self.mesh.bounds, float)
        x0 = max(mc.CAV[0] - margin, b[0, 0] + 1e-3)
        x1 = min(mc.CAV[1] + margin, b[1, 0] - 1e-3)
        y0 = max(mc.CAV[2], b[0, 1] + 1e-3)
        y1 = min(mc.CAV[3] + margin, b[1, 1] - 1e-3)
        if x1 <= x0 or y1 <= y0:
            messagebox.showwarning(
                "远场范围",
                "按 0.5λ 外扩后超出网格范围：\n"
                "x %.1f..%.1f mm，y %.1f..%.1f mm\n"
                "请换更大的网格域或手动填写范围。"
                % (x0 * 1e3, x1 * 1e3, y0 * 1e3, y1 * 1e3))
            return
        for k, v in (("xmin", x0), ("xmax", x1),
                     ("ymin", y0), ("ymax", y1)):
            self.b2[k].set("%.2f" % (v * 1e3))
            self.b3[k].set("%.2f" % (v * 1e3))
        self.b3["zmin"].set("%.2f" % (mc.CAV[4] * 1e3))
        self.b3["zmax"].set("%.2f" % (mc.CAV[5] * 1e3))
        txt = ("0.5λ=%.0f mm；x %.1f..%.1f，y %.1f..%.1f mm"
               % (margin * 1e3, x0 * 1e3, x1 * 1e3,
                  y0 * 1e3, y1 * 1e3))
        for name in ("far2_lbl", "far3_lbl"):
            try:
                getattr(self, name).configure(text=txt)
            except Exception:
                pass
        self._status("远场范围已更新")
        self._say("远场默认框：" + txt, clear=False)
        try:
            self.update_idletasks()
        except Exception:
            pass

    def refresh_files(self):
        if not self.folder:
            messagebox.showinfo("提示", "先读取流场元数据。")
            return
        self.files = sorted(glob.glob(os.path.join(self.folder,
                                                   "*.pyfrs")))
        self.file_lbl.configure(
            text="同目录 %d 个 .pyfrs" % len(self.files))
        self._say("同目录 .pyfrs：%d 个" % len(self.files), clear=False)

    def focus2d(self):
        for k, v in zip(("xmin", "xmax", "ymin", "ymax"),
                        (mc.CAV[0] - mc.MARGIN, mc.CAV[1] + mc.MARGIN,
                         mc.CAV[2] - mc.MARGIN, mc.CAV[3] + mc.MARGIN)):
            self.b2[k].set("%.2f" % (v * 1e3))

    def focus3d(self):
        for k, v in zip(("xmin", "xmax", "ymin", "ymax", "zmin", "zmax"),
                        (mc.CAV[0] - mc.MARGIN, mc.CAV[1] + mc.MARGIN,
                         mc.CAV[2] - mc.MARGIN, mc.CAV[3] + mc.MARGIN,
                         mc.CAV[4], mc.CAV[5])):
            self.b3[k].set("%.2f" % (v * 1e3))

    # ================================================================ 页面1
    def _page_data(self):
        page = ttk.Frame(self.nb)
        self.nb.add(page, text="  ① 流场数据  ")
        self.log = tk.Text(page, height=5, relief="flat", background=SURF,
                           foreground=INK2, font=("Consolas", 9))
        self.log.configure(state="disabled")
        self.log.pack(side="bottom", fill="x", padx=6, pady=(0, 6))

        box = ScrollFrame(page, width=520)
        box.pack(fill="both", expand=True, padx=6, pady=6)
        par = box.inner

        f1 = ttk.LabelFrame(par, text=" 1. 文件 ")
        f1.pack(fill="x", padx=4, pady=(4, 6))
        self.sol_var = tk.StringVar()
        self.mesh_var = tk.StringVar()
        for r, (lab, var, cmd) in enumerate((
                ("解 .pyfrs", self.sol_var, self.choose_sol),
                ("网格 .pyfrm", self.mesh_var, self.choose_mesh))):
            ttk.Label(f1, text=lab).grid(row=2 * r, column=0, sticky="w",
                                         padx=6, pady=(6 if r == 0 else 3, 0))
            ttk.Entry(f1, textvariable=var, width=62).grid(
                row=2 * r + 1, column=0, columnspan=2, sticky="we",
                padx=6, pady=(2, 0))
            ttk.Button(f1, text="浏览…", width=8, command=cmd).grid(
                row=2 * r + 1, column=2, padx=(0, 6), pady=(2, 0))
        b = ttk.Frame(f1)
        b.grid(row=4, column=0, columnspan=3, sticky="we", padx=6,
               pady=(8, 6))
        ttk.Button(b, text="读取元数据", width=11,
                   command=self.load_flow).pack(side="left")
        ttk.Button(b, text="快照数", width=8,
                   command=self.refresh_files).pack(side="left", padx=4)
        self.file_lbl = ttk.Label(b, text="", foreground=MUTED)
        self.file_lbl.pack(side="left", padx=10)

        # ---- 2D
        f2 = ttk.LabelFrame(par, text=" 2. 2D 切面（Howe / MPT-2D） ")
        f2.pack(fill="x", padx=4, pady=6)
        r = ttk.Frame(f2)
        r.pack(fill="x", padx=6, pady=(6, 2))
        ttk.Label(r, text="z [mm]").pack(side="left")
        self.z_var = tk.StringVar(value="30")
        ttk.Entry(r, textvariable=self.z_var, width=7).pack(side="left",
                                                            padx=3)
        ttk.Label(r, text="厚度 [mm]").pack(side="left", padx=(8, 0))
        self.h_var = tk.StringVar(value="1.0")
        ttk.Entry(r, textvariable=self.h_var, width=6).pack(side="left",
                                                            padx=3)
        r = ttk.Frame(f2)
        r.pack(fill="x", padx=6, pady=2)
        ttk.Label(r, text="nx").pack(side="left")
        self.nx2_var = tk.StringVar(value="400")
        ttk.Entry(r, textvariable=self.nx2_var, width=6).pack(side="left",
                                                              padx=3)
        ttk.Label(r, text="ny").pack(side="left", padx=(8, 0))
        self.ny2_var = tk.StringVar(value="400")
        ttk.Entry(r, textvariable=self.ny2_var, width=6).pack(side="left",
                                                              padx=3)
        ttk.Label(r, text="插值").pack(side="left", padx=(8, 0))
        self.interp_var = tk.StringVar(value="3D-IDW")
        ttk.Combobox(r, textvariable=self.interp_var, width=9,
                     state="readonly",
                     values=["3D-IDW", "线性", "最近"]).pack(side="left",
                                                            padx=3)
        self.mask_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(f2, text="屏蔽腔外固体", variable=self.mask_var
                        ).pack(anchor="w", padx=6, pady=2)
        bb = ttk.Frame(f2)
        bb.pack(fill="x", padx=6, pady=2)
        self.b2 = {}
        for k, lab, val in (("xmin", "xmin", "-10"), ("xmax", "xmax", "90"),
                            ("ymin", "ymin", "-130"), ("ymax", "ymax", "10")):
            ttk.Label(bb, text=lab).pack(side="left")
            v = tk.StringVar(value=val)
            self.b2[k] = v
            ttk.Entry(bb, textvariable=v, width=6).pack(side="left", padx=2)
        ttk.Button(bb, text="聚焦腔体", width=8,
                   command=self.focus2d).pack(side="left", padx=(6, 0))
        ttk.Button(bb, text="远场", width=5,
                   command=self._set_farfield_defaults).pack(
            side="left", padx=(3, 0))
        fr = ttk.Frame(f2)
        fr.pack(fill="x", padx=6, pady=(0, 2))
        ttk.Button(fr, text="按 0.5λ 设远场范围", width=18,
                   command=self._set_farfield_defaults).pack(side="left")
        self.far2_lbl = ttk.Label(fr, text="", foreground=MUTED)
        self.far2_lbl.pack(side="left", padx=6)
        b = ttk.Frame(f2)
        b.pack(fill="x", padx=6, pady=(2, 6))
        ttk.Button(b, text="读取 2D 快照", width=13,
                   command=self.read2d).pack(side="left")
        self.lbl2 = ttk.Label(b, text="", foreground=MUTED)
        self.lbl2.pack(side="left", padx=8)

        # ---- 3D
        f3 = ttk.LabelFrame(par, text=" 3. 3D 盒子（MPT-3D） ")
        f3.pack(fill="x", padx=4, pady=6)
        r = ttk.Frame(f3)
        r.pack(fill="x", padx=6, pady=(6, 2))
        ttk.Label(r, text="nx").pack(side="left")
        self.nx3_var = tk.StringVar(value="120")
        ttk.Entry(r, textvariable=self.nx3_var, width=6).pack(side="left",
                                                              padx=3)
        ttk.Label(r, text="ny").pack(side="left", padx=(8, 0))
        self.ny3_var = tk.StringVar(value="120")
        ttk.Entry(r, textvariable=self.ny3_var, width=6).pack(side="left",
                                                              padx=3)
        ttk.Label(r, text="nz").pack(side="left", padx=(8, 0))
        self.nz3_var = tk.StringVar(value="40")
        ttk.Entry(r, textvariable=self.nz3_var, width=6).pack(side="left",
                                                              padx=3)
        ttk.Label(r, text="插值").pack(side="left", padx=(8, 0))
        self.interp3_var = tk.StringVar(value="3D-IDW")
        ttk.Combobox(r, textvariable=self.interp3_var, width=9,
                     state="readonly",
                     values=["3D-IDW", "最近"]).pack(side="left", padx=3)
        self.mask3_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(f3, text="屏蔽腔外固体（y<0 且腔外为 NaN）",
                        variable=self.mask3_var).pack(anchor="w", padx=6,
                                                      pady=2)
        bb = ttk.Frame(f3)
        bb.pack(fill="x", padx=6, pady=2)
        self.b3 = {}
        for k, lab, val in (("xmin", "xmin", "-10"), ("xmax", "xmax", "90"),
                            ("ymin", "ymin", "-130"), ("ymax", "ymax", "10"),
                            ("zmin", "zmin", "0"), ("zmax", "zmax", "60")):
            ttk.Label(bb, text=lab).pack(side="left")
            v = tk.StringVar(value=val)
            self.b3[k] = v
            ttk.Entry(bb, textvariable=v, width=5).pack(side="left", padx=1)
        ttk.Button(bb, text="聚焦腔体", width=8,
                   command=self.focus3d).pack(side="left", padx=(4, 0))
        ttk.Button(bb, text="远场", width=5,
                   command=self._set_farfield_defaults).pack(
            side="left", padx=(3, 0))
        fr = ttk.Frame(f3)
        fr.pack(fill="x", padx=6, pady=(0, 2))
        ttk.Button(fr, text="按 0.5λ 设远场范围", width=18,
                   command=self._set_farfield_defaults).pack(side="left")
        self.far3_lbl = ttk.Label(fr, text="", foreground=MUTED)
        self.far3_lbl.pack(side="left", padx=6)
        b = ttk.Frame(f3)
        b.pack(fill="x", padx=6, pady=(2, 6))
        ttk.Button(b, text="读取 3D 快照", width=13,
                   command=self.read3d).pack(side="left")
        self.lbl3 = ttk.Label(b, text="", foreground=MUTED)
        self.lbl3.pack(side="left", padx=8)

    # ================================================================ 参数
    def _params2d(self, strict=True):
        z = self._num(self.z_var.get(), None)
        h = self._num(self.h_var.get(), None)
        if z is None or h is None or h <= 0:
            if strict:
                raise ValueError("z / 厚度不合法。")
            return None
        nx = int(np.clip(self._num(self.nx2_var.get(), 400), 32, 2000))
        ny = int(np.clip(self._num(self.ny2_var.get(), 400), 32, 2000))
        b = [self._num(self.b2[k].get(), None)
             for k in ("xmin", "xmax", "ymin", "ymax")]
        if any(v is None for v in b):
            if strict:
                raise ValueError("2D 范围不完整。")
            return None
        method = {"3D-IDW": "idw", "线性": "linear",
                  "最近": "nearest"}.get(self.interp_var.get(), "idw")
        return dict(pos=z * 1e-3, h=h * 1e-3, nx=nx, ny=ny,
                    bounds=tuple(v * 1e-3 for v in b), method=method,
                    mask=bool(self.mask_var.get()), positions=None)

    def _params3d(self, strict=True):
        nx = int(np.clip(self._num(self.nx3_var.get(), 120), 20, 600))
        ny = int(np.clip(self._num(self.ny3_var.get(), 120), 20, 600))
        nz = int(np.clip(self._num(self.nz3_var.get(), 40), 8, 300))
        b = [self._num(self.b3[k].get(), None)
             for k in ("xmin", "xmax", "ymin", "ymax", "zmin", "zmax")]
        if any(v is None for v in b):
            if strict:
                raise ValueError("3D 范围不完整。")
            return None
        method = {"3D-IDW": "idw", "最近": "nearest"}.get(
            self.interp3_var.get(), "idw")
        return dict(nx=nx, ny=ny, nz=nz,
                    bounds=tuple(v * 1e-3 for v in b), method=method,
                    mask=bool(self.mask3_var.get()))

    def _key2d(self, p):
        return (os.path.abspath(self.mesh.path), p["pos"], p["h"], p["nx"],
                p["ny"], p["bounds"], p["method"], p["mask"],
                tuple(self.files))

    def _key3d(self, p):
        return (os.path.abspath(self.mesh.path), p["nx"], p["ny"], p["nz"],
                p["bounds"], p["method"], p["mask"], tuple(self.files))

    # ================================================================ 读取
    def _run_jobs(self, jobs, job_fn=None, tag="快照"):
        n = len(jobs)
        self._cancel = False
        nproc = mc.auto_nproc(n)
        self.pbar.configure(maximum=n, value=0)
        self._say("读取 %d 个%s：%s…"
                  % (n, tag, "并行 %d 进程" % nproc if nproc > 1 else "串行"))

        def on_done(k, nn, r):
            self.pbar.configure(
                value=min(float(nn), float(self.pbar["value"]) + 1.0))
            self._status("读取 %s %d/%d" % (tag, k + 1, nn))
            try:
                self.update()
            except Exception:
                pass

        kw = dict(mesh=self.mesh, mesh_path=self.mesh.path, nproc=nproc,
                  on_done=on_done, should_cancel=lambda: self._cancel,
                  on_msg=self._msg_pump)
        if job_fn is None:
            res = hc.map_jobs(jobs, **kw)
        else:
            res = mc.map_jobs(jobs, job_fn=job_fn, **kw)
        good = []
        for fn, r in zip([j["path"] for j in jobs], res):
            if not r or not r.get("ok"):
                msg = ((r or {}).get("error") or "未知错误").strip()
                self._say("  跳过 %s：%s"
                          % (os.path.basename(fn), msg.splitlines()[-1]),
                          clear=False)
                continue
            if not np.isfinite(r.get("t", np.nan)):
                continue
            good.append(r)
        good.sort(key=lambda r: r["t"])
        return good

    def read2d(self):
        if self._busy:
            return
        if self.mesh is None:
            messagebox.showinfo("提示", "先读取元数据。")
            return
        try:
            p = self._params2d()
        except Exception as e:
            messagebox.showwarning("参数", str(e))
            return
        self._busy = True
        t0 = time.time()
        try:
            good = self._load2d(p)
            self.lbl2.configure(
                text="%d 个有效快照，%.1f s" % (len(good), time.time() - t0))
            self._say("2D 快照：%d 个，%d×%d" % (len(good), p["nx"],
                                                  p["ny"]), clear=False)
            if hasattr(self, "flow_data_lbl"):
                self._flow_sync_data()
        except Exception:
            tb = traceback.format_exc(limit=4)
            self._say("2D 读取失败：\n" + tb)
            messagebox.showerror("2D 读取失败", tb)
        finally:
            self._busy = False
            self._status("就绪")
            self._refresh_sidebar()

    def read3d(self):
        if self._busy:
            return
        if self.mesh is None:
            messagebox.showinfo("提示", "先读取元数据。")
            return
        try:
            p = self._params3d()
        except Exception as e:
            messagebox.showwarning("参数", str(e))
            return
        self._busy = True
        t0 = time.time()
        try:
            good = self._load3d(p)
            self.lbl3.configure(
                text="%d 个有效快照，%.1f s" % (len(good), time.time() - t0))
            self._say("3D 快照：%d 个，%d×%d×%d"
                      % (len(good), p["nx"], p["ny"], p["nz"]), clear=False)
        except Exception:
            tb = traceback.format_exc(limit=4)
            self._say("3D 读取失败：\n" + tb)
            messagebox.showerror("3D 读取失败", tb)
        finally:
            self._busy = False
            self._status("就绪")
            self._refresh_sidebar()

    def _load2d(self, p):
        key = self._key2d(p)
        if self.key2d == key and self.good2d is not None:
            self._say("复用已读入的 2D 快照（%d 个）。" % len(self.good2d),
                      clear=False)
            return self.good2d
        jobs = [dict(path=fn, **p) for fn in self.files]
        good = self._run_jobs(jobs, None, "2D")
        if len(good) < 4:
            raise ValueError("有效 2D 快照不足（%d 个）。" % len(good))
        self.good2d, self.key2d = good, key
        self.mpt2 = None
        self.mpt2_f0 = None
        self.mpt_spod = None
        self.howe = None
        self.howe_f0 = None
        self.sync = self.flux = self.fb = None
        return good

    def _load3d(self, p):
        key = self._key3d(p)
        if self.key3d == key and self.good3d is not None:
            self._say("复用已读入的 3D 快照（%d 个）。" % len(self.good3d),
                      clear=False)
            return self.good3d
        jobs = [dict(path=fn, **p) for fn in self.files]
        good = self._run_jobs(jobs, m3.volume_job, "3D")
        if len(good) < 4:
            raise ValueError("有效 3D 快照不足（%d 个）。" % len(good))
        self.good3d, self.key3d = good, key
        self.mpt3 = None
        self.mpt3_f0 = None
        self.sync = self.flux = self.fb = None
        return good

    def clear2d(self):
        self.good2d = None
        self.key2d = None
        self.mpt2 = None
        self.mpt2_f0 = None
        self.mpt_spod = None
        self.howe = None
        self.howe_f0 = None
        self.sync = self.flux = self.fb = None
        self.flow_modal = None
        self._flow_mean_key = None
        if hasattr(self, "flow_data_lbl"):
            self._flow_sync_data()
        self._refresh_sidebar()

    def clear3d(self):
        self.good3d = None
        self.key3d = None
        self.mpt3 = None
        self.mpt3_f0 = None
        self.sync = self.flux = self.fb = None
        self._refresh_sidebar()

    # ================================================================ 页面3 MPT
    def _page_mpt(self):
        page = ttk.Frame(self.nb)
        self.nb.add(page, text="  ④ MPT 分解  ")
        left = ttk.Frame(page)
        left.pack(side="left", fill="y", padx=(4, 6), pady=4)

        f = ttk.LabelFrame(left, text=" 设置 ")
        f.pack(fill="x")
        r = ttk.Frame(f)
        r.pack(fill="x", padx=6, pady=(6, 2))
        ttk.Label(r, text="维度").pack(side="left")
        self.dim_var = tk.StringVar(value="3D")
        ttk.Combobox(r, textvariable=self.dim_var, width=6, state="readonly",
                     values=["2D", "3D"]).pack(side="left", padx=4)
        ttk.Label(r, text="方法").pack(side="left", padx=(8, 0))
        self.mpt_method_var = tk.StringVar(value="完整线性（S_H+S_A）")
        ttk.Combobox(r, textvariable=self.mpt_method_var, width=20,
                     state="readonly",
                     values=["完整线性（S_H+S_A）", "密度源（快速）"]).pack(
            side="left", padx=4)
        r = ttk.Frame(f)
        r.pack(fill="x", padx=6, pady=2)
        ttk.Label(r, text="数据源").pack(side="left")
        self.mpt_source_var = tk.StringVar(value="原始流场（f0 DFT）")
        cb_src = ttk.Combobox(
            r, textvariable=self.mpt_source_var, width=18,
            state="readonly",
            values=["原始流场（f0 DFT）", "SPOD 模态"])
        cb_src.pack(side="left", padx=3)
        cb_src.bind("<<ComboboxSelected>>", lambda e: self._draw_mpt())
        r = ttk.Frame(f)
        r.pack(fill="x", padx=6, pady=2)
        ttk.Label(r, text="f0 [Hz]").pack(side="left")
        self.f0_var = tk.StringVar(value="554.9")
        self.f0_cb = ttk.Combobox(r, textvariable=self.f0_var, width=9)
        self.f0_cb.pack(side="left", padx=3)
        ttk.Label(r, text="c0 [m/s]").pack(side="left", padx=(6, 0))
        self.c_var = tk.StringVar(value="343")
        ttk.Entry(r, textvariable=self.c_var, width=6).pack(side="left",
                                                            padx=3)
        ttk.Label(r, text="ρ0").pack(side="left", padx=(6, 0))
        self.rho_var = tk.StringVar(value="1.225")
        ttk.Entry(r, textvariable=self.rho_var, width=7).pack(side="left",
                                                              padx=3)
        r = ttk.Frame(f)
        r.pack(fill="x", padx=6, pady=2)
        ttk.Button(r, text="流场谱峰（腔底参考点）", width=22,
                   command=self.mpt_spectrum).pack(side="left")
        self.mpt_peak_lbl = ttk.Label(r, text="", foreground=MUTED)
        self.mpt_peak_lbl.pack(side="left", padx=6)
        r = ttk.Frame(f)
        r.pack(fill="x", padx=6, pady=2)
        ttk.Label(r, text="顶部边界").pack(side="left")
        self.mpt_bc_var = tk.StringVar(value="无反射（Sommerfeld）")
        ttk.Combobox(
            r, textvariable=self.mpt_bc_var, width=38, state="readonly",
            values=["p_A=0（开口）", "全 Neumann（封闭）",
                    "无反射（Sommerfeld）",
                    "远场 Neumann + 入口 Dirichlet（文献）",
                    "Liu & Gaitonde 开放空腔（远场 ψ 积分）"]).pack(
            side="left", padx=3)
        sf = ttk.LabelFrame(f, text=" SPOD-MPT（仅 2D） ")
        sf.pack(fill="x", padx=6, pady=2)
        r = ttk.Frame(sf)
        r.pack(fill="x", padx=4, pady=(4, 1))
        ttk.Label(r, text="块长").pack(side="left")
        self.mpt_spod_nfft_var = tk.StringVar(value="0")
        ttk.Entry(r, textvariable=self.mpt_spod_nfft_var, width=5).pack(
            side="left", padx=2)
        ttk.Label(r, text="重叠%").pack(side="left", padx=(4, 0))
        self.mpt_spod_overlap_var = tk.StringVar(value="50")
        ttk.Entry(r, textvariable=self.mpt_spod_overlap_var, width=4).pack(
            side="left", padx=2)
        ttk.Label(r, text="模态数").pack(side="left", padx=(4, 0))
        self.mpt_spod_nmodes_var = tk.StringVar(value="5")
        ttk.Entry(r, textvariable=self.mpt_spod_nmodes_var, width=4).pack(
            side="left", padx=2)
        r = ttk.Frame(sf)
        r.pack(fill="x", padx=4, pady=(1, 4))
        ttk.Label(r, text="频率 [Hz]").pack(side="left")
        self.mpt_spod_freq_var = tk.StringVar(value="554.9")
        ttk.Entry(r, textvariable=self.mpt_spod_freq_var, width=8).pack(
            side="left", padx=2)
        ttk.Label(r, text="阶").pack(side="left", padx=(4, 0))
        self.mpt_spod_rank_var = tk.StringVar(value="1")
        ttk.Entry(r, textvariable=self.mpt_spod_rank_var, width=4).pack(
            side="left", padx=2)
        ttk.Button(f, text="计算 MPT", width=16,
                   command=self.compute_mpt).pack(pady=(4, 2))
        self.mpt_info = ttk.Label(f, text="", foreground=INK2,
                                  wraplength=330, justify="left")
        self.mpt_info.pack(anchor="w", padx=6, pady=(2, 6))

        g = ttk.LabelFrame(left, text=" 显示 ")
        g.pack(fill="x", pady=6)
        r = ttk.Frame(g)
        r.pack(fill="x", padx=6, pady=(6, 2))
        self.mpt_field_var = tk.StringVar(value="|p_A|")
        ttk.Combobox(r, textvariable=self.mpt_field_var, width=14,
                     state="readonly",
                     values=["|p_A|", "|p_H|", "|p|", "p_A 实部", "p_H 实部",
                             "p 实部", "p_A 相位", "p_H 相位", "|p_A|/|p|",
                             "p_A(θ)", "p_H(θ)", "p(θ)"]).pack(
            side="left", padx=3)
        r = ttk.Frame(g)
        r.pack(fill="x", padx=6, pady=2)
        ttk.Label(r, text="切片").pack(side="left")
        self.mpt_plane_var = tk.StringVar(value="z")
        ttk.Combobox(r, textvariable=self.mpt_plane_var, width=4,
                     state="readonly",
                     values=["z", "y", "x"]).pack(side="left", padx=3)
        ttk.Label(r, text="位置 [mm]").pack(side="left", padx=(4, 0))
        self.mpt_pos_var = tk.StringVar(value="")
        ttk.Entry(r, textvariable=self.mpt_pos_var, width=6).pack(
            side="left", padx=2)
        ttk.Button(r, text="中间", width=5,
                   command=self._mpt_mid).pack(side="left")
        r = ttk.Frame(g)
        r.pack(fill="x", padx=6, pady=2)
        ttk.Label(r, text="色标 min").pack(side="left")
        self.mpt_cmin_var = tk.StringVar()
        ttk.Entry(r, textvariable=self.mpt_cmin_var, width=7).pack(
            side="left", padx=2)
        ttk.Label(r, text="max").pack(side="left", padx=(4, 0))
        self.mpt_cmax_var = tk.StringVar()
        ttk.Entry(r, textvariable=self.mpt_cmax_var, width=7).pack(
            side="left", padx=2)
        ttk.Button(r, text="自动", width=5,
                   command=self._mpt_auto_clim).pack(side="left", padx=3)
        r = ttk.Frame(g)
        r.pack(fill="x", padx=6, pady=2)
        ttk.Label(r, text="相位 θ").pack(side="left")
        self.theta_var = tk.DoubleVar(value=0.0)
        ttk.Scale(r, from_=0, to=360, variable=self.theta_var,
                  command=lambda v: self._draw_mpt()).pack(
            side="left", fill="x", expand=True, padx=4)
        self.theta_lbl = ttk.Label(r, text="0°", width=5)
        self.theta_lbl.pack(side="left")
        self.mpt_field_var.trace_add("write",
                                     lambda *a: self._draw_mpt())
        self.mpt_plane_var.trace_add("write",
                                     lambda *a: self._draw_mpt())
        self.mpt_pos_var.trace_add("write", lambda *a: self._draw_mpt())
        self.mpt_cmin_var.trace_add("write", lambda *a: self._draw_mpt())
        self.mpt_cmax_var.trace_add("write", lambda *a: self._draw_mpt())
        self.dim_var.trace_add("write", lambda *a: self._draw_mpt())

        right = ttk.Frame(page)
        right.pack(side="left", fill="both", expand=True, pady=4)
        self.mpt_nb = ttk.Notebook(right)
        self.mpt_nb.pack(fill="both", expand=True)

        fmap = ttk.Frame(self.mpt_nb)
        self.mpt_nb.add(fmap, text="  切片云图  ")
        self.fig_mpt = Figure(figsize=(9.4, 7.2), dpi=100, facecolor=SURF)
        self.can_mpt = FigureCanvasTkAgg(self.fig_mpt, master=fmap)
        tb = NavigationToolbar2Tk(self.can_mpt, fmap, pack_toolbar=False)
        tb.update()
        tb.pack(side="bottom", fill="x")
        self.can_mpt.get_tk_widget().pack(fill="both", expand=True)
        self.ax_mpt = self.fig_mpt.add_subplot(111)
        self.ax_mpt.set_facecolor(SURF)
        self.ax_mpt.text(0.5, 0.5, "读取快照后点『计算 MPT』",
                         transform=self.ax_mpt.transAxes, ha="center",
                         va="center", color=MUTED)
        self.ax_mpt.set_axis_off()
        self.can_mpt.draw_idle()

        fprof = ttk.Frame(self.mpt_nb)
        self.mpt_nb.add(fprof, text="  深度剖面  ")
        self.fig_prof = Figure(figsize=(9.4, 7.2), dpi=100, facecolor=SURF)
        self.can_prof = FigureCanvasTkAgg(self.fig_prof, master=fprof)
        tb2 = NavigationToolbar2Tk(self.can_prof, fprof, pack_toolbar=False)
        tb2.update()
        tb2.pack(side="bottom", fill="x")
        self.can_prof.get_tk_widget().pack(fill="both", expand=True)
        self.ax_prof = self.fig_prof.add_subplot(111)
        self.ax_prof.set_facecolor(SURF)
        self.ax_prof.text(0.5, 0.5, "计算后显示 x=40 mm 的幅值剖面",
                          transform=self.ax_prof.transAxes, ha="center",
                          va="center", color=MUTED)
        self.ax_prof.set_axis_off()
        self.can_prof.draw_idle()

    def _mpt_mid(self):
        r = self._active_mpt()
        if r is None:
            return
        if self.dim_var.get() == "2D":
            self.mpt_pos_var.set("%.1f" % (np.median(r["gv"]) * 1e3))
        else:
            k = self.mpt_plane_var.get()
            g = {"z": r["gw"], "y": r["gv"], "x": r["gu"]}[k]
            self.mpt_pos_var.set("%.1f" % (0.5 * (g[0] + g[-1]) * 1e3))

    def _mpt_auto_clim(self):
        self.mpt_cmin_var.set("")
        self.mpt_cmax_var.set("")
        self._draw_mpt()

    def _active_mpt(self):
        if (getattr(self, "mpt_source_var", None) is not None
                and self.mpt_source_var.get().startswith("SPOD")):
            return self.mpt_spod
        if self.dim_var.get() == "2D":
            return self.mpt2
        return self.mpt3

    def compute_mpt(self):
        if self._busy:
            self._say("MPT 点击被忽略：busy=True（上一次读取/计算未结束）。",
                      clear=False)
            return
        self._cancel = False
        if self.meta is None:
            messagebox.showinfo("提示", "先读取流场元数据。")
            return
        try:
            f0 = self._num(self.f0_var.get(), None)
            if f0 is None or f0 <= 0:
                raise ValueError("f0 必须是正数。")
            c0 = self._num(self.c_var.get(), 343.0)
            rho0 = self._num(self.rho_var.get(), 1.225)
            dim = self.dim_var.get()
            source = self.mpt_source_var.get()
            full = self.mpt_method_var.get().startswith("完整")
            bc_label = self.mpt_bc_var.get()
            top_bc = {"p_A=0（开口）": "dirichlet",
                      "全 Neumann（封闭）": "neumann",
                      "无反射（Sommerfeld）": "radiation",
                      "远场 Neumann + 入口 Dirichlet（文献）": "farfield",
                      "Liu & Gaitonde 开放空腔（远场 ψ 积分）":
                          "litpsi"}.get(bc_label, "dirichlet")
            top = bool(top_bc == "dirichlet")
            if dim == "3D" and top_bc == "litpsi":
                raise ValueError("开放空腔远场 ψ 积分边界目前只支持 2D。")
            if source.startswith("SPOD") and dim != "2D":
                raise ValueError("SPOD-MPT 目前只支持 2D。")
            if source.startswith("SPOD") and full:
                messagebox.showinfo(
                    "SPOD-MPT", "SPOD 源目前只支持密度源；"
                    "本次按密度源计算。")
                full = False
            spod_freq = self._num(self.mpt_spod_freq_var.get(), None)
            spod_rank = int(self._num(self.mpt_spod_rank_var.get(), 1))
            spod_nfft = int(self._num(self.mpt_spod_nfft_var.get(), 0))
            spod_overlap = float(self._num(
                self.mpt_spod_overlap_var.get(), 50.0))
            spod_nmodes = int(self._num(
                self.mpt_spod_nmodes_var.get(), 5))
            p2 = self._params2d() if dim == "2D" else None
            p3 = self._params3d() if dim == "3D" else None
        except Exception as e:
            messagebox.showwarning("参数", str(e))
            return
        self._busy = True
        t0 = time.time()
        self._goto(3)
        if source.startswith("SPOD"):
            self._say("计算 SPOD-MPT：N=%d，f≈%.2f Hz，阶 %d，顶部 %s"
                      % (len(self.files), spod_freq or f0, spod_rank,
                         bc_label))
            self.pbar.configure(maximum=1000, value=0)

            def done_spod(r):
                self.mpt_spod = r
                self.mpt_spod_f0 = float(r["f0"])
                self.dim_var.set("2D")
                self._mpt_mid()
                self._draw_mpt()
                txt = ("SPOD-MPT f=%.2f Hz，阶次已选，声能占比=%.3g"
                       % (r["f0"], r["acoustic_ratio"]))
                self.mpt_info.configure(text=txt)
                self._say("SPOD-MPT 完成：%s，用时 %.1f s"
                          % (txt, time.time() - t0), clear=False)
                self.sync = self.flux = self.fb = None

            payload = dict(
                f0=float(f0), c0=float(c0),
                nfft=spod_nfft, overlap=spod_overlap,
                nmodes=spod_nmodes, freq=spod_freq, rank=spod_rank,
                top_bc=top_bc,
                load=dict(kind="2d", mesh_path=self.mesh.path,
                          files=tuple(self.files), params=p2))
            self._run_process("spod_mpt", payload, done_spod,
                              key=("2d", self._key2d(p2)))
            return
        try:
            if dim == "2D":
                self._say("计算 MPT-2D：N=%d，f0=%.2f Hz，%s，顶部 %s"
                          % (len(self.files), f0,
                             "完整线性 S_H+S_A" if full else "密度源",
                             bc_label))
                self.pbar.configure(maximum=1000, value=0)
                key = ("2d", self._key2d(p2))
            else:
                self._say("计算 MPT-3D：N=%d，f0=%.2f Hz，%s，顶部 %s"
                          % (len(self.files), f0,
                             "完整线性" if full else "密度源",
                             bc_label))
                self.pbar.configure(maximum=1000, value=0)
                key = ("3d", self._key3d(p3))
        except Exception:
            tb = traceback.format_exc(limit=4)
            self._busy = False
            self._say("MPT 准备失败：\n" + tb)
            messagebox.showerror("MPT 失败", tb)
            return

        def done(r):
            if dim == "2D":
                self.mpt2 = r
                self.mpt2_f0 = float(f0)
                self.dim_var.set("2D")
            else:
                self.mpt3 = r
                self.mpt3_f0 = float(f0)
                self.dim_var.set("3D")
            self._mpt_mid()
            self._draw_mpt()
            txt = ("N=%d，声能占比=%.3g，%s"
                   % (r["N"], r["acoustic_ratio"],
                      "完整线性" if full else "密度源"))
            if "residual" in r:
                txt += "，残差=%.3g" % r["residual"]
            self.mpt_info.configure(text=txt)
            self._say("MPT 完成：%s，用时 %.1f s"
                      % (txt, time.time() - t0), clear=False)
            self.sync = self.flux = self.fb = None

        if self._cancel:
            self._busy = False
            self._cancel = False
            self._status("已取消")
            self._say("已取消 MPT 读取。", clear=False)
            return
        payload = dict(
            dim=dim, full=bool(full), f0=float(f0),
            rho0=float(rho0), c0=float(c0), top=bool(top),
            top_bc=str(top_bc),
            load=dict(kind=("2d" if dim == "2D" else "3d"),
                      mesh_path=self.mesh.path, files=tuple(self.files),
                      params=(p2 if dim == "2D" else p3)))
        self._run_process("mpt", payload, done, key=key)

    def _draw_mpt(self):
        r = self._active_mpt()
        if r is None:
            return
        self.theta_lbl.configure(text="%.0f°" % float(self.theta_var.get()))
        if self.dim_var.get() == "3D":
            Z, X, Y, xl, yl, lab, kind, pos = self._mpt_slice(r)
        else:
            Z, X, Y, xl, yl, lab, kind, pos = self._mpt_plane2(r)
        if Z is None:
            return
        vmin, vmax = self._mpt_lim(Z, kind)
        self.fig_mpt.clf()
        ax = self.fig_mpt.add_axes([0.10, 0.10, 0.74, 0.80])
        ax.set_facecolor(SURF)
        cmap = (CMAP_PHASE if kind == "phase"
                else CMAP_ABS if kind == "abs" else CMAP_SIGNED)
        im = ax.imshow(np.ma.masked_invalid(Z), origin="lower",
                       aspect="equal",
                       extent=[X[0] * 1e3, X[-1] * 1e3,
                               Y[0] * 1e3, Y[-1] * 1e3],
                       cmap=cmap, vmin=vmin, vmax=vmax,
                       interpolation="nearest")
        cax = self.fig_mpt.add_axes([0.855, 0.15, 0.022, 0.70])
        cb = self.fig_mpt.colorbar(im, cax=cax)
        cb.ax.tick_params(labelsize=8)
        ax.set_xlabel(xl)
        ax.set_ylabel(yl)
        ax.set_title("%s   %s   f0=%.1f Hz   N=%d"
                     % (lab, pos, r["f0"], r["N"]))
        self.ax_mpt = ax
        self.can_mpt.draw_idle()
        self._draw_mpt_profile()

    def _draw_mpt_profile(self):
        r = self._active_mpt()
        prof = (r or {}).get("prof")
        if prof is None:
            return
        y = np.asarray(prof["y"], float) * 1e3
        self.fig_prof.clf()
        ax = self.fig_prof.add_axes([0.11, 0.12, 0.84, 0.78])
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
        loc = ("x=40 mm, z=中面" if self.dim_var.get() == "3D"
               else "x=40 mm")
        ax.set_title("%s 的幅值剖面   f0=%.1f Hz" % (loc, r["f0"]))
        ax.legend(loc="best", fontsize=8, frameon=False)
        ax.grid(color=GRID, lw=0.6)
        self.ax_prof = ax
        self.can_prof.draw_idle()

    def mpt_spectrum(self):
        self._cancel = False
        if self.meta is None:
            messagebox.showinfo("提示", "先读取流场元数据。")
            return
        if not self.files:
            messagebox.showinfo("提示", "先选择 .pyfrs 文件。")
            return
        try:
            dim = self.dim_var.get()
            p2 = self._params2d() if dim == "2D" else None
            p3 = self._params3d() if dim == "3D" else None
        except Exception as e:
            messagebox.showwarning("参数", str(e))
            return
        key = (("2d", self._key2d(p2)) if dim == "2D"
               else ("3d", self._key3d(p3)))
        payload = dict(
            dim=dim,
            load=dict(kind=("2d" if dim == "2D" else "3d"),
                      mesh_path=self.mesh.path, files=tuple(self.files),
                      params=(p2 if dim == "2D" else p3)))

        def done(r):
            peak = r.get("peak")
            if peak is None:
                return
            self.f0_var.set("%.2f" % peak)
            f = np.asarray(r.get("freq", []), float)
            a = np.asarray(r.get("amp", []), float)
            if f.size:
                vals = ["%.2f" % x for x in f if 50 <= x <= 5000]
                step = max(1, len(vals) // 400)
                self.f0_cb.configure(values=vals[::step])
                top = []
                for ii in np.argsort(a)[::-1]:
                    if 50 <= f[ii] <= 5000 and all(
                            abs(f[ii] - t) > 20 for t in top):
                        top.append(float(f[ii]))
                    if len(top) >= 5:
                        break
                tops = "、".join("%.1f" % v for v in top)
            else:
                tops = "%.1f" % peak
            self.mpt_peak_lbl.configure(text="谱峰 %.1f Hz" % peak)
            self._say("流场谱峰：%.2f Hz（%s 参考点 %s），前 5 峰 %s"
                      % (peak, dim,
                         ", ".join("%.1f" % (v * 1e3) for v in r["ref"]),
                         tops), clear=False)

        self._run_process("spectrum", payload, done, key=key)

    def _mpt_plane2(self, r):
        th = np.deg2rad(float(self.theta_var.get()))
        e = np.exp(1j * th)
        k = self.mpt_field_var.get()
        src = {"|p_A|": np.abs(r["pa"]), "|p_H|": np.abs(r["ph"]),
               "|p|": np.abs(r["hat"]["p"]), "p_A 实部": np.real(r["pa"]),
               "p_H 实部": np.real(r["ph"]),
               "p 实部": np.real(r["hat"]["p"]),
               "p_A 相位": np.angle(r["pa"]),
               "p_H 相位": np.angle(r["ph"]),
               "p_A(θ)": np.real(r["pa"] * e),
               "p_H(θ)": np.real(r["ph"] * e),
               "p(θ)": np.real(r["hat"]["p"] * e)}
        if k == "|p_A|/|p|":
            with np.errstate(invalid="ignore", divide="ignore"):
                Z = np.abs(r["pa"]) / np.maximum(np.abs(r["hat"]["p"]),
                                                 1e-30)
            return (Z, r["gu"], r["gv"], "x [mm]", "y [mm]",
                    "|p_A|/|p|", "abs", "")
        Z = src.get(k, np.abs(r["pa"]))
        kind = ("phase" if "相位" in k else
                "abs" if k.startswith("|") else "signed")
        return Z, r["gu"], r["gv"], "x [mm]", "y [mm]", k, kind, ""

    def _mpt_slice(self, r):
        plane = self.mpt_plane_var.get()
        pos = self._num(self.mpt_pos_var.get(), None)
        th = np.deg2rad(float(self.theta_var.get()))
        e = np.exp(1j * th)
        k = self.mpt_field_var.get()

        def fld(a):
            if k == "|p_A|":
                return np.abs(a["pa"])
            if k == "|p_H|":
                return np.abs(a["ph"])
            if k == "|p|":
                return np.abs(a["hat"]["p"])
            if k == "p_A 实部":
                return np.real(a["pa"])
            if k == "p_H 实部":
                return np.real(a["ph"])
            if k == "p 实部":
                return np.real(a["hat"]["p"])
            if k == "p_A 相位":
                return np.angle(a["pa"])
            if k == "p_H 相位":
                return np.angle(a["ph"])
            if k == "|p_A|/|p|":
                with np.errstate(invalid="ignore", divide="ignore"):
                    return np.abs(a["pa"]) / np.maximum(
                        np.abs(a["hat"]["p"]), 1e-30)
            if k == "p_A(θ)":
                return np.real(a["pa"] * e)
            if k == "p_H(θ)":
                return np.real(a["ph"] * e)
            if k == "p(θ)":
                return np.real(a["hat"]["p"] * e)
            return np.abs(a["pa"])

        if plane == "z":
            kk = (int(np.argmin(np.abs(r["gw"] - pos * 1e-3)))
                  if pos is not None else len(r["gw"]) // 2)
            X, Y = r["gu"], r["gv"]
            g = lambda a: a[:, :, kk]
            xl, yl = "x [mm]", "y [mm]"
            posv = "z=%.1f mm" % (r["gw"][kk] * 1e3)
        elif plane == "y":
            kk = (int(np.argmin(np.abs(r["gv"] - pos * 1e-3)))
                  if pos is not None else len(r["gv"]) // 2)
            X, Y = r["gu"], r["gw"]
            g = lambda a: a[kk, :, :].T
            xl, yl = "x [mm]", "z [mm]"
            posv = "y=%.1f mm" % (r["gv"][kk] * 1e3)
        else:
            kk = (int(np.argmin(np.abs(r["gu"] - pos * 1e-3)))
                  if pos is not None else len(r["gu"]) // 2)
            X, Y = r["gw"], r["gv"]
            g = lambda a: a[:, kk, :]
            xl, yl = "z [mm]", "y [mm]"
            posv = "x=%.1f mm" % (r["gu"][kk] * 1e3)
        Z = g(fld(r))
        kind = ("phase" if "相位" in k else
                "abs" if k.startswith("|") else "signed")
        return Z, X, Y, xl, yl, k, kind, posv

    def _mpt_slice_complex(self, r):
        """当前切片上的 pa/ph/p 复场，用于完整 CSV 导出。"""
        if self.dim_var.get() != "3D":
            return (r["gu"], r["gv"], r["pa"], r["ph"],
                    r["hat"]["p"], "")
        plane = self.mpt_plane_var.get()
        pos = self._num(self.mpt_pos_var.get(), None)
        if plane == "z":
            kk = (int(np.argmin(np.abs(r["gw"] - pos * 1e-3)))
                  if pos is not None else len(r["gw"]) // 2)
            X, Y = r["gu"], r["gv"]
            cut = lambda a: a[:, :, kk]
            posv = "z=%.1f mm" % (r["gw"][kk] * 1e3)
        elif plane == "y":
            kk = (int(np.argmin(np.abs(r["gv"] - pos * 1e-3)))
                  if pos is not None else len(r["gv"]) // 2)
            X, Y = r["gu"], r["gw"]
            cut = lambda a: a[kk, :, :].T
            posv = "y=%.1f mm" % (r["gv"][kk] * 1e3)
        else:
            kk = (int(np.argmin(np.abs(r["gu"] - pos * 1e-3)))
                  if pos is not None else len(r["gu"]) // 2)
            X, Y = r["gw"], r["gv"]
            cut = lambda a: a[:, kk, :]
            posv = "x=%.1f mm" % (r["gu"][kk] * 1e3)
        return X, Y, cut(r["pa"]), cut(r["ph"]), cut(r["hat"]["p"]), posv

    def _mpt_cut(self, r, a):
        """把 3D 数组切到当前 MPT 切片；2D 原样返回。"""
        if self.dim_var.get() != "3D":
            return np.asarray(a)
        plane = self.mpt_plane_var.get()
        pos = self._num(self.mpt_pos_var.get(), None)
        if plane == "z":
            kk = (int(np.argmin(np.abs(r["gw"] - pos * 1e-3)))
                  if pos is not None else len(r["gw"]) // 2)
            return np.asarray(a)[:, :, kk]
        if plane == "y":
            kk = (int(np.argmin(np.abs(r["gv"] - pos * 1e-3)))
                  if pos is not None else len(r["gv"]) // 2)
            return np.asarray(a)[kk, :, :].T
        kk = (int(np.argmin(np.abs(r["gu"] - pos * 1e-3)))
              if pos is not None else len(r["gu"]) // 2)
        return np.asarray(a)[:, kk, :]

    def _mpt_lim(self, Z, kind):
        cmin = self._num(self.mpt_cmin_var.get(), None)
        cmax = self._num(self.mpt_cmax_var.get(), None)
        if cmin is not None and cmax is not None and cmax > cmin:
            return cmin, cmax
        v = Z[np.isfinite(Z)]
        if v.size == 0:
            return -1, 1
        if kind == "phase":
            return -np.pi, np.pi
        if kind == "abs":
            hi = float(np.percentile(v, 99.5))
            if self.mpt_field_var.get() == "|p_A|/|p|":
                return 0.0, max(1.0, hi)
            return 0.0, (hi if hi > 0 else 1.0)
        a = float(np.percentile(np.abs(v), 99.5))
        if a <= 0:
            return -1.0, 1.0
        return -a, a

    # ================================================================ 页面4 耦合
    def _page_couple(self):
        page = ttk.Frame(self.nb)
        self.nb.add(page, text="  ⑤ 口部耦合  ")
        left = ttk.Frame(page)
        left.pack(side="left", fill="y", padx=(4, 6), pady=4)
        f = ttk.LabelFrame(left, text=" 设置 ")
        f.pack(fill="x")
        r = ttk.Frame(f)
        r.pack(fill="x", padx=6, pady=(6, 2))
        ttk.Label(r, text="数据源").pack(side="left")
        self.couple_src_var = tk.StringVar(value="3D")
        ttk.Combobox(r, textvariable=self.couple_src_var, width=6,
                     state="readonly", values=["3D", "2D"]).pack(
            side="left", padx=4)
        r = ttk.Frame(f)
        r.pack(fill="x", padx=6, pady=2)
        ttk.Label(r, text="口部 y [mm]").pack(side="left")
        self.cp_y_var = tk.StringVar(value="0")
        ttk.Entry(r, textvariable=self.cp_y_var, width=7).pack(side="left",
                                                               padx=3)
        ttk.Label(r, text="χ").pack(side="left", padx=(8, 0))
        self.cp_ref_var = tk.StringVar(value="腔底 p_A")
        ttk.Combobox(r, textvariable=self.cp_ref_var, width=10,
                     state="readonly",
                     values=["腔底 p_A", "腔底总压 p"]).pack(side="left",
                                                           padx=3)
        self.cp_span_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(f, text="展向平均 v̂（3D）",
                        variable=self.cp_span_var).pack(anchor="w", padx=6,
                                                        pady=2)
        self.cp_int_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(f, text="口部通量：显示流向积分 ∫dx",
                        variable=self.cp_int_var,
                        command=self._draw_flux).pack(anchor="w", padx=6,
                                                      pady=2)
        ttk.Button(f, text="更新相位同步", width=15,
                   command=self.compute_sync).pack(pady=(4, 2))
        ttk.Button(f, text="更新口部质量流率", width=15,
                   command=self.compute_flux).pack(pady=(0, 4))
        r = ttk.Frame(f)
        r.pack(fill="x", padx=6, pady=(4, 2))
        ttk.Label(r, text="f1/f2/f3 [Hz]").pack(side="left")
        self.f14_f1_var = tk.StringVar(value="554.9")
        self.f14_f2_var = tk.StringVar(value="1109.8")
        self.f14_f3_var = tk.StringVar(value="1664.7")
        for var in (self.f14_f1_var, self.f14_f2_var, self.f14_f3_var):
            ttk.Entry(r, textvariable=var, width=6).pack(side="left", padx=1)
        ttk.Button(f, text="按 f0 谐波填充", width=14,
                   command=self.fill_f14_harmonics).pack(pady=(2, 1))
        ttk.Button(f, text="更新 Fig.14 多频", width=15,
                   command=self.compute_fig14).pack(pady=(1, 1))
        ttk.Button(f, text="导出 Fig.14 CSV", width=15,
                   command=self.save_fig14).pack(pady=(0, 3))
        self.cp_info = ttk.Label(f, text="", foreground=INK2,
                                 wraplength=320, justify="left")
        self.cp_info.pack(anchor="w", padx=6, pady=(0, 6))

        right = ttk.Frame(page)
        right.pack(side="left", fill="both", expand=True, pady=4)
        self.cp_nb = ttk.Notebook(right)
        self.cp_nb.pack(fill="both", expand=True)
        fs = ttk.Frame(self.cp_nb)
        self.cp_nb.add(fs, text="  相位同步  ")
        self.fig_sync = Figure(figsize=(9.4, 7.0), dpi=100, facecolor=SURF)
        self.can_sync = FigureCanvasTkAgg(self.fig_sync, master=fs)
        tbs = NavigationToolbar2Tk(self.can_sync, fs, pack_toolbar=False)
        tbs.update()
        tbs.pack(side="bottom", fill="x")
        self.can_sync.get_tk_widget().pack(fill="both", expand=True)
        self.ax_sync = self.fig_sync.add_subplot(111)
        self.ax_sync.set_facecolor(SURF)
        self.ax_sync.text(0.5, 0.5, "MPT 后点『更新相位同步』",
                          transform=self.ax_sync.transAxes, ha="center",
                          va="center", color=MUTED)
        self.ax_sync.set_axis_off()

        ff = ttk.Frame(self.cp_nb)
        self.cp_nb.add(ff, text="  口部质量流率  ")
        self.fig_flux = Figure(figsize=(9.4, 7.0), dpi=100, facecolor=SURF)
        self.can_flux = FigureCanvasTkAgg(self.fig_flux, master=ff)
        tbf = NavigationToolbar2Tk(self.can_flux, ff, pack_toolbar=False)
        tbf.update()
        tbf.pack(side="bottom", fill="x")
        self.can_flux.get_tk_widget().pack(fill="both", expand=True)
        self.ax_flux = self.fig_flux.add_subplot(111)
        self.ax_flux.set_facecolor(SURF)
        self.ax_flux.text(0.5, 0.5, "MPT 后点『更新口部质量流率』",
                          transform=self.ax_flux.transAxes, ha="center",
                          va="center", color=MUTED)
        self.ax_flux.set_axis_off()
        self.can_sync.draw_idle()
        self.can_flux.draw_idle()

        f14 = ttk.Frame(self.cp_nb)
        self.cp_nb.add(f14, text="  Fig.14 多频  ")
        self.fig_f14 = Figure(figsize=(9.4, 7.6), dpi=100, facecolor=SURF)
        self.can_f14 = FigureCanvasTkAgg(self.fig_f14, master=f14)
        t14 = NavigationToolbar2Tk(self.can_f14, f14, pack_toolbar=False)
        t14.update()
        t14.pack(side="bottom", fill="x")
        self.can_f14.get_tk_widget().pack(fill="both", expand=True)
        ax14 = self.fig_f14.add_subplot(111)
        ax14.set_facecolor(SURF)
        ax14.text(0.5, 0.5,
                  "3D MPT 后点『更新 Fig.14 多频』",
                  transform=ax14.transAxes, ha="center", va="center",
                  color=MUTED)
        ax14.set_axis_off()
        self.can_f14.draw_idle()

    def _couple_res(self):
        src = self.couple_src_var.get()
        if src == "3D":
            return self.mpt3, "3D"
        return self.mpt2, "2D"

    def compute_sync(self):
        if self._busy:
            return
        r, dim = self._couple_res()
        if r is None:
            messagebox.showinfo("提示", "先计算对应维度的 MPT。")
            return
        try:
            y = self._num(self.cp_y_var.get(), 0.0) * 1e-3
            ref = ("pa" if self.cp_ref_var.get().startswith("腔底 p_A")
                   else "p")
            if dim == "3D":
                ps = m3.phase_sync3d(
                    r, y_mouth=y, ref=ref,
                    span_avg=bool(self.cp_span_var.get()))
            else:
                ps = mc.phase_sync2d(r, y_mouth=y, ref=ref)
        except Exception as e:
            messagebox.showwarning("相位同步", str(e))
            return
        ps["f0"] = r["f0"]
        ps["dim"] = dim
        self.sync = ps
        self._draw_sync()
        self.cp_nb.select(0)
        self.cp_info.configure(text=(
            "%s  y=%.1f mm，χ 在 y=%.1f mm\n"
            "cosΔΦ 均值=%.2f，cos>0.5 占比=%.0f%%，|v̂|峰 x=%.1f mm"
            % (dim, ps["y_used"] * 1e3, ps["base_y"] * 1e3,
               ps["cos_mean"], 100 * ps["frac_inphase"],
               ps["x_peak"] * 1e3)))
        self._say("相位同步（%s）：cos 均值 %.2f" % (dim, ps["cos_mean"]),
                  clear=False)
        self._refresh_sidebar()

    def _draw_sync(self):
        ps = self.sync
        if ps is None:
            return
        x = ps["x"] * 1e3
        self.fig_sync.clf()
        gs = self.fig_sync.add_gridspec(2, 1, height_ratios=[1.25, 1.0],
                                        hspace=0.10)
        ax1 = self.fig_sync.add_subplot(gs[0])
        ax2 = self.fig_sync.add_subplot(gs[1], sharex=ax1)
        for ax in (ax1, ax2):
            ax.set_facecolor(SURF)
            ax.grid(color=GRID, lw=0.6)
            ax.axvspan(ps["cav_x"][0] * 1e3, ps["cav_x"][1] * 1e3,
                       color="#000000", alpha=0.04, lw=0)
        ax1.plot(x, ps["V_abs"], "-", color="#2a78d6", lw=1.8)
        ax1.set_ylabel("|v̂|  [m/s]")
        ax1.set_title("口部竖向速度与腔底%s的相位同步   f0=%.1f Hz"
                      % ("声压 p_A" if ps["ref"] == "pa" else "总压 p",
                         ps.get("f0", 0.0)), fontsize=9)
        ax2.axhspan(0, 1.02, color="#2a78d6", alpha=0.06, lw=0)
        ax2.axhspan(-1.02, 0, color="#eb6834", alpha=0.06, lw=0)
        ax2.plot(x, ps["cosdiff"], "-", color=INK1, lw=1.4)
        ax2.axhline(0, color=MUTED, lw=0.8)
        ax2.set_ylim(-1.05, 1.05)
        ax2.set_ylabel("cos ΔΦ")
        ax2.set_xlabel("x [mm]")
        ax2.text(0.01, 0.92, "同相（声场驱动）", transform=ax2.transAxes,
                 fontsize=8, color="#2a78d6", va="top")
        ax2.text(0.01, 0.08, "反相", transform=ax2.transAxes, fontsize=8,
                 color="#eb6834", va="bottom")
        self.ax_sync = ax1
        self.can_sync.draw_idle()

    def fill_f14_harmonics(self):
        f0 = self._num(self.f0_var.get(), 0.0)
        if f0 <= 0:
            messagebox.showinfo("提示", "先设 f0。")
            return
        self.f14_f1_var.set("%.2f" % f0)
        self.f14_f2_var.set("%.2f" % (2.0 * f0))
        self.f14_f3_var.set("%.2f" % (3.0 * f0))

    def _f14_freqs(self):
        fs = []
        for var in (self.f14_f1_var, self.f14_f2_var, self.f14_f3_var):
            f = self._num(var.get(), None)
            if f is None or f <= 0:
                raise ValueError("f1/f2/f3 必须是正数。")
            fs.append(float(f))
        return np.array(fs, float)

    def compute_fig14(self):
        if self._busy:
            return
        self._cancel = False
        if self.couple_src_var.get() != "3D":
            messagebox.showinfo("提示", "Fig.14 多频目前只支持 3D 快照。")
            return
        self._busy = True
        try:
            freqs = self._f14_freqs()
            if self.good3d is None:
                raise ValueError("请先点“读取 3D 快照”以确定采样率。")
            p3 = self._params3d()
            t = np.array([r["t"] for r in self.good3d], float)
            dt = float(np.median(np.diff(t))) if t.size > 1 else 1.0
            if np.any(freqs >= 0.5 / dt):
                raise ValueError("f_i 必须小于 Nyquist（%.1f Hz）。"
                                 % (0.5 / dt))
            y = self._num(self.cp_y_var.get(), 0.0) * 1e-3
            ref = ("pa" if self.cp_ref_var.get().startswith("腔底 p_A")
                   else "p")
            c0 = self._num(self.c_var.get(), 343.0)
            rho0 = self._num(self.rho_var.get(), 1.225)
            bc_label = self.mpt_bc_var.get()
            top_bc = {"p_A=0（开口）": "dirichlet",
                      "全 Neumann（封闭）": "neumann",
                      "无反射（Sommerfeld）": "radiation",
                      "远场 Neumann + 入口 Dirichlet（文献）": "farfield",
                      "Liu & Gaitonde 开放空腔（远场 ψ 积分）":
                          "litpsi"}.get(bc_label, "dirichlet")
            top = bool(top_bc == "dirichlet")
            full = self.mpt_method_var.get().startswith("完整")
        except Exception as e:
            self._busy = False
            messagebox.showwarning("Fig.14", str(e))
            return

        if self._cancel:
            self._busy = False
            self._cancel = False
            self._status("已取消")
            self._say("已取消 Fig.14。", clear=False)
            return
        payload = dict(freqs=freqs, y=float(y), ref=ref,
                       rho0=float(rho0), c0=float(c0),
                       top=bool(top), top_bc=str(top_bc),
                       full=bool(full),
                       span=bool(self.cp_span_var.get()),
                       load=dict(kind="3d", mesh_path=self.mesh.path,
                                 files=tuple(self.files), params=p3))

        def done(ps):
            self.fig14_res = ps
            self._draw_fig14()
            self.cp_nb.select(2)
            self.cp_info.configure(text=(
                "Fig.14 多频  y=%.1f mm，χ=%s\n"
                "f = %s Hz；参考 |χ| = %s Pa"
                % (ps["y_used"] * 1e3,
                   "腔底 p_A" if ref == "pa" else "腔底总压 p",
                   ", ".join("%.1f" % f for f in freqs),
                   ", ".join("%.3g" % a for a in ps["chi_abs"]))))
            self._say("Fig.14 多频完成：f=%s Hz"
                      % ", ".join("%.1f" % f for f in freqs), clear=False)

        self._run_process("fig14", payload, done,
                          key=("3d", self._key3d(p3)))

    def _draw_fig14(self):
        ps = self.fig14_res
        if ps is None:
            return
        self.fig_f14.clf()
        gs = self.fig_f14.add_gridspec(3, 2, hspace=0.36, wspace=0.18)
        Lc = max(ps["cav_x"][1] - ps["cav_x"][0], 1e-9)
        xr = ps["x"] / Lc
        for i, f in enumerate(ps["freqs"]):
            axL = self.fig_f14.add_subplot(gs[i, 0])
            axR = self.fig_f14.add_subplot(gs[i, 1])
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
            axR.plot(xr[m], ps["cosdiff"][i][m], "-", color=INK1, lw=1.3)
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
        self.fig_f14.suptitle(
            "Ho & Kim Fig.14: mouth V vs cavity-bottom chi   "
            "y=%.1f mm   %s" % (
                ps["y_used"] * 1e3,
                "span-averaged" if ps.get("span_avg", True) else "mid-z"),
            fontsize=9)
        self.can_f14.draw_idle()

    def save_fig14(self):
        ps = self.fig14_res
        if ps is None:
            messagebox.showinfo("提示", "先点『更新 Fig.14 多频』。")
            return
        p = filedialog.asksaveasfilename(
            initialfile="PyFRSuite_Fig14_phase.csv",
            defaultextension=".csv", filetypes=[("CSV", "*.csv")])
        if not p:
            return
        Lc = max(ps["cav_x"][1] - ps["cav_x"][0], 1e-9)
        rows = []
        for i, f in enumerate(ps["freqs"]):
            for k, x in enumerate(ps["x"]):
                rows.append((f, x / Lc, ps["V_abs"][i, k],
                             np.rad2deg(ps["V_phase"][i, k]),
                             ps["dphi_deg"][i, k],
                             ps["cosdiff"][i, k]))
        with open(p, "w", encoding="utf-8", newline="\n") as fh:
            fh.write("# Fig.14 multi-frequency | y=%.6f m | ref=%s | "
                     "chi=%s\n" % (
                         ps["y_used"], ps["ref"],
                         ",".join("%.6g%+.6gj" % (c.real, c.imag)
                                  for c in ps["chi"])))
            fh.write("f_Hz,x_over_L,v_abs,v_phase_deg,"
                     "dphi_deg,cos_dphi\n")
            np.savetxt(fh, np.asarray(rows, float), delimiter=",",
                       fmt="%.7g", comments="")
        self._say("已保存 %s" % p, clear=False)

    def compute_flux(self):
        if self._busy:
            return
        r, dim = self._couple_res()
        if r is None:
            messagebox.showinfo("提示", "先计算对应维度的 MPT。")
            return
        try:
            y = self._num(self.cp_y_var.get(), 0.0) * 1e-3
            ref = ("pa" if self.cp_ref_var.get().startswith("腔底 p_A")
                   else "p")
            if dim == "3D":
                mf = m3.mouth_flux3d(r, y_mouth=y, ref=ref)
            else:
                mf = mc.mouth_flux2d(r, y_mouth=y, ref=ref)
        except Exception as e:
            messagebox.showwarning("口部通量", str(e))
            return
        mf["omega"] = 2 * np.pi * r["f0"]
        mf["dim"] = dim
        self.flux = mf
        self._draw_flux()
        self.cp_nb.select(1)
        dphi = np.angle(1j * mf["omega"] * mf["m_a"]
                        * np.conj(mf["chi"]))
        self.cp_info.configure(text=(
            "%s  ṁ_A=%.3g∠%.0f°，ṁ_H=%.3g∠%.0f°\n"
            "|ṁ_A|/|ṁ_H|=%.2f，phase(dm_A/dt,χ)=%.0f°，cos=%.2f"
            % (dim, abs(mf["m_a"]), np.rad2deg(np.angle(mf["m_a"])),
               abs(mf["m_h"]), np.rad2deg(np.angle(mf["m_h"])),
               abs(mf["m_a"]) / max(abs(mf["m_h"]), 1e-30),
               np.rad2deg(dphi), np.cos(dphi))))
        self._say("口部通量（%s）：|ṁ_A|=%.3g，|ṁ_H|=%.3g"
                  % (dim, abs(mf["m_a"]), abs(mf["m_h"])), clear=False)
        self._refresh_sidebar()

    def _draw_flux(self):
        mf = self.flux
        if mf is None:
            return
        om = mf["omega"]
        th = np.linspace(0, 360, 73)
        e = np.exp(1j * np.deg2rad(th))
        xmm = mf["x"] * 1e3
        Qa = np.real(np.outer(e, mf.get("Qa", mf.get("qA"))))
        Qh = np.real(np.outer(e, mf.get("Qh", mf.get("qH"))))
        self.fig_flux.clf()
        show_int = bool(getattr(self, "cp_int_var", None)
                        and self.cp_int_var.get())
        nrow = 4 if show_int else 3
        heights = [1, 1, 0.95, 0.9] if show_int else [1, 1, 0.95]
        gs = self.fig_flux.add_gridspec(nrow, 1,
                                        height_ratios=heights,
                                        hspace=0.55)
        ax1 = self.fig_flux.add_subplot(gs[0])
        ax2 = self.fig_flux.add_subplot(gs[1])
        ax3 = self.fig_flux.add_subplot(gs[2])
        ax4 = self.fig_flux.add_subplot(gs[3]) if show_int else None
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
            cb = self.fig_flux.colorbar(im, ax=ax, pad=0.01, fraction=0.03)
            cb.ax.tick_params(labelsize=7)
            ax.set_ylabel("θ [°]")
            unit = "∫dz [kg/(m·s)]" if "dz" in mf else "[kg/(m·s)]"
            ax.set_title("%s   %s   f0=%.1f Hz"
                         % (lab, unit, mf["f0"]), fontsize=8)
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
        ax3.set_title("dm_A/dt 与 χ（按各自最大值归一化）", fontsize=8)
        if ax4 is not None:
            qa = np.asarray(mf.get("Qa", mf.get("qA")), float)
            qh = np.asarray(mf.get("Qh", mf.get("qH")), float)
            dx = float(mf["x"][1] - mf["x"][0])
            ca = np.cumsum(qa) * dx
            ch = np.cumsum(qh) * dx
            ax4.set_facecolor(SURF)
            ax4.plot(xmm, np.abs(ca), "-", color="#2a78d6", lw=1.7,
                     label=r"$|\int_0^x q_A\,dx'|$")
            ax4.plot(xmm, np.abs(ch), "-", color="#eb6834", lw=1.4,
                     label=r"$|\int_0^x q_H\,dx'|$")
            ax4.set_xlabel("x [mm]")
            ax4.set_ylabel("累计积分")
            ax4.grid(color=GRID, lw=0.6)
            ax4.legend(loc="best", fontsize=7, frameon=False)
            ax4.set_title("流向累计积分（末端 = ṁ_A / ṁ_H）",
                          fontsize=8)
        self.ax_flux = ax1
        self.can_flux.draw_idle()

    # ================================================================ 页面5 Howe
    def _page_howe(self):
        page = ttk.Frame(self.nb)
        self.nb.add(page, text="  ⑥ Howe  ")
        left = ttk.Frame(page)
        left.pack(side="left", fill="y", padx=(4, 6), pady=4)
        f = ttk.LabelFrame(left, text=" 设置 ")
        f.pack(fill="x")
        r = ttk.Frame(f)
        r.pack(fill="x", padx=6, pady=(6, 2))
        ttk.Label(r, text="声压源").pack(side="left")
        self.howe_src_var = tk.StringVar(value="MPT 声压（密度源）")
        ttk.Combobox(r, textvariable=self.howe_src_var, width=24,
                     state="readonly",
                     values=["MPT 声压（密度源）",
                             "MPT 声压（完整线性 S_H+S_A）",
                             "总压 f0 分量",
                             "COMSOL 声压（由 p 求 u_a）",
                             "COMSOL 声压（直接用 u,v）"]).pack(
            side="left", padx=3)
        r = ttk.Frame(f)
        r.pack(fill="x", padx=6, pady=2)
        ttk.Label(r, text="展向 [mm]").pack(side="left")
        self.span_var = tk.StringVar(value="60")
        ttk.Entry(r, textvariable=self.span_var, width=6).pack(side="left",
                                                              padx=3)
        self.howe_spanavg_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(r, text="3D 展向平均",
                        variable=self.howe_spanavg_var).pack(
            side="left", padx=(4, 0))
        ttk.Label(r, text="参考 x,y [mm]").pack(side="left", padx=(6, 0))
        self.refx_var = tk.StringVar(value="40")
        ttk.Entry(r, textvariable=self.refx_var, width=5).pack(side="left",
                                                              padx=2)
        self.refy_var = tk.StringVar(value="-110")
        ttk.Entry(r, textvariable=self.refy_var, width=5).pack(side="left",
                                                              padx=2)
        r = ttk.Frame(f)
        r.pack(fill="x", padx=6, pady=2)
        ttk.Label(r, text="切片平滑 [mm]").pack(side="left")
        self.howe_smooth_var = tk.StringVar(value="0.5")
        ttk.Entry(r, textvariable=self.howe_smooth_var, width=5).pack(
            side="left", padx=3)
        ttk.Label(r, text="0=不平滑；腔口竖条纹建议 0.5–1",
                  foreground=MUTED).pack(side="left", padx=2)
        r = ttk.Frame(f)
        r.pack(fill="x", padx=6, pady=2)
        ttk.Label(r, text="COMSOL").pack(side="left")
        self.cs_var = tk.StringVar()
        ttk.Entry(r, textvariable=self.cs_var, width=18).pack(side="left",
                                                              padx=2)
        ttk.Button(r, text="浏览…", width=6,
                   command=self.choose_comsol).pack(side="left")
        ttk.Button(r, text="读取", width=5,
                   command=self.read_comsol).pack(side="left", padx=2)
        r = ttk.Frame(f)
        r.pack(fill="x", padx=6, pady=2)
        ttk.Label(r, text="COMSOL 平滑").pack(side="left")
        self.cs_smooth_var = tk.StringVar(value="4")
        ttk.Entry(r, textvariable=self.cs_smooth_var, width=4).pack(
            side="left", padx=2)
        ttk.Label(r, text="mm").pack(side="left")
        self.cs_align_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(r, text="自动对齐", variable=self.cs_align_var
                        ).pack(side="left", padx=4)
        ttk.Button(r, text="对齐", width=5,
                   command=self._howe_auto_align).pack(side="left")
        r = ttk.Frame(f)
        r.pack(fill="x", padx=6, pady=(2, 4))
        ttk.Label(r, text="dx,dy,缩放").pack(side="left")
        self.cs_dx_var = tk.StringVar(value="0")
        self.cs_dy_var = tk.StringVar(value="0")
        self.cs_scale_var = tk.StringVar(value="1")
        for v in (self.cs_dx_var, self.cs_dy_var, self.cs_scale_var):
            ttk.Entry(r, textvariable=v, width=5).pack(side="left", padx=2)
        ttk.Button(f, text="计算 Howe", width=16,
                   command=self.compute_howe).pack(pady=(4, 2))
        self.howe_info = ttk.Label(f, text="", foreground=INK2,
                                   wraplength=330, justify="left")
        self.howe_info.pack(anchor="w", padx=6, pady=(0, 6))

        g = ttk.LabelFrame(left, text=" 显示 ")
        g.pack(fill="x", pady=6)
        r = ttk.Frame(g)
        r.pack(fill="x", padx=6, pady=(6, 2))
        self.howe_field_var = tk.StringVar(value="P_H")
        ttk.Combobox(r, textvariable=self.howe_field_var, width=14,
                     state="readonly",
                     values=["P_H", "P11", "P12", "P21", "P22",
                             "|P_H|", "p_a 实部", "|p_a|",
                             "u_a 实部", "v_a 实部", "|u_a|",
                             "ω′ 实部", "|ω′|", "Ω0"]).pack(side="left",
                                                           padx=3)
        r = ttk.Frame(g)
        r.pack(fill="x", padx=6, pady=2)
        ttk.Label(r, text="显示平滑 [mm]").pack(side="left")
        self.dsm_var = tk.StringVar(value="0")
        ttk.Entry(r, textvariable=self.dsm_var, width=5).pack(side="left",
                                                              padx=3)
        self.inst_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(r, text="瞬时 P(t)",
                        variable=self.inst_var).pack(side="left", padx=4)
        r = ttk.Frame(g)
        r.pack(fill="x", padx=6, pady=2)
        ttk.Label(r, text="相位 θ").pack(side="left")
        self.h_th_var = tk.DoubleVar(value=0.0)
        ttk.Scale(r, from_=0, to=360, variable=self.h_th_var,
                  command=lambda v: self._draw_howe()).pack(
            side="left", fill="x", expand=True, padx=4)
        self.h_th_lbl = ttk.Label(r, text="0°", width=5)
        self.h_th_lbl.pack(side="left")
        self.howe_field_var.trace_add("write",
                                      lambda *a: self._draw_howe())
        self.inst_var.trace_add("write", lambda *a: self._draw_howe())
        r = ttk.Frame(g)
        r.pack(fill="x", padx=6, pady=2)
        self.howe_play_btn = ttk.Button(
            r, text="播放 P(t)", width=10, command=self.howe_play)
        self.howe_play_btn.pack(side="left")
        ttk.Label(r, text="fps").pack(side="left", padx=(4, 0))
        self.howe_fps_var = tk.StringVar(value="8")
        ttk.Entry(r, textvariable=self.howe_fps_var, width=4).pack(
            side="left", padx=2)
        ttk.Label(r, text="步长°").pack(side="left", padx=(4, 0))
        self.howe_step_var = tk.StringVar(value="15")
        ttk.Entry(r, textvariable=self.howe_step_var, width=4).pack(
            side="left", padx=2)
        r = ttk.Frame(g)
        r.pack(fill="x", padx=6, pady=2)
        ttk.Label(r, text="查询点 x,y").pack(side="left")
        self.howe_qx_var = tk.StringVar(value="40")
        self.howe_qy_var = tk.StringVar(value="-60")
        ttk.Entry(r, textvariable=self.howe_qx_var, width=5).pack(
            side="left", padx=2)
        ttk.Entry(r, textvariable=self.howe_qy_var, width=5).pack(
            side="left", padx=2)
        ttk.Button(r, text="查询", width=6,
                   command=self.howe_query).pack(side="left", padx=2)
        r = ttk.Frame(g)
        r.pack(fill="x", padx=6, pady=(2, 6))
        ttk.Label(r, text="分区 x 宽").pack(side="left")
        self.howe_bin_var = tk.StringVar(value="10")
        ttk.Entry(r, textvariable=self.howe_bin_var, width=5).pack(
            side="left", padx=2)
        ttk.Label(r, text="mm").pack(side="left")
        ttk.Button(r, text="导出分区 CSV", width=12,
                   command=self.export_howe_partition_csv).pack(
            side="left", padx=4)
        self.howe_inst_after = None
        self.howe_playing = False

        right = ttk.Frame(page)
        right.pack(side="left", fill="both", expand=True, pady=4)
        self.fig_howe = Figure(figsize=(9.4, 7.2), dpi=100, facecolor=SURF)
        self.can_howe = FigureCanvasTkAgg(self.fig_howe, master=right)
        tbh = NavigationToolbar2Tk(self.can_howe, right, pack_toolbar=False)
        tbh.update()
        tbh.pack(side="bottom", fill="x")
        self.can_howe.get_tk_widget().pack(fill="both", expand=True)
        self.ax_howe = self.fig_howe.add_subplot(111)
        self.ax_howe.set_facecolor(SURF)
        self.ax_howe.text(0.5, 0.5, "读取 2D 快照后点『计算 Howe』",
                          transform=self.ax_howe.transAxes, ha="center",
                          va="center", color=MUTED)
        self.ax_howe.set_axis_off()
        self.can_howe.draw_idle()

    def choose_comsol(self):
        p = filedialog.askopenfilename(
            title="选择 COMSOL 声场",
            filetypes=[("COMSOL 文本/VTU/NPZ", "*.txt *.csv *.vtu *.npz"),
                       ("所有文件", "*.*")])
        if p:
            self.cs_var.set(p)
            self.howe_src_var.set("COMSOL 声压（由 p 求 u_a）")
            self.read_comsol()

    def read_comsol(self):
        p = self.cs_var.get().strip()
        if not p or not os.path.isfile(p):
            messagebox.showinfo("提示", "请选择 COMSOL 声场文件。")
            return
        try:
            self.cs = hc.read_comsol(p)
            self._say("已读取 COMSOL：%s（%d 点）"
                      % (os.path.basename(p), self.cs["n"]), clear=False)
            if self.cs_align_var.get():
                self._howe_auto_align()
        except Exception:
            tb = traceback.format_exc(limit=4)
            self._say("COMSOL 读取失败：\n" + tb)
            messagebox.showerror("COMSOL 失败", tb)

    def _howe_auto_align(self):
        if self.cs is None:
            messagebox.showinfo("提示", "先读取 COMSOL 文件。")
            return
        try:
            dx, dy, ok, msg = hc.suggest_alignment(self.cs)
            if ok:
                self.cs_dx_var.set("%.4f" % dx)
                self.cs_dy_var.set("%.4f" % dy)
            self._say("COMSOL 对齐：%s" % msg, clear=False)
        except Exception:
            self._show_error("COMSOL 对齐失败", traceback.format_exc(limit=4))

    def compute_howe(self):
        if self._busy:
            return
        self._cancel = False
        if self.meta is None:
            messagebox.showinfo("提示", "先读取流场。")
            return
        try:
            p2 = self._params2d()
            span_avg = bool(self.howe_spanavg_var.get())
            p3 = self._params3d() if span_avg else None
            f0 = self._num(self.f0_var.get(), None)
            if f0 is None or f0 <= 0:
                raise ValueError("f0 必须是正数。")
            rho0 = self._num(self.rho_var.get(), 1.225)
            c0 = self._num(self.c_var.get(), 343.0)
            span = max(1e-6, self._num(self.span_var.get(), 60.0) * 1e-3)
            smooth_mm = max(0.0, min(20.0, self._num(
                self.howe_smooth_var.get(), 0.5)))
            cs_smooth = max(0.0, self._num(self.cs_smooth_var.get(), 4.0))
            align = (self._num(self.cs_dx_var.get(), 0.0),
                     self._num(self.cs_dy_var.get(), 0.0),
                     self._num(self.cs_scale_var.get(), 1.0))
            choice = self.howe_src_var.get()
            if choice.startswith("MPT"):
                pa_kind = ("mpt_full" if "完整" in choice else "mpt")
            elif choice.startswith("COMSOL"):
                pa_kind = "comsol"
            else:
                pa_kind = "total"
            if pa_kind == "comsol" and self.cs is None:
                raise ValueError("请先读取 COMSOL 文件。")
            ref = (self._num(self.refx_var.get(), 40.0) * 1e-3,
                   self._num(self.refy_var.get(), -110.0) * 1e-3)
        except Exception as e:
            messagebox.showwarning("参数", str(e))
            return
        self._busy = True
        t0 = time.time()
        self._goto(5)
        try:
            self._say("计算 Howe：N=%d，f0=%.2f Hz，声压源=%s，切片平滑 %.2f mm"
                      % (len(self.files), f0, choice, smooth_mm))
            self.pbar.configure(maximum=1000, value=0)
            self._status("计算 Howe…")
        except Exception:
            tb = traceback.format_exc(limit=4)
            self._busy = False
            self._say("Howe 准备失败：\n" + tb)
            messagebox.showerror("Howe 失败", tb)
            return

        if self._cancel:
            self._busy = False
            self._cancel = False
            self._status("已取消")
            self._say("已取消 Howe 读取。", clear=False)
            return
        payload = dict(
            f0=float(f0), pa_kind=pa_kind, rho0=float(rho0),
            c0=float(c0), span=float(span), cs=self.cs, ref=ref,
            comsol_velocity=bool(choice.endswith("u,v）")),
            comsol_smooth_mm=float(cs_smooth), align=tuple(align),
            smooth_mm=float(smooth_mm),
            load=dict(kind=("3d_avg" if span_avg else "2d"),
                      mesh_path=self.mesh.path,
                      files=tuple(self.files),
                      params=(p3 if span_avg else p2)))

        def done(res):
            self.howe = res
            self.howe_f0 = float(f0)
            self.howe_spanavg = bool(span_avg)
            self._draw_howe()
            st = res["ph_stats"]
            Rs = "∞" if not np.isfinite(st["R"]) else "%.3g" % st["R"]
            self.howe_info.configure(text=(
                "P_H=%.3g W  ∫P⁺=%.3g  ∫P⁻=%.3g  ∫|P|=%.3g W  R=%s\n"
                "%s"
                % (res["ints"]["PH"], st["pos"], st["neg"], st["abs"], Rs,
                   res["src"])))
            self._say("Howe 完成：P_H=%.3g W，R=%s，用时 %.1f s"
                      % (res["ints"]["PH"], Rs, time.time() - t0),
                      clear=False)

        self._run_process(
            "howe", payload, done,
            key=(("3d_avg", self._key3d(p3)) if span_avg
                 else ("2d", self._key2d(p2))))

    def _draw_howe(self):
        res = self.howe
        if res is None:
            return
        self.h_th_lbl.configure(text="%.0f°" % float(self.h_th_var.get()))
        k = self.howe_field_var.get()
        H = res["H"]
        if k == "P_H":
            Z, lab, sym = H["PH"], "P_H  [W/m³]", True
        elif k in ("P11", "P12", "P21", "P22"):
            Z, lab, sym = H[k], "%s  [W/m³]" % k, True
        elif k == "|P_H|":
            Z, lab, sym = np.abs(H["PH"]), "|P_H|  [W/m³]", False
        elif k == "p_a 实部":
            Z, lab, sym = np.real(res["pa"]), "p_a 实部  [Pa]", True
        elif k == "|p_a|":
            Z, lab, sym = np.abs(res["pa"]), "|p_a|  [Pa]", False
        elif k == "u_a 实部":
            Z, lab, sym = np.real(res["ua"]), "u_a 实部  [m/s]", True
        elif k == "v_a 实部":
            Z, lab, sym = np.real(res["va"]), "v_a 实部  [m/s]", True
        elif k == "|u_a|":
            Z = np.sqrt(np.abs(res["ua"]) ** 2 + np.abs(res["va"]) ** 2)
            lab, sym = "|u_a|  [m/s]", False
        elif k == "ω′ 实部":
            Z, lab, sym = np.real(res["what"]), "ω′ 实部  [1/s]", True
        elif k == "|ω′|":
            Z, lab, sym = np.abs(res["what"]), "|ω′|  [1/s]", False
        else:
            Z, lab, sym = res["om0"], "Ω0  [1/s]", True
        if self.inst_var.get() and k == "P_H":
            Z = hc.instant_howe(res, float(self.h_th_var.get()),
                                remove_first_order=False)
            lab = "瞬时 P_H(θ=%.0f°)  [W/m³]" % float(self.h_th_var.get())
            sym = True
        dsm = self._num(self.dsm_var.get(), 0.0)
        if dsm and dsm > 0:
            Z = hc.smooth_field(Z, res["gu"], res["gv"], dsm)
        v = Z[np.isfinite(Z)]
        if v.size == 0:
            return
        self.fig_howe.clf()
        ax = self.fig_howe.add_axes([0.10, 0.10, 0.74, 0.80])
        ax.set_facecolor(SURF)
        if sym:
            a = float(np.percentile(np.abs(v), 99.5))
            a = a if a > 0 else 1.0
            vmin, vmax = -a, a
        else:
            vmin, vmax = 0.0, float(np.percentile(v, 99.5))
        im = ax.imshow(np.ma.masked_invalid(Z), origin="lower",
                       aspect="equal",
                       extent=[res["gu"][0] * 1e3, res["gu"][-1] * 1e3,
                               res["gv"][0] * 1e3, res["gv"][-1] * 1e3],
                       cmap=CMAP_SIGNED if sym else CMAP_ABS,
                       vmin=vmin, vmax=vmax, interpolation="nearest")
        cax = self.fig_howe.add_axes([0.855, 0.15, 0.022, 0.70])
        cb = self.fig_howe.colorbar(im, cax=cax)
        cb.ax.tick_params(labelsize=8)
        ax.set_xlabel("x [mm]")
        ax.set_ylabel("y [mm]")
        ax.set_title("%s   f0=%.1f Hz   N=%d%s"
                     % (lab, res["f0"], res["N"],
                        "   （3D z 平均）"
                        if getattr(self, "howe_spanavg", False) else ""))
        self.ax_howe = ax
        self.can_howe.draw_idle()

    def howe_play(self):
        if self.howe is None:
            messagebox.showinfo("提示", "先计算 Howe。")
            return
        if not self.inst_var.get():
            self.inst_var.set(True)
        self.howe_playing = not getattr(self, "howe_playing", False)
        self.howe_play_btn.configure(
            text="暂停 P(t)" if self.howe_playing else "播放 P(t)")
        if not self.howe_playing:
            if self.howe_inst_after is not None:
                try:
                    self.after_cancel(self.howe_inst_after)
                except Exception:
                    pass
                self.howe_inst_after = None
            return
        step = max(1.0, self._num(self.howe_step_var.get(), 15.0))
        fps = max(1.0, self._num(self.howe_fps_var.get(), 8.0))

        def tick():
            if not getattr(self, "howe_playing", False):
                self.howe_inst_after = None
                return
            th = (float(self.h_th_var.get()) + step) % 360.0
            self.h_th_var.set(th)
            self._draw_howe()
            self.howe_inst_after = self.after(int(1000.0 / fps), tick)
        tick()

    def howe_query(self):
        res = self.howe
        if res is None:
            messagebox.showinfo("提示", "先计算 Howe。")
            return
        try:
            x = self._num(self.howe_qx_var.get(), 40.0) * 1e-3
            y = self._num(self.howe_qy_var.get(), -60.0) * 1e-3
            gu = np.asarray(res["gu"], float)
            gv = np.asarray(res["gv"], float)
            i = int(np.argmin(np.abs(gu - x)))
            j = int(np.argmin(np.abs(gv - y)))
            H = res["H"]
            names = ("P11", "P12", "P21", "P22", "PH")
            vals = ["%s=%+.4e" % (k, float(H[k][j, i])) for k in names]
            extra = ("Ω0=%.4e  ω′=%.3e+%.3ei  p_a=%.3e+%.3ei  "
                     "u_a=%.3e+%.3ei  v_a=%.3e+%.3ei"
                     % (float(res["om0"][j, i]),
                        np.real(res["what"][j, i]),
                        np.imag(res["what"][j, i]),
                        np.real(res["pa"][j, i]),
                        np.imag(res["pa"][j, i]),
                        np.real(res["ua"][j, i]),
                        np.imag(res["ua"][j, i]),
                        np.real(res["va"][j, i]),
                        np.imag(res["va"][j, i])))
            txt = ("查询点 (%.2f, %.2f) mm → 网格 (%d,%d)  "
                   "gu=%.2f gv=%.2f mm\n" % (x * 1e3, y * 1e3, i, j,
                                             gu[i] * 1e3,
                                             gv[j] * 1e3)
                   + "  ".join(vals) + "\n" + extra)
            self.howe_info.configure(text=txt)
            self._say(txt, clear=False)
        except Exception:
            self._show_error("Howe 查询失败", traceback.format_exc(limit=4))

    def export_howe_partition_csv(self):
        res = self.howe
        if res is None:
            messagebox.showinfo("提示", "先计算 Howe。")
            return
        p = self._askpath("howe_partition.csv", "csv", [("CSV", "*.csv")])
        if not p:
            return
        gu = np.asarray(res["gu"], float)
        gv = np.asarray(res["gv"], float)
        dx = float(gu[1] - gu[0])
        dy = float(gv[1] - gv[0])
        span = max(1e-6, self._num(self.span_var.get(), 60.0) * 1e-3)
        bw = max(dx, self._num(self.howe_bin_var.get(), 10.0) * 1e-3)
        edges = np.arange(gu[0], gu[-1] + bw * 0.5, bw)
        keys = ("P11", "P12", "P21", "P22", "P1", "P2", "PH")
        rows = []
        for a, b in zip(edges[:-1], edges[1:]):
            m = (gu >= a) & (gu < b)
            if not m.any():
                continue
            row = [0.5 * (a + b) * 1e3, a * 1e3, b * 1e3]
            for k in keys:
                # ∫_y∫_x P dx dy × 展向宽
                row.append(float(np.nansum(res["H"][k][:, m])) *
                           dx * dy * span)
            rows.append(row)
        with open(p, "w", encoding="utf-8", newline="\n") as fh:
            fh.write("# Howe 分区积分（每 x 带对 y 与展向积分）  "
                     "f0=%.6f Hz  N=%d  span=%.6g m\n"
                     % (res["f0"], res["N"], span))
            fh.write("x_center_mm,x0_mm,x1_mm," + ",".join(keys) + "\n")
            np.savetxt(fh, np.asarray(rows), delimiter=",", fmt="%.9g",
                       comments="")
        self._say("已保存 %s" % p, clear=False)

    # ================================================================ 页面7 导出
    # ================================================================ 反馈/α
    def _page_feedback(self):
        page = ttk.Frame(self.nb)
        self.nb.add(page, text="  ⑦ 反馈 / α  ")
        left = ttk.Frame(page)
        left.pack(side="left", fill="y", padx=(4, 6), pady=4)

        f = ttk.LabelFrame(left, text=" 反馈参数 ")
        f.pack(fill="x")
        r = ttk.Frame(f)
        r.pack(fill="x", padx=6, pady=(6, 2))
        ttk.Label(r, text="U∞ [m/s]").pack(side="left")
        self.fb_u_var = tk.StringVar(value="14.88")
        ttk.Entry(r, textvariable=self.fb_u_var, width=6).pack(
            side="left", padx=2)
        ttk.Label(r, text="c").pack(side="left", padx=(4, 0))
        self.fb_c_var = tk.StringVar(value="340.3")
        ttk.Entry(r, textvariable=self.fb_c_var, width=5).pack(
            side="left", padx=2)
        r = ttk.Frame(f)
        r.pack(fill="x", padx=6, pady=2)
        ttk.Label(r, text="L [mm]").pack(side="left")
        self.fb_L_var = tk.StringVar(value="80")
        ttk.Entry(r, textvariable=self.fb_L_var, width=5).pack(
            side="left", padx=2)
        ttk.Label(r, text="D").pack(side="left", padx=(4, 0))
        self.fb_D_var = tk.StringVar(value="120")
        ttk.Entry(r, textvariable=self.fb_D_var, width=5).pack(
            side="left", padx=2)
        ttk.Label(r, text="f_e").pack(side="left", padx=(4, 0))
        self.fb_fe_var = tk.StringVar(value="585")
        ttk.Entry(r, textvariable=self.fb_fe_var, width=5).pack(
            side="left", padx=2)
        r = ttk.Frame(f)
        r.pack(fill="x", padx=6, pady=2)
        ttk.Label(r, text="n").pack(side="left")
        self.fb_n_var = tk.StringVar(value="5")
        ttk.Entry(r, textvariable=self.fb_n_var, width=4).pack(
            side="left", padx=2)
        self.fb_nauto_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(r, text="n 自动", variable=self.fb_nauto_var).pack(
            side="left", padx=3)
        ttk.Label(r, text="δ [mm]").pack(side="left", padx=(4, 0))
        self.fb_delta_var = tk.StringVar(value="4")
        ttk.Entry(r, textvariable=self.fb_delta_var, width=4).pack(
            side="left", padx=2)
        r = ttk.Frame(f)
        r.pack(fill="x", padx=6, pady=2)
        ttk.Label(r, text="参考相位").pack(side="left")
        self.fb_ref_var = tk.StringVar(value="唇口 u_a")
        ttk.Combobox(r, textvariable=self.fb_ref_var, width=10,
                     state="readonly",
                     values=["唇口 u_a", "唇口 p_A", "腔底 p_A",
                             "唇口总压"]).pack(side="left", padx=2)
        self.fb_deduct_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(r, text="扣除 ωD/c",
                        variable=self.fb_deduct_var).pack(
            side="left", padx=4)

        g = ttk.LabelFrame(left, text=" 模态 ")
        g.pack(fill="x", pady=6)
        r = ttk.Frame(g)
        r.pack(fill="x", padx=6, pady=(6, 2))
        ttk.Label(r, text="场").pack(side="left")
        self.fb_field_var = tk.StringVar(value="ω_z（展向涡量）")
        ttk.Combobox(r, textvariable=self.fb_field_var, width=13,
                     state="readonly",
                     values=["ω_z（展向涡量）", "v（竖向速度）"]).pack(
            side="left", padx=2)
        ttk.Label(r, text="方法").pack(side="left", padx=(3, 0))
        self.fb_method_var = tk.StringVar(value="f0 复幅值")
        ttk.Combobox(r, textvariable=self.fb_method_var, width=10,
                     state="readonly",
                     values=["f0 复幅值", "DMD"]).pack(side="left", padx=2)
        r = ttk.Frame(g)
        r.pack(fill="x", padx=6, pady=2)
        ttk.Label(r, text="x0").pack(side="left")
        self.fb_x0_var = tk.StringVar(value="10")
        ttk.Entry(r, textvariable=self.fb_x0_var, width=4).pack(
            side="left", padx=1)
        ttk.Label(r, text="x1").pack(side="left", padx=(2, 0))
        self.fb_x1_var = tk.StringVar(value="80")
        ttk.Entry(r, textvariable=self.fb_x1_var, width=4).pack(
            side="left", padx=1)
        ttk.Label(r, text="rank").pack(side="left", padx=(3, 0))
        self.fb_rank_var = tk.StringVar(value="40")
        ttk.Entry(r, textvariable=self.fb_rank_var, width=4).pack(
            side="left", padx=1)
        self.fb_span_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(g, text="3D 展向平均",
                        variable=self.fb_span_var).pack(anchor="w", padx=6,
                                                        pady=2)
        r = ttk.Frame(g)
        r.pack(fill="x", padx=6, pady=2)
        ttk.Label(r, text="κ 来源").pack(side="left")
        self.fb_ksrc_var = tk.StringVar(value="模态法（推荐）")
        ttk.Combobox(r, textvariable=self.fb_ksrc_var, width=14,
                     state="readonly",
                     values=["模态法（推荐）",
                             "q_H 相位（自动）"]).pack(
            side="left", padx=2)
        ttk.Button(left, text="计算反馈链（κ→γ→α）", width=22,
                   command=self.compute_feedback).pack(pady=(4, 2))
        ttk.Button(left, text="导出反馈 NPZ", width=22,
                   command=self.export_fb_npz).pack(pady=(0, 2))
        r = ttk.Frame(left)
        r.pack(fill="x", pady=(0, 4))
        ttk.Button(r, text="α CSV", width=10,
                   command=self.export_alpha_csv).pack(side="left", padx=2)
        ttk.Button(r, text="κ NPZ", width=10,
                   command=self.export_kappa_npz).pack(side="left", padx=2)
        self.fb_lbl = ttk.Label(left, text="", foreground=INK2,
                                wraplength=320, justify="left",
                                font=("Consolas", 8))
        self.fb_lbl.pack(anchor="w")

        right = ttk.Frame(page)
        right.pack(side="left", fill="both", expand=True, pady=4)
        self.fb_nb = ttk.Notebook(right)
        self.fb_nb.pack(fill="both", expand=True)
        fm = ttk.Frame(self.fb_nb)
        self.fb_nb.add(fm, text="  模态 / γ  ")
        self.fig_fbm = Figure(figsize=(9.0, 7.2), dpi=100,
                              facecolor=SURF)
        self.can_fbm = FigureCanvasTkAgg(self.fig_fbm, master=fm)
        tbm = NavigationToolbar2Tk(self.can_fbm, fm, pack_toolbar=False)
        tbm.update()
        tbm.pack(side="bottom", fill="x")
        self.can_fbm.get_tk_widget().pack(fill="both", expand=True)
        fb = ttk.Frame(self.fb_nb)
        self.fb_nb.add(fb, text="  α 预算  ")
        self.fig_fbb = Figure(figsize=(9.0, 6.6), dpi=100,
                              facecolor=SURF)
        self.can_fbb = FigureCanvasTkAgg(self.fig_fbb, master=fb)
        tbb = NavigationToolbar2Tk(self.can_fbb, fb, pack_toolbar=False)
        tbb.update()
        tbb.pack(side="bottom", fill="x")
        self.can_fbb.get_tk_widget().pack(fill="both", expand=True)
        fe = ttk.Frame(self.fb_nb)
        self.fb_nb.add(fe, text="  边缘力  ")
        self.fig_fbe = Figure(figsize=(9.0, 6.6), dpi=100,
                              facecolor=SURF)
        self.can_fbe = FigureCanvasTkAgg(self.fig_fbe, master=fe)
        tbe = NavigationToolbar2Tk(self.can_fbe, fe, pack_toolbar=False)
        tbe.update()
        tbe.pack(side="bottom", fill="x")
        self.can_fbe.get_tk_widget().pack(fill="both", expand=True)

    def compute_feedback(self):
        if self._busy:
            return
        self._cancel = False
        if self.meta is None:
            messagebox.showinfo("提示", "先读取流场。")
            return
        try:
            f0 = self._num(self.f0_var.get(), None)
            U = self._num(self.fb_u_var.get(), 14.88)
            c = self._num(self.fb_c_var.get(), 340.3)
            L = self._num(self.fb_L_var.get(), 80.0) * 1e-3
            D = self._num(self.fb_D_var.get(), 120.0) * 1e-3
            fe = self._num(self.fb_fe_var.get(), 0.0)
            n = int(self._num(self.fb_n_var.get(), 5))
            delta = max(1e-4, self._num(self.fb_delta_var.get(), 4.0)
                        * 1e-3)
            x0 = self._num(self.fb_x0_var.get(), 10.0) * 1e-3
            x1 = self._num(self.fb_x1_var.get(), 80.0) * 1e-3
            rank = int(np.clip(self._num(self.fb_rank_var.get(), 40),
                               2, 200))
            field = self.fb_field_var.get()
            method = self.fb_method_var.get()
            span = bool(self.fb_span_var.get())
            ref_key = {"唇口 u_a": "lip_ua", "唇口 p_A": "lip_pa",
                       "腔底 p_A": "base_pa", "唇口总压": "lip_p"
                       }.get(self.fb_ref_var.get(), "lip_ua")
            subtract = bool(self.fb_deduct_var.get())
            ksrc = self.fb_ksrc_var.get()
            use_qh = ksrc.startswith("q_H")
            if f0 is None or f0 <= 0 or U is None or U <= 0:
                raise ValueError("f0/U∞ 必须是正数。")
            if x1 <= x0:
                raise ValueError("x1 必须大于 x0。")
        except Exception as e:
            messagebox.showwarning("参数", str(e))
            return
        self._busy = True
        t0 = time.time()
        self._goto(6)
        try:
            dim = self.dim_var.get()
            if dim == "2D":
                good = self._load2d(self._params2d())
            else:
                good = self._load3d(self._params3d())
            mpt = self.mpt2 if dim == "2D" else self.mpt3
            f0_old = self.mpt2_f0 if dim == "2D" else self.mpt3_f0
            if mpt is None or f0_old is None or abs(f0_old - f0) > 1e-9:
                self.pbar.configure(maximum=1000, value=0)
                self._say("反馈链：计算 MPT（%s）…" % dim)
                bc_label = self.mpt_bc_var.get()
                top_bc = {"p_A=0（开口）": "dirichlet",
                          "全 Neumann（封闭）": "neumann",
                          "无反射（Sommerfeld）": "radiation"}.get(
                              bc_label, "dirichlet")
                if dim == "2D":
                    mpt = mc.compute_mpt(good, f0, prog=self._prog,
                                         top_bc=top_bc)
                else:
                    mpt = m3.compute_mpt3d(good, f0, prog=self._prog,
                                          top_bc=top_bc)
            # 模态
            fkey = "wz" if field.startswith("ω") else "v"
            data, times, x, y = ac.slice_series(
                good, fkey, dim=dim,
                span_avg=span if dim == "3D" else False)
            i0 = int(np.argmin(np.abs(x - x0)))
            i1 = int(np.argmin(np.abs(x - x1)))
            i0, i1 = min(i0, i1), max(i0, i1)
            if i1 - i0 < 10:
                raise ValueError("x 区间太窄。")
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                e = np.nanmean(np.abs(data[:, :, i0:i1 + 1]) ** 2,
                               axis=(0, 2))
            jm = int(np.nanargmax(e))
            j0 = int(np.argmin(np.abs(y - (y[jm] - 0.012))))
            j1 = int(np.argmin(np.abs(y - (y[jm] + 0.012))))
            data = data[:, j0:j1 + 1, i0:i1 + 1]
            xc = x[i0:i1 + 1]
            yc = y[j0:j1 + 1]
            if method.startswith("DMD"):
                mode, mu, om_, growth, ki = ac.dmd_mode(
                    data, times, f0, rank=rank)
            else:
                mode = ac.phasor_mode(data, times, f0)
                growth = float("nan")
                mu = 0j
            k_rows, ks, ws, sd = ac.fit_wavenumber(
                mode, xc, yc, xc[0], xc[-1], yband=None, wthr=0.15)
            pl = ac.phase_localization(mode, xc, yc, wthr=0.15)
            k = float(pl["k_fit"])
            Uc = 2.0 * np.pi * f0 / abs(k)
            kappa = Uc / U
            # γ 定位（带参考）
            try:
                p_ref = ac.reference_phasor(
                    mpt, dim, ref_key, f0=f0, c=c, L=L, D=D,
                    y_mouth=0.0, subtract_prop=subtract)
            except Exception:
                p_ref = None
            gl = ac.phase_localization(mode, xc, yc, wthr=0.15,
                                       k_ref=k, p_ref=p_ref)
            # α 账本：模态 κ 或 q_H 自动相位
            r = ac.compute_from_mpt(
                mpt, f0, U, c, L, D, dim=dim, y_mouth=0.0,
                ref=ref_key, subtract_prop=subtract,
                k_override=(None if use_qh else k))
            if use_qh:
                k = float(r["kbar"])
                kappa = float(r["kappa"])
                Uc = float(r["Uc"])
            fa = U / (L * (U / c + 1.0 / kappa))
            Rd = fe / fa if fe and fe > 0 else float("nan")
            if self.fb_nauto_var.get() and np.isfinite(Rd):
                n = int(round(Rd))
            gam = (float(n) / Rd - 1.0) if np.isfinite(Rd) and Rd > 0 \
                else float("nan")
            aeff = ac.alpha_eff(n, f0, L, U, c, kappa)
            # 边缘力
            ef = ac.edge_force_series(good, L=L, delta=delta,
                                      span_avg=span if dim == "3D"
                                      else False)
            Fhat = ac.series_phasor(ef["F"], ef["times"], f0)
            bs = ac.base_pressure_series(good, L=L,
                                         span_avg=span if dim == "3D"
                                         else False)
            chi_hat = ac.series_phasor(bs["chi"], bs["times"], f0)
            phi_Fchi = float(np.angle(Fhat * np.conj(chi_hat)))
            # 模态边缘相位与声学扣除
            msk = xc >= xc[-1] - 0.004
            zc = None
            if msk.sum() >= 2:
                Ms = mode[:, msk]
                ws2 = np.abs(Ms) ** 2
                zs = Ms / np.maximum(np.abs(Ms), 1e-30)
                zr = np.nansum(ws2 * zs, axis=1) / np.maximum(
                    np.nansum(ws2, axis=1), 1e-30)
                zc = np.nansum(np.nansum(ws2, axis=1) * zr) / max(
                    np.nansum(ws2), 1e-30)
            FH = Fhat
            try:
                gu = np.asarray(good[0]["gu"], float)
                idn = (gu >= L) & (gu <= L + delta)
                icv = (gu >= L - delta) & (gu < L)
                pa = np.asarray(mpt["pa"])
                if pa.ndim == 3:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", RuntimeWarning)
                        pa = np.nanmean(pa, axis=2)
                FA = complex(np.nanmean(pa[ef["jdn"], icv]) -
                             np.nanmean(pa[ef["jup"], idn]))
                FH = Fhat - FA
            except Exception:
                FA = 0j
            a_emit = a_emit_h = float("nan")
            if zc is not None:
                a_emit = float(ac._wrap_half(
                    np.angle(Fhat * np.conj(zc)) / (2 * np.pi)))
                a_emit_h = float(ac._wrap_half(
                    np.angle(FH * np.conj(zc)) / (2 * np.pi)))
            closure = (aeff - r["alpha_edge"] -
                       (a_emit_h if np.isfinite(a_emit_h) else a_emit))
            self.fb = dict(dim=dim, f0=f0, U=U, c=c, L=L, D=D,
                           fe=fe, n=n, Rd=Rd, gamma=gam, fa=fa,
                           kappa=kappa, k=k, k_rows=k_rows, sd=sd,
                           Uc=Uc, mode=mode, x=xc, y=yc,
                           x_pl=pl["x"], x_gl=gl["x"],
                           phi=pl["phi"], amp=pl["amp"],
                           gamma_cum=gl["gamma_cum"],
                           gamma_total=gl["gamma_total"],
                           alpha=r, aeff=aeff, alpha_emit=a_emit,
                           alpha_emit_h=a_emit_h, closure=closure,
                           F=ef["F"], times=ef["times"],
                           chi_hat=chi_hat, Fhat=Fhat, FH=FH,
                           phi_Fchi=phi_Fchi,
                           phi_Fomega=(float(ac._wrap_pi(
                               np.angle(Fhat * np.conj(zc))))
                               if zc is not None else float("nan")),
                           phi_Fomega_h=(float(ac._wrap_pi(
                               np.angle(FH * np.conj(zc))))
                               if zc is not None else float("nan")),
                           field=field, method=method, ref=ref_key,
                           ref_label=self.fb_ref_var.get(),
                           subtract_prop=subtract, ksrc=ksrc)
            self._draw_feedback()
            self.fb_lbl.configure(text=(
                "κ=%.3f（%s；k=%.1f，k_rows=%.1f±%.1f）\n"
                "R_d=%.3f  n=%d  γ=%.3f\n"
                "α_eff=%.3f  α_edge=%.3f  α_emit=%.3f\n"
                "闭合=%.3f  φ_rec=%.0f° φ_form=%.0f°\n"
                "参考=%s%s"
                % (kappa, "q_H" if use_qh else "模态", k, k_rows, sd,
                   Rd, n, gam, aeff, r["alpha_edge"],
                   a_emit_h if np.isfinite(a_emit_h) else a_emit,
                   closure, np.rad2deg(r["phi_rec"]),
                   np.rad2deg(r["phi_form"]),
                   self.fb_ref_var.get(),
                   "（扣 ωD/c）" if subtract else "")))
            self._say("反馈链完成：κ=%.3f，α_eff=%.3f，闭合=%.3f，"
                      "用时 %.1f s" % (kappa, aeff, closure,
                                       time.time() - t0), clear=False)
        except Exception:
            tb = traceback.format_exc(limit=4)
            self._say("反馈链失败：\n" + tb)
            messagebox.showerror("反馈链失败", tb)
        finally:
            self._busy = False
            self._status("就绪")
            self._refresh_sidebar()

    def _draw_feedback(self):
        fb = self.fb
        if fb is None:
            return
        # 模态/γ
        self.fig_fbm.clf()
        gs = self.fig_fbm.add_gridspec(3, 1, height_ratios=[1, 1, 1],
                                       hspace=0.5)
        axs = [self.fig_fbm.add_subplot(gs[i]) for i in range(3)]
        xm = np.asarray(fb["x_pl"], float) * 1e3
        xg = np.asarray(fb["x_gl"], float) * 1e3
        for ax in axs:
            ax.set_facecolor(SURF)
            ax.grid(color=GRID, lw=0.6)
        axs[0].plot(xm, fb["amp"], color="#2a78d6", lw=1.5)
        axs[0].set_ylabel("|mode|")
        axs[0].set_title("相干模态   κ=%.3f  Uc=%.2f m/s"
                         % (fb["kappa"], fb["Uc"]), fontsize=9)
        axs[1].plot(xm, fb["phi"], color=INK1, lw=1.3, label="Φ")
        axs[1].plot(xm, fb["k"] * (np.asarray(fb["x_pl"], float) -
                                   fb["x_pl"][0]), "--",
                    color="#eb6834", lw=1.0, label="k 线性")
        axs[1].set_ylabel("Φ [rad]")
        axs[1].legend(loc="best", fontsize=7, frameon=False)
        axs[2].plot(xg, fb["gamma_cum"], color=INK1, lw=1.6)
        axs[2].axhline(0, color=GRID, lw=0.8)
        axs[2].set_ylabel("γ_cum")
        axs[2].set_xlabel("x [mm]")
        self.can_fbm.draw_idle()
        # α 预算
        self.fig_fbb.clf()
        gs = self.fig_fbb.add_gridspec(2, 1, height_ratios=[1, 1.2],
                                       hspace=0.5)
        a1 = self.fig_fbb.add_subplot(gs[0])
        a2 = self.fig_fbb.add_subplot(gs[1])
        for ax in (a1, a2):
            ax.set_facecolor(SURF)
            ax.grid(color=GRID, lw=0.6, axis="y")
        vals = np.rad2deg([fb["alpha"]["phi_rec"],
                           fb["alpha"]["phi_form"]])
        a1.bar(["φ_rec", "φ_form"], vals,
               color=["#2a78d6", "#eb6834"], width=0.5)
        for i, v in enumerate(vals):
            a1.text(i, v, "%.0f°" % v, ha="center",
                    va="bottom" if v >= 0 else "top", fontsize=8)
        a1.axhline(0, color=INK1, lw=0.8)
        a1.set_ylabel("相位项 [°]")
        a1.set_title("φ_rec / φ_form", fontsize=8)
        a_emit = (fb["alpha_emit_h"] if np.isfinite(fb["alpha_emit_h"])
                  else fb["alpha_emit"])
        vals2 = [fb["alpha"]["alpha_edge"], a_emit, fb["aeff"],
                 fb["closure"]]
        a2.bar(["α_edge", "α_emit", "α_eff", "残差"], vals2,
               color=["#2a78d6", "#3a9d5d", "#eb6834", MUTED],
               width=0.55)
        for i, v in enumerate(vals2):
            a2.text(i, v, "%.3f" % v, ha="center",
                    va="bottom" if v >= 0 else "top", fontsize=8)
        a2.axhline(0, color=INK1, lw=0.8)
        a2.set_ylabel("α（周期）")
        a2.set_title("α 预算   R_d=%.2f  n=%d  γ=%.3f"
                     % (fb["Rd"], fb["n"], fb["gamma"]), fontsize=8)
        self.can_fbb.draw_idle()
        # 边缘力
        self.fig_fbe.clf()
        gs = self.fig_fbe.add_gridspec(2, 1, height_ratios=[1.3, 1],
                                       hspace=0.5)
        e1 = self.fig_fbe.add_subplot(gs[0])
        e2 = self.fig_fbe.add_subplot(gs[1])
        for ax in (e1, e2):
            ax.set_facecolor(SURF)
            ax.grid(color=GRID, lw=0.6)
        t = (fb["times"] - fb["times"][0]) * 1e3
        F = fb["F"]
        om = 2 * np.pi * fb["f0"]
        chi_t = np.real(fb["chi_hat"] * np.exp(
            1j * om * (fb["times"] - fb["times"][0])))
        e1.plot(t, F / max(np.nanmax(np.abs(F)), 1e-30),
                color="#2a78d6", lw=1.1, label="F_edge")
        e1.plot(t, chi_t / max(np.nanmax(np.abs(chi_t)), 1e-30),
                color="#eb6834", lw=0.9, label="χ(t)")
        e1.set_xlabel("t [ms]")
        e1.set_ylabel("归一化")
        e1.legend(loc="best", fontsize=7, frameon=False)
        e1.set_title("边缘力与腔底压力", fontsize=9)
        labs, vals = ["φ_Fχ"], [np.rad2deg(fb["phi_Fchi"])]
        if np.isfinite(fb["phi_Fomega"]):
            labs.append("φ_Fω")
            vals.append(np.rad2deg(fb["phi_Fomega"]))
        e2.bar(labs, vals, color=["#eb6834", "#3a9d5d"][:len(labs)],
               width=0.5)
        for i, v in enumerate(vals):
            e2.text(i, v, "%.0f°" % v, ha="center",
                    va="bottom" if v >= 0 else "top", fontsize=8)
        e2.axhline(0, color=INK1, lw=0.8)
        e2.set_ylabel("相位 [°]")
        self.can_fbe.draw_idle()

    def export_fb_npz(self):
        if self.fb is None:
            messagebox.showinfo("提示", "先计算反馈链。")
            return
        p = self._askpath("feedback.npz", "npz", [("NPZ", "*.npz")])
        if not p:
            return
        fb = self.fb
        np.savez_compressed(
            p, f0=fb["f0"], U=fb["U"], c=fb["c"], L=fb["L"],
            D=fb["D"], fe=fb["fe"], n=fb["n"], Rd=fb["Rd"],
            gamma=fb["gamma"], kappa=fb["kappa"],
            k=fb["k"], k_rows=fb["k_rows"], Uc=fb["Uc"],
            alpha_eff=fb["aeff"], alpha_edge=fb["alpha"]["alpha_edge"],
            alpha_emit=fb["alpha_emit"],
            alpha_emit_h=fb["alpha_emit_h"], closure=fb["closure"],
            phi_rec=fb["alpha"]["phi_rec"],
            phi_form=fb["alpha"]["phi_form"],
            gamma_cum=fb["gamma_cum"], gamma_total=fb["gamma_total"],
            x=fb["x"], mode_re=np.real(fb["mode"]),
            mode_im=np.imag(fb["mode"]),
            times=fb["times"], F=fb["F"], chi_hat=fb["chi_hat"],
            Fhat=fb["Fhat"], FH=fb["FH"])
        self._say("已保存 %s" % p, clear=False)

    def export_alpha_csv(self):
        fb = self.fb
        if fb is None:
            messagebox.showinfo("提示", "先计算反馈链。")
            return
        p = self._askpath("alpha.csv", "csv", [("CSV", "*.csv")])
        if not p:
            return
        a = fb["alpha"]
        x = np.asarray(a["x"], float) * 1e3
        cols = [x, np.abs(a["qH"]), np.angle(a["qH"]),
                a["phi"], a["amp"], a["k_loc"], a["Uc_loc"]]
        hdr = ["x_mm", "qH_abs", "qH_phase_rad", "phi_rad",
               "amp", "k_loc_1_per_m", "Uc_loc_m_per_s"]
        with open(p, "w", encoding="utf-8", newline="\n") as fh:
            fh.write("# α=%s  f0=%.6f Hz  U=%.6f m/s  κ=%.6f  "
                     "k=%.6f  ref=%s\n"
                     % (a["alpha_edge"], fb["f0"], fb["U"], fb["kappa"],
                        fb["k"], fb.get("ref", "")))
            fh.write(",".join(hdr) + "\n")
            np.savetxt(fh, np.column_stack(cols), delimiter=",",
                       fmt="%.9g", comments="")
        self._say("已保存 %s" % p, clear=False)

    def export_kappa_npz(self):
        fb = self.fb
        if fb is None:
            messagebox.showinfo("提示", "先计算反馈链。")
            return
        p = self._askpath("kappa_mode.npz", "npz", [("NPZ", "*.npz")])
        if not p:
            return
        np.savez_compressed(
            p, x=fb["x"], y=fb["y"], mode_re=np.real(fb["mode"]),
            mode_im=np.imag(fb["mode"]), k=fb["k"],
            k_rows=fb["k_rows"], Uc=fb["Uc"], kappa=fb["kappa"],
            U=fb["U"], f0=fb["f0"], field=fb["field"],
            method=fb["method"], ksrc=fb.get("ksrc", ""))
        self._say("已保存 %s" % p, clear=False)

    def _page_export(self):
        page = ttk.Frame(self.nb)
        self.nb.add(page, text="  ⑪ 导出  ")
        f = ttk.Frame(page)
        f.pack(fill="x", padx=10, pady=(10, 4))
        for txt, cmd in (
                ("当前图 PNG", self.export_png),
                ("MPT NPZ", self.export_mpt_npz),
                ("MPT 切片 CSV", self.export_mpt_csv),
                ("MPT 3D VTU", self.export_mpt_vtu),
                ("MPT 剖面 CSV", self.export_mpt_profile),
                ("相位序列 NPZ", self.export_phase_npz)):
            ttk.Button(f, text=txt, width=15, command=cmd).pack(
                side="left", padx=3)
        f2 = ttk.Frame(page)
        f2.pack(fill="x", padx=10, pady=(0, 6))
        for txt, cmd in (
                ("Howe NPZ", self.export_howe_npz),
                ("Howe 积分 CSV", self.export_howe_csv),
                ("耦合 CSV", self.export_couple_csv),
                ("耦合 NPZ", self.export_couple_npz),
                ("反馈 NPZ", self.export_fb_npz),
                ("α CSV", self.export_alpha_csv),
                ("κ NPZ", self.export_kappa_npz),
                ("相位 PNG/GIF", self.export_phase_gif),
                ("综合报告 TXT", self.export_report)):
            ttk.Button(f2, text=txt, width=16, command=cmd).pack(
                side="left", padx=4)
        f3 = ttk.Frame(page)
        f3.pack(fill="x", padx=10, pady=(0, 6))
        for txt, cmd in (("流场 CSV", self.export_flow_csv),
                         ("模态谱 CSV", self.export_modal_csv),
                         ("切片 当前图 PNG", self._sl_export_png),
                         ("切片 当前场 CSV", self._sl_export_csv),
                         ("切片 原始点 VTU", self._sl_export_vtu),
                         ("切片 动画 GIF", self._sl_anim_gif)):
            ttk.Button(f3, text=txt, width=16, command=cmd).pack(
                side="left", padx=3)
        f3b = ttk.Frame(page)
        f3b.pack(fill="x", padx=10, pady=(0, 6))
        for txt, cmd in (("探针 当前图 PNG", self._pr_png),
                         ("探针 当前页 CSV", self._pr_csv),
                         ("壁面 当前图 PNG", self._wl_png),
                         ("壁面 点表 CSV", self._wl_csv_points),
                         ("壁面 点时程 CSV", self._wl_csv_series),
                         ("壁面 VTU", self._wl_vtu),
                         ("模型 NPZ", self._md_export_npz),
                         ("模型 当前图 PNG", self._md_export_png)):
            ttk.Button(f3b, text=txt, width=16, command=cmd).pack(
                side="left", padx=3)
        f4 = ttk.LabelFrame(page, text=" Tecplot ASCII（I×J BLOCK，可高斯平滑） ")
        f4.pack(fill="x", padx=10, pady=(0, 6))
        r = ttk.Frame(f4)
        r.pack(fill="x", padx=6, pady=(4, 2))
        ttk.Label(r, text="平滑 σ [mm]").pack(side="left")
        self.tec_sigma_var = tk.StringVar(value="0.0")
        ttk.Entry(r, textvariable=self.tec_sigma_var, width=6).pack(
            side="left", padx=4)
        ttk.Label(r, text="0=不平滑；导出前逐场高斯平滑，固体掩膜保持",
                  foreground=MUTED).pack(side="left", padx=4)
        f4b = ttk.Frame(f4)
        f4b.pack(fill="x", padx=6, pady=(0, 4))
        for txt, cmd in (("流场 Tecplot", self.export_tec_flow),
                         ("MPT 切片 Tecplot", self.export_tec_mpt),
                         ("Howe Tecplot", self.export_tec_howe),
                         ("模态 Tecplot", self.export_tec_mode),
                         ("耦合通量 Tecplot", self.export_tec_flux)):
            ttk.Button(f4b, text=txt, width=17, command=cmd).pack(
                side="left", padx=3)
        ttk.Label(page, text="所有结果都来自当前会话；换切面/盒子/f0 后请重算。",
                  foreground=MUTED).pack(anchor="w", padx=10)
        self.exp_log = tk.Text(page, height=18, relief="flat",
                               background=SURF, foreground=INK2,
                               font=("Consolas", 9))
        self.exp_log.pack(fill="both", expand=True, padx=10, pady=10)
        self.exp_log.configure(state="disabled")

    def _askpath(self, name, ext, types):
        return filedialog.asksaveasfilename(
            initialfile=name, defaultextension="." + ext, filetypes=types)

    def export_png(self):
        fig = None
        i = self.nb.index(self.nb.select())
        if i == 6:
            j = self.fb_nb.index(self.fb_nb.select())
            fig = [self.fig_fbm, self.fig_fbb, self.fig_fbe][j]
        elif i == 3:
            j = self.mpt_nb.index(self.mpt_nb.select())
            fig = [self.fig_mpt, self.fig_prof][j]
        elif i == 1:
            j = self.flow_nb.index(self.flow_nb.select())
            fig = [self.fig_flow, self.fig_fmode, self.fig_fspec][j]
        elif i == 2:
            j = self.sl_nb.index(self.sl_nb.select())
            fig = [self.sl_fig_field, self.sl_fig_stat, self.sl_fig_modal,
                   self.sl_fig_anim, self.sl_fig_howe][j]
        elif i == 7:
            j = self.pr_nb.index(self.pr_nb.select())
            fig = [self.pr_fig_t, self.pr_fig_p, self.pr_fig_s,
                   self.pr_fig_w][j]
        elif i == 8:
            j = self.wl_nb.index(self.wl_nb.select())
            fig = [self.wl_fig_dist, self.wl_fig_pt,
                   self.wl_fig_anim][j]
        elif i == 9:
            j = self.md_nb.index(self.md_nb.select())
            if j < len(self.md_figs):
                fig = self.md_figs[j]
        else:
            fig = {4: self.fig_sync if not
                   self.cp_nb.index(self.cp_nb.select()) else
                   self.fig_flux, 5: self.fig_howe}.get(i)
        if fig is None:
            messagebox.showinfo("提示", "当前页没有图。")
            return
        p = self._askpath("suite.png", "png", [("PNG", "*.png")])
        if p:
            fig.savefig(p, dpi=180, facecolor=SURF)
            self._say("已保存 %s" % p, clear=False)

    def export_mpt_npz(self):
        r = self._active_mpt()
        if r is None:
            messagebox.showinfo("提示", "先计算 MPT。")
            return
        p = self._askpath("mpt.npz", "npz", [("NPZ", "*.npz")])
        if not p:
            return
        d = dict(gu=r["gu"], gv=r["gv"], f0=r["f0"], N=r["N"],
                 c0=r.get("c0", np.nan), rho0=r.get("rho0", np.nan),
                 pa_re=np.real(r["pa"]), pa_im=np.imag(r["pa"]),
                 ph_re=np.real(r["ph"]), ph_im=np.imag(r["ph"]),
                 p_re=np.real(r["hat"]["p"]),
                 p_im=np.imag(r["hat"]["p"]),
                 acoustic_ratio=r["acoustic_ratio"])
        if self.dim_var.get() == "3D":
            d["gw"] = r["gw"]
        if "S_H" in r:
            d["S_H_re"] = np.real(r["S_H"])
            d["S_H_im"] = np.imag(r["S_H"])
            d["S_A_re"] = np.real(r["S_A"])
            d["S_A_im"] = np.imag(r["S_A"])
        np.savez_compressed(p, **d)
        self._say("已保存 %s" % p, clear=False)

    def export_mpt_csv(self):
        r = self._active_mpt()
        if r is None:
            messagebox.showinfo("提示", "先计算 MPT。")
            return
        p = self._askpath("mpt_slice.csv", "csv", [("CSV", "*.csv")])
        if not p:
            return
        X, Y, pa, ph, pp, posv = self._mpt_slice_complex(r)
        XX, YY = np.meshgrid(X, Y)
        cols = [XX.ravel() * 1e3, YY.ravel() * 1e3,
                np.real(pa).ravel(), np.imag(pa).ravel(),
                np.real(ph).ravel(), np.imag(ph).ravel(),
                np.real(pp).ravel(), np.imag(pp).ravel()]
        hdr = ["x_mm", "y_mm", "pa_re", "pa_im", "ph_re", "ph_im",
               "p_re", "p_im"]
        with open(p, "w", encoding="utf-8", newline="\n") as fh:
            fh.write("# MPT slice %s | f0=%.6f Hz | N=%d\n"
                     % (posv, r["f0"], r["N"]))
            fh.write(",".join(hdr) + "\n")
            np.savetxt(fh, np.column_stack(cols), delimiter=",",
                       fmt="%.7g", comments="")
        self._say("已保存 %s" % p, clear=False)

    def export_mpt_profile(self):
        r = self._active_mpt()
        if r is None or "prof" not in r:
            messagebox.showinfo("提示", "先计算 MPT。")
            return
        p = self._askpath("mpt_profile.csv", "csv", [("CSV", "*.csv")])
        if not p:
            return
        prof = r["prof"]
        data = np.column_stack([
            prof["y"], np.abs(prof["pa"]), np.real(prof["pa"]),
            np.imag(prof["pa"]), np.abs(prof["ph"]),
            np.real(prof["ph"]), np.imag(prof["ph"]),
            np.abs(prof["p"])])
        with open(p, "w", encoding="utf-8", newline="\n") as fh:
            fh.write("# MPT profile x=0.04 m | %s | f0=%.6f Hz | N=%d\n"
                     % (self.dim_var.get(), r["f0"], r["N"]))
            fh.write("y_m,pa_abs,pa_re,pa_im,ph_abs,ph_re,ph_im,p_abs\n")
            np.savetxt(fh, data, delimiter=",", fmt="%.9g", comments="")
        self._say("已保存 %s" % p, clear=False)

    def export_mpt_vtu(self):
        r = self.mpt3
        if r is None:
            messagebox.showinfo("提示", "先计算 MPT-3D。")
            return
        p = self._askpath("mpt3d.vtu", "vtu", [("VTU", "*.vtu")])
        if not p:
            return
        GU, GV, GW = np.meshgrid(r["gu"], r["gv"], r["gw"])
        xyz = np.column_stack([GU.ravel(), GV.ravel(), GW.ravel()])
        fields = {}
        for name, a in (
                ("pa_re", np.real(r["pa"])),
                ("pa_im", np.imag(r["pa"])),
                ("ph_re", np.real(r["ph"])),
                ("ph_im", np.imag(r["ph"])),
                ("p_re", np.real(r["hat"]["p"])),
                ("p_im", np.imag(r["hat"]["p"])),
                ("pa_abs", np.abs(r["pa"])),
                ("ph_abs", np.abs(r["ph"])),
                ("p_abs", np.abs(r["hat"]["p"]))):
            fields[name] = np.asarray(a, float).ravel()
        n, m = mc.write_vtu(p, xyz, fields, None)
        self._say("已保存 %s（%d 点，点云）" % (p, n), clear=False)

    def export_phase_npz(self):
        r = self._active_mpt()
        if r is None:
            messagebox.showinfo("提示", "先计算 MPT。")
            return
        n = simpledialog.askinteger("相位序列", "一个周期分几个相位？",
                                    initialvalue=8, minvalue=2, maxvalue=72,
                                    parent=self)
        if not n:
            return
        p = self._askpath("phase_series.npz", "npz", [("NPZ", "*.npz")])
        if not p:
            return
        th = np.arange(n) * 360.0 / n
        e = np.exp(1j * np.deg2rad(th))
        pa = np.empty((n,) + np.shape(r["pa"]), np.float32)
        ph = np.empty_like(pa)
        pp = np.empty_like(pa)
        for k in range(n):
            pa[k] = np.real(r["pa"] * e[k])
            ph[k] = np.real(r["ph"] * e[k])
            pp[k] = np.real(r["hat"]["p"] * e[k])
            self._prog(0.9 * (k + 1) / n, "相位数据 %d/%d" % (k + 1, n))
        d = dict(theta_deg=th, pa=pa, ph=ph, p=pp, gu=r["gu"], gv=r["gv"],
                 f0=r["f0"], N=r["N"], c0=r.get("c0", np.nan),
                 rho0=r.get("rho0", np.nan))
        if self.dim_var.get() == "3D":
            d["gw"] = r["gw"]
        np.savez_compressed(p, **d)
        self._say("已保存 %s（%d 相位）" % (p, n), clear=False)

    def export_phase_gif(self):
        r = self._active_mpt()
        if r is None:
            messagebox.showinfo("提示", "先计算 MPT。")
            return
        n = simpledialog.askinteger("相位动画", "一个周期分几帧？",
                                    initialvalue=12, minvalue=2, maxvalue=72,
                                    parent=self)
        if not n:
            return
        d = filedialog.askdirectory(title="选择相位 PNG/GIF 输出文件夹",
                                    parent=self)
        if not d:
            return
        th = np.arange(n) * 360.0 / n
        old_field = self.mpt_field_var.get()
        old_theta = float(self.theta_var.get())
        if old_field not in ("p_A(θ)", "p_H(θ)", "p(θ)"):
            self.mpt_field_var.set("p_A(θ)")
        frames = []
        for k in range(n):
            self.theta_var.set(th[k])
            self._draw_mpt()
            self.update()
            fn = os.path.join(d, "mpt_phase_%03d.png" % k)
            self.fig_mpt.savefig(fn, dpi=140, facecolor=SURF)
            frames.append(fn)
            self._prog(0.9 * (k + 1) / n, "相位帧 %d/%d" % (k + 1, n))
        self.mpt_field_var.set(old_field)
        self.theta_var.set(old_theta)
        self._draw_mpt()
        try:
            from PIL import Image
            ims = [Image.open(f).convert("RGB") for f in frames]
            ims[0].save(os.path.join(d, "mpt_phase.gif"),
                        save_all=True, append_images=ims[1:],
                        duration=180, loop=0)
            for im in ims:
                im.close()
        except Exception:
            pass
        self._say("已保存相位 PNG/GIF：%s（%d 帧）" % (d, n), clear=False)

    def export_flow_csv(self):
        if not self.good2d:
            messagebox.showinfo("提示", "先读取 2D 快照。")
            return
        a, kind, lab, meta = self._flow_array()
        if a is None:
            return
        p = self._askpath("flow_field.csv", "csv", [("CSV", "*.csv")])
        if not p:
            return
        gu = np.asarray(self.good2d[0]["gu"], float)
        gv = np.asarray(self.good2d[0]["gv"], float)
        XX, YY = np.meshgrid(gu, gv)
        with open(p, "w", encoding="utf-8", newline="\n") as fh:
            fh.write("# %s | %s\n" % (lab, meta))
            fh.write("x_mm,y_mm,value\n")
            np.savetxt(fh, np.column_stack([XX.ravel() * 1e3,
                                            YY.ravel() * 1e3,
                                            np.asarray(a).ravel()]),
                       delimiter=",", fmt="%.7g", comments="")
        self._say("已保存 %s" % p, clear=False)

    def export_modal_csv(self):
        m = self.flow_modal
        if m is None:
            messagebox.showinfo("提示", "先计算 POD/SPOD/DMD。")
            return
        p = self._askpath("modal_spectrum.csv", "csv",
                          [("CSV", "*.csv")])
        if not p:
            return
        x, y, c, xl, yl, mx, my, title = m.spectrum()
        cols = [np.asarray(x).ravel(), np.asarray(y).ravel()]
        hdr = [xl, yl]
        if c is not None:
            cols.append(np.asarray(c).ravel())
            hdr.append("growth")
        with open(p, "w", encoding="utf-8", newline="\n") as fh:
            fh.write("# %s | %s | %s\n"
                     % (title, FLOW_LABEL.get(m.var, m.var), m.method))
            fh.write(",".join(hdr) + "\n")
            np.savetxt(fh, np.column_stack(cols), delimiter=",",
                       fmt="%.9g", comments="")
        self._say("已保存 %s" % p, clear=False)

    def _tec_sigma(self):
        return max(0.0, self._num(
            getattr(self, "tec_sigma_var", tk.StringVar(value="0")).get(),
            0.0))

    def _tec_smooth(self, a, gu, gv, s):
        a = np.asarray(a, float)
        return fc.smooth_2d(a, gu, gv, s) if s > 0 else a

    def _tec_complex(self, fields, prefix, Z, gu, gv, s):
        zr = self._tec_smooth(np.real(Z), gu, gv, s)
        zi = self._tec_smooth(np.imag(Z), gu, gv, s)
        fields[prefix + "_re"] = zr
        fields[prefix + "_im"] = zi
        fields[prefix + "_abs"] = np.hypot(zr, zi)
        fields[prefix + "_phase_deg"] = np.rad2deg(
            np.angle(zr + 1j * zi))

    def _tec_save(self, name, gu, gv, fields, mask, title, zone, **kw):
        if not fields:
            messagebox.showinfo("提示", "当前没有可导出的场。")
            return
        p = self._askpath(name, "dat",
                          [("Tecplot ASCII", "*.dat"),
                           ("所有文件", "*.*")])
        if not p:
            return
        try:
            path, size = tc.write_tecplot(
                p, gu, gv, fields, title=title, zone=zone,
                mask=mask, smooth_mm=0.0, **kw)
        except Exception:
            tb = traceback.format_exc(limit=4)
            self._show_error("Tecplot 导出失败", tb)
            return
        self._say("已保存 Tecplot：%s（%.2f MB）"
                  % (path, size / 1e6), clear=False)

    def export_tec_flow(self):
        good = self.good2d
        if not good:
            messagebox.showinfo("提示", "先读取 2D 快照。")
            return
        key = self._flow_key()
        mode = self.flow_mode_var.get()
        gu = np.asarray(good[0]["gu"], float)
        gv = np.asarray(good[0]["gv"], float)
        if mode == "瞬时":
            k = int(np.clip(self.flow_snap_var.get(), 0, len(good) - 1))
            d = fc.derive(good[k]["Z"], gu, gv)
            meta = "t=%.6f s  snapshot %d/%d" % (good[k]["t"], k + 1,
                                                 len(good))
        elif mode == "时均":
            st = self._flow_stats()
            d = fc.derive(st, gu, gv)
            d.update({k: st[k] for k in ("tke", "u_mean", "v_mean",
                                         "u_rms", "v_rms", "p_rms",
                                         "p_mean")})
            meta = "mean N=%d" % len(good)
        else:
            d = self._flow_stats()
            meta = "TKE N=%d" % len(good)
        keys = ["p", "p_pinf", "rho", "u", "v", "umag", "omega_z",
                "strain_mag", "Q", "T", "tke", "u_mean", "v_mean",
                "u_rms", "v_rms", "p_mean", "p_rms"]
        s = self._tec_sigma()
        fields = {}
        mask = None
        shape = (len(gv), len(gu))
        for k in keys:
            if k not in d:
                continue
            a = np.asarray(d[k], float)
            if a.ndim == 0:
                a = np.full(shape, float(a))
            if a.shape != shape:
                continue
            m = np.isfinite(a)
            mask = m if mask is None else (mask & m)
            fields[k] = self._tec_smooth(a, gu, gv, s)
        if key not in fields:
            messagebox.showinfo("提示", "当前变量不可用。")
            return
        self._tec_save("flow_tecplot.dat", gu, gv, fields, mask,
                       "PyFR Suite flow field", "flow %s" % meta)

    def export_tec_mpt(self):
        r = self._active_mpt()
        if r is None:
            messagebox.showinfo("提示", "先计算 MPT。")
            return
        X, Y, pa, ph, pp, posv = self._mpt_slice_complex(r)
        s = self._tec_sigma()
        fields = {}
        self._tec_complex(fields, "pa", pa, X, Y, s)
        self._tec_complex(fields, "ph", ph, X, Y, s)
        self._tec_complex(fields, "p", pp, X, Y, s)
        mask = (np.isfinite(pa) & np.isfinite(ph) & np.isfinite(pp))
        for k in ("S_H", "S_A"):
            if k in r:
                a = self._mpt_cut(r, r[k])
                mask &= np.isfinite(a)
                fields[k] = self._tec_smooth(a, X, Y, s)
        title = "PyFR Suite MPT slice %s" % (posv or "2D")
        self._tec_save("mpt_slice_tecplot.dat", X, Y, fields, mask,
                       title, "MPT %s f0=%.2f" % (posv, r["f0"]))

    def export_tec_howe(self):
        r = self.howe
        if r is None:
            messagebox.showinfo("提示", "先计算 Howe。")
            return
        gu = np.asarray(r["gu"], float)
        gv = np.asarray(r["gv"], float)
        s = self._tec_sigma()
        mask = np.asarray(r["valid"], bool).copy()
        fields = {}
        for k in ("P11", "P12", "P21", "P22", "PH"):
            a = np.asarray(r["H"][k], float)
            mask &= np.isfinite(a)
            fields[k] = self._tec_smooth(a, gu, gv, s)
        self._tec_complex(fields, "pa", r["pa"], gu, gv, s)
        self._tec_complex(fields, "ua", r["ua"], gu, gv, s)
        self._tec_complex(fields, "va", r["va"], gu, gv, s)
        om = np.asarray(r["om0"], float)
        mask &= np.isfinite(om)
        fields["om0"] = self._tec_smooth(om, gu, gv, s)
        self._tec_save("howe_tecplot.dat", gu, gv, fields, mask,
                       "PyFR Suite Howe field", "Howe f0=%.2f" % r["f0"])

    def export_tec_mode(self):
        m = self.flow_modal
        if m is None:
            messagebox.showinfo("提示", "先计算 POD/SPOD/DMD。")
            return
        v, label = m.current_mode()
        Zc = np.full(m.valid.shape, np.nan, complex)
        Zc[m.valid] = v
        gu = np.asarray(m.gu, float)
        gv = np.asarray(m.gv, float)
        s = self._tec_sigma()
        fields = {}
        self._tec_complex(fields, "mode", Zc, gu, gv, s)
        self._tec_save("modal_tecplot.dat", gu, gv, fields,
                       np.asarray(m.valid, bool),
                       "PyFR Suite %s mode %s" % (m.method, label),
                       "%s %s" % (m.method, label))

    def export_tec_flux(self):
        mf = self.flux
        if mf is None:
            messagebox.showinfo("提示", "先更新口部质量流率。")
            return
        th = np.linspace(0.0, 360.0, 73)
        e = np.exp(1j * np.deg2rad(th))
        qa = np.asarray(mf.get("Qa", mf.get("qA")), complex)
        qh = np.asarray(mf.get("Qh", mf.get("qH")), complex)
        Qa = np.real(np.outer(e, qa))
        Qh = np.real(np.outer(e, qh))
        mask = np.isfinite(Qa) & np.isfinite(Qh)
        s = self._tec_sigma()
        x = np.asarray(mf["x"], float)
        if s > 0:
            Qa = self._tec_smooth(Qa, x, th, s)
            Qh = self._tec_smooth(Qh, x, th, s)
        fields = {"qA": Qa, "qH": Qh}
        self._tec_save(
            "flux_tecplot.dat", np.asarray(mf["x"], float), th, fields,
            mask, "PyFR Suite mouth flux", "flux f0=%.2f" % mf["f0"],
            x_scale=1e3, y_scale=1.0, x_name="x_mm",
            y_name="theta_deg")

    def export_howe_npz(self):
        r = self.howe
        if r is None:
            messagebox.showinfo("提示", "先计算 Howe。")
            return
        p = self._askpath("howe.npz", "npz", [("NPZ", "*.npz")])
        if not p:
            return
        d = dict(gu=r["gu"], gv=r["gv"], f0=r["f0"], N=r["N"],
                 rho0=r["rho0"], c0=r["c0"], span=r["span"],
                 src=r["src"])
        for k in ("P11", "P12", "P21", "P22", "PH"):
            d[k] = r["H"][k]
        d["pa_re"] = np.real(r["pa"])
        d["pa_im"] = np.imag(r["pa"])
        d["ua_re"] = np.real(r["ua"])
        d["ua_im"] = np.imag(r["ua"])
        d["va_re"] = np.real(r["va"])
        d["va_im"] = np.imag(r["va"])
        d["om0"] = r["om0"]
        np.savez_compressed(p, **d)
        self._say("已保存 %s" % p, clear=False)

    def export_howe_csv(self):
        r = self.howe
        if r is None:
            messagebox.showinfo("提示", "先计算 Howe。")
            return
        p = self._askpath("howe_integrals.csv", "csv", [("CSV", "*.csv")])
        if not p:
            return
        keys = ("P11", "P12", "P21", "P22", "PH")
        with open(p, "w", encoding="utf-8", newline="\n") as fh:
            fh.write("# Howe | f0=%.6f Hz | N=%d | %s\n"
                     % (r["f0"], r["N"], r["src"]))
            fh.write("term,pos,neg,abs,net,R\n")
            for k in keys:
                st = hc.howe_integrals(r["H"][k][r["valid"]], r["dA"])
                fh.write("%s,%.9g,%.9g,%.9g,%.9g,%.9g\n"
                         % (k, st["pos"], st["neg"], st["abs"], st["net"],
                            st["R"]))
        self._say("已保存 %s" % p, clear=False)

    def export_couple_csv(self):
        if self.sync is None and self.flux is None:
            messagebox.showinfo("提示", "先做口部耦合分析。")
            return
        p = self._askpath("coupling.csv", "csv", [("CSV", "*.csv")])
        if not p:
            return
        with open(p, "w", encoding="utf-8", newline="\n") as fh:
            if self.sync is not None:
                ps = self.sync
                fh.write("# phase sync | y=%.6f m | ref=%s | "
                         "chi=%.6g%+.6gj\n"
                         % (ps["y_used"], ps["ref"], ps["chi"].real,
                            ps["chi"].imag))
                fh.write("x_mm,v_abs,v_phase_deg,dphi_deg,cos_dphi\n")
                ok = np.isfinite(ps["V_abs"])
                np.savetxt(fh, np.column_stack([
                    ps["x"][ok] * 1e3, ps["V_abs"][ok],
                    np.rad2deg(ps["V_phase"][ok]),
                    ps["dphi_deg"][ok], ps["cosdiff"][ok]]),
                    delimiter=",", fmt="%.7g", comments="")
            if self.flux is not None:
                mf = self.flux
                fh.write("# mouth flux | y=%.6f m | m_a=%s | m_h=%s\n"
                         % (mf["y_used"], mf["m_a"], mf["m_h"]))
        self._say("已保存 %s" % p, clear=False)

    def export_couple_npz(self):
        if self.sync is None and self.flux is None:
            messagebox.showinfo("提示", "先做口部耦合分析。")
            return
        p = self._askpath("coupling.npz", "npz", [("NPZ", "*.npz")])
        if not p:
            return
        d = {}
        if self.sync is not None:
            d.update(sync_x=self.sync["x"], sync_v=self.sync["V"],
                     sync_cos=self.sync["cosdiff"],
                     sync_chi=self.sync["chi"])
        if self.flux is not None:
            d.update(flux_x=self.flux["x"],
                     flux_qA=self.flux.get("qA"),
                     flux_qH=self.flux.get("qH"),
                     flux_m_a=self.flux["m_a"],
                     flux_m_h=self.flux["m_h"],
                     flux_chi=self.flux["chi"])
        np.savez_compressed(p, **d)
        self._say("已保存 %s" % p, clear=False)

    def export_report(self):
        p = self._askpath("suite_report.txt", "txt", [("TXT", "*.txt")])
        if not p:
            return
        L = []
        L.append("PyFR 深腔流声综合分析报告")
        L.append("生成时间：%s" % time.strftime("%Y-%m-%d %H:%M:%S"))
        if self.meta is not None:
            L.append("解文件：%s" % self.meta.path)
            L.append("网格：%s" % self.mesh.path)
            L.append("同目录快照：%d" % len(self.files))
        L.append("")
        L.append("数据流状态")
        L.append("  2D 快照：%s" % ("✓ %d" % len(self.good2d)
                                   if self.good2d else "·"))
        L.append("  3D 快照：%s" % ("✓ %d" % len(self.good3d)
                                   if self.good3d else "·"))
        L.append("  MPT-2D：%s" % ("✓" if self.mpt2 else "·"))
        L.append("  MPT-3D：%s" % ("✓" if self.mpt3 else "·"))
        L.append("  Howe：%s" % ("✓" if self.howe else "·"))
        L.append("")
        for tag, r in (("MPT-2D", self.mpt2), ("MPT-3D", self.mpt3)):
            if r is not None:
                L.append("%s：f0=%.3f Hz，N=%d，声能占比=%.4g%s"
                         % (tag, r["f0"], r["N"], r["acoustic_ratio"],
                            ("，残差=%.3g" % r["residual"])
                            if "residual" in r else ""))
        if self.howe is not None:
            r = self.howe
            L.append("Howe：P_H=%.6g W，∫P⁺=%.6g，∫P⁻=%.6g，"
                     "∫|P|=%.6g，R=%.4g"
                     % (r["ints"]["PH"], r["ph_stats"]["pos"],
                        r["ph_stats"]["neg"], r["ph_stats"]["abs"],
                        r["ph_stats"]["R"]))
            L.append("  声压源：%s" % r["src"])
        if self.sync is not None:
            L.append("相位同步：cos 均值=%.3f，同相占比=%.2f，"
                     "|v̂|峰 x=%.1f mm"
                     % (self.sync["cos_mean"], self.sync["frac_inphase"],
                        self.sync["x_peak"] * 1e3))
        if self.flux is not None:
            mf = self.flux
            dphi = np.angle(1j * mf["omega"] * mf["m_a"]
                            * np.conj(mf["chi"]))
            L.append("口部通量：|ṁ_A|=%.4g，|ṁ_H|=%.4g，"
                     "phase(dm_A/dt,χ)=%.1f°"
                     % (abs(mf["m_a"]), abs(mf["m_h"]),
                        np.rad2deg(dphi)))
        if self.fb is not None:
            fb = self.fb
            a_emit = (fb["alpha_emit_h"] if np.isfinite(
                fb["alpha_emit_h"]) else fb["alpha_emit"])
            L.append("反馈/α：κ=%.4f，Uc=%.3f m/s，k=%.2f，"
                     "R_d=%.3f，n=%d，γ=%.4f"
                     % (fb["kappa"], fb["Uc"], fb["k"], fb["Rd"],
                        fb["n"], fb["gamma"]))
            L.append("  α_eff=%.4f  α_edge=%.4f  α_emit=%.4f  "
                     "闭合=%.4f" % (fb["aeff"],
                                    fb["alpha"]["alpha_edge"],
                                    a_emit, fb["closure"]))
            L.append("  φ_rec=%.1f°  φ_form=%.1f°  γ_conv=%.4f"
                     % (np.rad2deg(fb["alpha"]["phi_rec"]),
                        np.rad2deg(fb["alpha"]["phi_form"]),
                        fb["gamma_total"]))
        with open(p, "w", encoding="utf-8", newline="\n") as fh:
            fh.write("\n".join(L) + "\n")
        self._say("已保存 %s" % p, clear=False)

    # ================================================================ 页面2 流场/模态
    def _page_flow(self):
        page = ttk.Frame(self.nb)
        self.nb.add(page, text="  ② 流场 / 模态  ")
        left = ScrollFrame(page, width=410)
        left.pack(side="left", fill="y", padx=(4, 6), pady=4)
        par = left.inner

        f = ttk.LabelFrame(par, text=" 1. 数据（当前 2D z 平面） ")
        f.pack(fill="x", padx=4, pady=(4, 6))
        self.flow_data_lbl = ttk.Label(f, text="2D 快照：未读取",
                                       foreground=MUTED, wraplength=370)
        self.flow_data_lbl.pack(anchor="w", padx=6, pady=(6, 2))
        r = ttk.Frame(f)
        r.pack(fill="x", padx=6, pady=(0, 6))
        ttk.Button(r, text="读取 2D 快照", width=13,
                   command=self.read2d).pack(side="left")
        ttk.Button(r, text="刷新", width=6,
                   command=self._flow_sync_data).pack(side="left", padx=4)
        ttk.Label(f, text="使用 ① 页的 z/厚度/nx/ny/范围/屏蔽设置。",
                  foreground=MUTED).pack(anchor="w", padx=6, pady=(0, 4))

        g = ttk.LabelFrame(par, text=" 2. 显示 ")
        g.pack(fill="x", padx=4, pady=6)
        r = ttk.Frame(g)
        r.pack(fill="x", padx=6, pady=(6, 2))
        ttk.Label(r, text="变量").pack(side="left")
        self.flow_field_var = tk.StringVar(value="p′ [Pa]")
        ttk.Combobox(r, textvariable=self.flow_field_var, width=18,
                     state="readonly",
                     values=[lab for _, lab in FLOW_FIELDS]).pack(
            side="left", padx=3)
        ttk.Label(r, text="时刻").pack(side="left", padx=(6, 0))
        self.flow_mode_var = tk.StringVar(value="瞬时")
        ttk.Combobox(r, textvariable=self.flow_mode_var, width=6,
                     state="readonly",
                     values=["瞬时", "时均", "TKE"]).pack(
            side="left", padx=2)
        r = ttk.Frame(g)
        r.pack(fill="x", padx=6, pady=2)
        self.flow_snap_var = tk.IntVar(value=0)
        self.flow_snap_scale = ttk.Scale(
            r, from_=0, to=0, variable=self.flow_snap_var,
            command=lambda v: self._flow_draw())
        self.flow_snap_scale.pack(side="left", fill="x", expand=True, padx=2)
        self.flow_snap_lbl = ttk.Label(r, text="0", width=6)
        self.flow_snap_lbl.pack(side="left")
        r = ttk.Frame(g)
        r.pack(fill="x", padx=6, pady=2)
        ttk.Label(r, text="平滑 σ [mm]").pack(side="left")
        self.flow_sigma_var = tk.StringVar(value="0.0")
        ttk.Entry(r, textvariable=self.flow_sigma_var, width=6).pack(
            side="left", padx=3)
        ttk.Label(r, text="色图").pack(side="left", padx=(6, 0))
        self.flow_cmap_var = tk.StringVar(value="双极")
        ttk.Combobox(r, textvariable=self.flow_cmap_var, width=9,
                     state="readonly",
                     values=["双极", "viridis", "twilight"]).pack(
            side="left", padx=2)
        self.flow_equal_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(r, text="等比例", variable=self.flow_equal_var
                        ).pack(side="left", padx=(4, 0))
        r = ttk.Frame(g)
        r.pack(fill="x", padx=6, pady=2)
        ttk.Label(r, text="色标 min").pack(side="left")
        self.flow_cmin_var = tk.StringVar()
        ttk.Entry(r, textvariable=self.flow_cmin_var, width=7).pack(
            side="left", padx=2)
        ttk.Label(r, text="max").pack(side="left", padx=(4, 0))
        self.flow_cmax_var = tk.StringVar()
        ttk.Entry(r, textvariable=self.flow_cmax_var, width=7).pack(
            side="left", padx=2)
        ttk.Button(r, text="自动", width=5,
                   command=self._flow_auto_clim).pack(side="left", padx=3)
        ttk.Button(g, text="显示流场", width=12,
                   command=self._flow_draw).pack(anchor="w", padx=6,
                                                 pady=(2, 6))

        m = ttk.LabelFrame(par, text=" 3. POD / SPOD / DMD ")
        m.pack(fill="x", padx=4, pady=6)
        r = ttk.Frame(m)
        r.pack(fill="x", padx=6, pady=(6, 2))
        ttk.Label(r, text="方法").pack(side="left")
        self.flow_method_var = tk.StringVar(value="POD")
        ttk.Combobox(r, textvariable=self.flow_method_var, width=6,
                     state="readonly",
                     values=["POD", "SPOD", "DMD",
                             "SPOD-MPT"]).pack(side="left", padx=2)
        ttk.Label(r, text="变量").pack(side="left", padx=(8, 0))
        self.flow_mvar_var = tk.StringVar(value="p′ [Pa]")
        ttk.Combobox(r, textvariable=self.flow_mvar_var, width=15,
                     state="readonly",
                     values=[lab for k, lab in FLOW_FIELDS
                             if k not in ("tke", "u_mean", "v_mean",
                                          "u_rms", "v_rms", "p_mean",
                                          "p_rms")]).pack(
            side="left", padx=2)
        r = ttk.Frame(m)
        r.pack(fill="x", padx=6, pady=2)
        ttk.Label(r, text="模态数/秩").pack(side="left")
        self.flow_nmodes_var = tk.StringVar(value="10")
        ttk.Entry(r, textvariable=self.flow_nmodes_var, width=5).pack(
            side="left", padx=2)
        self.flow_demean_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(r, text="去均值", variable=self.flow_demean_var
                        ).pack(side="left", padx=(4, 0))
        ttk.Label(r, text="SPOD 块长").pack(side="left", padx=(6, 0))
        self.flow_nfft_var = tk.StringVar(value="0")
        ttk.Entry(r, textvariable=self.flow_nfft_var, width=5).pack(
            side="left", padx=2)
        ttk.Label(r, text="重叠%").pack(side="left", padx=(4, 0))
        self.flow_overlap_var = tk.StringVar(value="50")
        ttk.Entry(r, textvariable=self.flow_overlap_var, width=4).pack(
            side="left", padx=2)
        self.flow_calc_btn = ttk.Button(
            m, text="计算模态", width=12, command=self._flow_compute)
        self.flow_calc_btn.pack(anchor="w", padx=6, pady=(2, 2))
        self.flow_info = ttk.Label(m, text="", foreground=INK2,
                                   wraplength=370, justify="left")
        self.flow_info.pack(anchor="w", padx=6, pady=(0, 6))

        s = ttk.LabelFrame(par, text=" 4. 模态显示 ")
        s.pack(fill="x", padx=4, pady=6)
        r = ttk.Frame(s)
        r.pack(fill="x", padx=6, pady=(6, 2))
        ttk.Label(r, text="模态/阶").pack(side="left")
        self.flow_sel_var = tk.IntVar(value=0)
        self.flow_sel_scale = ttk.Scale(
            r, from_=0, to=0, variable=self.flow_sel_var,
            command=lambda v: self._flow_sel_changed())
        self.flow_sel_scale.pack(side="left", fill="x", expand=True, padx=2)
        self.flow_sel_lbl = ttk.Label(r, text="0", width=5)
        self.flow_sel_lbl.pack(side="left")
        r = ttk.Frame(s)
        r.pack(fill="x", padx=6, pady=2)
        ttk.Label(r, text="SPOD 频率").pack(side="left")
        self.flow_freq_var = tk.StringVar()
        self.flow_freq_cb = ttk.Combobox(
            r, textvariable=self.flow_freq_var, width=10, state="readonly")
        self.flow_freq_cb.pack(side="left", padx=2)
        self.flow_freq_cb.bind("<<ComboboxSelected>>",
                               lambda e: self._flow_freq_changed())
        ttk.Button(r, text="应用", width=5,
                   command=self._flow_freq_changed).pack(side="left", padx=2)
        r = ttk.Frame(s)
        r.pack(fill="x", padx=6, pady=2)
        ttk.Label(r, text="MPT 分量").pack(side="left")
        self.flow_mpt_comp_var = tk.StringVar(value="p_A")
        cb = ttk.Combobox(r, textvariable=self.flow_mpt_comp_var, width=6,
                          state="readonly", values=["p_A", "p_H", "p"])
        cb.pack(side="left", padx=2)
        cb.bind("<<ComboboxSelected>>", lambda e: self._flow_draw_mode())
        r = ttk.Frame(s)
        r.pack(fill="x", padx=6, pady=2)
        ttk.Label(r, text="分量").pack(side="left")
        self.flow_comp_var = tk.StringVar(value="实部")
        ttk.Combobox(r, textvariable=self.flow_comp_var, width=7,
                     state="readonly",
                     values=["实部", "虚部", "幅值", "相位"]).pack(
            side="left", padx=2)
        ttk.Button(r, text="显示模态", width=10,
                   command=self._flow_draw_mode).pack(side="left", padx=4)
        ttk.Button(r, text="显示谱", width=8,
                   command=self._flow_draw_spec).pack(side="left")
        self.flow_sel_lbl2 = ttk.Label(s, text="", foreground=MUTED,
                                       wraplength=370)
        self.flow_sel_lbl2.pack(anchor="w", padx=6, pady=(0, 6))

        right = ttk.Frame(page)
        right.pack(side="left", fill="both", expand=True, pady=4)
        self.flow_nb = ttk.Notebook(right)
        self.flow_nb.pack(fill="both", expand=True)
        self.fig_flow = self._flow_make_tab("  流场  ")
        self.fig_fmode = self._flow_make_tab("  模态  ")
        self.fig_fspec = self._flow_make_tab("  谱  ")
        self.ax_flow = self.fig_flow.add_subplot(111)
        self.ax_fmode = self.fig_fmode.add_subplot(111)
        self.ax_fspec = self.fig_fspec.add_subplot(111)
        for ax, txt in ((self.ax_flow, "读取 2D 快照后显示流场"),
                        (self.ax_fmode, "计算 POD/SPOD/DMD 后显示模态"),
                        (self.ax_fspec, "计算后显示模态谱")):
            ax.set_facecolor(SURF)
            ax.text(0.5, 0.5, txt, transform=ax.transAxes,
                    ha="center", va="center", color=MUTED)
            ax.set_axis_off()
        self._flow_sync_data()

    def _flow_make_tab(self, text):
        frame = ttk.Frame(self.flow_nb)
        self.flow_nb.add(frame, text=text)
        fig = Figure(figsize=(9.4, 7.2), dpi=100, facecolor=SURF)
        can = FigureCanvasTkAgg(fig, master=frame)
        tb = NavigationToolbar2Tk(can, frame, pack_toolbar=False)
        tb.update()
        tb.pack(side="bottom", fill="x")
        can.get_tk_widget().pack(fill="both", expand=True)
        can.draw_idle()
        if "流场" in text:
            self.can_flow = can
        elif "模态" in text:
            self.can_fmode = can
        else:
            self.can_fspec = can
        return fig

    def _flow_canvas(self, fig):
        for name in ("can_flow", "can_fmode", "can_fspec"):
            can = getattr(self, name, None)
            if can is not None and can.figure is fig:
                return can
        return None

    def _flow_key(self):
        lab = self.flow_field_var.get()
        for k, v in FLOW_LABEL.items():
            if v == lab:
                return k
        return "p_pinf"

    def _flow_mkey(self):
        lab = self.flow_mvar_var.get()
        for k, v in FLOW_LABEL.items():
            if v == lab:
                return k
        return "p_pinf"

    def _flow_sync_data(self):
        if not hasattr(self, "flow_data_lbl"):
            return
        good = self.good2d
        if not good:
            self.flow_data_lbl.configure(text="2D 快照：未读取（点上方按钮）")
            self.flow_snap_scale.configure(to=0)
            self.flow_snap_lbl.configure(text="0")
            return
        n = len(good)
        self.flow_data_lbl.configure(
            text="2D 快照：%d 个，%d×%d" % (n, len(good[0]["gu"]),
                                           len(good[0]["gv"])))
        self.flow_snap_scale.configure(to=max(0, n - 1))
        if self.flow_snap_var.get() >= n:
            self.flow_snap_var.set(n - 1)
        self.flow_snap_lbl.configure(text="%d/%d"
                                     % (self.flow_snap_var.get() + 1, n))
        if getattr(self, "_flow_data_id", None) != id(good):
            self._flow_data_id = id(good)
            self.flow_modal = None
            self._flow_mean_key = None
            self._flow_mean = None

    def _flow_stats(self):
        key = id(self.good2d)
        if self._flow_mean_key != key:
            good = self.good2d
            u = np.array([np.asarray(r["Z"]["u"], float) for r in good])
            v = np.array([np.asarray(r["Z"]["v"], float) for r in good])
            p = np.array([np.asarray(r["Z"]["p"], float) for r in good])
            rho = np.array([np.asarray(r["Z"]["rho"], float) for r in good])
            st = fc.mean_tke(good)
            st.update(u=u.mean(axis=0), v=v.mean(axis=0),
                      p=p.mean(axis=0), rho=rho.mean(axis=0))
            self._flow_mean = st
            self._flow_mean_key = key
        return self._flow_mean

    def _flow_array(self):
        good = self.good2d
        if not good:
            messagebox.showinfo("提示", "先读取 2D 快照。")
            return None, None, None, ""
        key = self._flow_key()
        mode = self.flow_mode_var.get()
        gu = np.asarray(good[0]["gu"], float)
        gv = np.asarray(good[0]["gv"], float)
        if mode == "瞬时":
            k = int(np.clip(self.flow_snap_var.get(), 0, len(good) - 1))
            d = fc.derive(good[k]["Z"], gu, gv)
            meta = "t=%.5f s，快照 %d/%d" % (good[k]["t"], k + 1, len(good))
        elif mode == "时均":
            st = self._flow_stats()
            d = fc.derive(st, gu, gv)
            d.update({k: st[k] for k in ("tke", "u_mean", "v_mean",
                                         "u_rms", "v_rms", "p_rms",
                                         "p_mean")})
            meta = "时均（N=%d）" % len(good)
        else:
            d = self._flow_stats()
            meta = "TKE（N=%d）" % len(good)
        if key not in d:
            messagebox.showinfo(
                "提示", "%s 在“%s”模式下不可用；请切到瞬时/时均/TKE。"
                % (FLOW_LABEL.get(key, key), mode))
            return None, None, None, ""
        a = np.asarray(d[key], float)
        sigma = self._num(self.flow_sigma_var.get(), 0.0)
        if sigma > 0:
            a = fc.smooth_2d(a, gu, gv, sigma)
        kind = ("signed" if key in
                ("u", "v", "p", "p_pinf", "omega_z", "Q",
                 "u_mean", "v_mean", "p_mean") else "abs")
        return a, kind, FLOW_LABEL.get(key, key), meta

    def _flow_lim(self, a, kind):
        cmin = self._num(self.flow_cmin_var.get(), None)
        cmax = self._num(self.flow_cmax_var.get(), None)
        if cmin is not None and cmax is not None and cmax > cmin:
            return cmin, cmax
        v = a[np.isfinite(a)]
        if v.size == 0:
            return -1, 1
        if kind == "phase":
            return -np.pi, np.pi
        hi = float(np.percentile(np.abs(v), 99.5))
        if kind == "abs":
            return 0.0, hi if hi > 0 else 1.0
        hi = hi if hi > 0 else 1.0
        return -hi, hi

    def _flow_cmap(self):
        name = self.flow_cmap_var.get()
        if name == "viridis":
            return CMAP_ABS
        if name == "twilight":
            return CMAP_PHASE
        return CMAP_SIGNED

    def _flow_draw(self):
        if not self.good2d:
            return
        a, kind, lab, meta = self._flow_array()
        if a is None:
            return
        gu = np.asarray(self.good2d[0]["gu"], float) * 1e3
        gv = np.asarray(self.good2d[0]["gv"], float) * 1e3
        vmin, vmax = self._flow_lim(a, kind)
        self.fig_flow.clf()
        ax = self.fig_flow.add_axes([0.10, 0.10, 0.74, 0.80])
        ax.set_facecolor(SURF)
        im = ax.imshow(np.ma.masked_invalid(a), origin="lower",
                       aspect=("equal" if self.flow_equal_var.get()
                               else "auto"),
                       extent=[gu[0], gu[-1], gv[0], gv[-1]],
                       cmap=self._flow_cmap(), vmin=vmin, vmax=vmax,
                       interpolation="nearest")
        cax = self.fig_flow.add_axes([0.855, 0.15, 0.022, 0.70])
        cb = self.fig_flow.colorbar(im, cax=cax)
        cb.ax.tick_params(labelsize=8)
        ax.set_xlabel("x [mm]")
        ax.set_ylabel("y [mm]")
        ax.set_title("%s   %s" % (lab, meta), fontsize=9)
        self.ax_flow = ax
        can = self._flow_canvas(self.fig_flow)
        if can is not None:
            can.draw_idle()
        self.flow_snap_lbl.configure(
            text="%d/%d" % (self.flow_snap_var.get() + 1,
                            len(self.good2d)))

    def _flow_auto_clim(self):
        self.flow_cmin_var.set("")
        self.flow_cmax_var.set("")
        self._flow_draw()

    def _flow_compute(self):
        if self._busy:
            self._say("已有计算在进行，本次模态计算忽略。", clear=False)
            return
        if not self.good2d:
            messagebox.showinfo("提示", "先读取 2D 快照。")
            return
        if len(self.good2d) < 4:
            messagebox.showinfo("提示", "至少需要 4 个快照。")
            return
        method = self.flow_method_var.get()
        var = self._flow_mkey()
        if var in ("tke", "u_mean", "v_mean", "u_rms", "v_rms",
                   "p_mean", "p_rms"):
            messagebox.showinfo("提示", "模态变量请选瞬时场量。")
            return
        try:
            nmodes = int(self._num(self.flow_nmodes_var.get(), 10))
            nfft = int(self._num(self.flow_nfft_var.get(), 0))
            overlap = float(self._num(self.flow_overlap_var.get(), 50.0))
            demean = bool(self.flow_demean_var.get())
            c0 = float(self._num(self.c_var.get(), 343.0))
        except Exception as e:
            messagebox.showwarning("参数", str(e))
            return
        good = self.good2d
        gu = np.asarray(good[0]["gu"], float)
        gv = np.asarray(good[0]["gv"], float)
        jid = self._flow_job + 1
        self._flow_job = jid
        t0 = time.time()
        self._flow_t0 = t0
        self._busy = True
        self.flow_calc_btn.configure(state="disabled")
        self.pbar.configure(maximum=1000, value=0)
        self._status("准备模态分解…")
        self._say("模态分解：%s，变量=%s，N=%d，模态数=%d"
                  % (method, FLOW_LABEL.get(var, var), len(good), nmodes))

        def work():
            try:
                def prog(a, b):
                    self._ui_q.put(("prog", 0.05 + 0.9 * a / max(1, b),
                                    "SPOD %d/%d" % (a, b)))

                if method == "SPOD-MPT":
                    m = fc.SPODMPT(
                        good, gu, gv,
                        dict(nmodes=nmodes, nfft=nfft,
                             overlap=overlap, c0=c0),
                        progress=prog)
                else:
                    fields = []
                    for r in good:
                        d = fc.derive(r["Z"], gu, gv)
                        fields.append(np.asarray(d[var], float))
                    valid = np.isfinite(fields[0])
                    for a in fields[1:]:
                        valid &= np.isfinite(a)
                    if int(valid.sum()) < 10:
                        raise ValueError("有效网格点太少：检查掩膜/范围。")
                    X = np.array([a[valid] for a in fields]).T
                    times = np.array([r["t"] for r in good], float)
                    m = fc.Modal(method, var, gu, gv, valid, X, times,
                                 dict(nmodes=nmodes, nfft=nfft,
                                      overlap=overlap, demean=demean),
                                 progress=prog)
                if jid != self._flow_job:
                    return
                self._ui_q.put(("done",
                                lambda mm: self._flow_modal_done(mm, jid),
                                m))
            except Exception:
                if jid != self._flow_job:
                    return
                self._ui_q.put(("error",
                                lambda tb: self._flow_modal_error(tb, jid),
                                traceback.format_exc()))

        threading.Thread(target=work, daemon=True).start()

    def _flow_modal_error(self, tb, jid=None):
        if jid is not None and jid != self._flow_job:
            return
        self.flow_calc_btn.configure(state="normal")
        self._show_error("模态分解失败", tb)

    def _show_error(self, title, tb):
        self._say("%s：\n%s" % (title, tb), clear=False)
        messagebox.showerror(title, tb)

    def _flow_modal_done(self, m, jid=None):
        if jid is not None and jid != self._flow_job:
            return
        self.flow_modal = m
        self.flow_modal_var = m.var
        self.flow_modal_method = m.method
        self.flow_calc_btn.configure(state="normal")
        self.flow_sel_scale.configure(to=max(0, m.nm - 1))
        self.flow_sel_var.set(0)
        if m.method in ("SPOD", "SPOD-MPT"):
            vals = ["%.2f" % f for f in m.freqs]
            self.flow_freq_cb.configure(values=vals)
            self.flow_freq_var.set(vals[m.freq_index])
        else:
            self.flow_freq_cb.configure(values=[])
            self.flow_freq_var.set("")
        self.flow_info.configure(text=m.label())
        self.flow_sel_lbl.configure(text="1/%d" % m.nm)
        self.flow_sel_lbl2.configure(text=m.label())
        self._flow_draw_mode()
        self._flow_draw_spec()
        self._say("模态完成：%s，%s，用时 %.1f s"
                  % (m.method, m.label(),
                     time.time() - getattr(self, "_flow_t0", time.time())),
                  clear=False)

    def _flow_sel_changed(self):
        m = self.flow_modal
        if m is None:
            return
        i = int(np.clip(self.flow_sel_var.get(), 0, m.nm - 1))
        if m.method in ("SPOD", "SPOD-MPT"):
            m.rank_index = i
        else:
            m.mode_index = i
        self.flow_sel_lbl.configure(text="%d/%d" % (i + 1, m.nm))
        self.flow_sel_lbl2.configure(text=m.label())
        self.flow_info.configure(text=m.label())
        self._flow_draw_mode()

    def _flow_freq_changed(self):
        m = self.flow_modal
        if m is None or m.method not in ("SPOD", "SPOD-MPT"):
            return
        try:
            target = float(self.flow_freq_var.get())
        except Exception:
            return
        i = int(np.argmin(np.abs(np.asarray(m.freqs) - target)))
        m.freq_index = i
        self.flow_sel_var.set(0)
        m.rank_index = 0
        self.flow_info.configure(text=m.label())
        self.flow_sel_lbl2.configure(text=m.label())
        self._flow_draw_mode()

    def _flow_draw_mode(self):
        m = self.flow_modal
        if m is None:
            return
        if getattr(m, "method", "") == "SPOD-MPT":
            m.mpt_component = self.flow_mpt_comp_var.get()
        comp = {"实部": "real", "虚部": "imag",
                "幅值": "abs", "相位": "phase"}.get(
                    self.flow_comp_var.get(), "real")
        Z, lab = m.mode_grid(comp)
        gu = np.asarray(m.gu, float) * 1e3
        gv = np.asarray(m.gv, float) * 1e3
        kind = ("phase" if comp == "phase" else
                "abs" if comp == "abs" else "signed")
        vmin, vmax = self._flow_lim(Z, kind)
        self.fig_fmode.clf()
        ax = self.fig_fmode.add_axes([0.10, 0.10, 0.74, 0.80])
        ax.set_facecolor(SURF)
        im = ax.imshow(np.ma.masked_invalid(Z), origin="lower",
                       aspect=("equal" if self.flow_equal_var.get()
                               else "auto"),
                       extent=[gu[0], gu[-1], gv[0], gv[-1]],
                       cmap=(CMAP_PHASE if kind == "phase" else
                             CMAP_ABS if kind == "abs" else CMAP_SIGNED),
                       vmin=vmin, vmax=vmax, interpolation="nearest")
        cax = self.fig_fmode.add_axes([0.855, 0.15, 0.022, 0.70])
        cb = self.fig_fmode.colorbar(im, cax=cax)
        cb.ax.tick_params(labelsize=8)
        ax.set_xlabel("x [mm]")
        ax.set_ylabel("y [mm]")
        ax.set_title("%s   %s" % (FLOW_LABEL.get(m.var, m.var), lab),
                     fontsize=9)
        self.ax_fmode = ax
        can = self._flow_canvas(self.fig_fmode)
        if can is not None:
            can.draw_idle()

    def _flow_draw_spec(self):
        m = self.flow_modal
        if m is None:
            return
        x, y, c, xl, yl, mx, my, title = m.spectrum()
        self.fig_fspec.clf()
        ax = self.fig_fspec.add_axes([0.12, 0.14, 0.80, 0.74])
        ax.set_facecolor(SURF)
        ax.plot(x, y, "-", color="#2a78d6", lw=1.6)
        ax.plot([mx], [my], "o", color="#eb6834", ms=6)
        ax.set_xlabel(xl)
        ax.set_ylabel(yl)
        ax.set_title(title + "   " + FLOW_LABEL.get(m.var, m.var),
                     fontsize=9)
        ax.grid(color=GRID, lw=0.6)
        self.ax_fspec = ax
        can = self._flow_canvas(self.fig_fspec)
        if can is not None:
            can.draw_idle()

    # ================================================================ 自检
    def destroy(self):
        for fn in (mc.shutdown_pool, hc.shutdown_pool, sc.shutdown_pool):
            try:
                fn()
            except Exception:
                pass
        super().destroy()


def _install_exchook():
    def hook(etype, exc, tb):
        txt = "".join(traceback.format_exception(etype, exc, tb))
        base = (os.path.dirname(os.path.abspath(sys.executable))
                if getattr(sys, "frozen", False) else APP_DIR)
        try:
            with open(os.path.join(base, "SUITE_error.log"), "w",
                      encoding="utf-8", newline="\n") as fh:
                fh.write(txt)
        except Exception:
            pass
        try:
            messagebox.showerror("PyFR Suite 错误", txt[-3000:])
        except Exception:
            pass
    sys.excepthook = hook


def selftest():
    import contextlib
    import io
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        ok = True
        ok &= hc.selftest(None)
        ok &= mc.mpt_selftest()
        ok &= m3.mpt3d_selftest()
        ok &= m3.full_linear_selftest()
        ok &= ac.selftest()
        try:
            import model_core as model
            mok = bool(model.selftest(verbose=False))
            ok &= mok
            print("MODEL SELFTEST %s" % ("OK" if mok else "FAIL"))
        except Exception:
            ok = False
            print("MODEL SELFTEST FAIL")
    txt = buf.getvalue()
    try:
        print(txt)
    except Exception:
        pass
    base = (os.path.dirname(os.path.abspath(sys.executable))
            if getattr(sys, "frozen", False) else APP_DIR)
    try:
        with open(os.path.join(base, "SUITE_selftest.log"), "w",
                  encoding="utf-8", newline="\n") as fh:
            fh.write(txt)
    except Exception:
        pass
    return ok


def smoke(sol=None, mesh=None):
    """小网格真实数据冒烟测试（验证打包后进程池/数据流）。"""
    import glob
    import io
    import contextlib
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
            r = hc.map_jobs(jobs, mesh=meta, mesh_path=m.path, nproc=2)
            g2 = sorted([x for x in r if x and x.get("ok")],
                        key=lambda x: x["t"])
            print("2D snapshots:", len(g2))
            mp2 = mc.compute_mpt(g2, 554.9)
            print("MPT-2D ratio:", mp2["acoustic_ratio"])
            ps = mc.phase_sync2d(mp2)
            print("sync cos:", ps["cos_mean"])
            mf = mc.mouth_flux2d(mp2)
            print("flux mA:", abs(mf["m_a"]))
            hw = hc.compute_from_flow(g2, 554.9, pa_kind="mpt")
            print("Howe PH:", hw["ints"]["PH"])
            # 反馈链冒烟（模态 κ → α → 边缘力）
            d2, tt, xx, yy = ac.slice_series(g2, "wz", dim="2D")
            i0 = int(np.argmin(np.abs(xx - 0.02)))
            i1 = int(np.argmin(np.abs(xx - 0.075)))
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                ee = np.nanmean(np.abs(d2[:, :, i0:i1 + 1]) ** 2,
                                axis=(0, 2))
            jm = int(np.nanargmax(ee))
            j0 = int(np.argmin(np.abs(yy - (yy[jm] - 0.012))))
            j1 = int(np.argmin(np.abs(yy - (yy[jm] + 0.012))))
            md, _, _, _, _ = ac.dmd_mode(
                d2[:, j0:j1 + 1, i0:i1 + 1], tt, 554.9,
                rank=min(6, len(tt) - 2))
            pl = ac.phase_localization(md, xx[i0:i1 + 1],
                                       yy[j0:j1 + 1], wthr=0.15)
            k = pl["k_fit"]
            rfb = ac.compute_from_mpt(mp2, 554.9, 14.88, 340.3, 0.08,
                                      0.12, dim="2D", ref="lip_ua",
                                      k_override=k)
            ef = ac.edge_force_series(g2, L=0.08)
            Fh = ac.series_phasor(ef["F"], ef["times"], 554.9)
            print("feedback: kappa=%.3f aeff=%.3f edge|F|=%.3g"
                  % (2 * np.pi * 554.9 / abs(k) / 14.88,
                     ac.alpha_eff(5, 554.9, 0.08, 14.88, 340.3,
                                  2 * np.pi * 554.9 / abs(k) / 14.88),
                     abs(Fh)))
            p3 = dict(nx=30, ny=36, nz=10,
                      bounds=(-0.01, 0.09, -0.13, 0.01, 0.0, 0.06),
                      method="idw", mask=True)
            jobs3 = [dict(path=f, **p3) for f in files]
            r3 = mc.map_jobs(jobs3, mesh=meta, mesh_path=m.path, nproc=2,
                             job_fn=m3.volume_job)
            g3 = sorted([x for x in r3 if x and x.get("ok")],
                        key=lambda x: x["t"])
            print("3D snapshots:", len(g3))
            mp3 = m3.compute_mpt3d(g3, 554.9)
            print("MPT-3D ratio:", mp3["acoustic_ratio"])
            ps3 = m3.phase_sync3d(mp3)
            print("3D sync cos:", ps3["cos_mean"])
            mf3 = m3.mouth_flux3d(mp3)
            print("3D flux mA:", abs(mf3["m_a"]))
    except Exception:
        ok = False
        buf.write("\n" + traceback.format_exc())
    txt = buf.getvalue()
    try:
        print(txt)
    except Exception:
        pass
    base = (os.path.dirname(os.path.abspath(sys.executable))
            if getattr(sys, "frozen", False) else APP_DIR)
    try:
        with open(os.path.join(base, "SUITE_smoke.log"), "w",
                  encoding="utf-8", newline="\n") as fh:
            fh.write(txt)
    except Exception:
        pass
    return ok


def engine_test():
    """合成小数据，验证“独立进程 + 队列”在源码/冻结 exe 下能跑通。"""
    app = App()
    app.withdraw()
    app.update()
    N, ny, nx, nz = 16, 5, 9, 3
    t = np.arange(N) * 2e-4
    gu = np.linspace(-0.01, 0.09, nx)
    gv = np.linspace(-0.01, 0.01, ny)
    gw = np.linspace(0, 0.06, nz)
    good = []
    for k in range(N):
        v = np.zeros((ny, nx, nz))
        for f, ph in ((100, 0.2), (200, -0.5), (300, 0.9)):
            v += (0.1 + 0.5 * np.clip(gu / 0.08, 0, 1))[
                None, :, None] * np.cos(2 * np.pi * f * t[k] + ph)
        Z = {"u": 0 * v, "v": v, "w": 0 * v, "p": 2 * v,
             "rho": np.ones_like(v)}
        good.append({"t": t[k], "gu": gu, "gv": gv, "gw": gw, "Z": Z})
    app.good3d = good
    app.key3d = ("engine-test",)
    out = {}

    def done(ps):
        out["ok"] = np.asarray(ps["freqs"]).tolist()

    app._run_process(
        "fig14",
        dict(freqs=np.array([100., 200., 300.]), y=0.0, ref="p",
             rho0=1.2, c0=340., top=True, full=False),
        done, key=("3d", ("engine-test",)), good=good)
    t0 = time.time()
    while time.time() - t0 < 30 and "ok" not in out:
        app.update()
        time.sleep(0.02)
    ok = out.get("ok") == [100.0, 200.0, 300.0]
    app.destroy()
    return ok


def feature_check():
    """UI 结构自检：页签、关键控件和回调是否齐全（不读大数据）。"""
    app = None
    missing = []
    try:
        app = App()
        app.withdraw()
        app.update()
        tabs = [app.nb.tab(i, "text").strip()
                for i in range(app.nb.index("end"))]
        want = list(PAGES)
        if len(tabs) != len(want):
            missing.append("页签数量 %d != %d" % (len(tabs), len(want)))
        for i, (a, b) in enumerate(zip(tabs, want)):
            if a != b:
                missing.append("页签 %d: %r != %r" % (i, a, b))
        req = {
            "流场": ("_page_flow", "_flow_compute", "_flow_draw_mode"),
            "切片": ("_sl_load_click", "_sl_modal_compute",
                     "_sl_anim_build", "_sl_howe_compute",
                     "_sl_export_png", "_sl_export_csv", "_sl_export_vtu",
                     "_sl_anim_gif", "_sl_batch_export"),
            "MPT": ("compute_mpt", "_draw_mpt", "export_mpt_npz",
                    "export_mpt_vtu", "export_phase_gif"),
            "Howe": ("compute_howe", "howe_play", "howe_query",
                     "export_howe_partition_csv"),
            "反馈": ("compute_feedback", "export_alpha_csv",
                     "export_kappa_npz"),
            "探针": ("_pr_load", "_pr_draw_time", "_pr_draw_psd",
                     "_pr_draw_spl", "_pr_draw_wave", "_pr_png",
                     "_pr_csv"),
            "壁面": ("_wl_load", "_wl_stats", "_wl_draw",
                     "_wl_draw_point", "_wl_anim_show", "_wl_gif",
                     "_wl_csv_points", "_wl_csv_series", "_wl_vtu"),
            "模型": ("_md_linear", "_md_sweep", "_md_time", "_md_vortex",
                     "_md_extract", "_md_paper", "_md_liu",
                     "_md_export_npz"),
        }
        for grp, names in req.items():
            for n in names:
                if not hasattr(app, n) or not callable(getattr(app, n)):
                    missing.append("%s 缺 %s" % (grp, n))
        # 关键选项
        checks = (
            (app.sl_axis_var.get() != "", "切片方向"),
            (app.pr_qty_var.get() != "", "探针物理量"),
            (app.wl_var_var.get() != "", "壁面变量"),
            (app.fb_ref_var.get() != "", "α 参考相位"),
            (app.md_n_var.get() != "", "模型分支"),
        )
        for ok, name in checks:
            if not ok:
                missing.append(name)
    except Exception:
        missing.append(traceback.format_exc())
    finally:
        if app is not None:
            try:
                app.destroy()
            except Exception:
                pass
    txt = ("FEATURE CHECK\n" + ("OK：所有页签与关键功能齐全"
                                if not missing else
                                "缺失：\n" + "\n".join(missing)))
    try:
        print(txt)
    except Exception:
        pass
    base = (os.path.dirname(os.path.abspath(sys.executable))
            if getattr(sys, "frozen", False) else APP_DIR)
    try:
        with open(os.path.join(base, "SUITE_features.log"), "w",
                  encoding="utf-8", newline="\n") as fh:
            fh.write(txt + "\n")
    except Exception:
        pass
    return not missing


def slice_test(sol, mesh):
    """冻结版切片进程池自检：只读 2 个快照，60×60。"""
    app = None
    ok = False
    msg = ""
    base = (os.path.dirname(os.path.abspath(sys.executable))
            if getattr(sys, "frozen", False) else APP_DIR)
    trace = []
    trace_path = os.path.join(base, "SUITE_slice.log")

    def log(s):
        trace.append(str(s))
        try:
            with open(trace_path, "a", encoding="utf-8",
                      newline="\n") as fh:
                fh.write(str(s) + "\n")
        except Exception:
            pass
    try:
        open(trace_path, "w").close()
        from tkinter import messagebox as mb
        mb.showerror = lambda *a, **k: log("MSGBOX-E " + repr(a[:2]))
        mb.showwarning = lambda *a, **k: log("MSGBOX-W " + repr(a[:2]))
        mb.showinfo = lambda *a, **k: log("MSGBOX-I " + repr(a[:2]))
        log("start")
        app = App()
        app.withdraw()
        app.update()
        log("app")
        app.sol_var.set(sol)
        app.mesh_var.set(mesh)
        app.load_flow()
        app.update()
        log("meta")
        app.files = sorted(glob.glob(os.path.join(
            os.path.dirname(os.path.abspath(sol)), "*.pyfrs")))[:2]
        app.sl_nx_var.set("60")
        app.sl_ny_var.set("60")
        app.sl_pos_var.set("30")
        app.sl_h_var.set("1.0")
        app.sl_nproc_var.set("2")
        app._sl_focus()
        p = app._sl_params()
        log("params %r" % (p.get("files"),))
        good = app._sl_load_field(p, "p_pinf", "SLICE-TEST")
        log("loaded %d" % len(good))
        app._sl_data_done(good, p, "p_pinf")
        app.update()
        log("drawn")
        ok = len(good) >= 2 and good[0]["Z"].shape == (60, 60)
        msg = "SELFTEST-SLICE %s  snapshots=%d shape=%s" % (
            "OK" if ok else "FAIL", len(good),
            good[0]["Z"].shape if good else None)
        log(msg)
    except Exception:
        msg = "SELFTEST-SLICE FAIL\n" + traceback.format_exc(limit=5)
        log(msg)
    finally:
        if app is not None:
            try:
                app.destroy()
            except Exception:
                log("destroy: " + traceback.format_exc(limit=3))
    print(msg)
    # 冻结 onefile 的进程池管理线程偶尔不退出；日志已落盘，强制结束 CLI。
    try:
        sys.stdout.flush()
    except Exception:
        pass
    os._exit(0 if ok else 1)


def main():
    mp.freeze_support()
    _install_exchook()
    ap = argparse.ArgumentParser()
    ap.add_argument("--sol", default=None)
    ap.add_argument("--mesh", default=None)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--engine-test", action="store_true")
    ap.add_argument("--uitest", "--feature-test", action="store_true",
                    dest="uitest")
    ap.add_argument("--slice-test", action="store_true")
    a, _ = ap.parse_known_args()
    if a.selftest:
        sys.exit(0 if selftest() else 1)
    if a.uitest:
        sys.exit(0 if feature_check() else 1)
    if a.slice_test:
        if not a.sol or not a.mesh:
            print("--slice-test 需要 --sol 和 --mesh")
            sys.exit(2)
        sys.exit(0 if slice_test(a.sol, a.mesh) else 1)
    if a.engine_test:
        sys.exit(0 if engine_test() else 1)
    if a.smoke:
        if not a.sol or not a.mesh:
            print("--smoke 需要 --sol 和 --mesh")
            sys.exit(2)
        sys.exit(0 if smoke(a.sol, a.mesh) else 1)
    app = App(a.sol, a.mesh)
    app.mainloop()
    # 同上：关闭窗口后不等 ProcessPool 管理线程。
    try:
        sys.stdout.flush()
    except Exception:
        pass
    os._exit(0)


if __name__ == "__main__":
    main()


