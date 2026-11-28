# -*- coding: utf-8 -*-
"""
pyfr_slice_gui.py —— PyFR 原始解文件截面提取 / 流场分析界面

功能
  1. 读取 PyFR .pyfrs 解文件 + .pyfrm 网格（自动按 mesh-uuid 匹配）
  2. 在 X / Y / Z 平面切一层薄片，把 DG 解点上的值插值到规则二维网格
  3. 显示 p、p′、rho、u、v、w、|U|、T、Mach
  4. 导出 PNG / CSV / VTU（ParaView 可直接打开）
  5. 批量导出同目录下所有 .pyfrs 时间片

用法
  python pyfr_slice_gui.py [解文件.pyfrs] [网格.pyfrm]
  自检：python pyfr_slice_gui.py --selftest

依赖：numpy、h5py、scipy、matplotlib、tkinter
说明：解文件里只有 DG 系数/解点值，没有网格；必须同时提供 .pyfrm。
"""

import atexit
import configparser
import csv
import glob
import multiprocessing as mp
import os
import sys
import time
import traceback
import types
import warnings
from concurrent.futures import (FIRST_COMPLETED, ProcessPoolExecutor,
                                ThreadPoolExecutor, wait)
from concurrent.futures.process import BrokenProcessPool

import h5py
import numpy as np
from scipy.interpolate import LinearNDInterpolator
from scipy.ndimage import gaussian_filter
from scipy.spatial import Delaunay, cKDTree

import matplotlib
matplotlib.use("TkAgg")
matplotlib.rcParams.update({
    "font.sans-serif": ["Microsoft YaHei", "SimHei", "SimSun", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "font.size": 9,
})
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk

import tkinter as tk
from tkinter import ttk, filedialog, messagebox

# ---------------------------------------------------------------- 常量
SURF, INK1, INK2, MUTED, GRID, BASE = (
    "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7")
C4 = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#8f6bbd", "#d84a79"]

# 色图：连续单色系 + 双极（两级）配色
CMAP_OBJS = {name: matplotlib.colormaps[name] for name in
             ("viridis", "magma", "cividis", "Blues", "RdBu_r", "coolwarm",
              "twilight")}
CMAP_OBJS["蓝-白-橙（双极）"] = LinearSegmentedColormap.from_list(
    "bwo", ["#2a78d6", SURF, "#eb6834"], N=256)
CMAP_OBJS["蓝-橙（两级）"] = LinearSegmentedColormap.from_list(
    "bo", ["#2a78d6", "#eb6834"], N=256)
CMAPS = list(CMAP_OBJS)

R_AIR = 287.058          # J/(kg·K)
P_INF_DEFAULT = 101325.0
CHUNK = 20000            # 每次读入的单元数

# 本算例的腔体几何 [m]：x0,x1, y0,y1, z0,z1
# 换算例时改这里；"聚焦腔体"和"屏蔽腔外固体区"都用它。
CAV = (0.0, 0.08, -0.12, 0.0, 0.0, 0.06)
MARGIN = 0.010           # 聚焦时四周留白 [m]

AXIS_NAME = {0: "x", 1: "y", 2: "z"}
# 平面方向 -> (平面轴, 水平轴, 竖直轴)
AXIS_INFO = {0: (0, 1, 2), 1: (1, 0, 2), 2: (2, 0, 1)}

BASE_FIELDS = [
    ("p",        "p   [Pa]",           "Pa"),
    ("p_pinf",   "p′ = p − p∞   [Pa]", "Pa"),
    ("rho",      "rho   [kg/m³]",      "kg/m³"),
    ("u",        "u   [m/s]",          "m/s"),
    ("v",        "v   [m/s]",          "m/s"),
    ("w",        "w   [m/s]",          "m/s"),
    ("umag",     "|U|   [m/s]",        "m/s"),
    ("T",        "T   [K]",            "K"),
    ("Mach",     "Ma   [−]",           "−"),
    ("omega_x",  "ω_x   [1/s]",        "1/s"),
    ("omega_y",  "ω_y   [1/s]",        "1/s"),
    ("omega_z",  "ω_z   [1/s]",        "1/s"),
    ("omega_mag", "|ω|   [1/s]",       "1/s"),
    ("strain_mag", "|S|   [1/s]",      "1/s"),
    ("Q",        "Q   [1/s²]",         "1/s²"),
]
TKE_FIELDS = [
    ("tke",      "TKE   [m²/s²]",      "m²/s²"),
    ("u_mean",   "u_mean   [m/s]",     "m/s"),
    ("v_mean",   "v_mean   [m/s]",     "m/s"),
    ("w_mean",   "w_mean   [m/s]",     "m/s"),
    ("u_rms",    "u_rms   [m/s]",      "m/s"),
    ("v_rms",    "v_rms   [m/s]",      "m/s"),
    ("w_rms",    "w_rms   [m/s]",      "m/s"),
    ("p_mean",   "p_mean   [Pa]",      "Pa"),
    ("p_rms",    "p_rms   [Pa]",       "Pa"),
]
FIELDS = BASE_FIELDS + TKE_FIELDS
FIELD_LABEL = {k: lab for k, lab, _ in FIELDS}
FIELD_UNIT = {k: u for k, _, u in FIELDS}
FIELD_KEYS = [k for k, _, _ in FIELDS]
BASE_KEYS = [k for k, _, _ in BASE_FIELDS]
TKE_KEYS = [k for k, _, _ in TKE_FIELDS]
GRAD_KEYS = ["omega_x", "omega_y", "omega_z", "omega_mag",
             "strain_mag", "Q"]
LABEL_KEY = {lab: k for k, lab, _ in FIELDS}


# ---------------------------------------------------------------- 小工具
def app_dir():
    """程序所在目录：PyInstaller onefile 下 __file__ 在临时解压目录。"""
    if getattr(sys, "frozen", False):
        return os.path.dirname(os.path.abspath(sys.executable))
    return os.path.dirname(os.path.abspath(__file__))


def _fnum(s, default=None):
    try:
        v = float(str(s).strip())
        return v if np.isfinite(v) else default
    except Exception:
        return default


def _fmt_mm(v):
    return "%.2f" % v


def _parse_config(txt):
    gamma, p_inf = 1.4, P_INF_DEFAULT
    if not txt:
        return gamma, p_inf
    try:
        cp = configparser.ConfigParser(interpolation=None)
        cp.read_string(txt)
        gamma = float(cp.get("constants", "gamma", fallback=gamma))
        p_inf = float(cp.get("constants", "p_inf", fallback=p_inf))
    except Exception:
        pass
    return gamma, p_inf


def _parse_stats(txt):
    t, prefix, fields = None, "soln", None
    sec = None
    for raw in (txt or "").splitlines():
        s = raw.strip()
        if not s or s[0] in ";#":
            continue
        if s.startswith("[") and s.endswith("]"):
            sec = s[1:-1].strip().lower()
            continue
        if "=" not in s:
            continue
        k, v = s.split("=", 1)
        k, v = k.strip().lower(), v.strip()
        if sec == "data":
            if k == "prefix":
                prefix = v
            elif k == "fields":
                fields = [x.strip() for x in v.split(",") if x.strip()]
        elif sec == "solver-time-integrator" and k == "tcurr":
            try:
                t = float(v)
            except Exception:
                pass
    return t, prefix, fields


def _h5open(path):
    """只读打开 HDF5；关闭文件锁，避免和正在写的 PyFR 抢锁时卡死。"""
    try:
        return h5py.File(path, "r", locking=False)
    except TypeError:                 # 旧 h5py 没有 locking 参数
        return h5py.File(path, "r")


def _h5_uuid(path):
    try:
        with _h5open(path) as f:
            return f["mesh-uuid"][()].decode() if "mesh-uuid" in f else ""
    except Exception:
        return ""


def find_mesh_for(sol_path, explicit=None):
    """按 mesh-uuid 在解文件附近找 .pyfrm。"""
    if explicit and os.path.isfile(explicit):
        return explicit
    sol_path = os.path.abspath(sol_path)
    folder = os.path.dirname(sol_path)
    want = _h5_uuid(sol_path)
    cands = []

    def add(p):
        if p and os.path.isfile(p) and p not in cands:
            cands.append(p)

    for p in glob.glob(os.path.join(folder, "*.pyfrm")):
        add(p)
    p = folder
    for _ in range(4):
        p = os.path.dirname(p)
        for q in glob.glob(os.path.join(p, "*.pyfrm")):
            add(q)
    # hard-coded local mesh path removed for the open-source release

    if want:
        for c in cands:
            if _h5_uuid(c) == want:
                return c
    return cands[0] if cands else None


def _chunks(n, k):
    for a in range(0, n, k):
        yield a, min(a + k, n)


# ---------------------------------------------------------------- 形函数
def hex_shape(pts):
    """PyFR 六面体：节点顺序 (x 快, y 中, z 慢)，张量积三线性。"""
    xi, eta, ze = pts.T
    V = np.array([[-1, -1, -1], [1, -1, -1], [-1, 1, -1], [1, 1, -1],
                  [-1, -1, 1], [1, -1, 1], [-1, 1, 1], [1, 1, 1]], float)
    return 0.125 * (1 + xi[:, None] * V[:, 0]) * (1 + eta[:, None] * V[:, 1]) \
                 * (1 + ze[:, None] * V[:, 2])


def tet_shape(pts):
    """PyFR 四面体参考单元：(-1,-1,-1),(1,-1,-1),(-1,1,-1),(-1,-1,1)。"""
    xi, eta, ze = pts.T
    return np.column_stack([(-1 - xi - eta - ze) / 2, (1 + xi) / 2,
                            (1 + eta) / 2, (1 + ze) / 2])


def pyr_shape(pts):
    """PyFR 五面体参考单元：底面 (±1,±1,-1)，顶点 (0,0,1)。"""
    xi, eta, ze = pts.T
    t = (1 + ze) / 2
    s = 1 - t
    base = np.array([[-1, -1], [1, -1], [-1, 1], [1, 1]], float)
    N = np.empty((len(pts), 5))
    ok = s > 1e-12
    for i, (a, b) in enumerate(base):
        N[:, i] = np.where(ok, s * 0.25 * (1 + a * xi / s) * (1 + b * eta / s), 0.0)
    N[:, 4] = t
    return N


SHAPE = {"hex": hex_shape, "tet": tet_shape, "pyr": pyr_shape}
VTK_TYPE = {"hex": 12, "tet": 10, "pyr": 14}


def fluid_mask(x, y, z, cav=CAV):
    """腔体 + 上方主流的流体区；y<0 且在腔体外的是固体。"""
    x0, x1, y0, y1, z0, z1 = cav
    cav_region = ((x >= x0) & (x <= x1) & (y >= y0) & (y <= y1) &
                  (z >= z0) & (z <= z1))
    return (y >= y1) | cav_region


def plane_xyz(axis, pos, GU, GV):
    """把平面局部坐标 (GU,GV) 换成物理三维坐标。"""
    if axis == 0:      # X 平面：水平 y，竖直 z
        return np.full_like(GU, pos), GU, GV
    if axis == 1:      # Y 平面：水平 x，竖直 z
        return GU, np.full_like(GU, pos), GV
    return GU, GV, np.full_like(GU, pos)      # Z 平面


# ---------------------------------------------------------------- 网格
class PyFRMesh:
    def __init__(self, path):
        self.path = path
        self.unsupported = []
        with _h5open(path) as m:
            self.loc = np.asarray(m["nodes"]["location"]).astype(np.float64)
            self.conn = {}
            for et in m["eles"]:
                if et in SHAPE:
                    self.conn[et] = np.asarray(m["eles"][et]["nodes"], dtype=np.int64)
                else:
                    self.unsupported.append(et)
            self.uuid = m["mesh-uuid"][()].decode() if "mesh-uuid" in m else ""
        self.X = {et: self.loc[c] for et, c in self.conn.items()}
        self.xmin = {et: X.min(axis=1) for et, X in self.X.items()}
        self.xmax = {et: X.max(axis=1) for et, X in self.X.items()}
        self.neles = {et: len(c) for et, c in self.conn.items()}
        self.bounds = np.vstack([self.loc.min(axis=0), self.loc.max(axis=0)])

    def summary(self):
        parts = ", ".join("%s %d" % (et, n) for et, n in self.neles.items())
        un = ("（未支持: %s）" % ", ".join(self.unsupported)) if self.unsupported else ""
        b = self.bounds
        return ("%s\n%d 节点，%s%s\nx %.4f..%.4f  y %.4f..%.4f  z %.4f..%.4f m"
                % (os.path.basename(self.path), len(self.loc), parts, un,
                   b[0, 0], b[1, 0], b[0, 1], b[1, 1], b[0, 2], b[1, 2]))


class PyFRSolution:
    """一个 .pyfrs 的元数据；切片时按需读数据。"""

    def __init__(self, path, mesh=None):
        self.path = os.path.abspath(path)
        self.name = os.path.basename(path)
        with _h5open(self.path) as f:
            self.uuid = f["mesh-uuid"][()].decode() if "mesh-uuid" in f else ""
            cfg = f["config"][()].decode(errors="replace") if "config" in f else ""
            st = f["stats"][()].decode(errors="replace") if "stats" in f else ""
            self.t, self.prefix, self.fields = _parse_stats(st)
            self.gamma, self.p_inf = _parse_config(cfg)
            self.datasets, self.refpts, self.N = {}, {}, {}
            self.neles = {}
            for name in f[self.prefix]:
                if name.endswith("-parts") or "-" not in name:
                    continue
                et = name.rsplit("-", 1)[1]
                if et not in SHAPE:
                    continue
                ds = f[self.prefix + "/" + name]
                self.datasets[et] = name
                self.refpts[et] = np.asarray(ds.attrs["pts"], float)
                self.N[et] = SHAPE[et](self.refpts[et])
                self.neles[et] = ds.shape[0]
        if mesh is not None:
            for et, n in self.neles.items():
                if et in mesh.neles and mesh.neles[et] != n:
                    raise ValueError("网格与解的元素数不一致：%s 网格 %d，解 %d"
                                     % (et, mesh.neles[et], n))
        self.file_mtime = os.path.getmtime(self.path)
        self.mode, self.fidx = self._var_mode()

    def _var_mode(self):
        fl = self.fields
        if fl and all(k in fl for k in ("rho", "rhou", "rhov", "rhow", "E")):
            return "conservative", {k: fl.index(k) for k in
                                    ("rho", "rhou", "rhov", "rhow", "E")}
        if fl and all(k in fl for k in ("rho", "u", "v", "w", "p")):
            return "primitive", {k: fl.index(k) for k in
                                 ("rho", "u", "v", "w", "p")}
        return "conservative", {"rho": 0, "rhou": 1, "rhov": 2,
                                "rhow": 3, "E": 4}

    def summary(self):
        ts = "t = %.6f s" % self.t if self.t is not None else "t = ?"
        return ("%s\n%s   gamma=%.3f   p_inf=%.1f Pa\nfields=%s"
                % (self.name, ts, self.gamma, self.p_inf,
                   ",".join(self.fields or [])))

    def slice(self, mesh, axis, pos, h, bounds=None, grad=True):
        """取 |n·(x-x0)| <= h/2 的解点，返回 Slice。

        grad=True 时再从约 2.5h（至少 4 mm）厚的层取邻点，用局部线性
        最小二乘求速度梯度，给每个解点加上 ω、|ω|、|S|、Q。
        """
        u_ax = 1 if axis == 0 else 0
        v_ax = 2 if axis in (0, 1) else 1
        scalar_keys = [k for k in BASE_KEYS if k not in GRAD_KEYS]
        acc = {k: [] for k in scalar_keys}
        acc["x"], acc["y"], acc["z"] = [], [], []

        umin = bounds[0] if bounds and bounds[0] is not None else -np.inf
        umax = bounds[1] if bounds and bounds[1] is not None else np.inf
        vmin = bounds[2] if bounds and bounds[2] is not None else -np.inf
        vmax = bounds[3] if bounds and bounds[3] is not None else np.inf

        # 梯度用的更厚层，平面内再放宽一个边距，保证边界附近也有邻点
        h_grad = max(2.5 * h, 4e-3)
        gm = 2.0 * h_grad
        gumin = umin - gm if np.isfinite(umin) else -np.inf
        gumax = umax + gm if np.isfinite(umax) else np.inf
        gvmin = vmin - gm if np.isfinite(vmin) else -np.inf
        gvmax = vmax + gm if np.isfinite(vmax) else np.inf
        gacc = {k: [] for k in ("x", "y", "z", "u", "v", "w")}
        h_filt = h_grad if grad else h

        with _h5open(self.path) as f:
            for et, name in self.datasets.items():
                if et not in mesh.X:
                    continue
                X = mesh.X[et]
                proj = X[:, :, axis]
                sel = (proj.max(axis=1) >= pos - h_filt / 2) & \
                      (proj.min(axis=1) <= pos + h_filt / 2)
                idx = np.flatnonzero(sel)
                if len(idx) == 0:
                    continue
                ds = f[self.prefix + "/" + name]
                N = self.N[et]
                for a, b in _chunks(len(idx), CHUNK):
                    ii = idx[a:b]
                    con = ds[ii].astype(np.float64)          # (n, nvars, npts)
                    P = np.einsum("pi,eij->epj", N, mesh.X[et][ii])
                    rho = con[:, self.fidx["rho"]]
                    if self.mode == "conservative":
                        u = con[:, self.fidx["rhou"]] / rho
                        v = con[:, self.fidx["rhov"]] / rho
                        w = con[:, self.fidx["rhow"]] / rho
                        p = (self.gamma - 1.0) * (
                            con[:, self.fidx["E"]] -
                            0.5 * rho * (u * u + v * v + w * w))
                    else:
                        u = con[:, self.fidx["u"]]
                        v = con[:, self.fidx["v"]]
                        w = con[:, self.fidx["w"]]
                        p = con[:, self.fidx["p"]]

                    msk = np.abs(P[:, :, axis] - pos) <= h / 2
                    if np.isfinite(umin):
                        msk &= P[:, :, u_ax] >= umin
                    if np.isfinite(umax):
                        msk &= P[:, :, u_ax] <= umax
                    if np.isfinite(vmin):
                        msk &= P[:, :, v_ax] >= vmin
                    if np.isfinite(vmax):
                        msk &= P[:, :, v_ax] <= vmax
                    if msk.any():
                        acc["x"].append(P[:, :, 0][msk])
                        acc["y"].append(P[:, :, 1][msk])
                        acc["z"].append(P[:, :, 2][msk])
                        acc["rho"].append(rho[msk])
                        acc["p"].append(p[msk])
                        acc["u"].append(u[msk])
                        acc["v"].append(v[msk])
                        acc["w"].append(w[msk])
                        um = np.sqrt(u * u + v * v + w * w)
                        acc["umag"].append(um[msk])
                        acc["T"].append((p / (rho * R_AIR))[msk])
                        acc["Mach"].append(
                            (um / np.sqrt(self.gamma * p / rho))[msk])
                        acc["p_pinf"].append((p - self.p_inf)[msk])

                    if grad:
                        gm_ = np.abs(P[:, :, axis] - pos) <= h_grad / 2
                        if np.isfinite(gumin):
                            gm_ &= P[:, :, u_ax] >= gumin
                        if np.isfinite(gumax):
                            gm_ &= P[:, :, u_ax] <= gumax
                        if np.isfinite(gvmin):
                            gm_ &= P[:, :, v_ax] >= gvmin
                        if np.isfinite(gvmax):
                            gm_ &= P[:, :, v_ax] <= gvmax
                        if gm_.any():
                            gacc["x"].append(P[:, :, 0][gm_])
                            gacc["y"].append(P[:, :, 1][gm_])
                            gacc["z"].append(P[:, :, 2][gm_])
                            gacc["u"].append(u[gm_])
                            gacc["v"].append(v[gm_])
                            gacc["w"].append(w[gm_])

        if not acc["x"]:
            raise ValueError("该截面上没有解点：检查平面位置和厚度。")
        data = {k: np.concatenate(v) for k, v in acc.items()}
        u2 = data["y"] if axis == 0 else data["x"]
        v2 = data["z"] if axis in (0, 1) else data["y"]
        fields = {k: data[k] for k in scalar_keys}
        if grad and gacc["x"]:
            gx = np.concatenate(gacc["x"])
            gy = np.concatenate(gacc["y"])
            gz = np.concatenate(gacc["z"])
            gu = np.concatenate(gacc["u"])
            gv = np.concatenate(gacc["v"])
            gw = np.concatenate(gacc["w"])
            xyz = np.column_stack([data["x"], data["y"], data["z"]])
            fields.update(self._grad_fields(xyz, gx, gy, gz, gu, gv, gw,
                                            h_grad))
        return Slice(axis, pos, h, u2, v2,
                     data["x"], data["y"], data["z"], fields, self)

    @staticmethod
    def _grad_fields(xyz, gx, gy, gz, gu, gv, gw, h_grad):
        """在显示解点上做局部加权线性拟合，返回速度梯度导出的场。"""
        n = len(xyz)
        out = {k: np.full(n, np.nan) for k in GRAD_KEYS}
        if len(gx) < 8:
            return out
        tree = cKDTree(np.column_stack([gx, gy, gz]))
        knn = int(min(12, len(gx)))
        sigma = max(0.5 * h_grad, 1e-3)

        def _fit(ab):
            a, b = ab
            q = xyz[a:b]
            d, idx = tree.query(q, k=knn, workers=1)
            if knn == 1:
                d = d[:, None]
                idx = idx[:, None]
            dx = gx[idx] - q[:, None, 0]
            dy = gy[idx] - q[:, None, 1]
            dz = gz[idx] - q[:, None, 2]
            A = np.stack([np.ones_like(dx), dx, dy, dz], axis=-1)
            w = np.exp(-0.5 * (d / sigma) ** 2)
            Aw = A * w[:, :, None]
            M = np.einsum("nki,nkj->nij", Aw, A)
            lam = 1e-9 * max(float(np.abs(M).max()), 1e-30)
            M[:, 1, 1] += lam
            M[:, 2, 2] += lam
            M[:, 3, 3] += lam
            B = np.stack([gu[idx], gv[idx], gw[idx]], axis=-1)
            rhs = np.einsum("nki,nkv->niv", Aw, B)
            try:
                coef = np.linalg.solve(M, rhs)          # (m,4,3)
            except np.linalg.LinAlgError:
                return None
            G = np.transpose(coef[:, 1:4, :], (0, 2, 1))  # (m,3,3)
            du, dv, dw = G[:, 0, :], G[:, 1, :], G[:, 2, :]
            ox = dw[:, 1] - dv[:, 2]
            oy = du[:, 2] - dw[:, 0]
            oz = dv[:, 0] - du[:, 1]
            sxx, syy, szz = du[:, 0], dv[:, 1], dw[:, 2]
            sxy = 0.5 * (du[:, 1] + dv[:, 0])
            sxz = 0.5 * (du[:, 2] + dw[:, 0])
            syz = 0.5 * (dv[:, 2] + dw[:, 1])
            s2 = sxx**2 + syy**2 + szz**2 + 2.0 * (sxy**2 + sxz**2 + syz**2)
            o2 = 0.5 * ((du[:, 1] - dv[:, 0])**2 +
                        (du[:, 2] - dw[:, 0])**2 +
                        (dv[:, 2] - dw[:, 1])**2)
            return (a, b, ox, oy, oz, np.sqrt(ox * ox + oy * oy + oz * oz),
                    np.sqrt(np.maximum(s2, 0.0)), 0.5 * (o2 - s2))

        for r in par_map(_fit, list(_chunks(n, 50000))):
            if r is None:
                continue
            a, b, ox, oy, oz, omag, smag, qq = r
            out["omega_x"][a:b] = ox
            out["omega_y"][a:b] = oy
            out["omega_z"][a:b] = oz
            out["omega_mag"][a:b] = omag
            out["strain_mag"][a:b] = smag
            out["Q"][a:b] = qq
        return out


# ---------------------------------------------------------------- 切片数据
class Slice:
    def __init__(self, axis, pos, h, u, v, x, y, z, fields, sol):
        self.axis, self.pos, self.h = axis, pos, h
        self.u, self.v = u, v
        self.x, self.y, self.z = x, y, z
        self.fields = fields
        self.sol = sol
        self.npts = len(u)

    def grid(self, nx, ny, bounds, method="linear", mask_cavity=True):
        u, v = self.u, self.v
        if len(u) < 10:
            raise ValueError("截面上解点太少（%d），请增大厚度。" % len(u))
        umin = bounds[0] if bounds and bounds[0] is not None else float(u.min())
        umax = bounds[1] if bounds and bounds[1] is not None else float(u.max())
        vmin = bounds[2] if bounds and bounds[2] is not None else float(v.min())
        vmax = bounds[3] if bounds and bounds[3] is not None else float(v.max())
        if umax <= umin or vmax <= vmin:
            raise ValueError("平面范围不合法：请检查四个范围输入。")
        m = (u >= umin) & (u <= umax) & (v >= vmin) & (v <= vmax)
        if m.sum() < 10:
            raise ValueError("所选范围内解点太少（%d），请扩大范围或增大厚度。"
                             % int(m.sum()))

        gu = np.linspace(umin, umax, int(nx))
        gv = np.linspace(vmin, vmax, int(ny))
        GU, GV = np.meshgrid(gu, gv)
        pts = np.column_stack([u[m], v[m]])
        X3, Y3, Z3 = plane_xyz(self.axis, self.pos, GU, GV)
        fluid = fluid_mask(X3, Y3, Z3) if mask_cavity else None

        keys = list(self.fields)
        if method == "idw":
            # 3D 反距离加权：用 (x,y,z) 邻点，避免把不同 z 层的解点投到同一平面
            pts3 = np.column_stack([self.x[m], self.y[m], self.z[m]])
            if len(pts3) < 4:
                raise ValueError("解点太少，无法做 3D 插值。")
            tree3 = cKDTree(pts3)
            knn = int(min(8, len(pts3)))
            q = np.column_stack([X3.ravel(), Y3.ravel(), Z3.ravel()])
            d3, i3 = tree3.query(q, k=knn, workers=n_threads())
            if knn == 1:
                d3 = d3[:, None]
                i3 = i3[:, None]
            eps = 0.15e-3
            w = 1.0 / (d3 * d3 + eps * eps)
            w /= w.sum(axis=1, keepdims=True)

            def _idw(k):
                return (w * self.fields[k][m][i3]).sum(
                    axis=1).reshape(GU.shape)

            Z = dict(zip(keys, par_map(_idw, keys)))
            tri = None
            tri_pts = pts              # VTU 的 Delaunay 推迟到导出时
        elif method == "nearest":
            tree2 = cKDTree(pts)
            q2 = np.column_stack([GU.ravel(), GV.ravel()])

            def _near(k):
                _, idx = tree2.query(q2, workers=1)
                return self.fields[k][m][idx].reshape(GU.shape)

            Z = dict(zip(keys, par_map(_near, keys)))
            tri = None
            tri_pts = None
        else:
            # 注意：qhull 的 find_simplex 不是线程安全的（并发会崩溃），
            # 线性插值只能串行；KD 树补齐仍可多线程。
            tri = Delaunay(pts)
            tree = cKDTree(pts)      # 远场空白补齐用；构建一次即可
            Z = {}
            for k in keys:
                val = self.fields[k][m]
                zi = LinearNDInterpolator(tri, val)(GU, GV)
                # 粗网格远场可能没有解点落在薄层里：流体区空白处用最近解点补齐
                nan = ~np.isfinite(zi)
                if fluid is not None:
                    nan &= fluid
                if nan.any():
                    _, idx = tree.query(np.column_stack([GU[nan], GV[nan]]),
                                        workers=1)
                    zi[nan] = val[idx]
                Z[k] = zi
            tri_pts = None

        if fluid is not None:
            for k in Z:
                Z[k] = np.where(fluid, Z[k], np.nan)

        # VTU 用原始解点 + Delaunay 三角面（比规则网格保留更多细节）
        raw_xyz = np.column_stack([self.x[m], self.y[m], self.z[m]])
        raw_xyz[:, self.axis] = self.pos
        raw_fields = {k: val[m] for k, val in self.fields.items()}
        tris = None
        if tri is not None:
            tris = tri.simplices
            if mask_cavity:
                cent = raw_xyz[tris].mean(axis=1)
                keep = fluid_mask(cent[:, 0], cent[:, 1], cent[:, 2])
                tris = tris[keep]
        return GriddedSlice(self.axis, self.pos, self.h, gu, gv, GU, GV,
                            X3, Y3, Z3, Z, raw_xyz, raw_fields, tris,
                            len(pts), mask_cavity, tri_pts=tri_pts)


class GriddedSlice:
    def __init__(self, axis, pos, h, gu, gv, GU, GV, X3, Y3, Z3, Z,
                 raw_xyz, raw_fields, tris, npts, masked, tri_pts=None):
        self.axis, self.pos, self.h = axis, pos, h
        self.gu, self.gv = gu, gv
        self.GU, self.GV = GU, GV
        self.X3, self.Y3, self.Z3 = X3, Y3, Z3
        self.Z = Z
        self.raw_xyz, self.raw_fields = raw_xyz, raw_fields
        self._tris = tris
        self._tri_pts = tri_pts          # 延迟三角化（只有导出 VTU 才需要）
        self.npts, self.masked = npts, masked
        self._smooth_key = None
        self._smooth_Z = None

    @property
    def tris(self):
        """VTU 用的三角面；IDW 路径推迟到真正导出时才做 Delaunay。"""
        if self._tris is None and self._tri_pts is not None:
            pts, self._tri_pts = self._tri_pts, None
            try:
                t = Delaunay(pts).simplices
                if self.masked and len(self.raw_xyz):
                    cent = self.raw_xyz[t].mean(axis=1)
                    keep = fluid_mask(cent[:, 0], cent[:, 1], cent[:, 2])
                    t = t[keep]
                self._tris = t
            except Exception:
                self._tris = None
        return self._tris

    def smooth(self, sigma_mm):
        """对已插值的二维场做高斯低通（单位 mm，0 = 不平滑）。

        归一化卷积：只让有效（非 NaN）网格点参与，固体掩膜边界不会被抹开。
        """
        sm = float(sigma_mm)
        if sm <= 0:
            return self.Z
        if self._smooth_key == sm and self._smooth_Z is not None:
            return self._smooth_Z
        sx = sm * 1e-3 / (self.gu[1] - self.gu[0])
        sy = sm * 1e-3 / (self.gv[1] - self.gv[0])

        def _one(k):
            A = self.Z[k]
            nan = ~np.isfinite(A)
            if nan.any():
                W = gaussian_filter((~nan).astype(float), (sy, sx), mode="nearest")
                Af = gaussian_filter(np.where(nan, 0.0, A), (sy, sx), mode="nearest")
                with np.errstate(invalid="ignore", divide="ignore"):
                    out = np.where(W > 1e-8, Af / W, np.nan)
                # 恢复原掩膜：否则固体点会被邻近流体值填上。
                return np.where(nan, np.nan, out)
            return gaussian_filter(A, (sy, sx), mode="nearest")

        keys = list(self.Z)
        out = dict(zip(keys, par_map(_one, keys)))
        self._smooth_key = sm
        self._smooth_Z = out
        return out


def smooth_2d(Z, gu, gv, sigma_mm):
    """单帧二维高斯低通（归一化卷积，保留 NaN 掩膜）。"""
    sm = float(sigma_mm)
    if sm <= 0:
        return Z
    sx = sm * 1e-3 / (gu[1] - gu[0])
    sy = sm * 1e-3 / (gv[1] - gv[0])
    nan = ~np.isfinite(Z)
    if nan.any():
        W = gaussian_filter((~nan).astype(float), (sy, sx), mode="nearest")
        Af = gaussian_filter(np.where(nan, 0.0, Z), (sy, sx), mode="nearest")
        with np.errstate(invalid="ignore", divide="ignore"):
            out = np.where(W > 1e-8, Af / W, np.nan)
        return np.where(nan, np.nan, out)
    return gaussian_filter(Z, (sy, sx), mode="nearest")


# ---------------------------------------------------------------- Howe 声功率
def howe_terms(pa_hat, u_hat, v_hat, U0, V0, rho0, f0, dx, dy):
    """Howe 涡声类比：声–流能量交换的四项（x–y 平面，涡量沿 z）。

    输入都是二维数组 (ny,nx)，行 = y（竖向），列 = x（水平）：
      pa_hat   f0 的声压复幅值 [Pa]（峰值）
      u_hat/v_hat  f0 的流向/竖向速度复幅值 [m/s]
      U0/V0    时均速度 [m/s]
    返回 dict：P11/P12/P21/P22/P1/P2/PH [W/m³]（正 = 源，负 = 汇），
    以及 ua/va（声质点速度复幅值）、om0（时均涡量）、om（涡量脉动复幅值）。

    公式（⟨ab⟩ = ½Re(â b̂*)）：
      u_a = i∇p_a/(ωρ0)（自动含 90° 相位）
      P11 = ½ρ0Ω0 Re(v̂′ ûa*)      P12 = ½ρ0V0 Re(ω̂′ ûa*)
      P21 = −½ρ0Ω0 Re(û′ v̂a*)     P22 = −½ρ0U0 Re(ω̂′ v̂a*)
    """
    om = 2.0 * np.pi * float(f0)
    dpdy, dpdx = np.gradient(pa_hat, dy, dx, edge_order=2)
    ua = 1j * dpdx / (om * rho0)
    va = 1j * dpdy / (om * rho0)
    dvdx = np.gradient(v_hat, dx, axis=1, edge_order=2)
    dudy = np.gradient(u_hat, dy, axis=0, edge_order=2)
    what = dvdx - dudy
    dv0dx = np.gradient(V0, dx, axis=1, edge_order=2)
    du0dy = np.gradient(U0, dy, axis=0, edge_order=2)
    om0 = dv0dx - du0dy
    P11 = 0.5 * rho0 * om0 * np.real(v_hat * np.conj(ua))
    P12 = 0.5 * rho0 * V0 * np.real(what * np.conj(ua))
    P21 = -0.5 * rho0 * om0 * np.real(u_hat * np.conj(va))
    P22 = -0.5 * rho0 * U0 * np.real(what * np.conj(va))
    return dict(P11=P11, P12=P12, P21=P21, P22=P22,
                P1=P11 + P12, P2=P21 + P22,
                PH=P11 + P12 + P21 + P22,
                ua=ua, va=va, om0=om0, om=what)


def howe_integrals(vals, dA):
    """正/负/绝对/净值积分 [W] 与抵消比 R = ∫|P| / |∫P|。

    R 越大说明局部源汇抵消越强；净值为 0 时返回 inf。
    """
    v = np.asarray(vals, float)
    pos = float(np.sum(v[v > 0]) * dA)
    neg = float(np.sum(v[v < 0]) * dA)
    ab = float(np.sum(np.abs(v)) * dA)
    net = pos + neg
    R = (ab / abs(net)) if abs(net) > 1e-12 * max(ab, 1e-300) \
        else float("inf")
    return dict(pos=pos, neg=neg, abs=ab, net=net, R=R)


# ---------------------------------------------------------------- 并行
# 两级并行：
#   1) 多文件（TKE / 模态 / 瞬时序列 / 批量导出）：每个 .pyfrs 一个进程池任务；
#      进程数按 CPU 核数 + 可用内存自动确定，可在界面上覆盖。
#   2) 单快照内部：cKDTree 查询、逐场插值、平滑、涡量梯度分块拟合用线程并行
#      （scipy 的树查询/插值/滤波会释放 GIL，所以线程有效）。
# Windows 用 spawn；打包 onefile exe 时子进程会复用同一个解压目录。
_CPU = max(1, int(os.cpu_count() or 1))
MAX_PROC = 16            # 进程数上限（超过这个数收益很小，内存占用却线性增长）
WORKER_GB = 0.55         # 每个 worker 的估计内存（解释器 + 网格 + 任务数据）
THREADS = min(_CPU, 8)


def n_threads():
    return max(1, int(THREADS))


def set_threads(n):
    global THREADS
    THREADS = max(1, int(n))


def par_map(fn, items):
    """按线程数并行 map（保持顺序）；任务很少时退化为串行。"""
    items = list(items)
    if not items:
        return []
    n = min(n_threads(), len(items))
    if n <= 1:
        return [fn(x) for x in items]
    with ThreadPoolExecutor(n) as ex:
        return list(ex.map(fn, items))


def memory_gb():
    """返回 (总内存, 可用内存) GB；取不到时返回 (0, 0)。"""
    try:
        if os.name == "nt":
            import ctypes
            from ctypes import wintypes

            class MS(ctypes.Structure):
                _fields_ = [("dwLength", wintypes.DWORD),
                            ("dwMemoryLoad", wintypes.DWORD),
                            ("ullTotalPhys", ctypes.c_ulonglong),
                            ("ullAvailPhys", ctypes.c_ulonglong),
                            ("ullTotalPageFile", ctypes.c_ulonglong),
                            ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong),
                            ("ullAvailVirtual", ctypes.c_ulonglong),
                            ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
            m = MS()
            m.dwLength = ctypes.sizeof(MS)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)):
                return m.ullTotalPhys / 2**30, m.ullAvailPhys / 2**30
        else:
            pages = os.sysconf("SC_PHYS_PAGES")
            size = os.sysconf("SC_PAGE_SIZE")
            return pages * size / 2**30, pages * size / 2**30
    except Exception:
        pass
    return 0.0, 0.0


def auto_workers(n_tasks, per_worker_gb=WORKER_GB):
    """按核数、任务数和可用内存自动定进程数（至少 1）。"""
    n_tasks = max(1, int(n_tasks))
    n = min(_CPU, n_tasks, MAX_PROC)
    total, avail = memory_gb()
    if total > 0:
        budget = min(0.6 * total, max(0.0, avail - 1.0))
        nm = int(budget / max(0.1, per_worker_gb))
        n = max(1, min(n, nm))
    return max(1, int(n))


def worker_threads(nproc):
    """每个进程内部开几条线程，避免 进程×线程 明显超过核数。"""
    return max(1, min(min(_CPU, 8), _CPU // max(1, int(nproc))))


_WMESH = None


def _worker_init(mesh_path, threads):
    """进程池 worker：设定线程数，并载入网格（每个 worker 只载一次）。"""
    global _WMESH
    set_threads(threads)
    _WMESH = PyFRMesh(mesh_path)


def _worker_mesh():
    if _WMESH is None:
        raise RuntimeError("并行 worker 未初始化网格")
    return _WMESH


def _slice_job(job, mesh=None):
    """一个 .pyfrs 的 切面 + 插值 任务；进程池与串行回退共用同一实现。

    what = "field"  返回某变量的 ny×nx 场（模态/瞬时序列）；
         = "tke"    返回 u/v/w/p 场（TKE 时间平均）；
         = "batch"  在 worker 内直接写 CSV/VTU，可选返回画 PNG 用的场。
    """
    try:
        mesh = mesh if mesh is not None else _worker_mesh()
        sol = PyFRSolution(job["path"], mesh)
        sl = sol.slice(mesh, job["axis"], job["pos"], job["h"],
                       job["bounds"], grad=job["grad"])
        gs = sl.grid(job["nx"], job["ny"], job["bounds"],
                     job["method"], job["mask"])
        t = float(sol.t) if sol.t is not None else float("nan")
        what = job["what"]
        if what == "field":
            return {"ok": True, "t": t, "npts": gs.npts,
                    "gu": gs.gu, "gv": gs.gv,
                    "Z": np.asarray(gs.Z[job["var"]], dtype=np.float32)}
        if what == "tke":
            return {"ok": True, "t": t, "npts": gs.npts,
                    "gu": gs.gu, "gv": gs.gv,
                    "Z": {k: np.asarray(gs.Z[k], float)
                          for k in ("u", "v", "w", "p")}}
        if what == "howe":
            # Howe 声功率只需要面内的两个速度分量 + 压力；float32 省内存
            return {"ok": True, "t": t, "npts": gs.npts,
                    "gu": gs.gu, "gv": gs.gv,
                    "Z": {k: np.asarray(gs.Z[k], np.float32)
                          for k in ("u", "v", "p")}}
        if what == "batch":
            base = os.path.splitext(sol.name)[0]
            tag = "%s%+.1fmm" % (AXIS_NAME[job["axis"]], job["pos"] * 1e3)
            stem = os.path.join(job["out"], "%s_%s" % (base, tag))
            nrow = 0
            if job["csv"]:
                nrow = _write_csv_file(stem + ".csv", gs, sol, job["sigma"])
            if job["vtu"]:
                write_vtu(stem + ".vtu", gs.raw_xyz, gs.raw_fields, gs.tris)
            png = None
            if job["png"]:
                png = np.asarray(gs.Z.get(job["var"],
                                          np.full(gs.GU.shape, np.nan)),
                                 dtype=np.float32)
            return {"ok": True, "t": t, "npts": gs.npts, "stem": stem,
                    "gu": gs.gu, "gv": gs.gv, "csv_rows": nrow,
                    "name": sol.name, "png": png}
        raise ValueError("未知任务类型 %r" % what)
    except Exception:
        return {"ok": False, "path": job.get("path"),
                "error": traceback.format_exc(limit=4)}


_POOL = None
_POOL_KEY = None


def shutdown_pool():
    global _POOL, _POOL_KEY
    p, _POOL, _POOL_KEY = _POOL, None, None
    if p is not None:
        try:
            p.shutdown(wait=False, cancel_futures=True)
        except Exception:
            pass


atexit.register(shutdown_pool)


def get_pool(mesh_path, nproc, threads):
    """复用进程池；网格路径 / 进程数 / 线程数变了就重建。"""
    global _POOL, _POOL_KEY
    key = (os.path.abspath(mesh_path), int(nproc), int(threads))
    if _POOL is not None and _POOL_KEY == key:
        return _POOL
    shutdown_pool()
    ctx = mp.get_context("spawn")
    _POOL = ProcessPoolExecutor(max_workers=int(nproc), mp_context=ctx,
                                initializer=_worker_init,
                                initargs=(key[0], int(threads)))
    _POOL_KEY = key
    return _POOL


def make_grid_meta(axis, pos, h, gu, gv, Z=None, masked=True):
    """只带网格坐标的轻量 GriddedSlice（并行任务不返回原始解点）。"""
    GU, GV = np.meshgrid(gu, gv)
    X3, Y3, Z3 = plane_xyz(axis, pos, GU, GV)
    return GriddedSlice(axis, pos, h, gu, gv, GU, GV, X3, Y3, Z3,
                        dict(Z or {}), np.empty((0, 3)), {}, None,
                        int(GU.size), masked)


# ---------------------------------------------------------------- 模态分解
def _pod(X, nmodes):
    """POD（快照法）：X = (空间, 时间)，已去均值。"""
    C = X.T @ X
    w, V = np.linalg.eigh(C)
    order = np.argsort(w)[::-1]
    w = np.clip(w[order], 0.0, None)
    V = V[:, order]
    total = float(w.sum())
    nm = int(min(max(1, nmodes), len(w)))
    Phi = X @ V[:, :nm]
    norms = np.linalg.norm(Phi, axis=0)
    norms[norms < 1e-300] = 1.0
    Phi /= norms
    coeff = Phi.T @ X
    energy = (w[:nm] / total) if total > 0 else np.zeros(nm)
    return Phi, w[:nm], energy, coeff


def _dmd(X, dt, rank):
    """标准 exact DMD：X1 -> X2，SVD 截断。"""
    N = X.shape[1]
    if N < 3:
        raise ValueError("DMD 至少需要 3 个快照。")
    X1, X2 = X[:, :-1], X[:, 1:]
    U, S, Vh = np.linalg.svd(X1, full_matrices=False)
    r = int(min(max(1, rank), len(S)))
    Sr = S[:r].copy()
    Sr[Sr < 1e-300] = 1e-300
    Ur = U[:, :r]
    Vr = Vh[:r, :].conj().T
    Atil = (Ur.conj().T @ X2 @ Vr) / Sr[None, :]
    w, W = np.linalg.eig(Atil)
    Phi = (X2 @ Vr / Sr[None, :]) @ W
    b, *_ = np.linalg.lstsq(Phi, X[:, 0], rcond=None)
    order = np.argsort(np.abs(b))[::-1]
    w, Phi, b = w[order], Phi[:, order], b[order]
    freq = np.angle(w) / (2.0 * np.pi * dt)
    growth = np.log(np.maximum(np.abs(w), 1e-300)) / dt
    return Phi, w, freq, growth, b


def _spod_blocks(N, nfft, overlap):
    nfft = int(min(max(2, nfft), N))
    step = max(1, int(round(nfft * (1.0 - overlap / 100.0))))
    starts = np.arange(0, N - nfft + 1, step)
    if len(starts) < 1:
        raise ValueError("SPOD 块长/重叠不合法。")
    return nfft, step, starts


def spod_max_nfft(N, overlap, nblk_want, cap=256):
    """当前 N/重叠下，能得到至少 nblk_want 个块的最大块长（点）。"""
    for nfft in range(int(min(cap, N)), 3, -1):
        try:
            if len(_spod_blocks(N, nfft, overlap)[2]) >= nblk_want:
                return nfft
        except Exception:
            continue
    return None


def _spod_spectrum(X, dt, nfft, overlap, nmodes, progress=None):
    """SPOD 谱：分块 FFT + CSD；返回 freqs, eig(nf,nm), starts, win。"""
    N = X.shape[1]
    nfft, step, starts = _spod_blocks(N, nfft, overlap)
    nblk = len(starts)
    if nblk < 2:
        raise ValueError("SPOD 只有 1 个块，无法平均；请减小块长或增加快照。")
    win = np.hanning(nfft)
    freqs = np.fft.rfftfreq(nfft, dt)
    nf = len(freqs)
    nm = int(min(max(1, nmodes), nblk))
    C_all = np.zeros((nf, nblk, nblk), dtype=complex)
    m = X.shape[0]
    chunk = 2000
    for a in range(0, m, chunk):
        b = min(a + chunk, m)
        Xhs = []
        for s in starts:
            seg = X[a:b, s:s + nfft].astype(float)
            seg = seg - seg.mean(axis=1, keepdims=True)
            Xhs.append(np.fft.rfft(seg * win[None, :], axis=1))
        for k in range(nf):
            Vk = np.column_stack([xh[:, k] for xh in Xhs])
            C_all[k] += Vk.conj().T @ Vk
        if progress is not None:
            progress(b, m)
    C_all /= nblk
    eig = np.zeros((nf, nm))
    for k in range(nf):
        w = np.sort(np.real(np.linalg.eigvalsh(C_all[k])))[::-1]
        eig[k, :nm] = np.clip(w[:nm], 0.0, None)
    return freqs, eig, starts, win, nfft, step


def _spod_block_q(X, starts, win, nfft, k):
    """给定频率序号 k，返回各块的 FFT 系数 Q（m 个点 × nblk 块）。"""
    m = X.shape[0]
    nblk = len(starts)
    Q = np.empty((m, nblk), dtype=complex)
    for j, s in enumerate(starts):
        seg = X[:, s:s + nfft].astype(float)
        seg = seg - seg.mean(axis=1, keepdims=True)
        for a in range(0, m, 20000):
            b = min(a + 20000, m)
            Xh = np.fft.rfft(seg[a:b] * win[None, :], axis=1)
            Q[a:b, j] = Xh[:, k]
    return Q


def _spod_mode(X, starts, win, nfft, k, nmodes):
    """给定频率序号 k，重算该频率的 SPOD 模态（节省内存）。

    返回 (Phi, w, V)：Phi 各列按 sqrt(λ) 归一，V 是 CSD 的特征向量
    （块系数矩阵 Q = Phi·diag(sqrt(λ))·Vᴴ，时域重构要用到 V）。
    """
    Q = _spod_block_q(X, starts, win, nfft, k)
    nblk = Q.shape[1]
    C = (Q.conj().T @ Q) / nblk
    w, V = np.linalg.eigh(C)
    order = np.argsort(w)[::-1]
    w = np.clip(np.real(w[order]), 0.0, None)
    V = V[:, order]
    nm = int(min(max(1, nmodes), len(w)))
    Phi = Q @ V[:, :nm]
    sc = np.sqrt(np.maximum(w[:nm], 1e-300))
    Phi = Phi / sc[None, :]
    return Phi, w[:nm], V[:, :nm]


def spod_lambda_convergence(X, starts, win, nfft, k, nmodes, max_points=200):
    """指定频率 bin k 的 λ 收敛：前 n 个块的累计 CSD 特征值。

    C_n = (1/n) Σ_{j≤n} q_j q_jᴴ，返回 λ_i(n)（降序）、trace(C_n) 和
    用到的块数 n。块数超过 max_points 时按对数/等距抽样输出，末点保留。
    """
    Q = _spod_block_q(X, starts, win, nfft, k)
    nblk = Q.shape[1]
    nm = int(min(max(1, nmodes), nblk))
    if nblk <= max_points:
        ns = np.arange(1, nblk + 1)
    else:
        ns = np.unique(np.r_[np.linspace(1, nblk, max_points).round()
                             .astype(int), nblk])
    lam = np.full((len(ns), nm), np.nan)
    tr = np.full(len(ns), np.nan)
    for i, n in enumerate(ns):
        Qn = Q[:, :n]
        C = (Qn.conj().T @ Qn) / float(n)
        w = np.clip(np.linalg.eigvalsh(C)[::-1], 0.0, None)
        r = min(nm, len(w))
        lam[i, :r] = w[:r]
        tr[i] = float(np.sum(w))
    return {"n_blocks": ns, "lambda": lam, "trace": tr,
            "nblk": nblk, "nm": nm, "k": int(k)}


def spod_lambda_at(X, starts, win, nfft, k, nranks=10):
    """指定频率 bin k、全部块平均 CSD 的前 nranks 阶 λ（降序）。"""
    Q = _spod_block_q(X, starts, win, nfft, k)
    nblk = Q.shape[1]
    C = (Q.conj().T @ Q) / float(nblk)
    w = np.clip(np.linalg.eigvalsh(C)[::-1], 0.0, None)
    r = int(min(max(1, nranks), len(w)))
    return {"lambda": w[:r], "trace": float(np.sum(w)),
            "nblk": nblk, "k": int(k), "nranks": r}


class ModalResult:
    """POD / SPOD / DMD 的结果；模态形状在 valid 网格点上。"""

    def __init__(self, method, var, gs, valid, X, times, params=None,
                 progress=None):
        self.method = method
        self.var = var
        self.gs = gs
        self.valid = valid
        self.X = np.asarray(X, float)
        self.times = np.asarray(times, float)
        self.params = dict(params or {})
        dt = np.diff(self.times)
        self.dt = float(np.median(dt)) if len(dt) else 1.0
        self.dt_jitter = (float(np.max(np.abs(dt - self.dt)) / self.dt)
                          if len(dt) and self.dt > 0 else 0.0)
        self.demean = bool(self.params.get("demean", True))
        self.mean = self.X.mean(axis=1)
        self.Xc = self.X - self.mean[:, None] if self.demean else self.X
        self.nmodes = int(self.params.get("nmodes", 10))
        self._cache = {}
        self.mode_index = 0
        self.freq_index = 0
        self.rank_index = 0
        if method == "POD":
            self._init_pod()
        elif method == "DMD":
            self._init_dmd()
        elif method == "SPOD":
            self._init_spod(progress)
        else:
            raise ValueError("未知模态分解方法：%s" % method)

    def _init_pod(self):
        Phi, w, energy, coeff = _pod(self.Xc, self.nmodes)
        self.modes = Phi
        self.eig = w
        self.energy = energy
        self.coeff = coeff
        self.nm = Phi.shape[1]
        self.mode_index = 0

    def _init_dmd(self):
        n = self.Xc.shape[1]
        rank = int(min(self.nmodes, max(1, n - 1)))
        Phi, w, freq, growth, b = _dmd(self.Xc, self.dt, rank)
        scale = np.maximum(np.max(np.abs(Phi), axis=0), 1e-300)
        self.modes = Phi / scale[None, :]
        self.eig = w
        self.freq = freq
        self.growth = growth
        self.amp = b * scale
        self.nm = Phi.shape[1]
        self.mode_index = 0

    def _init_spod(self, progress):
        n = self.Xc.shape[1]
        nfft = int(self.params.get("nfft", 0) or 0)
        if nfft <= 0:
            nfft = int(min(256, max(4, n // 2)))
        overlap = float(self.params.get("overlap", 50.0))
        nmodes = int(self.params.get("nmodes", 5))
        freqs, eig, starts, win, nfft, step = _spod_spectrum(
            self.Xc, self.dt, nfft, overlap, nmodes, progress)
        self.freqs = freqs
        self.eig = eig
        self.starts = starts
        self.win = win
        self.nfft = nfft
        self.step = step
        self.nm = eig.shape[1]
        if len(freqs) > 1:
            self.freq_index = int(np.argmax(eig[1:, 0]) + 1)
        self.rank_index = 0

    # ---- 当前选择的模态
    def current_mode(self):
        """返回 (复数模态向量, 说明文字)。"""
        if self.method == "POD":
            return self.modes[:, self.mode_index], self._pod_label()
        if self.method == "DMD":
            return self.modes[:, self.mode_index], self._dmd_label()
        key = (self.freq_index, self.rank_index)
        if key not in self._cache:
            Phi, w, V = _spod_mode(self.Xc, self.starts, self.win, self.nfft,
                                   self.freq_index, self.nm)
            self._cache[key] = (Phi[:, self.rank_index], w)
        v, w = self._cache[key]
        return v, self._spod_label(w)

    def _pod_label(self):
        return ("POD 模态 %d / %d   能量 %.2f%%"
                % (self.mode_index + 1, self.nm,
                   100.0 * self.energy[self.mode_index]))

    def _dmd_label(self):
        i = self.mode_index
        return ("DMD 模态 %d / %d   f=%+.2f Hz   growth=%+.1f 1/s   |λ|=%.4f"
                % (i + 1, self.nm, self.freq[i], self.growth[i],
                   abs(self.eig[i])))

    def _spod_label(self, w):
        i, r = self.freq_index, self.rank_index
        return ("SPOD  f = %.2f Hz   阶 %d / %d   λ = %.4g"
                % (self.freqs[i], r + 1, self.nm, w[r]))

    def mode_grid(self, component="real"):
        """当前模态 -> 全网格 (ny,nx) 数组；component: real/imag/abs/phase."""
        v, label = self.current_mode()
        if component == "imag":
            a = np.imag(v)
        elif component == "abs":
            a = np.abs(v)
        elif component == "phase":
            a = np.angle(v)
        else:
            a = np.real(v)
        Z = np.full(self.valid.shape, np.nan)
        Z[self.valid] = a
        return Z, label

    def reconstruct(self, t, modes=None):
        """用指定模态叠加重构时刻 t 的场（POD/DMD）。

        modes=None 用全部；给整数 N 用前 N 阶（兼容旧用法）；
        给序列则只用这些 0-based 模态号。
        """
        if modes is None:
            idx = np.arange(self.nm)
        elif np.isscalar(modes):
            idx = np.arange(int(np.clip(modes, 1, self.nm)))
        else:
            vals = sorted({int(i) for i in modes})
            idx = np.asarray([i for i in vals if 0 <= i < self.nm], int)
            if len(idx) == 0:
                raise ValueError("没有选择模态")
        if self.method == "POD":
            a = np.array([np.interp(t, self.times, self.coeff[i])
                          for i in idx])
            x = self.modes[:, idx] @ a
            if self.demean:
                x = x + self.mean
            return np.real(x)
        if self.method == "DMD":
            tau = t - self.times[0]
            omega = self.growth[idx] + 1j * 2.0 * np.pi * self.freq[idx]
            x = np.real(self.modes[:, idx] @
                        (self.amp[idx] * np.exp(omega * tau)))
            if self.demean:
                x = x + self.mean
            return x
        raise ValueError("SPOD 暂不支持时域重构")

    def spod_reconstruct(self, freq_idxs, ranks=1, progress=None):
        """SPOD 带通重构：只保留勾选频率的前 ranks 阶，返回 (m,N) 与有效列。

        对每个频率重算块 FFT 系数 Q = Φ√Λ Vᴴ，投影到前 ranks 阶
        （Q·V_r·V_rᴴ），做单频反变换、乘 Hann 合成窗后重叠相加，再除以 Σw²。
        k=0 不参与（每块已去均值）；Nyquist 单独处理。
        """
        m, N = self.X.shape
        nfft, starts, win = self.nfft, self.starts, self.win
        ranks = int(max(1, ranks))
        ks = sorted({int(k) for k in freq_idxs if 0 < int(k) <= nfft // 2})
        key = ("spod_rec", tuple(ks), ranks)
        old = getattr(self, "_spod_rec", None)
        if old is not None and old[0] == key:
            return old[1], old[2]
        out = np.zeros((m, N), dtype=np.float32)
        wsum = np.zeros(N, dtype=np.float64)
        for s in starts:
            wsum[s:s + nfft] += win * win
        tt = np.arange(nfft)
        for nk, k in enumerate(ks, 1):
            if progress is not None:
                progress(nk - 1, len(ks))
            Phi, w, V = _spod_mode(self.Xc, starts, win, nfft, k, ranks)
            r = Phi.shape[1]
            qh = (Phi * np.sqrt(np.maximum(w, 0.0))[None, :]) @ V[:, :r].conj().T
            th = 2.0 * np.pi * k * tt / nfft
            if 2 * k == nfft:                 # Nyquist：单频反变换为 (-1)^t
                alt = np.where(tt % 2 == 0, 1.0, -1.0)
                for j, s in enumerate(starts):
                    seg = (np.real(qh[:, j])[:, None] * alt[None, :] / nfft)
                    out[:, s:s + nfft] += (seg * win[None, :]).astype(np.float32)
            else:
                c, sn = np.cos(th), np.sin(th)
                for j, s in enumerate(starts):
                    q = qh[:, j]
                    seg = (2.0 / nfft) * (q.real[:, None] * c[None, :] -
                                          q.imag[:, None] * sn[None, :])
                    out[:, s:s + nfft] += (seg * win[None, :]).astype(np.float32)
        # Hann 窗两端几乎为 0，除以极小的 Σw² 会放大出天文数字；
        # 只保留窗函数覆盖足够（≥20% 峰值）的时间点。
        wmax = float(wsum.max()) if len(wsum) else 0.0
        ok = wsum > max(0.2 * wmax, 1e-12)
        if ok.any():
            out[:, ok] /= wsum[ok].astype(np.float32)[None, :]
        cols = np.flatnonzero(ok)
        if len(cols) and not ok.all():
            out[:, ~ok] = np.nan
        self._spod_rec = (key, out, cols)
        return out, cols

    def reconstruct_error(self, modes=None):
        """各快照时刻的相对 L2 重构误差。"""
        out = []
        for j, t in enumerate(self.times):
            xr = self.reconstruct(t, modes)
            den = float(np.linalg.norm(self.X[:, j]))
            out.append(float(np.linalg.norm(self.X[:, j] - xr) / (den or 1.0)))
        return np.asarray(out)

    def spectrum(self):
        """返回 (x, y, c, xlabel, ylabel, marker_x, marker_y, title)."""
        if self.method == "POD":
            x = np.arange(1, self.nm + 1)
            y = self.energy * 100.0
            return (x, y, None, "模态", "能量占比 [%]", self.mode_index + 1,
                    y[self.mode_index], "POD 能量谱")
        if self.method == "DMD":
            x = self.freq
            y = np.abs(self.eig)
            c = self.growth
            return (x, y, c, "f [Hz]", "|λ|", self.freq[self.mode_index],
                    y[self.mode_index], "DMD 特征值")
        x = self.freqs
        y = self.eig[:, 0]
        return (x, y, None, "f [Hz]", "λ", self.freqs[self.freq_index],
                y[self.freq_index], "SPOD 谱（最高阶）")

    def summary(self):
        n = self.X.shape[1]
        span = (self.times[-1] - self.times[0]) * 1e3 if n > 1 else 0.0
        txt = ("%s  %s   N=%d   dt=%.6g s   T=%.3f ms   dt 抖动 %.2f%%"
               % (self.method, self.var, n, self.dt, span,
                  100.0 * self.dt_jitter))
        if self.method == "SPOD":
            txt += ("\nSPOD: nfft=%d   blocks=%d   df=%.3f Hz   实际阶数=%d"
                    % (self.nfft, len(self.starts),
                       1.0 / (self.nfft * self.dt), self.nm))
        return txt


# ---------------------------------------------------------------- VTU 写出
def _write_nums(fh, arr, fmt):
    a = np.asarray(arr).ravel()
    for a0, b0 in _chunks(len(a), 20000):
        fh.write(" ".join(np.char.mod(fmt, a[a0:b0])))
        fh.write("\n")


def write_vtu(path, xyz, fields, tris):
    n = len(xyz)
    m = 0 if tris is None else len(tris)
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write('<?xml version="1.0"?>\n')
        fh.write('<VTKFile type="UnstructuredGrid" version="1.0" '
                 'byte_order="LittleEndian">\n<UnstructuredGrid>\n')
        fh.write('<Piece NumberOfPoints="%d" NumberOfCells="%d">\n' % (n, m))
        fh.write('<Points>\n<DataArray type="Float64" NumberOfComponents="3" '
                 'format="ascii">\n')
        _write_nums(fh, xyz, "%.9g")
        fh.write('</DataArray>\n</Points>\n<Cells>\n')
        if m:
            conn = np.asarray(tris, np.int64).ravel()
            offs = np.arange(3, 3 * m + 1, 3, dtype=np.int64)
            types = np.full(m, 5, np.uint8)
        else:
            conn = np.zeros(0, np.int64)
            offs = np.zeros(0, np.int64)
            types = np.zeros(0, np.uint8)
        for name, arr, fmt in (("connectivity", conn, "%d"),
                               ("offsets", offs, "%d"),
                               ("types", types, "%d")):
            typ = "UInt8" if name == "types" else "Int64"
            fh.write('<DataArray type="%s" Name="%s" format="ascii">\n'
                     % (typ, name))
            _write_nums(fh, arr, fmt)
            fh.write('</DataArray>\n')
        fh.write('</Cells>\n<PointData>\n')
        for k, arr in fields.items():
            fh.write('<DataArray type="Float32" Name="%s" format="ascii">\n' % k)
            _write_nums(fh, np.asarray(arr, np.float32), "%.6g")
            fh.write('</DataArray>\n')
        fh.write('</PointData>\n</Piece>\n</UnstructuredGrid>\n</VTKFile>\n')
    return n, m


# ---------------------------------------------------------------- Tecplot 写出
def _tec_text(s):
    """Tecplot ASCII 里的文字：单位符号转写，其余非 ASCII 字符直接删掉。"""
    s = (str(s).replace("²", "^2").replace("³", "^3")
         .replace("µ", "u").replace("μ", "u")
         .replace("−", "-").replace("σ", "sigma")
         .replace("±", "+-").replace("′", "'"))
    return s.encode("ascii", "ignore").decode("ascii")


def _tec_var(name):
    """变量名 + 单位，单位从 FIELD_UNIT 自动取（没有就只写名字）。"""
    name = _tec_text(name)
    unit = FIELD_UNIT.get(name)
    return "%s [%s]" % (name, _tec_text(unit)) if unit else name


def _write_tec_block(fh, arr, fmt="%.9g", per_line=2048):
    """Tecplot BLOCK 格式的一列数据；NaN/Inf 写成 Tecplot 认识的标记。"""
    a = np.asarray(arr, float).ravel()
    for a0, b0 in _chunks(len(a), per_line):
        s = " ".join(np.char.mod(fmt, a[a0:b0]))
        if "nan" in s or "inf" in s:
            s = s.replace("nan", "NaN").replace("inf", "Inf")
        fh.write(s + "\n")


def _tec_grid_tris(valid):
    """规则网格的三角连接（0 基），只保留四角都有效的格子。"""
    ny, nx = valid.shape
    if nx < 2 or ny < 2:
        return None
    jj, ii = np.mgrid[0:ny - 1, 0:nx - 1]
    ok = (valid[jj, ii] & valid[jj, ii + 1] &
          valid[jj + 1, ii] & valid[jj + 1, ii + 1])
    ii, jj = ii[ok], jj[ok]
    if len(ii) == 0:
        return None
    p00 = jj * nx + ii
    p10 = p00 + 1
    p01 = p00 + nx
    p11 = p01 + 1
    return np.vstack([np.column_stack([p00, p10, p11]),
                      np.column_stack([p00, p11, p01])])


def write_tecplot_zones(path, X3, Y3, Z3, zones, title=""):
    """写多 zone 的 Tecplot ASCII 数据文件（.dat）。

    zones : list of dict
        {"name": zone 名, "fields": {变量名: (ny, nx) 数组},
         "solution_time": float 或 None, "strand_id": int 或 None}
    所有 zone 必须共用同一套坐标和变量名。有效点取所有 zone 场都有限的
    交集（模态 8 相位场共享同一掩膜，正合适）。

    无无效点时写有序区（I=nx, J=ny, K=1, BLOCK）；有掩膜/无效点时写
    三角单元区（FETRIANGLE）。Tecplot ASCII 不接受 NaN，故不写 NaN。
    """
    X3 = np.asarray(X3, float)
    Y3 = np.asarray(Y3, float)
    Z3 = np.asarray(Z3, float)
    if X3.ndim != 2:
        raise ValueError("坐标必须是二维 (ny, nx) 网格")
    if Y3.shape != X3.shape or Z3.shape != X3.shape:
        raise ValueError("X/Y/Z 网格形状不一致")
    if not zones:
        raise ValueError("至少需要一个 zone")
    ny, nx = X3.shape

    keys = list(zones[0]["fields"])
    for z in zones:
        if set(z["fields"].keys()) != set(keys):
            raise ValueError("各 zone 的变量名必须一致")
        for k in keys:
            v = np.asarray(z["fields"][k], float)
            if v.shape != X3.shape:
                raise ValueError("场 %s 形状 %s 与网格 %s 不一致"
                                 % (k, v.shape, X3.shape))
    names = ["x [m]", "y [m]", "z [m]"] + [_tec_var(k) for k in keys]

    valid = np.isfinite(X3) & np.isfinite(Y3) & np.isfinite(Z3)
    for z in zones:
        for k in keys:
            valid &= np.isfinite(np.asarray(z["fields"][k], float))

    if bool(valid.all()):
        kind = "ordered"
        idx = None
        tris = None
        npts, ncells = int(nx * ny), 0
    else:
        kind = "fe"
        idx = np.flatnonzero(valid.ravel())
        if len(idx) == 0:
            raise ValueError("所有网格点都是无效值，无法导出 Tecplot")
        tris = _tec_grid_tris(valid)
        if tris is not None:
            remap = np.full(X3.size, -1, np.int64)
            remap[idx] = np.arange(len(idx), dtype=np.int64)
            tris = remap[tris] + 1                   # Tecplot 连接表 1 基
            ncells = len(tris)
        else:
            ncells = 0
        npts = len(idx)

    Xf = X3.ravel() if idx is None else X3.ravel()[idx]
    Yf = Y3.ravel() if idx is None else Y3.ravel()[idx]
    Zf = Z3.ravel() if idx is None else Z3.ravel()[idx]

    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write('TITLE = "%s"\n' % _tec_text(title))
        fh.write("VARIABLES = " + " ".join('"%s"' % n for n in names) + "\n")
        for z in zones:
            zt = _tec_text(z.get("name", ""))
            extra = ""
            if z.get("solution_time") is not None:
                extra += ", SOLUTIONTIME=%.9g" % float(z["solution_time"])
            if z.get("strand_id") is not None:
                extra += ", STRANDID=%d" % int(z["strand_id"])
            vals = [np.asarray(z["fields"][k], float) for k in keys]

            if kind == "ordered":
                fh.write('ZONE T="%s", I=%d, J=%d, K=1, DATAPACKING=BLOCK, '
                         'ZONETYPE=ORDERED%s\n' % (zt, nx, ny, extra))
                _write_tec_block(fh, X3)
                _write_tec_block(fh, Y3)
                _write_tec_block(fh, Z3)
                for v in vals:
                    _write_tec_block(fh, v)
            elif tris is not None:
                fh.write('ZONE T="%s", N=%d, E=%d, DATAPACKING=POINT, '
                         'ZONETYPE=FETRIANGLE%s\n'
                         % (zt, npts, ncells, extra))
                cols = [Xf, Yf, Zf] + [v.ravel()[idx] for v in vals]
                np.savetxt(fh, np.column_stack(cols), fmt="%.9g",
                           delimiter=" ")
                np.savetxt(fh, tris, fmt="%d", delimiter=" ")
            else:
                # 极端情况：没有完整格子，退化为单列有序区（只有点）
                fh.write('ZONE T="%s", I=%d, J=1, K=1, DATAPACKING=POINT, '
                         'ZONETYPE=ORDERED%s\n' % (zt, npts, extra))
                cols = [Xf, Yf, Zf] + [v.ravel()[idx] for v in vals]
                np.savetxt(fh, np.column_stack(cols), fmt="%.9g",
                           delimiter=" ")
    return {"kind": kind, "npts": npts, "ncells": ncells,
            "nvar": len(keys), "nzones": len(zones)}


def write_tecplot(path, X3, Y3, Z3, fields, title="", zone="",
                  solution_time=None):
    """写单 zone 的 Tecplot ASCII 数据文件（.dat），见 write_tecplot_zones。"""
    info = write_tecplot_zones(
        path, X3, Y3, Z3,
        [{"name": zone, "fields": fields,
          "solution_time": solution_time}],
        title)
    info.pop("nzones", None)
    return info


def _write_csv_file(path, gs, meta=None, sigma=0.4, tke_info=None):
    """单快照 / TKE 的规则网格 CSV；串行和进程池共用。"""
    Zs = gs.smooth(sigma)
    cols = [gs.X3.ravel(), gs.Y3.ravel(), gs.Z3.ravel()]
    hdr = ["x_m", "y_m", "z_m"]
    for k in Zs:
        cols.append(Zs[k].ravel())
        hdr.append(k)
    data = np.column_stack(cols)
    if tke_info:
        head = ("# PyFR slice TKE | dir=%s | N=%d | t=%.6f..%.6f s | "
                "plane %s=%.6f m | masked=%d | smooth=%.2f mm\n"
                % (tke_info.get("dir", ""), tke_info["n"], tke_info["t0"],
                   tke_info["t1"], AXIS_NAME[gs.axis], gs.pos,
                   int(gs.masked), sigma))
    else:
        head = ("# PyFR slice | file=%s | t=%.6f s | plane %s=%.6f m | "
                "slab=+-%.6g m | masked=%d | smooth=%.2f mm\n"
                % (meta.name if meta else "",
                   meta.t if meta and meta.t is not None else np.nan,
                   AXIS_NAME[gs.axis], gs.pos, gs.h, int(gs.masked), sigma))
    fmt = ["%.9g"] * 3 + ["%.7g"] * (len(hdr) - 3)
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(head)
        fh.write(",".join(hdr) + "\n")
        np.savetxt(fh, data, delimiter=",", fmt=fmt, comments="")
    return len(data)


# ---------------------------------------------------------------- 可滚动容器
class ScrollFrame(ttk.Frame):
    def __init__(self, master, width=390, **kw):
        super().__init__(master, **kw)
        self.canvas = tk.Canvas(self, borderwidth=0, highlightthickness=0,
                                width=width, background=SURF)
        vsb = ttk.Scrollbar(self, orient="vertical", command=self.canvas.yview)
        self.canvas.configure(yscrollcommand=vsb.set)
        vsb.pack(side="right", fill="y")
        self.canvas.pack(side="left", fill="both", expand=True)
        self.inner = ttk.Frame(self.canvas)
        self._win = self.canvas.create_window((0, 0), window=self.inner, anchor="nw")
        self.inner.bind("<Configure>", self._on_inner)
        self.canvas.bind("<Configure>", self._on_canvas)
        self.canvas.bind("<Enter>",
                         lambda e: self.canvas.bind_all("<MouseWheel>", self._wheel))
        self.canvas.bind("<Leave>",
                         lambda e: self.canvas.unbind_all("<MouseWheel>"))

    def _on_inner(self, _e=None):
        self.canvas.configure(scrollregion=self.canvas.bbox("all"))

    def _on_canvas(self, e):
        self.canvas.itemconfigure(self._win, width=e.width)

    def _wheel(self, e):
        self.canvas.yview_scroll(int(-e.delta / 120), "units")


# ---------------------------------------------------------------- 主窗口
class App(tk.Tk):
    def __init__(self, sol_path=None, mesh_path=None, autoload=True):
        super().__init__()
        self.title("PyFR 截面流场分析")
        self.geometry("1520x900+40+20")
        self.minsize(1180, 720)
        try:
            self.configure(background=SURF)
            ttk.Style(self).theme_use("vista")
        except Exception:
            pass

        self.mesh = None
        self.mesh_path = None
        self.meta = None
        self.slice_obj = None
        self.gs_i = None          # 瞬时场
        self.gs_s = None          # 统计量（TKE）
        self.modal = None         # POD/SPOD/DMD
        self.seq = None           # 瞬时时间序列缓存
        self.anim = None          # 当前动画（帧 + 时间）
        self.howe = None          # Howe 声功率结果
        self._cancel = False
        self._howe_playing = False
        self._howe_job = None
        self._howe_im = None
        self._howe_ax = None
        self._howe_view = None
        self._howe_inst_a = None
        self._anim_job = None
        self._anim_playing = False
        self._anim_index = 0
        self._anim_scrub = False
        self._slice_key = None
        self._grid_key = None
        self._busy = False
        self._tke_info = None
        self._syncing_tabs = False
        self._pool_timer = None
        self.anim_mode_keys = []

        left = ScrollFrame(self, width=390)
        left.pack(side="left", fill="y", padx=(6, 0), pady=6)
        self.ctrl = left.inner
        right = ttk.Frame(self)
        right.pack(side="left", fill="both", expand=True, padx=6, pady=6)
        self._build_status(right)
        self._build_figure(right)
        self._build_controls(left.inner)

        self.sol_var.set(sol_path or "")
        self.mesh_var.set(mesh_path or "")
        try:
            self._say("并行：本机 %d 逻辑核；多文件任务自动 %d 进程，"
                      "单快照内部 %d 线程。"
                      % (_CPU, auto_workers(8), n_threads()), clear=False)
        except Exception:
            pass
        if autoload and sol_path:
            self.after(250, self.load)

    # ============================================================ 控件
    def _build_controls(self, par):
        # ---- 数据文件
        f1 = ttk.LabelFrame(par, text=" 数据文件 ")
        f1.pack(fill="x", padx=4, pady=(4, 6))
        self.sol_var = tk.StringVar()
        self.mesh_var = tk.StringVar()
        for r, (lab, var, cmd) in enumerate((
                ("解文件 .pyfrs", self.sol_var, self.choose_sol),
                ("网格 .pyfrm", self.mesh_var, self.choose_mesh))):
            ttk.Label(f1, text=lab).grid(row=2 * r, column=0, sticky="w",
                                         padx=6, pady=(6 if r == 0 else 3, 0))
            ttk.Entry(f1, textvariable=var, width=38).grid(
                row=2 * r + 1, column=0, columnspan=2, sticky="we",
                padx=6, pady=(2, 0))
            ttk.Button(f1, text="浏览…", width=8, command=cmd).grid(
                row=2 * r + 1, column=2, padx=(0, 6), pady=(2, 0))
        row = ttk.Frame(f1)
        row.grid(row=4, column=0, columnspan=3, sticky="we", padx=6, pady=(8, 6))
        ttk.Button(row, text="读取并分析", width=13,
                   command=self.load).pack(side="left")
        ttk.Button(row, text="重新分析", width=10,
                   command=self.analyze).pack(side="left", padx=4)
        self.uuid_lbl = ttk.Label(f1, text="", foreground=MUTED, wraplength=360,
                                  font=("Consolas", 8))
        self.uuid_lbl.grid(row=5, column=0, columnspan=3, sticky="w",
                           padx=6, pady=(0, 6))
        f1.columnconfigure(0, weight=1)
        f1.columnconfigure(1, weight=1)

        # ---- 截面
        f2 = ttk.LabelFrame(par, text=" 截面 ")
        f2.pack(fill="x", padx=4, pady=6)
        ar = ttk.Frame(f2)
        ar.pack(fill="x", padx=6, pady=(6, 2))
        ttk.Label(ar, text="方向").pack(side="left")
        self.axis_var = tk.IntVar(value=2)
        for txt, val in (("X", 0), ("Y", 1), ("Z", 2)):
            ttk.Radiobutton(ar, text=txt, value=val, variable=self.axis_var,
                            command=self._axis_changed).pack(side="left", padx=(4, 2))
        self.plane_lbl = ttk.Label(ar, text="", foreground=MUTED)
        self.plane_lbl.pack(side="left", padx=(10, 0))

        pr = ttk.Frame(f2)
        pr.pack(fill="x", padx=6, pady=(2, 2))
        ttk.Label(pr, text="位置").pack(side="left")
        self.pos_var = tk.StringVar(value="30.00")
        e = ttk.Entry(pr, textvariable=self.pos_var, width=9)
        e.pack(side="left", padx=(4, 2))
        ttk.Label(pr, text="mm").pack(side="left")
        e.bind("<Return>", lambda ev: self.analyze())

        self.pos_scale_var = tk.DoubleVar(value=30.0)
        self.pos_scale = ttk.Scale(f2, from_=0, to=60, variable=self.pos_scale_var,
                                   command=self._on_scale)
        self.pos_scale.pack(fill="x", padx=6, pady=(2, 2))

        hr = ttk.Frame(f2)
        hr.pack(fill="x", padx=6, pady=(2, 2))
        ttk.Label(hr, text="厚度 ±").pack(side="left")
        self.h_var = tk.StringVar(value="2.0")
        e = ttk.Entry(hr, textvariable=self.h_var, width=7)
        e.pack(side="left", padx=(4, 2))
        ttk.Label(hr, text="mm").pack(side="left")
        e.bind("<Return>", lambda ev: self.analyze())

        rr = ttk.LabelFrame(f2, text=" 显示范围（留空=全区域，mm） ")
        rr.pack(fill="x", padx=6, pady=(6, 2))
        self.umin_var, self.umax_var = tk.StringVar(), tk.StringVar()
        self.rvmin_var, self.rvmax_var = tk.StringVar(), tk.StringVar()
        for r, (lab, v1, v2) in enumerate((
                ("水平", self.umin_var, self.umax_var),
                ("竖直", self.rvmin_var, self.rvmax_var))):
            ttk.Label(rr, text=lab).grid(row=r, column=0, sticky="w",
                                         padx=(4, 2), pady=2)
            ttk.Entry(rr, textvariable=v1, width=9).grid(row=r, column=1, padx=2)
            ttk.Label(rr, text="–").grid(row=r, column=2)
            ttk.Entry(rr, textvariable=v2, width=9).grid(row=r, column=3, padx=2)
            ttk.Button(rr, text="取当前", width=7,
                       command=lambda a=r: self._range_current(a)).grid(
                row=r, column=4, padx=(4, 4))
        br = ttk.Frame(rr)
        br.grid(row=2, column=0, columnspan=5, sticky="we", padx=2, pady=(2, 4))
        ttk.Button(br, text="聚焦腔体", width=9,
                   command=self._range_cavity).pack(side="left")
        ttk.Button(br, text="全区域", width=8,
                   command=self._range_full).pack(side="left", padx=4)
        self.mask_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(br, text="屏蔽腔外固体", variable=self.mask_var,
                        command=self.analyze).pack(side="left", padx=(6, 0))

        ttk.Button(f2, text="分析当前截面", width=14,
                   command=self.analyze).pack(padx=6, pady=6, anchor="w")

        # ---- 网格 / 插值 / 平滑（瞬时与统计共用）
        f3 = ttk.LabelFrame(par, text=" 网格 / 插值 / 平滑 ")
        f3.pack(fill="x", padx=4, pady=6)
        gr = ttk.Frame(f3)
        gr.pack(fill="x", padx=6, pady=(6, 2))
        ttk.Label(gr, text="网格").pack(side="left")
        self.nx_var = tk.StringVar(value="400")
        self.ny_var = tk.StringVar(value="400")
        ttk.Entry(gr, textvariable=self.nx_var, width=6).pack(side="left", padx=(4, 1))
        ttk.Label(gr, text="×").pack(side="left")
        ttk.Entry(gr, textvariable=self.ny_var, width=6).pack(side="left", padx=(1, 8))
        ttk.Label(gr, text="插值").pack(side="left")
        self.interp_var = tk.StringVar(value="3D-IDW（去纹理）")
        ttk.Combobox(gr, textvariable=self.interp_var,
                     values=["3D-IDW（去纹理）", "线性", "最近"],
                     width=15, state="readonly").pack(side="left", padx=4)

        sr = ttk.Frame(f3)
        sr.pack(fill="x", padx=6, pady=(2, 2))
        ttk.Label(sr, text="平滑 σ").pack(side="left")
        self.smooth_var = tk.StringVar(value="0.4")
        sp = ttk.Spinbox(sr, from_=0, to=5, increment=0.1, width=6,
                         textvariable=self.smooth_var, command=self.redraw)
        sp.pack(side="left", padx=(4, 2))
        sp.bind("<Return>", lambda e: self.redraw())
        ttk.Label(sr, text="mm（0 = 不平滑）", foreground=MUTED).pack(side="left")

        pr = ttk.Frame(f3)
        pr.pack(fill="x", padx=6, pady=(2, 2))
        ttk.Label(pr, text="并行进程").pack(side="left")
        self.nproc_var = tk.StringVar(value="0")
        self.sp_nproc = ttk.Spinbox(pr, from_=0, to=max(2, _CPU), width=5,
                                    textvariable=self.nproc_var,
                                    command=self._par_label)
        self.sp_nproc.pack(side="left", padx=(4, 2))
        self.sp_nproc.bind("<Return>", lambda e: self._par_label())
        ttk.Label(pr, text="0 = 自动（按核数/内存）",
                  foreground=MUTED).pack(side="left")
        self.par_lbl = ttk.Label(f3, text="", foreground=MUTED,
                                 font=("Consolas", 8), wraplength=360,
                                 justify="left")
        self.par_lbl.pack(anchor="w", padx=6, pady=(0, 2))
        self._par_label()

        ttk.Label(f3, text="改截面/网格后需重算 TKE", foreground=MUTED,
                  font=("Consolas", 8)).pack(anchor="w", padx=6, pady=(0, 6))

        # ---- 分析卡片：左栏 Notebook，与右侧标签页一一对应
        self.lnb = ttk.Notebook(par)
        self.lnb.pack(fill="x", padx=4, pady=6)
        page_i = ttk.Frame(self.lnb)
        page_s = ttk.Frame(self.lnb)
        page_m = ttk.Frame(self.lnb)
        page_a = ttk.Frame(self.lnb)
        page_h = ttk.Frame(self.lnb)
        self.lnb.add(page_i, text=" 瞬时场 ")
        self.lnb.add(page_s, text=" 统计量 ")
        self.lnb.add(page_m, text=" 模态分解 ")
        self.lnb.add(page_a, text=" 动画/重构 ")
        self.lnb.add(page_h, text=" Howe 声功率 ")

        # ---- 瞬时场
        fi = page_i
        qr = ttk.Frame(fi)
        qr.pack(fill="x", padx=6, pady=(6, 2))
        ttk.Label(qr, text="变量").pack(side="left")
        self.var_i = tk.StringVar(value=FIELD_LABEL["p_pinf"])
        self.var_i_cb = ttk.Combobox(qr, textvariable=self.var_i,
                                     values=[FIELD_LABEL[k] for k in BASE_KEYS],
                                     width=20, state="readonly")
        self.var_i_cb.pack(side="left", padx=4)
        self.var_i_cb.bind("<<ComboboxSelected>>", lambda e: self.show_inst())

        cr = ttk.Frame(fi)
        cr.pack(fill="x", padx=6, pady=(2, 2))
        ttk.Label(cr, text="色图").pack(side="left")
        self.cmap_i = tk.StringVar(value=CMAPS[0])
        cbi = ttk.Combobox(cr, textvariable=self.cmap_i, values=CMAPS,
                           width=16, state="readonly")
        cbi.pack(side="left", padx=4)
        cbi.bind("<<ComboboxSelected>>", lambda e: self.show_inst())
        self.equal_i = tk.BooleanVar(value=True)
        ttk.Checkbutton(cr, text="等比例", variable=self.equal_i,
                        command=self.show_inst).pack(side="left", padx=(8, 0))

        vr = ttk.Frame(fi)
        vr.pack(fill="x", padx=6, pady=(2, 6))
        ttk.Label(vr, text="色标").pack(side="left")
        self.cmin_i, self.cmax_i = tk.StringVar(), tk.StringVar()
        e = ttk.Entry(vr, textvariable=self.cmin_i, width=9)
        e.pack(side="left", padx=(4, 1))
        e.bind("<Return>", lambda ev: self.show_inst())
        ttk.Label(vr, text="–").pack(side="left")
        e = ttk.Entry(vr, textvariable=self.cmax_i, width=9)
        e.pack(side="left", padx=(1, 3))
        e.bind("<Return>", lambda ev: self.show_inst())
        ttk.Label(vr, text="留空自动", foreground=MUTED).pack(side="left")
        ttk.Button(fi, text="显示瞬时场", width=10,
                   command=self.show_inst).pack(padx=6, pady=(0, 6), anchor="w")

        # ---- 统计量
        fs = page_s
        tr = ttk.Frame(fs)
        tr.pack(fill="x", padx=6, pady=(6, 2))
        ttk.Button(tr, text="计算 TKE（同目录所有 .pyfrs）", width=26,
                   command=self.compute_tke).pack(side="left")
        self.stat_info = ttk.Label(fs, text="尚未计算", foreground=MUTED,
                                   wraplength=350, justify="left")
        self.stat_info.pack(anchor="w", padx=6, pady=(2, 2))

        qs = ttk.Frame(fs)
        qs.pack(fill="x", padx=6, pady=(2, 2))
        ttk.Label(qs, text="变量").pack(side="left")
        self.var_s = tk.StringVar(value=FIELD_LABEL["tke"])
        self.var_s_cb = ttk.Combobox(qs, textvariable=self.var_s,
                                     values=[FIELD_LABEL[k] for k in TKE_KEYS],
                                     width=20, state="disabled")
        self.var_s_cb.pack(side="left", padx=4)
        self.var_s_cb.bind("<<ComboboxSelected>>", lambda e: self.show_stat())

        cs = ttk.Frame(fs)
        cs.pack(fill="x", padx=6, pady=(2, 2))
        ttk.Label(cs, text="色图").pack(side="left")
        self.cmap_s = tk.StringVar(value=CMAPS[0])
        cbs = ttk.Combobox(cs, textvariable=self.cmap_s, values=CMAPS,
                           width=16, state="readonly")
        cbs.pack(side="left", padx=4)
        cbs.bind("<<ComboboxSelected>>", lambda e: self.show_stat())
        self.equal_s = tk.BooleanVar(value=True)
        ttk.Checkbutton(cs, text="等比例", variable=self.equal_s,
                        command=self.show_stat).pack(side="left", padx=(8, 0))

        vs = ttk.Frame(fs)
        vs.pack(fill="x", padx=6, pady=(2, 6))
        ttk.Label(vs, text="色标").pack(side="left")
        self.cmin_s, self.cmax_s = tk.StringVar(), tk.StringVar()
        e = ttk.Entry(vs, textvariable=self.cmin_s, width=9)
        e.pack(side="left", padx=(4, 1))
        e.bind("<Return>", lambda ev: self.show_stat())
        ttk.Label(vs, text="–").pack(side="left")
        e = ttk.Entry(vs, textvariable=self.cmax_s, width=9)
        e.pack(side="left", padx=(1, 3))
        e.bind("<Return>", lambda ev: self.show_stat())
        ttk.Label(vs, text="留空自动", foreground=MUTED).pack(side="left")
        ttk.Button(fs, text="显示统计量", width=10,
                   command=self.show_stat).pack(padx=6, pady=(0, 6), anchor="w")

        # ---- 模态分解
        fm = page_m
        mr = ttk.Frame(fm)
        mr.pack(fill="x", padx=6, pady=(6, 2))
        ttk.Label(mr, text="方法").pack(side="left")
        self.modal_method_var = tk.StringVar(value="POD")
        cbm = ttk.Combobox(mr, textvariable=self.modal_method_var,
                           values=["POD", "SPOD", "DMD"], width=6,
                           state="readonly")
        cbm.pack(side="left", padx=4)
        cbm.bind("<<ComboboxSelected>>", lambda e: self._modal_method_changed())
        ttk.Label(mr, text="变量").pack(side="left", padx=(8, 0))
        self.modal_var_var = tk.StringVar(value=FIELD_LABEL["u"])
        self.modal_var_cb = ttk.Combobox(mr, textvariable=self.modal_var_var,
                                         values=[FIELD_LABEL[k] for k in BASE_KEYS],
                                         width=15, state="readonly")
        self.modal_var_cb.pack(side="left", padx=4)
        self.modal_var_cb.bind(
            "<<ComboboxSelected>>",
            lambda e: self._modal_invalidate("变量已变，请重算模态"))

        pr = ttk.Frame(fm)
        pr.pack(fill="x", padx=6, pady=(2, 2))
        ttk.Label(pr, text="模态数/秩").pack(side="left")
        self.modal_n_var = tk.StringVar(value="10")
        self.sp_modes = ttk.Spinbox(pr, from_=1, to=500, width=6,
                                    textvariable=self.modal_n_var)
        self.sp_modes.pack(side="left", padx=(4, 10))
        self.modal_demean = tk.BooleanVar(value=True)
        ttk.Checkbutton(pr, text="去均值", variable=self.modal_demean).pack(side="left")

        spr = ttk.Frame(fm)
        spr.pack(fill="x", padx=6, pady=(2, 2))
        ttk.Label(spr, text="SPOD 块长").pack(side="left")
        self.spod_nfft_var = tk.StringVar(value="0")
        self.sp_nfft = ttk.Spinbox(spr, from_=0, to=4096, increment=8, width=6,
                                   textvariable=self.spod_nfft_var)
        self.sp_nfft.pack(side="left", padx=(4, 2))
        ttk.Label(spr, text="点(0=自动)").pack(side="left")
        ttk.Label(spr, text="重叠").pack(side="left", padx=(8, 0))
        self.spod_ov_var = tk.StringVar(value="50")
        self.sp_ov = ttk.Spinbox(spr, from_=0, to=90, increment=10, width=5,
                                 textvariable=self.spod_ov_var)
        self.sp_ov.pack(side="left", padx=(4, 2))
        ttk.Label(spr, text="%").pack(side="left")

        br = ttk.Frame(fm)
        br.pack(fill="x", padx=6, pady=(2, 2))
        ttk.Button(br, text="计算模态", width=10,
                   command=self.compute_modal).pack(side="left")
        ttk.Button(br, text="显示模态", width=10,
                   command=self.show_modal).pack(side="left", padx=4)
        ttk.Button(br, text="模态谱 CSV", width=11,
                   command=self.save_modal_spectrum).pack(side="left")

        br2 = ttk.Frame(fm)
        br2.pack(fill="x", padx=6, pady=(2, 2))
        ttk.Button(br2, text="8 相位 Tecplot", width=14,
                   command=self.save_mode_phase_tecplot).pack(side="left")
        ttk.Label(br2, text="复模态 0°–315°（SPOD/DMD）",
                  foreground=MUTED).pack(side="left", padx=(6, 0))

        br3 = ttk.Frame(fm)
        br3.pack(fill="x", padx=6, pady=(2, 2))
        ttk.Button(br3, text="λ收敛 CSV", width=11,
                   command=self.save_spod_lambda_convergence).pack(side="left")
        ttk.Label(br3, text="当前 SPOD 频率：λ vs 累计块数",
                  foreground=MUTED).pack(side="left", padx=(6, 0))

        br4 = ttk.Frame(fm)
        br4.pack(fill="x", padx=6, pady=(2, 2))
        ttk.Button(br4, text="前10阶 λ CSV", width=13,
                   command=self.save_spod_top10_lambda).pack(side="left")
        ttk.Label(br4, text="当前 SPOD 频率的 rank 1–10",
                  foreground=MUTED).pack(side="left", padx=(6, 0))

        self.modal_info = ttk.Label(
            fm, text="使用当前截面/网格设置；快照取自解文件所在目录",
            foreground=MUTED, wraplength=350, justify="left")
        self.modal_info.pack(anchor="w", padx=6, pady=(2, 2))

        sr = ttk.Frame(fm)
        sr.pack(fill="x", padx=6, pady=(2, 2))
        ttk.Label(sr, text="模态").pack(side="left")
        self.modal_sel_var = tk.StringVar(value="1")
        self.sp_sel = ttk.Spinbox(sr, from_=1, to=1, width=5,
                                  textvariable=self.modal_sel_var,
                                  command=self._modal_sel_changed)
        self.sp_sel.pack(side="left", padx=(4, 8))
        ttk.Label(sr, text="频率").pack(side="left")
        self.modal_freq_var = tk.StringVar()
        self.cb_freq = ttk.Combobox(sr, textvariable=self.modal_freq_var,
                                    values=[], width=9, state="disabled")
        self.cb_freq.pack(side="left", padx=(4, 8))
        self.cb_freq.bind("<<ComboboxSelected>>", lambda e: self._modal_sel_changed())
        ttk.Label(sr, text="阶").pack(side="left")
        self.modal_rank_var = tk.StringVar(value="1")
        self.sp_rank = ttk.Spinbox(sr, from_=1, to=1, width=4,
                                   textvariable=self.modal_rank_var,
                                   command=self._modal_sel_changed)
        self.sp_rank.pack(side="left", padx=(4, 0))

        cr2 = ttk.Frame(fm)
        cr2.pack(fill="x", padx=6, pady=(2, 2))
        ttk.Label(cr2, text="分量").pack(side="left")
        self.modal_comp_var = tk.StringVar(value="实部")
        cbc = ttk.Combobox(cr2, textvariable=self.modal_comp_var,
                           values=["实部", "虚部", "幅值", "相位"],
                           width=6, state="readonly")
        cbc.pack(side="left", padx=4)
        cbc.bind("<<ComboboxSelected>>", lambda e: self.show_modal())
        ttk.Label(cr2, text="色图").pack(side="left", padx=(8, 0))
        self.modal_cmap_var = tk.StringVar(value="蓝-白-橙（双极）")
        cbm2 = ttk.Combobox(cr2, textvariable=self.modal_cmap_var,
                            values=CMAPS, width=15, state="readonly")
        cbm2.pack(side="left", padx=4)
        cbm2.bind("<<ComboboxSelected>>", lambda e: self.show_modal())
        self.modal_equal = tk.BooleanVar(value=True)
        ttk.Checkbutton(cr2, text="等比例", variable=self.modal_equal,
                        command=self.show_modal).pack(side="left", padx=(8, 0))

        vrm = ttk.Frame(fm)
        vrm.pack(fill="x", padx=6, pady=(2, 6))
        ttk.Label(vrm, text="色标").pack(side="left")
        self.modal_cmin, self.modal_cmax = tk.StringVar(), tk.StringVar()
        e = ttk.Entry(vrm, textvariable=self.modal_cmin, width=9)
        e.pack(side="left", padx=(4, 1))
        e.bind("<Return>", lambda ev: self.show_modal())
        ttk.Label(vrm, text="–").pack(side="left")
        e = ttk.Entry(vrm, textvariable=self.modal_cmax, width=9)
        e.pack(side="left", padx=(1, 3))
        e.bind("<Return>", lambda ev: self.show_modal())
        ttk.Label(vrm, text="留空自动", foreground=MUTED).pack(side="left")

        # ---- 动画 / 重构
        fa = page_a
        ar = ttk.Frame(fa)
        ar.pack(fill="x", padx=6, pady=(6, 2))
        ttk.Label(ar, text="来源").pack(side="left")
        self.anim_source_var = tk.StringVar(value="瞬时快照")
        cba = ttk.Combobox(ar, textvariable=self.anim_source_var,
                           values=["瞬时快照", "POD 重构", "DMD 重构",
                                   "SPOD 重构"],
                           width=10, state="readonly")
        cba.pack(side="left", padx=4)
        cba.bind("<<ComboboxSelected>>", lambda e: self._anim_source_changed())
        self.anim_var_lbl = ttk.Label(ar, text="变量取自『瞬时场』页",
                                      foreground=MUTED)
        self.anim_var_lbl.pack(side="left", padx=(6, 0))

        lr = ttk.Frame(fa)
        lr.pack(fill="x", padx=6, pady=(2, 2))
        ttk.Button(lr, text="加载瞬时序列", width=12,
                   command=self.load_seq_inst).pack(side="left")
        ttk.Button(lr, text="构建动画", width=10,
                   command=self.build_anim).pack(side="left", padx=4)

        pr = ttk.Frame(fa)
        pr.pack(fill="x", padx=6, pady=(2, 2))
        ttk.Label(pr, text="帧数").pack(side="left")
        self.anim_nframes_var = tk.StringVar(value="60")
        self.sp_anim_n = ttk.Spinbox(pr, from_=2, to=2000, width=5,
                                     textvariable=self.anim_nframes_var)
        self.sp_anim_n.pack(side="left", padx=(4, 8))
        ttk.Label(pr, text="帧率").pack(side="left")
        self.anim_fps_var = tk.StringVar(value="10")
        self.sp_anim_fps = ttk.Spinbox(pr, from_=1, to=60, width=4,
                                       textvariable=self.anim_fps_var)
        self.sp_anim_fps.pack(side="left", padx=(4, 2))
        ttk.Label(pr, text="fps").pack(side="left")
        self.anim_loop = tk.BooleanVar(value=True)
        ttk.Checkbutton(pr, text="循环", variable=self.anim_loop).pack(
            side="left", padx=(8, 0))

        mf = ttk.LabelFrame(fa, text=" 使用模态（勾选后叠加） ")
        self.anim_mode_frame = mf
        mf.pack(fill="x", padx=6, pady=(2, 2))
        mrow = ttk.Frame(mf)
        mrow.pack(fill="x", padx=6, pady=(4, 2))
        self.anim_sel_all_btn = ttk.Button(
            mrow, text="全选", width=6,
            command=lambda: self._anim_select_all(True))
        self.anim_sel_all_btn.pack(side="left")
        self.anim_sel_none_btn = ttk.Button(
            mrow, text="全不选", width=7,
            command=lambda: self._anim_select_all(False))
        self.anim_sel_none_btn.pack(side="left", padx=4)
        rrow = ttk.Frame(mf)
        rrow.pack(fill="x", padx=6, pady=(0, 2))
        ttk.Label(rrow, text="SPOD 每频取前").pack(side="left")
        self.anim_ranks_var = tk.StringVar(value="1")
        self.sp_anim_ranks = ttk.Spinbox(rrow, from_=1, to=50, width=4,
                                         textvariable=self.anim_ranks_var)
        self.sp_anim_ranks.pack(side="left", padx=3)
        ttk.Label(rrow, text="阶").pack(side="left")
        ttk.Label(rrow, text="± 邻带").pack(side="left", padx=(8, 0))
        self.anim_band_var = tk.StringVar(value="1")
        self.sp_anim_band = ttk.Spinbox(rrow, from_=0, to=20, width=3,
                                        textvariable=self.anim_band_var)
        self.sp_anim_band.pack(side="left", padx=3)
        ttk.Label(rrow, text="bin", foreground=MUTED).pack(side="left")
        self.anim_mean_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(rrow, text="叠加时均",
                        variable=self.anim_mean_var).pack(side="left",
                                                          padx=(6, 0))
        self.anim_mode_box = ttk.Frame(mf)
        self.anim_mode_box.pack(fill="x", padx=6, pady=(0, 4))
        ttk.Label(self.anim_mode_box, text="计算 POD/DMD/SPOD 后出现",
                  foreground=MUTED).pack(anchor="w")
        self.anim_mode_vars = []
        self.anim_mode_keys = []
        # SPOD 用可滚动的多选列表（频率可能有几十个，复选框太长）
        self.spod_box = ttk.Frame(mf)
        self.spod_lb = tk.Listbox(self.spod_box, height=8, activestyle="none",
                                  exportselection=False, selectmode="extended",
                                  font=("Consolas", 8))
        sb = ttk.Scrollbar(self.spod_box, orient="vertical",
                           command=self.spod_lb.yview)
        self.spod_lb.configure(yscrollcommand=sb.set)
        self.spod_lb.pack(side="left", fill="both", expand=True)
        sb.pack(side="right", fill="y")

        br = ttk.Frame(fa)
        br.pack(fill="x", padx=6, pady=(2, 2))
        self.anim_btn = ttk.Button(br, text="播放", width=7,
                                   command=self.anim_toggle)
        self.anim_btn.pack(side="left")
        ttk.Button(br, text="上一帧", width=7,
                   command=lambda: self.anim_step(-1)).pack(side="left", padx=3)
        ttk.Button(br, text="下一帧", width=7,
                   command=lambda: self.anim_step(1)).pack(side="left")
        ttk.Button(br, text="导出 GIF", width=9,
                   command=self.save_anim_gif).pack(side="left", padx=(8, 0))

        sr = ttk.Frame(fa)
        sr.pack(fill="x", padx=6, pady=(2, 2))
        self.anim_scale_var = tk.DoubleVar(value=0)
        self.anim_scale = ttk.Scale(sr, from_=0, to=1,
                                    variable=self.anim_scale_var,
                                    command=self._anim_slider)
        self.anim_scale.pack(fill="x")
        self.anim_lbl = ttk.Label(fa, text="尚未构建", foreground=MUTED,
                                  wraplength=350, justify="left")
        self.anim_lbl.pack(anchor="w", padx=6, pady=(2, 2))

        cr3 = ttk.Frame(fa)
        cr3.pack(fill="x", padx=6, pady=(2, 2))
        ttk.Label(cr3, text="色图").pack(side="left")
        self.anim_cmap_var = tk.StringVar(value=CMAPS[0])
        cba2 = ttk.Combobox(cr3, textvariable=self.anim_cmap_var, values=CMAPS,
                            width=15, state="readonly")
        cba2.pack(side="left", padx=4)
        cba2.bind("<<ComboboxSelected>>", lambda e: self._draw_anim())
        self.anim_equal = tk.BooleanVar(value=True)
        ttk.Checkbutton(cr3, text="等比例", variable=self.anim_equal,
                        command=self._draw_anim).pack(side="left", padx=(8, 0))

        vr3 = ttk.Frame(fa)
        vr3.pack(fill="x", padx=6, pady=(2, 6))
        ttk.Label(vr3, text="色标").pack(side="left")
        self.anim_cmin, self.anim_cmax = tk.StringVar(), tk.StringVar()
        e = ttk.Entry(vr3, textvariable=self.anim_cmin, width=9)
        e.pack(side="left", padx=(4, 1))
        e.bind("<Return>", lambda ev: self._draw_anim())
        ttk.Label(vr3, text="–").pack(side="left")
        e = ttk.Entry(vr3, textvariable=self.anim_cmax, width=9)
        e.pack(side="left", padx=(1, 3))
        e.bind("<Return>", lambda ev: self._draw_anim())
        ttk.Label(vr3, text="留空自动", foreground=MUTED).pack(side="left")
        self._anim_source_changed()

        # ---- Howe 声功率（z 平面：x–y）
        fh = page_h
        hr = ttk.Frame(fh)
        hr.pack(fill="x", padx=6, pady=(6, 2))
        ttk.Label(hr, text="f0").pack(side="left")
        self.howe_f0 = tk.StringVar(value="557")
        self.howe_f0_cb = ttk.Combobox(hr, textvariable=self.howe_f0,
                                       values=[], width=8)
        self.howe_f0_cb.pack(side="left", padx=(4, 2))
        ttk.Button(hr, text="自动", width=5,
                   command=self._howe_auto_f0).pack(side="left", padx=(0, 2))
        ttk.Label(hr, text="Hz  声压").pack(side="left")
        self.howe_pa = tk.StringVar(value="总压 f0 分量")
        ttk.Combobox(hr, textvariable=self.howe_pa,
                     values=["总压 f0 分量", "SPOD 声学模态"],
                     width=12, state="readonly").pack(side="left", padx=3)
        hr2 = ttk.Frame(fh)
        hr2.pack(fill="x", padx=6, pady=(2, 2))
        ttk.Label(hr2, text="展向宽").pack(side="left")
        self.howe_span = tk.StringVar(value="60")
        ttk.Entry(hr2, textvariable=self.howe_span, width=5).pack(
            side="left", padx=3)
        ttk.Label(hr2, text="mm").pack(side="left")
        ttk.Label(hr2, text="ρ0").pack(side="left", padx=(8, 0))
        self.howe_rho = tk.StringVar(value="1.225")
        ttk.Entry(hr2, textvariable=self.howe_rho, width=7).pack(
            side="left", padx=3)
        ttk.Label(hr2, text="c0").pack(side="left")
        self.howe_c = tk.StringVar(value="343")
        ttk.Entry(hr2, textvariable=self.howe_c, width=6).pack(
            side="left", padx=3)
        ttk.Label(hr2, text="阶").pack(side="left")
        self.howe_rank = tk.StringVar(value="1")
        ttk.Spinbox(hr2, from_=1, to=50, width=4,
                    textvariable=self.howe_rank).pack(side="left", padx=3)
        ttk.Button(fh, text="计算 Howe 声功率（z 平面）", width=24,
                   command=self.compute_howe).pack(padx=6, pady=6, anchor="w")
        self.howe_info = ttk.Label(
            fh, text="需要同目录多个 .pyfrs；只在 z 平面（x–y，涡量沿 z）做。",
            foreground=MUTED, wraplength=350, justify="left")
        self.howe_info.pack(anchor="w", padx=6, pady=(0, 2))
        hv = ttk.Frame(fh)
        hv.pack(fill="x", padx=6, pady=(2, 2))
        ttk.Label(hv, text="变量").pack(side="left")
        self.howe_var = tk.StringVar(value="PH")
        self.howe_cb = ttk.Combobox(
            hv, textvariable=self.howe_var,
            values=["PH", "P11", "P12", "P21", "P22", "P1", "P2"],
            width=6, state="readonly")
        self.howe_cb.pack(side="left", padx=4)
        self.howe_cb.bind("<<ComboboxSelected>>", lambda e: self.show_howe())
        ttk.Label(hv, text="色标").pack(side="left", padx=(6, 0))
        self.howe_cmin, self.howe_cmax = tk.StringVar(), tk.StringVar()
        e = ttk.Entry(hv, textvariable=self.howe_cmin, width=7)
        e.pack(side="left", padx=2)
        e.bind("<Return>", lambda ev: self.show_howe())
        ttk.Label(hv, text="–").pack(side="left")
        e = ttk.Entry(hv, textvariable=self.howe_cmax, width=7)
        e.pack(side="left", padx=2)
        e.bind("<Return>", lambda ev: self.show_howe())

        hi = ttk.Frame(fh)
        hi.pack(fill="x", padx=6, pady=(2, 2))
        self.howe_inst = tk.BooleanVar(value=False)
        ttk.Checkbutton(hi, text="瞬时 P(t)", variable=self.howe_inst,
                        command=self.show_howe).pack(side="left")
        self.howe_play_btn = ttk.Button(hi, text="播放", width=6,
                                        command=self.howe_play)
        self.howe_play_btn.pack(side="left", padx=4)
        ttk.Label(hi, text="fps").pack(side="left")
        self.howe_fps = tk.StringVar(value="8")
        ttk.Spinbox(hi, from_=1, to=60, width=4,
                    textvariable=self.howe_fps).pack(side="left", padx=3)
        ttk.Label(hi, text="步长").pack(side="left")
        self.howe_step = tk.StringVar(value="10")
        ttk.Spinbox(hi, from_=1, to=90, width=4,
                    textvariable=self.howe_step).pack(side="left", padx=3)
        ttk.Label(hi, text="°").pack(side="left")
        hp = ttk.Frame(fh)
        hp.pack(fill="x", padx=6, pady=(2, 2))
        ttk.Label(hp, text="相位").pack(side="left")
        self.howe_phase = tk.DoubleVar(value=0.0)
        self.howe_slider = ttk.Scale(hp, from_=0, to=360,
                                     variable=self.howe_phase,
                                     command=self._howe_slider)
        self.howe_slider.pack(side="left", fill="x", expand=True, padx=4)
        self.howe_ph_lbl = ttk.Label(hp, text="0°", width=5)
        self.howe_ph_lbl.pack(side="left")

        ha = ttk.Frame(fh)
        ha.pack(fill="x", padx=6, pady=(2, 6))
        ttk.Button(ha, text="显示", width=7,
                   command=self.show_howe).pack(side="left")
        ttk.Button(ha, text="CSV", width=6,
                   command=self.save_howe_csv).pack(side="left", padx=4)
        ttk.Button(ha, text="VTU", width=6,
                   command=self.save_howe_vtu).pack(side="left")
        ttk.Label(fh, text="P = −ρ0⟨(ω×u)·u_a⟩；正=源，负=汇；"
                           "归一化 P/P_ref，P_ref=½ρ0c0|u_a|²",
                  foreground=MUTED, font=("Consolas", 8),
                  wraplength=350, justify="left").pack(
            anchor="w", padx=6, pady=(0, 6))

        self._syncing_tabs = False
        self.lnb.bind("<<NotebookTabChanged>>", lambda e: self._sync_tabs("left"))
        self.nb.bind("<<NotebookTabChanged>>", lambda e: self._sync_tabs("right"))
        self._modal_method_changed()

        # ---- 导出
        f5 = ttk.LabelFrame(par, text=" 导出 ")
        f5.pack(fill="x", padx=4, pady=(6, 8))
        er = ttk.Frame(f5)
        er.pack(fill="x", padx=6, pady=(6, 2))
        ttk.Label(er, text="输出目录").pack(side="left")
        self.out_var = tk.StringVar()
        ttk.Entry(er, textvariable=self.out_var, width=24).pack(
            side="left", padx=4, fill="x", expand=True)
        ttk.Button(er, text="…", width=3,
                   command=self.choose_out).pack(side="left")
        br = ttk.Frame(f5)
        br.pack(fill="x", padx=6, pady=(2, 2))
        ttk.Button(br, text="当前图 PNG", width=11,
                   command=self.save_png).pack(side="left")
        ttk.Button(br, text="当前 CSV", width=9,
                   command=self.save_csv).pack(side="left", padx=4)
        ttk.Button(br, text="当前 VTU", width=9,
                   command=self.save_vtu).pack(side="left")
        ttk.Button(br, text="Tecplot", width=8,
                   command=self.save_tecplot).pack(side="left", padx=(4, 0))
        bt = ttk.Frame(f5)
        bt.pack(fill="x", padx=6, pady=(2, 2))
        self.batch_png = tk.BooleanVar(value=False)
        self.batch_csv = tk.BooleanVar(value=True)
        self.batch_vtu = tk.BooleanVar(value=True)
        ttk.Checkbutton(bt, text="PNG", variable=self.batch_png).pack(side="left")
        ttk.Checkbutton(bt, text="CSV", variable=self.batch_csv).pack(side="left", padx=4)
        ttk.Checkbutton(bt, text="VTU", variable=self.batch_vtu).pack(side="left")
        ttk.Button(bt, text="批量导出本目录", width=15,
                   command=self.batch_export).pack(side="left", padx=(8, 0))

    def _build_status(self, par):
        f = ttk.LabelFrame(par, text=" 信息 / 日志 ")
        f.pack(side="bottom", fill="x", pady=(6, 0))
        # 进度条放在日志上方（右下角常驻），任何页面/滚动位置都能看到
        prow = ttk.Frame(f)
        prow.pack(fill="x", padx=6, pady=(6, 2))
        self.pbar = ttk.Progressbar(prow, mode="determinate")
        self.pbar.pack(side="left", fill="x", expand=True)
        self.plbl = ttk.Label(prow, text="就绪", foreground=MUTED,
                              width=36, anchor="w")
        self.plbl.pack(side="left", padx=(8, 0))
        ttk.Button(prow, text="取消", width=6,
                   command=self._cancel_jobs).pack(side="left", padx=(6, 0))
        wrap = ttk.Frame(f)
        wrap.pack(fill="x", padx=6, pady=(2, 6))
        self.log = tk.Text(wrap, height=7, width=40, wrap="none", relief="flat",
                           background=SURF, foreground=INK2, font=("Consolas", 9))
        ys = ttk.Scrollbar(wrap, orient="vertical", command=self.log.yview)
        self.log.configure(yscrollcommand=ys.set)
        ys.pack(side="right", fill="y")
        self.log.pack(side="left", fill="both", expand=True)
        self.log.configure(state="disabled")
        self._say("选择 .pyfrs 解文件和 .pyfrm 网格后点『读取并分析』。")

    def _build_figure(self, par):
        self.nb = ttk.Notebook(par)
        self.nb.pack(fill="both", expand=True)
        self.fig_i, self.can_i = self._add_fig_tab(
            "  瞬时场  ", "读取文件后，点『分析当前截面』")
        self.fig_s, self.can_s = self._add_fig_tab(
            "  统计量  ", "点『计算 TKE（同目录所有 .pyfrs）』后显示")
        self.fig_m, self.can_m = self._add_fig_tab(
            "  模态分解  ", "计算 POD / SPOD / DMD 后显示")
        self.fig_a, self.can_a = self._add_fig_tab(
            "  动画/重构  ", "加载时间序列或计算 POD/DMD 后播放")
        self.fig_h, self.can_h = self._add_fig_tab(
            "  Howe 声功率  ", "计算后显示 P11…P22 / P_H 的声源–声汇分布")

    def _add_fig_tab(self, title, placeholder):
        fig = Figure(figsize=(8.8, 6.6), dpi=100, facecolor=SURF)
        frame = ttk.Frame(self.nb)
        canvas = FigureCanvasTkAgg(fig, master=frame)
        tb = NavigationToolbar2Tk(canvas, frame, pack_toolbar=False)
        tb.update()
        tb.pack(side="bottom", fill="x")
        canvas.get_tk_widget().pack(fill="both", expand=True)
        self.nb.add(frame, text=title)
        fig.text(0.5, 0.5, placeholder, ha="center", va="center",
                 color=MUTED, fontsize=12)
        canvas.draw_idle()
        return fig, canvas

    # ============================================================ 日志
    def _say(self, txt, clear=True):
        self.log.configure(state="normal")
        if clear:
            self.log.delete("1.0", "end")
        self.log.insert("end", txt + "\n")
        self.log.see("end")
        self.log.configure(state="disabled")
        self.update_idletasks()

    def _busy_on(self, msg):
        self._busy = True
        self.config(cursor="watch")
        try:
            self.plbl.configure(text=msg.splitlines()[0][:44])
        except Exception:
            pass
        self._say(msg)

    def _busy_off(self):
        self._busy = False
        self.config(cursor="")
        try:
            self.plbl.configure(text="就绪")
        except Exception:
            pass

    def _cancel_jobs(self):
        self._cancel = True
        try:
            self._say("正在取消…（未开始的任务不再执行；正在跑的任务返回后退出）",
                      clear=False)
        except Exception:
            pass

    # ============================================================ 文件
    def choose_sol(self):
        init = os.path.dirname(self.sol_var.get()) or os.getcwd()
        p = filedialog.askopenfilename(
            title="选择 PyFR 解文件", initialdir=init,
            filetypes=[("PyFR solution", "*.pyfrs"), ("全部", "*.*")])
        if p:
            self.sol_var.set(p)
            if not self.mesh_var.get().strip():
                m = find_mesh_for(p)
                if m:
                    self.mesh_var.set(m)

    def choose_mesh(self):
        init = os.path.dirname(self.mesh_var.get() or self.sol_var.get()) or os.getcwd()
        p = filedialog.askopenfilename(
            title="选择 PyFR 网格", initialdir=init,
            filetypes=[("PyFR mesh", "*.pyfrm"), ("全部", "*.*")])
        if p:
            self.mesh_var.set(p)

    def choose_out(self):
        init = self.out_var.get().strip() or os.getcwd()
        p = filedialog.askdirectory(title="选择输出目录", initialdir=init)
        if p:
            self.out_var.set(p)

    def _default_out(self):
        sol = self.sol_var.get().strip()
        d = os.path.dirname(sol) if sol else os.getcwd()
        return os.path.join(d, "slice_out")

    # ============================================================ 载入
    def load(self):
        if self._busy:
            return
        sol = self.sol_var.get().strip().strip('"')
        if not sol or not os.path.isfile(sol):
            messagebox.showwarning("提示", "解文件不存在：\n%s" % sol)
            return
        meshp = self.mesh_var.get().strip().strip('"')
        if not meshp or not os.path.isfile(meshp):
            meshp = find_mesh_for(sol)
            if meshp:
                self.mesh_var.set(meshp)
        if not meshp or not os.path.isfile(meshp):
            messagebox.showwarning(
                "缺少网格", "解文件里不含网格，请选择对应的 .pyfrm 文件。")
            return
        self._busy_on("读取网格和解文件信息…")
        try:
            if self.mesh is None or self.mesh_path != os.path.abspath(meshp):
                t0 = time.time()
                self.mesh = PyFRMesh(meshp)
                self.mesh_path = os.path.abspath(meshp)
                self._say(self.mesh.summary(), clear=False)
                self._say("网格读取 %.2f s" % (time.time() - t0), clear=False)
            t0 = time.time()
            meta = PyFRSolution(sol, self.mesh)
            self.meta = meta
            self.uuid_lbl.configure(
                text="mesh-uuid %s  %s" %
                     (meta.uuid[:8] + "…" if meta.uuid else "(无)",
                      "匹配" if meta.uuid == self.mesh.uuid else "不匹配！"),
                foreground=INK2 if meta.uuid == self.mesh.uuid else "#c0392b")
            self._say(meta.summary(), clear=False)
            self._say("解文件信息 %.2f s" % (time.time() - t0), clear=False)

            self._busy_off()          # analyze 自己会再设忙
            if not self.out_var.get().strip():
                self.out_var.set(self._default_out())
            self._init_plane_defaults()
            self._slice_key = None
            self._grid_key = None
            self.analyze()
        except Exception:
            self._busy_off()
            tb = traceback.format_exc(limit=4)
            self._say("读取失败：\n" + tb, clear=False)
            messagebox.showerror("读取失败", tb)

    def _init_plane_defaults(self):
        axis = int(self.axis_var.get())
        x0, x1, y0, y1, z0, z1 = CAV
        pos = {0: 0.5 * (x0 + x1), 1: 0.5 * (y0 + y1), 2: 0.5 * (z0 + z1)}[axis]
        self.axis_var.set(axis)
        self._update_slider(axis, pos)
        self.pos_var.set("%.2f" % (pos * 1e3))
        self._range_cavity()
        self._update_plane_label()

    def _update_slider(self, axis, pos):
        if self.mesh is None:
            return
        x0, x1, y0, y1, z0, z1 = CAV
        lo, hi = {0: (x0, x1), 1: (y0, y1), 2: (z0, z1)}[axis]
        lo, hi = (lo - MARGIN) * 1e3, (hi + MARGIN) * 1e3
        self.pos_scale.configure(from_=lo, to=hi)
        self.pos_scale_var.set(float(np.clip(pos * 1e3, lo, hi)))

    def _on_scale(self, val):
        try:
            self.pos_var.set("%.2f" % float(val))
        except Exception:
            pass

    def _axis_changed(self):
        axis = int(self.axis_var.get())
        x0, x1, y0, y1, z0, z1 = CAV
        pos = {0: 0.5 * (x0 + x1), 1: 0.5 * (y0 + y1), 2: 0.5 * (z0 + z1)}[axis]
        self._update_slider(axis, pos)
        self.pos_var.set("%.2f" % (pos * 1e3))
        self._range_cavity()
        self._update_plane_label()
        self._slice_key = None
        self._grid_key = None
        self.gs_s = None
        self._tke_info = None
        self.modal = None
        try:
            self.var_s_cb.configure(state="disabled")
            self.stat_info.configure(text="方向已切换，请重算 TKE")
            self.sp_sel.configure(state="disabled")
            self.cb_freq.configure(state="disabled")
            self.sp_rank.configure(state="disabled")
            self.modal_info.configure(text="方向已切换，请重算模态")
            self.seq = None
            self.anim = None
            self._anim_pause()
            self.anim_lbl.configure(text="方向已切换，请重新加载/构建")
            self.howe = None
            self._howe_pause()
            self._howe_im = None
            self.howe_info.configure(text="方向已切换，请重算 Howe")
            self._howe_update_freq_list()
            self._draw_stat()
            self._draw_modal()
            self._update_anim_modes(None)
            self._draw_anim()
            self._draw_howe()
        except Exception:
            pass
        self._say("方向已切换，点『分析当前截面』。", clear=False)

    def _update_plane_label(self):
        axis = int(self.axis_var.get())
        p = _fnum(self.pos_var.get(), 0.0)
        self.plane_lbl.configure(text="%s = %.2f mm" % (AXIS_NAME[axis], p))

    # ============================================================ 范围
    def _range_cavity(self):
        axis = int(self.axis_var.get())
        x0, x1, y0, y1, z0, z1 = CAV
        if axis == 2:
            u0, u1, v0, v1 = x0, x1, y0, y1
        elif axis == 1:
            u0, u1, v0, v1 = x0, x1, z0, z1
        else:
            u0, u1, v0, v1 = y0, y1, z0, z1
        self.umin_var.set("%.2f" % ((u0 - MARGIN) * 1e3))
        self.umax_var.set("%.2f" % ((u1 + MARGIN) * 1e3))
        self.rvmin_var.set("%.2f" % ((v0 - MARGIN) * 1e3))
        self.rvmax_var.set("%.2f" % ((v1 + MARGIN) * 1e3))

    def _range_full(self):
        for v in (self.umin_var, self.umax_var,
                  self.rvmin_var, self.rvmax_var):
            v.set("")

    def _range_current(self, row):
        gs = self.gs_i if self.gs_i is not None else self.gs_s
        if gs is None:
            return
        gu, gv = gs.gu[[0, -1]], gs.gv[[0, -1]]
        if row == 0:
            self.umin_var.set("%.2f" % (gu[0] * 1e3))
            self.umax_var.set("%.2f" % (gu[1] * 1e3))
        else:
            self.rvmin_var.set("%.2f" % (gv[0] * 1e3))
            self.rvmax_var.set("%.2f" % (gv[1] * 1e3))

    def _bounds(self):
        vals = [_fnum(self.umin_var.get(), None), _fnum(self.umax_var.get(), None),
                _fnum(self.rvmin_var.get(), None), _fnum(self.rvmax_var.get(), None)]
        return tuple(None if v is None else v * 1e-3 for v in vals)

    # ============================================================ 分析
    def analyze(self):
        if self._busy:
            return
        if self.meta is None:
            self.load()
            return
        sol = self.sol_var.get().strip()
        axis = int(self.axis_var.get())
        pos_mm = _fnum(self.pos_var.get(), None)
        if pos_mm is None:
            messagebox.showwarning("提示", "平面位置不是数字。")
            return
        pos = pos_mm * 1e-3
        h_mm = _fnum(self.h_var.get(), 2.0)
        h = max(0.01, h_mm) * 1e-3
        nx = int(np.clip(_fnum(self.nx_var.get(), 400), 32, 2000))
        ny = int(np.clip(_fnum(self.ny_var.get(), 400), 32, 2000))
        method = {"3D-IDW（去纹理）": "idw", "线性": "linear",
                  "最近": "nearest"}.get(self.interp_var.get(), "idw")
        bounds = self._bounds()
        mask = bool(self.mask_var.get())

        self._busy_on("切面计算中…")
        try:
            t0 = time.time()
            meta = PyFRSolution(sol, self.mesh)
            self.meta = meta
            key = (meta.path, meta.file_mtime, axis, round(pos, 9), round(h, 9))
            if key != self._slice_key or self.slice_obj is None:
                sl = meta.slice(self.mesh, axis, pos, h, bounds)
                self.slice_obj = sl
                self._slice_key = key
                self._say("切面：%d 个解点，%.2f s"
                          % (sl.npts, time.time() - t0), clear=False)
            else:
                sl = self.slice_obj

            gkey = (key, nx, ny, bounds, method, mask)
            t1 = time.time()
            if gkey != self._grid_key or self.gs_i is None:
                gs = sl.grid(nx, ny, bounds, method, mask)
                self.gs_i = gs
                self._grid_key = gkey
                self._say("插值到 %d×%d 网格，%.2f s（参与插值 %d 点）"
                          % (nx, ny, time.time() - t1, gs.npts), clear=False)
            else:
                gs = self.gs_i

            lo = float(self.pos_scale.cget("from"))
            hi = float(self.pos_scale.cget("to"))
            self.pos_scale_var.set(float(np.clip(pos_mm, min(lo, hi), max(lo, hi))))
            self._update_plane_label()

            keys = [k for k in BASE_KEYS if k in gs.Z]
            self.var_i_cb.configure(values=[FIELD_LABEL[k] for k in keys])
            if self._var_key_i() not in keys:
                self.var_i.set(FIELD_LABEL["p_pinf" if "p_pinf" in keys else keys[0]])

            # 截面/网格变了，统计量作废
            self.gs_s = None
            self._tke_info = None
            self.var_s_cb.configure(state="disabled")
            self.stat_info.configure(text="截面/网格已更新，请重算 TKE")
            self.modal = None
            self.modal_info.configure(text="截面/网格已更新，请重算模态")
            try:
                self.sp_sel.configure(state="disabled")
                self.cb_freq.configure(state="disabled")
                self.sp_rank.configure(state="disabled")
                self._draw_modal()
                self._update_anim_modes(None)
                self._howe_update_freq_list()
            except Exception:
                pass
            self.seq = None
            self.anim = None
            try:
                self._anim_pause()
                self.anim_lbl.configure(text="截面/网格已更新，请重新加载/构建")
                self._draw_anim()
            except Exception:
                pass
            self.howe = None
            try:
                self._howe_pause()
                self._howe_im = None
                self.howe_info.configure(text="截面/网格已更新，请重算 Howe")
                self._draw_howe()
            except Exception:
                pass

            self.nb.select(0)
            self.lnb.select(0)
            self._draw_inst()
            self._draw_stat()
            z = gs.smooth(self._smooth_mm())[self._var_key_i()]
            finite = z[np.isfinite(z)]
            if finite.size:
                self._say("变量 %s：min %.5g  max %.5g  p1 %.5g  p99 %.5g"
                          % (self._var_key_i(), finite.min(), finite.max(),
                             np.percentile(finite, 1), np.percentile(finite, 99)),
                          clear=False)
            self._say("完成，总耗时 %.2f s" % (time.time() - t0), clear=False)
            self._busy_off()
        except Exception:
            self._busy_off()
            tb = traceback.format_exc(limit=4)
            self._say("分析失败：\n" + tb, clear=False)
            messagebox.showerror("分析失败", tb)

    def _var_key_i(self):
        return LABEL_KEY.get(self.var_i.get(), "p_pinf")

    def _var_key_s(self):
        return LABEL_KEY.get(self.var_s.get(), "tke")

    def _smooth_mm(self):
        try:
            v = float(str(self.smooth_var.get()).strip())
            return float(np.clip(v, 0.0, 20.0)) if np.isfinite(v) else 0.4
        except Exception:
            return 0.4

    # ============================================================ 并行
    def _nproc(self, n_tasks):
        """界面上的进程数：0 = 按核数/内存自动。"""
        try:
            v = int(float(str(self.nproc_var.get()).strip()))
        except Exception:
            v = 0
        if v <= 0:
            return auto_workers(n_tasks)
        return max(1, min(int(v), max(1, int(n_tasks)), _CPU))

    def _par_label(self):
        total, avail = memory_gb()
        n = auto_workers(64)          # 多文件时的典型进程数（任务数封顶）
        th = worker_threads(n)
        try:
            v = int(float(str(self.nproc_var.get()).strip()))
        except Exception:
            v = 0
        if v > 0:
            txt = ("手动 %d 进程；单快照内部 %d 线程。"
                   % (min(v, _CPU), n_threads()))
        else:
            txt = ("%d 逻辑核 / 可用 %.1f GB → 自动最多 %d 进程 × %d 线程；"
                   "单快照内部 %d 线程。"
                   % (_CPU, avail, n, th, n_threads()))
        try:
            self.par_lbl.configure(text=txt)
        except Exception:
            pass

    def _pool_cancel(self):
        if self._pool_timer is not None:
            try:
                self.after_cancel(self._pool_timer)
            except Exception:
                pass
            self._pool_timer = None

    def _pool_touch(self):
        """用完进程池后 3 分钟自动释放，避免空闲 worker 白占内存。"""
        self._pool_cancel()
        try:
            self._pool_timer = self.after(180000, self._pool_release)
        except Exception:
            self._pool_timer = None

    def _pool_release(self):
        self._pool_timer = None
        if self._busy:
            # 正在跑任务时绝不能释放进程池——会把运行中的 future 弄丢，
            # 界面就会永远停在 k/N。推迟 3 分钟再试。
            self._pool_touch()
            return
        shutdown_pool()
        try:
            self._say("并行进程池空闲 3 分钟，已释放（下次自动重建）",
                      clear=False)
        except Exception:
            pass

    def _map_jobs(self, jobs):
        """并行执行 _slice_job 列表；返回与 jobs 同序的结果。

        进程池创建/运行失败时自动退回串行，功能不受影响。
        """
        n = len(jobs)
        results = [None] * n
        if n == 0:
            return results
        # 开始新任务：取消可能挂着的“空闲释放”定时器，避免它在本轮中途
        # 把进程池关掉（会丢 future，界面永远停在 k/N）
        self._pool_cancel()
        self._cancel = False
        t0 = time.time()

        def _label(txt):
            try:
                self.plbl.configure(text=txt)
            except Exception:
                pass

        def _bar(v, txt=None):
            try:
                self.pbar.stop()
                self.pbar.configure(mode="determinate", maximum=n, value=v)
            except Exception:
                pass
            if txt is not None:
                _label(txt)

        def _serial(a=0):
            for k in range(a, n):
                if self._cancel:
                    self._say("已取消（串行 %d/%d）" % (k, n), clear=False)
                    break
                results[k] = _slice_job(jobs[k], self.mesh)
                _bar(k + 1, "串行 %d/%d · %.1f s"
                     % (k + 1, n, time.time() - t0))
                try:
                    self.update()
                except Exception:
                    pass
            return results

        nproc = self._nproc(n)
        if nproc <= 1 or n < 2:
            self._say("并行：串行（1 进程）", clear=False)
            _bar(0, "串行 0/%d" % n)
            return _serial()

        th = worker_threads(nproc)
        self._say("并行：%d 进程 × %d 线程（本机 %d 逻辑核）"
                  % (nproc, th, _CPU), clear=False)
        _bar(0, "启动 %d 个进程… 0/%d" % (nproc, n))
        try:
            pool = get_pool(self.mesh.path, nproc, th)
        except Exception:
            self._say("进程池创建失败，改用串行：\n"
                      + traceback.format_exc(limit=2), clear=False)
            return _serial()

        try:
            futs = {pool.submit(_slice_job, job): k
                    for k, job in enumerate(jobs)}
        except Exception:
            shutdown_pool()
            self._say("任务提交失败，改用串行：\n"
                      + traceback.format_exc(limit=2), clear=False)
            return _serial()
        # 进程池启动和第一轮任务期间进度条来回走动，避免看起来“卡住”
        indet = True
        try:
            self.pbar.configure(mode="indeterminate")
            self.pbar.start(12)
        except Exception:
            pass
        done, broken = 0, False
        last_done, warned = time.time(), False
        while futs:
            ds, _ = wait(list(futs), timeout=0.1,
                         return_when=FIRST_COMPLETED)
            for f in ds:
                k = futs.pop(f)
                try:
                    results[k] = f.result()
                except BrokenProcessPool:
                    results[k] = None
                    broken = True
                except Exception:
                    results[k] = {"ok": False,
                                  "error": traceback.format_exc(limit=3)}
                done += 1
                last_done = time.time()
                warned = False
                self._say("[%d/%d] %s" % (
                    done, n, os.path.basename(jobs[k].get("path", ""))),
                    clear=False)
            if self._cancel:
                shutdown_pool()
                self._say("已取消：完成 %d/%d，结束进程池" % (done, n),
                          clear=False)
                break
            if time.time() - last_done > 30.0 and not warned:
                self._say("⚠ 已 %.0f s 没有任务完成（运行 %d，完成 %d/%d）"
                          "——可能在等磁盘/网络 I/O，或文件被占用；可点“取消”"
                          % (time.time() - last_done,
                             min(len(futs), nproc), done, n), clear=False)
                warned = True
            if time.time() - last_done > 600.0:
                self._say("⚠ 超过 10 分钟没有任何任务完成，强制结束本轮"
                          "（已完成 %d/%d）。请检查磁盘/网络，或减少并行进程。"
                          % (done, n), clear=False)
                shutdown_pool()
                break
            if indet and done:
                try:
                    self.pbar.stop()
                    self.pbar.configure(mode="determinate", maximum=n,
                                        value=done)
                except Exception:
                    pass
                indet = False
            elif not indet:
                self.pbar.configure(value=done)
            # 每 0.1 s 刷新一次文字：即使所有任务同时完成，也能看到计时在走
            _label("并行 %d/%d · %d 进程 · 运行 %d · %.1f s"
                   % (done, n, nproc, min(len(futs), nproc),
                      time.time() - t0))
            try:
                self.update()
            except Exception:
                pass
        try:
            self.pbar.stop()
            self.pbar.configure(mode="determinate", maximum=n, value=done)
        except Exception:
            pass
        if broken:
            shutdown_pool()
            self._say("进程池中断，改用串行重算…", clear=False)
            return _serial()
        if self._cancel:
            return results
        self._pool_touch()
        return results

    def destroy(self):
        try:
            self._howe_pause()
        except Exception:
            pass
        self._pool_cancel()
        shutdown_pool()
        super().destroy()

    @staticmethod
    def _grid_tris(gu, gv, valid):
        """规则网格 -> 两三角/格；只保留四角都有效的格子。"""
        ny, nx = len(gv), len(gu)
        if nx < 2 or ny < 2:
            return None
        jj, ii = np.mgrid[0:ny - 1, 0:nx - 1]
        ok = (valid[jj, ii] & valid[jj, ii + 1] &
              valid[jj + 1, ii] & valid[jj + 1, ii + 1])
        ii, jj = ii[ok], jj[ok]
        if len(ii) == 0:
            return None
        p00 = jj * nx + ii
        p10 = p00 + 1
        p01 = p00 + nx
        p11 = p01 + 1
        t1 = np.column_stack([p00, p10, p11])
        t2 = np.column_stack([p00, p11, p01])
        return np.vstack([t1, t2]).astype(np.int64)

    def compute_tke(self):
        """同目录所有 .pyfrs 做时间平均，计算 TKE = ½(<u'²>+<v'²>+<w'²>)。"""
        if self._busy:
            return
        if self.meta is None or self.mesh is None:
            messagebox.showinfo("提示", "先读取一个解文件。")
            return
        folder = os.path.dirname(os.path.abspath(self.meta.path))
        files = sorted(glob.glob(os.path.join(folder, "*.pyfrs")))
        if len(files) < 2:
            messagebox.showinfo("提示", "同目录至少需要 2 个 .pyfrs 才能做时间平均。")
            return

        axis = int(self.axis_var.get())
        pos = _fnum(self.pos_var.get(), 0.0) * 1e-3
        h = max(0.01, _fnum(self.h_var.get(), 2.0)) * 1e-3
        nx = int(np.clip(_fnum(self.nx_var.get(), 400), 32, 2000))
        ny = int(np.clip(_fnum(self.ny_var.get(), 400), 32, 2000))
        method = {"3D-IDW（去纹理）": "idw", "线性": "linear",
                  "最近": "nearest"}.get(self.interp_var.get(), "idw")
        bounds = self._bounds()
        mask = bool(self.mask_var.get())

        if not messagebox.askyesno(
                "TKE 时间平均",
                "将处理同目录 %d 个 .pyfrs：\n%s\n\n"
                "TKE = ½(⟨u′²⟩+⟨v′²⟩+⟨w′²⟩)，速度按“%s”插值，"
                "累加时不做额外高斯平滑。\n"
                "样本数太少或时间窗太短时 TKE 不会收敛。"
                % (len(files), folder, self.interp_var.get())):
            return

        self._busy_on("TKE：读取时间序列…")
        self.pbar.configure(maximum=len(files), value=0)
        t_all = time.time()
        acc = None
        ref = None
        n_ok = 0
        tmin, tmax = np.inf, -np.inf
        try:
            jobs = [dict(what="tke", path=fn, axis=axis, pos=pos, h=h,
                         bounds=bounds, grad=False, nx=nx, ny=ny,
                         method=method, mask=mask) for fn in files]
            res = self._map_jobs(jobs)
            for fn, r in zip(files, res):
                if not r or not r.get("ok"):
                    msg = ((r or {}).get("error") or "未知错误").strip()
                    self._say("  跳过 %s：%s" % (os.path.basename(fn),
                                                msg.splitlines()[-1]),
                              clear=False)
                    continue
                good = np.isfinite(r["Z"]["u"])
                if acc is None:
                    ref = r
                    acc = {"cnt": np.zeros(good.shape, dtype=np.int32)}
                    for k in ("u", "v", "w", "p"):
                        acc[k] = np.zeros(good.shape)
                        acc[k + "2"] = np.zeros(good.shape)
                for k in ("u", "v", "w", "p"):
                    A = np.where(good, r["Z"][k], 0.0)
                    acc[k] += A
                    acc[k + "2"] += A * A
                acc["cnt"] += good.astype(np.int32)
                t = r["t"]
                if np.isfinite(t):
                    tmin = min(tmin, t)
                    tmax = max(tmax, t)
                n_ok += 1

            if acc is None or n_ok == 0:
                raise ValueError("没有成功读取任何时间片。")
            if not np.isfinite(tmin):
                tmin = tmax = 0.0
            cnt = np.maximum(acc["cnt"], 1)
            Z = {}
            for k in ("u", "v", "w", "p"):
                mean = acc[k] / cnt
                var = np.maximum(acc[k + "2"] / cnt - mean * mean, 0.0)
                Z[k + "_mean"] = mean
                Z[k + "_rms"] = np.sqrt(var)
            Z["tke"] = 0.5 * (Z["u_rms"] ** 2 + Z["v_rms"] ** 2 +
                              Z["w_rms"] ** 2)
            for k in Z:
                Z[k] = np.where(acc["cnt"] > 0, Z[k], np.nan)

            grid0 = make_grid_meta(axis, pos, h, ref["gu"], ref["gv"],
                                   masked=mask)
            gu, gv = grid0.gu, grid0.gv
            X3, Y3, Z3 = grid0.X3, grid0.Y3, grid0.Z3
            raw_xyz = np.column_stack([X3.ravel(), Y3.ravel(), Z3.ravel()])
            raw_fields = {k: Z[k].ravel() for k in TKE_KEYS}
            tris = self._grid_tris(gu, gv, acc["cnt"] > 0)
            gs = GriddedSlice(axis, pos, h, gu, gv, grid0.GU, grid0.GV,
                              X3, Y3, Z3, {k: Z[k] for k in TKE_KEYS},
                              raw_xyz, raw_fields, tris,
                              int((acc["cnt"] > 0).sum()), mask)
            self.gs_s = gs
            self._tke_info = {"n": n_ok, "t0": tmin, "t1": tmax, "dir": folder}
            self.var_s_cb.configure(values=[FIELD_LABEL[k] for k in TKE_KEYS],
                                    state="readonly")
            self.var_s.set(FIELD_LABEL["tke"])
            span = (tmax - tmin) * 1e3
            self.stat_info.configure(
                text="N=%d，t=%.4f–%.4f s（跨度 %.1f ms）；用 %s 插值%s"
                     % (n_ok, tmin, tmax, span, self.interp_var.get(),
                        "；⚠ 样本偏少，可能未收敛"
                        if (n_ok < 20 or span < 10.0) else ""))
            self.show_stat()
            self._say("TKE 完成：N=%d，t=%.4f–%.4f s（跨度 %.1f ms），用时 %.1f s"
                      % (n_ok, tmin, tmax, span, time.time() - t_all),
                      clear=False)
            if n_ok < 20 or span < 10.0:
                self._say("⚠ 样本数/时间跨度偏少，TKE 可能未收敛。", clear=False)
            self._busy_off()
        except Exception:
            self._busy_off()
            tb = traceback.format_exc(limit=4)
            self._say("TKE 失败：\n" + tb, clear=False)
            messagebox.showerror("TKE 失败", tb)

    # ============================================================ 绘图
    def show_inst(self):
        self.nb.select(0)
        self.lnb.select(0)
        self._draw_inst()

    def show_stat(self):
        self.nb.select(1)
        self.lnb.select(1)
        self._draw_stat()

    def show_modal(self):
        self.nb.select(2)
        self.lnb.select(2)
        self._draw_modal()

    def _sync_tabs(self, src):
        if self._syncing_tabs:
            return
        self._syncing_tabs = True
        try:
            if src == "left":
                i = self.lnb.index(self.lnb.select())
                if self.nb.index(self.nb.select()) != i:
                    self.nb.select(i)
            else:
                i = self.nb.index(self.nb.select())
                if self.lnb.index(self.lnb.select()) != i:
                    self.lnb.select(i)
            if i != 3:
                self._anim_pause()
            if i != 4:
                self._howe_pause()
        finally:
            self._syncing_tabs = False

    def _draw_inst(self):
        self._draw_panel(self.fig_i, self.can_i, self.gs_i,
                         self._var_key_i(), self.cmap_i, self.cmin_i,
                         self.cmax_i, self.equal_i, tke=False,
                         empty="先点『分析当前截面』")

    def _draw_stat(self):
        self._draw_panel(self.fig_s, self.can_s, self.gs_s,
                         self._var_key_s(), self.cmap_s, self.cmin_s,
                         self.cmax_s, self.equal_s, tke=True,
                         empty="点『计算 TKE（同目录所有 .pyfrs）』")

    def _draw_panel(self, fig, canvas, gs, key, cmap_var, cmin_var, cmax_var,
                    equal_var, tke, empty):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            fig.clear()
        if gs is None:
            fig.text(0.5, 0.5, empty, ha="center", va="center",
                     color=MUTED, fontsize=12)
            canvas.draw_idle()
            return
        Z = gs.smooth(self._smooth_mm()).get(key)
        if Z is None:
            fig.text(0.5, 0.5, "该页没有变量 %s" % key,
                     ha="center", va="center", color=MUTED, fontsize=12)
            canvas.draw_idle()
            return
        ax = fig.add_axes([0.075, 0.10, 0.74, 0.80])
        vmin, vmax = self._range_color(Z, key, cmin_var, cmax_var)
        cmap = CMAP_OBJS.get(cmap_var.get(), CMAP_OBJS["viridis"])
        pc = ax.pcolormesh(gs.GU * 1e3, gs.GV * 1e3, np.ma.masked_invalid(Z),
                           cmap=cmap, vmin=vmin, vmax=vmax,
                           shading="auto", antialiased=False, edgecolors="none")
        cax = fig.add_axes([0.835, 0.10, 0.018, 0.80])
        cb = fig.colorbar(pc, cax=cax)
        cb.set_label(FIELD_LABEL.get(key, key), color=INK2, fontsize=8.5)
        cb.ax.tick_params(colors=MUTED, labelsize=8, length=3)
        cb.outline.set_visible(False)

        h_ax, v_ax = AXIS_INFO[gs.axis][1], AXIS_INFO[gs.axis][2]
        ax.set_xlabel("%s  [mm]" % AXIS_NAME[h_ax], color=INK2)
        ax.set_ylabel("%s  [mm]" % AXIS_NAME[v_ax], color=INK2)
        if equal_var.get():
            ax.set_aspect("equal", adjustable="box")
        ax.set_facecolor(SURF)
        self._style(ax)

        p = _fnum(self.pos_var.get(), 0.0)
        sm = self._smooth_mm()
        if tke and self._tke_info:
            info = self._tke_info
            title = ("TKE 时间平均   N=%d   t=%.4f–%.4f s（跨度 %.1f ms）   "
                     "平面 %s = %.2f mm%s"
                     % (info["n"], info["t0"], info["t1"],
                        (info["t1"] - info["t0"]) * 1e3, AXIS_NAME[gs.axis],
                        p, ("   平滑 σ=%.2f mm" % sm) if sm > 0 else ""))
        else:
            meta = self.meta
            ttxt = (("t = %.6f s" % meta.t) if meta and meta.t is not None
                    else "t = ?")
            title = ("%s   %s   平面 %s = %.2f mm  厚度 ±%.2f mm%s%s"
                     % (meta.name if meta else "", ttxt, AXIS_NAME[gs.axis],
                        p, gs.h * 1e3, "   [已屏蔽腔外固体]" if gs.masked else "",
                        ("   平滑 σ=%.2f mm" % sm) if sm > 0 else ""))
        fig.suptitle(title, color=INK1, fontsize=10.5, x=0.012, ha="left")
        canvas.draw_idle()

    def redraw(self):
        try:
            self._draw_inst()
            self._draw_stat()
        except Exception:
            self._say("重绘失败：\n" + traceback.format_exc(limit=3), clear=False)

    def _range_color(self, Z, key, cmin_var=None, cmax_var=None):
        lo_man = _fnum(cmin_var.get(), None) if cmin_var is not None else None
        hi_man = _fnum(cmax_var.get(), None) if cmax_var is not None else None
        if lo_man is not None and hi_man is not None and hi_man > lo_man:
            return lo_man, hi_man
        z = Z[np.isfinite(Z)]
        if z.size == 0:
            return 0.0, 1.0
        if key in ("p_pinf", "Q", "omega_x", "omega_y", "omega_z"):
            a = float(np.percentile(np.abs(z), 99.5))
            a = max(a, 1e-12)
            return -a, a
        if key in ("omega_mag", "strain_mag", "tke", "u_rms", "v_rms",
                   "w_rms", "p_rms"):
            hi = float(np.percentile(z, 99.5))
            if not np.isfinite(hi) or hi <= 0:
                hi = float(np.max(z)) if np.max(z) > 0 else 1.0
            return 0.0, hi
        lo = float(np.percentile(z, 1))
        hi = float(np.percentile(z, 99))
        if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
            lo, hi = float(z.min()), float(z.max())
        if hi <= lo:
            hi = lo + 1.0
        return lo, hi

    @staticmethod
    def _style(ax):
        ax.grid(True, which="major", color=GRID, lw=0.7)
        ax.grid(True, which="minor", color=GRID, lw=0.4, alpha=0.6)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(BASE)
        ax.tick_params(colors=MUTED, labelsize=8.5, length=3)

    # ============================================================ 模态
    def _modal_method_changed(self):
        spod = self.modal_method_var.get() == "SPOD"
        try:
            self.sp_nfft.configure(state="normal" if spod else "disabled")
            self.sp_ov.configure(state="normal" if spod else "disabled")
            self.sp_sel.configure(state="disabled" if spod else "normal")
            self.cb_freq.configure(state="readonly" if spod else "disabled")
            self.sp_rank.configure(state="normal" if spod else "disabled")
        except Exception:
            pass
        if (self.modal is not None and
                self.modal.method != self.modal_method_var.get()):
            self._modal_invalidate("方法已切换，请重算模态")

    def _modal_invalidate(self, msg):
        self.modal = None
        try:
            self.modal_info.configure(text=msg)
            self.sp_sel.configure(state="disabled")
            self.cb_freq.configure(state="disabled")
            self.sp_rank.configure(state="disabled")
            self._draw_modal()
            self._update_anim_modes(None)
            self._howe_update_freq_list()
        except Exception:
            pass

    def _modal_sel_changed(self):
        if self.modal is None:
            return
        try:
            if self.modal.method == "SPOD":
                i = self.cb_freq.current()
                if i < 0:
                    i = 0
                self.modal.freq_index = int(np.clip(i, 0, len(self.modal.freqs) - 1))
                r = int(float(self.modal_rank_var.get()))
                self.modal.rank_index = int(np.clip(r - 1, 0, self.modal.nm - 1))
            else:
                i = int(float(self.modal_sel_var.get()))
                self.modal.mode_index = int(np.clip(i - 1, 0, self.modal.nm - 1))
        except Exception:
            return
        self.show_modal()

    def _update_modal_controls(self, res):
        if res.method == "SPOD":
            self.cb_freq.configure(values=["%.3f" % f for f in res.freqs],
                                   state="readonly")
            self.cb_freq.current(res.freq_index)
            self.sp_rank.configure(from_=1, to=res.nm, state="normal")
            self.modal_rank_var.set("1")
            self.sp_sel.configure(state="disabled")
        else:
            self.sp_sel.configure(from_=1, to=res.nm, state="normal")
            self.modal_sel_var.set("1")
            self.cb_freq.configure(state="disabled")
            self.sp_rank.configure(state="disabled")

    def compute_modal(self):
        if self._busy:
            return
        if self.meta is None or self.mesh is None:
            messagebox.showinfo("提示", "先读取一个解文件。")
            return
        folder = os.path.dirname(os.path.abspath(self.meta.path))
        files = sorted(glob.glob(os.path.join(folder, "*.pyfrs")))
        method = self.modal_method_var.get()
        var = LABEL_KEY.get(self.modal_var_var.get(), "u")
        need = 3 if method == "DMD" else 2
        if len(files) < need:
            messagebox.showinfo("提示", "%s 至少需要 %d 个 .pyfrs。" % (method, need))
            return
        axis = int(self.axis_var.get())
        pos = _fnum(self.pos_var.get(), 0.0) * 1e-3
        h = max(0.01, _fnum(self.h_var.get(), 2.0)) * 1e-3
        nx = int(np.clip(_fnum(self.nx_var.get(), 400), 32, 2000))
        ny = int(np.clip(_fnum(self.ny_var.get(), 400), 32, 2000))
        method_i = {"3D-IDW（去纹理）": "idw", "线性": "linear",
                    "最近": "nearest"}.get(self.interp_var.get(), "idw")
        bounds = self._bounds()
        mask = bool(self.mask_var.get())
        nmodes = int(np.clip(_fnum(self.modal_n_var.get(), 10), 1, 500))
        demean = bool(self.modal_demean.get())
        nfft = int(max(0, _fnum(self.spod_nfft_var.get(), 0)))
        overlap = float(np.clip(_fnum(self.spod_ov_var.get(), 50.0), 0, 90))
        if not messagebox.askyesno(
                "模态分解",
                "方法：%s\n变量：%s\n快照：%d 个（同目录 .pyfrs）\n"
                "网格：%d×%d，截面 %s=%.2f mm\n\n继续？"
                % (method, FIELD_LABEL.get(var, var), len(files), nx, ny,
                   AXIS_NAME[axis], pos * 1e3)):
            return

        self._busy_on("模态：读取 %d 个快照…" % len(files))
        self.pbar.configure(maximum=len(files), value=0)
        t0 = time.time()
        try:
            grad = var in GRAD_KEYS
            jobs = [dict(what="field", path=fn, axis=axis, pos=pos, h=h,
                         bounds=bounds, grad=grad, nx=nx, ny=ny,
                         method=method_i, mask=mask, var=var)
                    for fn in files]
            job_res = self._map_jobs(jobs)
            good = []
            for fn, r in zip(files, job_res):
                if not r or not r.get("ok"):
                    msg = ((r or {}).get("error") or "未知错误").strip()
                    self._say("  跳过 %s：%s" % (os.path.basename(fn),
                                                msg.splitlines()[-1]),
                              clear=False)
                    continue
                if not np.isfinite(r["t"]):
                    self._say("  跳过 %s：缺少时间 tcurr" % os.path.basename(fn),
                              clear=False)
                    continue
                good.append(r)
            if len(good) < need:
                raise ValueError("有效快照不足（%d 个）。" % len(good))
            ref = good[0]
            valid = np.isfinite(ref["Z"])
            X = np.empty((int(valid.sum()), len(good)))
            times = []
            for j, r in enumerate(good):
                fv = np.asarray(r["Z"])[valid]
                if not np.isfinite(fv).all():
                    fv = np.nan_to_num(fv)
                X[:, j] = fv
                times.append(float(r["t"]))
            gs0 = make_grid_meta(axis, pos, h, ref["gu"], ref["gv"],
                                 Z={var: ref["Z"]}, masked=mask)
            params = {"nmodes": nmodes, "demean": demean,
                      "nfft": nfft, "overlap": overlap}
            self._say("分解中（%s）…" % method, clear=False)

            def prog(done, total):
                self.pbar.configure(maximum=total, value=done)
                try:
                    self.plbl.configure(
                        text="%s 分解 %d/%d" % (method, done, total))
                except Exception:
                    pass
                self.update()

            res = ModalResult(method, var, gs0, valid, X, np.array(times),
                              params, prog)
            self.modal = res
            self._update_modal_controls(res)
            self._update_anim_modes(res)
            self._howe_update_freq_list()
            span = (res.times[-1] - res.times[0]) * 1e3
            info = res.summary()
            if res.dt_jitter > 0.01:
                info += "\n⚠ dt 不均匀（%.2f%%）" % (100.0 * res.dt_jitter)
            if res.method == "SPOD" and res.nm < nmodes:
                mx = spod_max_nfft(res.X.shape[1],
                                   float(res.params.get("overlap", 50.0)),
                                   nmodes)
                hint = ("；块长 ≤ %d 点可得到 ≥%d 块" % (mx, nmodes)
                        if mx else "")
                info += ("\n⚠ 只有 %d 个块，最多 %d 阶（请求 %d 阶）%s"
                         % (len(res.starts), res.nm, nmodes, hint))
            if len(files) < 20 or span < 10.0:
                info += "\n⚠ 快照少/时间窗短，模态统计意义有限"
            self.modal_info.configure(text=info)
            self.show_modal()
            self._say("模态完成：%s\n用时 %.1f s"
                      % (res.summary(), time.time() - t0), clear=False)
            self._busy_off()
        except Exception:
            self._busy_off()
            tb = traceback.format_exc(limit=4)
            self._say("模态失败：\n" + tb, clear=False)
            messagebox.showerror("模态失败", tb)

    def _range_modal(self, Z, comp):
        lo = _fnum(self.modal_cmin.get(), None)
        hi = _fnum(self.modal_cmax.get(), None)
        if lo is not None and hi is not None and hi > lo:
            return lo, hi
        z = Z[np.isfinite(Z)]
        if z.size == 0:
            return 0.0, 1.0
        if comp == "phase":
            return -np.pi, np.pi
        if comp == "abs":
            hi = float(np.percentile(z, 99.5))
            return 0.0, max(hi, 1e-12)
        a = float(np.percentile(np.abs(z), 99.5))
        a = max(a, 1e-12)
        return -a, a

    def _draw_modal(self):
        fig, canvas = self.fig_m, self.can_m
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            fig.clear()
        res = self.modal
        if res is None:
            fig.text(0.5, 0.5, "计算 POD / SPOD / DMD 后显示",
                     ha="center", va="center", color=MUTED, fontsize=12)
            canvas.draw_idle()
            return
        comp = {"实部": "real", "虚部": "imag", "幅值": "abs",
                "相位": "phase"}.get(self.modal_comp_var.get(), "real")
        Z, label = res.mode_grid(comp)
        gs = res.gs
        ax = fig.add_axes([0.06, 0.10, 0.55, 0.80])
        cax = fig.add_axes([0.625, 0.10, 0.016, 0.80])
        axs = fig.add_axes([0.70, 0.55, 0.27, 0.34])
        vmin, vmax = self._range_modal(Z, comp)
        cmap = CMAP_OBJS.get(self.modal_cmap_var.get(), CMAP_OBJS["viridis"])
        if comp == "phase":
            cmap = CMAP_OBJS.get("twilight", cmap)
            vmin, vmax = -np.pi, np.pi
        pc = ax.pcolormesh(gs.GU * 1e3, gs.GV * 1e3,
                           np.ma.masked_invalid(Z), cmap=cmap,
                           vmin=vmin, vmax=vmax, shading="auto",
                           antialiased=False, edgecolors="none")
        cb = fig.colorbar(pc, cax=cax)
        cb.set_label({"real": "Re(Φ)", "imag": "Im(Φ)", "abs": "|Φ|",
                      "phase": "arg(Φ) [rad]"}[comp],
                     color=INK2, fontsize=8.5)
        cb.ax.tick_params(colors=MUTED, labelsize=8, length=3)
        cb.outline.set_visible(False)

        h_ax, v_ax = AXIS_INFO[gs.axis][1], AXIS_INFO[gs.axis][2]
        ax.set_xlabel("%s  [mm]" % AXIS_NAME[h_ax], color=INK2)
        ax.set_ylabel("%s  [mm]" % AXIS_NAME[v_ax], color=INK2)
        if self.modal_equal.get():
            ax.set_aspect("equal", adjustable="box")
        ax.set_facecolor(SURF)
        self._style(ax)

        x, y, c, xl, yl, mx, my, sptitle = res.spectrum()
        x = np.asarray(x)
        y = np.asarray(y)
        if res.method == "SPOD":
            y = np.maximum(y, 1e-30)
            my = max(my, 1e-30)
        if c is not None:
            c = np.asarray(c)
            grow = c >= 0
            axs.scatter(x[grow], y[grow], s=16, color=C4[1], label="增长", zorder=3)
            axs.scatter(x[~grow], y[~grow], s=16, color=C4[0], label="衰减", zorder=3)
            axs.axhline(1.0, color=BASE, lw=0.8, ls=":")
            axs.legend(fontsize=6.5, frameon=False, labelcolor=INK2)
        else:
            axs.plot(x, y, "o-", color=C4[0], ms=3, lw=1.0)
        axs.plot([mx], [my], "o", ms=7, mfc="none", mec=C4[1], mew=1.4,
                 zorder=4)
        axs.set_xlabel(xl, fontsize=7.5, color=INK2)
        axs.set_ylabel(yl, fontsize=7.5, color=INK2)
        axs.set_title(sptitle, fontsize=8, color=INK1)
        if res.method == "SPOD":
            axs.set_yscale("log")
        axs.tick_params(colors=MUTED, labelsize=6.5, length=2)
        axs.grid(True, color=GRID, lw=0.5, alpha=0.7)
        axs.set_axisbelow(True)
        for s in ("top", "right"):
            axs.spines[s].set_visible(False)

        p = _fnum(self.pos_var.get(), 0.0)
        title = ("%s  %s   %s   平面 %s = %.2f mm"
                 % (res.method, FIELD_LABEL.get(res.var, res.var), label,
                    AXIS_NAME[gs.axis], p))
        fig.suptitle(title, color=INK1, fontsize=10.5, x=0.012, ha="left")
        canvas.draw_idle()

    # ============================================================ 动画 / 重构
    def _anim_source_changed(self):
        src = self.anim_source_var.get()
        inst = src == "瞬时快照"
        want = {"POD 重构": "POD", "DMD 重构": "DMD",
                "SPOD 重构": "SPOD"}.get(src)
        match = (want is not None and self.modal is not None and
                 self.modal.method == want)
        try:
            self.sp_anim_n.configure(state="disabled" if inst else "normal")
        except Exception:
            pass
        try:
            st = "normal" if (match and want == "SPOD") else "disabled"
            self.sp_anim_ranks.configure(state=st)
            self.sp_anim_band.configure(state=st)
        except Exception:
            pass
        self._anim_set_mode_state("normal" if match else "disabled")
        if inst:
            self.anim_var_lbl.configure(text="变量取自『瞬时场』页")
        elif match:
            self.anim_var_lbl.configure(
                text="模态变量：" + FIELD_LABEL.get(self.modal.var, self.modal.var))
        elif self.modal is not None:
            self.anim_var_lbl.configure(
                text="当前是 %s 模态，请计算 %s 或换来源"
                     % (self.modal.method, want))
        else:
            self.anim_var_lbl.configure(text="先计算 %s 模态" % want)

    def _anim_set_mode_state(self, state):
        try:
            for w in self.anim_mode_box.winfo_children():
                if isinstance(w, ttk.Checkbutton):
                    w.configure(state=state)
            self.spod_lb.configure(
                state="normal" if state == "normal" else "disabled")
            self.anim_sel_all_btn.configure(state=state)
            self.anim_sel_none_btn.configure(state=state)
        except Exception:
            pass

    def _anim_select_all(self, on):
        if self.modal is not None and self.modal.method == "SPOD":
            self.spod_lb.selection_clear(0, "end")
            if on:
                self.spod_lb.selection_set(0, "end")
            return
        for v in self.anim_mode_vars:
            v.set(bool(on))

    def _update_anim_modes(self, res):
        try:
            for w in self.anim_mode_box.winfo_children():
                w.destroy()
            self.anim_mode_vars = []
            self.anim_mode_keys = []
            self.spod_box.pack_forget()
            self.anim_mode_box.pack(fill="x", padx=6, pady=(0, 4))
        except Exception:
            return
        if res is None or res.method not in ("POD", "DMD", "SPOD"):
            try:
                self.anim_mode_frame.configure(text=" 使用模态（勾选后叠加） ")
            except Exception:
                pass
            ttk.Label(self.anim_mode_box, text="无模态数据",
                      foreground=MUTED).pack(anchor="w")
            self._anim_set_mode_state("disabled")
            return
        if res.method == "SPOD":
            try:
                self.anim_mode_frame.configure(
                    text=" 使用频率（ctrl/拖动多选，可滚动） ")
            except Exception:
                pass
            self.anim_mode_box.pack_forget()
            self.spod_box.pack(fill="x", padx=6, pady=(0, 4))
            # disabled 状态下 Tk 不接受 insert/delete，先恢复 normal
            self.spod_lb.configure(state="normal")
            self.spod_lb.delete(0, "end")
            for k in range(1, len(res.freqs)):
                self.spod_lb.insert(
                    "end", "f = %8.2f Hz    λ=%.3g"
                           % (res.freqs[k], res.eig[k, 0]))
            kbest = (int(np.argmax(res.eig[1:, 0]) + 1)
                     if len(res.freqs) > 1 else 0)
            if kbest > 0:
                self.spod_lb.selection_set(kbest - 1)
                self.spod_lb.see(kbest - 1)
        else:
            try:
                self.anim_mode_frame.configure(
                    text=" 使用模态（勾选后叠加） ")
            except Exception:
                pass
            for i in range(res.nm):
                v = tk.BooleanVar(value=True)
                if res.method == "POD":
                    lab = "模态 %2d   %5.1f%%" % (i + 1, 100.0 * res.energy[i])
                else:
                    lab = ("模态 %2d   f=%+7.1f Hz   |b|=%.2g"
                           % (i + 1, res.freq[i], abs(res.amp[i])))
                ttk.Checkbutton(self.anim_mode_box, text=lab,
                                variable=v).pack(anchor="w")
                self.anim_mode_vars.append(v)
                self.anim_mode_keys.append(i)
        self._anim_source_changed()

    def show_anim(self):
        self.nb.select(3)
        self.lnb.select(3)
        self._draw_anim()

    def _anim_pause(self):
        self._anim_playing = False
        try:
            self.anim_btn.configure(text="播放")
        except Exception:
            pass
        if self._anim_job is not None:
            try:
                self.after_cancel(self._anim_job)
            except Exception:
                pass
            self._anim_job = None

    def load_seq_inst(self):
        if self._busy:
            return
        if self.meta is None or self.mesh is None:
            messagebox.showinfo("提示", "先读取一个解文件。")
            return
        folder = os.path.dirname(os.path.abspath(self.meta.path))
        files = sorted(glob.glob(os.path.join(folder, "*.pyfrs")))
        if not files:
            messagebox.showinfo("提示", "同目录下没有 .pyfrs。")
            return
        var = self._var_key_i()
        axis = int(self.axis_var.get())
        pos = _fnum(self.pos_var.get(), 0.0) * 1e-3
        h = max(0.01, _fnum(self.h_var.get(), 2.0)) * 1e-3
        nx = int(np.clip(_fnum(self.nx_var.get(), 400), 32, 2000))
        ny = int(np.clip(_fnum(self.ny_var.get(), 400), 32, 2000))
        method = {"3D-IDW（去纹理）": "idw", "线性": "linear",
                  "最近": "nearest"}.get(self.interp_var.get(), "idw")
        bounds = self._bounds()
        mask = bool(self.mask_var.get())
        if not messagebox.askyesno(
                "加载瞬时序列",
                "将读取同目录 %d 个 .pyfrs：\n%s\n\n变量 %s，网格 %d×%d，截面 %s=%.2f mm"
                % (len(files), folder, FIELD_LABEL.get(var, var), nx, ny,
                   AXIS_NAME[axis], pos * 1e3)):
            return
        self._busy_on("加载瞬时序列：%d 个快照…" % len(files))
        self.pbar.configure(maximum=len(files), value=0)
        t0 = time.time()
        try:
            grad = var in GRAD_KEYS
            jobs = [dict(what="field", path=fn, axis=axis, pos=pos, h=h,
                         bounds=bounds, grad=grad, nx=nx, ny=ny,
                         method=method, mask=mask, var=var)
                    for fn in files]
            job_res = self._map_jobs(jobs)
            good = []
            for fn, r in zip(files, job_res):
                if not r or not r.get("ok"):
                    msg = ((r or {}).get("error") or "未知错误").strip()
                    self._say("  跳过 %s：%s" % (os.path.basename(fn),
                                                msg.splitlines()[-1]),
                              clear=False)
                    continue
                if not np.isfinite(r["t"]):
                    self._say("  跳过 %s：缺少时间 tcurr" % os.path.basename(fn),
                              clear=False)
                    continue
                good.append(r)
            if not good:
                raise ValueError("没有可用的快照。")
            ref = good[0]
            valid = np.isfinite(ref["Z"])
            frames, times = [], []
            for r in good:
                Z = np.where(valid, np.nan_to_num(r["Z"], nan=0.0), np.nan)
                frames.append(Z.astype(np.float32))
                times.append(float(r["t"]))
            gs0 = make_grid_meta(axis, pos, h, ref["gu"], ref["gv"],
                                 Z={var: ref["Z"]}, masked=mask)
            self.seq = {"Z": np.asarray(frames), "times": np.asarray(times),
                        "gs0": gs0, "valid": valid, "var": var,
                        "label": FIELD_LABEL.get(var, var)}
            self.anim = None
            self._anim_pause()
            self.anim_lbl.configure(
                text="已加载 %d 帧：%s，t=%.4f–%.4f s；点『构建动画』"
                % (len(frames), self.seq["label"], times[0], times[-1]))
            self._say("瞬时序列加载完成：%d 帧，用时 %.1f s"
                      % (len(frames), time.time() - t0), clear=False)
            self._busy_off()
            if self.anim_source_var.get() == "瞬时快照":
                self.build_anim()
        except Exception:
            self._busy_off()
            tb = traceback.format_exc(limit=4)
            self._say("加载失败：\n" + tb, clear=False)
            messagebox.showerror("加载失败", tb)

    def _anim_range(self, frames, var, sym=False):
        lo = _fnum(self.anim_cmin.get(), None)
        hi = _fnum(self.anim_cmax.get(), None)
        if lo is not None and hi is not None and hi > lo:
            return lo, hi
        sample = frames[::max(1, len(frames) // 8)] if len(frames) > 8 else frames
        vals = np.concatenate([np.asarray(Z)[::4, ::4].ravel() for Z in sample])
        vals = vals[np.isfinite(vals)]
        if vals.size == 0:
            return 0.0, 1.0
        if sym or var in ("p_pinf", "Q", "omega_x", "omega_y", "omega_z"):
            a = float(np.percentile(np.abs(vals), 99.5))
            a = max(a, 1e-12)
            return -a, a
        lo = float(np.percentile(vals, 1))
        hi = float(np.percentile(vals, 99))
        if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
            lo, hi = float(vals.min()), float(vals.max())
        if hi <= lo:
            hi = lo + 1.0
        return lo, hi

    def build_anim(self):
        if self._busy:
            return
        src = self.anim_source_var.get()
        if src == "瞬时快照":
            if self.seq is None:
                messagebox.showinfo("提示", "先点『加载瞬时序列』。")
                return
        else:
            want = src.split()[0] if src.split() else src
            if self.modal is None or self.modal.method != want:
                messagebox.showinfo("提示", "先计算 %s 模态。" % want)
                return
            if self.modal.method == "SPOD":
                have = bool(self.spod_lb.curselection())
            else:
                have = any(v.get() for v in self.anim_mode_vars)
            if not have:
                messagebox.showinfo("提示", "至少勾选一个模态/频率。")
                return
        self._busy_on("构建动画：%s…" % src)
        try:
            err = None
            modes = None
            ranks = 1
            if src == "瞬时快照":
                frames = np.asarray(self.seq["Z"], float)
                times = np.asarray(self.seq["times"], float)
                gs0 = self.seq["gs0"]
                valid = self.seq["valid"]
                var = self.seq["var"]
                label = self.seq["label"]
            elif self.modal.method == "SPOD":
                res = self.modal
                modes = [int(i) + 1 for i in self.spod_lb.curselection()]
                ranks = int(np.clip(_fnum(self.anim_ranks_var.get(), 1),
                                    1, res.nm))
                band = int(np.clip(_fnum(self.anim_band_var.get(), 1),
                                   0, 20))
                nfr = int(np.clip(_fnum(self.anim_nframes_var.get(), 60),
                                  2, 2000))
                nfq = len(res.freqs)
                bins = sorted({k + d for k in modes
                               for d in range(-band, band + 1)
                               if 1 <= k + d < nfq})

                def _prog(a, b):
                    self.pbar.configure(maximum=b, value=a)
                    self.update()

                series, cols = res.spod_reconstruct(bins, ranks, _prog)
                if len(cols) < 2:
                    raise ValueError("SPOD 重构没有有效时间段。")
                base_t = res.times[cols]
                times = np.linspace(base_t[0], base_t[-1], nfr)
                frames = np.empty((nfr,) + res.valid.shape)
                for j, t in enumerate(times):
                    pos = float(np.interp(t, base_t, np.arange(len(cols))))
                    i0 = int(np.floor(pos))
                    i1 = min(i0 + 1, len(cols) - 1)
                    wgt = pos - i0
                    v = (series[:, cols[i0]] * (1.0 - wgt) +
                         series[:, cols[i1]] * wgt).astype(np.float64)
                    # SPOD 带通重构默认只显示脉动（叠加时均会淹没小幅波动）
                    if res.demean and self.anim_mean_var.get():
                        v += res.mean
                    Z = np.full(res.valid.shape, np.nan)
                    Z[res.valid] = v
                    frames[j] = Z
                    if j % max(1, nfr // 20) == 0:
                        self.pbar.configure(maximum=nfr, value=j)
                        self.update()
                gs0 = res.gs
                valid = res.valid
                var = res.var
                label = FIELD_LABEL.get(var, var)
                if not self.anim_mean_var.get():
                    label += "（脉动）"
            else:
                res = self.modal
                modes = [k for k, v in zip(self.anim_mode_keys,
                                           self.anim_mode_vars) if v.get()]
                nfr = int(np.clip(_fnum(self.anim_nframes_var.get(), 60),
                                  2, 2000))
                times = np.linspace(res.times[0], res.times[-1], nfr)
                frames = np.empty((nfr,) + res.valid.shape)
                for j, t in enumerate(times):
                    Z = np.full(res.valid.shape, np.nan)
                    Z[res.valid] = res.reconstruct(t, modes)
                    frames[j] = Z
                    if j % max(1, nfr // 20) == 0:
                        self.pbar.configure(maximum=nfr, value=j)
                        self.update()
                gs0 = res.gs
                valid = res.valid
                var = res.var
                label = FIELD_LABEL.get(var, var)
                err = res.reconstruct_error(modes)
            sm = self._smooth_mm()
            if sm > 0:
                nf = len(frames)
                out = []
                for j, Z in enumerate(frames):
                    out.append(smooth_2d(Z, gs0.gu, gs0.gv, sm))
                    if j % max(1, nf // 20) == 0:
                        self.pbar.configure(maximum=nf, value=j)
                        self.update()
                frames = np.asarray(out, dtype=np.float32)
            self.anim = {"frames": np.asarray(frames, np.float32),
                         "times": np.asarray(times, float),
                         "gs0": gs0, "valid": valid, "var": var,
                         "label": label, "source": src, "err": err,
                         "modes": modes, "smooth": sm,
                         "sym": (src == "SPOD 重构")}
            self._anim_index = 0
            self._anim_pause()
            self.anim_scale.configure(from_=0, to=max(0, len(times) - 1))
            self.anim_scale_var.set(0)
            self._draw_anim()
            info = ("%s · %s · %d 帧 · t=%.4f–%.4f s · 平滑 σ=%.2f mm"
                    % (src, label, len(times), times[0], times[-1], sm))
            if err is not None:
                ms = ",".join(str(i + 1) for i in modes)
                if len(ms) > 80:
                    ms = ms[:77] + "..."
                info += ("\n使用模态 %s（共 %d 阶）· 快照重构误差 "
                         "mean %.1f%%  max %.1f%%"
                         % (ms, len(modes), 100.0 * float(np.mean(err)),
                            100.0 * float(np.max(err))))
            elif src == "SPOD 重构":
                fs = ", ".join("%.1f" % self.modal.freqs[k]
                               for k in modes[:8])
                if len(modes) > 8:
                    fs += ", ..."
                info += ("\n频率 %s Hz · 每频前 %d 阶 · ±%d 邻带 · "
                         "重叠相加带通重构 · %s"
                         % (fs, ranks, band,
                            "含时均" if self.anim_mean_var.get() else "仅脉动"))
            self.anim_lbl.configure(text=info)
            self._busy_off()
            self.show_anim()
            self._say("动画构建完成：%s，%d 帧" % (src, len(times)), clear=False)
        except Exception:
            self._busy_off()
            tb = traceback.format_exc(limit=4)
            self._say("动画构建失败：\n" + tb, clear=False)
            messagebox.showerror("动画失败", tb)

    def _draw_anim(self):
        fig, canvas = self.fig_a, self.can_a
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            fig.clear()
        a = self.anim
        if a is None:
            fig.text(0.5, 0.5, "加载时间序列或计算 POD/DMD/SPOD 后构建动画",
                     ha="center", va="center", color=MUTED, fontsize=12)
            canvas.draw_idle()
            return
        gs = a["gs0"]
        vmin, vmax = self._anim_range(a["frames"], a["var"],
                                      a.get("sym", False))
        cmap = CMAP_OBJS.get(self.anim_cmap_var.get(), CMAP_OBJS["viridis"])
        ax = fig.add_axes([0.075, 0.10, 0.74, 0.80])
        cax = fig.add_axes([0.835, 0.10, 0.018, 0.80])
        Z = a["frames"][0]
        pc = ax.pcolormesh(gs.GU * 1e3, gs.GV * 1e3,
                           np.ma.masked_invalid(Z), cmap=cmap,
                           vmin=vmin, vmax=vmax, shading="auto",
                           antialiased=False, edgecolors="none")
        cb = fig.colorbar(pc, cax=cax)
        cb.set_label(a["label"], color=INK2, fontsize=8.5)
        cb.ax.tick_params(colors=MUTED, labelsize=8, length=3)
        cb.outline.set_visible(False)
        h_ax, v_ax = AXIS_INFO[gs.axis][1], AXIS_INFO[gs.axis][2]
        ax.set_xlabel("%s  [mm]" % AXIS_NAME[h_ax], color=INK2)
        ax.set_ylabel("%s  [mm]" % AXIS_NAME[v_ax], color=INK2)
        if self.anim_equal.get():
            ax.set_aspect("equal", adjustable="box")
        ax.set_facecolor(SURF)
        self._style(ax)
        self._anim_mesh = pc
        self._anim_ax = ax
        self._anim_index = 0
        self._anim_set_frame(0, draw=False)
        canvas.draw_idle()

    def _anim_set_frame(self, i, draw=True):
        if self.anim is None:
            return
        n = len(self.anim["frames"])
        i = int(np.clip(i, 0, n - 1))
        self._anim_index = i
        Z = self.anim["frames"][i]
        try:
            self._anim_mesh.set_array(np.ma.masked_invalid(Z).ravel())
        except Exception:
            return
        t = self.anim["times"][i]
        self.fig_a.suptitle(
            "动画  %s  %s   t = %.6f s   帧 %d / %d"
            % (self.anim["source"], self.anim["label"], t, i + 1, n),
            color=INK1, fontsize=10.5, x=0.012, ha="left")
        if not self._anim_scrub:
            self.anim_scale_var.set(i)
        if draw:
            self.can_a.draw_idle()

    def _anim_slider(self, val):
        if self.anim is None:
            return
        try:
            i = int(round(float(val)))
        except Exception:
            return
        if i == self._anim_index:
            return
        self._anim_scrub = True
        try:
            self._anim_set_frame(i)
        finally:
            self._anim_scrub = False

    def anim_toggle(self):
        if self.anim is None:
            messagebox.showinfo("提示", "先构建动画。")
            return
        if self._anim_playing:
            self._anim_pause()
            return
        self._anim_playing = True
        try:
            self.anim_btn.configure(text="暂停")
        except Exception:
            pass
        self._anim_tick()

    def _anim_tick(self):
        if not self._anim_playing or self.anim is None:
            return
        n = len(self.anim["frames"])
        i = self._anim_index + 1
        if i >= n:
            if self.anim_loop.get():
                i = 0
            else:
                self._anim_pause()
                return
        self._anim_set_frame(i)
        fps = float(np.clip(_fnum(self.anim_fps_var.get(), 10), 1, 60))
        self._anim_job = self.after(int(1000.0 / fps), self._anim_tick)

    def anim_step(self, d):
        if self.anim is None:
            messagebox.showinfo("提示", "先构建动画。")
            return
        self._anim_pause()
        n = len(self.anim["frames"])
        i = (self._anim_index + int(d)) % n
        self._anim_set_frame(i)

    def save_anim_gif(self):
        if self.anim is None:
            messagebox.showinfo("提示", "先构建动画。")
            return
        os.makedirs(self.out_var.get().strip() or ".", exist_ok=True)
        p = filedialog.asksaveasfilename(
            title="保存动画 GIF", defaultextension=".gif",
            initialfile=self._name_anim("gif"),
            initialdir=self.out_var.get().strip() or os.getcwd(),
            filetypes=[("GIF", "*.gif")])
        if not p:
            return
        self._anim_pause()
        try:
            from matplotlib.animation import FuncAnimation, PillowWriter
            n = len(self.anim["frames"])
            fps = float(np.clip(_fnum(self.anim_fps_var.get(), 10), 1, 60))

            def upd(k):
                self._anim_set_frame(int(k), draw=False)
                return ()

            ani = FuncAnimation(self.fig_a, upd, frames=n,
                                interval=1000.0 / fps, repeat=False)
            ani.save(p, writer=PillowWriter(fps=fps), dpi=100)
            self._anim_set_frame(0)
            self._say("已保存 %s（%d 帧，%.0f fps）" % (p, n, fps), clear=False)
        except Exception:
            tb = traceback.format_exc(limit=3)
            self._say("GIF 导出失败：\n" + tb, clear=False)
            messagebox.showerror("GIF 导出失败", tb)

    def _name_anim(self, ext):
        a = self.anim
        if a is None:
            return "anim." + ext
        src = {"瞬时快照": "inst", "POD 重构": "POD", "DMD 重构": "DMD",
               "SPOD 重构": "SPOD"}.get(a["source"], "anim")
        p = _fnum(self.pos_var.get(), 0.0)
        tag = "%s%+.1fmm" % (AXIS_NAME[a["gs0"].axis], p)
        return "ANIM_%s_%s_%s_f%03d.%s" % (
            src, a["var"], tag, self._anim_index + 1, ext)

    def _write_frame_csv(self, path):
        a = self.anim
        i = self._anim_index
        Z = a["frames"][i]
        gs = a["gs0"]
        cols = [gs.X3.ravel(), gs.Y3.ravel(), gs.Z3.ravel(), Z.ravel()]
        hdr = ["x_m", "y_m", "z_m", a["var"]]
        head = ("# PyFR animation frame | source=%s | var=%s | t=%.6f s | "
                "frame %d/%d | smooth=%.2f mm\n"
                % (a["source"], a["var"], a["times"][i], i + 1,
                   len(a["frames"]), a["smooth"]))
        with open(path, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(head)
            fh.write(",".join(hdr) + "\n")
            np.savetxt(fh, np.column_stack(cols), delimiter=",",
                       fmt="%.7g", comments="")

    def _write_frame_vtu(self, path):
        a = self.anim
        i = self._anim_index
        Z = a["frames"][i]
        gs = a["gs0"]
        fields = {a["var"]: Z.ravel()}
        xyz = np.column_stack([gs.X3.ravel(), gs.Y3.ravel(), gs.Z3.ravel()])
        tris = self._grid_tris(gs.gu, gs.gv, a["valid"])
        return write_vtu(path, xyz, fields, tris)

    # ============================================================ Howe 声功率
    def show_howe(self):
        self.nb.select(4)
        self.lnb.select(4)
        self._draw_howe()

    def _howe_update_freq_list(self):
        """把当前 SPOD 的非零频点填进 f0 下拉框（仍可手输）。"""
        resm = self.modal
        vals = []
        if resm is not None and resm.method == "SPOD":
            vals = ["%.2f" % f for f in resm.freqs if f > 0]
        try:
            self.howe_f0_cb.configure(values=vals)
        except Exception:
            pass

    def _howe_auto_f0(self):
        """f0 取当前 SPOD 的谱峰频点。"""
        resm = self.modal
        if (resm is None or resm.method != "SPOD" or
                resm.var not in ("p", "p_pinf")):
            messagebox.showinfo(
                "提示", "先在『模态分解』页对变量 p 或 p′ 计算 SPOD，"
                        "再用自动 f0。")
            return
        if len(resm.freqs) > 1:
            k = int(np.argmax(resm.eig[1:, 0]) + 1)
        else:
            k = 0
        self.howe_f0.set("%.2f" % resm.freqs[k])
        self._say("f0 自动取 SPOD 谱峰 %.2f Hz" % resm.freqs[k],
                  clear=False)

    def compute_howe(self):
        """Howe 声功率：P11/P12/P21/P22 与 P_H 的源–汇分布（z 平面）。"""
        if self._busy:
            return
        self._howe_pause()
        if self.meta is None or self.mesh is None:
            messagebox.showinfo("提示", "先读取一个解文件。")
            return
        if int(self.axis_var.get()) != 2:
            messagebox.showinfo(
                "提示", "Howe 声功率只在 z 平面（x–y）做：\n"
                        "面内是 u、v，涡量沿 z（ω_z = ∂v/∂x − ∂u/∂y）。")
            return
        f0 = _fnum(self.howe_f0.get(), 0.0)
        rho0 = _fnum(self.howe_rho.get(), 1.225)
        c0 = _fnum(self.howe_c.get(), 343.0)
        span = max(1e-6, (_fnum(self.howe_span.get(), 60.0) or 60.0) * 1e-3)
        # 用 SPOD 声压时，先把 f0 对齐到最近的 SPOD 频点，避免手输不一致
        resm = self.modal
        spod_ok = (resm is not None and resm.method == "SPOD" and
                   resm.var in ("p", "p_pinf"))
        if self.howe_pa.get().startswith("SPOD") and spod_ok and \
                len(resm.freqs) > 1:
            if f0 and f0 > 0:
                k = int(np.argmin(np.abs(resm.freqs[1:] - f0))) + 1
            else:
                k = int(np.argmax(resm.eig[1:, 0]) + 1)
            f0 = float(resm.freqs[k])
            self.howe_f0.set("%.2f" % f0)
        if not f0 or f0 <= 0:
            messagebox.showwarning("提示", "f0 必须是正数。")
            return
        folder = os.path.dirname(os.path.abspath(self.meta.path))
        files = sorted(glob.glob(os.path.join(folder, "*.pyfrs")))
        if len(files) < 4:
            messagebox.showinfo("提示", "至少需要 4 个 .pyfrs 才能做单频平均。")
            return
        pos = _fnum(self.pos_var.get(), 0.0) * 1e-3
        h = max(0.01, _fnum(self.h_var.get(), 2.0)) * 1e-3
        nx = int(np.clip(_fnum(self.nx_var.get(), 400), 32, 2000))
        ny = int(np.clip(_fnum(self.ny_var.get(), 400), 32, 2000))
        method = {"3D-IDW（去纹理）": "idw", "线性": "linear",
                  "最近": "nearest"}.get(self.interp_var.get(), "idw")
        bounds = self._bounds()
        mask = bool(self.mask_var.get())
        est_gb = len(files) * 3 * nx * ny * 4 / 2**30
        note = ""
        if est_gb > 1.0:
            note = ("\n⚠ 结果约 %.1f GB 内存（全部留在内存）；"
                    "建议把网格降到 200×200 左右。" % est_gb)
        if not messagebox.askyesno(
                "Howe 声功率",
                "f0 = %.1f Hz，ρ0 = %.3g，c0 = %.0f，展向宽 %.0f mm\n"
                "快照 %d 个，网格 %d×%d，平面 z = %.2f mm%s\n\n"
                "计算四项 P11/P12/P21/P22 与 P_H（正 = 声源，负 = 声汇）。"
                % (f0, rho0, c0, span * 1e3, len(files), nx, ny,
                   pos * 1e3, note)):
            return
        self._busy_on("Howe：读取 %d 个快照…（f0=%.2f Hz）"
                      % (len(files), f0))
        self.pbar.configure(maximum=len(files), value=0)
        t0 = time.time()
        try:
            jobs = [dict(what="howe", path=fn, axis=2, pos=pos, h=h,
                         bounds=bounds, grad=False, nx=nx, ny=ny,
                         method=method, mask=mask) for fn in files]
            res = self._map_jobs(jobs)
            good = []
            for fn, r in zip(files, res):
                if not r or not r.get("ok"):
                    msg = ((r or {}).get("error") or "未知错误").strip()
                    self._say("  跳过 %s：%s" % (os.path.basename(fn),
                                                msg.splitlines()[-1]),
                              clear=False)
                    continue
                if not np.isfinite(r.get("t", np.nan)):
                    self._say("  跳过 %s：缺少时间 tcurr" % os.path.basename(fn),
                              clear=False)
                    continue
                good.append(r)
            if len(good) < 4:
                raise ValueError("有效快照不足（%d 个）。" % len(good))
            order = np.argsort([r["t"] for r in good])
            good = [good[i] for i in order]
            t = np.array([r["t"] for r in good], float)
            N = len(good)
            shape = np.asarray(good[0]["Z"]["u"]).shape
            gu = np.asarray(good[0]["gu"], float)
            gv = np.asarray(good[0]["gv"], float)
            U0 = np.zeros(shape)
            V0 = np.zeros(shape)
            for r in good:
                U0 += r["Z"]["u"]
                V0 += r["Z"]["v"]
            U0 /= N
            V0 /= N
            dt = float(np.median(np.diff(t))) if N > 1 else 1.0
            fs = 1.0 / dt
            w = np.hanning(N)
            ws = float(w.sum())
            expi = np.exp(-2j * np.pi * f0 * t)
            acc_u = np.zeros(shape, complex)
            acc_v = np.zeros(shape, complex)
            acc_p = np.zeros(shape, complex)
            for i, r in enumerate(good):
                a = w[i] * expi[i]
                acc_u += a * (np.asarray(r["Z"]["u"], float) - U0)
                acc_v += a * (np.asarray(r["Z"]["v"], float) - V0)
                acc_p += a * (np.asarray(r["Z"]["p"], float) - 0.0)
            u_hat = 2.0 * acc_u / ws
            v_hat = 2.0 * acc_v / ws
            p_hat = 2.0 * acc_p / ws

            # 声压：总压 f0 分量，或 SPOD 声学模态的重构时间序列
            src = "总压 f0 分量"
            pa_hat = p_hat
            if self.howe_pa.get().startswith("SPOD"):
                resm = self.modal
                if (resm is not None and resm.method == "SPOD" and
                        resm.var in ("p", "p_pinf") and
                        tuple(resm.valid.shape) == tuple(shape)):
                    k = int(np.argmin(np.abs(resm.freqs - f0)))
                    ranks = int(np.clip(_fnum(self.howe_rank.get(), 1),
                                        1, resm.nm))
                    ser, cols = resm.spod_reconstruct([k], ranks)
                    ts = resm.times[cols]
                    ww = np.hanning(len(cols))
                    ee = np.exp(-2j * np.pi * f0 * ts)
                    pv = 2.0 * (ser[:, cols] * ww[None, :] *
                                ee[None, :]).sum(axis=1) / ww.sum()
                    pa_hat = np.full(shape, np.nan, complex)
                    pa_hat[resm.valid] = pv
                    src = "SPOD 声学模态 %d @ %.1f Hz" % (ranks,
                                                           resm.freqs[k])
                else:
                    if resm is None:
                        why = "还没计算模态"
                    elif resm.method != "SPOD":
                        why = "当前模态是 %s，不是 SPOD" % resm.method
                    elif resm.var not in ("p", "p_pinf"):
                        why = ("SPOD 的变量是 %s，不是 p / p′"
                               % resm.var)
                    else:
                        why = ("SPOD 网格 %s 与 Howe 网格 %s 不同"
                               % (tuple(resm.valid.shape), tuple(shape)))
                    self._say("  SPOD 不可用（%s），改用总压 f0 分量。"
                              % why, clear=False)
                    src = "总压 f0 分量（SPOD 不可用：%s）" % why

            dx = float(gu[1] - gu[0])
            dy = float(gv[1] - gv[0])
            H = howe_terms(pa_hat, u_hat, v_hat, U0, V0, rho0, f0, dx, dy)
            valid = (np.isfinite(H["PH"]) & np.isfinite(u_hat) &
                     np.isfinite(v_hat) & np.isfinite(pa_hat))
            if int(valid.sum()) < 10:
                raise ValueError("有效网格点太少：检查截面/范围/厚度。")
            dA = dx * dy * span
            keys = ("P11", "P12", "P21", "P22", "P1", "P2", "PH")
            ints = {k: float(np.nansum(H[k][valid]) * dA) for k in keys}
            pos_a = float(np.sum(H["PH"][valid] > 0) * dA)
            neg_a = float(np.sum(H["PH"][valid] < 0) * dA)
            ph_st = howe_integrals(H["PH"][valid], dA)
            self._howe_pause()
            self._howe_inst_a = None
            self._howe_im = None
            self.howe = dict(H=H, gu=gu, gv=gv, valid=valid, ints=ints,
                             f0=f0, rho0=rho0, c0=c0, span=span, N=N,
                             fs=fs, dt=dt, src=src, pos=pos,
                             pos_area=pos_a, neg_area=neg_a, dA=dA,
                             ph_stats=ph_st,
                             u_hat=u_hat, v_hat=v_hat, what=H["om"],
                             ua=H["ua"], va=H["va"], U0=U0, V0=V0,
                             om0=H["om0"])
            dom = max(("P11", "P12", "P21", "P22"),
                      key=lambda k: abs(ints[k]))
            warn = ("\n⚠ Δf 太粗（%.0f Hz），单频结果只宜看趋势"
                    % (fs / N)) if (fs / N) > 0.1 * f0 else ""
            Rs = ("∞" if not np.isfinite(ph_st["R"])
                  else "%.3g" % ph_st["R"])
            self.howe_info.configure(
                text="N=%d   Δf=%.1f Hz   %s\nP_H = %.3g W"
                     "（正体积 %.2e / 负体积 %.2e m³）\n"
                     "∫P⁺=%.3g  ∫P⁻=%.3g  ∫|P|=%.3g W   R=%s\n"
                     "主导项 %s = %.3g W%s"
                     % (N, fs / N, src, ints["PH"], pos_a, neg_a,
                        ph_st["pos"], ph_st["neg"], ph_st["abs"], Rs,
                        dom, ints[dom], warn))
            if warn:
                self._say(warn.strip(), clear=False)
            self._say("Howe 完成：P_H = %.3g W（∫P⁺=%.3g，∫P⁻=%.3g，"
                      "∫|P|=%.3g W，R=%s），主导 %s = %.3g W，用时 %.1f s"
                      % (ints["PH"], ph_st["pos"], ph_st["neg"],
                         ph_st["abs"], Rs, dom, ints[dom],
                         time.time() - t0), clear=False)
            self._busy_off()
            self.show_howe()
        except Exception:
            self._busy_off()
            tb = traceback.format_exc(limit=4)
            self._say("Howe 失败：\n" + tb, clear=False)
            messagebox.showerror("Howe 失败", tb)

    def _howe_axes(self):
        h = self.howe
        GU, GV = np.meshgrid(h["gu"], h["gv"])
        return GU, GV

    def _howe_instant(self, phase_deg):
        """一个声相位上的瞬时声功率 P_H(t)（f0 带通 + 时均）。"""
        h = self.howe
        e = np.exp(1j * np.deg2rad(float(phase_deg)))
        u = np.real(h["u_hat"] * e)
        v = np.real(h["v_hat"] * e)
        w = np.real(h["what"] * e)
        ua = np.real(h["ua"] * e)
        va = np.real(h["va"] * e)
        W = h["om0"] + w
        U = h["U0"] + u
        V = h["V0"] + v
        return h["rho0"] * (W * V * ua - W * U * va)

    def _howe_inst_lim(self):
        vmin = _fnum(self.howe_cmin.get(), None)
        vmax = _fnum(self.howe_cmax.get(), None)
        if vmin is not None and vmax is not None and vmax > vmin:
            return vmin, vmax
        if self._howe_inst_a is None:
            a = 1e-12
            for ph in range(0, 360, 45):
                zz = self._howe_instant(ph)[self.howe["valid"]]
                if zz.size:
                    a = max(a, float(np.percentile(np.abs(zz), 99.5)))
            self._howe_inst_a = a
        a = self._howe_inst_a
        return -a, a

    def _howe_slider(self, _v=None):
        try:
            self.howe_ph_lbl.configure(text="%.0f°" % float(self.howe_phase.get()))
        except Exception:
            pass
        if self.howe is None or not bool(self.howe_inst.get()):
            return
        if self._howe_view != "inst" or self._howe_im is None:
            self._draw_howe()
            return
        self._howe_show_phase(float(self.howe_phase.get()))

    def _howe_show_phase(self, ph):
        h = self.howe
        Z = self._howe_instant(ph)
        Zm = np.where(h["valid"], Z, np.nan)
        self._howe_im.set_data(Zm)
        integ = float(np.nansum(Z[h["valid"]]) * h["dA"])
        self._howe_ax.set_title(
            "瞬时 P_H(t)  相位 %.0f°   f0=%.1f Hz   N=%d   %s   "
            "∫P_H(t)dV = %.3g W"
            % (ph, h["f0"], h["N"], h["src"], integ),
            color=INK1, fontsize=10, loc="left")
        self.can_h.draw_idle()

    def howe_play(self):
        if self._howe_playing:
            self._howe_pause()
            return
        if self.howe is None:
            messagebox.showinfo("提示", "先计算 Howe 声功率。")
            return
        if not bool(self.howe_inst.get()):
            self.howe_inst.set(True)
            self._draw_howe()
        self._howe_playing = True
        try:
            self.howe_play_btn.configure(text="暂停")
        except Exception:
            pass
        self._howe_tick()

    def _howe_pause(self):
        self._howe_playing = False
        try:
            self.howe_play_btn.configure(text="播放")
        except Exception:
            pass
        if self._howe_job is not None:
            try:
                self.after_cancel(self._howe_job)
            except Exception:
                pass
            self._howe_job = None

    def _howe_tick(self):
        if not self._howe_playing:
            return
        step = max(1.0, _fnum(self.howe_step.get(), 10) or 10)
        ph = (float(self.howe_phase.get()) + step) % 360.0
        self.howe_phase.set(ph)
        self._howe_slider()
        fps = max(1, int(_fnum(self.howe_fps.get(), 8) or 8))
        self._howe_job = self.after(int(1000 / fps), self._howe_tick)

    def _draw_howe(self):
        fig, canvas = self.fig_h, self.can_h
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fig.clear()
        h = self.howe
        self._howe_im = None
        if h is None:
            fig.text(0.5, 0.5, "在 z 平面计算 Howe 声功率后显示",
                     ha="center", va="center", color=MUTED, fontsize=12)
            self._howe_view = None
            canvas.draw_idle()
            return
        inst = bool(self.howe_inst.get()) if hasattr(self, "howe_inst") \
            else False
        if inst:
            ph = float(self.howe_phase.get())
            Z = self._howe_instant(ph)
            vmin, vmax = self._howe_inst_lim()
            key = "P_H(t) 相位 %.0f°" % ph
            integ = float(np.nansum(Z[h["valid"]]) * h["dA"])
            title = ("Howe 瞬时 P_H(t)   相位 %.0f°   f0=%.1f Hz   N=%d   "
                     "%s   ∫P_H(t)dV = %.3g W"
                     % (ph, h["f0"], h["N"], h["src"], integ))
            self._howe_view = "inst"
        else:
            key = self.howe_var.get()
            Z = h["H"].get(key)
            if Z is None:
                return
            vmin = _fnum(self.howe_cmin.get(), None)
            vmax = _fnum(self.howe_cmax.get(), None)
            if vmin is None or vmax is None or vmax <= vmin:
                zz = np.asarray(Z)[h["valid"]]
                a = float(np.percentile(np.abs(zz), 99.5)) if zz.size else 1.0
                a = max(a, 1e-12)
                vmin, vmax = -a, a
            title = ("Howe 声功率 %s   f0=%.1f Hz   N=%d   %s   "
                     "∫P_H dV = %.3g W"
                     % (key, h["f0"], h["N"], h["src"], h["ints"]["PH"]))
            self._howe_view = key
        cmap = LinearSegmentedColormap.from_list(
            "bwo", ["#2a78d6", SURF, "#eb6834"], N=256)
        ax = fig.add_axes([0.20, 0.10, 0.52, 0.80])
        Zm = np.where(h["valid"], Z, np.nan)
        im = ax.imshow(Zm, origin="lower",
                       extent=(h["gu"][0] * 1e3, h["gu"][-1] * 1e3,
                               h["gv"][0] * 1e3, h["gv"][-1] * 1e3),
                       cmap=cmap, vmin=vmin, vmax=vmax, aspect="equal",
                       interpolation="bilinear")
        cax = fig.add_axes([0.755, 0.10, 0.016, 0.80])
        cb = fig.colorbar(im, cax=cax)
        cb.set_label(("P_H(t)  [W/m³]（正=源，负=汇）" if inst
                      else "%s  [W/m³]（正=源，负=汇）" % key),
                     color=INK2, fontsize=8.5)
        cb.ax.tick_params(colors=MUTED, labelsize=7, length=2)
        cb.outline.set_visible(False)
        ax.set_xlabel("x [mm]", color=INK2)
        ax.set_ylabel("y [mm]", color=INK2)
        ax.set_aspect("equal", adjustable="box")
        ax.set_facecolor(SURF)
        self._style(ax)
        if inst:
            ax.set_title(title, color=INK1, fontsize=10, loc="left")
        else:
            fig.suptitle(title, color=INK1, fontsize=10, x=0.01, ha="left")
        self._howe_im = im
        self._howe_ax = ax
        canvas.draw_idle()

    def save_howe_csv(self):
        if self.howe is None:
            messagebox.showinfo("提示", "先计算 Howe 声功率。")
            return
        h = self.howe
        GU, GV = self._howe_axes()
        keys = ("P11", "P12", "P21", "P22", "P1", "P2", "PH")
        p = filedialog.asksaveasfilename(
            title="保存 Howe 声功率 CSV", defaultextension=".csv",
            initialfile=self._default_name("csv"),
            initialdir=self.out_var.get().strip() or os.getcwd(),
            filetypes=[("CSV", "*.csv")])
        if not p:
            return
        try:
            idx = h["valid"]
            cols = [GU[idx], GV[idx], np.full(idx.sum(), h["pos"])]
            hdr = ["x_m", "y_m", "z_m"]
            for k in keys:
                cols.append(np.asarray(h["H"][k])[idx])
                hdr.append(k)
            with open(p, "w", encoding="utf-8", newline="\n") as fh:
                fh.write("# Howe acoustic power | f0=%.4f Hz | rho0=%.4g | "
                         "c0=%.4g | span=%.4g m | N=%d | pa=%s | "
                         "unit=W/m3 (positive=source)\n"
                         % (h["f0"], h["rho0"], h["c0"], h["span"],
                            h["N"], h["src"]))
                fh.write("# integrals [W]: term  pos  neg  abs  net  R=abs/|net|\n")
                for k in keys:
                    st = howe_integrals(np.asarray(h["H"][k])[idx], h["dA"])
                    rr = ("inf" if not np.isfinite(st["R"])
                          else "%.6g" % st["R"])
                    fh.write("# %-4s  %+.6g  %+.6g  %.6g  %+.6g  %s\n"
                             % (k, st["pos"], st["neg"], st["abs"],
                                st["net"], rr))
                fh.write(",".join(hdr) + "\n")
                np.savetxt(fh, np.column_stack(cols), delimiter=",",
                           fmt="%.7g")
            self._say("已保存 %s（%d 点）" % (p, int(idx.sum())), clear=False)
        except Exception:
            tb = traceback.format_exc(limit=3)
            self._say("CSV 导出失败：\n" + tb, clear=False)
            messagebox.showerror("导出失败", tb)

    def save_howe_vtu(self):
        if self.howe is None:
            messagebox.showinfo("提示", "先计算 Howe 声功率。")
            return
        h = self.howe
        GU, GV = self._howe_axes()
        p = filedialog.asksaveasfilename(
            title="保存 Howe 声功率 VTU", defaultextension=".vtu",
            initialfile=self._default_name("vtu"),
            initialdir=self.out_var.get().strip() or os.getcwd(),
            filetypes=[("VTU", "*.vtu")])
        if not p:
            return
        try:
            xyz = np.column_stack([GU.ravel(), GV.ravel(),
                                   np.full(GU.size, h["pos"])])
            tris = self._grid_tris(h["gu"], h["gv"], h["valid"])
            fields = {k: np.asarray(h["H"][k]).ravel()
                      for k in ("P11", "P12", "P21", "P22",
                                "P1", "P2", "PH")}
            n, m = write_vtu(p, xyz, fields, tris)
            self._say("已保存 %s（%d 点，%d 三角）" % (p, n, m), clear=False)
        except Exception:
            tb = traceback.format_exc(limit=3)
            self._say("VTU 导出失败：\n" + tb, clear=False)
            messagebox.showerror("导出失败", tb)

    # ============================================================ 导出
    def _active_mode(self):
        return self.nb.index(self.nb.select())

    def _active_gs(self):
        m = self._active_mode()
        if m == 1:
            return self.gs_s
        if m in (2, 3, 4):
            return None
        return self.gs_i

    def _active_fig(self):
        m = self._active_mode()
        if m == 1:
            return self.fig_s
        if m == 2:
            return self.fig_m
        if m == 3:
            return self.fig_a
        if m == 4:
            return self.fig_h
        return self.fig_i

    def _name_modal(self, ext):
        res = self.modal
        if res is None:
            return "modal." + ext
        p = _fnum(self.pos_var.get(), 0.0)
        tag = "%s%+.1fmm" % (AXIS_NAME[res.gs.axis], p)
        if res.method == "SPOD":
            base = "SPOD_%s_f%.1f_r%d" % (res.var, res.freqs[res.freq_index],
                                          res.rank_index + 1)
        else:
            base = "%s_%s_mode%d" % (res.method, res.var, res.mode_index + 1)
        return "%s_%s.%s" % (base, tag, ext)

    def _default_name(self, ext):
        if self._active_mode() == 4:
            p = _fnum(self.pos_var.get(), 0.0)
            key = self.howe_var.get() if hasattr(self, "howe_var") else "PH"
            return "Howe_%s_z%+.1fmm.%s" % (key, p, ext)
        if self._active_mode() == 3:
            return self._name_anim(ext)
        if self._active_mode() == 2:
            return self._name_modal(ext)
        p = _fnum(self.pos_var.get(), 0.0)
        axis = int(self.axis_var.get())
        tag = "%s%+.1fmm" % (AXIS_NAME[axis], p)
        if self._active_mode() == 1:
            n = self._tke_info["n"] if self._tke_info else 0
            base = "TKE_N%d" % n
        else:
            base = os.path.splitext(self.meta.name)[0] if self.meta else "slice"
        return "%s_%s.%s" % (base, tag, ext)

    def save_png(self):
        mode = self._active_mode()
        if mode == 4:
            if self.howe is None:
                messagebox.showinfo("提示", "当前页还没有 Howe 结果。")
                return
        elif mode == 3:
            if self.anim is None:
                messagebox.showinfo("提示", "当前页还没有动画。")
                return
        elif mode == 2:
            if self.modal is None:
                messagebox.showinfo("提示", "当前页还没有模态结果。")
                return
        elif self._active_gs() is None:
            messagebox.showinfo("提示", "当前页还没有结果。")
            return
        p = filedialog.asksaveasfilename(
            title="保存截面图", defaultextension=".png",
            initialfile=self._default_name("png"),
            initialdir=self.out_var.get().strip() or os.getcwd(),
            filetypes=[("PNG", "*.png"), ("PDF", "*.pdf"), ("SVG", "*.svg")])
        if not p:
            return
        self._active_fig().savefig(p, dpi=170, facecolor=SURF,
                                   bbox_inches="tight")
        self._say("已保存 %s" % p, clear=False)

    def save_csv(self):
        mode = self._active_mode()
        if mode == 4:
            self.save_howe_csv()
            return
        if mode == 3:
            if self.anim is None:
                messagebox.showinfo("提示", "当前页还没有动画。")
                return
            os.makedirs(self.out_var.get().strip() or ".", exist_ok=True)
            p = filedialog.asksaveasfilename(
                title="保存当前动画帧 CSV", defaultextension=".csv",
                initialfile=self._default_name("csv"),
                initialdir=self.out_var.get().strip() or os.getcwd(),
                filetypes=[("CSV", "*.csv")])
            if not p:
                return
            try:
                self._write_frame_csv(p)
                self._say("已保存 %s" % p, clear=False)
            except Exception:
                tb = traceback.format_exc(limit=3)
                self._say("CSV 导出失败：\n" + tb, clear=False)
                messagebox.showerror("导出失败", tb)
            return
        if mode == 2:
            if self.modal is None:
                messagebox.showinfo("提示", "当前页还没有模态结果。")
                return
            os.makedirs(self.out_var.get().strip() or ".", exist_ok=True)
            p = filedialog.asksaveasfilename(
                title="保存当前模态 CSV", defaultextension=".csv",
                initialfile=self._default_name("csv"),
                initialdir=self.out_var.get().strip() or os.getcwd(),
                filetypes=[("CSV", "*.csv")])
            if not p:
                return
            try:
                self._write_modal_csv(p, self.modal)
                self._say("已保存 %s" % p, clear=False)
            except Exception:
                tb = traceback.format_exc(limit=3)
                self._say("CSV 导出失败：\n" + tb, clear=False)
                messagebox.showerror("导出失败", tb)
            return
        gs = self._active_gs()
        if gs is None:
            messagebox.showinfo("提示", "当前页还没有结果。")
            return
        os.makedirs(self.out_var.get().strip() or ".", exist_ok=True)
        p = filedialog.asksaveasfilename(
            title="保存截面 CSV", defaultextension=".csv",
            initialfile=self._default_name("csv"),
            initialdir=self.out_var.get().strip() or os.getcwd(),
            filetypes=[("CSV", "*.csv")])
        if not p:
            return
        try:
            n = self._write_csv(p, gs, tke=(mode == 1))
            self._say("已保存 %s（%d 行）" % (p, n), clear=False)
        except Exception:
            tb = traceback.format_exc(limit=3)
            self._say("CSV 导出失败：\n" + tb, clear=False)
            messagebox.showerror("导出失败", tb)

    def save_vtu(self):
        mode = self._active_mode()
        if mode == 4:
            self.save_howe_vtu()
            return
        if mode == 3:
            if self.anim is None:
                messagebox.showinfo("提示", "当前页还没有动画。")
                return
            os.makedirs(self.out_var.get().strip() or ".", exist_ok=True)
            p = filedialog.asksaveasfilename(
                title="保存当前动画帧 VTU", defaultextension=".vtu",
                initialfile=self._default_name("vtu"),
                initialdir=self.out_var.get().strip() or os.getcwd(),
                filetypes=[("VTU", "*.vtu")])
            if not p:
                return
            try:
                self._write_frame_vtu(p)
                self._say("已保存 %s" % p, clear=False)
            except Exception:
                tb = traceback.format_exc(limit=3)
                self._say("VTU 导出失败：\n" + tb, clear=False)
                messagebox.showerror("导出失败", tb)
            return
        if mode == 2:
            if self.modal is None:
                messagebox.showinfo("提示", "当前页还没有模态结果。")
                return
            os.makedirs(self.out_var.get().strip() or ".", exist_ok=True)
            p = filedialog.asksaveasfilename(
                title="保存当前模态 VTU", defaultextension=".vtu",
                initialfile=self._default_name("vtu"),
                initialdir=self.out_var.get().strip() or os.getcwd(),
                filetypes=[("VTU", "*.vtu")])
            if not p:
                return
            try:
                self._write_modal_vtu(p, self.modal)
                self._say("已保存 %s" % p, clear=False)
            except Exception:
                tb = traceback.format_exc(limit=3)
                self._say("VTU 导出失败：\n" + tb, clear=False)
                messagebox.showerror("导出失败", tb)
            return
        gs = self._active_gs()
        if gs is None:
            messagebox.showinfo("提示", "当前页还没有结果。")
            return
        os.makedirs(self.out_var.get().strip() or ".", exist_ok=True)
        p = filedialog.asksaveasfilename(
            title="保存截面 VTU", defaultextension=".vtu",
            initialfile=self._default_name("vtu"),
            initialdir=self.out_var.get().strip() or os.getcwd(),
            filetypes=[("VTU", "*.vtu")])
        if not p:
            return
        try:
            n, m = write_vtu(p, gs.raw_xyz, gs.raw_fields, gs.tris)
            self._say("已保存 %s（%d 点，%d 三角面）" % (p, n, m), clear=False)
        except Exception:
            tb = traceback.format_exc(limit=3)
            self._say("VTU 导出失败：\n" + tb, clear=False)
            messagebox.showerror("导出失败", tb)

    def save_tecplot(self):
        """当前页 → Tecplot ASCII 有序区（I=nx, J=ny, K=1, BLOCK）。

        瞬时/统计页写出该页全部可用场（统计页即 TKE、u/v/w 均值与 RMS 等），
        模态页写 real/imag/abs/phase，动画页写当前帧，Howe 页写四项与 P_H。
        """
        mode = self._active_mode()
        try:
            if mode == 4:
                if self.howe is None:
                    messagebox.showinfo("提示", "当前页还没有 Howe 结果。")
                    return
                h = self.howe
                GU, GV = self._howe_axes()
                keys = ("P11", "P12", "P21", "P22", "P1", "P2", "PH")
                fields = {k: np.where(h["valid"],
                                      np.asarray(h["H"][k], float), np.nan)
                          for k in keys}
                X3, Y3 = GU, GV
                Z3 = np.full(GU.shape, float(h["pos"]))
                title = ("Howe | f0=%.2f Hz | rho0=%.4g | c0=%.4g | "
                         "span=%.4g m | N=%d | %s | plane z=%.2f mm"
                         % (h["f0"], h["rho0"], h["c0"], h["span"],
                            h["N"], h["src"], h["pos"] * 1e3))
                zone = "Howe z=%+.2f mm" % (h["pos"] * 1e3)
                stime = None
            elif mode == 3:
                if self.anim is None:
                    messagebox.showinfo("提示", "当前页还没有动画。")
                    return
                a = self.anim
                i = self._anim_index
                gs = a["gs0"]
                Z = np.array(a["frames"][i], float, copy=True)
                Z[~a["valid"]] = np.nan
                X3, Y3, Z3 = gs.X3, gs.Y3, gs.Z3
                fields = {a["var"]: Z}
                title = ("animation | %s | var=%s | t=%.6f s | frame %d/%d"
                         " | plane %s=%.2f mm | smooth=%.2f mm"
                         % (a["source"], a["var"], a["times"][i], i + 1,
                            len(a["frames"]), AXIS_NAME[gs.axis],
                            gs.pos * 1e3, a["smooth"]))
                zone = "%s frame %d" % (a["source"], i + 1)
                stime = float(a["times"][i])
            elif mode == 2:
                if self.modal is None:
                    messagebox.showinfo("提示", "当前页还没有模态结果。")
                    return
                res = self.modal
                gs = res.gs
                fields = {c: res.mode_grid(c)[0]
                          for c in ("real", "imag", "abs", "phase")}
                label = res.current_mode()[1]
                X3, Y3, Z3 = gs.X3, gs.Y3, gs.Z3
                title = ("%s | var=%s | plane %s=%.2f mm | %s"
                         % (res.method, res.var, AXIS_NAME[gs.axis],
                            gs.pos * 1e3, label))
                zone = "%s %s" % (res.method, res.var)
                stime = None
            else:
                gs = self._active_gs()
                if gs is None:
                    messagebox.showinfo("提示", "当前页还没有结果。")
                    return
                Zs = gs.smooth(self._smooth_mm())
                fields = {k: np.asarray(Zs[k], float)
                          for k in FIELD_KEYS if k in Zs}
                X3, Y3, Z3 = gs.X3, gs.Y3, gs.Z3
                if mode == 1:
                    info = self._tke_info or {}
                    title = ("TKE time average | N=%d | t=%.6f..%.6f s | "
                             "plane %s=%.2f mm | smooth=%.2f mm"
                             % (info.get("n", 0), info.get("t0", np.nan),
                                info.get("t1", np.nan), AXIS_NAME[gs.axis],
                                gs.pos * 1e3, self._smooth_mm()))
                    zone = "TKE N=%d" % info.get("n", 0)
                else:
                    t = (self.meta.t if self.meta is not None
                         and self.meta.t is not None else np.nan)
                    title = ("%s | t=%.6f s | plane %s=%.2f mm | "
                             "dz=+-%.2f mm | smooth=%.2f mm"
                             % (self.meta.name if self.meta else "slice", t,
                                AXIS_NAME[gs.axis], gs.pos * 1e3,
                                gs.h * 1e3, self._smooth_mm()))
                    zone = "%s %+.2f mm" % (AXIS_NAME[gs.axis],
                                            gs.pos * 1e3)
                stime = self.meta.t if self.meta else None
        except Exception:
            tb = traceback.format_exc(limit=3)
            self._say("Tecplot 导出失败：\n" + tb, clear=False)
            messagebox.showerror("导出失败", tb)
            return

        p = filedialog.asksaveasfilename(
            title="保存 Tecplot ASCII 数据", defaultextension=".dat",
            initialfile=self._default_name("dat"),
            initialdir=self.out_var.get().strip() or os.getcwd(),
            filetypes=[("Tecplot ASCII", "*.dat"), ("所有文件", "*.*")])
        if not p:
            return
        try:
            info = write_tecplot(p, X3, Y3, Z3, fields, title, zone, stime)
            geo = ("有序区" if info["kind"] == "ordered" else "三角单元区")
            extra = ("，%d 个三角单元" % info["ncells"]
                     if info["ncells"] else "")
            self._say("已保存 %s（Tecplot %s：%d 个有效点%s，%d 个场）"
                      % (p, geo, info["npts"], extra, info["nvar"]),
                      clear=False)
        except Exception:
            tb = traceback.format_exc(limit=3)
            self._say("Tecplot 导出失败：\n" + tb, clear=False)
            messagebox.showerror("导出失败", tb)

    def _write_modal_csv(self, path, res):
        gs = res.gs
        comps = {}
        for c in ("real", "imag", "abs", "phase"):
            Z, _ = res.mode_grid(c)
            comps[c] = Z.ravel()
        cols = [gs.X3.ravel(), gs.Y3.ravel(), gs.Z3.ravel(),
                comps["real"], comps["imag"], comps["abs"], comps["phase"]]
        hdr = ["x_m", "y_m", "z_m", "real", "imag", "abs", "phase"]
        label = res.current_mode()[1]
        head = ("# PyFR modal | %s | var=%s | plane %s=%.6g m | %s\n"
                % (res.method, res.var, AXIS_NAME[gs.axis], gs.pos, label))
        with open(path, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(head)
            fh.write(",".join(hdr) + "\n")
            np.savetxt(fh, np.column_stack(cols), delimiter=",",
                       fmt="%.7g", comments="")
        return len(cols[0])

    def _write_modal_vtu(self, path, res):
        gs = res.gs
        fields = {}
        for c in ("real", "imag", "abs", "phase"):
            Z, _ = res.mode_grid(c)
            fields[c] = Z.ravel()
        xyz = np.column_stack([gs.X3.ravel(), gs.Y3.ravel(), gs.Z3.ravel()])
        tris = self._grid_tris(gs.gu, gs.gv, res.valid)
        return write_vtu(path, xyz, fields, tris)

    def save_modal_spectrum(self):
        if self.modal is None:
            messagebox.showinfo("提示", "先计算模态。")
            return
        os.makedirs(self.out_var.get().strip() or ".", exist_ok=True)
        p = filedialog.asksaveasfilename(
            title="保存模态谱 CSV", defaultextension=".csv",
            initialfile=self._name_modal("spectrum.csv"),
            initialdir=self.out_var.get().strip() or os.getcwd(),
            filetypes=[("CSV", "*.csv")])
        if not p:
            return
        res = self.modal
        try:
            if res.method == "POD":
                data = np.column_stack([np.arange(1, res.nm + 1), res.eig,
                                        res.energy * 100.0])
                hdr = "mode,eigenvalue,energy_percent"
            elif res.method == "DMD":
                data = np.column_stack([
                    np.arange(1, res.nm + 1), res.eig.real, res.eig.imag,
                    np.abs(res.eig), res.freq, res.growth, res.amp.real,
                    res.amp.imag, np.abs(res.amp)])
                hdr = ("mode,eig_real,eig_imag,eig_abs,freq_Hz,growth_1s,"
                       "amp_real,amp_imag,amp_abs")
            else:
                rows = []
                for k, f in enumerate(res.freqs):
                    for r in range(res.nm):
                        rows.append((f, r + 1, res.eig[k, r]))
                data = np.asarray(rows)
                hdr = "freq_Hz,rank,eigenvalue"
            cpath = None
            if res.method == "POD":
                cpath = os.path.splitext(p)[0] + "_coeff.csv"
                cd = np.column_stack([res.times, res.coeff.T])
                chdr = ("t_s," + ",".join("a_mode%d" % (i + 1)
                                          for i in range(res.nm)))
                np.savetxt(cpath, cd, delimiter=",", header=chdr, comments="",
                           fmt="%.7g")
            np.savetxt(p, data, delimiter=",", header=hdr, comments="",
                       fmt="%.7g")
            self._say("已保存 %s%s" % (p, (" 和 " + cpath) if cpath else ""),
                      clear=False)
        except Exception:
            tb = traceback.format_exc(limit=3)
            self._say("模态谱导出失败：\n" + tb, clear=False)
            messagebox.showerror("导出失败", tb)

    def save_mode_phase_tecplot(self):
        """当前复模态 → 0°–315° 八个相位的 Tecplot 多 zone 文件。

        每个相位写 Re(φ e^{iθ}) = Reφ·cosθ − Imφ·sinθ，即该模态在
        该相位上的瞬时场。SPOD/DMD 的 zone 带 SOLUTIONTIME 和 STRANDID=1，
        可在 Tecplot 里直接按时间播放 8 个相位。
        """
        if self.modal is None:
            messagebox.showinfo("提示", "先计算模态。")
            return
        res = self.modal
        if res.method == "POD":
            messagebox.showinfo(
                "提示", "POD 是实模态，相位没有物理意义；\n"
                        "8 相位导出请用 SPOD 或 DMD 的复模态。")
            return
        gs = res.gs
        try:
            a = np.asarray(res.mode_grid("real")[0], float)
            b = np.asarray(res.mode_grid("imag")[0], float)
        except Exception:
            tb = traceback.format_exc(limit=3)
            self._say("相位导出失败：\n" + tb, clear=False)
            messagebox.showerror("导出失败", tb)
            return

        if res.method == "SPOD":
            f = float(res.freqs[res.freq_index])
            label = ("SPOD | %s | f=%.3f Hz | rank %d/%d"
                     % (res.var, f, res.rank_index + 1, res.nm))
            base = "SPOD_%s_f%.1f_r%d" % (res.var, f, res.rank_index + 1)
        else:
            f = float(res.freq[res.mode_index])
            label = ("DMD | %s | mode %d/%d | f=%.3f Hz"
                     % (res.var, res.mode_index + 1, res.nm, f))
            base = "DMD_%s_mode%d" % (res.var, res.mode_index + 1)

        zones = []
        for deg in np.arange(0.0, 360.0, 45.0):
            th = np.deg2rad(deg)
            Z = a * np.cos(th) - b * np.sin(th)
            st = None
            if np.isfinite(f) and f != 0.0:
                st = (deg / 360.0) / f          # θ = 2π f t
            zones.append({"name": "phase %03d deg" % int(round(deg)),
                          "fields": {res.var: Z},
                          "solution_time": st, "strand_id": 1})

        tag = "%s%+.1fmm" % (AXIS_NAME[gs.axis], gs.pos * 1e3)
        title = ("%s | plane %s=%.2f mm | 8 phases, Re(phi*exp(i*theta))"
                 % (label, AXIS_NAME[gs.axis], gs.pos * 1e3))
        p = filedialog.asksaveasfilename(
            title="保存模态 8 相位 Tecplot", defaultextension=".dat",
            initialfile="%s_%s_phase8.dat" % (base, tag),
            initialdir=self.out_var.get().strip() or os.getcwd(),
            filetypes=[("Tecplot ASCII", "*.dat"), ("所有文件", "*.*")])
        if not p:
            return
        try:
            info = write_tecplot_zones(p, gs.X3, gs.Y3, gs.Z3, zones, title)
            extra = ("，%d 个三角单元" % info["ncells"]
                     if info["ncells"] else "")
            self._say("已保存 %s（%s，%d 个相位 zone，%d 个有效点%s）"
                      % (p, res.method, info["nzones"], info["npts"], extra),
                      clear=False)
        except Exception:
            tb = traceback.format_exc(limit=3)
            self._say("相位导出失败：\n" + tb, clear=False)
            messagebox.showerror("导出失败", tb)

    def save_spod_lambda_convergence(self):
        """当前 SPOD 频率的 λ_i 随累计块数收敛 → CSV。"""
        res = self.modal
        if res is None or res.method != "SPOD":
            messagebox.showinfo("提示", "先在模态页计算 SPOD。")
            return
        k = int(res.freq_index)
        f = float(res.freqs[k])
        tag = "%s%+.1fmm" % (AXIS_NAME[res.gs.axis], res.gs.pos * 1e3)
        initial = "SPOD_%s_f%.3f_%s_lambda_conv.csv" % (res.var, f, tag)
        p = filedialog.asksaveasfilename(
            title="保存 SPOD λ 收敛 CSV", defaultextension=".csv",
            initialfile=initial,
            initialdir=self.out_var.get().strip() or os.getcwd(),
            filetypes=[("CSV", "*.csv")])
        if not p:
            return
        self._busy_on("SPOD λ 收敛：f=%.3f Hz…" % f)
        self.update()
        try:
            nranks = int(min(max(10, res.nm), len(res.starts)))
            out = spod_lambda_convergence(res.Xc, res.starts, res.win,
                                          res.nfft, k, nranks)
            ns, lam, tr = out["n_blocks"], out["lambda"], out["trace"]
            with open(p, "w", encoding="utf-8", newline="\n") as fh:
                fh.write("# SPOD lambda convergence | f=%.9g Hz | k=%d | "
                         "nfft=%d | dt=%.9g s | step=%d | blocks=%d | "
                         "N_snapshots=%d | ranks<=%d\n"
                         % (f, k, res.nfft, res.dt, res.step, out["nblk"],
                            res.X.shape[1], out["nm"]))
                fh.write("# C_n = (1/n) sum_{j<=n} q_j q_j^H; "
                         "lambda sorted descending; "
                         "lambda_norm = lambda / trace(C_n); "
                         "n_snapshots = nfft+(n-1)*step (covered span)\n")
                w = csv.writer(fh)
                w.writerow(["n_blocks", "n_snapshots", "t_span_ms", "f_Hz",
                            "k", "rank", "lambda", "lambda_norm",
                            "lambda_prev", "rel_change"])
                for i, n in enumerate(ns):
                    n = int(n)
                    nsnap = res.nfft + (n - 1) * res.step
                    tspan = (nsnap - 1) * res.dt * 1e3
                    for r in range(out["nm"]):
                        v = float(lam[i, r])
                        if not np.isfinite(v):      # 块数不足，该阶尚未定义
                            w.writerow([n, nsnap, "%.6g" % tspan,
                                        "%.9g" % f, k, r + 1,
                                        "", "", "", ""])
                            continue
                        vn = v / tr[i] if tr[i] > 0 else np.nan
                        if i > 0:
                            prev = float(lam[i - 1, r])
                            rel = ((v - prev) / prev
                                   if np.isfinite(prev) and prev != 0
                                   else np.nan)
                        else:
                            prev = rel = np.nan
                        w.writerow([
                            n, nsnap, "%.6g" % tspan, "%.9g" % f, k, r + 1,
                            "%.9e" % v,
                            "%.6e" % vn if np.isfinite(vn) else "",
                            "%.9e" % prev if np.isfinite(prev) else "",
                            "%.6e" % rel if np.isfinite(rel) else ""])
            self._say("已保存 %s（f=%.3f Hz，%d 个块，%d 阶，%d 行；"
                      "末块 λ=%s）"
                      % (p, f, out["nblk"], out["nm"],
                         len(ns) * out["nm"],
                         ", ".join("%.4g" % x for x in lam[-1, :])),
                      clear=False)
        except Exception:
            tb = traceback.format_exc(limit=3)
            self._say("λ 收敛导出失败：\n" + tb, clear=False)
            messagebox.showerror("导出失败", tb)
        finally:
            self._busy_off()

    def save_spod_top10_lambda(self):
        """当前 SPOD 频率 → rank 1–10 的最终 λ → CSV。"""
        res = self.modal
        if res is None or res.method != "SPOD":
            messagebox.showinfo("提示", "先在模态页计算 SPOD。")
            return
        k = int(res.freq_index)
        f = float(res.freqs[k])
        tag = "%s%+.1fmm" % (AXIS_NAME[res.gs.axis], res.gs.pos * 1e3)
        initial = "SPOD_%s_f%.3f_%s_lambda_rank10.csv" % (res.var, f, tag)
        p = filedialog.asksaveasfilename(
            title="保存 SPOD 前 10 阶 λ CSV", defaultextension=".csv",
            initialfile=initial,
            initialdir=self.out_var.get().strip() or os.getcwd(),
            filetypes=[("CSV", "*.csv")])
        if not p:
            return
        self._busy_on("SPOD λ rank1–10：f=%.3f Hz…" % f)
        self.update()
        try:
            out = spod_lambda_at(res.Xc, res.starts, res.win, res.nfft, k, 10)
            with open(p, "w", encoding="utf-8", newline="\n") as fh:
                fh.write("# SPOD lambda at frequency | f=%.9g Hz | k=%d | "
                         "nfft=%d | dt=%.9g s | blocks=%d | rank<=10\n"
                         % (f, k, res.nfft, res.dt, out["nblk"]))
                fh.write("# C = (1/nblk) sum_j q_j q_j^H; lambda sorted "
                         "descending; lambda_norm = lambda / trace(C); "
                         "lambda_percent = 100*lambda_norm\n")
                w = csv.writer(fh)
                w.writerow(["f_Hz", "k", "rank", "lambda",
                            "lambda_norm", "lambda_percent"])
                for i, v in enumerate(out["lambda"]):
                    v = float(v)
                    vn = v / out["trace"] if out["trace"] > 0 else np.nan
                    w.writerow([
                        "%.9g" % f, k, i + 1, "%.9e" % v,
                        "%.6e" % vn if np.isfinite(vn) else "",
                        "%.6f" % (100.0 * vn) if np.isfinite(vn) else ""])
            self._say("已保存 %s（f=%.3f Hz，rank 1–%d，λ=%s）"
                      % (p, f, out["nranks"],
                         ", ".join("%.4g" % x for x in out["lambda"])),
                      clear=False)
            if out["nranks"] < 10:
                mx = spod_max_nfft(res.X.shape[1],
                                   float(res.params.get("overlap", 50.0)), 10)
                hint = ("；当前重叠下块长 ≤ %d 点" % mx) if mx else ""
                msg = ("当前只有 %d 个块，最多 %d 阶%s。\n"
                       "要前 10 阶请减小 SPOD 块长或增加快照。"
                       % (out["nblk"], out["nranks"], hint))
                self._say(msg, clear=False)
                messagebox.showwarning("提示", msg)
        except Exception:
            tb = traceback.format_exc(limit=3)
            self._say("λ 导出失败：\n" + tb, clear=False)
            messagebox.showerror("导出失败", tb)
        finally:
            self._busy_off()

    def _write_csv(self, path, gs, meta=None, tke=False):
        return _write_csv_file(path, gs, meta or self.meta, self._smooth_mm(),
                               self._tke_info if tke else None)

    # ============================================================ 批量
    def batch_export(self):
        if self.gs_i is None or self.meta is None:
            messagebox.showinfo("提示", "先分析一个截面。")
            return
        sol = os.path.abspath(self.meta.path)
        folder = os.path.dirname(sol)
        files = sorted(glob.glob(os.path.join(folder, "*.pyfrs")))
        if not files:
            messagebox.showinfo("提示", "同目录下没有 .pyfrs。")
            return
        out = self.out_var.get().strip() or self._default_out()
        os.makedirs(out, exist_ok=True)
        if not messagebox.askyesno(
                "批量导出", "将处理 %d 个 .pyfrs：\n%s\n\n输出到：\n%s"
                % (len(files), folder, out)):
            return
        axis = int(self.axis_var.get())
        pos = _fnum(self.pos_var.get(), 0.0) * 1e-3
        h = max(0.01, _fnum(self.h_var.get(), 2.0)) * 1e-3
        nx = int(np.clip(_fnum(self.nx_var.get(), 400), 32, 2000))
        ny = int(np.clip(_fnum(self.ny_var.get(), 400), 32, 2000))
        method = {"3D-IDW（去纹理）": "idw", "线性": "linear",
                  "最近": "nearest"}.get(self.interp_var.get(), "idw")
        bounds = self._bounds()
        mask = bool(self.mask_var.get())
        var = self._var_key_i()
        sigma = self._smooth_mm()
        want_csv = bool(self.batch_csv.get())
        want_vtu = bool(self.batch_vtu.get())
        want_png = bool(self.batch_png.get())

        self._busy_on("批量导出：%d 个 .pyfrs…" % len(files))
        self.pbar.configure(maximum=len(files), value=0)
        ok, fail = 0, 0
        t_all = time.time()
        try:
            jobs = [dict(what="batch", path=fn, axis=axis, pos=pos, h=h,
                         bounds=bounds, grad=True, nx=nx, ny=ny,
                         method=method, mask=mask, var=var, out=out,
                         sigma=sigma, csv=want_csv, vtu=want_vtu,
                         png=want_png)
                    for fn in files]
            res = self._map_jobs(jobs)
            for fn, r in zip(files, res):
                if not r or not r.get("ok"):
                    fail += 1
                    msg = ((r or {}).get("error") or "未知错误").strip()
                    self._say("  失败 %s：%s" % (os.path.basename(fn),
                                                msg.splitlines()[-1]),
                              clear=False)
                    continue
                ok += 1
                self._say("  -> %s  (%d 点)" % (r["stem"], r["npts"]),
                          clear=False)
                if want_png and r.get("png") is not None:
                    t = r["t"] if np.isfinite(r["t"]) else None
                    self.meta = types.SimpleNamespace(name=r["name"], t=t)
                    self.gs_i = make_grid_meta(axis, pos, h, r["gu"],
                                               r["gv"], Z={var: r["png"]},
                                               masked=mask)
                    self._draw_inst()
                    self.fig_i.savefig(r["stem"] + ".png", dpi=140,
                                       facecolor=SURF, bbox_inches="tight")
            self._say("批量完成：成功 %d，失败 %d，用时 %.1f s\n输出：%s"
                      % (ok, fail, time.time() - t_all, out), clear=False)
            self._busy_off()
        except Exception:
            self._busy_off()
            tb = traceback.format_exc(limit=4)
            self._say("批量导出失败：\n" + tb, clear=False)
            messagebox.showerror("批量导出失败", tb)

    # ============================================================ 自检
    def selftest(self):
        try:
            if self.meta is None:
                self.load()
            self.axis_var.set(2)
            self._axis_changed()
            self.pos_var.set("30.00")
            self.h_var.set("2.0")
            self.nx_var.set("300")
            self.ny_var.set("300")
            self._range_cavity()
            self.var_i.set(FIELD_LABEL["p_pinf"])
            self.analyze()
            self.update()
            self.fig_i.savefig("_selftest_slice.png", dpi=120, facecolor=SURF,
                               bbox_inches="tight")
            n = self._write_csv("_selftest_slice.csv", self.gs_i, tke=False)
            nv, nm = write_vtu("_selftest_slice.vtu", self.gs_i.raw_xyz,
                               self.gs_i.raw_fields, self.gs_i.tris)
            TZ = self.gs_i.smooth(self._smooth_mm())
            tec = write_tecplot(
                "_selftest_slice.dat", self.gs_i.X3, self.gs_i.Y3,
                self.gs_i.Z3, {k: TZ[k] for k in FIELD_KEYS if k in TZ},
                title="PyFR slice selftest", zone="selftest")
            SZ = TZ["p_pinf"]
            print("SELFTEST OK  slice_points=%d  csv_rows=%d  vtu=%d pts/%d tris  "
                  "tecplot=%s %d pts/%d cells/%d fields  "
                  "p' range %.3f..%.3f Pa  smooth=%.2f mm"
                  % (self.gs_i.npts, n, nv, nm, tec["kind"], tec["npts"],
                     tec["ncells"], tec["nvar"],
                     np.nanmin(SZ), np.nanmax(SZ), self._smooth_mm()))
            if getattr(self, "_selftest_par", False):
                self._selftest_parallel()
        except Exception:
            print("SELFTEST FAILED")
            traceback.print_exc()
        finally:
            self.after(200, self.destroy)

    def _selftest_parallel(self):
        """用进程池跑几个小截面，验证打包后 multiprocessing 可用。"""
        folder = os.path.dirname(os.path.abspath(self.meta.path))
        files = sorted(glob.glob(os.path.join(folder, "*.pyfrs")))[:4]
        if len(files) < 2:
            print("SELFTEST-PAR SKIP（需要至少 2 个 .pyfrs）")
            return
        n = self._nproc(len(files))
        t0 = time.time()
        jobs = [dict(what="field", path=f, axis=2, pos=0.030, h=0.002,
                     bounds=None, grad=False, nx=120, ny=120,
                     method="idw", mask=True, var="p_pinf")
                for f in files]
        res = self._map_jobs(jobs)
        ok = sum(1 for r in res if r and r.get("ok"))
        shape = next((np.shape(r["Z"]) for r in res
                      if r and r.get("ok")), None)
        err = next((r.get("error") for r in res
                    if r and not r.get("ok")), None)
        print("SELFTEST-PAR %s  workers=%d files=%d ok=%d shape=%s  %.1fs"
              % ("OK" if ok == len(files) else "PARTIAL", n, len(files), ok,
                 shape, time.time() - t0))
        if err:
            print(err)


# ---------------------------------------------------------------- 入口
def main():
    try:
        mp.freeze_support()      # 打包成 exe 后进程池需要
    except Exception:
        pass
    argv = [a for a in sys.argv[1:]]
    selftest = "--selftest" in argv or "--selftest-par" in argv
    par = "--selftest-par" in argv
    argv = [a for a in argv if a not in ("--selftest", "--selftest-par")]
    sol = argv[0] if argv else None
    mesh = argv[1] if len(argv) > 1 else None

    here = app_dir()
    if not sol:
        cands = sorted(glob.glob(os.path.join(here, "*.pyfrs")))
        if not cands:
            cands = sorted(glob.glob(os.path.join(os.getcwd(), "*.pyfrs")))
        sol = cands[0] if cands else None
    if sol and not mesh:
        mesh = find_mesh_for(sol)

    app = App(sol, mesh, autoload=not selftest)
    app._selftest_par = par
    if selftest:
        app.after(400, app.selftest)
    app.mainloop()


if __name__ == "__main__":
    main()
