# -*- coding: utf-8 -*-
"""PyFRSlice 纯计算核心（从 slice/pyfr_slice_gui.py 抽取，无 Tk/matplotlib）。

PyFRMesh / PyFRSolution / Slice / GriddedSlice / ModalResult / Howe 四项 /
VTU-CSV 写出 / 进程池；Suite 切片页与 suite_engine 共用。
"""

import atexit
import configparser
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
        # onefile 冻结版里 wait=False 会留下空闲 worker，父进程/启动器
        # 因此不退出；这里显式终止已无任务的 worker。
        try:
            procs = list(getattr(p, "_processes", {}).values())
            for pr in procs:
                if pr.is_alive():
                    pr.terminate()
            for pr in procs:
                try:
                    pr.join(timeout=1.0)
                except Exception:
                    pass
            # 让 ProcessPoolExecutor 的管理线程/队列也退出；否则冻结版
            # 主进程会一直停在退出阶段。
            p.shutdown(wait=True, cancel_futures=True)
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


def _spod_mode(X, starts, win, nfft, k, nmodes):
    """给定频率序号 k，重算该频率的 SPOD 模态（节省内存）。

    返回 (Phi, w, V)：Phi 各列按 sqrt(λ) 归一，V 是 CSD 的特征向量
    （块系数矩阵 Q = Phi·diag(sqrt(λ))·Vᴴ，时域重构要用到 V）。
    """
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
        return ("%s  %s   N=%d   dt=%.6g s   T=%.3f ms   dt 抖动 %.2f%%"
                % (self.method, self.var, n, self.dt, span,
                   100.0 * self.dt_jitter))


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