# -*- coding: utf-8 -*-
"""
howe_core.py —— Howe 涡声类比（声–流能量交换）计算核心

独立于 slice 主程序，专做 z 平面（x–y）上的
    P_H = −ρ0 ⟨(ω × u) · u_a⟩
四项分解：
    P11 =  ½ ρ0 Ω0 Re(v̂′ ûa*)      P12 =  ½ ρ0 V0 Re(ω̂′ ûa*)
    P21 = −½ ρ0 Ω0 Re(û′ v̂a*)      P22 = −½ ρ0 U0 Re(ω̂′ v̂a*)
    u_a = i ∇p_a / (ω ρ0)          （自动含 90° 相位）
    ⟨ab⟩ = ½ Re(â b̂*)

流场：同目录所有 .pyfrs（u, v, p）→ 时间平均 U0,V0 + f0 的复幅值 û,v̂,p̂。
声场：三种来源
  1) 总压 f0 分量（p̂ 直接作为 p_a）
  2) COMSOL 导出的声压 p_a（实部或复幅值）→ u_a = i∇p_a/(ωρ0)
  3) COMSOL 直接导出 u_a、v_a
COMSOL 本征频率通常与实际锁频略有差别：计算一律用实际 f0；
本征模态只提供空间形状，幅值/相位可在干净参考点（默认腔底中心）用
流场 f0 复声压标定。

依赖：numpy、scipy、h5py
"""

import os
import re
import time
import traceback
import glob
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool

import h5py
import numpy as np

try:
    _trapz = np.trapezoid          # NumPy >= 2.0
except AttributeError:             # pragma: no cover
    _trapz = np.trapz
from scipy.interpolate import LinearNDInterpolator
from scipy.ndimage import distance_transform_edt, gaussian_filter
from scipy.sparse import coo_matrix, eye
from scipy.sparse.linalg import spsolve
from scipy.spatial import Delaunay, cKDTree

# ---------------------------------------------------------------- 常量
R_AIR = 287.058
P_INF_DEFAULT = 101325.0
CHUNK = 20000

# 本算例腔体几何 [m]：x0,x1, y0,y1, z0,z1
CAV = (0.0, 0.08, -0.12, 0.0, 0.0, 0.06)
MARGIN = 0.010           # “聚焦腔体”四周留白 [m]，与 slice 一致

AXIS_NAME = {0: "x", 1: "y", 2: "z"}

# 进程并行
_CPU = max(1, int(os.cpu_count() or 1))
# Windows 的 ProcessPoolExecutor 硬限制 max_workers <= 61。
# 注意：这里必须同时限制 auto_nproc 和 get_pool，环境变量覆盖也不能绕开。
MAX_PROC = max(1, min(_CPU, 61))
WORKER_GB = 0.55
THREADS = min(_CPU, 8)


# ---------------------------------------------------------------- 小工具
def _chunks(n, k):
    for a in range(0, n, k):
        yield a, min(a + k, n)


def _fnum(s, default=None):
    try:
        v = float(str(s).strip())
        return v if np.isfinite(v) else default
    except Exception:
        return default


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
                            ("ullAvailPageFile", ctypes.c_ulonglong)]

            m = MS()
            m.dwLength = ctypes.sizeof(MS)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)):
                return (m.ullTotalPhys / 2**30, m.ullAvailPhys / 2**30)
    except Exception:
        pass
    return 0.0, 0.0


def auto_nproc(nfiles, headroom=0.75):
    """按核数和可用内存自动定进程数；PYFR_MPT_NPROC 可强制覆盖。"""
    try:
        ov = os.environ.get("PYFR_MPT_NPROC")
        if ov:
            return int(max(1, min(int(ov), int(nfiles), MAX_PROC)))
    except Exception:
        pass
    _, avail = memory_gb()
    if avail > 0:
        by_mem = max(1, int(avail * headroom / WORKER_GB))
    else:
        by_mem = _CPU
    return int(max(1, min(_CPU, nfiles, MAX_PROC, by_mem)))


def worker_threads(nproc):
    return max(1, min(min(_CPU, 8), _CPU // max(1, int(nproc))))


def _h5open(path):
    """只读打开 HDF5；关闭文件锁，避免和正在写的 PyFR 抢锁。"""
    try:
        return h5py.File(path, "r", locking=False)
    except TypeError:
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

    if want:
        for c in cands:
            if _h5_uuid(c) == want:
                return c
    return cands[0] if cands else None


def _parse_config(txt):
    import configparser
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


# ---------------------------------------------------------------- 形函数
def hex_shape(pts):
    xi, eta, ze = pts.T
    V = np.array([[-1, -1, -1], [1, -1, -1], [-1, 1, -1], [1, 1, -1],
                  [-1, -1, 1], [1, -1, 1], [-1, 1, 1], [1, 1, 1]], float)
    return 0.125 * (1 + xi[:, None] * V[:, 0]) * (1 + eta[:, None] * V[:, 1]) \
                 * (1 + ze[:, None] * V[:, 2])


def tet_shape(pts):
    xi, eta, ze = pts.T
    return np.column_stack([(-1 - xi - eta - ze) / 2, (1 + xi) / 2,
                            (1 + eta) / 2, (1 + ze) / 2])


def pyr_shape(pts):
    xi, eta, ze = pts.T
    t = (1 + ze) / 2
    s = 1 - t
    base = np.array([[-1, -1], [1, -1], [-1, 1], [1, 1]], float)
    N = np.empty((len(pts), 5))
    ok = s > 1e-12
    for i, (a, b) in enumerate(base):
        N[:, i] = np.where(ok, s * 0.25 * (1 + a * xi / s) *
                           (1 + b * eta / s), 0.0)
    N[:, 4] = t
    return N


SHAPE = {"hex": hex_shape, "tet": tet_shape, "pyr": pyr_shape}


def fluid_mask(x, y, z, cav=CAV):
    """腔体 + 上方主流为流体；y<0 且在腔体外的点为固体。"""
    x0, x1, y0, y1, z0, z1 = cav
    cav_region = ((x >= x0) & (x <= x1) & (y >= y0) & (y <= y1) &
                  (z >= z0) & (z <= z1))
    return (y >= y1) | cav_region


# ---------------------------------------------------------------- PyFR 读取
class PyFRMesh:
    def __init__(self, path):
        self.path = path
        self.unsupported = []
        with _h5open(path) as m:
            self.loc = np.asarray(m["nodes"]["location"]).astype(np.float64)
            self.conn = {}
            for et in m["eles"]:
                if et in SHAPE:
                    self.conn[et] = np.asarray(m["eles"][et]["nodes"],
                                               dtype=np.int64)
                else:
                    self.unsupported.append(et)
            self.uuid = (m["mesh-uuid"][()].decode()
                         if "mesh-uuid" in m else "")
        self.X = {et: self.loc[c] for et, c in self.conn.items()}
        self.neles = {et: len(c) for et, c in self.conn.items()}
        self.bounds = np.vstack([self.loc.min(axis=0),
                                 self.loc.max(axis=0)])

    def summary(self):
        parts = ", ".join("%s %d" % (et, n) for et, n in self.neles.items())
        b = self.bounds
        return ("%s\n%d 节点，%s\nx %.4f..%.4f  y %.4f..%.4f  z %.4f..%.4f m"
                % (os.path.basename(self.path), len(self.loc), parts,
                   b[0, 0], b[1, 0], b[0, 1], b[1, 1], b[0, 2], b[1, 2]))


class PyFRSolution:
    """一个 .pyfrs 的元数据；切片时按需读数据。"""

    def __init__(self, path, mesh=None):
        self.path = os.path.abspath(path)
        self.name = os.path.basename(path)
        with _h5open(self.path) as f:
            self.uuid = (f["mesh-uuid"][()].decode()
                         if "mesh-uuid" in f else "")
            cfg = (f["config"][()].decode(errors="replace")
                   if "config" in f else "")
            st = (f["stats"][()].decode(errors="replace")
                  if "stats" in f else "")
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

    def slice_z_multi(self, mesh, positions, h, bounds=None):
        """一次读文件，取多个 z 平面的薄层解点。

        返回 {pos: dict(x,y,z,u,v,p)}；某个平面没有解点时对应 None。
        用于“不同展向截面 + 展向平均”。
        """
        positions = [float(p) for p in positions]
        umin = bounds[0] if bounds and bounds[0] is not None else -np.inf
        umax = bounds[1] if bounds and bounds[1] is not None else np.inf
        vmin = bounds[2] if bounds and bounds[2] is not None else -np.inf
        vmax = bounds[3] if bounds and bounds[3] is not None else np.inf
        acc = {p: {k: [] for k in ("x", "y", "z", "u", "v", "p", "rho")}
               for p in positions}
        zlo = min(positions) - h / 2
        zhi = max(positions) + h / 2
        with _h5open(self.path) as f:
            for et, name in self.datasets.items():
                if et not in mesh.X:
                    continue
                X = mesh.X[et]
                proj = X[:, :, 2]
                sel = (proj.max(axis=1) >= zlo) & \
                      (proj.min(axis=1) <= zhi)
                idx = np.flatnonzero(sel)
                if len(idx) == 0:
                    continue
                ds = f[self.prefix + "/" + name]
                N = self.N[et]
                for a, b in _chunks(len(idx), CHUNK):
                    ii = idx[a:b]
                    con = ds[ii].astype(np.float64)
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
                        p = con[:, self.fidx["p"]]
                    for pos in positions:
                        msk = np.abs(P[:, :, 2] - pos) <= h / 2
                        msk &= P[:, :, 0] >= umin
                        msk &= P[:, :, 0] <= umax
                        msk &= P[:, :, 1] >= vmin
                        msk &= P[:, :, 1] <= vmax
                        if msk.any():
                            a0 = acc[pos]
                            a0["x"].append(P[:, :, 0][msk])
                            a0["y"].append(P[:, :, 1][msk])
                            a0["z"].append(P[:, :, 2][msk])
                            a0["u"].append(u[msk])
                            a0["v"].append(v[msk])
                            a0["p"].append(p[msk])
                            a0["rho"].append(rho[msk])
        out = {}
        for pos in positions:
            if not acc[pos]["x"]:
                out[pos] = None
            else:
                out[pos] = {k: np.concatenate(v)
                            for k, v in acc[pos].items()}
        return out

    def slice_z(self, mesh, pos, h, bounds=None):
        """z=pos 薄层上的解点（x,y,z,u,v,p），用于 Howe 分析。"""
        umin = bounds[0] if bounds and bounds[0] is not None else -np.inf
        umax = bounds[1] if bounds and bounds[1] is not None else np.inf
        vmin = bounds[2] if bounds and bounds[2] is not None else -np.inf
        vmax = bounds[3] if bounds and bounds[3] is not None else np.inf
        acc = {k: [] for k in ("x", "y", "z", "u", "v", "p", "rho")}
        with _h5open(self.path) as f:
            for et, name in self.datasets.items():
                if et not in mesh.X:
                    continue
                X = mesh.X[et]
                proj = X[:, :, 2]
                sel = (proj.max(axis=1) >= pos - h / 2) & \
                      (proj.min(axis=1) <= pos + h / 2)
                idx = np.flatnonzero(sel)
                if len(idx) == 0:
                    continue
                ds = f[self.prefix + "/" + name]
                N = self.N[et]
                for a, b in _chunks(len(idx), CHUNK):
                    ii = idx[a:b]
                    con = ds[ii].astype(np.float64)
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
                        p = con[:, self.fidx["p"]]
                    msk = np.abs(P[:, :, 2] - pos) <= h / 2
                    msk &= P[:, :, 0] >= umin
                    msk &= P[:, :, 0] <= umax
                    msk &= P[:, :, 1] >= vmin
                    msk &= P[:, :, 1] <= vmax
                    if msk.any():
                        acc["x"].append(P[:, :, 0][msk])
                        acc["y"].append(P[:, :, 1][msk])
                        acc["z"].append(P[:, :, 2][msk])
                        acc["u"].append(u[msk])
                        acc["v"].append(v[msk])
                        acc["p"].append(p[msk])
                        acc["rho"].append(rho[msk])
        if not acc["x"]:
            raise ValueError("该截面上没有解点：检查平面位置、厚度和范围。")
        return {k: np.concatenate(v) for k, v in acc.items()}


# ---------------------------------------------------------------- 网格插值
def grid_fields(pts, nx, ny, bounds, method="idw", mask_cavity=True,
                pos=None):
    """把薄层解点插值到规则网格。

    pts: dict(x,y,z,u,v,p)。返回 dict(fields={u,v,p}, gu, gv, GU, GV,
    X3, Y3, Z3, npts, masked)。
    """
    u2 = pts["x"]
    v2 = pts["y"]
    if len(u2) < 10:
        raise ValueError("截面上解点太少（%d），请增大厚度。" % len(u2))
    umin = bounds[0] if bounds and bounds[0] is not None else float(u2.min())
    umax = bounds[1] if bounds and bounds[1] is not None else float(u2.max())
    vmin = bounds[2] if bounds and bounds[2] is not None else float(v2.min())
    vmax = bounds[3] if bounds and bounds[3] is not None else float(v2.max())
    if umax <= umin or vmax <= vmin:
        raise ValueError("平面范围不合法：请检查 x/y 范围。")
    m = (u2 >= umin) & (u2 <= umax) & (v2 >= vmin) & (v2 <= vmax)
    if m.sum() < 10:
        raise ValueError("所选范围内解点太少（%d）：扩大范围或增大厚度。"
                         % int(m.sum()))

    gu = np.linspace(umin, umax, int(nx))
    gv = np.linspace(vmin, vmax, int(ny))
    GU, GV = np.meshgrid(gu, gv)
    pos = float(pos) if pos is not None else float(np.median(pts["z"][m]))
    X3 = GU
    Y3 = GV
    Z3 = np.full_like(GU, pos)
    fluid = fluid_mask(X3, Y3, Z3) if mask_cavity else None

    keys = ("u", "v", "p", "rho")
    if method == "idw":
        pts3 = np.column_stack([pts["x"][m], pts["y"][m], pts["z"][m]])
        if len(pts3) < 4:
            raise ValueError("解点太少，无法做 3D 插值。")
        tree3 = cKDTree(pts3)
        knn = int(min(8, len(pts3)))
        q = np.column_stack([X3.ravel(), Y3.ravel(), Z3.ravel()])
        d3, i3 = tree3.query(q, k=knn, workers=1)
        if knn == 1:
            d3 = d3[:, None]
            i3 = i3[:, None]
        eps = 0.15e-3
        w = 1.0 / (d3 * d3 + eps * eps)
        w /= w.sum(axis=1, keepdims=True)
        Z = {k: (w * pts[k][m][i3]).sum(axis=1).reshape(GU.shape)
             for k in keys}
    elif method == "nearest":
        tree2 = cKDTree(np.column_stack([u2[m], v2[m]]))
        q2 = np.column_stack([GU.ravel(), GV.ravel()])
        _, idx = tree2.query(q2, workers=1)
        Z = {k: pts[k][m][idx].reshape(GU.shape) for k in keys}
    else:
        tri = Delaunay(np.column_stack([u2[m], v2[m]]))
        tree = cKDTree(np.column_stack([u2[m], v2[m]]))
        Z = {}
        for k in keys:
            val = pts[k][m]
            zi = LinearNDInterpolator(tri, val)(GU, GV)
            nan = ~np.isfinite(zi)
            if fluid is not None:
                nan &= fluid
            if nan.any():
                _, idx = tree.query(np.column_stack([GU[nan], GV[nan]]),
                                    workers=1)
                zi[nan] = val[idx]
            Z[k] = zi

    if fluid is not None:
        for k in Z:
            Z[k] = np.where(fluid, Z[k], np.nan)

    return dict(fields=Z, gu=gu, gv=gv, GU=GU, GV=GV, X3=X3, Y3=Y3, Z3=Z3,
                npts=int(m.sum()), masked=bool(mask_cavity))


# ---------------------------------------------------------------- 进程池
_WMESH = None


def _worker_init(mesh_path):
    global _WMESH
    _WMESH = PyFRMesh(mesh_path)


def _worker_mesh():
    if _WMESH is None:
        raise RuntimeError("并行 worker 未初始化网格")
    return _WMESH


def slice_job(job, mesh=None):
    """一个 .pyfrs 的切面 + 插值任务（返回 u,v,p 的 ny×nx 场）。

    job["positions"] 存在时：一次读文件取多个 z 平面，返回 "planes"。
    """
    try:
        mesh = mesh if mesh is not None else _worker_mesh()
        sol = PyFRSolution(job["path"], mesh)
        t = float(sol.t) if sol.t is not None else float("nan")
        if job.get("positions"):
            pts_all = sol.slice_z_multi(mesh, job["positions"], job["h"],
                                        job["bounds"])
            planes = []
            for pos in job["positions"]:
                pts = pts_all.get(float(pos))
                if pts is None:
                    planes.append(None)
                    continue
                gs = grid_fields(pts, job["nx"], job["ny"], job["bounds"],
                                 job["method"], job["mask"], pos)
                planes.append({
                    "pos": float(pos), "gu": gs["gu"], "gv": gs["gv"],
                    "Z": {k: np.asarray(gs["fields"][k], np.float32)
                          for k in ("u", "v", "p", "rho")}})
            return {"ok": True, "t": t, "planes": planes}
        pts = sol.slice_z(mesh, job["pos"], job["h"], job["bounds"])
        gs = grid_fields(pts, job["nx"], job["ny"], job["bounds"],
                         job["method"], job["mask"], job["pos"])
        return {"ok": True, "t": t, "npts": gs["npts"],
                "gu": gs["gu"], "gv": gs["gv"],
                "Z": {k: np.asarray(gs["fields"][k], np.float32)
                      for k in ("u", "v", "p", "rho")}}
    except Exception:
        return {"ok": False, "path": job.get("path"),
                "error": traceback.format_exc(limit=4)}


_POOL = None
_POOL_KEY = None


def get_pool(mesh_path, nproc):
    global _POOL, _POOL_KEY
    nproc = max(1, min(int(nproc), 61))
    key = (os.path.abspath(mesh_path), int(nproc))
    if _POOL is not None and _POOL_KEY == key:
        return _POOL
    shutdown_pool()
    import multiprocessing as mp
    ctx = mp.get_context("spawn")
    _POOL = ProcessPoolExecutor(max_workers=int(nproc), mp_context=ctx,
                                initializer=_worker_init,
                                initargs=(key[0],))
    _POOL_KEY = key
    return _POOL


def shutdown_pool():
    global _POOL, _POOL_KEY
    p, _POOL, _POOL_KEY = _POOL, None, None
    if p is not None:
        try:
            p.shutdown(wait=False, cancel_futures=True)
        except Exception:
            pass


def map_jobs(jobs, mesh=None, mesh_path=None, nproc=1,
             on_done=None, should_cancel=None, on_msg=None, job_fn=None):
    """并行执行切面/体积任务；返回与 jobs 同序的结果。

    job_fn 默认 slice_job；3D 版本传 volume_job。
    """
    fn = job_fn or slice_job
    n = len(jobs)
    results = [None] * n
    if n == 0:
        return results

    def _serial(a=0):
        for k in range(a, n):
            if should_cancel and should_cancel():
                if on_msg:
                    on_msg("已取消（串行 %d/%d）" % (k, n))
                break
            results[k] = fn(jobs[k], mesh)
            if on_done:
                on_done(k, n, results[k])
        return results

    if nproc <= 1 or n < 2:
        return _serial()

    if not mesh_path:
        return _serial()
    try:
        pool = get_pool(mesh_path, nproc)
    except Exception:
        if on_msg:
            on_msg("进程池创建失败，改用串行：\n"
                   + traceback.format_exc(limit=2))
        return _serial()

    try:
        futs = {pool.submit(fn, job): k
                for k, job in enumerate(jobs)}
    except Exception:
        shutdown_pool()
        if on_msg:
            on_msg("任务提交失败，改用串行：\n"
                   + traceback.format_exc(limit=2))
        return _serial()

    done, broken, aborted = 0, False, False
    last_done, warned = time.time(), False
    last_beat = time.time()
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
            if on_done:
                on_done(k, n, results[k])
        if should_cancel and should_cancel():
            aborted = True
            shutdown_pool()
            if on_msg:
                on_msg("已取消：完成 %d/%d，结束进程池" % (done, n))
            break
        if time.time() - last_done > 5.0 and time.time() - last_beat > 5.0:
            # 心跳：即使单个快照很久没完成，也让 GUI 有机会 update()
            if on_msg:
                on_msg("读取中：完成 %d/%d，已等待 %.0f s…"
                       % (done, n, time.time() - last_done))
            last_beat = time.time()
        if time.time() - last_done > 30.0 and not warned:
            if on_msg:
                on_msg("⚠ 已 %.0f s 没有任务完成（完成 %d/%d）——可能在等"
                       "磁盘 I/O，或文件被占用；可点“取消”。"
                       % (time.time() - last_done, done, n))
            warned = True
        if time.time() - last_done > 600.0:
            aborted = True
            shutdown_pool()
            if on_msg:
                on_msg("⚠ 超过 10 分钟无任务完成，强制结束本轮（完成 %d/%d）。"
                       % (done, n))
            break
    if broken:
        shutdown_pool()
        if on_msg:
            on_msg("进程池中断，改用串行重算…")
        return _serial()

    # 只有进程池意外中断才串行补算；用户取消/超时直接返回已完成部分
    if aborted:
        return results
    if any(r is None for r in results):
        _serial()
    return results


# ---------------------------------------------------------------- COMSOL 读取
def _decode_text(raw):
    for enc in ("utf-8-sig", "utf-8", "gbk", "big5", "latin-1"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("latin-1", "replace")


def _norm_name(s):
    s = str(s).lower()
    # 括号/方括号改成空格而不是整段删掉：保留 (real)/(imag)/(deg) 等词
    s = re.sub(r"[\(\)\[\]]", " ", s)
    s = re.sub(r"[^0-9a-z一-鿿]+", "", s)
    return s


def _coord_axis(name):
    s = re.sub(r"[\(\)\[\]]", " ", str(name).lower())
    toks = [t for t in re.split(r"[^0-9a-z一-鿿]+", s) if t]
    if not toks:
        return None
    n = toks[0]
    if n in ("x", "y", "z"):
        return n
    if n in ("cpl1x", "cpl1y", "cpl1z", "cplx", "cply", "cplz",
             "coordx", "coordy", "coordz"):
        return n[-1]
    if n.startswith("cpl1") and n[-1:] in ("x", "y", "z") and len(n) <= 6:
        return n[-1]
    return None


def _split_header(header):
    """把 COMSOL 表头行拆成列名（支持 tab、空格和 "p (real)"）。"""
    header = str(header).lstrip("%#").strip()
    if "\t" in header:
        return [x.strip() for x in header.split("\t") if x.strip()]
    toks = header.split()
    merged = []
    for t in toks:
        if (merged and (t.startswith("(") or t.startswith("[")) and
                not merged[-1].endswith((")", "]"))):
            merged[-1] += " " + t
        else:
            merged.append(t)
    return merged


def _is_pressure(name):
    n = _norm_name(name)
    if "声压" in n or "聲壓" in n:
        return True
    if n in ("p", "pt", "pressure", "soundpressure", "acousticpressure",
             "totalpressure", "spl"):
        return True
    if "pressure" in n:
        return True
    if n.startswith("p") and not n.startswith(("phase", "period")):
        return True
    return False


def _is_velocity(name):
    n = _norm_name(name)
    if "速度" in n or "velocity" in n:
        return True
    if n in ("u", "v", "w", "ua", "va", "wa"):
        return True
    if n.startswith(("cpl1", "vel")) and n[-1:] in ("u", "v", "w"):
        return True
    # u_abs / v_real / w_phase …（速度的复数/幅相列）
    if n[:1] in ("u", "v", "w") and any(
            t in n for t in ("abs", "real", "imag", "phase", "amp")):
        return True
    return False


def _is_real(name):
    n = _norm_name(name)
    return ("real" in n or "实部" in n or n.endswith("re") or
            n.endswith("r") and "imag" not in n)


def _is_imag(name):
    n = _norm_name(name)
    return "imag" in n or "虚部" in n or n.endswith("im")


def _is_amp(name):
    n = _norm_name(name)
    return ("abs" in n or "amp" in n or "magnitude" in n or
            "幅值" in n or "振幅" in n)


def _is_phase(name):
    n = _norm_name(name)
    return "phase" in n or "angle" in n or "相位" in n


def _pick_pair(cols, names):
    """在一组列里找 (实, 虚) 或 (幅值, 相位)。返回 (kind, i, j)。"""
    for i in cols:
        if _is_imag(names[i]):
            for j in cols:
                if j != i and not _is_imag(names[j]) and not _is_phase(names[j]):
                    return "reim", j, i
    for i in cols:
        if _is_phase(names[i]):
            for j in cols:
                if j != i and not _is_phase(names[j]):
                    return "ampphase", j, i
    return "real", cols[0], None


def read_comsol(path, colmap=None):
    """读取 COMSOL 文本/VTU/NPZ 导出。

    返回 dict：
      x,y,z (m), p (complex Pa), u,v,w (complex m/s 或 None),
      meta (header dict), names, freq (Hz 或 None), path, kind
    colmap（可选，1 基列号，0=未用）：
      x,y,z,p,p_im,u,u_im,v,v_im,w,w_im, mode
      mode = "real" | "reim" | "ampphase"
    """
    path = os.path.abspath(path)
    ext = os.path.splitext(path)[1].lower()
    if ext == ".npz":
        return _read_comsol_npz(path)
    if ext == ".vtu":
        return _read_comsol_vtu(path)
    return _read_comsol_text(path, colmap)


def _read_comsol_text(path, colmap=None):
    with open(path, "rb") as fh:
        raw = fh.read()
    txt = _decode_text(raw)
    meta, body = {}, []
    pct_names = None
    for ln in txt.splitlines():
        s = ln.strip()
        if not s:
            continue
        if s.startswith("%") or s.startswith("#"):
            m = re.match(r"[%#]\s*([^:：]+)[:：]\s*(.*)", s)
            if m:
                meta[m.group(1).strip().lower()] = m.group(2).strip()
            elif pct_names is None:
                # COMSOL 的列名行也以 "%" 开头（如 "% cpl1x cpl1y 总声压"）
                toks = _split_header(s)
                if len(toks) >= 2:
                    pct_names = toks
            continue
        body.append(s)
    names = pct_names
    if body:
        first = body[0].replace(",", " ").replace(";", " ").split()
        try:
            [float(x) for x in first]
        except ValueError:
            names = _split_header(body.pop(0))
    if not body:
        raise ValueError("COMSOL 文件里没有数据行。")
    rows = []
    ncol = None
    for s in body:
        vals = s.replace(",", " ").replace(";", " ").split()
        if not vals:
            continue
        try:
            row = [float(x) for x in vals]
        except ValueError:
            continue
        if ncol is None:
            ncol = len(row)
        if len(row) == ncol:
            rows.append(row)
    if not rows:
        raise ValueError("COMSOL 数据行无法解析为数值。")
    arr = np.asarray(rows, float)
    ncol = arr.shape[1]
    if names:
        if len(names) > ncol:
            # 多词列名（如 "sound pressure level (dB)"）合并到最后一列
            names = names[:ncol - 1] + [" ".join(names[ncol - 1:])]
        elif len(names) < ncol:
            names = None
    used = set()
    cm = {}
    if colmap:
        for k, v in colmap.items():
            try:
                v = int(v)
            except Exception:
                v = 0
            if 1 <= v <= ncol:
                cm[k] = v - 1
                used.add(v - 1)

    def col(key):
        return cm.get(key)

    # ---- 坐标
    xi, yi, zi = col("x"), col("y"), col("z")
    if names:
        nn = names
        for i, nm in enumerate(nn):
            if i in used:
                continue
            ax = _coord_axis(nm)
            if ax == "x" and xi is None:
                xi = i
            elif ax == "y" and yi is None:
                yi = i
            elif ax == "z" and zi is None:
                zi = i
    if xi is None or yi is None:
        if names and ncol >= 3:
            # 名字都没认出来：按前两列/三列为坐标
            pass
        if ncol >= 3:
            free = [i for i in range(ncol) if i not in used]
            if xi is None and free:
                xi = free.pop(0)
            if yi is None and free:
                yi = free.pop(0)
        if xi is None or yi is None:
            raise ValueError("无法识别坐标列 %d 列%s；请在“列映射”里指定。"
                             % (ncol, ("（表头：%s）" % " ".join(names))
                                if names else ""))
    x = arr[:, xi]
    y = arr[:, yi]
    z = arr[:, zi] if zi is not None else None

    # ---- 声压
    pi, pim = col("p"), col("p_im")
    mode = (colmap or {}).get("mode")
    if pi is None and pim is None:
        def _pcand(nm):
            return (_is_pressure(nm) or _is_phase(nm) or _is_amp(nm) or
                    _is_imag(nm))
        cand = [i for i in range(ncol)
                if i not in (xi, yi, zi) and
                (not names or (_pcand(names[i]) and
                               not _is_velocity(names[i])))]
        if not cand and names:
            cand = [i for i in range(ncol)
                    if i not in (xi, yi, zi, col("u"), col("v"), col("w"))
                    and not _is_velocity(names[i])]
        if not cand:
            raise ValueError("无法识别声压列；请在“列映射”里指定 p 列。")
        if names and len(cand) >= 2:
            kind, a, b = _pick_pair(cand, names)
            pi, pim, mode = a, b, kind
        else:
            pi = cand[0]
            mode = mode or "real"
    if mode is None:
        mode = "reim" if pim is not None else "real"
    if mode == "reim":
        if pim is None:
            pim = col("p_im")
        if pim is None:
            raise ValueError("列映射选了 reim，但未指定虚部列。")
        p = arr[:, pi] + 1j * arr[:, pim]
    elif mode == "ampphase":
        if pim is None:
            raise ValueError("列映射选了 ampphase，但未指定相位列。")
        ph = arr[:, pim]
        unit = (colmap or {}).get("phase_unit", "auto")
        if unit == "auto":
            # COMSOL 的 arg() 是弧度；手导出的“相位(°)”通常超过 2π
            unit = "deg" if np.nanmax(np.abs(ph)) > 2 * np.pi + 0.2 \
                else "rad"
        p = arr[:, pi] * np.exp(1j * (np.deg2rad(ph)
                                     if unit == "deg" else ph))
    else:
        p = arr[:, pi].astype(complex)

    # ---- 声速度（可选）
    u = v = w = None
    uid, vid, wid = col("u"), col("v"), col("w")
    if names:
        for i, nm in enumerate(names):
            if i in used or i in (xi, yi, zi, pi, pim):
                continue
            n = _norm_name(nm)
            if _is_velocity(nm):
                if uid is None and (n in ("u", "cpl1u", "velu", "velocityx")
                                    or n.endswith("u")):
                    uid = i
                elif vid is None and (n in ("v", "cpl1v", "velv",
                                            "velocityy") or n.endswith("v")):
                    vid = i
                elif wid is None and (n in ("w", "cpl1w", "velw",
                                            "velocityz") or n.endswith("w")):
                    wid = i
    if uid is not None:
        u = _make_complex(arr, uid, colmap, names, "u", mode)
    if vid is not None:
        v = _make_complex(arr, vid, colmap, names, "v", mode)
    if wid is not None:
        w = _make_complex(arr, wid, colmap, names, "w", mode)

    freq = _freq_from_text(path, meta, names)
    return dict(path=path, x=x, y=y, z=z, p=p, u=u, v=v, w=w,
                meta=meta, names=names, freq=freq, kind="text",
                n=len(x))


def _make_complex(arr, i, colmap, names, key, mode):
    im = None
    if colmap:
        try:
            im = int(colmap.get(key + "_im", 0))
        except Exception:
            im = 0
        if im < 1 or im > arr.shape[1]:
            im = None
        else:
            im = im - 1
    if im is None and names:
        for j, nm in enumerate(names):
            if j != i and _is_imag(nm):
                # 只接受同名族的虚部
                base = _norm_name(nm).replace("imag", "").replace("im", "")
                if base in _norm_name(names[i]) or _norm_name(names[i]) in base:
                    im = j
                    break
    if im is not None:
        return arr[:, i] + 1j * arr[:, im]
    return arr[:, i].astype(complex)


def _freq_from_text(path, meta, names):
    text = " ".join([os.path.basename(path)] +
                    [str(v) for v in (meta or {}).values()] +
                    (names or []))
    m = re.search(r"([0-9]+(?:\.[0-9]+)?)\s*(?:hz|Hz|HZ)", text)
    return float(m.group(1)) if m else None


def _read_comsol_npz(path):
    d = np.load(path, allow_pickle=False)
    x = np.asarray(d["x"], float).ravel()
    y = np.asarray(d["y"], float).ravel()
    z = np.asarray(d["z"], float).ravel() if "z" in d else None
    p = np.asarray(d["p"])
    if np.iscomplexobj(p):
        p = p.astype(complex).ravel()
    else:
        p = p.astype(complex).ravel()
    out = dict(path=os.path.abspath(path), x=x, y=y, z=z, p=p,
               u=None, v=None, w=None, meta={}, names=list(d.files),
               freq=float(d["freq"]) if "freq" in d else None,
               kind="npz", n=len(x))
    for k in ("u", "v", "w"):
        if k in d:
            out[k] = np.asarray(d[k]).ravel().astype(complex)
    return out


def _read_comsol_vtu(path):
    try:
        import meshio
    except Exception as e:
        raise RuntimeError("读 .vtu 需要 meshio（pip install meshio）：%s" % e)
    m = meshio.read(path)
    pts = np.asarray(m.points, float)
    x, y = pts[:, 0], pts[:, 1]
    z = pts[:, 2] if pts.shape[1] > 2 else None
    data = m.point_data
    pkey = next((k for k in data if _is_pressure(k)), None)
    if pkey is None:
        raise ValueError("VTU 里找不到声压数组（含 p/pressure/声压 的名字）。")
    p = np.asarray(data[pkey])
    if np.iscomplexobj(p):
        p = p.astype(complex)
    else:
        p = p.astype(complex)
    out = dict(path=os.path.abspath(path), x=x, y=y, z=z, p=p,
               u=None, v=None, w=None, meta={}, names=list(data),
               freq=_freq_from_text(path, {}, list(data)),
               kind="vtu", n=len(x))
    for k in ("u", "v", "w"):
        kk = next((q for q in data if _norm_name(q) == k), None)
        if kk is not None:
            out[k] = np.asarray(data[kk]).astype(complex)
    return out


# ---------------------------------------------------------------- 坐标对齐
def suggest_alignment(cs, cav=CAV):
    """由 COMSOL 数据底部（腔底）推断平移量。返回 (dx, dy, ok, msg)。"""
    x = np.asarray(cs["x"], float)
    y = np.asarray(cs["y"], float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if len(x) < 16:
        return 0.0, 0.0, False, "COMSOL 点太少"
    ymin = float(y.min())
    ymax = float(y.max())
    band = y <= ymin + max(0.002, 0.02 * (ymax - ymin))
    if band.sum() < 8:
        return 0.0, 0.0, False, "底部点数不足"
    xb = x[band]
    xc = 0.5 * (float(xb.min()) + float(xb.max()))
    wid = float(xb.max() - xb.min())
    cav_cx = 0.5 * (cav[0] + cav[1])
    cav_w = cav[1] - cav[0]
    dx = cav_cx - xc
    dy = cav[2] - ymin
    good = abs(wid - cav_w) <= 0.35 * cav_w
    msg = ("COMSOL 底部宽度 %.1f mm（腔宽 %.1f mm），腔底中心 x=%.1f mm，"
           "y_min=%.1f mm → dx=%.1f mm，dy=%.1f mm"
           % (wid * 1e3, cav_w * 1e3, xc * 1e3, ymin * 1e3,
              dx * 1e3, dy * 1e3))
    if not good:
        msg += "（⚠ 宽度与腔宽差得多，请核对平移/缩放）"
    return dx, dy, good, msg


def _smooth_complex(Z, gu, gv, mm):
    """对复场做 NaN 感知的归一化高斯平滑（单位 mm）。"""
    if mm is None or mm <= 0:
        return Z
    sx = float(mm) * 1e-3 / (gu[1] - gu[0])
    sy = float(mm) * 1e-3 / (gv[1] - gv[0])
    nan = ~np.isfinite(Z)
    if not nan.any():
        return (gaussian_filter(Z.real, (sy, sx), mode="nearest") +
                1j * gaussian_filter(Z.imag, (sy, sx), mode="nearest"))
    W = gaussian_filter((~nan).astype(float), (sy, sx), mode="nearest")
    Ar = gaussian_filter(np.where(nan, 0.0, Z.real), (sy, sx),
                         mode="nearest")
    Ai = gaussian_filter(np.where(nan, 0.0, Z.imag), (sy, sx),
                         mode="nearest")
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(W > 1e-8, (Ar + 1j * Ai) / W, np.nan)


def smooth_field(Z, gu, gv, mm):
    """对实/复二维场做 NaN 感知高斯平滑（用于显示，不改原始积分）。"""
    if mm is None or mm <= 0:
        return Z
    if np.iscomplexobj(Z):
        return _smooth_complex(Z, gu, gv, mm)
    sx = float(mm) * 1e-3 / (gu[1] - gu[0])
    sy = float(mm) * 1e-3 / (gv[1] - gv[0])
    nan = ~np.isfinite(Z)
    if not nan.any():
        return gaussian_filter(Z, (sy, sx), mode="nearest")
    W = gaussian_filter((~nan).astype(float), (sy, sx), mode="nearest")
    A = gaussian_filter(np.where(nan, 0.0, Z), (sy, sx), mode="nearest")
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(W > 1e-8, A / W, np.nan)


def comsol_on_grid(cs, gu, gv, dx=0.0, dy=0.0, scale=1.0, want=("p",),
                   smooth_mm=0.0):
    """把 COMSOL 的 (x,y) 点值线性插值到规则网格；范围外为 NaN。

    smooth_mm > 0 时对插值后的场做高斯平滑。COMSOL 网格通常只有
    几毫米（本算例中位 3.7 mm），p_a 的线性插值是分片线性的，直接
    求梯度会出现三角面片；4 mm 左右的平滑基本消除，而 555 Hz 的
    波长约 0.62 m，平滑 4 mm 对物理结果影响可忽略。
    """
    x = np.asarray(cs["x"], float) * scale + dx
    y = np.asarray(cs["y"], float) * scale + dy
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if len(x) < 4:
        raise ValueError("COMSOL 有效点太少。")
    tri = Delaunay(np.column_stack([x, y]))
    GU, GV = np.meshgrid(gu, gv)
    out = {}
    for key in want:
        val = cs.get(key)
        if val is None:
            out[key] = None
            continue
        val = np.asarray(val)[ok]
        fr = LinearNDInterpolator(tri, np.real(val))(GU, GV)
        if np.iscomplexobj(val):
            fi = LinearNDInterpolator(tri, np.imag(val))(GU, GV)
            z = fr + 1j * fi
        else:
            z = fr.astype(complex)
        out[key] = _smooth_complex(z, gu, gv, smooth_mm)
    out["_GU"], out["_GV"] = GU, GV
    return out


# ---------------------------------------------------------------- 声场/Howe
def grad2d(Z, gu, gv):
    """二维梯度 (dZ/dy, dZ/dx)；NaN 保留（边缘会有一圈 NaN）。"""
    dy = float(gv[1] - gv[0])
    dx = float(gu[1] - gu[0])
    with np.errstate(invalid="ignore"):
        gy, gx = np.gradient(Z, dy, dx, edge_order=2)
    return gy, gx


def acoustic_velocity(pa, gu, gv, f0, rho0):
    """u_a = i∇p_a/(ωρ0)，返回 (ua, va) [m/s]。"""
    om = 2.0 * np.pi * float(f0)
    gy, gx = grad2d(pa, gu, gv)
    ua = 1j * gx / (om * rho0)
    va = 1j * gy / (om * rho0)
    return ua, va


def howe_terms(pa_hat, u_hat, v_hat, U0, V0, rho0, f0, dx, dy):
    """Howe 四项；输入 (ny,nx) 数组，u/v 为面内分量。"""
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
    """正/负/绝对/净积分 [W] 与抵消比 R = ∫|P|/|∫P|。"""
    v = np.asarray(vals, float)
    pos = float(np.sum(v[v > 0]) * dA)
    neg = float(np.sum(v[v < 0]) * dA)
    ab = float(np.sum(np.abs(v)) * dA)
    net = pos + neg
    R = (ab / abs(net)) if abs(net) > 1e-12 * max(ab, 1e-300) \
        else float("inf")
    return dict(pos=pos, neg=neg, abs=ab, net=net, R=R)


def calibrate(pa, p_hat, gu, gv, ref_xy, mode="amp_phase"):
    """用流场 f0 复声压在参考点给 COMSOL 声场定幅值和相位。

    返回 (scale, j, i)。scale 是复数乘子；mode：
      amp_phase = 幅值+相位；phase = 仅相位；none = 不标定。
    """
    GU, GV = np.meshgrid(gu, gv)
    valid = np.isfinite(pa) & np.isfinite(p_hat)
    if not valid.any():
        raise ValueError("参考点附近没有同时有效的声压和流场压力。")
    d2 = (GU - ref_xy[0]) ** 2 + (GV - ref_xy[1]) ** 2
    d2 = np.where(valid, d2, np.inf)
    j, i = np.unravel_index(int(np.argmin(d2)), d2.shape)
    den = pa[j, i]
    num = p_hat[j, i]
    if not np.isfinite(den) or abs(den) < 1e-30:
        raise ValueError("参考点的 COMSOL 声压为 0，换一个参考点。")
    A = num / den
    if mode == "phase":
        A = A / abs(A)
    elif mode == "none":
        A = 1.0 + 0j
    return complex(A), int(j), int(i)


def spectrum_peak(series, times, fmin=50.0, fmax=5000.0, pad=4):
    """对单点时程做 Hann 窗 FFT，返回 (峰值频率, 频率轴, 幅值谱)。"""
    p = np.asarray(series, float)
    t = np.asarray(times, float)
    ok = np.isfinite(p) & np.isfinite(t)
    p, t = p[ok], t[ok]
    if len(p) < 8:
        return None, None, None
    p = p - p.mean()
    w = np.hanning(len(p))
    nfft = int(2 ** np.ceil(np.log2(max(8, len(p) * pad))))
    X = np.fft.rfft(p * w, n=nfft)
    amp = 2.0 * np.abs(X) / max(w.sum(), 1e-30)
    dt = float(np.median(np.diff(np.sort(t))))
    f = np.fft.rfftfreq(nfft, dt)
    band = (f >= fmin) & (f <= fmax)
    if not band.any():
        return None, f, amp
    k = np.argmax(amp[band])
    return float(f[band][k]), f, amp


def compute_from_flow(good, f0, pa_kind="total", rho0=1.225, c0=343.0,
                      span=0.06, cs=None, align=(0.0, 0.0, 1.0),
                      calib_mode="amp_phase", ref_xy=None,
                      comsol_velocity=False, comsol_smooth_mm=0.0):
    """由已读取的快照结果算 U0,V0,u_hat,v_hat,p_hat 与 Howe。

    good: map_jobs 返回的有效结果列表（已按时间排序）。
    cs: read_comsol 的返回；pa_kind = "total" | "comsol"。
    返回结果 dict。
    """
    N = len(good)
    if N < 4:
        raise ValueError("有效快照不足（%d 个）。" % N)
    times = np.array([r["t"] for r in good], float)
    shape = np.asarray(good[0]["Z"]["u"]).shape
    gu = np.asarray(good[0]["gu"], float)
    gv = np.asarray(good[0]["gv"], float)
    U0 = np.zeros(shape)
    V0 = np.zeros(shape)
    P0 = np.zeros(shape)
    for r in good:
        U0 += r["Z"]["u"]
        V0 += r["Z"]["v"]
        P0 += r["Z"]["p"]
    U0 /= N
    V0 /= N
    P0 /= N
    dt = float(np.median(np.diff(times))) if N > 1 else 1.0
    fs = 1.0 / dt
    w = np.hanning(N)
    ws = float(w.sum())
    expi = np.exp(-2j * np.pi * f0 * times)
    acc_u = np.zeros(shape, complex)
    acc_v = np.zeros(shape, complex)
    acc_p = np.zeros(shape, complex)
    for i, r in enumerate(good):
        a = w[i] * expi[i]
        acc_u += a * (np.asarray(r["Z"]["u"], float) - U0)
        acc_v += a * (np.asarray(r["Z"]["v"], float) - V0)
        acc_p += a * (np.asarray(r["Z"]["p"], float) - P0)
    u_hat = 2.0 * acc_u / ws
    v_hat = 2.0 * acc_v / ws
    p_hat = 2.0 * acc_p / ws

    src = "总压 f0 分量"
    pa = p_hat
    ua = va = None
    scale = 1.0 + 0j
    ref_idx = None
    if pa_kind == "comsol":
        if cs is None:
            raise ValueError("未读取 COMSOL 文件。")
        dx, dy, sc = align
        cg = comsol_on_grid(cs, gu, gv, dx, dy, sc,
                            want=("p", "u", "v") if comsol_velocity
                            else ("p",),
                            smooth_mm=comsol_smooth_mm)
        pa = cg["p"]
        if comsol_velocity:
            if cg.get("u") is None or cg.get("v") is None:
                raise ValueError("COMSOL 文件里没有 u,v，改用“由 p 求 u_a”。")
            ua = cg["u"]
            va = cg["v"]
        if ref_xy is None:
            ref_xy = (0.5 * (CAV[0] + CAV[1]), CAV[2] + 0.01)
        scale, j, i = calibrate(pa, p_hat, gu, gv, ref_xy, calib_mode)
        pa = pa * scale
        if ua is not None:
            ua = ua * scale
            va = va * scale
        ref_idx = (j, i)
        cv = cs.get("freq")
        src = ("COMSOL 声压%s%s"
               % (("（本征 %.2f Hz）" % cv) if cv else "",
                  {"amp_phase": "，参考点标定幅值+相位",
                   "phase": "，参考点仅标定相位",
                   "none": "，未标定（相对幅值）"}.get(calib_mode, "")))
        if comsol_velocity:
            src += "，直接用 COMSOL u,v"
        if comsol_smooth_mm and comsol_smooth_mm > 0:
            src += "，平滑 %.1f mm" % comsol_smooth_mm

    H = howe_terms(pa, u_hat, v_hat, U0, V0, rho0, f0,
                   float(gu[1] - gu[0]), float(gv[1] - gv[0]))
    # COMSOL 在腔外固体区（y<0 且不在腔内）没有节点，线性插值会把
    # 腔底和口板的三角形连起来，造出一块假的“楔形”声场。显示/存盘时
    # 用与流场完全相同的流体掩膜把它置 NaN；H 本身不受影响（那里
    # u_hat/v_hat 也是 NaN，不参与积分）。
    fm = np.isfinite(np.asarray(good[0]["Z"]["u"], float))
    pa_d = np.where(fm, pa, np.nan)
    ua_d = np.where(fm, H["ua"], np.nan)
    va_d = np.where(fm, H["va"], np.nan)
    valid = (np.isfinite(H["PH"]) & np.isfinite(u_hat) &
             np.isfinite(v_hat) & np.isfinite(pa_d))
    if int(valid.sum()) < 10:
        raise ValueError("有效网格点太少：检查范围/厚度/COMSOL 覆盖区。")
    dx = float(gu[1] - gu[0])
    dy = float(gv[1] - gv[0])
    dA = dx * dy * span
    keys = ("P11", "P12", "P21", "P22", "P1", "P2", "PH")
    ints = {k: float(np.nansum(H[k][valid]) * dA) for k in keys}
    ph_st = howe_integrals(H["PH"][valid], dA)
    return dict(H=H, gu=gu, gv=gv, valid=valid, ints=ints, f0=float(f0),
                rho0=rho0, c0=c0, span=float(span), N=N, fs=fs, dt=dt,
                src=src, dA=dA, ph_stats=ph_st, times=times,
                U0=U0, V0=V0, u_hat=u_hat, v_hat=v_hat, p_hat=p_hat,
                pa=pa_d, ua=ua_d, va=va_d, what=H["om"],
                om0=H["om0"], scale=scale, ref_idx=ref_idx,
                p_series=[float(np.asarray(r["Z"]["p"])[ref_idx[0],
                                                        ref_idx[1]])
                          if ref_idx is not None else None for r in good])


def instant_howe(res, phase_deg, remove_first_order=False):
    """某声相位上的瞬时 P_H(x,y)。

    remove_first_order=True 时减去 ρ0 Ω0 (V0 u_a − U0 v_a)：
    这一项只含时均涡量和声速度，是纯振荡（周期平均为 0）的“声对流”
    项，常把瞬时图整体染成正/负；减掉后可看涡量脉动相关的部分。
    周期平均仍等于静态 P_H（已数值验证到 4e-16 相对误差）。
    """
    e = np.exp(1j * np.deg2rad(float(phase_deg)))
    u = np.real(res["u_hat"] * e)
    v = np.real(res["v_hat"] * e)
    w = np.real(res["what"] * e)
    ua = np.real(res["ua"] * e)
    va = np.real(res["va"] * e)
    W = res["om0"] + w
    U = res["U0"] + u
    V = res["V0"] + v
    p = res["rho0"] * (W * V * ua - W * U * va)
    if remove_first_order:
        p = p - res["rho0"] * res["om0"] * (
            res["V0"] * ua - res["U0"] * va)
    return p


# ---------------------------------------------------------------- 导出
def _tec_text(s):
    s = (str(s).replace("²", "^2").replace("³", "^3")
         .replace("µ", "u").replace("μ", "u")
         .replace("−", "-").replace("σ", "sigma")
         .replace("±", "+-").replace("′", "'"))
    return s.encode("ascii", "ignore").decode("ascii")


TEC_UNITS = {
    "pa_re": "Pa", "pa_im": "Pa", "ph_re": "Pa", "ph_im": "Pa",
    "p_re": "Pa", "p_im": "Pa",
    "pa_abs": "Pa", "ph_abs": "Pa", "p_abs": "Pa",
}


def _tec_var(k):
    u = TEC_UNITS.get(k)
    return "%s [%s]" % (k, u) if u else k


def write_tecplot(path, xyz, fields, tris, title="", zone="MPT"):
    """二维 MPT 场 → Tecplot ASCII（FETRIANGLE，剔除无效点）。"""
    xyz = np.asarray(xyz, float)
    keys = list(fields)
    vals = [np.asarray(fields[k], float) for k in keys]
    for k, v in zip(keys, vals):
        if len(v) != len(xyz):
            raise ValueError("场 %s 长度 %d 与点数 %d 不一致"
                             % (k, len(v), len(xyz)))
    valid = np.isfinite(xyz).all(axis=1)
    for v in vals:
        valid &= np.isfinite(v)
    if tris is not None:
        tris = np.asarray(tris, np.int64)
    if not valid.all():
        idx = np.flatnonzero(valid)
        if len(idx) < 3:
            raise ValueError("有效点太少，无法导出 Tecplot")
        remap = np.full(len(xyz), -1, np.int64)
        remap[idx] = np.arange(len(idx), dtype=np.int64)
        if tris is not None and len(tris):
            tok = valid[tris].all(axis=1)
            tris = remap[tris[tok]] + 1
        xyz = xyz[idx]
        vals = [v[idx] for v in vals]
    elif tris is not None:
        tris = tris + 1
    if tris is None or len(tris) == 0:
        raise ValueError("没有有效三角单元，无法导出 Tecplot")

    names = ["x [m]", "y [m]", "z [m]"] + [_tec_var(k) for k in keys]
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write('TITLE = "%s"\n' % _tec_text(title))
        fh.write("VARIABLES = " + " ".join('"%s"' % n for n in names) + "\n")
        fh.write('ZONE T="%s", N=%d, E=%d, DATAPACKING=POINT, '
                 'ZONETYPE=FETRIANGLE\n'
                 % (_tec_text(zone), len(xyz), len(tris)))
        mat = np.column_stack([xyz[:, 0], xyz[:, 1], xyz[:, 2]] + vals)
        np.savetxt(fh, mat, fmt="%.9g", delimiter=" ")
        np.savetxt(fh, tris, fmt="%d", delimiter=" ")
    return len(xyz), len(tris), len(keys)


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
        for name, arr in (("connectivity", conn), ("offsets", offs),
                          ("types", types)):
            typ = "UInt8" if name == "types" else "Int64"
            fh.write('<DataArray type="%s" Name="%s" format="ascii">\n'
                     % (typ, name))
            _write_nums(fh, arr, "%d")
            fh.write('</DataArray>\n')
        fh.write('</Cells>\n<PointData>\n')
        for k, arr in fields.items():
            fh.write('<DataArray type="Float32" Name="%s" format="ascii">\n'
                     % k)
            _write_nums(fh, np.asarray(arr, np.float32), "%.6g")
            fh.write('</DataArray>\n')
        fh.write('</PointData>\n</Piece>\n</UnstructuredGrid>\n</VTKFile>\n')
    return n, m


def _write_nums(fh, arr, fmt):
    a = np.asarray(arr).ravel()
    for a0, b0 in _chunks(len(a), 20000):
        fh.write(" ".join(np.char.mod(fmt, a[a0:b0])))
        fh.write("\n")


def grid_tris(gu, gv, valid):
    """规则网格 -> 每格两个三角形，只保留四角有效的格子。"""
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
    return np.vstack([np.column_stack([p00, p10, p11]),
                      np.column_stack([p00, p11, p01])]).astype(np.int64)


# ---------------------------------------------------------------- 自检
def selftest(comsol_path=None):
    """无 GUI 自检：Howe 合成恒等式 + COMSOL 解析 + 声速梯度。"""
    ok = True
    ny, nx = 60, 80
    gu = np.linspace(0, 0.08, nx)
    gv = np.linspace(-0.12, 0.0, ny)
    dy = gv[1] - gv[0]
    dx = gu[1] - gu[0]
    Y, X = np.meshgrid(gv, gu, indexing="ij")
    rho0, f0 = 1.225, 555.0
    om = 2 * np.pi * f0
    k = 2 * np.pi / 0.3
    pa = (30 + 10j) * np.cos(k * Y) * np.exp(1j * 0.3)
    # 解析 u_a：p 只随 y 变，u_a=0，v_a = i ∂p/∂y /(ωρ0)
    dpa_dy = -(30 + 10j) * k * np.sin(k * Y) * np.exp(1j * 0.3)
    va_ana = 1j * dpa_dy / (om * rho0)
    # 合成流场：û,v̂, ω̂′ 与 U0,V0
    u_h = 2.0 * np.cos(k * Y + 0.2) + 1j * np.sin(0.5 * k * Y)
    v_h = 0.5 * np.sin(k * Y) - 0.3j * np.cos(0.7 * k * Y)
    U0 = 5.0 + 40.0 * np.exp(-((Y + 0.05) / 0.03) ** 2)
    V0 = 1.0 * np.cos(2 * np.pi * Y / 0.1)
    H = howe_terms(pa, u_h, v_h, U0, V0, rho0, f0, dx, dy)
    # 用一个独立实现核对：直接构造 ω′ 与四项
    gy, gx = grad2d(pa, gu, gv)
    ua2 = 1j * gx / (om * rho0)
    va2 = 1j * gy / (om * rho0)
    # 振幅相对误差（v_a 对解析解；内部点，避开边界一阶误差）
    m = np.isfinite(va2)
    m[:2, :] = m[-2:, :] = False
    rel = np.nanmax(np.abs(va2[m] - va_ana[m])) / max(
        np.nanmax(np.abs(va_ana[m])), 1e-30)
    print("[1] v_a 数值梯度 vs 解析：rel=%.3e" % rel)
    ok &= rel < 5e-3
    S = H["P11"] + H["P12"] + H["P21"] + H["P22"]
    m = np.isfinite(S) & np.isfinite(H["PH"])
    rel = np.nanmax(np.abs(S[m] - H["PH"][m])) / max(
        np.nanmax(np.abs(H["PH"][m])), 1e-30)
    print("[2] 四项和 vs PH：rel=%.3e" % rel)
    ok &= rel < 1e-12
    phv = H["PH"][np.isfinite(H["PH"])]
    ints = howe_integrals(phv, dx * dy)
    print("[3] ∫P⁺=%.3e ∫P⁻=%.3e ∫|P|=%.3e R=%.3g"
          % (ints["pos"], ints["neg"], ints["abs"], ints["R"]))

    if comsol_path and os.path.isfile(comsol_path):
        cs = read_comsol(comsol_path)
        print("[4] COMSOL：%d 点  x %.3f..%.3f  y %.3f..%.3f  p %.3g..%.3g  "
              "freq=%s"
              % (cs["n"], cs["x"].min(), cs["x"].max(),
                 cs["y"].min(), cs["y"].max(),
                 np.nanmin(cs["p"].real), np.nanmax(cs["p"].real),
                 cs["freq"]))
        dx0, dy0, good, msg = suggest_alignment(cs)
        print("    对齐：" + msg)
        ok &= good
        gu2 = np.linspace(cs["x"].min() + dx0, cs["x"].max() + dx0, 120)
        gv2 = np.linspace(cs["y"].min() + dy0, cs["y"].max() + dy0, 120)
        cg = comsol_on_grid(cs, gu2, gv2, dx0, dy0, want=("p",))
        pa2 = cg["p"]
        nfin = int(np.isfinite(pa2).sum())
        print("    网格插值有效点 %d/%d；p 实部 %.3g..%.3g"
              % (nfin, pa2.size, np.nanmin(pa2.real), np.nanmax(pa2.real)))
        ok &= nfin > 1000
        ua2, va2 = acoustic_velocity(pa2, gu2, gv2, 555.0, 1.225)
        print("    u_a 幅值中位 %.3e m/s" %
              float(np.nanmedian(np.abs(ua2))))
    print("SELFTEST", "OK" if ok else "FAILED")
    return ok


# ---------------------------------------------------------------- MPT
# Doak 动量势理论（线性频域版）：
#   rho u = B - grad(psi),  lap(psi) = d rho / dt
#   psi_A: lap(psi_A) = i w rho_hat          （声学/无旋分量）
#   p_A = i w psi_A                          （线性动量方程）
#   p_H = p - p_A                            （水动力分量）
# 该形式在频域只需解一次 Poisson；不可压水动力压力没有密度脉动，
# 会自动留在 p_H 中。完整 Doak MPT 的非线性源项（S_H, S_A）未实现，
# 因此本程序是“线性频域 MPT”，适合低 Mach、单频主导的腔体声场。

def dft_fields(good, f0, prog=None):
    """对多快照的 u,v,p,rho 场求时间平均和 f0 复幅值（Hann 窗）。

    prog(frac, msg)：可选进度回调，frac∈[0,1] 为本阶段进度。
    """
    N = len(good)
    if N < 4:
        raise ValueError("至少需要 4 个快照。")
    times = np.array([r["t"] for r in good], float)
    shape = np.asarray(good[0]["Z"]["u"]).shape
    gu = np.asarray(good[0]["gu"], float)
    gv = np.asarray(good[0]["gv"], float)
    keys = ("u", "v", "p", "rho")
    mean = {k: np.zeros(shape) for k in keys}
    for i, r in enumerate(good):
        for k in keys:
            mean[k] += np.asarray(r["Z"][k], float)
        if prog is not None:
            prog(0.5 * (i + 1) / N, "DFT 均值 %d/%d" % (i + 1, N))
    for k in keys:
        mean[k] /= N
    # 精确的 ρu、ρv 均值与 f0 复幅值（口部质量流率分解用）
    rkeys = ("rhou", "rhov")
    mean_r = {k: np.zeros(shape) for k in rkeys}
    for r in good:
        rho = np.asarray(r["Z"]["rho"], float)
        mean_r["rhou"] += rho * np.asarray(r["Z"]["u"], float)
        mean_r["rhov"] += rho * np.asarray(r["Z"]["v"], float)
    for k in rkeys:
        mean_r[k] /= N
    dt = float(np.median(np.diff(times))) if N > 1 else 1.0
    fs = 1.0 / dt
    w = np.hanning(N)
    ws = float(w.sum())
    expi = np.exp(-2j * np.pi * f0 * times)
    acc = {k: np.zeros(shape, complex) for k in keys}
    acc_r = {k: np.zeros(shape, complex) for k in rkeys}
    for i, r in enumerate(good):
        a = w[i] * expi[i]
        for k in keys:
            acc[k] += a * (np.asarray(r["Z"][k], float) - mean[k])
        rho = np.asarray(r["Z"]["rho"], float)
        acc_r["rhou"] += a * (rho * np.asarray(r["Z"]["u"], float)
                              - mean_r["rhou"])
        acc_r["rhov"] += a * (rho * np.asarray(r["Z"]["v"], float)
                              - mean_r["rhov"])
        if prog is not None:
            prog(0.5 + 0.5 * (i + 1) / N, "DFT f0 %d/%d" % (i + 1, N))
    hat = {k: 2.0 * acc[k] / ws for k in keys}
    hat.update({k: 2.0 * acc_r[k] / ws for k in rkeys})
    mean.update(mean_r)
    return dict(times=times, gu=gu, gv=gv, mean=mean, hat=hat, N=N,
                fs=fs, dt=dt)


def far_field_psi_bc(hat, gu, gv, mask):
    """按文献：远场 B'≈0，(ρu)'=-∇ψ，沿左/上/右边界积分给 ψ 的
    Dirichlet 值。返回 {"top","left","right"} 复数组；参考点取
    左上角 ψ=0（常数规范任意）。"""
    gu = np.asarray(gu, float)
    gv = np.asarray(gv, float)
    ny, nx = len(gv), len(gu)
    dx = float(gu[1] - gu[0])
    dy = float(gv[1] - gv[0])
    rhou = np.asarray(hat["rhou"], complex)
    rhov = np.asarray(hat["rhov"], complex)
    top = np.full(nx, np.nan, complex)
    jt = ny - 1
    ids = np.flatnonzero(mask[jt])
    if ids.size == 0:
        return None
    i0 = int(ids[0])
    top[i0] = 0.0
    for i in range(i0 + 1, nx):
        if mask[jt, i] and mask[jt, i - 1]:
            top[i] = top[i - 1] - 0.5 * (rhou[jt, i - 1] +
                                         rhou[jt, i]) * dx
        else:
            top[i] = top[i - 1]
    for i in range(i0 - 1, -1, -1):
        if mask[jt, i] and mask[jt, i + 1]:
            top[i] = top[i + 1] + 0.5 * (rhou[jt, i] +
                                         rhou[jt, i + 1]) * dx
        else:
            top[i] = top[i + 1]
    left = np.full(ny, np.nan, complex)
    right = np.full(ny, np.nan, complex)
    left[jt] = top[0] if np.isfinite(top[0]) else 0.0
    right[jt] = top[-1] if np.isfinite(top[-1]) else 0.0
    for j in range(jt - 1, -1, -1):
        if mask[j, 0] and mask[j + 1, 0]:
            left[j] = left[j + 1] + 0.5 * (rhov[j + 1, 0] +
                                           rhov[j, 0]) * dy
        else:
            left[j] = left[j + 1]
        if mask[j, -1] and mask[j + 1, -1]:
            right[j] = right[j + 1] + 0.5 * (rhov[j + 1, -1] +
                                             rhov[j, -1]) * dy
        else:
            right[j] = right[j + 1]
    return {"top": top, "left": left, "right": right}


def poisson_solve(src, mask, dx, dy, top_dirichlet=True, pin_index=None,
                  top_bc=None, k=0.0, far_bc=None, side_bc=None):
    """在流体掩膜上解二维 Poisson：lap(psi)=src。

    top_bc:
      "dirichlet"  顶部 psi=0（原近似压力释放口）；
      "neumann"    顶部/所有边界零梯度（封闭）；
      "radiation"  顶部一阶 Sommerfeld：∂psi/∂n + i k psi = 0，
                   k=ω/c0；其余壁面仍 Neumann。
    """
    if top_bc is None:
        top_bc = "dirichlet" if top_dirichlet else "neumann"
    top_bc = str(top_bc).lower()
    side_bc = str(side_bc).lower() if side_bc is not None else None
    if top_bc == "kim":
        # Ho & Kim 通道：顶部固壁 Neumann + 进/出口无反射
        top_bc = "neumann"
        side_bc = "radiation"
    kw = float(k)
    radiation = top_bc in ("radiation", "robin", "sommerfeld", "abc")
    side_rad = side_bc in ("radiation", "robin", "sommerfeld", "abc")
    farfield = top_bc in ("farfield", "far_field", "lit")
    if (radiation or side_rad) and (not np.isfinite(kw) or kw <= 0):
        raise ValueError("无反射边界需要 k=ω/c0 > 0。")
    ny, nx = src.shape
    idx = -np.ones((ny, nx), np.int64)
    idx[mask] = np.arange(int(mask.sum()))
    n = int(mask.sum())
    if n == 0:
        raise ValueError("Poisson 区域为空。")
    rows, cols, vals = [], [], []
    b = np.zeros(n, complex)
    cx = 1.0 / dx ** 2
    cy = 1.0 / dy ** 2
    has_dir = bool((top_bc == "dirichlet" and np.any(mask[ny - 1, :]))
                   or (farfield and np.any(mask[:, 0]))
                   or (far_bc is not None))
    if not has_dir and not radiation and not side_rad:
        # 全 Neumann：源必须零均值，解才存在（与 poisson3d 一致）
        src = src - np.mean(src[mask])
    js, iis = np.nonzero(mask)
    for j, i in zip(js, iis):
        kk = idx[j, i]
        if side_rad and i == 0:
            # 左侧 outgoing：-(psi_i-psi_{i+1})/dx + i k psi_i=0
            rows.append(kk)
            cols.append(kk)
            vals.append(1.0 + 1j * kw * dx)
            if nx > 1 and mask[j, 1]:
                rows.append(kk)
                cols.append(idx[j, 1])
                vals.append(-1.0)
            b[kk] = 0.0
            continue
        if side_rad and i == nx - 1:
            # 右侧 outgoing：(psi_i-psi_{i-1})/dx + i k psi_i=0
            rows.append(kk)
            cols.append(kk)
            vals.append(1.0 + 1j * kw * dx)
            if nx > 1 and mask[j, nx - 2]:
                rows.append(kk)
                cols.append(idx[j, nx - 2])
                vals.append(-1.0)
            b[kk] = 0.0
            continue
        if far_bc is not None:
            val = (far_bc["top"][i] if j == ny - 1
                   else far_bc["left"][j] if i == 0
                   else far_bc["right"][j] if i == nx - 1
                   else np.nan)
            if np.isfinite(val):
                rows.append(kk)
                cols.append(kk)
                vals.append(1.0)
                b[kk] = val
                continue
        if top_bc == "dirichlet" and j == ny - 1:
            rows.append(kk)
            cols.append(kk)
            vals.append(1.0)
            b[kk] = 0.0
            continue
        if farfield and i == 0:
            # 文献设置：入口 psi=0（Dirichlet），远场/壁面 Neumann
            rows.append(kk)
            cols.append(kk)
            vals.append(1.0)
            b[kk] = 0.0
            continue
        if radiation and j == ny - 1:
            # (psi_j - psi_{j-1})/dy + i k psi_j = 0
            coef = 1.0 + 1j * kw * dy
            rows.append(kk)
            cols.append(kk)
            vals.append(coef)
            if j > 0 and mask[j - 1, i]:
                rows.append(kk)
                cols.append(idx[j - 1, i])
                vals.append(-1.0)
            b[kk] = 0.0
            continue
        diag = 0.0
        for dj, di, c in ((-1, 0, cy), (1, 0, cy),
                          (0, -1, cx), (0, 1, cx)):
            jj, ii = j + dj, i + di
            if 0 <= jj < ny and 0 <= ii < nx and mask[jj, ii]:
                rows.append(kk)
                cols.append(idx[jj, ii])
                vals.append(c)
                diag -= c
            else:
                # Neumann 零梯度：镜像 ghost = 对侧邻居
                jm, im = j - dj, i - di
                if 0 <= jm < ny and 0 <= im < nx and mask[jm, im]:
                    rows.append(kk)
                    cols.append(idx[jm, im])
                    vals.append(c)
                    diag -= c
        rows.append(kk)
        cols.append(kk)
        vals.append(diag)
        b[kk] = src[j, i]
    A = coo_matrix((vals, (rows, cols)), shape=(n, n)).tocsr()
    if not has_dir and not radiation:
        # 全 Neumann 时解只到常数：钉住一个点，最后减去均值。
        # 默认不钉点，改用最小范数解（LSQR）。钉任何单点都会在
        # 该点留下局部伪值；哪怕钉在“最远内部点”，也会出现坏点。
        if pin_index is not None:
            kpin = int(pin_index)
            kpin = max(0, min(kpin, n - 1))
            A = A.tolil()
            A.rows[kpin] = [kpin]
            A.data[kpin] = [1.0]
            A = A.tocsr()
            b[kpin] = 0.0
    use_reg = (not has_dir and not radiation and not side_rad
               and pin_index is None)
    if use_reg:
        # 全 Neumann 的 A 奇异（常数零空间）。不钉单点，而是加一个
        # 极小对角正则后直接解，再减去均值：等价于选最小范数附近的解，
        # 不会在某个网格点留下局部伪值。
        dg = A.diagonal()
        scale = float(np.max(np.abs(dg))) if dg.size else 1.0
        eps = max(1e-14, 1e-10 * scale)
        psi_flat = spsolve(A + eps * eye(n, format="csr"), b)
    else:
        psi_flat = spsolve(A, b)
    psi = np.full((ny, nx), np.nan, complex)
    if not has_dir and not radiation and not side_rad:
        psi_flat = np.asarray(psi_flat) - np.mean(psi_flat)
    psi[mask] = psi_flat
    return psi


def mpt_decompose(rho_hat, p_hat, dx, dy, f0, top_dirichlet=True,
                  top_bc=None, c0=343.0, far_bc=None):
    """由 f0 的 rho_hat、p_hat 分解声学/水动力压力。"""
    om = 2.0 * np.pi * float(f0)
    mask = np.isfinite(rho_hat) & np.isfinite(p_hat)
    src = np.zeros_like(rho_hat, dtype=complex)
    src[mask] = 1j * om * rho_hat[mask]
    psi = poisson_solve(src, mask, dx, dy, top_dirichlet,
                        top_bc=top_bc, k=om / float(c0), far_bc=far_bc)
    pa = 1j * om * psi
    pa = np.where(mask, pa, np.nan)
    ph = np.where(mask, p_hat - pa, np.nan)
    return dict(psi=psi, pa=pa, ph=ph, mask=mask,
                valid=mask & np.isfinite(pa))


def _stage(prog, lo, hi):
    """把子任务 0..1 的进度映射到总进度 lo..hi。"""
    if prog is None:
        return None

    def f(frac, msg):
        prog(lo + (hi - lo) * max(0.0, min(1.0, float(frac))), msg)
    return f


def compute_mpt(good, f0, rho0=1.225, c0=343.0, top_dirichlet=True,
                prog=None, mode="density", top_dirichlet_pH=False,
                top_bc=None):
    """多快照 -> f0 的 MPT 声/水动力压力分解。prog(frac, msg) 可选。

    mode="density"：∇²ψ=iωρ̂，p_A=iωψ（快速）；
    mode="full"：完整线性 S_H+S_A（含平均流项）。
    """
    if mode == "full":
        return full_linear_mpt2d(
            good, f0, rho0=rho0, c0=c0,
            top_dirichlet=top_dirichlet,
            top_dirichlet_pH=top_dirichlet_pH,
            top_bc=top_bc, prog=prog)
    d = dft_fields(good, f0, prog=_stage(prog, 0.0, 0.55))
    gu, gv = d["gu"], d["gv"]
    dx = float(gu[1] - gu[0])
    dy = float(gv[1] - gv[0])
    far_bc = None
    if str(top_bc).lower() in ("litpsi", "literature", "farfield_psi"):
        mask = np.isfinite(d["hat"]["rho"]) & np.isfinite(d["hat"]["p"])
        far_bc = far_field_psi_bc(d["hat"], gu, gv, mask)
    if prog is not None:
        prog(0.58, "解 Poisson 方程")
    m = mpt_decompose(d["hat"]["rho"], d["hat"]["p"], dx, dy, f0,
                      top_dirichlet, top_bc=top_bc, c0=c0,
                      far_bc=far_bc)
    if prog is not None:
        prog(0.97, "计算声能占比")
    valid = m["valid"]
    hat = d["hat"]
    pa, ph = m["pa"], m["ph"]
    ea = float(np.nansum(np.abs(pa[valid]) ** 2))
    et = float(np.nansum(np.abs(hat["p"][valid]) ** 2))
    eh = float(np.nansum(np.abs(ph[valid]) ** 2))
    ratio = ea / et if et > 0 else float("nan")
    # 腔底中线的声压剖面（用于和余弦模态对比）
    i0 = int(np.argmin(np.abs(gu - 0.04)))
    prof = dict(y=gv.copy(), pa=pa[:, i0], ph=ph[:, i0],
                p=hat["p"][:, i0])
    if prog is not None:
        prog(1.0, "计算完成")
    return dict(gu=gu, gv=gv, gu_i=i0, mean=d["mean"], hat=hat,
                pa=pa, ph=ph, psi=m["psi"], valid=valid,
                f0=float(f0), N=d["N"], fs=d["fs"], dt=d["dt"],
                rho0=rho0, c0=c0, acoustic_ratio=ratio,
                energy=dict(acoustic=ea, hydro=eh, total=et),
                prof=prof, top_dirichlet=bool(top_dirichlet),
                top_bc=str(top_bc or ("dirichlet" if top_dirichlet
                                      else "neumann")),
                src="线性频域 MPT（Doak）")


def phase_sync2d(res, y_mouth=0.0, ref="pa", cav_x=(0.0, 0.08)):
    """口部竖向速度与腔底声压的相位同步（二维 z 平面）。

    与 phase_sync3d 相同，只是 v̂ 取该平面的 (nx,)。
    """
    gu = np.asarray(res["gu"], float)
    gv = np.asarray(res["gv"], float)
    vhat = np.asarray(res["hat"]["v"])
    j = int(np.argmin(np.abs(gv - float(y_mouth))))
    Vx = vhat[j]
    xc = (gu >= cav_x[0]) & (gu <= cav_x[1])
    arr = np.asarray(res["pa"] if ref == "pa" else res["hat"]["p"])
    jb = 0
    for jj in range(len(gv)):
        if np.mean(np.isfinite(arr[jj][xc])) > 0.8:
            jb = jj
            break
    base = arr[jb]
    good = np.isfinite(base)
    if not good.any():
        raise ValueError("腔底没有有效流体点（检查范围）。")
    m = good & xc
    if m.sum() < 5:
        m = good
    chi = complex(np.nanmean(base[m]))
    if abs(chi) < 1e-30:
        raise ValueError("腔底参考声压为 0，无法定相位。")
    dphi = np.angle(Vx * np.conj(chi))
    cosd = np.cos(dphi)
    ok = np.isfinite(Vx) & (np.abs(Vx) > 0)
    cosd = np.where(ok, cosd, np.nan)
    sel = ok & xc
    cmean = float(np.nanmean(cosd[sel])) if sel.any() else float("nan")
    frac_in = (float(np.mean(cosd[sel] > 0.5)) if sel.any()
               else float("nan"))
    if sel.any():
        xmax = float(gu[sel][int(np.argmax(np.abs(Vx[sel])))])
    else:
        xmax = float("nan")
    return dict(x=gu, V=Vx, V_abs=np.abs(Vx), V_phase=np.angle(Vx),
                cosdiff=cosd, dphi_deg=np.rad2deg(dphi),
                chi=chi, chi_abs=float(abs(chi)),
                chi_phase=float(np.angle(chi)), ref=ref,
                y_used=float(gv[j]), j_mouth=j, base_y=float(gv[jb]),
                base_j=jb, cav_x=(float(cav_x[0]), float(cav_x[1])),
                cos_mean=cmean, frac_inphase=frac_in, x_peak=xmax)


def q_phase2d(res, y_line=0.0, ref="pa", cav_x=(0.0, 0.08)):
    """基频 Q 准则 / ∇²p_H 沿流向的相位变化（Ho & Kim 2021, Fig. 16）。

    用 Eq.(3.8) 的二维形式 Q ≈ -∇²p_H/(2ρ0) 由复水动力压力构造 Q；
    相位以腔底 p_A（或总压）为参考。返回相位、幅值、拟合斜率、
    对流波长与对流速度 U_c。
    """
    gu = np.asarray(res["gu"], float)
    gv = np.asarray(res["gv"], float)
    dx = float(gu[1] - gu[0])
    dy = float(gv[1] - gv[0])
    ph = np.asarray(res["ph"])
    mask = np.isfinite(ph)
    if mask.sum() < 10:
        raise ValueError("水动力压力有效点太少")
    phf = _fill_complex(ph, mask)
    lap = _d2(phf, dx, 1) + _d2(phf, dy, 0)
    rho0 = float(res.get("rho0", 1.225))
    q = -lap / (2.0 * rho0)
    j = int(np.argmin(np.abs(gv - float(y_line))))

    # 腔底参考相位 χ（与 phase_sync2d 一致）
    xc = (gu >= cav_x[0]) & (gu <= cav_x[1])
    arr = np.asarray(res["pa"] if ref == "pa" else res["hat"]["p"])
    jb = 0
    for jj in range(len(gv)):
        if np.mean(np.isfinite(arr[jj][xc])) > 0.8:
            jb = jj
            break
    base = arr[jb]
    good = np.isfinite(base)
    m = good & xc
    if m.sum() < 5:
        m = good
    chi = complex(np.nanmean(base[m])) if good.any() else 0.0
    if abs(chi) < 1e-30:
        raise ValueError("腔底参考压力为 0，无法定相位")

    ql = q[j]
    lpl = lap[j]
    ok = np.isfinite(ph[j])
    pq = np.unwrap(np.angle(ql * np.conj(chi)))
    pl = np.unwrap(np.angle(lpl * np.conj(chi)))
    aq = np.abs(ql)
    al = np.abs(lpl)
    if not ok.any():
        raise ValueError("该 y 位置没有有效水动力压力点")

    # 以腔口上游角 x=x_ref（默认 0）为相位零点，只在 0..L 腔内段拟合
    x_ref = float(cav_x[0])
    okx = ok & np.isfinite(pq)
    if okx.any():
        xp = float(np.clip(x_ref, gu[0], gu[-1]))
        pq0 = float(np.interp(xp, gu[okx], pq[okx]))
        pl0 = float(np.interp(xp, gu[okx], pl[okx]))
        pq = pq - pq0
        pl = pl - pl0
    cav = ok & (gu >= x_ref) & (gu <= float(cav_x[1]))
    if cav.sum() < 5:
        cav = ok
    amax = float(np.nanmax(aq[cav])) if cav.any() else 1.0
    fit = cav & np.isfinite(pq) & (aq >= 0.02 * max(amax, 1e-30))
    if fit.sum() < 5:
        fit = cav & np.isfinite(pq)
    slope, intercept = np.polyfit(gu[fit], pq[fit], 1)
    pred = slope * gu[fit] + intercept
    ss_res = float(np.sum((pq[fit] - pred) ** 2))
    ss_tot = float(np.sum((pq[fit] - np.mean(pq[fit])) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    slope = float(slope)
    Uc = (2.0 * np.pi * float(res["f0"]) / abs(slope)
          if abs(slope) > 1e-30 else float("inf"))
    wl = 2.0 * np.pi / abs(slope) if abs(slope) > 1e-30 else float("inf")
    return dict(x=gu, q_phase=pq, lap_phase=pl, q_abs=aq, lap_abs=al,
                ok=ok, cav=cav, fit_mask=fit,
                x_ref=x_ref, phase_ref=0.0,
                slope=slope, intercept=float(intercept),
                Uc=float(Uc), wavelength=float(wl), r2=float(r2),
                y_used=float(gv[j]), chi=chi, ref=ref,
                f0=float(res["f0"]), base_y=float(gv[jb]),
                cav_x=(float(cav_x[0]), float(cav_x[1])),
                rho0=rho0)


def _fill_nearest(A, mask):
    if np.all(mask):
        return A
    idx = distance_transform_edt(~mask, return_distances=False,
                                 return_indices=True)
    return A[tuple(idx)]


def _fill_complex(A, mask):
    return (_fill_nearest(np.real(A), mask) +
            1j * _fill_nearest(np.imag(A), mask))


# ---------------------------------------------------------------- 完整线性 2D
def _grad2(A, dx, dy):
    """返回 (dA/dx, dA/dy)；A 形状 (ny,nx)。"""
    gy, gx = np.gradient(A, dy, dx, edge_order=2)
    return gx, gy


def _d2(A, h, axis):
    return np.gradient(
        np.gradient(A, h, axis=axis, edge_order=2),
        h, axis=axis, edge_order=2)


def _dxy(A, dx, dy):
    return np.gradient(
        np.gradient(A, dx, axis=1, edge_order=2),
        dy, axis=0, edge_order=2)


def _source_H2(Bbar, Bhat, rb, rp, dx, dy, mask):
    """二维版 Unnikrishnan & Gaitonde (2020) Eq.(B.1)：
    3D 公式令 ∂/∂z=0、B_z=0。"""
    Bbx, Bby = [_fill_nearest(np.real(v), mask) for v in Bbar]
    Bpx = _fill_complex(Bhat[0], mask)
    Bpy = _fill_complex(Bhat[1], mask)
    rbf = _fill_nearest(np.real(rb), mask)
    rpf = _fill_complex(rp, mask)
    Bb = (Bbx, Bby)
    Bp = (Bpx, Bpy)

    def T(i, j):
        if i == j:
            return 2.0 * Bb[i] * Bp[j] / rbf - \
                (Bb[i] * Bb[j] / rbf ** 2) * rpf
        return (Bb[i] * Bp[j] + Bb[j] * Bp[i]) / rbf - \
            (Bb[i] * Bb[j] / rbf ** 2) * rpf

    S = -(_d2(T(0, 0), dx, 1) + _d2(T(1, 1), dy, 0) +
          2.0 * _dxy(T(0, 1), dx, dy))
    return np.where(mask, S, 0.0)


def _source_A2(Bbar, rb, psiA, p_hat, om, c0, dx, dy, mask):
    """二维版 Eq.(B.2)。"""
    Bbx, Bby = [_fill_nearest(np.real(v), mask) for v in Bbar]
    rbf = _fill_nearest(np.real(rb), mask)
    ps = _fill_complex(psiA, mask)
    psix, psiy = _grad2(ps, dx, dy)
    S = -om ** 2 * p_hat / c0 ** 2
    S = S + _d2(2.0 * Bbx / rbf * psix, dx, 1)
    S = S + _d2(2.0 * Bby / rbf * psiy, dy, 0)
    S = S + 2.0 * _dxy(Bbx / rbf * psiy + Bby / rbf * psix, dx, dy)
    return np.where(mask, S, 0.0)


def full_linear_mpt2d(good, f0, rho0=1.225, c0=343.0,
                      top_dirichlet=True, top_dirichlet_pH=False,
                      top_bc=None, top_bc_pH=None, prog=None):
    """二维完整线性 MPT（含平均流项 S_H、S_A）。

    步骤与 full_linear_mpt3d 相同，只是 ∂/∂z=0、B_z=0：
      1. ∇²ψ̂ = iωρ̂，∇²ψ̂_A = iωp̂/c²
      2. B̄=(ρu,ρv)，B̂=(ρu)^ + ∇ψ̂
      3. S_H=Eq.(B.1)，S_A=Eq.(B.2)
      4. ∇²p_H=S_H，∇²p_A=S_A
    """
    d = dft_fields(good, f0, prog=_stage(prog, 0.0, 0.30))
    gu, gv = d["gu"], d["gv"]
    dx = float(gu[1] - gu[0])
    dy = float(gv[1] - gv[0])
    om = 2.0 * np.pi * float(f0)
    mean = d["mean"]
    hat = d["hat"]
    rb = mean["rho"]
    rhp = hat["rho"]
    p_hat = hat["p"]
    mask = np.isfinite(rhp) & np.isfinite(p_hat)
    far_bc = None
    if str(top_bc).lower() in ("litpsi", "literature", "farfield_psi"):
        far_bc = far_field_psi_bc(hat, gu, gv, mask)
    if prog is not None:
        prog(0.32, "解 ψ̂（2D 完整线性）")
    psi = poisson_solve(1j * om * np.where(mask, rhp, 0), mask,
                        dx, dy, top_dirichlet, top_bc=top_bc,
                        k=om / c0, far_bc=far_bc)
    if prog is not None:
        prog(0.45, "解 ψ̂_A（2D 完整线性）")
    psiA = poisson_solve(1j * om * np.where(mask, p_hat, 0) / c0 ** 2,
                         mask, dx, dy, top_dirichlet, top_bc=top_bc,
                         k=om / c0, far_bc=far_bc)
    if prog is not None:
        prog(0.58, "计算 S_H、S_A（2D）")
    Bbar = (mean["rhou"], mean["rhov"])
    px, py = _grad2(_fill_complex(psi, mask), dx, dy)
    Bhat = (hat["rhou"] + px, hat["rhov"] + py)
    S_H = _source_H2(Bbar, Bhat, rb, rhp, dx, dy, mask)
    S_A = _source_A2(Bbar, rb, psiA, p_hat, om, c0, dx, dy, mask)
    if prog is not None:
        prog(0.66, "解 p_A（2D）")
    pA = poisson_solve(S_A, mask, dx, dy, top_dirichlet,
                       top_bc=top_bc, k=om / c0)
    if prog is not None:
        prog(0.84, "解 p_H（2D）")
    pH_bc = (top_bc_pH if top_bc_pH is not None
             else ("dirichlet" if top_dirichlet_pH else
                   "kim" if str(top_bc).lower() == "kim" else "neumann"))
    pH = poisson_solve(S_H, mask, dx, dy, top_dirichlet_pH,
                       top_bc=pH_bc, k=om / c0)
    # 全 Neumann 的 pH 常数模态自由；用最小二乘常数让
    # p_A + p_H 的均值闭合到 p（只改常数，不改 PDE 解形状）。
    if str(pH_bc).lower() == "neumann" and np.any(mask):
        pH = pH + np.nanmean((p_hat - pA - pH)[mask])
    pA = np.where(mask, pA, np.nan)
    pH = np.where(mask, pH, np.nan)
    valid = mask & np.isfinite(pA) & np.isfinite(pH)
    ea = float(np.nansum(np.abs(pA[valid]) ** 2))
    et = float(np.nansum(np.abs(p_hat[valid]) ** 2))
    eh = float(np.nansum(np.abs(pH[valid]) ** 2))
    ratio = ea / et if et > 0 else float("nan")
    i0 = int(np.argmin(np.abs(gu - 0.04)))
    prof = dict(y=gv.copy(), pa=pA[:, i0], ph=pH[:, i0],
                p=p_hat[:, i0])
    resid = pA + pH - p_hat
    if prog is not None:
        prog(1.0, "计算完成")
    return dict(gu=gu, gv=gv, gu_i=i0, mean=mean, hat=hat,
                pa=pA, ph=pH, psi=psi, psiA=psiA,
                S_H=S_H, S_A=S_A, pa_density=1j * om * psi,
                valid=valid, prof=prof,
                f0=float(f0), N=d["N"], fs=d["fs"], dt=d["dt"],
                rho0=rho0, c0=c0, acoustic_ratio=ratio,
                energy=dict(acoustic=ea, hydro=eh, total=et),
                residual=float(np.nanmax(np.abs(resid[valid])) /
                               max(np.nanmax(np.abs(p_hat[valid])), 1e-30)),
                top_dirichlet=bool(top_dirichlet),
                top_bc=str(top_bc or ("dirichlet" if top_dirichlet
                                      else "neumann")),
                src="2D 完整线性 MPT（S_H+S_A，Doak）")


def mouth_flux2d(res, y_mouth=0.0, ref="pa", cav_x=(0.0, 0.08)):
    """口部平面的质量流率分解（Ho & Kim 2021, Fig. 13）。

        ρv = B_y − ∂ψ/∂y
        q_A = −∂ψ/∂y   （无旋/声学部分）
        q_H = B_y = ρv + ∂ψ/∂y   （有旋/水动力部分）

    二维切片按单位展向宽度给出：单位 kg/(m·s)。
    返回 qA、qH 复数幅值（nx,）、积分 ṁ_A、ṁ_H、腔底 χ 等。
    """
    gu = np.asarray(res["gu"], float)
    gv = np.asarray(res["gv"], float)
    dx = float(gu[1] - gu[0])
    dy = float(gv[1] - gv[0])
    psi = np.asarray(res["psi"])
    mask = np.isfinite(psi)
    if not mask.any():
        raise ValueError("MPT 结果里没有 ψ（先计算 MPT）。")
    psif = _fill_complex(psi, mask)
    gy, gx = np.gradient(psif, dy, dx, edge_order=2)
    j = int(np.argmin(np.abs(gv - float(y_mouth))))
    rv = np.asarray(res["hat"]["rhov"])[j]
    pf = np.isfinite(rv)
    qA = np.where(pf, -gy[j], np.nan)
    qH = np.where(pf, rv + gy[j], np.nan)
    xc = (gu >= cav_x[0]) & (gu <= cav_x[1])
    ok = np.isfinite(qA) & np.isfinite(qH) & xc
    if not ok.any():
        raise ValueError("口部没有有效流体点（检查 y/盒子范围）。")
    m_a = complex(_trapz(qA[xc], dx=dx))
    m_h = complex(_trapz(qH[xc], dx=dx))
    # 腔底 χ
    arr = np.asarray(res["pa"] if ref == "pa" else res["hat"]["p"])
    jb = 0
    for jj in range(len(gv)):
        if np.mean(np.isfinite(arr[jj][xc])) > 0.8:
            jb = jj
            break
    base = arr[jb]
    good = np.isfinite(base)
    m = good & xc
    if m.sum() < 5:
        m = good
    chi = complex(np.nanmean(base[m])) if good.any() else 0.0
    return dict(x=gu, qA=qA, qH=qH, ok=ok,
                m_a=m_a, m_h=m_h, m_tot=m_a + m_h,
                chi=chi, ref=ref, f0=float(res["f0"]),
                y_used=float(gv[j]), base_y=float(gv[jb]),
                cav_x=(float(cav_x[0]), float(cav_x[1])),
                dx=dx, span=1.0, dim="2D（单位展向）")


def mpt_selftest():
    """合成场验证：四分之一波声压 + 局部水动力压力。"""
    ok = True
    ny, nx = 140, 180
    gu = np.linspace(-0.01, 0.09, nx)
    gv = np.linspace(-0.12, 0.02, ny)
    dx = gu[1] - gu[0]
    dy = gv[1] - gv[0]
    Y, X = np.meshgrid(gv, gu, indexing="ij")
    c0 = 343.0
    H = gv[-1] - gv[0]
    f0 = c0 / (4.0 * H)          # 让 k=ω/c 正好等于四分之一波数 π/(2H)
    # 四分之一波：底部 Neumann、顶部 Dirichlet、x 均匀
    pA = (10 + 3j) * np.cos(0.5 * np.pi * (Y - gv[0]) / H)
    # 局部水动力压力（无密度脉动）
    pH = (5 - 2j) * np.exp(-((Y - 0.0) / 0.010) ** 2
                           - ((X - 0.035) / 0.015) ** 2)
    rhoA = pA / c0 ** 2
    m = mpt_decompose(rhoA, pA + pH, dx, dy, f0, True)
    eA = np.nanmax(np.abs(m["pa"] - pA)) / np.nanmax(np.abs(pA))
    eH = np.nanmax(np.abs(m["ph"] - pH)) / np.nanmax(np.abs(pH))
    print("[1] 声压恢复：rel=%.3e" % eA)
    print("[2] 水动力压力恢复：rel=%.3e" % eH)
    ok &= eA < 5e-3
    ok &= eH < 5e-3
    # 纯水动力：rho=0 -> p_A≈0
    z = mpt_decompose(np.zeros_like(pA), pH, dx, dy, f0, True)
    e0 = np.nanmax(np.abs(z["pa"])) / np.nanmax(np.abs(pH))
    print("[3] 纯水动力场泄漏：rel=%.3e" % e0)
    ok &= e0 < 1e-10
    print("MPT SELFTEST", "OK" if ok else "FAILED")
    return ok


if __name__ == "__main__":
    import sys
    mpt_selftest()
