# -*- coding: utf-8 -*-
"""
doak_core.py —— 时域 Doak 动量势理论（MPT）三模态 Helmholtz 分解

与 MPT 目录下“线性频域 p_A/p_H”版本不同，本模块按
Unnikrishnan & Gaitonde, JFM 800 (2016) 387-432 的做法，在**每个
时刻**对动量密度做 Helmholtz 分解：

    rho*u = Bbar + B' - grad(psi')            div(Bbar)=div(B')=0
    lap(psi')   = d(rho')/dt                  （连续性方程）
    lap(psi'_A) = (1/c^2) d(p')/dt            （声学部分）
    psi'_T      = psi' - psi'_A               （热/熵部分）
    B'          = (rho*u)' + grad(psi')

三个模态：
    涡/流体动力学  B'
    声学          -grad(psi'_A)
    热/熵         -grad(psi'_T)

二维 z=const 平面（与现有 slice/Howe/MPT 工具一致）。论文本身也用
一个方位面做分解，并用 3D 抽样验证了周向导数小一个量级。

边界条件（二维）：
  · 固体壁面（掩膜边界）：Neumann，dpsi/dn = 0（不可穿透，
    无滑移/绝热壁法向动量脉动为零）。
  · 开口/外边界，三种模式：
      open  —— Neumann，dpsi/dn = -m'_n，即 B'_n = 0
               （论文远场 B'≈0 的弱形式；推荐）
      psi0  —— Dirichlet，psi' = 0（简化，会强制节点）
      closed—— 全部 Neumann 0（封闭腔对照，不用于开口腔）
  · psi'_A：固体壁 Neumann 0；开口取 psi'_A = psi'
    （论文“远场温度脉动可忽略 -> 热分量为零”）。
  · psi' 的纯 Neumann 问题按离散散度定理修正源项，保证可解；
    再用极小对角正则 + 去均值得到无钉点伪值的解。

时间导数：对快照序列做中心差分（端点单侧），times 非均匀也可。

依赖：numpy、scipy、h5py。
"""

import glob
import os
import time
import traceback

import h5py
import numpy as np
from scipy.interpolate import LinearNDInterpolator
from scipy.ndimage import binary_erosion, distance_transform_edt
from scipy.sparse import coo_matrix, eye
from scipy.sparse.linalg import splu, spsolve
from scipy.spatial import Delaunay, cKDTree

try:  # NumPy >= 2.0
    _trapz = np.trapezoid
except AttributeError:  # pragma: no cover
    _trapz = np.trapz

# ---------------------------------------------------------------- 常量
P_INF_DEFAULT = 101325.0
R_AIR = 287.058
CHUNK = 20000

# 本算例腔体几何 [m]：x0,x1, y0,y1, z0,z1
CAV_DEFAULT = (0.0, 0.08, -0.12, 0.0, 0.0, 0.06)

AXIS_NAME = {0: "x", 1: "y", 2: "z"}
SHAPE = {}


# ---------------------------------------------------------------- 小工具
def _chunks(n, k):
    for a in range(0, n, k):
        yield a, min(a + k, n)


def _h5open(path):
    """只读打开 HDF5，关闭文件锁，避免和正在写的 PyFR 抢锁。"""
    try:
        return h5py.File(path, "r", locking=False)
    except TypeError:  # pragma: no cover
        return h5py.File(path, "r")


def _h5_uuid(path):
    try:
        with _h5open(path) as f:
            return f["mesh-uuid"][()].decode() if "mesh-uuid" in f else ""
    except Exception:
        return ""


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


SHAPE.update({"hex": hex_shape, "tet": tet_shape, "pyr": pyr_shape})


def fluid_mask(x, y, z, cav=CAV_DEFAULT):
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

    def slice_z(self, mesh, pos, h, bounds=None):
        """z=pos 薄层上的解点（x,y,z,u,v,w,p,rho）。"""
        umin = bounds[0] if bounds and bounds[0] is not None else -np.inf
        umax = bounds[1] if bounds and bounds[1] is not None else np.inf
        vmin = bounds[2] if bounds and bounds[2] is not None else -np.inf
        vmax = bounds[3] if bounds and bounds[3] is not None else np.inf
        acc = {k: [] for k in ("x", "y", "z", "u", "v", "w", "p", "rho")}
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
                        w = con[:, self.fidx["w"]]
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
                        acc["w"].append(w[msk])
                        acc["p"].append(p[msk])
                        acc["rho"].append(rho[msk])
        if not acc["x"]:
            raise ValueError("该截面上没有解点：检查平面位置、厚度和范围。")
        return {k: np.concatenate(v) for k, v in acc.items()}


# ---------------------------------------------------------------- 网格插值
def grid_fields(pts, nx, ny, bounds, method="idw", mask_cavity=True,
                pos=None, cav=CAV_DEFAULT):
    """把薄层解点插值到规则网格。

    返回 dict(fields={rho,u,v,w,p}, gu, gv, GU, GV, X3, Y3, Z3,
              npts, mask)。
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
    mask = fluid_mask(X3, Y3, Z3, cav) if mask_cavity else np.ones_like(GU, bool)

    keys = ("rho", "u", "v", "w", "p")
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
    else:  # linear
        tri = Delaunay(np.column_stack([u2[m], v2[m]]))
        tree = cKDTree(np.column_stack([u2[m], v2[m]]))
        Z = {}
        for k in keys:
            val = pts[k][m]
            zi = LinearNDInterpolator(tri, val)(GU, GV)
            bad = ~np.isfinite(zi)
            if bad.any():
                _, idx = tree.query(np.column_stack([GU[bad], GV[bad]]),
                                    workers=1)
                zi[bad] = val[idx]
            Z[k] = zi

    for k in Z:
        Z[k] = _fill_nearest(Z[k], mask)
        Z[k] = np.where(mask, Z[k], np.nan)
    return dict(fields=Z, gu=gu, gv=gv, GU=GU, GV=GV, X3=X3, Y3=Y3, Z3=Z3,
                npts=int(m.sum()), mask=mask)


def _fill_nearest(A, mask=None):
    """用最近有效值填补 NaN（内部空洞与掩膜外都填），便于求梯度。"""
    Z = np.asarray(A).copy()
    valid = np.isfinite(Z)
    if mask is not None:
        valid &= mask
    if not valid.any():
        return np.zeros_like(Z)
    if valid.all():
        return Z
    ind = distance_transform_edt(~valid, return_distances=False,
                                 return_indices=True)
    return Z[tuple(ind)]


# ---------------------------------------------------------------- 文件发现
_MESH_CACHE = {}


def find_mesh_for(sol_path, explicit=None, max_siblings=1):
    """按 mesh-uuid 在解文件附近找 .pyfrm。

    搜索：同目录 -> 父目录及一级子目录 -> 祖父目录及一级子目录。
    有显式路径时直接使用。
    """
    if explicit and os.path.isfile(explicit):
        return explicit
    sol_path = os.path.abspath(sol_path)
    folder = os.path.dirname(sol_path)
    want = _h5_uuid(sol_path)
    key = (folder, want)
    if key in _MESH_CACHE and os.path.isfile(_MESH_CACHE[key]):
        return _MESH_CACHE[key]

    cands = []

    def add_dir(base, depth=0):
        if not base or not os.path.isdir(base):
            return
        for p in glob.glob(os.path.join(base, "*.pyfrm")):
            if p not in cands:
                cands.append(p)
        if depth > 0:
            try:
                subs = [d for d in os.listdir(base)
                        if os.path.isdir(os.path.join(base, d))]
            except Exception:
                subs = []
            for d in subs:
                add_dir(os.path.join(base, d), depth - 1)

    add_dir(folder, 0)
    up1 = os.path.dirname(folder)
    add_dir(up1, max_siblings)
    up2 = os.path.dirname(up1)
    add_dir(up2, max_siblings)
    up3 = os.path.dirname(up2)
    add_dir(up3, 0)

    if want:
        for c in cands:
            if _h5_uuid(c) == want:
                _MESH_CACHE[key] = c
                return c
    if cands:
        _MESH_CACHE[key] = cands[0]
        return cands[0]
    return None


def read_snapshot_times(paths):
    out = []
    for p in paths:
        try:
            with _h5open(p) as f:
                st = (f["stats"][()].decode(errors="replace")
                      if "stats" in f else "")
            t, _, _ = _parse_stats(st)
        except Exception:
            t = None
        out.append((p, t))
    return out


def scan_solutions(folder, pattern="*.pyfrs"):
    paths = sorted(glob.glob(os.path.join(folder, pattern)))
    meta = read_snapshot_times(paths)
    if all(t is not None for _, t in meta):
        meta.sort(key=lambda x: x[1])
    return [p for p, _ in meta], [t for _, t in meta]


# ---------------------------------------------------------------- 时间序列
def load_series(paths, mesh, z=0.03, h=0.004, bounds=None, nx=400, ny=400,
                method="idw", mask_cavity=True, cav=CAV_DEFAULT,
                gamma=None, keep=None, prog=None, cancel=None):
    """读取多个 .pyfrs 的 z 切片并插值到规则网格。

    keep=None 存全部 rho,u,v,w,p；keep=("u",) 只存 u
    （用于分离泡 ROI 的局部加密，省内存）。
    """
    paths = list(paths)
    n = len(paths)
    if n == 0:
        raise ValueError("没有快照文件。")
    bounds = bounds or (-0.01, 0.09, -0.13, 0.01)
    keys = ("rho", "u", "v", "w", "p") if keep is None else tuple(keep)
    times = []
    series = {k: [] for k in keys}
    gu = gv = None
    mask = None
    gamma_out = gamma
    for i, p in enumerate(paths):
        if cancel is not None and cancel():
            raise RuntimeError("已取消")
        sol = PyFRSolution(p, mesh)
        if gamma_out is None:
            gamma_out = sol.gamma
        pts = sol.slice_z(mesh, z, h, bounds)
        g = grid_fields(pts, nx, ny, bounds, method=method,
                        mask_cavity=mask_cavity, pos=z, cav=cav)
        times.append(sol.t if sol.t is not None else np.nan)
        for k in series:
            series[k].append(g["fields"][k])
        if gu is None:
            gu, gv, mask = g["gu"], g["gv"], g["mask"]
        if prog is not None:
            prog((i + 1) / n * 0.9, "读取快照 %d/%d" % (i + 1, n))
    times = np.asarray(times, float)
    if not np.all(np.isfinite(times)):
        order = np.argsort(times)
        times, series = times[order], {k: [v[j] for j in order]
                                       for k, v in series.items()}
    for k in series:
        series[k] = np.asarray(series[k], float)
    if prog is not None:
        prog(0.92, "整理时间序列")
    return dict(times=times, gu=gu, gv=gv, mask=mask,
                dx=float(gu[1] - gu[0]), dy=float(gv[1] - gv[0]),
                z=float(z), nx=int(nx), ny=int(ny), paths=paths,
                gamma=float(gamma_out or 1.4), **series)


# ---------------------------------------------------------------- Poisson
class Poisson2D:
    """流体掩膜上的二维 Poisson：lap(psi)=src。

    Neumann 面：dpsi/dn 由 gx, gy 给出（见类注释）。
    Dirichlet 面：开口边界节点取 psi=diri。

    矩阵只与 mask/网格/Dirichlet 开关有关，可重复用于所有快照。
    """

    def __init__(self, mask, dx, dy, dirichlet_open=False,
                 dirichlet_top_only=False, regularize=True):
        self.mask = np.asarray(mask, bool)
        self.dx = float(dx)
        self.dy = float(dy)
        self.dirichlet_open = bool(dirichlet_open)
        self.dirichlet_top_only = bool(dirichlet_top_only)
        self.regularize = bool(regularize)
        ny, nx = self.mask.shape
        self.shape = (ny, nx)
        self.idx = -np.ones((ny, nx), np.int64)
        self.idx[self.mask] = np.arange(int(self.mask.sum()))
        self.n = int(self.mask.sum())
        if self.n == 0:
            raise ValueError("Poisson 区域为空。")
        self.open_node = np.zeros((ny, nx), bool)
        self.open_node[0, :] |= self.mask[0, :]
        self.open_node[-1, :] |= self.mask[-1, :]
        self.open_node[:, 0] |= self.mask[:, 0]
        self.open_node[:, -1] |= self.mask[:, -1]
        # Dirichlet 施加位置：默认所有开口边；空腔可只取顶边
        self.dir_node = self.open_node.copy()
        if self.dirichlet_top_only:
            self.dir_node = np.zeros((ny, nx), bool)
            self.dir_node[-1, :] = self.mask[-1, :]

        # 缺失邻居的面：记录节点与方向，用于 RHS 的 ghost 项
        self.faces = []  # (node_index, axis, sign) sign=+1 表示左侧/下侧
        js, iis = np.nonzero(self.mask)
        for j, i in zip(js, iis):
            k = self.idx[j, i]
            # 左
            if i == 0 or not self.mask[j, i - 1]:
                self.faces.append((k, 0, +1, j, i))
            # 右
            if i == nx - 1 or not self.mask[j, i + 1]:
                self.faces.append((k, 0, -1, j, i))
            # 下
            if j == 0 or not self.mask[j - 1, i]:
                self.faces.append((k, 1, +1, j, i))
            # 上
            if j == ny - 1 or not self.mask[j + 1, i]:
                self.faces.append((k, 1, -1, j, i))
        self.faces = np.asarray(self.faces, int) if self.faces else \
            np.zeros((0, 5), int)

        # 固体面（非开口）的 g 强制为 0
        self.solid_face = np.zeros(len(self.faces), bool)
        for q, (k, ax, sgn, j, i) in enumerate(self.faces):
            if not self.open_node[j, i]:
                self.solid_face[q] = True

        self.lu = self._assemble()

    def _assemble(self):
        ny, nx = self.shape
        cx = 1.0 / self.dx ** 2
        cy = 1.0 / self.dy ** 2
        rows, cols, vals = [], [], []
        js, iis = np.nonzero(self.mask)
        for j, i in zip(js, iis):
            k = self.idx[j, i]
            if self.dirichlet_open and self.dir_node[j, i]:
                rows.append(k)
                cols.append(k)
                vals.append(1.0)
                continue
            diag = -2.0 * cx - 2.0 * cy
            for dj, di, c in ((-1, 0, cy), (1, 0, cy),
                              (0, -1, cx), (0, 1, cx)):
                jj, ii = j + dj, i + di
                if 0 <= jj < ny and 0 <= ii < nx and self.mask[jj, ii]:
                    rows.append(k)
                    cols.append(self.idx[jj, ii])
                    vals.append(c)
                else:
                    # Neumann 镜像 ghost = 中心值，给对角补 +c
                    diag += c
            rows.append(k)
            cols.append(k)
            vals.append(diag)
        A = coo_matrix((vals, (rows, cols)), shape=(self.n, self.n)).tocsr()
        # 全 Neumann 的常数零空间：加极小对角正则，解后去均值
        if not self.dirichlet_open and self.regularize:
            dg = A.diagonal()
            scale = float(np.max(np.abs(dg))) if dg.size else 1.0
            eps = max(1e-14, 1e-9 * scale)
            A = A + eps * eye(self.n, format="csr")
        try:
            return splu(A.tocsc())
        except Exception:  # pragma: no cover
            return A

    def _solve_lin(self, A, b):
        if hasattr(A, "solve"):
            if np.iscomplexobj(b):
                br = np.ascontiguousarray(np.real(b))
                bi = np.ascontiguousarray(np.imag(b))
                return A.solve(br) + 1j * A.solve(bi)
            return A.solve(np.ascontiguousarray(b))
        return spsolve(A, b)

    def solve(self, src, gx=None, gy=None, diri=None):
        """src [ny,nx]（实数或复数）；gx/gy 为开口面的 -m'_n
        （按本类约定：左/右开口都传 m'_x，下/上开口都传 m'_y；
        固体面自动置 0）。复数输入返回复数势。
        """
        ny, nx = self.shape
        S = np.array(src, copy=True)
        if not np.iscomplexobj(S):
            S = S.astype(float)
        S = np.where(self.mask, S, 0.0)
        S = _fill_nearest(S, self.mask)
        dt = np.result_type(S.dtype, np.float64)
        gx = np.zeros_like(S, dtype=dt) if gx is None else np.asarray(gx)
        gy = np.zeros_like(S, dtype=dt) if gy is None else np.asarray(gy)
        gx = np.where(self.mask, _fill_nearest(gx, self.mask), 0.0)
        gy = np.where(self.mask, _fill_nearest(gy, self.mask), 0.0)

        # 固体面 g=0
        gf = np.zeros(len(self.faces), dtype=dt)
        for q, (k, ax, sgn, j, i) in enumerate(self.faces):
            if self.solid_face[q]:
                continue
            # 左/右都用 m_x，下/上都用 m_y；方向符号在下面处理
            gf[q] = gx[j, i] if ax == 0 else gy[j, i]

        # 纯 Neumann 的可解性：使 sum(src)*A = 边界通量
        if not self.dirichlet_open:
            area = self.n * self.dx * self.dy
            Ssum = np.sum(S[self.mask]) * self.dx * self.dy
            F = 0.0
            for q, (k, ax, sgn, j, i) in enumerate(self.faces):
                g = gf[q]
                # ghost 的外法向梯度：左侧/下侧为 +g，右/上为 -g
                g_out = g if sgn > 0 else -g
                F += g_out * (self.dy if ax == 0 else self.dx)
            S = S.copy()
            S[self.mask] += (F - Ssum) / area

        # 节点编号顺序与 self.idx（np.nonzero 的 C 序）一致
        b = np.asarray(S[self.mask], dtype=dt).copy()
        for q, (k, ax, sgn, j, i) in enumerate(self.faces):
            g_out = gf[q] if sgn > 0 else -gf[q]
            # b -= g_out/h
            b[k] -= g_out / (self.dx if ax == 0 else self.dy)

        if self.dirichlet_open:
            D = np.zeros_like(S) if diri is None else np.asarray(diri)
            for j, i in zip(*np.nonzero(self.dir_node & self.mask)):
                k = self.idx[j, i]
                b[k] = D[j, i]

        out = self._solve_lin(self.lu, b)
        if not self.dirichlet_open:
            out = out - np.mean(out)
        psi = np.full(self.shape, np.nan, dtype=dt)
        psi[self.mask] = out
        return psi


# ---------------------------------------------------------------- 梯度
def grad2d(Z, dx, dy):
    """返回 (dZ/dx, dZ/dy)，边界单侧差分；要求 Z 已填满。"""
    gy, gx = np.gradient(np.asarray(Z), dy, dx)
    return gx, gy


def lap_compact(Z, dx, dy):
    """与 Poisson 五点格式一致的紧凑 Laplacian（内部）。"""
    Z = np.asarray(Z)
    L = np.zeros_like(Z)
    L[1:-1, 1:-1] = (
        (Z[1:-1, 2:] - 2.0 * Z[1:-1, 1:-1] + Z[1:-1, :-2]) / dx ** 2 +
        (Z[2:, 1:-1] - 2.0 * Z[1:-1, 1:-1] + Z[:-2, 1:-1]) / dy ** 2)
    return L


def div_central(mx, my, dx, dy):
    """中心差分散度（内部与 np.gradient 一致）。"""
    gy, _ = np.gradient(np.asarray(my), dy, dx)
    _, gx = np.gradient(np.asarray(mx), dy, dx)
    return gx + gy


# ---------------------------------------------------------------- 三模态分解
def _taper_open_flux(gx, gy, mask, d0=3.0):
    """把开口 Neumann 通量在靠近固体壁/角点的 3 个格点内锥化到 0。

    -m'_n 在壁面附近不可靠；角点处“开口面非零通量 + 固体面零通量”
    会让 Poisson 势出现网格尺度奇异。这里用距固体距离做平滑锥化。
    """
    d = distance_transform_edt(mask)
    t = np.clip((d - 1.0) / float(d0), 0.0, 1.0)
    return np.asarray(gx) * t, np.asarray(gy) * t


def _edge_taper(mask, w=8):
    """距计算域外边 w 个格点内把源项锥化到 0，抑制人工边界驱动。"""
    ny, nx = mask.shape
    jj, ii = np.indices((ny, nx))
    d = np.minimum(np.minimum(ii, nx - 1 - ii),
                   np.minimum(jj, ny - 1 - jj))
    return np.clip(d / float(w), 0.0, 1.0)


def _tmean(A, mask):
    """时间平均（掩膜外先用最近值填，避免 nanmean 空切片警告）。"""
    B = _fill_nearest(np.where(mask, A, np.nan), mask)
    return B.mean(axis=0)


def _tfe_time(inst, mean, mask, dx, dy, times, gamma, R=R_AIR):
    """时域 TFE 源项/通量（论文式 7.1–7.6；忽略粘性应力）。

    返回 terms dict（[N,ny,nx]）与 integ（体积积分）诊断。
    """
    rho = inst["rho"]
    u, v, w, p = inst["u"], inst["v"], inst["w"], inst["p"]
    N = rho.shape[0]
    cp = gamma * R / (gamma - 1.0)
    cv = R / (gamma - 1.0)

    T = p / (rho * R)
    S = cv * np.log(p / rho ** gamma)
    H = cp * T + 0.5 * (u * u + v * v + w * w)
    rhoT = rho * T

    Tm = _tmean(T, mask)
    Sm = _tmean(S, mask)
    Hm = _tmean(H, mask)
    rhoTm = _tmean(rhoT, mask)
    pm = np.asarray(mean["p"])
    rhom = np.asarray(mean["rho"])
    um, vm, wm = (np.asarray(mean[k]) for k in ("u", "v", "w"))
    cm = np.sqrt(gamma * pm / rhom)
    Mx, My, Mz = um / cm, vm / cm, wm / cm
    M2 = Mx * Mx + My * My + Mz * Mz

    dSdt = np.gradient(S, times, axis=0, edge_order=1)

    def fill(A):
        return _fill_nearest(np.where(mask, A, np.nan), mask)

    cor, tgs = [], []
    for k in range(N):
        uf, vf, wf = fill(u[k]), fill(v[k]), fill(w[k])
        Tf, Sf = fill(T[k]), fill(S[k])
        gwy, gwx = np.gradient(wf, dy, dx)
        wx, wy = gwy, -gwx          # d/dz = 0
        gvy, gvx = np.gradient(vf, dy, dx)
        guy, gux = np.gradient(uf, dy, dx)
        wz = gvx - guy
        cor.append((wy * wf - wz * vf,
                    wz * uf - wx * wf,
                    wx * vf - wy * uf))
        gyS, gxS = np.gradient(Sf, dy, dx)
        tgs.append((Tf * gxS, Tf * gyS, np.zeros_like(Tf)))
    cor = [np.asarray(c) for c in cor]
    tgs = [np.asarray(c) for c in tgs]
    corm = [np.nanmean(c, axis=0) for c in cor]
    tgsm = [np.nanmean(c, axis=0) for c in tgs]

    keys = ("alpha1x", "alpha1y", "alpha1z", "alpha2x", "alpha2y",
            "alpha_x", "alpha_y", "alpha_z",
            "HA", "HT", "HB", "H", "T", "S",
            "srcB", "srcA", "srcT", "srcS", "srcTot",
            "divFluxB", "divFluxA", "divFluxT")
    out = {k: [] for k in keys}
    for k in range(N):
        Bx, By, Bz = inst["Bx"][k], inst["By"][k], inst["Bz"][k]
        Ax, Ay = inst["Ax"][k], inst["Ay"][k]
        Tx, Ty = inst["Tx"][k], inst["Ty"][k]
        a1x = cor[k][0] - corm[0]
        a1y = cor[k][1] - corm[1]
        a1z = cor[k][2] - corm[2]
        a2x = -(tgs[k][0] - tgsm[0])
        a2y = -(tgs[k][1] - tgsm[1])
        a2z = np.zeros_like(a2x)
        ax, ay, az = a1x + a2x, a1y + a2y, a1z + a2z

        pp = p[k] - pm
        Sp = S[k] - Sm
        MgradA = Mx * (-Ax) + My * (-Ay)
        HA = (pp / rhom) * (1.0 - M2) - (cm / rhom) * MgradA
        HT = (cm ** 2 / (gamma - 1.0)) * (Sp / cp) * \
            (1.0 + (gamma - 1.0) * M2)
        HB = (cm / rhom) * (Mx * Bx + My * By + Mz * Bz)
        Hp = H[k] - Hm

        srcB = -(Bx * ax + By * ay + Bz * az)
        srcA = -(Ax * ax + Ay * ay)
        srcT = -(Tx * ax + Ty * ay)
        srcS = (rhoT[k] - rhoTm) * dSdt[k]
        src = srcB + srcA + srcT + srcS

        divB = div_central(fill(Hp * Bx), fill(Hp * By), dx, dy)
        divA = div_central(fill(Hp * Ax), fill(Hp * Ay), dx, dy)
        divT = div_central(fill(Hp * Tx), fill(Hp * Ty), dx, dy)

        for name, arr in (("alpha1x", a1x), ("alpha1y", a1y),
                          ("alpha1z", a1z), ("alpha2x", a2x),
                          ("alpha2y", a2y), ("alpha_x", ax),
                          ("alpha_y", ay), ("alpha_z", az),
                          ("HA", HA), ("HT", HT), ("HB", HB),
                          ("H", Hp), ("T", T[k] - Tm), ("S", Sp),
                          ("srcB", srcB), ("srcA", srcA), ("srcT", srcT),
                          ("srcS", srcS), ("srcTot", src),
                          ("divFluxB", divB), ("divFluxA", divA),
                          ("divFluxT", divT)):
            out[name].append(arr)
    out = {k: np.asarray(v, float) for k, v in out.items()}

    inner = binary_erosion(mask, iterations=5)
    if inner.sum() < 16:
        inner = mask
    integ = {k: float(np.nansum(out[k][:, inner])) * dx * dy
             for k in ("srcB", "srcA", "srcT", "srcS", "srcTot",
                       "divFluxB", "divFluxA", "divFluxT")}
    resid = out["divFluxB"] + out["divFluxA"] + out["divFluxT"] - \
        out["srcTot"]
    bal = float(np.sqrt(np.nanmean(resid[:, inner] ** 2)) /
                max(np.sqrt(np.nanmean(out["srcTot"][:, inner] ** 2)),
                    1e-30))
    integ["balance_rel"] = bal
    integ["H_closure"] = float(
        np.sqrt(np.nanmean((out["HA"] + out["HT"] + out["HB"] -
                            out["H"])[:, inner] ** 2)) /
        max(np.sqrt(np.nanmean(out["H"][:, inner] ** 2)), 1e-30))
    return out, integ


def _tfe_freq(hb, prep, f0, gamma, mask, dx, dy, R=R_AIR):
    """单频 TFE 源项/通量（复幅值；二次量取周期平均 0.5 Re(a b*)）。"""
    rho, u, v, w, p = (prep["rho"], prep["u"], prep["v"], prep["w"],
                       prep["p"])
    times = prep["times"]
    N = rho.shape[0]
    cp = gamma * R / (gamma - 1.0)
    cv = R / (gamma - 1.0)
    T = p / (rho * R)
    S = cv * np.log(p / rho ** gamma)
    H = cp * T + 0.5 * (u * u + v * v + w * w)
    rhoT = rho * T
    Tm = _tmean(T, mask)
    Sm = _tmean(S, mask)
    Hm = _tmean(H, mask)
    rhoTm = _tmean(rhoT, mask)
    rm = _tmean(rho, mask)
    um, vm, wm = (_tmean(q, mask) for q in (u, v, w))
    pm = _tmean(p, mask)
    cm = np.sqrt(gamma * pm / rm)
    Mx, My, Mz = um / cm, vm / cm, wm / cm
    M2 = Mx * Mx + My * My + Mz * Mz
    om = 2.0 * np.pi * float(f0)

    def fill(A):
        return _fill_nearest(np.where(mask, A, np.nan), mask)

    cor, tgs = [], []
    for k in range(N):
        uf, vf, wf = fill(u[k]), fill(v[k]), fill(w[k])
        Tf, Sf = fill(T[k]), fill(S[k])
        gwy, gwx = np.gradient(wf, dy, dx)
        wx, wy = gwy, -gwx
        gvy, gvx = np.gradient(vf, dy, dx)
        guy, gux = np.gradient(uf, dy, dx)
        wz = gvx - guy
        cor.append(np.asarray((wy * wf - wz * vf,
                               wz * uf - wx * wf,
                               wx * vf - wy * uf)))
        gyS, gxS = np.gradient(Sf, dy, dx)
        tgs.append(np.asarray((Tf * gxS, Tf * gyS, np.zeros_like(Tf))))
    cor = np.asarray(cor)
    tgs = np.asarray(tgs)

    def dft(A):
        return dft_at(times, np.where(mask, A, 0.0), f0)

    a1x, a1y, a1z = dft(cor[:, 0]), dft(cor[:, 1]), dft(cor[:, 2])
    a2x, a2y = -dft(tgs[:, 0]), -dft(tgs[:, 1])
    a2z = np.zeros_like(a2x)
    ax, ay, az = a1x + a2x, a1y + a2y, a1z + a2z

    Bx, By, Bz = hb["Bx"], hb["By"], hb["Bz"]
    Ax, Ay = hb["Ax"], hb["Ay"]
    Tx, Ty = hb["Tx"], hb["Ty"]
    p_h, S_h = hb["p"], dft(S - Sm)
    H_h = dft(H - Hm)
    MgradA = Mx * (-Ax) + My * (-Ay)
    HA = (p_h / rm) * (1.0 - M2) - (cm / rm) * MgradA
    HT = (cm ** 2 / (gamma - 1.0)) * (S_h / cp) * \
        (1.0 + (gamma - 1.0) * M2)
    HB = (cm / rm) * (Mx * Bx + My * By + Mz * Bz)

    # 二次源项的周期平均（0.5 Re(a b*)）
    def qmean(a, b):
        return 0.5 * np.real(a * np.conj(b))

    srcB = -(qmean(Bx, ax) + qmean(By, ay) + qmean(Bz, az))
    srcA = -(qmean(Ax, ax) + qmean(Ay, ay))
    srcT = -(qmean(Tx, ax) + qmean(Ty, ay))
    srcS = qmean(dft(rhoT - rhoTm), 1j * om * S_h)
    src = srcB + srcA + srcT + srcS

    divB = div_central(fill(qmean(H_h, Bx)), fill(qmean(H_h, By)), dx, dy)
    divA = div_central(fill(qmean(H_h, Ax)), fill(qmean(H_h, Ay)), dx, dy)
    divT = div_central(fill(qmean(H_h, Tx)), fill(qmean(H_h, Ty)), dx, dy)

    out = dict(alpha1x=a1x, alpha1y=a1y, alpha1z=a1z,
               alpha2x=a2x, alpha2y=a2y,
               alpha_x=ax, alpha_y=ay, alpha_z=az,
               HA=HA, HT=HT, HB=HB, H=H_h, S=S_h, T=dft(T - Tm),
               srcB=srcB, srcA=srcA, srcT=srcT, srcS=srcS, srcTot=src,
               divFluxB=divB, divFluxA=divA, divFluxT=divT)
    out = {k: np.where(mask, v, np.nan) for k, v in out.items()}
    hb.update(out)

    inner = binary_erosion(mask, iterations=5)
    if inner.sum() < 16:
        inner = mask
    integ = {k: float(np.nansum(out[k][inner])) * dx * dy
             for k in ("srcB", "srcA", "srcT", "srcS", "srcTot",
                       "divFluxB", "divFluxA", "divFluxT")}
    integ["H_closure"] = float(
        np.sqrt(np.nanmean(np.abs(HA + HT + HB - H_h)[inner] ** 2)) /
        max(np.sqrt(np.nanmean(np.abs(H_h[inner]) ** 2)), 1e-30))
    return integ


def decompose(data, c0=343.0, boundary="open", source="density",
              thermal="doak", smooth=0.0, prog=None, cancel=None):
    """时域 Doak 三模态分解。

    boundary:
      open   —— 开口 Neumann，dpsi/dn=-m'_n（B'_n=0）
      psi0   —— 开口 psi'=0（Dirichlet）
      closed —— 所有边界 Neumann 0
    source:
      density —— lap(psi)=d(rho')/dt（论文/连续性方程，默认）
      divm    —— lap(psi)=-div(m')（与离散梯度自洽，divB 更干净）
    thermal:
      doak      —— lap(psi_A)=(1/c^2)d(p')/dt，psi_T=psi-psi_A（论文）
      isentropic—— psi_A=psi, psi_T=0（低马赫/等熵近似；空腔推荐）
    """
    boundary = str(boundary).lower()
    if boundary not in ("open", "psi0", "psi0all", "psi0wall", "closed"):
        boundary = "open"
    source = "divm" if str(source).lower() == "divm" else "density"
    thermal = "isentropic" if str(thermal).lower() in (
        "isentropic", "iso", "acoustic") else "doak"
    rho = np.asarray(data["rho"], float)
    u = np.asarray(data["u"], float)
    v = np.asarray(data["v"], float)
    w = np.asarray(data["w"], float)
    p = np.asarray(data["p"], float)
    times = np.asarray(data["times"], float)
    mask = np.asarray(data["mask"], bool)
    gu, gv = data["gu"], data["gv"]
    dx, dy = float(data["dx"]), float(data["dy"])
    gamma = float(data.get("gamma", 1.4) or 1.4)
    N, ny, nx = rho.shape
    if N < 2:
        raise ValueError("至少需要 2 个快照才能做时间导数。")
    if not np.all(np.isfinite(times)):
        raise ValueError("快照时间包含 NaN：无法做时间导数。")
    if np.any(np.diff(times) <= 0):
        raise ValueError("快照时间不是严格递增：请检查文件顺序/重启重复输出。")

    # 填洞（掩膜内），掩膜外留给梯度用最近值
    def clean(A):
        B = np.asarray(A, float).copy()
        B = np.where(mask, B, np.nan)
        B = _fill_nearest(B, mask)
        return B

    for k in range(N):
        rho[k] = clean(rho[k])
        u[k] = clean(u[k])
        v[k] = clean(v[k])
        w[k] = clean(w[k])
        p[k] = clean(p[k])

    if float(smooth) > 0:
        from scipy.ndimage import gaussian_filter
        s = float(smooth)
        for arr in (rho, u, v, w, p):
            for k in range(N):
                arr[k] = np.where(mask, gaussian_filter(arr[k], s,
                                                        mode="nearest"), np.nan)
                arr[k] = clean(arr[k])

    mr = rho * u
    mv = rho * v
    mw = rho * w
    mean = dict(rho=rho.mean(axis=0), u=u.mean(axis=0), v=v.mean(axis=0),
                w=w.mean(axis=0), p=p.mean(axis=0),
                mr=mr.mean(axis=0), mv=mv.mean(axis=0),
                mw=mw.mean(axis=0))
    if prog is not None:
        prog(0.05, "时间平均")

    # 时间导数（∂rho'/∂t、∂p'/∂t；均值项导数为 0）
    drho_dt = np.gradient(rho, times, axis=0, edge_order=1)
    dp_dt = np.gradient(p, times, axis=0, edge_order=1)

    # 两个 Poisson 求解器（矩阵只建一次）
    dirichlet_psi = boundary in ("psi0", "psi0all", "psi0wall")
    top_only = boundary in ("psi0", "psi0wall")
    solver_psi = Poisson2D(mask, dx, dy,
                           dirichlet_open=dirichlet_psi,
                           dirichlet_top_only=top_only, regularize=True)
    # psi_A：固体壁 Neumann 0；开口 Dirichlet psi
    # closed 时没有开口 Dirichlet，退化为全 Neumann
    solver_A = Poisson2D(mask, dx, dy,
                         dirichlet_open=(boundary in ("open", "psi0",
                                                      "psi0all",
                                                      "psi0wall")),
                         dirichlet_top_only=top_only, regularize=True)
    if prog is not None:
        prog(0.10, "Poisson 矩阵就绪")

    keys = ("Bx", "By", "Bz", "Ax", "Ay", "Tx", "Ty", "Ux", "Uy",
            "psi", "psiA", "psiT", "mx", "my", "mz",
            "u", "v", "w", "rho", "p")
    inst = {k: [] for k in keys}
    for k in range(N):
        if cancel is not None and cancel():
            raise RuntimeError("已取消")
        mx = mr[k] - mean["mr"]
        my = mv[k] - mean["mv"]
        mz = mw[k] - mean["mw"]
        mx = np.where(mask, mx, 0.0)
        my = np.where(mask, my, 0.0)
        mz = np.where(mask, mz, 0.0)
        if source == "divm":
            mxf = _fill_nearest(np.where(mask, mx, np.nan), mask)
            myf = _fill_nearest(np.where(mask, my, np.nan), mask)
            gmx, gmy = grad2d(mxf, dx, dy)
            src = np.where(mask, -(gmx + gmy), 0.0)
        else:
            src = np.where(mask, drho_dt[k], 0.0)
        srcA = np.where(mask, dp_dt[k] / (float(c0) ** 2), 0.0)
        if boundary in ("open", "psi0"):
            et = _edge_taper(mask)
            src = src * et
            srcA = srcA * et

        if boundary in ("closed", "psi0wall"):
            gx = np.zeros_like(mx)
            gy = np.zeros_like(my)
        else:
            gx, gy = _taper_open_flux(mx, my, mask)
        if boundary in ("psi0", "psi0all", "psi0wall"):
            psi = solver_psi.solve(src, gx=gx, gy=gy)
            diri = np.zeros_like(psi)
        else:
            psi = solver_psi.solve(src, gx=gx, gy=gy)
            diri = psi
        if thermal == "isentropic":
            psiA = psi.copy()
            psiT = np.zeros_like(psi)
        else:
            psiA = solver_A.solve(srcA, gx=None, gy=None, diri=diri)
            psiT = psi - psiA

        psi_f = _fill_nearest(psi, mask)
        psiA_f = _fill_nearest(psiA, mask)
        psiT_f = _fill_nearest(psiT, mask)
        gpx, gpy = grad2d(psi_f, dx, dy)
        gax, gay = grad2d(psiA_f, dx, dy)
        gtx, gty = grad2d(psiT_f, dx, dy)

        inst["mx"].append(mx)
        inst["my"].append(my)
        inst["mz"].append(mz)
        inst["Bx"].append(mx + gpx)
        inst["By"].append(my + gpy)
        inst["Bz"].append(mz)          # 2D 切片：dpsi/dz=0
        inst["Ax"].append(-gax)
        inst["Ay"].append(-gay)
        inst["Tx"].append(-gtx)
        inst["Ty"].append(-gty)
        inst["Ux"].append(-gpx)
        inst["Uy"].append(-gpy)
        inst["psi"].append(psi)
        inst["psiA"].append(psiA)
        inst["psiT"].append(psiT)
        inst["rho"].append(rho[k])
        inst["p"].append(p[k])
        inst["u"].append(u[k])
        inst["v"].append(v[k])
        inst["w"].append(w[k])
        if prog is not None:
            prog(0.10 + 0.85 * (k + 1) / N,
                 "分解快照 %d/%d" % (k + 1, N))

    inst = {k: np.asarray(v, float) for k, v in inst.items()}
    # 类 MPT 的声/水动力压力（时域：p_A = ∂ψ_A/∂t；频域 p_A=iωψ_A）
    pA = np.gradient(inst["psiA"], times, axis=0) if N > 1 else \
        np.zeros_like(inst["psiA"])
    inst["pA"] = pA
    inst["pH"] = inst["p"] - pA
    if prog is not None:
        prog(0.95, "TFE 源项")
    tfe, tfe_int = _tfe_time(inst, mean, mask, dx, dy, times, gamma)
    inst.update(tfe)
    rms = {k: np.sqrt(np.mean(v ** 2, axis=0)) for k, v in inst.items()
           if k not in ("psi", "psiA", "psiT")}
    rms["psi"] = np.sqrt(np.mean(inst["psi"] ** 2, axis=0))
    rms["psiA"] = np.sqrt(np.mean(inst["psiA"] ** 2, axis=0))
    rms["psiT"] = np.sqrt(np.mean(inst["psiT"] ** 2, axis=0))
    mean_fields = {k: v.mean(axis=0) for k, v in inst.items()}

    # 诊断量（内区，避开边界单侧差分）
    inner = binary_erosion(mask, iterations=5)
    if inner.sum() < 16:
        inner = mask
    bx, by = inst["Bx"], inst["By"]
    ax, ay = inst["Ax"], inst["Ay"]
    tx, ty = inst["Tx"], inst["Ty"]
    mx, my = inst["mx"], inst["my"]
    recon = (bx + ax + tx - mx)
    recon2 = (by + ay + ty - my)
    scale = max(float(np.nanmax(np.hypot(mx[:, inner], my[:, inner]))),
                1e-30)
    rec_err = float(np.nanmax(np.hypot(recon[:, inner], recon2[:, inner]))
                    / scale)

    # 注意：np.gradient 连用两次是宽模板（i±2），与 Poisson 的五点
    # Laplacian 不同。divB 用紧凑 Laplacian 计算，避免把离散模板差
    # 当成物理散度。
    divB, curlA, curlT = [], [], []
    for k in range(N):
        psif = _fill_nearest(np.where(mask, psi[k], np.nan), mask)
        pAf = _fill_nearest(np.where(mask, psiA[k], np.nan), mask)
        pTf = _fill_nearest(np.where(mask, psiT[k], np.nan), mask)
        mxf = _fill_nearest(np.where(mask, mx[k], np.nan), mask)
        myf = _fill_nearest(np.where(mask, my[k], np.nan), mask)
        divB.append(lap_compact(psif, dx, dy) + div_central(mxf, myf, dx, dy))
        # curl(A) = dAy/dx - dAx/dy，A=-grad(psi_A)
        gax, gay = grad2d(pAf, dx, dy)
        dAydx, _ = grad2d(-gay, dx, dy)
        _, dAxdy = grad2d(-gax, dx, dy)
        curlA.append(dAydx - dAxdy)
        gtx, gty = grad2d(pTf, dx, dy)
        dTydx, _ = grad2d(-gty, dx, dy)
        _, dTxdy = grad2d(-gtx, dx, dy)
        curlT.append(dTydx - dTxdy)
    divB = np.asarray(divB)
    curlA = np.asarray(curlA)
    curlT = np.asarray(curlT)

    # 数据自洽性：div(m') + d(rho')/dt（连续方程残差）
    cons = []
    for k in range(N):
        mxf = _fill_nearest(np.where(mask, mx[k], np.nan), mask)
        myf = _fill_nearest(np.where(mask, my[k], np.nan), mask)
        cons.append(div_central(mxf, myf, dx, dy) + drho_dt[k])
    cons = np.asarray(cons)

    def rms_zero_mean(A):
        Z = A[:, inner]
        Z = Z - Z.mean(axis=1, keepdims=True)
        return float(np.sqrt(np.mean(Z ** 2)))

    src_scale = float(np.sqrt(np.mean(
        (drho_dt[:, inner] - drho_dt[:, inner].mean(axis=1,
                                                     keepdims=True)) ** 2)))
    cons_rel = rms_zero_mean(cons) / max(src_scale, 1e-30)

    def rms_inner(A):
        Z = A[:, inner]
        Z = Z - Z.mean(axis=1, keepdims=True)
        return float(np.sqrt(np.mean(Z ** 2)))

    eB = float(np.nansum((bx[:, inner] ** 2 + by[:, inner] ** 2)))
    eA = float(np.nansum((ax[:, inner] ** 2 + ay[:, inner] ** 2)))
    eT = float(np.nansum((tx[:, inner] ** 2 + ty[:, inner] ** 2)))
    eM = float(np.nansum((mx[:, inner] ** 2 + my[:, inner] ** 2)))
    scaleB = max(eB, 1e-30)
    diag = {
        "N": int(N),
        "dt_med": float(np.median(np.diff(times))) if N > 1 else float("nan"),
        "recon_rel_err": rec_err,
        "continuity_rel": cons_rel,
        "divB_rel": rms_inner(divB) * max(dx, dy) /
                   max(np.sqrt(eB / max(inner.sum() * N, 1)), 1e-30),
        "curlA_rel": rms_inner(curlA) * max(dx, dy) /
                     max(np.sqrt(eA / max(inner.sum() * N, 1)), 1e-30),
        "curlT_rel": rms_inner(curlT) * max(dx, dy) /
                     max(np.sqrt(eT / max(inner.sum() * N, 1)), 1e-30),
        "energy_B": eB, "energy_A": eA, "energy_T": eT, "energy_M": eM,
        "frac_A": eA / max(eM, 1e-30),
        "frac_B": eB / max(eM, 1e-30),
        "frac_T": eT / max(eM, 1e-30),
        "boundary": boundary,
        "source": source,
        "thermal": thermal,
        "c0": float(c0),
        "inner_cells": int(inner.sum()),
        "tfe": tfe_int,
    }
    if prog is not None:
        prog(1.0, "分解完成")
    return dict(times=times, gu=gu, gv=gv, mask=mask, dx=dx, dy=dy,
                z=data.get("z"), inst=inst, rms=rms, mean=mean_fields,
                diag=diag, boundary=boundary, source=source,
                thermal=thermal, c0=float(c0),
                gamma_used=data.get("gamma"))


# ---------------------------------------------------------------- 频域单频
def _prepare_series(data, smooth=0.0):
    """清洗/平滑 rho,u,v,p（掩膜内），返回副本。"""
    mask = np.asarray(data["mask"], bool)
    rho = np.asarray(data["rho"], float).copy()
    u = np.asarray(data["u"], float).copy()
    v = np.asarray(data["v"], float).copy()
    w = np.asarray(data["w"], float).copy()
    p = np.asarray(data["p"], float).copy()

    def clean(A):
        B = np.where(mask, A, np.nan)
        B = _fill_nearest(B, mask)
        return np.where(mask, B, np.nan)

    for k in range(rho.shape[0]):
        rho[k] = clean(rho[k])
        u[k] = clean(u[k])
        v[k] = clean(v[k])
        w[k] = clean(w[k])
        p[k] = clean(p[k])
    if float(smooth) > 0:
        from scipy.ndimage import gaussian_filter
        for arr in (rho, u, v, w, p):
            for k in range(arr.shape[0]):
                arr[k] = np.where(mask, gaussian_filter(arr[k], float(smooth),
                                                        mode="nearest"), np.nan)
                arr[k] = clean(arr[k])
    return dict(rho=rho, u=u, v=v, w=w, p=p, mask=mask,
                times=np.asarray(data["times"], float))


def dft_at(times, A, f0, t0=None):
    """对 [N,ny,nx] 做单频复幅值（Hann 窗，相位参考 t0）。"""
    A = np.asarray(A)
    times = np.asarray(times, float)
    n = A.shape[0]
    if n < 2:
        return np.zeros(A.shape[1:], complex)
    w = np.hanning(n) if n >= 4 else np.ones(n)
    t0 = float(times[0]) if t0 is None else float(t0)
    ph = np.exp(-2j * np.pi * float(f0) * (times - t0))
    return (2.0 / np.sum(w)) * np.tensordot(w * ph, A, axes=(0, 0))


def decompose_freq(data, f0, c0=343.0, boundary="open", source="density",
                   thermal="doak", smooth=0.0, prog=None):
    """单频 Doak 三模态分解（复幅值）。

    lap(psi_hat)   = i*omega*rho_hat        （density）
                     或 -div(m_hat)          （divm）
    lap(psiA_hat)  = i*omega*p_hat/c0^2      （thermal='doak'）
    psiT_hat       = psi_hat - psiA_hat
    thermal='isentropic' 时 psiA_hat=psi_hat, psiT_hat=0。
    Bhat = m_hat + grad(psi_hat),  Ahat=-grad(psiA_hat),
    That=-grad(psiT_hat)
    """
    f0 = float(f0)
    if f0 <= 0:
        raise ValueError("f0 必须大于 0。")
    boundary = str(boundary).lower()
    if boundary not in ("open", "psi0", "psi0all", "psi0wall", "closed"):
        boundary = "open"
    source = "divm" if str(source).lower() == "divm" else "density"
    thermal = "isentropic" if str(thermal).lower() in (
        "isentropic", "iso", "acoustic") else "doak"
    prep = _prepare_series(data, smooth)
    rho, u, v, w, p = (prep["rho"], prep["u"], prep["v"], prep["w"],
                       prep["p"])
    times, mask = prep["times"], prep["mask"]
    if not np.all(np.isfinite(times)):
        raise ValueError("快照时间包含 NaN：无法做单频 DFT。")
    gu, gv = data["gu"], data["gv"]
    dx, dy = float(data["dx"]), float(data["dy"])
    om = 2.0 * np.pi * f0
    gamma = float(data.get("gamma", 1.4) or 1.4)
    # DFT 前：去掉时间均值（避免 101325 Pa 的 DC 泄漏到 f0），
    # 掩膜外置 0（避免 NaN 通过 tensordot 污染全场）。
    rho_m = np.mean(rho, axis=0)
    u_m = np.mean(u, axis=0)
    v_m = np.mean(v, axis=0)
    w_m = np.mean(w, axis=0)
    p_m = np.mean(p, axis=0)
    rho0 = np.where(mask, rho - rho_m, 0.0)
    u0 = np.where(mask, u - u_m, 0.0)
    v0 = np.where(mask, v - v_m, 0.0)
    p0 = np.where(mask, p - p_m, 0.0)
    mx_full = rho * u
    my_full = rho * v
    mw_full = rho * w
    mx = np.where(mask, mx_full - mx_full.mean(axis=0), 0.0)
    my = np.where(mask, my_full - my_full.mean(axis=0), 0.0)
    mz = np.where(mask, mw_full - mw_full.mean(axis=0), 0.0)
    if prog is not None:
        prog(0.05, "DFT：rho, u, v, p")
    rho_h = dft_at(times, rho0, f0)
    u_h = dft_at(times, u0, f0)
    v_h = dft_at(times, v0, f0)
    p_h = dft_at(times, p0, f0)
    if prog is not None:
        prog(0.18, "DFT：动量密度 (rho*u)")
    mx_h = dft_at(times, mx, f0)
    my_h = dft_at(times, my, f0)
    mz_h = dft_at(times, mz, f0)
    for Z in (rho_h, u_h, v_h, p_h, mx_h, my_h, mz_h):
        Z[~mask] = 0.0

    top_only = boundary in ("psi0", "psi0wall")
    solver_psi = Poisson2D(mask, dx, dy,
                           dirichlet_open=(boundary in ("psi0", "psi0all",
                                                        "psi0wall")),
                           dirichlet_top_only=top_only)
    solver_A = Poisson2D(mask, dx, dy,
                         dirichlet_open=(boundary in ("open", "psi0",
                                                      "psi0all",
                                                      "psi0wall")),
                         dirichlet_top_only=top_only)
    if prog is not None:
        prog(0.25, "Poisson 矩阵就绪")

    if source == "divm":
        mxf = _fill_nearest(np.where(mask, mx_h, np.nan), mask)
        myf = _fill_nearest(np.where(mask, my_h, np.nan), mask)
        src = -div_central(mxf, myf, dx, dy)
    else:
        src = 1j * om * rho_h
    src = np.where(mask, src, 0.0)
    srcA = np.where(mask, 1j * om * p_h / float(c0) ** 2, 0.0)
    if boundary in ("open", "psi0"):
        et = _edge_taper(mask)
        src = src * et
        srcA = srcA * et

    if boundary in ("closed", "psi0wall"):
        gx = np.zeros_like(mx_h)
        gy = np.zeros_like(my_h)
    else:
        gx, gy = _taper_open_flux(mx_h, my_h, mask)
    if boundary in ("psi0", "psi0all", "psi0wall"):
        psi = solver_psi.solve(src, gx=gx, gy=gy)
        diri = np.zeros_like(psi)
    else:
        psi = solver_psi.solve(src, gx=gx, gy=gy)
        diri = psi
    if prog is not None:
        prog(0.55, "解 psi_hat")
    if thermal == "isentropic":
        psiA = psi.copy()
        psiT = np.zeros_like(psi)
    else:
        psiA = solver_A.solve(srcA, gx=None, gy=None, diri=diri)
        psiT = psi - psiA
    if prog is not None:
        prog(0.75, "梯度与三模态")

    psif = _fill_nearest(psi, mask)
    pAf = _fill_nearest(psiA, mask)
    pTf = _fill_nearest(psiT, mask)
    gpx, gpy = grad2d(psif, dx, dy)
    gax, gay = grad2d(pAf, dx, dy)
    gtx, gty = grad2d(pTf, dx, dy)
    hb = dict(mx=mx_h, my=my_h, mz=mz_h,
              Bx=mx_h + gpx, By=my_h + gpy, Bz=mz_h,
              Ax=-gax, Ay=-gay, Tx=-gtx, Ty=-gty,
              Ux=-gpx, Uy=-gpy,
              psi=psi, psiA=psiA, psiT=psiT,
              p=p_h, rho=rho_h,
              pA=1j * om * psiA, pH=p_h - 1j * om * psiA)
    hb = {k: (np.where(mask, v, np.nan) if np.ndim(v) == 2 else v)
          for k, v in hb.items()}
    if prog is not None:
        prog(0.90, "TFE 源项")
    tfe_int = _tfe_freq(hb, prep, f0, gamma, mask, dx, dy)

    # 诊断（内区）
    inner = binary_erosion(mask, iterations=5)
    if inner.sum() < 16:
        inner = mask
    rec = (hb["Bx"] + hb["Ax"] + hb["Tx"] - hb["mx"])
    rec2 = (hb["By"] + hb["Ay"] + hb["Ty"] - hb["my"])
    scale = float(np.nanmax(np.hypot(np.abs(hb["mx"][inner]),
                                     np.abs(hb["my"][inner]))))
    rec_err = float(np.nanmax(np.hypot(np.abs(rec[inner]),
                                       np.abs(rec2[inner]))) /
                    max(scale, 1e-30))

    def energy(a, b):
        return float(np.nansum(np.abs(a[inner]) ** 2 +
                               np.abs(b[inner]) ** 2))

    eB = energy(hb["Bx"], hb["By"])
    eA = energy(hb["Ax"], hb["Ay"])
    eT = energy(hb["Tx"], hb["Ty"])
    eM = energy(hb["mx"], hb["my"])
    eTot = eB + eA + eT
    psi_f = _fill_nearest(hb["psi"], mask)
    mxf = _fill_nearest(hb["mx"], mask)
    myf = _fill_nearest(hb["my"], mask)
    divB = lap_compact(psi_f, dx, dy) + div_central(mxf, myf, dx, dy)
    divB = divB[inner] - np.mean(divB[inner])
    divB_rel = float(np.sqrt(np.mean(np.abs(divB) ** 2)) * max(dx, dy) /
                     max(np.sqrt(eB / max(inner.sum(), 1)), 1e-30))
    try:
        span = float(np.nanmax(times) - np.nanmin(times))
    except Exception:
        span = float("nan")
    diag = {
        "mode": "freq", "f0": f0, "omega": om, "N": int(len(times)),
        "span": span,
        "df": (1.0 / span if np.isfinite(span) and span > 0 else
               float("nan")),
        "cycles": (f0 * span if np.isfinite(span) else float("nan")),
        "recon_rel_err": rec_err,
        "divB_rel": divB_rel,
        "energy_B": eB, "energy_A": eA, "energy_T": eT, "energy_M": eM,
        "frac_A": eA / max(eTot, 1e-30),
        "frac_B": eB / max(eTot, 1e-30),
        "frac_T": eT / max(eTot, 1e-30),
        "boundary": boundary, "source": source, "thermal": thermal,
        "c0": float(c0), "inner_cells": int(inner.sum()),
        "tfe": tfe_int,
    }
    if prog is not None:
        prog(1.0, "频域分解完成")
    return dict(mode="freq", f0=f0, gu=gu, gv=gv, mask=mask,
                dx=dx, dy=dy, z=data.get("z"), hat=hb, diag=diag,
                boundary=boundary, source=source, thermal=thermal,
                c0=float(c0), times=times)


# ---------------------------------------------------------------- 派生场
FIELD_DEFS = {
    "Bmag": ("|B'| 涡模态", "abs"),
    "Amag": ("声模态 |grad psi_A|", "abs"),
    "Tmag": ("热模态 |grad psi_T|", "abs"),
    "Umag": ("无旋总 |grad psi|", "abs"),
    "mmag": ("动量脉动 |m'|", "abs"),
    "Bx": ("B'_x", "signed"),
    "By": ("B'_y", "signed"),
    "Ax": ("A_x = -d psi_A/dx", "signed"),
    "Ay": ("A_y = -d psi_A/dy", "signed"),
    "Tx": ("T_x = -d psi_T/dx", "signed"),
    "Ty": ("T_y = -d psi_T/dy", "signed"),
    "Ux": ("U_x = -d psi/dx", "signed"),
    "Uy": ("U_y = -d psi/dy", "signed"),
    "psi": ("psi'", "signed"),
    "psiA": ("psi'_A", "signed"),
    "psiT": ("psi'_T", "signed"),
    "pA": ("p_A（i w psi_A 或 d psi_A/dt）", "signed"),
    "pH": ("p_H（p - p_A）", "signed"),
    "p": ("p（总压脉动）", "signed"),
    "rho": ("rho（总密度）", "signed"),
    # ---- TFE 源项 / 通量（论文 §7–9）----
    "alpha1x": ("alpha1_x = (w x u)'_x", "signed"),
    "alpha1y": ("alpha1_y = (w x u)'_y", "signed"),
    "alpha2x": ("alpha2_x = -(T dS/dx)'", "signed"),
    "alpha2y": ("alpha2_y = -(T dS/dy)'", "signed"),
    "alpha_x": ("alpha_x", "signed"),
    "alpha_y": ("alpha_y", "signed"),
    "HA": ("H'_A（声学焓）", "signed"),
    "HT": ("H'_T（热焓）", "signed"),
    "HB": ("H'_B（湍流焓）", "signed"),
    "H": ("H' 总脉动焓", "signed"),
    "S": ("S' 熵脉动", "signed"),
    "T": ("T' 温度脉动", "signed"),
    "srcB": ("源 -B'.alpha'（涡）", "signed"),
    "srcA": ("源 -A.alpha'（声）", "signed"),
    "srcT": ("源 -T.alpha'（热）", "signed"),
    "srcS": ("源 +(rhoT)'dS'/dt（熵耗散）", "signed"),
    "srcTot": ("源项总和", "signed"),
    "divFluxB": ("div(H' B')", "signed"),
    "divFluxA": ("div(H' A)", "signed"),
    "divFluxT": ("div(H' T)", "signed"),
}


def field_array(res, key, stat="rms", index=0):
    """stat: inst / rms / mean（时域）或 abs / phase（频域）。

    返回 [ny,nx]，掩膜外 NaN。
    """
    if res.get("mode") == "freq":
        hb = res["hat"]
        mags = {"Bmag": ("Bx", "By"), "Amag": ("Ax", "Ay"),
                "Tmag": ("Tx", "Ty"), "Umag": ("Ux", "Uy"),
                "mmag": ("mx", "my")}
        if key in mags:
            a, b = mags[key]
            Z = np.hypot(np.abs(hb[a]), np.abs(hb[b]))
            return np.where(res["mask"], Z, np.nan)
        Z = hb.get(key)
        if Z is None:
            raise KeyError(key)
        if stat == "phase":
            Z = np.angle(Z)
        elif stat == "real":
            Z = np.real(Z)
        else:
            Z = np.abs(Z)
        return np.where(res["mask"], Z, np.nan)

    if key in ("Bmag", "Amag", "Tmag", "Umag", "mmag"):
        base = {"Bmag": ("Bx", "By"), "Amag": ("Ax", "Ay"),
                "Tmag": ("Tx", "Ty"), "Umag": ("Ux", "Uy"),
                "mmag": ("mx", "my")}[key]
        if stat == "inst":
            a = res["inst"][base[0]][index]
            b = res["inst"][base[1]][index]
        elif stat == "mean":
            a = res["mean"][base[0]]
            b = res["mean"][base[1]]
        else:
            a = res["rms"][base[0]]
            b = res["rms"][base[1]]
        Z = np.hypot(a, b)
    else:
        if stat == "inst":
            Z = res["inst"][key][index]
        elif stat == "mean":
            Z = res["mean"][key]
        else:
            Z = res["rms"][key]
    Z = np.asarray(Z, float)
    return np.where(res["mask"], Z, np.nan)


# ---------------------------------------------------------------- 探针与谱
def probe_series(res, x_mm, y_mm):
    gu = res["gu"] * 1000.0
    gv = res["gv"] * 1000.0
    i = int(np.argmin(np.abs(gu - float(x_mm))))
    j = int(np.argmin(np.abs(gv - float(y_mm))))
    if not res["mask"][j, i]:
        # 找最近流体点
        js, iis = np.nonzero(res["mask"])
        d = (gu[iis] - np.asarray(gu)[i]) ** 2 + \
            (gv[js] - np.asarray(gv)[j]) ** 2
        k = int(np.argmin(d))
        j, i = js[k], iis[k]
    out = dict(x_mm=float(gu[i]), y_mm=float(gv[j]), i=i, j=j,
               times=res["times"])
    for k in ("p", "rho", "mx", "my", "Bx", "By", "Ax", "Ay", "Tx", "Ty",
              "Ux", "Uy", "psi", "psiA", "psiT"):
        out[k] = res["inst"][k][:, j, i]
    return out


def psd(series, dt, detrend=True):
    """Hann 窗单边 PSD；返回 f, Pxx。"""
    x = np.asarray(series, float)
    n = len(x)
    if n < 3:
        return np.array([0.0]), np.array([0.0])
    x = x - np.mean(x)
    if detrend:
        t = np.arange(n)
        coef = np.polyfit(t, x, 1)
        x = x - np.polyval(coef, t)
    w = np.hanning(n)
    xw = x * w
    F = np.fft.rfft(xw)
    f = np.fft.rfftfreq(n, d=float(dt))
    U = np.sum(w ** 2)
    P = (np.abs(F) ** 2) / (U * len(x))
    if len(P) > 1:
        P[1:-1] *= 2.0
    return f, P


# ---------------------------------------------------------------- 分离泡/相位
def _roi_idx(gu_mm, gv_mm, roi):
    x0, x1, y0, y1 = [float(v) for v in roi]
    ix = np.flatnonzero((gu_mm >= x0) & (gu_mm <= x1))
    iy = np.flatnonzero((gv_mm >= y0) & (gv_mm <= y1))
    if len(ix) == 0 or len(iy) == 0:
        raise ValueError("ROI 内没有网格点：检查 x/y 范围。")
    return iy, ix


def separation_bubble_area(data, roi, uth=0.05, smooth=1.0,
                           component="largest", seed_mm=None):
    """用 u< -uth 的连通域面积作为分离泡面积 A_SB(t)。

    roi = (x0,x1,y0,y1) mm；component:
      largest —— ROI 内最大连通域
      seed    —— 包含 seed_mm 的连通域（没有则退化为 largest）
      all     —— ROI 内所有反向流区
    """
    from scipy.ndimage import gaussian_filter, label
    gu = np.asarray(data["gu"]) * 1e3
    gv = np.asarray(data["gv"]) * 1e3
    iy, ix = _roi_idx(gu, gv, roi)
    U = np.array(data["u"][:, iy][:, :, ix], copy=True)
    M = np.asarray(data["mask"])[np.ix_(iy, ix)]
    dx, dy = float(data["dx"]), float(data["dy"])
    uth = abs(float(uth))
    if float(smooth) > 0:
        for k in range(U.shape[0]):
            U[k] = np.where(M, gaussian_filter(np.where(M, U[k], 0.0),
                                               float(smooth),
                                               mode="nearest"), 0.0)
    neg = (U < -uth) & M[None, :, :]
    areas = np.zeros(U.shape[0])
    for k in range(U.shape[0]):
        if component == "all":
            areas[k] = np.count_nonzero(neg[k]) * dx * dy
            continue
        lab, n = label(neg[k])
        if n == 0:
            areas[k] = 0.0
            continue
        chosen = 0
        if component == "seed" and seed_mm is not None:
            j0 = int(np.argmin(np.abs(gv[iy] - float(seed_mm[1]))))
            i0 = int(np.argmin(np.abs(gu[ix] - float(seed_mm[0]))))
            chosen = lab[j0, i0]
        if chosen == 0:
            sizes = np.bincount(lab.ravel())
            sizes[0] = 0
            chosen = int(np.argmax(sizes))
        areas[k] = np.count_nonzero(lab == chosen) * dx * dy
    return dict(times=np.asarray(data["times"], float), area=areas,
                roi=tuple(roi), uth=uth, component=component,
                smooth=float(smooth), dx=dx, dy=dy)


def roi_mean_series(data, res, key, roi):
    """时域分解结果在 ROI 内的空间平均时间序列。"""
    if res is None or res.get("mode") == "freq":
        raise ValueError("ROI 源项相位需要时域分解结果。")
    gu = np.asarray(data["gu"]) * 1e3
    gv = np.asarray(data["gv"]) * 1e3
    iy, ix = _roi_idx(gu, gv, roi)
    M = np.asarray(data["mask"])[np.ix_(iy, ix)]
    A = np.asarray(res["inst"][key])[:, iy][:, :, ix]
    return np.array([np.nanmean(A[k][M]) if M.any() else np.nan
                     for k in range(A.shape[0])])


def bottom_pressure_series(data, res, region, kind="pA"):
    """腔底区域平均的 p_A（需 res）或总压 p。"""
    gu = np.asarray(data["gu"]) * 1e3
    gv = np.asarray(data["gv"]) * 1e3
    iy, ix = _roi_idx(gu, gv, region)
    M = np.asarray(data["mask"])[np.ix_(iy, ix)]
    times = np.asarray(data["times"], float)
    if kind == "p":
        A = np.asarray(data["p"])[:, iy][:, :, ix]
        t0 = times[0]
        series = np.array([np.nanmean(A[k][M]) if M.any() else np.nan
                           for k in range(A.shape[0])])
        return series - np.nanmean(series), times, "p_total", "Pa"
    if res is None:
        raise ValueError("p_A 需要先运行分解。")
    if res.get("mode") == "freq":
        PA = np.asarray(res["hat"]["pA"])[np.ix_(iy, ix)]
        PA_avg = np.nanmean(PA)
        om = 2.0 * np.pi * float(res["f0"])
        t0 = times[0]
        series = np.real(PA_avg * np.exp(1j * om * (times - t0)))
        return series, times, "pA", "Pa"
    A = np.asarray(res["inst"]["pA"])[:, iy][:, :, ix]
    series = np.array([np.nanmean(A[k][M]) if M.any() else np.nan
                       for k in range(A.shape[0])])
    return series - np.nanmean(series), times, "pA", "Pa"


def mouth_mass_flow_derivative(data, res, f0, x_range=(0.0, 80.0),
                               y_mouth=0.0):
    """口部声学质量流率导数 dm_A/dt（二维，单位展向）。"""
    if res is None:
        raise ValueError("dm_A/dt 需要先运行分解。")
    gu = np.asarray(data["gu"]) * 1e3
    gv = np.asarray(data["gv"]) * 1e3
    times = np.asarray(data["times"], float)
    dx, dy = float(data["dx"]), float(data["dy"])
    ix = np.flatnonzero((gu >= float(x_range[0])) &
                        (gu <= float(x_range[1])))
    j = int(np.argmin(np.abs(gv - float(y_mouth))))
    if len(ix) == 0:
        raise ValueError("口部 x 范围没有网格点。")
    if res.get("mode") == "freq":
        psi = np.asarray(res["hat"]["psiA"], complex)
        psif = _fill_nearest(psi, data["mask"])
        _, gy = grad2d(psif, dx, dy)
        q = -gy[j, ix]
        m_hat = np.nansum(q) * dx
        om = 2.0 * np.pi * float(f0 or res.get("f0", 0.0))
        t0 = times[0]
        series = np.real(1j * om * m_hat * np.exp(1j * om * (times - t0)))
        return series, times, "dmA_dt", "kg/(m s^2)"
    A = np.asarray(res["inst"]["psiA"])
    m = np.zeros(A.shape[0])
    for k in range(A.shape[0]):
        psif = _fill_nearest(A[k], data["mask"])
        _, gy = grad2d(psif, dx, dy)
        m[k] = np.nansum(-gy[j, ix]) * dx
    series = np.gradient(m, times, edge_order=1)
    return series, times, "dmA_dt", "kg/(m s^2)"


def _hilbert_np(x):
    """解析信号（纯 NumPy FFT；避免 PyInstaller 下 scipy.signal 的
    “name 'obj' is not defined”）。"""
    x = np.asarray(x, float)
    n = x.size
    if n < 2:
        return np.zeros_like(x, dtype=complex)
    X = np.fft.fft(x)
    h = np.zeros(n)
    if n % 2 == 0:
        h[0] = 1.0
        h[n // 2] = 1.0
        h[1:n // 2] = 2.0
    else:
        h[0] = 1.0
        h[1:(n + 1) // 2] = 2.0
    return np.fft.ifft(X * h)


def _bandpass_fft(x, fs, f0, bw):
    """纯 NumPy FFT 带通（零化带外频点）。"""
    x = np.asarray(x, float)
    n = x.size
    if n < 4 or not np.isfinite(fs) or fs <= 0:
        return x - np.mean(x)
    x = x - np.mean(x)
    X = np.fft.rfft(x)
    f = np.fft.rfftfreq(n, d=1.0 / fs)
    lo = max(float(f0) - float(bw), 0.0)
    hi = min(float(f0) + float(bw), 0.48 * fs)
    mask = (f >= lo) & (f <= hi)
    X = np.where(mask, X, 0.0)
    return np.fft.irfft(X, n=n)


def tone_phase_analysis(times, a, b, f0, band=None, nbins=None):
    """两个实信号在 f0 的幅值/相位、带通相关、相位平均波形。"""
    times = np.asarray(times, float)
    a = np.asarray(a, float) - np.nanmean(a)
    b = np.asarray(b, float) - np.nanmean(b)
    n = len(times)
    if nbins is None:
        nbins = int(np.clip(n // 4, 6, 24))
    nbins = max(2, int(nbins))
    t0 = times[0]
    om = 2.0 * np.pi * float(f0)
    w = np.hanning(n) if n >= 4 else np.ones(n)
    ph = np.exp(-1j * om * (times - t0))
    A = (2.0 / np.sum(w)) * np.sum(w * ph * a)
    B = (2.0 / np.sum(w)) * np.sum(w * ph * b)
    fs = 1.0 / max(float(np.median(np.diff(times))), 1e-30)
    df = 1.0 / max(float(times[-1] - times[0]), 1e-30)
    bw = float(band) if band else max(2.0 * df, 0.05 * float(f0))
    corr = 0.0
    coh = 0.0
    dphi_h = float("nan")
    try:
        ab = _bandpass_fft(a, fs, f0, bw)
        bb = _bandpass_fft(b, fs, f0, bw)
        corr = float(np.corrcoef(ab, bb)[0, 1])
        if not np.isfinite(corr):
            corr = 0.0
        ha = _hilbert_np(ab)
        hb = _hilbert_np(bb)
        num = abs(np.mean(ha * np.conj(hb))) ** 2
        den = np.mean(np.abs(ha) ** 2) * np.mean(np.abs(hb) ** 2)
        coh = float(num / den) if den > 0 else 0.0
        dphi_h = float(np.angle(np.mean(ha * np.conj(hb))))
    except Exception:
        pass
    # 相位平均（按 f0 折叠）
    phase = np.mod(om * (times - t0), 2.0 * np.pi)
    idx = np.minimum((phase / (2.0 * np.pi) * nbins).astype(int), nbins - 1)
    pa = np.zeros(nbins)
    pb = np.zeros(nbins)
    for k in range(nbins):
        m = idx == k
        if m.any():
            pa[k] = np.mean(a[m])
            pb[k] = np.mean(b[m])
    # 归一化相位平均，便于同图比较
    sa = np.std(pa) if np.std(pa) > 0 else 1.0
    sb = np.std(pb) if np.std(pb) > 0 else 1.0
    return dict(
        f0=float(f0), ampA=abs(A), ampB=abs(B),
        phaseA=float(np.angle(A)), phaseB=float(np.angle(B)),
        dphi=float(np.angle(A) - np.angle(B)),
        dphi_h=dphi_h, corr=corr, coh=coh,
        df=df, bw=bw, fs=fs,
        phase_deg=np.linspace(0, 360, nbins, endpoint=False),
        a_phase=pa / sa, b_phase=pb / sb,
        a_raw=pa, b_raw=pb,
    )


def mode_energy_series(res):
    mask = res["mask"]
    out = {}
    for k, comps in (("B", ("Bx", "By")), ("A", ("Ax", "Ay")),
                     ("T", ("Tx", "Ty")), ("M", ("mx", "my"))):
        a = res["inst"][comps[0]]
        b = res["inst"][comps[1]]
        out[k] = np.nansum((a ** 2 + b ** 2)[:, mask], axis=1)
    return out


# ---------------------------------------------------------------- 导出
def write_csv(path, res, key, stat="rms", index=0):
    Z = field_array(res, key, stat=stat, index=index)
    gu, gv = res["gu"], res["gv"]
    with open(path, "w", encoding="utf-8-sig") as f:
        f.write("x_m,y_m,%s\n" % key)
        for j, y in enumerate(gv):
            for i, x in enumerate(gu):
                v = Z[j, i]
                f.write("%.9g,%.9g,%s\n" % (x, y, "" if not np.isfinite(v)
                                            else "%.9g" % v))


def write_vtu(path, res, stat="rms", index=0):
    """二维规则网格 VTK ImageData，ParaView 可直接打开。"""
    gu, gv = res["gu"], res["gv"]
    nx, ny = len(gu), len(gv)
    keys = ["Bmag", "Amag", "Tmag", "Umag", "mmag", "Bx", "By", "Ax",
            "Ay", "Tx", "Ty", "psi", "psiA", "psiT", "pA", "pH", "p",
            "rho", "srcB", "srcA", "srcT", "srcS", "srcTot",
            "divFluxB", "divFluxA", "divFluxT", "HA", "HT", "HB", "H",
            "S", "T", "alpha_x", "alpha_y"]
    with open(path, "w", encoding="utf-8") as f:
        f.write('<?xml version="1.0"?>\n')
        f.write('<VTKFile type="ImageData" version="0.1" '
                'byte_order="LittleEndian">\n')
        f.write('<ImageData WholeExtent="0 %d 0 %d 0 0" '
                'Origin="%.9g %.9g 0" Spacing="%.9g %.9g 1">\n'
                % (nx - 1, ny - 1, gu[0], gv[0], gu[1] - gu[0],
                   gv[1] - gv[0]))
        f.write('<Piece Extent="0 %d 0 %d 0 0">\n<PointData>\n'
                % (nx - 1, ny - 1))
        for k in keys:
            Z = field_array(res, k, stat=stat, index=index)
            Z = np.where(np.isfinite(Z), Z, 0.0)
            f.write('<DataArray type="Float32" Name="%s" '
                    'NumberOfComponents="1" format="ascii">\n' % k)
            f.write(" ".join("%.6g" % v for v in Z.ravel()))
            f.write('\n</DataArray>\n')
        Z = res["mask"].astype(np.int8)
        f.write('<DataArray type="Int8" Name="mask" '
                'NumberOfComponents="1" format="ascii">\n')
        f.write(" ".join(str(int(v)) for v in Z.ravel()))
        f.write('\n</DataArray>\n</PointData>\n')
        f.write('<CellData></CellData>\n</Piece>\n</ImageData>\n</VTKFile>\n')


# ---------------------------------------------------------------- 自检
def _synth_case(n=96, L=1.0):
    x = np.linspace(0, L, n)
    y = np.linspace(0, L, n)
    X, Y = np.meshgrid(x, y)
    dx = dy = x[1] - x[0]
    psi = np.sin(np.pi * X / L) * np.sin(np.pi * Y / L)
    src = -2.0 * (np.pi / L) ** 2 * psi
    gx, gy = grad2d(psi, dx, dy)
    # 无旋部分：-grad(psi)
    ax, ay = -gx, -gy
    # 有旋部分：流函数 phi，边界上法向为零 -> B_n=0
    phi = (np.sin(np.pi * X / L) ** 2) * (np.sin(np.pi * Y / L) ** 2)
    b_y, b_x = grad2d(phi, dx, dy)   # B = (dphi/dy, -dphi/dx)
    bx, by = b_y, -b_x
    mx = bx + ax
    my = by + ay
    return dict(x=x, y=y, dx=dx, dy=dy, mask=np.ones_like(X, bool),
                psi=psi, src=src, bx=bx, by=by, mx=mx, my=my)


def _synth_tfe(n=32, L=0.1, f0=500.0, N=20):
    """纯等熵声学场：alpha 与源项应接近 0，H'_A 应≈H'。"""
    x = np.linspace(0, L, n)
    X, Y = np.meshgrid(x, x)
    dx = dy = x[1] - x[0]
    psi = np.cos(np.pi * X / L) * np.cos(np.pi * Y / L)
    lap = -2.0 * (np.pi / L) ** 2 * psi
    rho0, p0, gam = 1.2, 101325.0, 1.4
    c0 = np.sqrt(gam * p0 / rho0)
    om = 2.0 * np.pi * f0
    times = np.arange(N) * (1.0 / f0 / 20.0)
    amp = 1e-3
    rho_h = lap / (1j * om)
    p_h = c0 ** 2 * rho_h
    gx, gy = grad2d(psi, dx, dy)
    mx, my = -gx, -gy
    rho = np.empty((N, n, n))
    u = np.empty_like(rho)
    v = np.empty_like(rho)
    w = np.zeros_like(rho)
    p = np.empty_like(rho)
    for k, t in enumerate(times):
        ph = np.exp(1j * om * t)
        rho[k] = rho0 + amp * np.real(rho_h * ph)
        u[k] = amp * np.real(mx * ph) / rho0
        v[k] = amp * np.real(my * ph) / rho0
        p[k] = p0 + amp * np.real(p_h * ph)
    return dict(times=times, gu=x, gv=x, mask=np.ones((n, n), bool),
                dx=dx, dy=dy, rho=rho, u=u, v=v, w=w, p=p, gamma=gam)


def selftest(logpath=None):
    lines = []

    def log(s):
        lines.append(str(s))
        print(s)

    try:
        s = _synth_case()
        mask = s["mask"]
        ps = Poisson2D(mask, s["dx"], s["dy"], dirichlet_open=False)
        # 开口 g = -m_n；矩形四边：左 -m_x? 用本类约定：gx=m_x, gy=m_y
        psi = ps.solve(s["src"], gx=s["mx"], gy=s["my"])
        gx, gy = grad2d(_fill_nearest(psi, mask), s["dx"], s["dy"])
        bx = s["mx"] - (-gx)  # B' = m' + grad(psi)
        by = s["my"] - (-gy)
        # 与解析 psi 比较（相差常数）
        pa = s["psi"] - np.mean(s["psi"])
        pb = psi - np.nanmean(psi[mask])
        err_psi = float(np.sqrt(np.nanmean((pa - pb) ** 2)) /
                        np.sqrt(np.nanmean(pa ** 2)))
        err_b = float(np.sqrt(np.nanmean((bx - s["bx"]) ** 2 +
                                         (by - s["by"]) ** 2)) /
                      max(np.sqrt(np.nanmean(s["bx"] ** 2 +
                                             s["by"] ** 2)), 1e-30))
        divb = grad2d(_fill_nearest(bx, mask), s["dx"], s["dy"])[0] + \
            grad2d(_fill_nearest(by, mask), s["dx"], s["dy"])[1]
        err_div = float(np.sqrt(np.nanmean(divb ** 2)) /
                        max(np.sqrt(np.nanmean(bx ** 2 + by ** 2)), 1e-30) *
                        s["dx"])
        log("合成场：psi 相对误差 %.3e，B 相对误差 %.3e，divB 无量纲 %.3e"
            % (err_psi, err_b, err_div))
        ok = (err_psi < 5e-2) and (err_b < 5e-2)

        st = _synth_tfe()
        rf = decompose_freq(st, f0=500.0, c0=343.0, boundary="closed",
                            source="density", thermal="isentropic",
                            smooth=0.0)
        tf = rf["diag"]["tfe"]
        hh = np.abs(rf["hat"]["H"])
        ss = np.abs(rf["hat"]["srcTot"])
        rel_src = float(np.nansum(ss) / max(np.nansum(hh), 1e-30))
        log("TFE 合成等熵场：|srcTot|/|H'| = %.3e，"
            "H 闭合误差 = %.3e" % (rel_src, tf["H_closure"]))
        ok = ok and (rel_src < 1e-2) and (tf["H_closure"] < 1e-2)

        # 纯 NumPy 相位分析路径（也验证冻结 exe 不再走 scipy.signal）
        tt = np.arange(400) * 2.5e-4
        aa = np.sin(2.0 * np.pi * 560.0 * tt)
        bb = np.sin(2.0 * np.pi * 560.0 * tt + 0.6)
        an = tone_phase_analysis(tt, aa, bb, 560.0)
        log("相位分析：corr=%.4f，dphi=%.4f rad，coh=%.4f"
            % (an["corr"], an["dphi"], an["coh"]))
        ok = ok and (abs(an["corr"]) > 0.8) and \
            (abs(abs(an["dphi"]) - 0.6) < 0.15) and (an["coh"] > 0.9)
        log("SELFTEST %s" % ("PASS" if ok else "FAIL"))
    except Exception:
        log("SELFTEST FAIL\n" + traceback.format_exc())
        ok = False
    txt = "\n".join(lines)
    if logpath:
        try:
            with open(logpath, "w", encoding="utf-8") as f:
                f.write(txt + "\n")
        except Exception:
            pass
    return ok


if __name__ == "__main__":
    import sys
    p = sys.argv[1] if len(sys.argv) > 1 else None
    raise SystemExit(0 if selftest(p) else 1)
