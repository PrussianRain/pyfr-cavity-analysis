# -*- coding: utf-8 -*-
"""
mpt3d_core.py —— 三维线性频域 Doak MPT（完整空间场）

在 mpt_core 的二维版本基础上：
  · 从 .pyfrs 取一个三维盒子内的所有 DG 解点；
  · 插值到 nx×ny×nz 三维网格；
  · f0 复幅值 ρ̂、p̂；
  · 三维 Poisson：∇²ψ̂ = iωρ̂，p̂_A = iωψ̂，p̂_H = p̂ − p̂_A。

仍为线性频域 MPT（密度源），但空间是完整三维；不含非线性源项。
"""

import os
import time
import traceback
import warnings
from concurrent.futures import (ThreadPoolExecutor, wait,
                                FIRST_COMPLETED)

import numpy as np

try:
    _trapz = np.trapezoid          # NumPy >= 2.0
except AttributeError:             # pragma: no cover
    _trapz = np.trapz
from scipy.ndimage import distance_transform_edt
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import bicgstab, LinearOperator
from scipy.spatial import cKDTree

import mpt_core as m2


def slice_box(sol, mesh, bounds):
    """取三维盒子内所有 DG 解点。bounds=(x0,x1,y0,y1,z0,z1)。"""
    x0, x1, y0, y1, z0, z1 = [float(v) for v in bounds]
    keys = ("x", "y", "z", "u", "v", "w", "p", "rho")
    acc = {k: [] for k in keys}
    with m2._h5open(sol.path) as f:
        for et, name in sol.datasets.items():
            if et not in mesh.X:
                continue
            X = mesh.X[et]
            sel = ((X[:, :, 0].max(axis=1) >= x0) &
                   (X[:, :, 0].min(axis=1) <= x1) &
                   (X[:, :, 1].max(axis=1) >= y0) &
                   (X[:, :, 1].min(axis=1) <= y1) &
                   (X[:, :, 2].max(axis=1) >= z0) &
                   (X[:, :, 2].min(axis=1) <= z1))
            idx = np.flatnonzero(sel)
            if len(idx) == 0:
                continue
            ds = f[sol.prefix + "/" + name]
            N = sol.N[et]
            for a, b in m2._chunks(len(idx), m2.CHUNK):
                ii = idx[a:b]
                con = ds[ii].astype(np.float64)
                P = np.einsum("pi,eij->epj", N, mesh.X[et][ii])
                rho = con[:, sol.fidx["rho"]]
                if sol.mode == "conservative":
                    u = con[:, sol.fidx["rhou"]] / rho
                    v = con[:, sol.fidx["rhov"]] / rho
                    w = con[:, sol.fidx["rhow"]] / rho
                    p = (sol.gamma - 1.0) * (
                        con[:, sol.fidx["E"]] -
                        0.5 * rho * (u * u + v * v + w * w))
                else:
                    u = con[:, sol.fidx["u"]]
                    v = con[:, sol.fidx["v"]]
                    w = con[:, sol.fidx["w"]]
                    p = con[:, sol.fidx["p"]]
                msk = ((P[:, :, 0] >= x0) & (P[:, :, 0] <= x1) &
                       (P[:, :, 1] >= y0) & (P[:, :, 1] <= y1) &
                       (P[:, :, 2] >= z0) & (P[:, :, 2] <= z1))
                if not msk.any():
                    continue
                acc["x"].append(P[:, :, 0][msk])
                acc["y"].append(P[:, :, 1][msk])
                acc["z"].append(P[:, :, 2][msk])
                acc["u"].append(u[msk])
                acc["v"].append(v[msk])
                acc["w"].append(w[msk])
                acc["p"].append(p[msk])
                acc["rho"].append(rho[msk])
    if not acc["x"]:
        raise ValueError("三维盒子里没有解点：检查范围。")
    return {k: np.concatenate(v) for k, v in acc.items()}


def grid_fields_3d(pts, nx, ny, nz, bounds, method="idw",
                   mask_cavity=True):
    """把三维解点插值到规则网格（默认 3D-IDW）。"""
    x0, x1, y0, y1, z0, z1 = [float(v) for v in bounds]
    gu = np.linspace(x0, x1, int(nx))
    gv = np.linspace(y0, y1, int(ny))
    gw = np.linspace(z0, z1, int(nz))
    GU, GV, GW = np.meshgrid(gu, gv, gw)
    fluid = m2.fluid_mask(GU, GV, GW) if mask_cavity else None
    xyz = np.column_stack([pts["x"], pts["y"], pts["z"]])
    keys = ("u", "v", "w", "p", "rho")
    if method == "nearest":
        tree = cKDTree(xyz)
        q = np.column_stack([GU.ravel(), GV.ravel(), GW.ravel()])
        _, idx = tree.query(q, workers=1)
        Z = {k: pts[k][idx].reshape(GU.shape) for k in keys}
    else:
        tree = cKDTree(xyz)
        knn = int(min(8, len(xyz)))
        q = np.column_stack([GU.ravel(), GV.ravel(), GW.ravel()])
        d, idx = tree.query(q, k=knn, workers=1)
        if knn == 1:
            d = d[:, None]
            idx = idx[:, None]
        eps = 0.15e-3
        wgt = 1.0 / (d * d + eps * eps)
        wgt /= wgt.sum(axis=1, keepdims=True)
        Z = {k: (wgt * pts[k][idx]).sum(axis=1).reshape(GU.shape)
             for k in keys}
    if fluid is not None:
        for k in Z:
            Z[k] = np.where(fluid, Z[k], np.nan)
    return dict(fields=Z, gu=gu, gv=gv, gw=gw, GU=GU, GV=GV, GW=GW,
                npts=len(xyz), masked=bool(mask_cavity))


def volume_job(job, mesh=None):
    """一个 .pyfrs 的 3D 盒子切取 + 插值任务。"""
    try:
        mesh = mesh if mesh is not None else m2._worker_mesh()
        sol = m2.PyFRSolution(job["path"], mesh)
        pts = slice_box(sol, mesh, job["bounds"])
        gs = grid_fields_3d(pts, job["nx"], job["ny"], job["nz"],
                            job["bounds"], job["method"], job["mask"])
        t = float(sol.t) if sol.t is not None else float("nan")
        return {"ok": True, "t": t, "gu": gs["gu"], "gv": gs["gv"],
                "gw": gs["gw"],
                "Z": {k: np.asarray(gs["fields"][k], np.float32)
                      for k in ("u", "v", "w", "p", "rho")}}
    except Exception:
        return {"ok": False, "path": job.get("path"),
                "error": traceback.format_exc(limit=4)}


def _dft3d_chunk(good, idxs, f0, win, expi, shape, keys, rkeys,
                 prog=None):
    """单遍 DFT 的一个快照块；返回局部 mean/acc/sum_we。"""
    mean = {k: np.zeros(shape) for k in keys}
    mean_r = {k: np.zeros(shape) for k in rkeys}
    acc = {k: np.zeros(shape, complex) for k in keys + rkeys}
    sum_we = 0.0 + 0.0j
    n = len(idxs)
    for j, i in enumerate(idxs):
        z = good[i]["Z"]
        a = win[i] * expi[i]
        sum_we += a
        rho = np.asarray(z["rho"], float)
        for k in keys:
            x = np.asarray(z[k], float)
            mean[k] += x
            acc[k] += a * x
        for k, uk in zip(rkeys, ("u", "v", "w")):
            ru = rho * np.asarray(z[uk], float)
            mean_r[k] += ru
            acc[k] += a * ru
        if prog is not None:
            prog((j + 1.0) / n, "DFT 单遍 %d/%d" % (j + 1, n))
    return dict(mean=mean, mean_r=mean_r, acc=acc, sum_we=sum_we)


def dft3d(good, f0, prog=None, nthreads=None):
    """三维场的均值与 f0 复幅值（单遍，可选多线程分块）。

    对 x 与 ρu 同时累加 mean、加窗 DFT 和 Σw e^{-iωt}；
    最后用
        hat = 2 (Σ w e x − mean Σ w e) / Σw
    得到与“先减均值再 DFT”完全相同的结果。

    DFT 累加按快照分块，用线程并行（NumPy 大数组释放 GIL）。
    默认线程数 = min(CPU, 16)，可用环境变量
    PYFR_MPT_DFT_THREADS 覆盖；1TB 内存机器可设 32/64。
    """
    N = len(good)
    if N < 4:
        raise ValueError("至少需要 4 个快照。")
    times = np.array([r["t"] for r in good], float)
    shape = np.asarray(good[0]["Z"]["u"]).shape
    gu = np.asarray(good[0]["gu"], float)
    gv = np.asarray(good[0]["gv"], float)
    gw = np.asarray(good[0]["gw"], float)
    keys = ("u", "v", "w", "p", "rho")
    rkeys = ("rhou", "rhov", "rhow")
    win = np.hanning(N)
    ws = float(win.sum())
    expi = np.exp(-2j * np.pi * f0 * times)
    if nthreads is None:
        try:
            nthreads = int(os.environ.get(
                "PYFR_MPT_DFT_THREADS",
                str(min(os.cpu_count() or 1, 32))))
        except Exception:
            nthreads = 1
    nthreads = max(1, min(int(nthreads), N))
    t0 = time.time()
    if nthreads <= 1:
        p = _dft3d_chunk(
            good, list(range(N)), f0, win, expi, shape, keys, rkeys,
            prog=(None if prog is None else
                  (lambda f, msg: prog(0.02 + 0.93 * f, msg))))
        parts = [p]
    else:
        chunks = [list(c) for c in np.array_split(np.arange(N), nthreads)
                  if len(c)]
        parts = []
        with ThreadPoolExecutor(max_workers=len(chunks)) as ex:
            pending = {ex.submit(_dft3d_chunk, good, ch, f0, win, expi,
                                 shape, keys, rkeys) for ch in chunks}
            done = 0
            while pending:
                ds, pending = wait(pending, timeout=0.2,
                                   return_when=FIRST_COMPLETED)
                for f in ds:
                    parts.append(f.result())
                    done += 1
                if prog is not None:
                    # 即使没有块完成，也每 0.2 s 回调一次，主线程
                    # update() 才能持续处理 WM_PAINT，避免“未响应”。
                    prog(0.02 + 0.93 * done / len(chunks),
                         "DFT 并行 %d/%d 块  %.0fs%s"
                         % (done, len(chunks), time.time() - t0,
                            "" if ds else "（等待）"))
    mean = {k: sum(p["mean"][k] for p in parts) for k in keys}
    mean_r = {k: sum(p["mean_r"][k] for p in parts) for k in rkeys}
    acc = {k: sum(p["acc"][k] for p in parts) for k in keys + rkeys}
    sum_we = sum(p["sum_we"] for p in parts)
    for k in keys:
        mean[k] /= N
    for k in rkeys:
        mean_r[k] /= N
    hat = {}
    for k in keys + rkeys:
        m = mean[k] if k in mean else mean_r[k]
        hat[k] = 2.0 * (acc[k] - m * sum_we) / ws
    mean.update(mean_r)
    dt = float(np.median(np.diff(times))) if N > 1 else 1.0
    fs = 1.0 / dt
    return dict(times=times, gu=gu, gv=gv, gw=gw, mean=mean, hat=hat,
                N=N, fs=fs, dt=dt)


def _shift3(a, axis, step):
    out = np.zeros_like(a)
    dst = [slice(None)] * 3
    src = [slice(None)] * 3
    if step == 1:
        dst[axis] = slice(1, None)
        src[axis] = slice(0, -1)
    else:
        dst[axis] = slice(0, -1)
        src[axis] = slice(1, None)
    out[tuple(dst)] = a[tuple(src)]
    return out


def poisson3d(src, mask, dx, dy, dz, top_dirichlet=True, top_bc=None,
              k=0.0, tol=1e-8, maxiter=2000, prog=None):
    """三维 Poisson：lap(psi)=src，流体掩膜 + 壁面 Neumann。

    top_bc:
      "dirichlet"  顶部 psi=0；
      "neumann"    全 Neumann（封闭）；
      "radiation"  顶部一阶 Sommerfeld：∂psi/∂n + i k psi=0，
                   k=ω/c0；其余壁面仍 Neumann。
    用矩阵自由 BiCGSTAB + Jacobi 预条件。prog(frac,msg) 可选。
    """
    if top_bc is None:
        top_bc = "dirichlet" if top_dirichlet else "neumann"
    top_bc = str(top_bc).lower()
    kw = float(k)
    radiation = top_bc in ("radiation", "robin", "sommerfeld", "abc")
    farfield = top_bc in ("farfield", "far_field", "lit")
    if radiation and (not np.isfinite(kw) or kw <= 0):
        raise ValueError("无反射边界需要 k=ω/c0 > 0。")
    ny, nx, nz = src.shape
    fluid = np.asarray(mask, bool)
    if top_bc == "neumann":
        # 全 Neumann：源必须零均值，解才存在（常数任意）
        sm = np.mean(src[fluid]) if fluid.any() else 0.0
        src = src - sm
    dirichlet = np.zeros_like(fluid)
    if top_bc == "dirichlet":
        dirichlet[ny - 1, :, :] = fluid[ny - 1, :, :]
    elif farfield:
        # 文献设置：入口 x 最小面 psi=0；顶部/远场仍 Neumann
        dirichlet[:, 0, :] = fluid[:, 0, :]
    unk = fluid & ~dirichlet
    n = int(unk.sum())
    if n == 0:
        raise ValueError("Poisson 区域为空。")
    topmask = np.zeros_like(fluid)
    topmask[ny - 1, :, :] = fluid[ny - 1, :, :]
    below_ok = (fluid[ny - 2, :, :] if ny > 1
                else np.zeros((nx, nz), bool))
    cx = 1.0 / dx ** 2
    cy = 1.0 / dy ** 2
    cz = 1.0 / dz ** 2
    dirs = ((0, 1, cy), (0, -1, cy), (1, 1, cx), (1, -1, cx),
            (2, 1, cz), (2, -1, cz))
    u8 = unk.astype(np.uint8)
    d8 = dirichlet.astype(np.uint8)
    nb, dr, opp = [], [], []
    for ax, st, c in dirs:
        nb.append(_shift3(u8, ax, st).astype(bool))
        dr.append(_shift3(d8, ax, st).astype(bool))
        opp.append(_shift3(u8, ax, -st).astype(bool))
    diag = np.zeros(src.shape)
    for k, (ax, st, c) in enumerate(dirs):
        active = nb[k] | dr[k] | ((~nb[k]) & (~dr[k]) & opp[k])
        diag -= c * active
    diag_pos = -diag[unk].astype(complex)
    diag_pos = np.where(np.abs(diag_pos) > 1e-30, diag_pos, 1.0)
    if radiation:
        diag_pos[topmask[unk]] = 1.0 + 1j * kw * dy
    inv = 1.0 / diag_pos
    shape = src.shape

    def matvec(x):
        X = np.zeros(shape, dtype=np.result_type(x, complex))
        X[unk] = x
        out = np.zeros(shape, dtype=X.dtype)
        for kk, (ax, st, c) in enumerate(dirs):
            Xnb = _shift3(X, ax, st)
            Xopp = _shift3(X, ax, -st)
            term = c * (nb[kk] * (Xnb - X) - dr[kk] * X +
                        ((~nb[kk]) & (~dr[kk]) & opp[kk]) * (Xopp - X))
            out += term
        if radiation:
            robin = (1.0 + 1j * kw * dy) * X[ny - 1].copy()
            if ny > 1:
                robin[below_ok] -= X[ny - 2][below_ok]
            out[ny - 1] = np.where(topmask[ny - 1], -robin,
                                   out[ny - 1])
        return -out[unk]

    Aop = LinearOperator((n, n), matvec=matvec, dtype=complex)
    M = LinearOperator((n, n), matvec=lambda v: v * inv, dtype=complex)
    b = -src[unk].astype(complex)
    if radiation:
        b[topmask[unk]] = 0.0
    it = [0]

    def _cb(_xk):
        it[0] += 1
        if prog is not None:
            prog(min(0.96, it[0] / 300.0),
                 "Poisson 迭代 %d" % it[0])

    x, info = bicgstab(Aop, b, M=M, rtol=tol, atol=0.0,
                       maxiter=int(maxiter), callback=_cb)
    if prog is not None:
        prog(1.0, "Poisson %s（%d 次迭代）"
             % ("完成" if info == 0 else "未完全收敛", it[0]))
    psi = np.full(shape, np.nan, complex)
    psi[dirichlet] = 0.0
    psi[unk] = x
    if top_bc == "neumann":
        vals = psi[unk]
        psi[unk] = vals - np.mean(vals)
    return psi


def _stage(prog, lo, hi):
    """把子任务 0..1 的进度映射到总进度 lo..hi。"""
    if prog is None:
        return None

    def f(frac, msg):
        prog(lo + (hi - lo) * max(0.0, min(1.0, float(frac))), msg)
    return f


def compute_mpt3d(good, f0, rho0=1.225, c0=343.0, top_dirichlet=True,
                  top_bc=None, prog=None):
    """三维 MPT：p_A、p_H、切片与剖面。prog(frac, msg) 可选。"""
    d = dft3d(good, f0, prog=_stage(prog, 0.0, 0.55))
    gu, gv, gw = d["gu"], d["gv"], d["gw"]
    dx = float(gu[1] - gu[0])
    dy = float(gv[1] - gv[0])
    dz = float(gw[1] - gw[0])
    om = 2.0 * np.pi * float(f0)
    rho_hat = d["hat"]["rho"]
    p_hat = d["hat"]["p"]
    mask = np.isfinite(rho_hat) & np.isfinite(p_hat)
    src = np.zeros_like(rho_hat, dtype=complex)
    src[mask] = 1j * om * rho_hat[mask]
    psi = poisson3d(src, mask, dx, dy, dz, top_dirichlet,
                    top_bc=top_bc, k=om / c0,
                    prog=_stage(prog, 0.55, 0.97))
    pa = 1j * om * psi
    pa = np.where(mask, pa, np.nan)
    ph = np.where(mask, p_hat - pa, np.nan)
    valid = mask & np.isfinite(pa)
    ea = float(np.nansum(np.abs(pa[valid]) ** 2))
    et = float(np.nansum(np.abs(p_hat[valid]) ** 2))
    eh = float(np.nansum(np.abs(ph[valid]) ** 2))
    ratio = ea / et if et > 0 else float("nan")
    # 切片索引
    iz = int(np.argmin(np.abs(gw - 0.5 * (gw[0] + gw[-1]))))
    iy = int(np.argmin(np.abs(gv - (-0.06))))
    ix = int(np.argmin(np.abs(gu - 0.04)))
    slices = {
        "z": dict(pos=float(gw[iz]), X=gu, Y=gv,
                  pa=pa[:, :, iz], ph=ph[:, :, iz], p=p_hat[:, :, iz],
                  valid=valid[:, :, iz]),
        "y": dict(pos=float(gv[iy]), X=gu, Y=gw,
                  pa=pa[iy, :, :], ph=ph[iy, :, :], p=p_hat[iy, :, :],
                  valid=valid[iy, :, :]),
        "x": dict(pos=float(gu[ix]), X=gw, Y=gv,
                  pa=pa[:, ix, :], ph=ph[:, ix, :], p=p_hat[:, ix, :],
                  valid=valid[:, ix, :]),
    }
    # 腔底中线 x=40 mm, z=mid 的 y 剖面
    prof = dict(y=gv.copy(), pa=pa[:, ix, iz], ph=ph[:, ix, iz],
                p=p_hat[:, ix, iz])
    if prog is not None:
        prog(1.0, "计算完成")
    return dict(gu=gu, gv=gv, gw=gw, mean=d["mean"], hat=d["hat"],
                pa=pa, ph=ph, psi=psi, valid=valid, slices=slices,
                prof=prof, f0=float(f0), N=d["N"], fs=d["fs"], dt=d["dt"],
                rho0=rho0, c0=c0, acoustic_ratio=ratio,
                energy=dict(acoustic=ea, hydro=eh, total=et),
                top_dirichlet=bool(top_dirichlet),
                top_bc=str(top_bc or ("dirichlet" if top_dirichlet
                                      else "neumann")),
                src="3D 线性频域 MPT（Doak）")


# ---------------------------------------------------------------- 完整线性 MPT
def _fill_nearest(A, mask):
    """把固体/边界外的值用最近流体值填上，便于求梯度。"""
    if np.all(mask):
        return A
    idx = distance_transform_edt(~mask, return_distances=False,
                                 return_indices=True)
    return A[tuple(idx)]


def _fill_complex(A, mask):
    return (_fill_nearest(np.real(A), mask) +
            1j * _fill_nearest(np.imag(A), mask))


def _grad3(A, dx, dy, dz):
    """返回 (dA/dx, dA/dy, dA/dz)，数组形状 (ny,nx,nz)。"""
    gy, gx, gz = np.gradient(A, dy, dx, dz, edge_order=2)
    return gx, gy, gz


def _d2(A, h, axis):
    return np.gradient(np.gradient(A, h, axis=axis, edge_order=2),
                       h, axis=axis, edge_order=2)


def _dxy(A, dx, dy):
    return np.gradient(np.gradient(A, dx, axis=1, edge_order=2),
                       dy, axis=0, edge_order=2)


def _dxz(A, dx, dz):
    return np.gradient(np.gradient(A, dx, axis=1, edge_order=2),
                       dz, axis=2, edge_order=2)


def _dyz(A, dy, dz):
    return np.gradient(np.gradient(A, dy, axis=0, edge_order=2),
                       dz, axis=2, edge_order=2)


def _source_H(Bbar, Bhat, rb, rp, dx, dy, dz, mask):
    """Unnikrishnan & Gaitonde (2020), Eq. (B.1)，一阶水动力源。"""
    Bbx, Bby, Bbz = [_fill_nearest(np.real(v), mask) for v in Bbar]
    Bpx = _fill_complex(Bhat[0], mask)
    Bpy = _fill_complex(Bhat[1], mask)
    Bpz = _fill_complex(Bhat[2], mask)
    rbf = _fill_nearest(np.real(rb), mask)
    rpf = _fill_complex(rp, mask)
    Bp = (Bpx, Bpy, Bpz)
    Bb = (Bbx, Bby, Bbz)

    def T(i, j):
        if i == j:
            return 2.0 * Bb[i] * Bp[j] / rbf - \
                (Bb[i] * Bb[j] / rbf ** 2) * rpf
        return (Bb[i] * Bp[j] + Bb[j] * Bp[i]) / rbf - \
            (Bb[i] * Bb[j] / rbf ** 2) * rpf

    S = -(_d2(T(0, 0), dx, 1) + _d2(T(1, 1), dy, 0) +
          _d2(T(2, 2), dz, 2) +
          2.0 * (_dxy(T(0, 1), dx, dy) + _dyz(T(1, 2), dy, dz) +
                 _dxz(T(0, 2), dx, dz)))
    return np.where(mask, S, 0.0)


def _source_A(Bbar, rb, psiA, p_hat, om, c0, dx, dy, dz, mask):
    """Eq. (B.2)，一阶声学源（第一项用 ∇²(iωψ_A) 的等价形式）。"""
    Bbx, Bby, Bbz = [_fill_nearest(np.real(v), mask) for v in Bbar]
    rbf = _fill_nearest(np.real(rb), mask)
    ps = _fill_complex(psiA, mask)
    psix, psiy, psiz = _grad3(ps, dx, dy, dz)
    S = -om ** 2 * p_hat / c0 ** 2
    S = S + _d2(2.0 * Bbx / rbf * psix, dx, 1)
    S = S + _d2(2.0 * Bby / rbf * psiy, dy, 0)
    S = S + _d2(2.0 * Bbz / rbf * psiz, dz, 2)
    S = S + 2.0 * (_dxy(Bbx / rbf * psiy + Bby / rbf * psix, dx, dy)
                   + _dyz(Bby / rbf * psiz + Bbz / rbf * psiy, dy, dz)
                   + _dxz(Bbx / rbf * psiz + Bbz / rbf * psix, dx, dz))
    return np.where(mask, S, 0.0)


def full_linear_mpt3d(good, f0, rho0=1.225, c0=343.0,
                      top_dirichlet=True, top_dirichlet_pH=False,
                      top_bc=None, top_bc_pH=None, prog=None):
    """完整线性 MPT（含平均流项 S_H、S_A），频域。

    步骤：
      1. ψ̂: ∇²ψ = iωρ̂；ψ̂_A: ∇²ψ_A = iω p̂ / c²
      2. B̄ ≈ ρ̄ ū；B̂ ≈ ρ̄ û + ρ̂ ū + ∇ψ̂
      3. S_H = Eq.(B.1)，S_A = Eq.(B.2)
      4. ∇²p_H = S_H，∇²p_A = S_A
    这是“完整线性”部分；S_NL* 是非线性（二阶），主要影响谐波/DC，
    单频 f0 的复幅值以一阶源为主。prog(frac, msg) 可选进度回调。
    """
    d = dft3d(good, f0, prog=_stage(prog, 0.0, 0.30))
    gu, gv, gw = d["gu"], d["gv"], d["gw"]
    dx = float(gu[1] - gu[0])
    dy = float(gv[1] - gv[0])
    dz = float(gw[1] - gw[0])
    om = 2.0 * np.pi * float(f0)
    mean = d["mean"]
    hat = d["hat"]
    rb = mean["rho"]
    ub, vb, wb = mean["u"], mean["v"], mean["w"]
    rhp = hat["rho"]
    p_hat = hat["p"]
    mask = np.isfinite(rhp) & np.isfinite(p_hat)
    # ψ̂、ψ̂_A
    psi = poisson3d(1j * om * np.where(mask, rhp, 0), mask,
                    dx, dy, dz, top_dirichlet, top_bc=top_bc,
                    k=om / c0, prog=_stage(prog, 0.30, 0.45))
    psiA = poisson3d(1j * om * np.where(mask, p_hat, 0) / c0 ** 2, mask,
                     dx, dy, dz, top_dirichlet, top_bc=top_bc,
                     k=om / c0, prog=_stage(prog, 0.45, 0.60))
    if prog is not None:
        prog(0.62, "计算 S_H、S_A")
    # B̄、B̂（用精确的 ρu 复幅值 + ∇ψ̂）
    Bbar = (mean["rhou"], mean["rhov"], mean["rhow"])
    px, py, pz = _grad3(_fill_complex(psi, mask), dx, dy, dz)
    Bpx = hat["rhou"] + px
    Bpy = hat["rhov"] + py
    Bpz = hat["rhow"] + pz
    Bhat = (Bpx, Bpy, Bpz)
    S_H = _source_H(Bbar, Bhat, rb, rhp, dx, dy, dz, mask)
    S_A = _source_A(Bbar, rb, psiA, p_hat, om, c0, dx, dy, dz, mask)
    pA = poisson3d(S_A, mask, dx, dy, dz, top_dirichlet,
                   top_bc=top_bc, k=om / c0,
                   prog=_stage(prog, 0.65, 0.82))
    pH_bc = (top_bc_pH if top_bc_pH is not None
             else ("dirichlet" if top_dirichlet_pH else "neumann"))
    pH = poisson3d(S_H, mask, dx, dy, dz, top_dirichlet_pH,
                   top_bc=pH_bc, k=om / c0,
                   prog=_stage(prog, 0.82, 0.99))
    if str(pH_bc).lower() == "neumann" and np.any(mask):
        pH = pH + np.nanmean((p_hat - pA - pH)[mask])
    pA = np.where(mask, pA, np.nan)
    pH = np.where(mask, pH, np.nan)
    valid = mask & np.isfinite(pA) & np.isfinite(pH)
    ea = float(np.nansum(np.abs(pA[valid]) ** 2))
    et = float(np.nansum(np.abs(p_hat[valid]) ** 2))
    eh = float(np.nansum(np.abs(pH[valid]) ** 2))
    ratio = ea / et if et > 0 else float("nan")
    # 与密度源版本对比
    pA_density = 1j * om * psi
    # 切片/剖面
    iz = int(np.argmin(np.abs(gw - 0.5 * (gw[0] + gw[-1]))))
    iy = int(np.argmin(np.abs(gv - (-0.06))))
    ix = int(np.argmin(np.abs(gu - 0.04)))
    slices = {
        "z": dict(pos=float(gw[iz]), X=gu, Y=gv,
                  pa=pA[:, :, iz], ph=pH[:, :, iz], p=p_hat[:, :, iz],
                  valid=valid[:, :, iz]),
        "y": dict(pos=float(gv[iy]), X=gu, Y=gw,
                  pa=pA[iy, :, :], ph=pH[iy, :, :], p=p_hat[iy, :, :],
                  valid=valid[iy, :, :]),
        "x": dict(pos=float(gu[ix]), X=gw, Y=gv,
                  pa=pA[:, ix, :], ph=pH[:, ix, :], p=p_hat[:, ix, :],
                  valid=valid[:, ix, :]),
    }
    prof = dict(y=gv.copy(), pa=pA[:, ix, iz], ph=pH[:, ix, iz],
                p=p_hat[:, ix, iz])
    resid = pA + pH - p_hat
    if prog is not None:
        prog(1.0, "计算完成")
    return dict(gu=gu, gv=gv, gw=gw, mean=mean, hat=hat, pa=pA, ph=pH,
                psi=psi, psiA=psiA, S_H=S_H, S_A=S_A,
                pa_density=pA_density, valid=valid, slices=slices,
                prof=prof, f0=float(f0), N=d["N"], fs=d["fs"], dt=d["dt"],
                rho0=rho0, c0=c0, acoustic_ratio=ratio,
                energy=dict(acoustic=ea, hydro=eh, total=et),
                residual=float(np.nanmax(np.abs(resid[valid])) /
                               max(np.nanmax(np.abs(p_hat[valid])), 1e-30)),
                top_dirichlet=bool(top_dirichlet),
                top_bc=str(top_bc or ("dirichlet" if top_dirichlet
                                      else "neumann")),
                src="3D 完整线性 MPT（S_H+S_A，Doak）")


def phase_sync3d(res, y_mouth=0.0, ref="pa", span_avg=True,
                 cav_x=(0.0, 0.08)):
    """口部竖向速度与腔底声压的相位同步（Ho & Kim 2021, Fig. 14）。

    沿 y≈y_mouth 取 v̂(x)（默认展向平均），与腔底平均声压 χ 比较：
        ΔΦ(x) = arg[v̂(x)] − arg[χ]
        cos ΔΦ > 0  同相（声场在驱动/锁相剪切层）
        cos ΔΦ < 0  反相
    ref="pa" 用 MPT 声压 p_A，ref="p" 用总压 p̂。

    返回 dict(x, V, V_abs, V_phase, chi, cosdiff, dphi_deg, ...)。
    """
    gu = np.asarray(res["gu"], float)
    gv = np.asarray(res["gv"], float)
    gw = np.asarray(res["gw"], float)
    vhat = np.asarray(res["hat"]["v"])
    j = int(np.argmin(np.abs(gv - float(y_mouth))))
    col = vhat[j]                       # (nx, nz)
    with np.errstate(invalid="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        if span_avg:
            Vx = np.nanmean(col, axis=1)
        else:
            k = int(np.argmin(np.abs(gw - 0.5 * (gw[0] + gw[-1]))))
            Vx = col[:, k]
    # 腔底参考：从下往上找第一个在腔宽范围内大部分为流体的行
    xc = (gu >= cav_x[0]) & (gu <= cav_x[1])
    jb = 0
    arr = np.asarray(res["pa"] if ref == "pa" else res["hat"]["p"])
    for jj in range(len(gv)):
        frac = np.mean(np.isfinite(arr[jj][xc]))
        if frac > 0.8:
            jb = jj
            break
    base = arr[jb]
    good = np.isfinite(base)
    if not good.any():
        raise ValueError("腔底没有有效流体点（检查盒子范围）。")
    # 腔宽内平均作为标量 χ；若腔内点太少则用全部有效点
    m = good & xc[:, None]
    if m.sum() < 5:
        m = good
    chi = complex(np.nanmean(base[m]))
    if abs(chi) < 1e-30:
        raise ValueError("腔底参考声压为 0，无法定相位。")
    phV = np.angle(Vx)
    dphi = np.angle(Vx * np.conj(chi))
    cosd = np.cos(dphi)
    ok = np.isfinite(Vx) & (np.abs(Vx) > 0)
    cosd = np.where(ok, cosd, np.nan)
    # 腔口（腔宽内）同步统计
    sel = ok & xc
    cmean = float(np.nanmean(cosd[sel])) if sel.any() else float("nan")
    frac_in = (float(np.mean(cosd[sel] > 0.5)) if sel.any()
               else float("nan"))
    if sel.any():
        xmax = float(gu[sel][int(np.argmax(np.abs(Vx[sel])))])
    else:
        xmax = float("nan")
    return dict(x=gu, V=Vx, V_abs=np.abs(Vx), V_phase=phV,
                cosdiff=cosd, dphi_deg=np.rad2deg(dphi),
                chi=chi, chi_abs=float(abs(chi)),
                chi_phase=float(np.angle(chi)), ref=ref,
                y_used=float(gv[j]), j_mouth=j, base_y=float(gv[jb]),
                base_j=jb, cav_x=(float(cav_x[0]), float(cav_x[1])),
                cos_mean=cmean, frac_inphase=frac_in, x_peak=xmax,
                span_avg=bool(span_avg))


def phase_sync_multi3d(good, freqs, y_mouth=0.0, span_avg=True,
                       cav_x=(0.0, 0.08), ref="p", pa_list=None,
                       prog=None):
    """多频口部相位同步（Ho & Kim 2021, Fig. 14 的 f1/f2/f3 版）。

    对每个频率 f_i：
        ΔΦ(x, f_i) = arg[v̂(x, f_i)] − arg[χ(f_i)]
        cos ΔΦ > 0 同相（声场驱动/锁相），< 0 反相
    χ 默认取腔底总压 p 的同频复幅值；ref="pa" 时用传入的
    pa_list（每个频率一个 compute_mpt3d 结果）的腔底 p_A。
    """
    N = len(good)
    if N < 4:
        raise ValueError("至少需要 4 个快照。")
    freqs = np.asarray(freqs, float)
    if freqs.size == 0:
        raise ValueError("没有给频率。")
    times = np.array([r["t"] for r in good], float)
    shape = np.asarray(good[0]["Z"]["v"]).shape
    gu = np.asarray(good[0]["gu"], float)
    gv = np.asarray(good[0]["gv"], float)
    gw = np.asarray(good[0]["gw"], float)
    j = int(np.argmin(np.abs(gv - float(y_mouth))))
    nx = shape[1]
    Vt = np.full((N, nx), np.nan)
    for i, r in enumerate(good):
        col = np.asarray(r["Z"]["v"][j], float)      # (nx, nz)
        with np.errstate(invalid="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            if span_avg:
                Vt[i] = np.nanmean(col, axis=1)
            else:
                k = int(np.argmin(np.abs(gw - 0.5 * (gw[0] + gw[-1]))))
                Vt[i] = col[:, k]
        if prog is not None:
            prog(0.05 + 0.55 * (i + 1) / N, "口部 v 快照 %d/%d" % (i + 1, N))
    mean_v = np.nanmean(Vt, axis=0)
    win = np.hanning(N)
    ws = float(win.sum())
    Vhat = []
    for f in freqs:
        expi = np.exp(-2j * np.pi * f * times)
        acc = np.zeros(nx, complex)
        for i in range(N):
            acc += win[i] * expi[i] * (Vt[i] - mean_v)
        Vhat.append(2.0 * acc / ws)
    Vhat = np.asarray(Vhat)                          # (nf, nx)

    # 腔底参考行
    p0 = np.asarray(good[0]["Z"]["p"], float)
    xc = (gu >= cav_x[0]) & (gu <= cav_x[1])
    jb = 0
    for jj in range(len(gv)):
        frac = np.mean(np.isfinite(p0[jj][xc]))
        if frac > 0.8:
            jb = jj
            break
    if ref == "pa":
        if pa_list is None or len(pa_list) != freqs.size:
            raise ValueError("ref='pa' 需要每个频率一个 MPT 结果。")
        chi = np.zeros(freqs.size, complex)
        for i, rr in enumerate(pa_list):
            base = np.asarray(rr["pa"][jb], complex)   # (nx, nz)
            if span_avg:
                bx = np.nanmean(base, axis=1)
            else:
                k = int(np.argmin(np.abs(gw - 0.5 * (gw[0] + gw[-1]))))
                bx = base[:, k]
            m = np.isfinite(bx) & xc
            chi[i] = complex(np.nanmean(bx[m] if m.sum() >= 5
                                        else bx[np.isfinite(bx)]))
    else:
        # 腔底总压 p 的多频 DFT
        Pt = np.full((N, nx), np.nan)
        for i, r in enumerate(good):
            col = np.asarray(r["Z"]["p"][jb], float)   # (nx, nz)
            with np.errstate(invalid="ignore"), warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                if span_avg:
                    Pt[i] = np.nanmean(col, axis=1)
                else:
                    k = int(np.argmin(np.abs(gw - 0.5 * (gw[0] + gw[-1]))))
                    Pt[i] = col[:, k]
        mean_p = np.nanmean(Pt, axis=0)
        chi = np.zeros(freqs.size, complex)
        for i, f in enumerate(freqs):
            expi = np.exp(-2j * np.pi * f * times)
            acc = np.zeros(nx, complex)
            for k in range(N):
                acc += win[k] * expi[k] * (Pt[k] - mean_p)
            ph = 2.0 * acc / ws
            m = np.isfinite(ph) & xc
            chi[i] = complex(np.nanmean(ph[m] if m.sum() >= 5
                                        else ph[np.isfinite(ph)]))
    if np.any(~np.isfinite(chi)) or np.any(np.abs(chi) < 1e-30):
        raise ValueError("腔底参考在某频率为 0/无效，无法定相位。")
    dphi = np.angle(Vhat * np.conj(chi[:, None]))
    cosd = np.cos(dphi)
    ok = np.isfinite(Vhat) & (np.abs(Vhat) > 0)
    cosd = np.where(ok, cosd, np.nan)
    if prog is not None:
        prog(1.0, "多频相位完成")
    return dict(x=gu, freqs=freqs, V=Vhat, V_abs=np.abs(Vhat),
                V_phase=np.angle(Vhat), cosdiff=cosd,
                dphi_deg=np.rad2deg(dphi),
                chi=chi, chi_abs=np.abs(chi), chi_phase=np.angle(chi),
                ref=ref, y_used=float(gv[j]), j_mouth=j,
                base_y=float(gv[jb]), base_j=jb,
                cav_x=(float(cav_x[0]), float(cav_x[1])),
                span_avg=bool(span_avg))


def mouth_flux3d(res, y_mouth=0.0, ref="pa", cav_x=(0.0, 0.08)):
    """口部平面（y≈0）的质量流率分解（Ho & Kim 2021, Fig. 13）。

        ρv = B_y − ∂ψ/∂y
        q_A = −∂ψ/∂y        无旋/声学部分
        q_H = B_y = ρv + ∂ψ/∂y   有旋/水动力部分

    返回 (nx, nz) 的复数幅值 qA/qH、沿 x 积分（过 z）的 Qa/Qh，
    以及腔面上积分的 ṁ_A、ṁ_H（kg/s）和腔底 χ。
    """
    gu = np.asarray(res["gu"], float)
    gv = np.asarray(res["gv"], float)
    gw = np.asarray(res["gw"], float)
    dx = float(gu[1] - gu[0])
    dy = float(gv[1] - gv[0])
    dz = float(gw[1] - gw[0])
    psi = np.asarray(res["psi"])
    mask = np.isfinite(psi)
    if not mask.any():
        raise ValueError("MPT 结果里没有 ψ（先计算 MPT）。")
    psif = _fill_complex(psi, mask)
    gx, gy, gz = _grad3(psif, dx, dy, dz)
    j = int(np.argmin(np.abs(gv - float(y_mouth))))
    rv = np.asarray(res["hat"]["rhov"])[j]
    pf = np.isfinite(rv)
    qA = np.where(pf, -gy[j], np.nan)   # (nx,nz)
    qH = np.where(pf, rv + gy[j], np.nan)
    xc = (gu >= cav_x[0]) & (gu <= cav_x[1])
    ok2 = np.isfinite(qA) & np.isfinite(qH)
    Qa = _trapz(np.where(ok2, qA, 0.0), dx=dz, axis=1)
    Qh = _trapz(np.where(ok2, qH, 0.0), dx=dz, axis=1)
    ok = np.isfinite(Qa) & np.isfinite(Qh) & xc
    if not ok.any():
        raise ValueError("口部没有有效流体点（检查 y/盒子范围）。")
    m_a = complex(_trapz(Qa[xc], dx=dx))
    m_h = complex(_trapz(Qh[xc], dx=dx))
    arr = np.asarray(res["pa"] if ref == "pa" else res["hat"]["p"])
    jb = 0
    for jj in range(len(gv)):
        if np.mean(np.isfinite(arr[jj][xc])) > 0.8:
            jb = jj
            break
    base = arr[jb]
    good = np.isfinite(base)
    m = good & xc[:, None]
    if m.sum() < 5:
        m = good
    chi = complex(np.nanmean(base[m])) if good.any() else 0.0
    return dict(x=gu, qA=qA, qH=qH, Qa=Qa, Qh=Qh, ok=ok2,
                m_a=m_a, m_h=m_h, m_tot=m_a + m_h,
                chi=chi, ref=ref, f0=float(res["f0"]),
                y_used=float(gv[j]), base_y=float(gv[jb]),
                cav_x=(float(cav_x[0]), float(cav_x[1])),
                dx=dx, dz=dz, zspan=float(gw[-1] - gw[0]),
                dim="3D")


def mpt3d_selftest():
    """小三维盒子：四分之一波 + 局部水动力压力。"""
    ok = True
    nx, ny, nz = 40, 50, 24
    gu = np.linspace(-0.01, 0.09, nx)
    gv = np.linspace(-0.12, 0.02, ny)
    gw = np.linspace(0.0, 0.06, nz)
    dx = gu[1] - gu[0]
    dy = gv[1] - gv[0]
    dz = gw[1] - gw[0]
    X, Y, Z = np.meshgrid(gu, gv, gw, indexing="xy")
    c0 = 343.0
    H = gv[-1] - gv[0]
    f0 = c0 / (4.0 * H)
    pA = (10 + 3j) * np.cos(0.5 * np.pi * (Y - gv[0]) / H)
    pH = (5 - 2j) * np.exp(-((Y - 0.0) / 0.010) ** 2
                           - ((X - 0.035) / 0.015) ** 2
                           - ((Z - 0.03) / 0.015) ** 2)
    rhoA = pA / c0 ** 2
    mask = np.ones((ny, nx, nz), bool)
    om = 2 * np.pi * f0
    src = np.zeros_like(rhoA, complex)
    src[mask] = 1j * om * rhoA[mask]
    psi = poisson3d(src, mask, dx, dy, dz, True)
    pa = 1j * om * psi
    eA = np.nanmax(np.abs(pa - pA)) / np.nanmax(np.abs(pA))
    ph = pA + pH - pa
    eH = np.nanmax(np.abs(ph - pH)) / np.nanmax(np.abs(pH))
    z = poisson3d(np.zeros_like(src), mask, dx, dy, dz, True)
    e0 = np.nanmax(np.abs(1j * om * z)) / np.nanmax(np.abs(pH))
    print("[1] 3D 声压恢复：rel=%.3e" % eA)
    print("[2] 3D 水动力压力恢复：rel=%.3e" % eH)
    print("[3] 3D 纯水动力泄漏：rel=%.3e" % e0)
    ok &= eA < 5e-3
    ok &= eH < 5e-3
    ok &= e0 < 1e-10
    print("MPT3D SELFTEST", "OK" if ok else "FAILED")
    return ok


def full_linear_selftest():
    """完整线性 MPT 的合成验证：纯四分之一波（u=0, B=0）。"""
    nx, ny, nz = 36, 44, 20
    gu = np.linspace(-0.01, 0.09, nx)
    gv = np.linspace(-0.12, 0.02, ny)
    gw = np.linspace(0.0, 0.06, nz)
    X, Y, Z = np.meshgrid(gu, gv, gw, indexing="xy")
    c0 = 343.0
    H = gv[-1] - gv[0]
    f0 = c0 / (4.0 * H)
    T = 1.0 / f0
    pA = (10 + 3j) * np.cos(0.5 * np.pi * (Y - gv[0]) / H)
    rho0 = 1.225
    N, periods = 32, 4          # 多个周期，避免 Hann 窗在单周期内的幅值偏差
    good = []
    for i in range(N):
        t = i * T * periods / N
        p = np.real(pA * np.exp(1j * 2 * np.pi * f0 * t))
        good.append(dict(
            t=t, gu=gu, gv=gv, gw=gw,
            Z=dict(u=np.zeros_like(p), v=np.zeros_like(p),
                   w=np.zeros_like(p), p=p,
                   rho=rho0 + p / c0 ** 2)))
    out = full_linear_mpt3d(good, f0, c0=c0, top_dirichlet=True)
    pa = out["pa"]
    e = np.nanmax(np.abs(pa - pA)) / np.nanmax(np.abs(pA))
    ph = np.nanmax(np.abs(out["ph"])) / np.nanmax(np.abs(pA))
    print("[4] 完整线性 MPT 声压恢复：rel=%.3e" % e)
    print("[5] 完整线性 MPT 水动力泄漏：rel=%.3e" % ph)
    print("[6] p_A+p_H−p 残差：rel=%.3e" % out["residual"])
    ok = e < 5e-3 and ph < 5e-3
    print("FULL-LINEAR SELFTEST", "OK" if ok else "FAILED")
    return ok


if __name__ == "__main__":
    mpt3d_selftest()
    full_linear_selftest()
