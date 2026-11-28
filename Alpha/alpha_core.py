# -*- coding: utf-8 -*-
"""
alpha_core.py —— Rossiter 相位延迟 α 的测量与机理分解

思路
----
口部水动力质量流率 q_H(x) 是复数（f0 复幅值）。把它写成

    q_H(x) = |q_H(x)| exp[i φ(x)]

与参考声压 p_ref（唇口或腔底）比较，做如下精确分解：

    φ_rec  = arg q_H(0) − arg p_ref
    φ_form = [φ(x_L) − φ(x_0)] − k̄ (x_L − x_0)      （非均匀对流残差）
    φ_dist = arg[∫ q_H dx] − arg q_H(x_L)           （积分/边缘干涉）
    α_meas = (φ_rec + φ_form + φ_dist) / 2π

它满足恒等式

    α_meas = [arg∫q_H dx − arg p_ref − k̄L] / 2π

其中 k̄ 是整段线性拟合的相位斜率（对应 Rossiter 的平均 κ）：

    κ = ω / (k̄ U∞)

再由 Rossiter 反演：

    α_eff = n − (f L / U∞) (Ma + 1/κ)

耦合修正（实验室《典型空腔》论文 Eq. 3.13）：

    R_d = f_e / f_a,  f_a = U∞/[L(Ma + 1/κ)]
    n_p = round(R_d)（落在 [n−1/2, n+1/2)）
    γ_n = n_p / R_d − 1

输出把 α_meas 与 α_eff、γ_n 放在一起比较；闭合残差就是还没解释的机制项。

依赖：numpy、scipy（由 mpt_core/mpt3d_core 间接使用）。
"""

import os
import sys
import warnings

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(HERE)
for _p in (os.path.join(BASE, "Howe"), os.path.join(BASE, "MPT")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

try:
    _trapz = np.trapezoid
except AttributeError:               # pragma: no cover
    _trapz = np.trapz


def _wrap_pi(a):
    return (a + np.pi) % (2.0 * np.pi) - np.pi


def _wrap_half(a):
    return (a + 0.5) % 1.0 - 0.5


def _smooth(a, n=5):
    a = np.asarray(a, float)
    if n <= 1 or a.size < n:
        return a
    k = np.ones(int(n)) / float(n)
    pad = n // 2
    ap = np.concatenate([np.full(pad, a[0]), a, np.full(pad, a[-1])])
    return np.convolve(ap, k, mode="valid")


def phase_ledger(qH, x, p_ref, Uinf, c, L, f0, k_override=None):
    """由 q_H(x) 与参考声压算相位预算。

    qH : (nx,) complex，口部水动力质量流率（二维为单位展向，
         三维为 ∫dz）
    x  : (nx,) m，口部坐标
    p_ref : complex，参考声压（唇口或腔底）
    Uinf, c : m/s
    L : m，腔宽
    f0 : Hz

    返回 dict；所有相位为弧度，α 为周数（fraction of period）。
    """
    x = np.asarray(x, float)
    qH = np.asarray(qH, complex)
    m = np.isfinite(x) & np.isfinite(qH) & (x >= 0.0) & (x <= L)
    if m.sum() < 12:
        raise ValueError("口部有效点太少（%d）：检查口部 y/范围。"
                         % int(m.sum()))
    xx = x[m]
    qq = qH[m]
    # 去掉近零幅值点，避免相位噪声
    a = np.abs(qq)
    keep = a > max(0.02 * np.nanmax(a), 1e-300)
    if keep.sum() < 12:
        raise ValueError("口部 q_H 幅值有效点太少。")
    xx = xx[keep]
    qq = qq[keep]
    phi = np.unwrap(np.angle(qq))

    # 全段线性拟合（平均对流）。k_fit 保留符号，用于相位残差；
    # |k| 用于对流速度和 κ。k_override 可用模态法给出的 k 替换。
    if k_override is not None:
        k_fit = float(k_override)
        b = float(np.mean(phi - k_fit * xx))
    else:
        k_fit, b = np.polyfit(xx, phi, 1)
    if abs(k_fit) < 1e-12:
        raise ValueError("相位斜率接近 0：检查 q_H 是否合理。")
    kabs = abs(k_fit)
    Uc = 2.0 * np.pi * float(f0) / kabs
    kappa = Uc / float(Uinf)

    # 局部斜率
    k_loc = np.gradient(phi, xx)
    # 平滑（奇数点）
    nsm = max(5, (len(xx) // 10) * 2 + 1)
    k_loc_s = _smooth(k_loc, nsm)
    Uc_loc = 2.0 * np.pi * float(f0) / np.maximum(np.abs(k_loc_s), 1e-12)

    # 相位分解
    q0 = qq[0]
    qL = qq[-1]
    phi0 = phi[0]
    phiL = phi[-1]
    p_ref = complex(p_ref)
    if abs(p_ref) < 1e-30:
        raise ValueError("参考声压为 0，无法定相位。")
    phi_ref = float(np.angle(p_ref))
    phi_rec = _wrap_pi(np.angle(q0) - phi_ref)
    phi_int = phiL - phi0
    phi_form = phi_int - k_fit * (xx[-1] - xx[0])
    qsum = _trapz(qq, x=xx)
    phi_dist = _wrap_pi(np.angle(qsum) - np.angle(qL))
    # 以边缘局部相位为准的 α（推荐用于 Rossiter）：
    alpha_edge = _wrap_half((phi_rec + phi_form) / (2.0 * np.pi))
    # 若把“净通量”当源，会额外带一个积分干涉相位：
    alpha_net = _wrap_half((phi_rec + phi_form + phi_dist) /
                           (2.0 * np.pi))
    # 恒等式校核（净通量）
    alpha_id = _wrap_half((np.angle(qsum) - phi_ref -
                           k_fit * (xx[-1] - xx[0])) / (2.0 * np.pi))

    om = 2.0 * np.pi * float(f0)
    Ma = float(Uinf) / float(c)
    fa = float(Uinf) / (float(L) * (Ma + 1.0 / kappa))
    return dict(
        x=xx, qH=qq, amp=a[keep], phi=phi, kbar=k_fit, kbar_fit=(k_fit, b),
        k_loc=k_loc_s, Uc=Uc, Uc_loc=Uc_loc, kappa=kappa,
        phi_rec=phi_rec, phi_form=phi_form, phi_dist=phi_dist,
        phi_int=phi_int, phi_ref=phi_ref,
        alpha_meas=alpha_edge, alpha_edge=alpha_edge,
        alpha_net=alpha_net, alpha_id=alpha_id,
        q0=q0, qL=qL, qsum=qsum, p_ref=p_ref,
        Uinf=float(Uinf), c=float(c), L=float(L), f0=float(f0),
        Ma=Ma, fa=float(fa), omega=om)


def alpha_eff(n, f0, L, Uinf, c, kappa):
    """Rossiter 反演：给定模态 n 的有效相位延迟。"""
    Ma = float(Uinf) / float(c)
    return float(n) - (float(f0) * float(L) / float(Uinf)) * \
        (Ma + 1.0 / float(kappa))


def coupled_gamma(fe, fa, n=None):
    """实验室《典型空腔》Eq. (3.9)-(3.13) 的耦合修正。

    返回 (R_d, n_p, gamma)。
    """
    Rd = float(fe) / float(fa)
    np_ = int(round(Rd)) if n is None else int(n)
    gam = float(np_) / Rd - 1.0
    return Rd, np_, gam


def compute_from_mpt(res, f0, Uinf, c, L, D, dim="2D", y_mouth=0.0,
                     ref="base_pa", subtract_prop=False,
                     k_override=None):
    """从 MPT 结果算相位预算。

    dim="2D": res 为 mpt_core.compute_mpt 的返回；
    dim="3D": res 为 mpt3d_core.compute_mpt3d 的返回。
    ref: "base_pa" | "lip_pa" | "lip_p" | "lip_ua"
    """
    import mpt_core as mc
    import mpt3d_core as m3

    gu = np.asarray(res["gu"], float)
    gv = np.asarray(res["gv"], float)
    xc = (gu >= 0.0) & (gu <= float(L))
    j = int(np.argmin(np.abs(gv - float(y_mouth))))

    if dim == "2D":
        mf = mc.mouth_flux2d(res, y_mouth=y_mouth, ref="pa")
        qh = mf["qH"]
        pa = np.asarray(res["pa"])
        p_tot = np.asarray(res["hat"]["p"])
        x = gu
        om = 2.0 * np.pi * float(f0)
        rho0 = float(res.get("rho0", 1.225))
        # 参考：腔底/唇口/唇口声速度
        if ref == "base_pa":
            jb = int(np.argmin(np.abs(gv - mf["base_y"])))
            m = np.isfinite(pa[jb]) & xc
            p_ref = complex(np.nanmean(pa[jb][m])) if m.any() else 0j
        elif ref == "lip_pa":
            m = np.isfinite(pa[j]) & xc & (gu <= 0.004)
            p_ref = complex(np.nanmean(pa[j][m])) if m.any() else 0j
        elif ref == "lip_ua":
            mask = np.isfinite(pa)
            psif = mc._fill_complex(pa, mask)
            dy = float(np.median(np.diff(gv)))
            dx = float(np.median(np.diff(gu)))
            gy, gx = np.gradient(psif, dy, dx, edge_order=2)
            ua = 1j * gy / (om * rho0)
            m = np.isfinite(ua[j]) & xc & (gu <= 0.004)
            p_ref = complex(np.nanmean(ua[j][m])) if m.any() else 0j
        else:
            m = np.isfinite(p_tot[j]) & xc & (gu <= 0.004)
            p_ref = complex(np.nanmean(p_tot[j][m])) if m.any() else 0j
    else:
        mf = m3.mouth_flux3d(res, y_mouth=y_mouth, ref="pa")
        qh = mf["Qh"]
        pa = np.asarray(res["pa"])
        p_tot = np.asarray(res["hat"]["p"])
        x = gu
        om = 2.0 * np.pi * float(f0)
        rho0 = float(res.get("rho0", 1.225))
        if ref == "base_pa":
            jb = int(np.argmin(np.abs(gv - mf["base_y"])))
            m = np.isfinite(pa[jb]) & xc[:, None]
            p_ref = complex(np.nanmean(pa[jb][m])) if m.any() else 0j
        elif ref == "lip_pa":
            m = np.isfinite(pa[j]) & xc[:, None] & \
                (gu[:, None] <= 0.004)
            p_ref = complex(np.nanmean(pa[j][m])) if m.any() else 0j
        elif ref == "lip_ua":
            gw = np.asarray(res["gw"], float)
            mask = np.isfinite(pa)
            psif = m3._fill_complex(pa, mask)
            dx = float(np.median(np.diff(gu)))
            dy = float(np.median(np.diff(gv)))
            dz = float(np.median(np.diff(gw)))
            gx, gy, gz = m3._grad3(psif, dx, dy, dz)
            ua = 1j * gy / (om * rho0)
            m = np.isfinite(ua[j]) & xc[:, None] & (gu[:, None] <= 0.004)
            p_ref = complex(np.nanmean(ua[j][m])) if m.any() else 0j
        else:
            m = np.isfinite(p_tot[j]) & xc[:, None] & \
                (gu[:, None] <= 0.004)
            p_ref = complex(np.nanmean(p_tot[j][m])) if m.any() else 0j

    if subtract_prop:
        k_a = 2.0 * np.pi * float(f0) / float(c)
        p_ref = p_ref * np.exp(-1j * k_a * float(D))

    out = phase_ledger(qh, x, p_ref, Uinf, c, L, f0,
                       k_override=k_override)
    out["dim"] = dim
    out["ref"] = ref
    out["p_ref_abs"] = float(abs(p_ref))
    out["y_mouth"] = float(gv[j])
    out["base_y"] = float(mf["base_y"])
    out["cav_x"] = mf["cav_x"]
    return out


# ---------------------------------------------------------------- 模态法 κ
def slice_series(good, field="v", z_mid=None, dim="2D", span_avg=False):
    """把快照序列取成 (nt, ny, nx) 的实场。

    field: "v" | "wz"（展向涡量）。
    3D 时默认取 z 中间面；span_avg=True 时先对 u,v 做展向平均再求涡量，
    可显著降低三维湍流噪声、让相干模态更清晰。
    """
    out = []
    times = []
    for r in good:
        Z = r["Z"]
        u = np.asarray(Z["u"], float)
        v = np.asarray(Z["v"], float)
        if u.ndim == 3:
            if span_avg:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    u = np.nanmean(u, axis=2)
                    v = np.nanmean(v, axis=2)
            else:
                nz = u.shape[2]
                k = nz // 2 if z_mid is None else int(
                    np.argmin(np.abs(np.asarray(r["gw"], float) -
                                     z_mid)))
                u = u[:, :, k]
                v = v[:, :, k]
        if field == "v":
            f = v
        elif field == "wz":
            gu = np.asarray(r["gu"], float)
            gv = np.asarray(r["gv"], float)
            dx = gu[1] - gu[0]
            dy = gv[1] - gv[0]
            f = np.gradient(v, dx, axis=1, edge_order=2) - \
                np.gradient(u, dy, axis=0, edge_order=2)
        else:
            raise ValueError("field 只支持 v / wz")
        out.append(f)
        times.append(float(r["t"]))
    order = np.argsort(times)
    data = np.stack([out[i] for i in order])
    times = np.asarray([times[i] for i in order])
    return data, times, np.asarray(good[0]["gu"], float), \
        np.asarray(good[0]["gv"], float)


def _nan_clean(data):
    """把固体/边界外的 NaN 用 0 代替（逐点去时间均值后）。"""
    data = np.asarray(data, float)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        mean = np.nanmean(data, axis=0)
    mean = np.where(np.isfinite(mean), mean, 0.0)
    d = data - mean
    return np.where(np.isfinite(d), d, 0.0)


def phasor_mode(data, times, f0):
    """f0 复幅值场（Hann 窗），即单频最优相干结构。"""
    data = _nan_clean(data)
    nt = data.shape[0]
    w = np.hanning(nt)
    ws = float(w.sum())
    acc = np.zeros(data.shape[1:], complex)
    e = np.exp(-2j * np.pi * f0 * times)
    for i in range(nt):
        acc += w[i] * e[i] * data[i]
    return 2.0 * acc / ws


def dmd_mode(data, times, f0, rank=60):
    """Exact DMD（快照 SVD），取最接近 f0 的模态。

    返回 (mode, mu, omega, growth)。
    """
    data = _nan_clean(data)
    nt, ny, nx = data.shape
    dt = float(np.median(np.diff(times)))
    X = data.reshape(nt, -1).T.astype(complex)   # (space, nt)
    X0, X1 = X[:, :-1], X[:, 1:]
    if not (np.all(np.isfinite(X0)) and np.all(np.isfinite(X1))):
        raise ValueError("DMD 数据里仍有 NaN/inf：检查 ROI 与掩膜。")
    m = X0.shape[1]
    r = int(max(2, min(rank, m - 1)))
    C = X0.conj().T @ X0
    ev, V = np.linalg.eigh(C)
    idx = np.argsort(ev)[::-1][:r]
    ev = np.maximum(ev[idx], 1e-30)
    V = V[:, idx]
    S = np.sqrt(ev)
    U = (X0 @ V) / S
    At = U.conj().T @ X1 @ V / S
    mu, W = np.linalg.eig(At)
    ang = np.angle(mu)
    target = 2.0 * np.pi * float(f0) * dt
    d = np.abs(np.angle(np.exp(1j * (ang - target))))
    k = int(np.argmin(d))
    Phi = (X1 @ V / S) @ W[:, k]
    om = ang[k] / dt
    growth = float(np.log(max(abs(mu[k]), 1e-30)) / dt)
    return Phi.reshape(ny, nx), complex(mu[k]), float(om), growth, k


def fit_wavenumber(mode, x, y, x0, x1, yband=None, wthr=0.15):
    """对复模态做“逐行相位 + 公共斜率”拟合。

    返回 (k, Uc, kappa 由调用方算, 每行 k, 权重, 有效行数)。
    """
    mode = np.asarray(mode, complex)
    amp = np.abs(mode)
    xm = (x >= x0) & (x <= x1)
    if xm.sum() < 10:
        raise ValueError("x 区间有效点太少。")
    ysel = np.ones(len(y), bool)
    if yband is not None:
        ysel = (y >= yband[0]) & (y <= yband[1])
    # 只在有显著模态幅值的行
    row_energy = np.nansum(amp[:, xm] ** 2, axis=1)
    thr = wthr * np.nanmax(row_energy)
    ysel &= row_energy >= thr
    ks, ws = [], []
    for j in np.where(ysel)[0]:
        z = mode[j, xm]
        xr = x[xm]
        ok = np.isfinite(z) & (amp[j, xm] > 0.05 *
                               max(np.nanmax(amp), 1e-30))
        if ok.sum() < 10:
            continue
        ph = np.unwrap(np.angle(z[ok]))
        k, b = np.polyfit(xr[ok], ph, 1)
        w = float(np.sum(amp[j, xm][ok] ** 2))
        ks.append(k)
        ws.append(w)
    if len(ks) < 2:
        raise ValueError("有效行不足：检查 ROI/阈值。")
    ks = np.asarray(ks)
    ws = np.asarray(ws)
    kbar = float(np.sum(ws * ks) / np.sum(ws))
    sd = float(np.sqrt(np.sum(ws * (ks - kbar) ** 2) / np.sum(ws)))
    return kbar, ks, ws, sd


def _p_slice(r, span_avg=True):
    p = np.asarray(r["Z"]["p"], float)
    if p.ndim == 3:
        if span_avg:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                p = np.nanmean(p, axis=2)
        else:
            p = p[:, :, p.shape[2] // 2]
    return p


def edge_force_series(good, L=0.08, delta=0.004, span_avg=True):
    """角点非定常力（2D 单位展向）的时间序列。

    F(t) = p(腔内侧, x∈[L−δ,L], y<0) − p(下游侧, x∈[L,L+δ], y>0)
    取距口部最近的流体行；3D 先展向平均 p。
    """
    if len(good) < 4:
        raise ValueError("至少需要 4 个快照。")
    times = np.array([r["t"] for r in good], float)
    P = [_p_slice(r, span_avg) for r in good]
    gu = np.asarray(good[0]["gu"], float)
    gv = np.asarray(good[0]["gv"], float)
    idown = (gu >= L) & (gu <= L + delta)
    icav = (gu >= L - delta) & (gu < L)
    if idown.sum() < 1 or icav.sum() < 1:
        raise ValueError("δ 太小或网格太粗：放宽 δ。")
    jup = None
    for j in range(len(gv)):
        if gv[j] <= 0:
            continue
        if np.mean(np.isfinite(P[0][j, idown])) > 0.5:
            jup = j
            break
    jdn = None
    for j in range(len(gv) - 1, -1, -1):
        if gv[j] >= 0:
            continue
        if np.mean(np.isfinite(P[0][j, icav])) > 0.5:
            jdn = j
            break
    if jup is None or jdn is None:
        raise ValueError("找不到角点两侧的流体行：检查范围/掩膜。")
    F = np.array([np.nanmean(p[jdn, icav]) - np.nanmean(p[jup, idown])
                  for p in P])
    return dict(F=F, times=times, jup=jup, jdn=jdn,
                y_up=float(gv[jup]), y_dn=float(gv[jdn]),
                x_cav=(float(gu[icav][0]), float(gu[icav][-1])),
                x_down=(float(gu[idown][0]), float(gu[idown][-1])))


def base_pressure_series(good, L=0.08, span_avg=True):
    """腔底平均压力时间序列（参考 χ 的时域版本）。"""
    times = np.array([r["t"] for r in good], float)
    P = [_p_slice(r, span_avg) for r in good]
    gu = np.asarray(good[0]["gu"], float)
    gv = np.asarray(good[0]["gv"], float)
    xc = (gu >= 0.0) & (gu <= L)
    jb = None
    for j in range(len(gv)):
        if np.mean(np.isfinite(P[0][j, xc])) > 0.8:
            jb = j
            break
    if jb is None:
        raise ValueError("找不到腔底流体行。")
    S = np.array([np.nanmean(p[jb, xc]) for p in P])
    return dict(chi=S, times=times, jb=jb, y=float(gv[jb]))


def series_phasor(series, times, f0):
    """Hann 窗 DFT，返回 f0 复幅值。"""
    x = np.asarray(series, float)
    t = np.asarray(times, float)
    m = np.isfinite(x)
    if m.sum() < 4:
        raise ValueError("有效时间点不足。")
    x = x[m]
    t = t[m]
    w = np.hanning(len(x))
    acc = 2.0 * np.sum(w * (x - np.mean(x)) *
                       np.exp(-2j * np.pi * f0 * t)) / max(w.sum(), 1e-30)
    return complex(acc)


def base_chi(res, dim, L=0.08, cav_x=(0.0, 0.08)):
    """取腔底平均 p_A 作为参考 χ（与 α 账本同一算法）。"""
    import mpt_core as mc
    import mpt3d_core as m3
    gu = np.asarray(res["gu"], float)
    gv = np.asarray(res["gv"], float)
    pa = np.asarray(res["pa"])
    xc = (gu >= cav_x[0]) & (gu <= cav_x[1])
    if dim == "2D":
        mf = mc.mouth_flux2d(res, y_mouth=0.0, ref="pa")
        jb = int(np.argmin(np.abs(gv - mf["base_y"])))
        m = np.isfinite(pa[jb]) & xc
        chi = complex(np.nanmean(pa[jb][m])) if m.any() else 0j
    else:
        mf = m3.mouth_flux3d(res, y_mouth=0.0, ref="pa")
        jb = int(np.argmin(np.abs(gv - mf["base_y"])))
        m = np.isfinite(pa[jb]) & xc[:, None]
        chi = complex(np.nanmean(pa[jb][m])) if m.any() else 0j
    return chi, jb, float(gv[jb])


def reference_phasor(res, dim, ref="base_pa", f0=550.0, c=340.3,
                     L=0.08, D=0.12, y_mouth=0.0, subtract_prop=False,
                     mf=None):
    """与 α 账本一致的参考复声压（base_pa / lip_pa / lip_p / lip_ua）。"""
    import mpt_core as mc
    import mpt3d_core as m3
    gu = np.asarray(res["gu"], float)
    gv = np.asarray(res["gv"], float)
    pa = np.asarray(res["pa"])
    p_tot = np.asarray(res["hat"]["p"])
    j = int(np.argmin(np.abs(gv - float(y_mouth))))
    xc = (gu >= 0.0) & (gu <= float(L))
    om = 2.0 * np.pi * float(f0)
    rho0 = float(res.get("rho0", 1.225))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        if ref == "base_pa":
            if mf is None:
                mf = (mc.mouth_flux2d(res, y_mouth=y_mouth, ref="pa")
                      if dim == "2D" else
                      m3.mouth_flux3d(res, y_mouth=y_mouth, ref="pa"))
            jb = int(np.argmin(np.abs(gv - mf["base_y"])))
            if dim == "2D":
                m = np.isfinite(pa[jb]) & xc
                p_ref = complex(np.nanmean(pa[jb][m])) if m.any() else 0j
            else:
                m = np.isfinite(pa[jb]) & xc[:, None]
                p_ref = complex(np.nanmean(pa[jb][m])) if m.any() else 0j
        elif ref == "lip_pa":
            if dim == "2D":
                m = np.isfinite(pa[j]) & xc & (gu <= 0.004)
                p_ref = complex(np.nanmean(pa[j][m])) if m.any() else 0j
            else:
                m = np.isfinite(pa[j]) & xc[:, None] & \
                    (gu[:, None] <= 0.004)
                p_ref = complex(np.nanmean(pa[j][m])) if m.any() else 0j
        elif ref == "lip_ua":
            mask = np.isfinite(pa)
            if dim == "2D":
                psif = mc._fill_complex(pa, mask)
                dy = float(np.median(np.diff(gv)))
                dx = float(np.median(np.diff(gu)))
                gy, gx = np.gradient(psif, dy, dx, edge_order=2)
                ua = 1j * gy / (om * rho0)
                m = np.isfinite(ua[j]) & xc & (gu <= 0.004)
                p_ref = complex(np.nanmean(ua[j][m])) if m.any() else 0j
            else:
                gw = np.asarray(res["gw"], float)
                psif = m3._fill_complex(pa, mask)
                dx = float(np.median(np.diff(gu)))
                dy = float(np.median(np.diff(gv)))
                dz = float(np.median(np.diff(gw)))
                gx, gy, gz = m3._grad3(psif, dx, dy, dz)
                ua = 1j * gy / (om * rho0)
                m = np.isfinite(ua[j]) & xc[:, None] & \
                    (gu[:, None] <= 0.004)
                p_ref = complex(np.nanmean(ua[j][m])) if m.any() else 0j
        else:  # lip_p
            if dim == "2D":
                m = np.isfinite(p_tot[j]) & xc & (gu <= 0.004)
                p_ref = complex(np.nanmean(p_tot[j][m])) if m.any() else 0j
            else:
                m = np.isfinite(p_tot[j]) & xc[:, None] & \
                    (gu[:, None] <= 0.004)
                p_ref = complex(np.nanmean(p_tot[j][m])) if m.any() else 0j
    if subtract_prop:
        p_ref = p_ref * np.exp(-1j * om / float(c) * float(D))
    return complex(p_ref)


def phase_localization(mode, x, y, wthr=0.15, amp_thr=0.10,
                       k_ref=None, p_ref=None, lip_w=0.004):
    """把相位失配沿 x 定位。

    k_ref 给定时用它与 α 账本统一（推荐）；否则用平均 Φ 的拟合斜率。
    p_ref 给定时额外交出唇口/边缘相位与 alpha_edge_loc。
    """
    """把相位失配沿 x 定位：返回 A(x)、Φ(x)、k_loc、γ'(x)、γ_cum(x)。

    只定位“对流/形成”部分：Φ 为各行相对 x0 的相位，k̄ 为加权拟合；
    γ_cum(L) 对应 α 账本里的 φ_form/2π（不含唇口/发射项）。
    """
    mode = np.asarray(mode, complex)
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    amp = np.abs(mode)
    ny, nx = mode.shape
    row_e = np.nansum(amp ** 2, axis=1)
    if not np.any(row_e > 0):
        raise ValueError("模态全为 0。")
    sel = row_e >= wthr * np.nanmax(row_e)
    if sel.sum() < 2:
        raise ValueError("有效行不足：降低阈值或扩大 ROI。")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        am = np.nanmean(amp[sel], axis=0)
    xm = np.isfinite(am) & (am > amp_thr * np.nanmax(am))
    # 取包含最大幅值的连续段
    imax = int(np.nanargmax(am))
    i0 = imax
    while i0 > 0 and xm[i0 - 1]:
        i0 -= 1
    i1 = imax
    while i1 < nx - 1 and xm[i1 + 1]:
        i1 += 1
    if i1 - i0 < 10:
        raise ValueError("模态在 x 方向太短。")
    xs = x[i0:i1 + 1]
    A = amp[sel][:, i0:i1 + 1]
    M = mode[sel][:, i0:i1 + 1]
    phi = np.unwrap(np.angle(M), axis=1)
    phi0 = phi[:, 0]
    phi = phi - phi0[:, None]
    w = A ** 2
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        num = np.nansum(w * phi, axis=0)
        den = np.nansum(w, axis=0)
        Aavg = np.nansum(w * A, axis=0) / np.maximum(den, 1e-30)
    Phi = num / np.maximum(den, 1e-30)
    # 加权线性拟合 kbar
    wf = w[np.isfinite(phi)]
    xf = np.tile(xs, (w.shape[0], 1))[np.isfinite(phi)]
    pf = phi[np.isfinite(phi)]
    kbar = np.polyfit(xf, pf, 1, w=np.sqrt(np.maximum(wf, 1e-30)))[0]
    k_used = float(k_ref) if k_ref is not None else float(kbar)
    k_loc = np.gradient(Phi, xs)
    gamma_cum = (Phi - k_used * (xs - xs[0])) / (2.0 * np.pi)
    gamma_loc = (k_loc - k_used) / (2.0 * np.pi)
    ipk = int(np.nanargmax(np.abs(gamma_loc)))

    def _circ_phase(mask):
        if not np.any(mask):
            return float("nan")
        Ms = M[:, mask]
        As = A[:, mask]
        z = Ms / np.maximum(np.abs(Ms), 1e-30)
        ww = As ** 2
        zr = np.nansum(ww * z, axis=1) / np.maximum(
            np.nansum(ww, axis=1), 1e-30)
        wr = np.nansum(ww, axis=1)
        zc = np.nansum(wr * zr) / max(np.nansum(wr), 1e-30)
        return float(np.angle(zc))

    mlip = (xs <= xs[0] + lip_w)
    medge = (xs >= xs[-1] - lip_w)
    ph_lip = _circ_phase(mlip) if mlip.sum() >= 2 else \
        float(np.angle(M[0, 0]))
    ph_edge = _circ_phase(medge) if medge.sum() >= 2 else \
        float(np.angle(M[0, -1]))
    if p_ref is not None:
        pr = float(np.angle(complex(p_ref)))
        ph_lip = _wrap_pi(ph_lip - pr)
        ph_edge = _wrap_pi(ph_edge - pr)
        alpha_edge_loc = ph_lip / (2.0 * np.pi) + float(gamma_cum[-1])
    else:
        alpha_edge_loc = float("nan")
    return dict(x=xs, amp=Aavg, phi=Phi, k=k_used, k_fit=float(kbar),
                k_diff=float(kbar - k_used), k_loc=k_loc,
                gamma_loc=gamma_loc, gamma_cum=gamma_cum,
                x_peak=float(xs[ipk]), gl_peak=float(gamma_loc[ipk]),
                gamma_total=float(gamma_cum[-1]),
                phi_lip=float(ph_lip), phi_edge=float(ph_edge),
                alpha_edge_loc=float(alpha_edge_loc),
                nrows=int(sel.sum()), rows=np.where(sel)[0])


def selftest():
    """合成检验：均匀/非均匀对流的相位分解。"""
    ok = True
    L, f0, Uinf, c = 0.08, 550.0, 15.0, 340.0
    x = np.linspace(0.0, L, 400)
    om = 2 * np.pi * f0
    # 均匀对流：q_H = exp(i(kx+φ0))，参考相位 φ0
    k = om / 9.0
    phi0 = 0.4
    q = 1.2 * np.exp(1j * (k * x + phi0))
    p_ref = np.exp(1j * phi0)
    r = phase_ledger(q, x, p_ref, Uinf, c, L, f0)
    print("[1] 均匀对流: Uc=%.3f (应 9.000), κ=%.3f, φ_rec=%.3e, "
          "φ_form=%.3e, φ_dist=%.3e, α_meas=%.3e"
          % (r["Uc"], r["kappa"], r["phi_rec"], r["phi_form"],
             r["phi_dist"], r["alpha_meas"]))
    ok &= abs(r["Uc"] - 9.0) < 1e-3
    ok &= abs(_wrap_pi(r["phi_rec"] - 0.0)) < 1e-10
    ok &= abs(r["phi_form"]) < 1e-10
    ok &= abs(_wrap_half(r["alpha_meas"])) < 1e-10

    # 非均匀对流：Uc(x) = 6 + 6 x/L
    Ucx = 6.0 + 6.0 * x / L
    phi = np.concatenate([[0.0], np.cumsum(om / Ucx[:-1] *
                                           np.diff(x))])
    q2 = 1.0 * np.exp(1j * phi)
    r2 = phase_ledger(q2, x, np.exp(1j * 0.0), Uinf, c, L, f0)
    kfit = np.polyfit(x, phi, 1)[0]
    phi_form_ref = (phi[-1] - phi[0]) - kfit * L
    print("[2] 非均匀对流: Uc_avg=%.3f, φ_form=%.4f (应 %.4f), "
          "α_meas=%.4f"
          % (r2["Uc"], r2["phi_form"], phi_form_ref,
             r2["alpha_meas"]))
    ok &= abs(r2["phi_form"] - phi_form_ref) < 1e-6
    ok &= abs(r2["alpha_meas"] - _wrap_half(phi_form_ref /
                                            (2 * np.pi))) < 1e-6

    # 反演一致性
    n = 5
    ae = alpha_eff(n, f0, L, Uinf, c, r["kappa"])
    print("[3] α_eff(n=5)=%.4f" % ae)

    # 模态法：合成行进波，phasor 与 DMD 都应给出 k
    nt, ny, nx = 96, 30, 120
    xx = np.linspace(0.0, L, nx)
    yy = np.linspace(-0.02, 0.01, ny)
    tt = np.arange(nt) * (1.0 / f0) / 12.0
    kk = 2 * np.pi * f0 / 9.0
    X, Y = np.meshgrid(xx, yy, indexing="xy")
    amp_y = np.exp(-((Y + 0.005) / 0.006) ** 2)
    data = np.array([amp_y * np.cos(2 * np.pi * f0 * t - kk * X)
                     for t in tt])
    ph = phasor_mode(data, tt, f0)
    kb, ks, ws, sd = fit_wavenumber(ph, xx, yy, 0.01, L,
                                    yband=(-0.015, 0.005))
    Ucp = 2 * np.pi * f0 / abs(kb)
    print("[4] phasor 模态: Uc=%.3f (应 9.000), κ=%.3f, sd=%.3f"
          % (Ucp, Ucp / Uinf, sd))
    ok &= abs(Ucp - 9.0) < 1e-2
    md, mu, om_, gr, ki = dmd_mode(data, tt, f0, rank=8)
    kb2, _, _, sd2 = fit_wavenumber(md, xx, yy, 0.01, L,
                                    yband=(-0.015, 0.005))
    Ucd = 2 * np.pi * f0 / abs(kb2)
    print("[5] DMD 模态: Uc=%.3f (应 9.000), |mu|=%.4f, sd=%.3f"
          % (Ucd, abs(mu), sd2))
    ok &= abs(Ucd - 9.0) < 0.2

    # 含 NaN（固体区）时 DMD 不应崩
    data_nan = data.copy()
    data_nan[:, :3, :5] = np.nan
    try:
        md2, _, _, _, _ = dmd_mode(data_nan, tt, f0, rank=8)
        kb3, _, _, _ = fit_wavenumber(md2, xx, yy, 0.01, L,
                                      yband=(-0.015, 0.005))
        Ucn = 2 * np.pi * f0 / abs(kb3)
        print("[6] DMD 含 NaN: Uc=%.3f (应≈9.000)" % Ucn)
        ok &= abs(Ucn - 9.0) < 0.3
    except Exception as e:
        print("[6] DMD 含 NaN 失败:", e)
        ok = False
    # 相位失配定位：非均匀对流应给出γ_cum，均匀对流应为0
    mode_u = amp_y * np.exp(1j * (kk * X))
    loc_u = phase_localization(mode_u, xx, yy)
    print("[7] 定位(均匀): γ_total=%.3e, peak x=%.1f mm"
          % (loc_u["gamma_total"], loc_u["x_peak"] * 1e3))
    ok &= abs(loc_u["gamma_total"]) < 1e-6
    Ucxx = 6.0 + 6.0 * xx / L
    phi_nu = np.concatenate([[0.0], np.cumsum(
        2 * np.pi * f0 / Ucxx[:-1] * np.diff(xx))])
    mode_nu = amp_y * np.exp(1j * phi_nu[None, :])
    loc_n = phase_localization(mode_nu, xx, yy)
    kbar_n = np.polyfit(xx, phi_nu, 1)[0]
    gam_ref = ((phi_nu[-1] - phi_nu[0]) -
               kbar_n * (xx[-1] - xx[0])) / (2 * np.pi)
    print("[8] 定位(非均匀): γ_total=%.4f (应 %.4f), peak x=%.1f mm"
          % (loc_n["gamma_total"], gam_ref,
             loc_n["x_peak"] * 1e3))
    ok &= abs(loc_n["gamma_total"] - gam_ref) < 1e-3
    # 时域复幅值：cos(ωt+φ) 应恢复幅值和相位
    ts = np.arange(0, 4.0 / f0, 1.0 / f0 / 16.0)
    xs = 3.0 * np.cos(2 * np.pi * f0 * ts + 0.7)
    ph = series_phasor(xs, ts, f0)
    print("[9] series_phasor: |A|=%.4f (应3), phase=%.4f (应0.7)"
          % (abs(ph), np.angle(ph)))
    ok &= abs(abs(ph) - 3.0) < 5e-3
    ok &= abs(_wrap_pi(np.angle(ph) - 0.7)) < 5e-3
    print("ALPHA SELFTEST", "OK" if ok else "FAILED")
    return ok


if __name__ == "__main__":
    selftest()
