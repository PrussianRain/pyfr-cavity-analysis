# -*- coding: utf-8 -*-
"""
model_core.py —— 深腔流声耦合的低阶动力学模型（独立模块）

参考
  C. Bourquard, A. Faure-Beaulieu & N. Noiray,
  "Whistling of deep cavities subject to turbulent grazing flow:
   intermittently unstable aeroacoustic feedback",
  J. Fluid Mech. 909 (2021) A19, doi:10.1017/jfm.2020.984.

两套模型
--------
A. 文献双振子（paper）
   腔体导纳  A(s) = rho*c*uhat/phat = -gamma*s/(s^2+2*alpha*s+omega_a^2)
   口部阻抗  Z(s) = phat/(rho*c*uhat)
                  = n*(s^2+2*m*s+omega_l^2)/(s^2+2*d*s+omega_r^2)
   消去 u：
       u'' + 2*alpha*u' + omega_a^2*u = -gamma*p'
       p'' + 2*beta*p' + omega_r^2*p = mu*u' + sigma*u
   beta=(2d+n*gamma)/2, mu=2n(m-alpha), sigma=n(omega_l^2-omega_a^2)。
   非线性：d=d(|p|), m=m(p^2)，得到超临界 Hopf、极限环、噪声间歇。

B. 两端口 + 延迟（delay）
       p'' + (omega_e/Q)*p' + omega_e^2*p = S_e(t)
       a'  = [sigma_s + i*omega_s - beta_s*|a|^2]*a + S_r(t)
   唇口：S_r = K_r*omega_e*p(t-tau_r)/(rho*c)*exp(i*phi_r)
   边缘：S_e = rho*c*omega_e^2*K_e*a(t-tau_e)*exp(i*phi_e)
         （edge_deriv=True 时对 a 求导，代表偶极子/涡加速度的 +90°）
   tau_e=L/(kappa*U)，tau_r=L/c，G=K_e*K_r。
   线性化特征方程：
       (omega_e^2-w^2+i*w*omega_e/Q)*(-sigma_s+i*(w-omega_s))
         = G*omega_e^3*(i*w/omega_e)^q*exp(i*(phi_r+phi_e))*exp(-i*w*tau)
   复根 → 频率牵引/锁频/增长率；相位预算 → alpha/gamma。

约定
----
* exp(-i*omega*t)；w=omega_r+i*sigma，sigma>0 不稳定。
* 内部角度 rad，界面显示 deg。
* 纯 numpy/scipy，便于 PyInstaller。

自检
----
    python model_core.py --selftest
"""

from __future__ import annotations

import math

import numpy as np
from scipy.optimize import brentq, root
# 不用 scipy.signal：PyInstaller 冻结时该导入链会报
# “name 'obj' is not defined”。下面用纯 numpy 实现 hilbert/welch/二阶滤波。

TWOPI = 2.0 * np.pi


# ====================================================================== 工具
def wrap_pi(x):
    """折到 [-0.5,0.5)（周期）。"""
    return (np.asarray(x) + 0.5) % 1.0 - 0.5


def wrap_rad(x):
    """折到 [-pi,pi)。"""
    return (np.asarray(x) + np.pi) % TWOPI - np.pi


def smooth(x, n=5):
    x = np.asarray(x, dtype=float)
    if n <= 1 or x.size < n:
        return x
    k = np.ones(n) / n
    xp = np.pad(x, (n // 2, n - 1 - n // 2), mode="reflect")
    return np.convolve(xp, k, mode="valid")


def rms(x):
    x = np.asarray(x, dtype=float)
    return float(np.sqrt(np.mean((x - np.mean(x)) ** 2)))


def hilbert(x):
    """解析信号（FFT 实现，替代 scipy.signal.hilbert）。"""
    x = np.asarray(x, dtype=float)
    n = x.size
    if n < 2:
        return np.zeros_like(x)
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


def welch(x, fs=1.0, nperseg=256):
    """Welch PSD（Hann 窗、50% 重叠；替代 scipy.signal.welch）。"""
    x = np.asarray(x, dtype=float)
    n = x.size
    if n < 8:
        return np.array([0.0]), np.array([0.0])
    nperseg = int(min(max(8, nperseg), n))
    step = max(1, nperseg // 2)
    w = np.hanning(nperseg)
    U = float(np.sum(w * w))
    nseg = 1 + (n - nperseg) // step
    S = np.zeros(nperseg // 2 + 1)
    for i in range(nseg):
        seg = x[i * step:i * step + nperseg]
        seg = seg - np.mean(seg)
        X = np.fft.rfft(seg * w)
        S += np.abs(X) ** 2
    S /= max(nseg, 1) * fs * max(U, 1e-300)
    if nperseg % 2 == 0:
        S[1:-1] *= 2.0
    else:
        S[1:] *= 2.0
    f = np.fft.rfftfreq(nperseg, 1.0 / fs)
    return f, S


# ======================================================================
# A. 文献双振子
# ======================================================================
PAPER_DEFAULTS = dict(
    n0=11.8, d1=0.273, d2=8.03e-4,
    m1=2.75e-4, m3=3.90e-10,
    Stl=0.375, Str=0.461,
)


def paper_params(U, L, W=0.030, c=345.0, rho=1.2, mode=3,
                 alpha=None, Q=None, **kw):
    """文献双振子参数。mode=1 为 1/4 波，mode=3 为 3/4 波。"""
    U = float(max(U, 1e-9))
    L = float(L)
    W = float(W)
    c = float(c)
    M = U / c
    p = dict(U=U, L=L, W=W, c=c, rho=rho, mode=int(mode), M=M)
    p.update(PAPER_DEFAULTS)
    p.update({k: v for k, v in kw.items() if k in PAPER_DEFAULTS})
    p["gamma"] = 2.0 * c / L
    p["omega_a"] = mode * math.pi * c / (2.0 * L)
    if alpha is None:
        alpha = p["omega_a"] / (2.0 * float(Q)) if Q else 40.0
    p["alpha"] = float(alpha)
    p["Q"] = float(Q) if Q else p["omega_a"] / (2.0 * p["alpha"])
    p["n"] = p["n0"] * M ** 2
    p["omega_l"] = TWOPI * p["Stl"] * U / W
    p["omega_r"] = TWOPI * p["Str"] * U / W
    return p


def paper_coeffs(p, amp=0.0, U=None):
    """给定 |p| 和瞬时 U 的等效系数（文献 4.2）。"""
    U = float(max(U if U is not None else p["U"], 1e-9))
    M = U / p["c"]
    n = p["n0"] * M ** 2
    d = (U / p["W"]) * (p["d1"] + p["d2"] * float(amp))
    m = (p["c"] / (p["W"] * M ** 3)) * (p["m1"] + p["m3"] * float(amp) ** 2)
    wl = TWOPI * p["Stl"] * U / p["W"]
    wr = TWOPI * p["Str"] * U / p["W"]
    beta = (2.0 * d + n * p["gamma"]) / 2.0
    mu = 2.0 * n * (m - p["alpha"])
    sigma = n * (wl ** 2 - p["omega_a"] ** 2)
    return dict(U=U, M=M, n=n, d=d, m=m, omega_l=wl, omega_r=wr,
                beta=beta, mu=mu, sigma=sigma, amp=float(amp))


def paper_matrix(p, amp=0.0, U=None):
    co = paper_coeffs(p, amp=amp, U=U)
    wa, ga, al = p["omega_a"], p["gamma"], p["alpha"]
    A = np.array([
        [0.0, 1.0, 0.0, 0.0],
        [-wa ** 2, -2.0 * al, 0.0, -ga],
        [0.0, 0.0, 0.0, 1.0],
        [co["sigma"], co["mu"], -co["omega_r"] ** 2, -2.0 * co["beta"]],
    ])
    return A, co


def paper_eigs(p, amp=0.0, U=None):
    A, co = paper_matrix(p, amp=amp, U=U)
    ev = np.linalg.eigvals(A)
    ev = ev[np.argsort(-ev.real)]
    return ev, co


def paper_growth(p, amp=0.0, U=None):
    ev, co = paper_eigs(p, amp=amp, U=U)
    pos = ev[ev.imag >= 0]
    if pos.size == 0:
        pos = ev
    z = pos[np.argmax(pos.real)]
    return float(z.real), float(abs(z.imag)), co


def paper_limit_cycle(p, Bmax=3000.0):
    """描述函数法找 Re(lambda_max)=0 的极限环幅值 B [Pa]。"""
    g0, _, _ = paper_growth(p, amp=0.0)
    if g0 <= 0.0:
        return None
    if paper_growth(p, amp=Bmax)[0] > 0.0:
        return None
    try:
        B = brentq(lambda b: paper_growth(p, amp=b)[0], 0.0, Bmax,
                   xtol=1e-4, rtol=1e-10, maxiter=200)
    except Exception:
        Bs = np.linspace(0.0, Bmax, 80)
        gs = np.array([paper_growth(p, amp=b)[0] for b in Bs])
        k = np.where(np.diff(np.sign(gs)) != 0)[0]
        if k.size == 0:
            return None
        i = int(k[0])
        B = Bs[i] + (Bs[i + 1] - Bs[i]) * (-gs[i]) / (gs[i + 1] - gs[i])
    g, f, _ = paper_growth(p, amp=B)
    return dict(B=float(B), f=float(f), growth0=float(g0), growth=float(g))


def paper_simulate(p, T=0.20, dt=1.0e-5, U=None, amp0=1e-3,
                   noise_add=0.0, noise_param=0.0, tau_noise=0.05,
                   seed=0, U_series=None):
    """文献非线性模型时域积分。noise_add 为 Gamma_xi；noise_param 为 sigma_U。"""
    rng = np.random.default_rng(seed)
    n = max(2, int(round(T / dt)))
    t = np.arange(n + 1) * dt
    U0 = float(U if U is not None else p["U"])
    y = np.array([0.0, 0.0, amp0, 0.0])
    Y = np.empty((n + 1, 4))
    Y[0] = y
    chi = 0.0
    chis = np.zeros(n + 1)

    def rhs(yy, Ut):
        u, ud, pr, pd = yy
        co = paper_coeffs(p, amp=abs(pr), U=Ut)
        udd = -2.0 * p["alpha"] * ud - p["omega_a"] ** 2 * u - p["gamma"] * pd
        pdd = (-2.0 * co["beta"] * pd - co["omega_r"] ** 2 * pr
               + co["mu"] * ud + co["sigma"] * u)
        return np.array([ud, udd, pd, pdd])

    sq_add = math.sqrt(max(noise_add, 0.0))
    for i in range(n):
        if U_series is not None:
            Ut = float(np.interp(t[i], U_series[0], U_series[1]))
        elif noise_param > 0.0:
            Ut = U0 * (1.0 + chi)
        else:
            Ut = U0
        Ut = max(Ut, 1e-6)
        k1 = rhs(y, Ut)
        k2 = rhs(y + 0.5 * dt * k1, Ut)
        k3 = rhs(y + 0.5 * dt * k2, Ut)
        k4 = rhs(y + dt * k3, Ut)
        y = y + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        if noise_add > 0.0:
            y[1] += sq_add * math.sqrt(dt) * rng.standard_normal()
        if noise_param > 0.0:
            chi += (-chi / tau_noise) * dt + math.sqrt(
                2.0 * noise_param ** 2 / tau_noise * dt) * \
                rng.standard_normal()
            chi = float(np.clip(chi, -0.45, 0.45))
        Y[i + 1] = y
        chis[i + 1] = chi

    pr = Y[:, 2]
    env = np.abs(hilbert(pr - np.mean(pr)))
    return dict(t=t, p=pr, u=Y[:, 0], pd=Y[:, 3], chi=chis,
                U=U0 * (1.0 + chis) if noise_param > 0 else np.full_like(t, U0),
                env=env, dt=dt)


def paper_bifurcation(U, Ls, W=0.030, c=345.0, mode=3, alpha=None, Q=None):
    Ls = np.asarray(Ls, dtype=float)
    B = np.full(Ls.shape, np.nan)
    F = np.full(Ls.shape, np.nan)
    for i, L in enumerate(Ls):
        pp = paper_params(U, L, W=W, c=c, mode=mode, alpha=alpha, Q=Q)
        lc = paper_limit_cycle(pp)
        if lc is not None:
            B[i], F[i] = lc["B"], lc["f"]
    return B, F


def paper_stability_map(Us, Ls, W=0.030, c=345.0, mode=3,
                        alpha=None, Q=None):
    Us = np.asarray(Us, dtype=float)
    Ls = np.asarray(Ls, dtype=float)
    G = np.full((Ls.size, Us.size), np.nan)
    F = np.full((Ls.size, Us.size), np.nan)
    for j, U in enumerate(Us):
        for i, L in enumerate(Ls):
            pp = paper_params(U, L, W=W, c=c, mode=mode, alpha=alpha, Q=Q)
            g, f, _ = paper_growth(pp)
            G[i, j], F[i, j] = g, f
    return G, F


# ======================================================================
# B. 两端口 + 延迟
# ======================================================================
def delayed_params(f_e=585.0, Q=10.0, L=0.080, c=340.3, U=15.0,
                   kappa=0.61, St_s=3.0327, W=0.080, rho=1.2,
                   sigma_s=-50.0, beta_s=1.0e-2,
                   K_e=1.0, K_r=None, G=None,
                   phi_r=0.319535, phi_e=0.319535, edge_deriv=False,
                   tau_r=None, tau_e=None, **kw):
    """两端口模型参数。G=K_e*K_r；tau_e=L/(kappa*U)，tau_r=L/c。

    订正默认工况（2026-11-25）：f_e=585 Hz, L=80 mm, U=15 m/s。
    配套按 Liu D=120：W=80 mm, c=340.3, kappa=0.61, Q=10,
    St_s=3.0327, phi_r=phi_e=18.308 deg（U=15 时 R_d=5.25，n=5）。
    旧默认：f_e=554.9, Q=30, L=0.12, c=343, U=36, kappa=0.60,
    St_s=0.40, W=0.030, phi=0。
    """
    f_e = float(f_e)
    Q = float(Q)
    we = TWOPI * f_e
    U = float(max(U, 1e-9))
    tau_e = (L / (kappa * U) if kappa > 0 else 0.0) if tau_e is None \
        else float(tau_e)
    tau_r = (L / c) if tau_r is None else float(tau_r)
    if G is None:
        G = (K_e * K_r) if K_r is not None else 1.0e-3
    if K_r is None:
        K_r = G / K_e if K_e != 0 else 0.0
    ws = TWOPI * St_s * U / W if W > 0 else 0.0
    p = dict(f_e=f_e, omega_e=we, Q=Q, L=L, c=c, U=U, kappa=kappa,
             St_s=St_s, W=W, rho=rho, omega_s=ws, sigma_s=float(sigma_s),
             beta_s=float(beta_s), K_e=float(K_e), K_r=float(K_r),
             G=float(G), phi_r=float(phi_r), phi_e=float(phi_e),
             edge_deriv=bool(edge_deriv), tau_e=float(tau_e),
             tau_r=float(tau_r), tau=float(tau_e + tau_r))
    p.update({k: v for k, v in kw.items() if k not in p})
    return p


def delayed_C(lam, p):
    """闭环回差 C(lam)=1-Hc*Hs*Hr*He*exp(-lam*tau)。

    lam 是 Laplace 变量（e^{lam t}），lam=growth+i*omega。
    Hc=1/(lam^2+(we/Q)lam+we^2)
    Hs=1/(lam-sigma_s-i*omega_s)
    Hr=K_r*exp(i*phi_r)
    He=K_e*exp(i*phi_e)*(lam/we)^q
    """
    lam = np.asarray(lam, dtype=complex)
    we = p["omega_e"]
    q = 1 if p.get("edge_deriv", False) else 0
    den = ((lam ** 2 + (we / p["Q"]) * lam + we ** 2)
           * (lam - p["sigma_s"] - 1j * p["omega_s"]))
    # 实系统 → 复幅值：剪切层方程里的实源 p 贡献 1/2，
    # 因此复特征方程用 G/2（与 4x4 实矩阵本征值一致）。
    arg = -lam * p["tau"]
    arg = np.clip(np.real(arg), -40.0, 40.0) + 1j * np.imag(arg)
    num = (0.5 * p["G"] * we ** 3 * (lam / we) ** q
           * np.exp(1j * (p["phi_r"] + p["phi_e"]))
           * np.exp(arg))
    return 1.0 - num / den


def delayed_D(lam, p):
    """别名：回差 C(lam)。保留旧名方便调用。"""
    return delayed_C(lam, p)


def _dedupe(rs, tol=1e-4):
    out = []
    for z in rs:
        if not np.isfinite(z.real) or not np.isfinite(z.imag):
            continue
        if all(abs(z - q) > tol * max(1.0, abs(z)) for q in out):
            out.append(z)
    return out


def delayed_roots(p, fmin=0.25, fmax=1.60, nscan=2400, nstart=4,
                  verbose=False):
    """闭环复根（lam=growth+i*omega），按 Re 降序。"""
    we = p["omega_e"]
    if p.get("G", 0.0) == 0.0:
        Q = p["Q"]
        wc = math.sqrt(max(we ** 2 - (we / (2 * Q)) ** 2, 0.0))
        cav = -we / (2 * Q) + 1j * wc
        sh = p["sigma_s"] + 1j * p["omega_s"]
        return [cav, np.conj(cav), sh, np.conj(sh)]

    om = np.linspace(fmin * we, fmax * we, int(nscan))
    ad = np.abs(delayed_C(1j * om, p))
    idx = np.where((ad[1:-1] <= ad[:-2]) & (ad[1:-1] <= ad[2:]))[0] + 1
    if idx.size == 0:
        idx = np.array([int(np.argmin(ad))])
    # 局部极小 + 均匀候选，避免高 Q/多分支漏根
    uni = np.arange(0, om.size, max(1, om.size // 60))
    idx = np.unique(np.concatenate([idx[np.argsort(ad[idx])][:20], uni]))
    roots = []
    for i in idx:
        for dgr in (0.0, 0.02 * we, -0.02 * we, 0.06 * we, -0.06 * we):
            l0 = dgr + 1j * om[i]

            def fun(z):
                lam = z[0] + 1j * z[1]
                val = delayed_C(lam, p)
                s = max(abs(delayed_C(1j * z[1], p)), 1e-300)
                return np.array([val.real / s, val.imag / s])

            sol = root(fun, np.array([l0.real, l0.imag]),
                       method="hybr", tol=1e-11)
            if not sol.success:
                continue
            z = sol.x[0] + 1j * sol.x[1]
            if not (-0.5 * we < z.real < 0.7 * we):
                continue
            if not (0.20 * we < z.imag < 1.80 * we):
                continue
            s0 = max(abs(delayed_C(1j * z.imag, p)), 1e-300)
            res = abs(delayed_C(z, p)) / s0
            if res < 1e-6:
                roots.append(z)
        if len(_dedupe(roots)) >= nstart + 5:
            break
    roots = _dedupe(roots)
    roots.sort(key=lambda z: -z.real)
    if verbose:
        for z in roots:
            print("  root growth=%10.3f  f=%8.3f Hz"
                  % (z.real, z.imag / TWOPI))
    return roots


def delayed_dominant(p, **kw):
    rs = delayed_roots(p, **kw)
    pos = [z for z in rs if z.imag > 0]
    return pos[0] if pos else None


def delayed_critical_gain(p, nscan=6000):
    """每个 Rossiter 分支的临界增益与频率。"""
    we = p["omega_e"]
    q = 1 if p.get("edge_deriv", False) else 0
    wr = np.linspace(0.20 * we, 1.60 * we, int(nscan))
    A = ((we ** 2 - wr ** 2 + 1j * wr * we / p["Q"])
         * (-p["sigma_s"] + 1j * (wr - p["omega_s"])))
    # A*exp(i w tau) = G*we^3*exp(i*phi_sum)  =>  arg(A)+w*tau-phi_sum=2*pi*n
    ph = (np.unwrap(np.angle(A)) + wr * p["tau"]
          - (p["phi_r"] + p["phi_e"] + q * np.pi / 2.0))
    k = np.floor(ph / TWOPI)
    idx = np.where(np.diff(k) != 0)[0]
    out = []
    for i in idx:
        m0, m1 = int(k[i]), int(k[i + 1])
        target = TWOPI * (m1 if m1 != m0 else m0)
        den = ph[i + 1] - ph[i]
        if abs(den) < 1e-15:
            continue
        frac = (target - ph[i]) / den
        if not (0.0 <= frac <= 1.0):
            continue
        w = wr[i] + frac * (wr[i + 1] - wr[i])
        A0 = ((we ** 2 - w ** 2 + 1j * w * we / p["Q"])
              * (-p["sigma_s"] + 1j * (w - p["omega_s"])))
        # 复特征方程用 G/2：G_crit = 2|A0|/(we^3*(w/we)^q)
        G = 2.0 * abs(A0) / (we ** 3 * (w / we) ** q)
        f = w / TWOPI
        Rd = f * p["tau"]
        nph = int(round(target / TWOPI))
        nR = int(round(Rd))
        out.append(dict(n=nR, nph=nph, f=float(f), G=float(G),
                        Rd=float(Rd),
                        alpha=float(wrap_pi(nR - Rd)),
                        gamma=float(nR / Rd - 1.0) if Rd > 0 else np.nan,
                        w=float(w)))
    out2 = []
    for d in out:
        if all(abs(d["f"] - e["f"]) > 1e-6 for e in out2):
            out2.append(d)
    out2.sort(key=lambda d: d["f"])
    return out2


def auto_gain(p, n=None, eps=0.05, prefer_f=None, mode="lowest"):
    """选分支并给略高于阈值的环路增益；返回 (G, branch)。

    mode="lowest"（默认）：选临界增益最低的分支，即最先失稳的模态；
    mode="closest"：选频率最接近 prefer_f（默认 f_e）的分支。
    指定 n 时只在该 Rossiter 模内选。
    """
    br = delayed_critical_gain(p)
    if not br:
        return p["G"], None
    f0 = float(prefer_f if prefer_f is not None else p["f_e"])
    cand = [d for d in br if d["n"] == int(n)] if n is not None else br
    if not cand:
        cand = br
    if mode == "closest":
        b = min(cand, key=lambda d: abs(d["f"] - f0))
    else:
        b = min(cand, key=lambda d: d["G"])
    return b["G"] * (1.0 + float(eps)), b


def delayed_phase_budget(p, lam):
    """在复根 lam 处拆相位并给 alpha/gamma。

    lam=growth+i*omega；相位预算用 omega 的实频传递函数：
      phi_extra = phi_c+phi_s+phi_r+phi_e+q*pi/2
      phi_extra - omega*tau = 2*pi*n
      alpha = wrap(-phi_extra/2/pi) = n - Rd (mod 1)
    """
    we = p["omega_e"]
    q = 1 if p.get("edge_deriv", False) else 0
    om = float(np.imag(lam))
    lam = complex(lam)
    Hc = 1.0 / (lam ** 2 + (we / p["Q"]) * lam + we ** 2)
    Hs = 1.0 / (lam - p["sigma_s"] - 1j * p["omega_s"])
    He = (lam / we) ** q
    phi_c = float(np.angle(Hc))
    phi_s = float(np.angle(Hs))
    phi_d = float(np.angle(He))
    phi_extra = phi_c + phi_s + p["phi_r"] + p["phi_e"] + phi_d
    alpha_ph = float(wrap_pi(-phi_extra / TWOPI))
    Rd = om * p["tau"] / TWOPI
    n = int(round(Rd))
    gamma = n / Rd - 1.0 if Rd > 0 else np.nan
    alpha_rd = n - Rd
    res = float(wrap_rad(phi_extra - om * p["tau"]))
    return dict(phi_c=phi_c, phi_s=phi_s, phi_r=p["phi_r"],
                phi_e=p["phi_e"], phi_d=phi_d,
                phi_prop=-om * p["tau"], phi_extra=phi_extra,
                alpha=alpha_ph, alpha_Rd=float(alpha_rd),
                Rd=float(Rd), n=n, gamma=float(gamma),
                residual=res, f=om / TWOPI)


def calibrate_beta(p, target_p, lam=None):
    """由目标压力幅值反推 Stuart-Landau 饱和系数 beta_s。

    线性模态增长 sigma_eff=Re(lam)；|a|_sat=sqrt(sigma_eff/beta_s)。
    腔体传递 |p/a| = |Hc|*rho*c*we^2*K_e*(omega/we)^q。
    """
    if lam is None:
        lam = delayed_dominant(p)
    if lam is None or lam.real <= 0:
        return p["beta_s"], np.nan
    om = float(lam.imag)
    we = p["omega_e"]
    q = 1 if p.get("edge_deriv", False) else 0
    Hc = 1.0 / (we ** 2 - om ** 2 + 1j * om * we / p["Q"])
    Tpa = abs(Hc) * p["rho"] * p["c"] * we ** 2 * p["K_e"]
    if q:
        Tpa *= om / we
    if Tpa <= 0 or target_p <= 0:
        return p["beta_s"], np.nan
    a_t = float(target_p) / Tpa
    beta = float(lam.real / max(a_t ** 2, 1e-30))
    return beta, a_t


def _hist_at(Y, i, delay, dt):
    if delay <= 0 or i <= 0:
        return Y[i]
    j = i - delay / dt
    if j <= 0:
        return Y[0]
    j0 = int(math.floor(j))
    if j0 >= i:
        return Y[i]
    fr = j - j0
    return (1.0 - fr) * Y[j0] + fr * Y[min(j0 + 1, i)]


def delayed_simulate(p, T=0.20, dt=2.0e-5, seed=0, noise_p=0.0,
                     noise_a=0.0, sigma_noise=0.0, tau_sigma=0.05,
                     p0=1.0e-3, a0=1.0e-3, target_p=None,
                     calibrate=True, ncal=2):
    """两端口模型时域积分（RK4 + 延迟 + 噪声）。"""
    p = dict(p)
    dt = float(dt)
    n = max(4, int(round(T / dt)))
    t = np.arange(n + 1) * dt
    rng = np.random.default_rng(seed)
    we, Q, ws = p["omega_e"], p["Q"], p["omega_s"]
    Ke, Kr = p["K_e"], p["K_r"]
    ph_r, ph_e = p["phi_r"], p["phi_e"]
    q = 1 if p.get("edge_deriv", False) else 0
    rho, c = p["rho"], p["c"]
    tau_e, tau_r = p["tau_e"], p["tau_r"]

    ar0, ai0 = float(a0), 0.0

    def run(beta_s):
        Y = np.zeros((n + 1, 4))
        DY = np.zeros((n + 1, 4))
        Y[0] = [p0, 0.0, ar0, ai0]
        chi = 0.0
        chis = np.zeros(n + 1)
        sq_p = math.sqrt(max(noise_p, 0.0))
        sq_a = math.sqrt(max(noise_a, 0.0))

        def rhs(i, yy, sig):
            pr, pd, ar, ai = yy
            ad = _hist_at(Y, i, tau_e, dt)
            if q == 0:
                sp = rho * c * we ** 2 * Ke * (
                    math.cos(ph_e) * ad[2] - math.sin(ph_e) * ad[3])
            else:
                dad = _hist_at(DY, i, tau_e, dt)
                sp = rho * c * we * Ke * (
                    math.cos(ph_e) * dad[2] - math.sin(ph_e) * dad[3])
            prd = _hist_at(Y, i, tau_r, dt)
            fr = Kr * we * prd[0] / (rho * c)
            frr, fri = fr * math.cos(ph_r), fr * math.sin(ph_r)
            amp2 = ar * ar + ai * ai
            return np.array([
                pd,
                -(we / Q) * pd - we ** 2 * pr + sp,
                sig * ar - ws * ai - beta_s * amp2 * ar + frr,
                sig * ai + ws * ar - beta_s * amp2 * ai + fri,
            ])

        for i in range(n):
            sig = p["sigma_s"] + chi
            k1 = rhs(i, Y[i], sig)
            k2 = rhs(i, Y[i] + 0.5 * dt * k1, sig)
            k3 = rhs(i, Y[i] + 0.5 * dt * k2, sig)
            k4 = rhs(i, Y[i] + dt * k3, sig)
            ynew = Y[i] + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
            if noise_p > 0:
                ynew[1] += sq_p * math.sqrt(dt) * rng.standard_normal()
            if noise_a > 0:
                ynew[2] += sq_a * math.sqrt(dt) * rng.standard_normal()
                ynew[3] += sq_a * math.sqrt(dt) * rng.standard_normal()
            if sigma_noise > 0:
                chi += (-chi / tau_sigma) * dt + math.sqrt(
                    2.0 * sigma_noise ** 2 / tau_sigma * dt) * \
                    rng.standard_normal()
                lim = 0.9 * abs(p["sigma_s"]) + 1.0
                chi = float(np.clip(chi, -lim, lim))
            Y[i + 1] = ynew
            chis[i + 1] = chi
            DY[i + 1] = rhs(i + 1, ynew, sig)
        return Y, chis

    beta0 = float(p["beta_s"])
    if calibrate and target_p and target_p > 0:
        lam0 = delayed_dominant(p, nscan=1500)
        beta0, a_t = calibrate_beta(p, target_p, lam0)
        if np.isfinite(a_t) and a_t > 0 and lam0 is not None:
            om = float(lam0.imag)
            q = 1 if p.get("edge_deriv", False) else 0
            den_c = we ** 2 - om ** 2 + 1j * om * we / Q
            if q == 0:
                ratio = den_c * np.exp(1j * om * tau_e) / (
                    rho * c * we ** 2 * Ke)
            else:
                ratio = den_c * np.exp(1j * om * tau_e) / (
                    rho * c * we * 1j * om * Ke)
            phi_a = float(np.angle(ratio))
            # 从接近极限环的初值出发，避免长瞬态
            p0 = float(target_p)
            ar0 = a_t * math.cos(phi_a)
            ai0 = a_t * math.sin(phi_a)
    Y, chis = run(beta0)
    if calibrate and target_p and target_p > 0:
        for _ in range(max(0, int(ncal))):
            seg = Y[n // 2:, 0]
            prms = rms(seg)
            if not np.isfinite(prms) or prms <= 0:
                break
            ratio = prms / float(target_p)
            if abs(ratio - 1.0) < 0.05:
                break
            # 阻尼更新，避免把 beta 推到极端
            fac = float(np.clip(ratio ** 2, 0.25, 4.0))
            beta0 *= fac
            Y, chis = run(beta0)

    pr = Y[:, 0]
    a = Y[:, 2] + 1j * Y[:, 3]
    env_p = np.abs(hilbert(pr - np.mean(pr)))
    return dict(t=t, p=pr, pd=Y[:, 1], a=a, env=env_p,
                env_a=np.abs(a), chi=chis, beta_s=beta0, dt=dt,
                p_rms=rms(pr), a_rms=rms(np.abs(a)))


def branch_map(p, U_values):
    """对每个 U 列出所有相位分支（不做求根，快）。

    返回扁平数组，每个元素是一条第 n 分支：
      U, f, G, n, Rd, alpha, gamma, f_e, f_a
    这比“跟踪单根”更适合画模式图；分支在 U 上会交叉/跳变，
    是模型的多模态竞争，不是数值错误。
    """
    U_values = np.asarray(U_values, dtype=float)
    out = {k: [] for k in ("U", "f", "G", "n", "Rd", "alpha", "gamma",
                           "f_e", "f_a")}
    for U in U_values:
        pp = dict(p)
        pp["U"] = float(U)
        pp["omega_s"] = TWOPI * pp["St_s"] * U / pp["W"]
        pp["tau_e"] = pp["L"] / (pp["kappa"] * U)
        pp["tau"] = pp["tau_e"] + pp["tau_r"]
        for b in delayed_critical_gain(pp):
            out["U"].append(float(U))
            out["f"].append(b["f"])
            out["G"].append(b["G"])
            out["n"].append(b["n"])
            out["Rd"].append(b["Rd"])
            out["alpha"].append(b["alpha"])
            out["gamma"].append(b["gamma"])
            out["f_e"].append(pp["f_e"])
            out["f_a"].append(1.0 / pp["tau"])
    return {k: np.asarray(v) for k, v in out.items()}


def delayed_sweep(p, U_values, n=0, eps=0.05, **kw):
    """扫 U，返回每个 U 的闭环主根/频率/增长率/alpha/gamma。

    用上一个 U 的根作初值做连续跟踪，失败时退回全局求根。
    """
    U_values = np.asarray(U_values, dtype=float)
    out = {k: [] for k in ("U", "f", "growth", "f_e", "f_a", "Rd", "n",
                           "gamma", "alpha", "G", "Gcrit")}
    prev = None
    for U in U_values:
        Gcrit = np.nan
        pp = dict(p)
        pp["U"] = float(U)
        pp["omega_s"] = TWOPI * pp["St_s"] * U / pp["W"]
        if pp.get("tau_e_auto", True):
            pp["tau_e"] = pp["L"] / (pp["kappa"] * U)
            pp["tau"] = pp["tau_e"] + pp["tau_r"]
        pref = (prev.imag / TWOPI) if prev is not None else pp["f_e"]
        G, br = auto_gain(pp, n=n, eps=eps, prefer_f=pref)
        if br is not None:
            pp["G"] = G
            pp["K_r"] = G / pp["K_e"] if pp["K_e"] else 0.0
            Gcrit = br["G"]
        # 从选定分支频率出发找根，避免跳到增长更快的别的模态
        f_t = br["f"] if br is not None else (
            prev.imag / TWOPI if prev is not None else pp["f_e"])
        z = None
        for g0 in (0.0, 0.02 * pp["omega_e"], -0.01 * pp["omega_e"]):
            sol = root(lambda q: [delayed_D(q[0] + 1j * q[1], pp).real,
                                  delayed_D(q[0] + 1j * q[1], pp).imag],
                       [g0, TWOPI * f_t], method="hybr", tol=1e-10)
            if sol.success:
                zz = sol.x[0] + 1j * sol.x[1]
                if (zz.imag > 0 and
                        abs(delayed_D(zz, pp)) < 1e-4 and
                        abs(zz.imag / TWOPI - f_t) < 0.15 * f_t):
                    z = zz
                    break
        if z is None:
            lo = max(0.25, 0.85 * f_t / pp["f_e"])
            hi = min(1.75, 1.15 * f_t / pp["f_e"])
            rs = delayed_roots(pp, fmin=lo, fmax=hi,
                               nscan=1000, nstart=1)
            rs = [q for q in rs if q.imag > 0]
            if rs:
                z = min(rs, key=lambda q: abs(q.imag / TWOPI - f_t))
        if z is None:
            continue
        prev = z
        pb = delayed_phase_budget(pp, z)
        out["U"].append(float(U))
        out["f"].append(pb["f"])
        out["growth"].append(float(z.real))
        out["f_e"].append(pp["f_e"])
        out["f_a"].append(1.0 / pp["tau"])
        out["Rd"].append(pb["Rd"])
        out["n"].append(pb["n"])
        out["gamma"].append(pb["gamma"])
        out["alpha"].append(pb["alpha"])
        out["G"].append(pp["G"])
        out["Gcrit"].append(Gcrit)
    return {k: np.asarray(v) for k, v in out.items()}


# ======================================================================
# 涡—边缘—腔体：最近距离 ≠ 辐射峰
# ======================================================================
def vortex_passage(t, tc, Uc=20.0, L=0.12, h=0.015,
                   width=1.5e-3, Gamma0=1.0, x0=None):
    """直涡轨迹经过下游角点；返回距离、环量、边缘力。

    t=tc 为最近距离时刻（x_v=L）。h 为横向偏置。
    width 是环量脉冲宽度（涡核/通过时间）。
    """
    t = np.asarray(t, dtype=float)
    x0 = (L - Uc * (tc - t[0])) if x0 is None else x0
    xv = x0 + Uc * (t - t[0])
    dist = np.sqrt((L - xv) ** 2 + h ** 2)
    Gamma = Gamma0 * np.exp(-((t - tc) / width) ** 2)
    F = Gamma
    return dict(t=t, x=xv, dist=dist, Gamma=Gamma, F=F, tc=float(tc))


def cavity_filter(t, S, f_e, Q):
    """二阶腔体振子对输入 S(t) 的响应（零初值，RK4）。"""
    t = np.asarray(t, dtype=float)
    u = np.asarray(S, dtype=float)
    n = t.size
    if n < 2:
        return np.zeros_like(t)
    we = TWOPI * f_e
    y = np.array([0.0, 0.0])
    out = np.zeros(n)

    def rhs(yy, uu):
        return np.array([yy[1], -we ** 2 * yy[0] - (we / Q) * yy[1] + uu])

    for i in range(n - 1):
        dt = t[i + 1] - t[i]
        u0, u1 = u[i], u[i + 1]
        k1 = rhs(y, u0)
        k2 = rhs(y + 0.5 * dt * k1, 0.5 * (u0 + u1))
        k3 = rhs(y + 0.5 * dt * k2, 0.5 * (u0 + u1))
        k4 = rhs(y + dt * k3, u1)
        y = y + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        out[i + 1] = y[0]
    return out


def vortex_radiation(t, tc, f_e=554.9, Q=30.0, Uc=20.0, L=0.12,
                     h=0.015, width=1.5e-3, edge_deriv=True,
                     Gamma0=1.0):
    """涡通过角点 → 边缘力 → 腔体滤波 → 辐射压力。

    edge_deriv=True：边缘力为偶极子/涡加速度，S=dF/dt（+90°）。
    返回 t_c（最近距离）、t_peak（|p_far| 峰）、相位差。
    """
    vp = vortex_passage(t, tc, Uc=Uc, L=L, h=h, width=width,
                        Gamma0=Gamma0)
    S = np.gradient(vp["F"], t) if edge_deriv else vp["F"]
    p_far = cavity_filter(t, S, f_e, Q)
    i_pk = int(np.argmax(np.abs(p_far)))
    return dict(t=t, dist=vp["dist"], F=vp["F"], S=S, p_far=p_far,
                tc=float(tc), t_peak=float(t[i_pk]),
                delay=float(t[i_pk] - tc), phase=float(
                    wrap_rad(TWOPI * f_e * (t[i_pk] - tc))))


# ======================================================================
# 参数提取 / Q
# ======================================================================
def estimate_Q(f, Spp, f0=None, frac=0.5):
    """由频谱半功率带宽估 Q。"""
    f = np.asarray(f, dtype=float)
    S = np.asarray(Spp, dtype=float)
    if f.size < 4:
        return np.nan, np.nan
    i0 = int(np.argmax(S)) if f0 is None else int(np.argmin(abs(f - f0)))
    f0 = float(f[i0])
    half = S[i0] * frac
    # 左右交点
    il = i0
    while il > 0 and S[il] > half:
        il -= 1
    ir = i0
    while ir < f.size - 1 and S[ir] > half:
        ir += 1
    if il == 0 or ir == f.size - 1:
        return f0, np.nan
    # 线性插值
    fl = f[il] + (f[il + 1] - f[il]) * (half - S[il]) / (S[il + 1] - S[il])
    fr = f[ir - 1] + (f[ir] - f[ir - 1]) * (half - S[ir - 1]) / (
        S[ir] - S[ir - 1])
    df = fr - fl
    return f0, (f0 / df if df > 0 else np.nan)


def estimate_Q_decay(t, p, f0):
    """由衰减包络估 Q：A~exp(-alpha t)，Q=pi*f0/alpha。"""
    t = np.asarray(t, dtype=float)
    p = np.asarray(p, dtype=float)
    env = np.abs(hilbert(p - np.mean(p)))
    n = env.size
    lo, hi = n // 10, n // 2
    if hi <= lo + 10:
        return np.nan
    y = np.log(np.maximum(env[lo:hi], 1e-30))
    k = np.polyfit(t[lo:hi], y, 1)[0]
    alpha = -k
    return float(np.pi * f0 / alpha) if alpha > 0 else np.nan


def load_alpha_npz(path):
    """读 Alpha 模块导出的 NPZ，返回 dict（标量尽量转 float）。"""
    z = np.load(path, allow_pickle=True)
    out = {}
    for k in z.files:
        v = z[k]
        if getattr(v, "size", 1) == 1:
            try:
                out[k] = float(np.asarray(v).ravel()[0])
            except Exception:
                out[k] = v
        else:
            out[k] = v
    return out


def extract_from_alpha(data, f_e=None, Q=None, W=0.030, mode=1,
                       L=None, U=None, c=None, kappa=None):
    """从 Alpha 结果提取模型参数（f_a、R_d、n、gamma、alpha）。"""
    f0 = float(data.get("f0", np.nan))
    U = float(U if U is not None else data.get("Uinf", np.nan))
    L = float(L if L is not None else data.get("L", np.nan))
    c = float(c if c is not None else data.get("c", 343.0))
    kappa = float(kappa if kappa is not None else data.get("kappa", np.nan))
    if not np.isfinite(f_e):
        f_e = f0
    tau_c = L / (kappa * U) if (kappa > 0 and U > 0) else np.nan
    tau_a = L / c
    tau = tau_c + tau_a
    f_a = 1.0 / tau if tau > 0 else np.nan
    Rd = f0 / f_a if f_a > 0 else np.nan
    n = int(round(Rd)) if np.isfinite(Rd) else 0
    gamma = n / Rd - 1.0 if Rd > 0 else np.nan
    alpha = n - Rd
    return dict(f0=f0, f_e=float(f_e), Q=float(Q) if Q else np.nan,
                U=U, L=L, c=c, kappa=kappa, W=W, mode=mode,
                tau_c=tau_c, tau_a=tau_a, tau=tau, f_a=f_a,
                Rd=Rd, n=n, gamma=gamma, alpha=alpha,
                alpha_edge=float(data.get("alpha_edge", np.nan)),
                alpha_eff=float(data.get("alpha_eff", np.nan)),
                phi_rec=float(data.get("phi_rec", np.nan)),
                phi_form=float(data.get("phi_form", np.nan)),
                phi_dist=float(data.get("phi_dist", np.nan)))


# ======================================================================
# 自检
# ======================================================================
def selftest(verbose=True):
    ok = True

    def chk(name, cond, msg=""):
        nonlocal ok
        ok = ok and bool(cond)
        if verbose:
            print("[%s] %s %s" % ("PASS" if cond else "FAIL", name, msg))

    # 1. 文献复现：L=250mm, U=74m/s → f≈987.6 Hz, growth≈27.8 rad/s
    pp = paper_params(74.0, 0.250, W=0.030, c=345.0, mode=3, alpha=40.0)
    g, f, _ = paper_growth(pp)
    fhz = f / TWOPI
    chk("paper eigenvalue", abs(fhz - 987.6) < 3.0 and abs(g - 27.8) < 3.0,
        "f=%.1f Hz growth=%.1f" % (fhz, g))
    lc = paper_limit_cycle(pp)
    chk("paper limit cycle", lc is not None and 100 < lc["B"] < 220,
        "" if lc is None else "B=%.1f Pa f=%.1f Hz"
        % (lc["B"], lc["f"] / TWOPI))

    # 2. 无耦合腔体根
    pd = delayed_params(f_e=500.0, Q=40.0, U=30.0, G=0.0)
    zs = delayed_roots(pd)
    we = pd["omega_e"]
    fc = math.sqrt(max(we ** 2 - (we / (2 * 40.0)) ** 2, 0.0)) / TWOPI
    chk("cavity root", abs(zs[0].imag / TWOPI - fc) < 1e-6
        and abs(zs[0].real + we / 80.0) < 1e-6,
        "f=%.3f Hz growth=%.3f" % (zs[0].imag / TWOPI, zs[0].real))

    # 3. 临界增益分支与 alpha 自洽
    p2 = delayed_params(f_e=554.9, Q=30.0, U=36.0, kappa=0.60,
                        L=0.12, St_s=0.40, W=0.030, sigma_s=-50.0)
    br = delayed_critical_gain(p2)
    chk("critical branches", len(br) > 2, "n=%d" % len(br))
    if br:
        b = min(br, key=lambda d: abs(d["f"] - p2["f_e"]))
        chk("branch alpha", abs(b["alpha"] - b["gamma"] * b["Rd"]) < 1e-9,
            "f=%.2f G=%.3e alpha=%.3f" % (b["f"], b["G"], b["alpha"]))

    # 4. 闭环根满足 D≈0
    G, b = auto_gain(p2, eps=0.05)
    p2["G"] = G
    p2["K_r"] = G / p2["K_e"]
    z = delayed_dominant(p2, nscan=1200)
    chk("closed-loop root", z is not None and
        (z.imag > 0) and abs(delayed_D(z, p2)) < 1e-3,
        "" if z is None else "f=%.2f growth=%.2f" % (
            z.imag / TWOPI, z.real))

    # 5. 相位预算 alpha 与 R_d 自洽（mod 1）
    if z is not None:
        pb = delayed_phase_budget(p2, z)
        chk("phase budget", abs(wrap_pi(pb["alpha"] - pb["alpha_Rd"])) < 1e-6,
            "alpha=%.4f alpha_Rd=%.4f" % (pb["alpha"], pb["alpha_Rd"]))

    # 6. 时域极限环：目标幅值标定
    p3 = delayed_params(f_e=554.9, Q=150.0, U=36.0, kappa=0.60,
                        L=0.12, St_s=0.40, W=0.030, sigma_s=-50.0,
                        beta_s=1e-2)
    G3, _ = auto_gain(p3, eps=0.10)
    p3["G"] = G3
    p3["K_r"] = G3 / p3["K_e"]
    sim = delayed_simulate(p3, T=0.15, dt=2e-5, target_p=120.0,
                           calibrate=True, ncal=3)
    chk("time limit cycle", abs(sim["p_rms"] - 120.0) / 120.0 < 0.15,
        "p_rms=%.1f Pa beta=%.3e" % (sim["p_rms"], sim["beta_s"]))

    # 7. 涡—边缘：辐射峰晚于最近距离
    t = np.linspace(0.0, 0.02, 2001)
    vr = vortex_radiation(t, tc=0.006, f_e=554.9, Q=30.0, Uc=20.0,
                          L=0.12, h=0.015, width=1.5e-3,
                          edge_deriv=True)
    chk("radiation delay", vr["t_peak"] > vr["tc"] + 1e-4,
        "t_c=%.4f t_peak=%.4f delay=%.4f" % (
            vr["tc"], vr["t_peak"], vr["delay"]))

    # 8. Q 估计
    tt = np.arange(0, 0.1, 1e-5)
    xx = np.exp(-80 * tt) * np.cos(TWOPI * 500 * tt)
    Qd = estimate_Q_decay(tt, xx, 500.0)
    chk("Q decay", abs(Qd - math.pi * 500 / 80) < 1.0,
        "Q=%.2f" % Qd)

    if verbose:
        print("\nSELFTEST", "PASS" if ok else "FAIL")
    return bool(ok)


if __name__ == "__main__":
    import sys
    if "--selftest" in sys.argv:
        raise SystemExit(0 if selftest() else 1)
    print(__doc__)
