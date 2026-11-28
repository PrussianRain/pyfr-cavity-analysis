# -*- coding: utf-8 -*-
"""Claire Bourquard et al. (JFM 2021, 909 A19) 图复现。

论文：Whistling of deep cavities subject to turbulent grazing flow:
      intermittently unstable aeroacoustic feedback

注意：论文里的 L 是侧支腔的深度方向（3/4 波），对应我们的 D；
我们的流向长度 L 不是扫描量。本模块的 Fig. 7/11 保留论文的
(L,U) 坐标，只为核对论文本身；我们的 (D,U) 对应图见
depth_maps.py。

本模块只复现“可以用论文模型/参数算出来”的图：
  Fig. 6  开口比阻抗 Z(f)、腔体比导纳 A(f)
  Fig. 7  (L,U) 本征值地图、根轨迹、模型谱
  Fig. 9  模型参数的无量纲标度律
  Fig. 10 描述函数：λm(|p|)、极限环 p(t)/包络 PDF
  Fig. 11 慢流方程定常解：A(L,U)、B(L,U)、φ(L,U)
  Fig. 15 随机 van der Pol 的间歇性相图（振幅朗之万方程）
Fig. 2/4/8/12/13/14/16 需要实验 PIV/PDF 或二维 Fokker-Planck
数值解，见 CLAIRE_图学习笔记.md 的说明。

运行：
  python claire_figs.py            # 全部
  python claire_figs.py --only 6 7 11
  python claire_figs.py --selftest
"""
import argparse
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams.update({
    "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
    "axes.unicode_minus": False,
})
import matplotlib.pyplot as plt
from scipy.optimize import root

import model_core as mc

C = 345.0          # 声速 m/s
W = 0.030          # 开口宽度 m
RHO = 1.2          # 密度 kg/m3
ALPHA = 40.0       # 腔体声阻尼 rad/s
MODE = 3           # 3/4 波
TWOPI = 2.0 * np.pi

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "claire_out")


def paper(U, L, **kw):
    """论文参数（默认 L 单位 m）。"""
    return mc.paper_params(U, L, W=W, c=C, rho=RHO, mode=MODE,
                           alpha=ALPHA, **kw)


def _sweep_U():
    return np.arange(50.0, 75.01, 0.5)


def _sweep_L():
    return np.arange(150.0, 300.01, 2.0) * 1e-3


# ======================================================================
# Fig. 6  比阻抗 / 比导纳
# ======================================================================
def fig06(path=None):
    U_list = [56.5, 60.0, 63.5, 67.1, 70.6, 74.1]
    L_list = [0.250, 0.255, 0.260, 0.265]
    f = np.linspace(600.0, 1300.0, 701)
    s = 2j * np.pi * f

    fig, ax = plt.subplots(2, 2, figsize=(11.0, 7.6))
    cols = plt.cm.viridis(np.linspace(0.05, 0.92, len(U_list)))

    for U, col in zip(U_list, cols):
        p = paper(U, 0.250)
        co = mc.paper_coeffs(p, 0.0)
        Z = p["n"] * (s ** 2 + 2 * co["m"] * s + co["omega_l"] ** 2) / (
            s ** 2 + 2 * co["d"] * s + co["omega_r"] ** 2)
        ax[0, 0].plot(f, Z.real, color=col, lw=1.5,
                      label=r"$U=%.1f$" % U)
        ax[0, 1].plot(f, Z.imag, color=col, lw=1.5)
        ax[0, 0].plot(f[::18], Z.real[::18], "o", ms=2.4, color=col)

    # 无流参考：Re(Z)=W/(2H)=0.242；Im(Z)=omega*delta/c, delta=12 mm
    H = 0.062
    ax[0, 0].axhline(W / (2 * H), color="0.35", ls="--", lw=1.0,
                     label=r"no flow: $W/2H$")
    ax[0, 1].plot(f, TWOPI * f * 0.012 / C, color="0.35", ls="--",
                  lw=1.0, label=r"no flow: $\omega\delta/c$")

    ax[0, 0].set_ylabel(r"$\mathrm{Re}(\mathcal{Z})$")
    ax[0, 0].set_title("(a) 开口比阻抗实部", color="0.15")
    ax[0, 1].set_ylabel(r"$\mathrm{Im}(\mathcal{Z})$")
    ax[0, 1].set_title("(b) 开口比阻抗虚部", color="0.15")
    ax[0, 0].legend(fontsize=7, ncol=2, loc="upper left")

    for L, col in zip(L_list, plt.cm.YlOrBr(np.linspace(0.35, 0.95, 4))):
        p = paper(0.0, L)
        gam = 2.0 * C / L
        wa = 3.0 * np.pi * C / (2.0 * L)
        A = -gam * s / (s ** 2 + 2.0 * ALPHA * s + wa ** 2)
        ax[1, 0].plot(f, np.abs(A), color=col, lw=1.5,
                      label=r"$L=%.0f$ mm" % (L * 1e3))
        ax[1, 1].plot(f, np.angle(A, deg=True), color=col, lw=1.5)
        ax[1, 0].plot(f[::18], np.abs(A)[::18], "o", ms=2.4, color=col)

    ax[1, 0].set_ylabel(r"$|\mathcal{A}|$")
    ax[1, 0].set_xlabel("f (Hz)")
    ax[1, 0].set_title("(c) 腔体比导纳模", color="0.15")
    ax[1, 0].legend(fontsize=7)
    ax[1, 1].set_ylabel(r"$\angle\mathcal{A}$ (deg)")
    ax[1, 1].set_xlabel("f (Hz)")
    ax[1, 1].set_title("(d) 腔体比导纳相位", color="0.15")
    for a in ax.ravel():
        a.grid(alpha=0.28)
    fig.suptitle("Fig. 6 复现：开口阻抗（上）与腔体导纳（下）")
    fig.tight_layout()
    return _save(fig, "fig06_impedance.png", path)


# ======================================================================
# Fig. 7  本征值地图 / 根轨迹 / 模型谱
# ======================================================================
def _lam_m(p):
    """最不稳定本征值（取 Im>=0 中 Re 最大者）。"""
    ev, _ = mc.paper_eigs(p)
    pos = ev[ev.imag >= 0]
    if pos.size == 0:
        pos = ev
    return pos[np.argmax(pos.real)]


def _spectrum_db(p, f):
    """状态空间模型对 u 方程白噪声激励的 p 响应谱。"""
    A, _ = mc.paper_matrix(p, 0.0)
    Bv = np.array([0.0, 1.0, 0.0, 0.0])
    Cv = np.array([0.0, 0.0, 1.0, 0.0])
    S = np.empty(f.size, complex)
    I = np.eye(4)
    for i, fi in enumerate(f):
        S[i] = Cv @ np.linalg.solve(1j * TWOPI * fi * I - A, Bv)
    return 20.0 * np.log10(np.maximum(np.abs(S), 1e-30))


def fig07(path=None):
    Us = _sweep_U()
    Ls = _sweep_L()
    G = np.full((Ls.size, Us.size), np.nan)
    F = np.full((Ls.size, Us.size), np.nan)
    for j, U in enumerate(Us):
        for i, L in enumerate(Ls):
            z = _lam_m(paper(U, L))
            G[i, j] = z.real
            F[i, j] = z.imag / TWOPI

    fig = plt.figure(figsize=(13.8, 7.8))
    gs = fig.add_gridspec(2, 3, hspace=0.34, wspace=0.44)

    axa = fig.add_subplot(gs[0, 0])
    vmax = np.nanpercentile(np.abs(G), 99)
    im = axa.contourf(Us, Ls * 1e3, G, levels=np.linspace(-vmax, vmax, 25),
                      cmap="RdBu_r")
    axa.contour(Us, Ls * 1e3, G, levels=[0.0], colors="r", linewidths=1.4)
    # omega_a = omega_r 白线：U = 3 c W/(4 Str L)
    Uw = 3.0 * C * W / (4.0 * mc.PAPER_DEFAULTS["Str"] * Ls)
    axa.plot(Uw, Ls * 1e3, "w-", lw=1.3)
    fig.colorbar(im, ax=axa, label=r"$\mathrm{Re}\,\lambda_m$ (rad/s)")
    axa.set_xlim(Us[0], Us[-1])
    axa.set_ylim(Ls[0] * 1e3, Ls[-1] * 1e3)
    axa.set_xlabel("U (m/s)")
    axa.set_ylabel("L (mm)")
    axa.set_title("(a) 增长率地图（红线 Re λ=0，白线 ωa=ωr）")

    axc = fig.add_subplot(gs[0, 1])
    vmax = np.nanpercentile(np.abs(F), 99)
    im = axc.contourf(Us, Ls * 1e3, F, levels=np.linspace(700, 1200, 25),
                      cmap="inferno")
    axc.contour(Us, Ls * 1e3, G, levels=[0.0], colors="w",
                linewidths=1.2)
    fig.colorbar(im, ax=axc, label=r"$\mathrm{Im}\,\lambda_m/2\pi$ (Hz)")
    axc.set_xlim(Us[0], Us[-1])
    axc.set_ylim(Ls[0] * 1e3, Ls[-1] * 1e3)
    axc.set_xlabel("U (m/s)")
    axc.set_ylabel("L (mm)")
    axc.set_title("(c) 频率地图")

    # (b)(d) L=250 mm 的全部本征值 vs U
    Uc = np.arange(50.0, 75.01, 0.5)
    EV = np.array([np.sort_complex(mc.paper_eigs(paper(U, 0.25))[0])
                   for U in Uc])
    axb = fig.add_subplot(gs[1, 0])
    axd = fig.add_subplot(gs[1, 1])
    for k in range(EV.shape[1]):
        axb.plot(Uc, EV[:, k].real, "-", lw=1.1, color="0.25")
        axd.plot(Uc, EV[:, k].imag / TWOPI, "-", lw=1.1, color="0.25")
    axb.axhline(0.0, color="r", ls="--", lw=1.1)
    axb.set_xlabel("U (m/s)")
    axb.set_ylabel(r"$\mathrm{Re}\,\lambda$ (rad/s)")
    axb.set_title("(b) L=250 mm 根轨迹实部")
    axb.set_ylim(-1800, 200)

    p250 = paper(74.0, 0.25)
    co = mc.paper_coeffs(p250, 0.0)
    axd.axhline(p250["omega_a"] / TWOPI, color="k", ls="--", lw=1.0,
                label=r"$\omega_a/2\pi$")
    axd.plot(Uc, p250["Str"] * Uc / W, "k--", lw=1.0,
             label=r"$\omega_r/2\pi$")
    axd.set_xlabel("U (m/s)")
    axd.set_ylabel(r"$\mathrm{Im}\,\lambda/2\pi$ (Hz)")
    axd.set_title("(d) L=250 mm 根轨迹频率")
    axd.legend(fontsize=7, loc="lower right")

    # (e) 复平面
    axe = fig.add_subplot(gs[0, 2])
    for U in [56.5, 60.0, 63.5, 67.1, 70.6, 74.1]:
        z = _lam_m(paper(U, 0.25))
        axe.plot(z.real, z.imag / TWOPI, "o", ms=6)
        axe.annotate("%.0f" % U, (z.real, z.imag / TWOPI),
                     textcoords="offset points", xytext=(4, 4),
                     fontsize=7)
    axe.axvline(0.0, color="r", ls="--", lw=1.0)
    axe.set_xlabel(r"$\mathrm{Re}\,\lambda_m$ (rad/s)")
    axe.set_ylabel(r"$\mathrm{Im}\,\lambda_m/2\pi$ (Hz)")
    axe.set_title("(e) 最不稳定本征值")
    axe.grid(alpha=0.3)

    # (f) 模型谱
    axf = fig.add_subplot(gs[1, 2])
    ff = np.linspace(800.0, 1100.0, 601)
    for U, col in zip([56.5, 60.0, 63.5, 67.1, 70.6, 74.1],
                      plt.cm.viridis(np.linspace(0.05, 0.92, 6))):
        sp = _spectrum_db(paper(U, 0.25), ff)
        axf.plot(ff, sp - np.median(sp) + 80, lw=1.3, color=col,
                 label="%.0f" % U)
    axf.set_xlabel("f (Hz)")
    axf.set_ylabel(r"$S_{pp}$ (dB, arbitrary)")
    axf.set_title("(f) 模型压力谱")
    axf.set_ylim(60, 140)
    axf.legend(fontsize=6, ncol=2, title="U (m/s)")
    axf.grid(alpha=0.3)

    fig.suptitle("Fig. 7 复现：双振子线性稳定性（L–U 地图）")
    return _save(fig, "fig07_eigenmaps.png", path)


# ======================================================================
# Fig. 9  无量纲标度律
# ======================================================================
def fig09(path=None):
    amp = np.linspace(0.0, 800.0, 401)
    fig, ax = plt.subplots(1, 5, figsize=(14.0, 3.6))
    data = [
        (mc.PAPER_DEFAULTS["Stl"] * np.ones_like(amp), r"$St_l$",
         "0.375"),
        (mc.PAPER_DEFAULTS["Str"] * np.ones_like(amp), r"$St_r$",
         "0.461"),
        (mc.PAPER_DEFAULTS["d1"] + mc.PAPER_DEFAULTS["d2"] * amp,
         r"$dW/U$", "0.273 + 8.03e-4 |p|"),
        (mc.PAPER_DEFAULTS["m1"] + mc.PAPER_DEFAULTS["m3"] * amp ** 2,
         r"$mWM^3/c$", "2.75e-4 + 3.90e-10 p²"),
        (np.full_like(amp, mc.PAPER_DEFAULTS["n0"]), r"$n_0=n/M^2$",
         "11.8"),
    ]
    # 论文横轴是参数值，纵轴是激励幅值
    for k, (x, lab, txt) in enumerate(data):
        ax[k].plot(x, amp, "-", lw=1.8, color="0.15")
        ax[k].plot(x[::16], amp[::16], "o", ms=3.0,
                   color=plt.cm.viridis(0.55))
        ax[k].set_xlabel(lab)
        ax[k].set_title("(%s) %s" % ("abcde"[k], lab), fontsize=10)
        ax[k].text(0.05, 0.92, txt, transform=ax[k].transAxes,
                   fontsize=7, va="top")
        ax[k].grid(alpha=0.3)
    ax[0].set_ylabel(r"激励幅值 $|p|$ (Pa)")
    fig.suptitle("Fig. 9 复现：模型参数随声幅的标度律")
    fig.tight_layout()
    return _save(fig, "fig09_scaling.png", path)


# ======================================================================
# Fig. 10  描述函数
# ======================================================================
def fig10(path=None):
    U, L = 74.0, 0.250
    p = paper(U, L)
    amps = np.linspace(0.0, 800.0, 321)
    gs, fs = zip(*[mc.paper_growth(p, amp=a)[:2] for a in amps])
    gs = np.asarray(gs)
    fs = np.asarray(fs) / TWOPI
    lc = mc.paper_limit_cycle(p)

    fig, ax = plt.subplots(2, 2, figsize=(11.0, 7.2))
    ax[0, 0].plot(amps, gs, lw=1.8, color="0.2")
    ax[0, 0].axhline(0.0, color="r", ls="--", lw=1.0)
    if lc:
        ax[0, 0].axvline(lc["B"], color="0.5", ls=":", lw=1.0)
        ax[0, 0].annotate("B*=%.0f Pa" % lc["B"], (lc["B"], 0.0),
                          textcoords="offset points", xytext=(6, 12),
                          fontsize=8)
    ax[0, 0].set_xlabel(r"$|p|$ (Pa)")
    ax[0, 0].set_ylabel(r"$\mathrm{Re}\,\lambda_m$ (rad/s)")
    ax[0, 0].set_title("(a) 增长率随幅值下降")

    ax[0, 1].plot(amps, fs, lw=1.8, color="0.2")
    ax[0, 1].set_xlabel(r"$|p|$ (Pa)")
    ax[0, 1].set_ylabel(r"$\mathrm{Im}\,\lambda_m/2\pi$ (Hz)")
    ax[0, 1].set_title("(b) 极限环频率几乎不变")

    sim = mc.paper_simulate(p, T=0.40, dt=5e-6, amp0=0.5, seed=1)
    t, pr, env = sim["t"], sim["p"], sim["env"]
    ax[1, 0].plot(t, pr, lw=0.7, color="0.25")
    ax[1, 0].plot(t, env, lw=1.4, color="C3")
    ax[1, 0].plot(t, -env, lw=1.4, color="C3")
    ax[1, 0].set_xlabel("t (s)")
    ax[1, 0].set_ylabel("p (Pa)")
    ax[1, 0].set_title("(c) 时域：p(t) 与包络 B(t)")
    ax[1, 0].text(0.03, 0.9,
                  "时域饱和值 ≈ %.0f Pa\n（高于描述函数 %.0f Pa）"
                  % (np.nanmax(env), lc["B"] if lc else np.nan),
                  transform=ax[1, 0].transAxes, fontsize=8, va="top")
    ax[1, 0].grid(alpha=0.3)

    ax[1, 1].hist(env, bins=40, density=True, color="C0", alpha=0.65)
    ax[1, 1].set_xlabel("B (Pa)")
    ax[1, 1].set_ylabel(r"$\mathcal{P}(B)$")
    ax[1, 1].set_title("(d) 包络概率密度（模型）")
    ax[1, 1].grid(alpha=0.3)

    fig.suptitle("Fig. 10 复现：描述函数与极限环（U=74 m/s, L=250 mm）")
    fig.tight_layout()
    return _save(fig, "fig10_describing.png", path)


# ======================================================================
# Fig. 11  慢流方程定常解
# ======================================================================
def _sf_coeffs(p):
    co = mc.paper_coeffs(p, 0.0)
    g = p["gamma"]
    b1 = co["U"] / p["W"] * p["d1"] + g * co["M"] ** 2 / 2.0 * p["n0"]
    # 压力用 rho*c 归一化后，非线性阻尼系数乘以 rho*c
    b2 = co["U"] / p["W"] * p["d2"] * p["rho"] * p["c"]
    mu1 = 2.0 * p["n0"] * co["M"] ** 2 * (
        p["c"] / (p["W"] * co["M"] ** 3) * p["m1"] - p["alpha"])
    mu3 = (p["rho"] * p["c"]) ** 2 * (
        2.0 * p["c"] / (p["W"] * co["M"])) * p["n0"] * p["m3"]
    sig = co["sigma"]
    D = (p["omega_a"] ** 2 - co["omega_r"] ** 2) / (2.0 * p["omega_a"])
    return dict(b1=b1, b2=b2, mu1=mu1, mu3=mu3, sig=sig,
                S=sig / (2.0 * p["omega_a"]), D=D,
                g=g, alpha=p["alpha"], wa=p["omega_a"], wr=co["omega_r"],
                rho=p["rho"], c=p["c"], M=co["M"])


def _sf_res(z, cf):
    A = np.exp(z[0])
    b = np.exp(z[1])
    ph = z[2]
    Cc, Ss = np.cos(ph), np.sin(ph)
    M = cf["mu1"] / 2.0 + cf["mu3"] * A * A / 8.0
    dA = -cf["alpha"] * A - cf["g"] / 2.0 * b * Cc
    db = (-cf["b1"] * b - cf["b2"] * 4.0 / (3.0 * np.pi) * b * b
          + M * A * Cc + cf["S"] * A * Ss)
    dph = (-cf["D"] - (cf["g"] / 2.0 * (b / A) - M * (A / b)) * Ss
           + cf["S"] * (A / b) * Cc)
    return np.array([dA, db, dph])


def _fp_from_guess(p, guess):
    cf = _sf_coeffs(p)
    guess = np.asarray(guess, float)
    x0 = np.array([np.log(guess[0]), np.log(guess[1]), guess[2]])
    sol = root(_sf_res, x0, args=(cf,), method="hybr", tol=1e-11)
    if not sol.success:
        return None
    if np.max(np.abs(_sf_res(sol.x, cf))) > 1e-6:
        return None
    A, b, ph = np.exp(sol.x[0]), np.exp(sol.x[1]), sol.x[2]
    if not (0.01 < A < 100.0 and 1e-3 < b < 10.0):
        return None
    return dict(A=float(A), B=float(b * cf["rho"] * cf["c"]),
                phi=float(np.angle(np.exp(1j * ph))), b=float(b))


def solve_slowflow(p, guess=None):
    guesses = []
    if guess is not None:
        guesses.append(guess)
    guesses += [(2.9, 0.56, -1.72), (1.2, 0.25, -1.70),
                (4.0, 0.8, -1.6), (0.5, 0.1, -2.0),
                (2.0, 0.4, 1.7), (6.0, 1.0, -1.5)]
    for g in guesses:
        r = _fp_from_guess(p, g)
        if r is not None:
            return r
    return None


def fig11(path=None):
    Us = np.arange(60.0, 75.01, 1.0)
    Ls = np.arange(150.0, 300.01, 5.0) * 1e-3
    A = np.full((Ls.size, Us.size), np.nan)
    B = np.full((Ls.size, Us.size), np.nan)
    P = np.full((Ls.size, Us.size), np.nan)
    for j, U in enumerate(Us):
        guess = None
        order = np.argsort(np.abs(Ls - 0.25))
        for i in order:
            p = paper(U, Ls[i])
            g0, _, _ = mc.paper_growth(p)
            if g0 <= 0.0:
                guess = None
                continue
            r = solve_slowflow(p, guess)
            if r is not None:
                A[i, j], B[i, j], P[i, j] = r["A"], r["B"], r["phi"]
                guess = (r["A"], r["b"], r["phi"])

    fig = plt.figure(figsize=(13.4, 8.2))
    gs = fig.add_gridspec(2, 3, hspace=0.34, wspace=0.30)

    axa = fig.add_subplot(gs[0, 0])
    for U, col in zip([67.0, 70.0, 74.0], ["C0", "C1", "C2"]):
        j = int(np.argmin(np.abs(Us - U)))
        axa.plot(Ls * 1e3, A[:, j], "-o", ms=2.5, lw=1.5, color=col,
                 label="U=%.0f" % U)
    axa.set_xlabel("L (mm)")
    axa.set_ylabel("A (m/s)")
    axa.set_title("(a) 声速振幅 A(L)")
    axa.legend(fontsize=8)
    axa.grid(alpha=0.3)

    axb = fig.add_subplot(gs[0, 1])
    im = axb.pcolormesh(Us, Ls * 1e3, B, shading="auto", cmap="viridis")
    fig.colorbar(im, ax=axb, label="B (Pa)")
    axb.set_xlabel("U (m/s)")
    axb.set_ylabel("L (mm)")
    axb.set_title("(b) 压力振幅 B(L,U)")

    axc = fig.add_subplot(gs[0, 2])
    for U, col in zip([67.0, 70.0, 74.0], ["C0", "C1", "C2"]):
        j = int(np.argmin(np.abs(Us - U)))
        axc.plot(Ls * 1e3, B[:, j], "-o", ms=2.5, lw=1.5, color=col,
                 label="U=%.0f" % U)
    axc.set_xlabel("L (mm)")
    axc.set_ylabel("B (Pa)")
    axc.set_title("(c) 压力振幅 B(L)")
    axc.grid(alpha=0.3)

    axd = fig.add_subplot(gs[1, 0])
    im = axd.pcolormesh(Us, Ls * 1e3, P, shading="auto", cmap="twilight")
    fig.colorbar(im, ax=axd, label=r"$\phi$ (rad)")
    axd.set_xlabel("U (m/s)")
    axd.set_ylabel("L (mm)")
    axd.set_title(r"(d) 相位差 $\phi=\phi_A-\phi_B$")

    axe = fig.add_subplot(gs[1, 1])
    for U, col in zip([67.0, 70.0, 74.0], ["C0", "C1", "C2"]):
        j = int(np.argmin(np.abs(Us - U)))
        axe.plot(Ls * 1e3, P[:, j], "-o", ms=2.5, lw=1.5, color=col,
                 label="U=%.0f" % U)
    axe.axhline(-np.pi / 2, color="k", ls="--", lw=1.0,
                label=r"$-\pi/2$")
    axe.set_xlabel("L (mm)")
    axe.set_ylabel(r"$\phi$ (rad)")
    axe.set_title(r"(e) 相位差 $\phi(L)$")
    axe.legend(fontsize=8)
    axe.grid(alpha=0.3)

    axf = fig.add_subplot(gs[1, 2])
    ok = np.isfinite(B)
    axf.scatter(B[ok], P[ok], s=7, c="C0", alpha=0.6)
    axf.set_xlabel("B (Pa)")
    axf.set_ylabel(r"$\phi$ (rad)")
    axf.set_title("(f) 极限环相位几乎恒定")
    axf.grid(alpha=0.3)

    fig.suptitle("Fig. 11 复现：慢流方程定常极限环（超临界 Hopf）")
    return _save(fig, "fig11_limitmap.png", path)


# ======================================================================
# Fig. 15  随机 van der Pol：间歇性相图
# ======================================================================
def _vdp_amp_pdf(nu, sigma_nu, tau, gamma_xi=1.0e12,
                 omega0=TWOPI * 1050.0, kappa=0.01,
                 T=60.0, dt=1.0e-3, seed=0):
    """振幅朗之万方程（5.8）：

        dA = [(nu+chi)A - kappa/8 A^3 + Gamma/(4 w0^2 A)] dt
             + sqrt(Gamma/(2 w0^2)) dW
        dchi = -chi/tau dt + sqrt(2 sigma_nu^2/tau) dW
    """
    rng = np.random.default_rng(seed)
    n = int(T / dt)
    A = np.empty(n)
    eta = np.empty(n)
    a = np.sqrt(8.0 * max(nu, 0.5) / kappa)
    chi = 0.0
    sqA = np.sqrt(gamma_xi / (2.0 * omega0 ** 2))
    sqC = np.sqrt(2.0 * sigma_nu ** 2 / tau)
    drift = gamma_xi / (4.0 * omega0 ** 2)
    for i in range(n):
        a = max(a, 1.0)
        a += ((nu + chi) * a - kappa / 8.0 * a ** 3 + drift / a) * dt
        a += sqA * np.sqrt(dt) * rng.standard_normal()
        chi += -chi / tau * dt + sqC * np.sqrt(dt) * rng.standard_normal()
        A[i] = a
        eta[i] = a * np.cos(2.0 * np.pi * rng.random())
    return A, eta


def fig15(path=None):
    nu_abs = 8.0
    ratios = [-10.0, -1.0, -0.2, 0.2, 1.0, 10.0]
    taus = [0.1, 1.0, 10.0]
    kappa = 0.01

    # ---- (a)(b) 分岔、特征时间、增长率分布 ----
    fig = plt.figure(figsize=(13.2, 6.4))
    gs = fig.add_gridspec(2, 3, hspace=0.42, wspace=0.34)

    axa = fig.add_subplot(gs[0, 0])
    nus = np.linspace(0.0, 30.0, 301)
    axa.plot(nus, np.sqrt(8.0 * np.maximum(nus, 0.0) / kappa),
             color="C3", lw=1.8)
    axa.set_xlabel(r"$\bar\nu$ (rad/s)")
    axa.set_ylabel(r"$A_{\rm eq}$")
    axa.set_title(r"(a) 确定性分岔 $A_{\rm eq}=\sqrt{8\bar\nu/\kappa}$")
    axa.grid(alpha=0.3)

    axb = fig.add_subplot(gs[0, 1])
    nz = np.linspace(0.5, 30.0, 300)
    axb.semilogy(nz, 1.0 / nz, color="C0", lw=1.5,
                 label=r"$1/|\bar\nu|$")
    axb.axhline(1.0 / 1050.0, color="C1", ls="--", lw=1.2,
                label=r"$T_0=2\pi/\omega_0$")
    axb.set_xlabel(r"$|\bar\nu|$ (rad/s)")
    axb.set_ylabel("time (s)")
    axb.set_title("(b) 特征时间")
    axb.legend(fontsize=7)
    axb.grid(alpha=0.3, which="both")

    axc = fig.add_subplot(gs[0, 2])
    for tau, col in zip(taus, ["C0", "C1", "C2"]):
        axc.semilogy([0, 30], [tau, tau], "--", lw=1.0, color=col,
                     label=r"$|\bar\nu\tau|=%.1f$" % tau)
    axc.set_xlabel(r"$|\bar\nu|$ (rad/s)")
    axc.set_ylabel(r"$\tau$ (s)")
    axc.set_title("(c) 噪声相关时间")
    axc.legend(fontsize=7)
    axc.grid(alpha=0.3, which="both")

    axd = fig.add_subplot(gs[1, :])
    vv = np.linspace(-60.0, 60.0, 400)
    for sg, col in zip([0.8, 4.0, 20.0], ["C0", "C1", "C2"]):
        axd.plot(vv, np.exp(-(vv - 8.0) ** 2 / (2 * sg ** 2)) /
                 (sg * np.sqrt(2 * np.pi)), color=col, lw=1.4,
                 label=r"$\sigma_\nu=%.1f$" % sg)
    axd.set_xlabel(r"$\nu$ (rad/s)")
    axd.set_ylabel(r"$\mathcal{P}(\nu)$")
    axd.set_title(r"(d) 瞬时增长率分布（$\bar\nu=8$ rad/s）")
    axd.legend(fontsize=7)
    axd.grid(alpha=0.3)

    fig.suptitle("Fig. 15 复现：随机 van der Pol 的时间尺度与增长率分布")
    out1 = _save(fig, "fig15a_timescales.png",
                 None if path is None else path.replace(".png", "_a.png"))

    # ---- (c) 3x6 间歇性相图 ----
    fig2 = plt.figure(figsize=(13.6, 6.8))
    gs2 = fig2.add_gridspec(3, 6, hspace=0.45, wspace=0.20)
    for r, tau in enumerate(taus):
        for c, ratio in enumerate(ratios):
            nu = nu_abs if ratio > 0 else -nu_abs
            sigma = nu_abs / abs(ratio)
            _, eta = _vdp_amp_pdf(nu, sigma, tau / nu_abs,
                                  seed=r * 10 + c)
            ax = fig2.add_subplot(gs2[r, c])
            ax.hist(eta, bins=70, range=(-200, 200), density=True,
                    color="C0", alpha=0.7, histtype="stepfilled")
            ax.set_xlim(-200, 200)
            ax.set_yticks([])
            if r == 0:
                ax.set_title(r"$\bar\nu/\sigma_\nu=%.1f$" % ratio,
                             fontsize=8)
            if c == 0:
                ax.set_ylabel(r"$|\bar\nu\tau|=%.1f$" % tau,
                              fontsize=8)
            ax.tick_params(labelsize=6)
    fig2.suptitle(r"Fig. 15(c) 复现：$\mathcal{P}(\eta)$ 随 "
                  r"$\bar\nu/\sigma_\nu$ 与 $|\bar\nu\tau|$ 的变化")
    out2 = _save(fig2, "fig15c_phases.png",
                 None if path is None else path.replace(".png", "_c.png"))
    return out1, out2


# ======================================================================
def _save(fig, name, path=None):
    os.makedirs(OUT, exist_ok=True)
    if path is None:
        path = os.path.join(OUT, name)
    fig.savefig(path, dpi=155, bbox_inches="tight")
    plt.close(fig)
    print("saved:", path)
    return path


def selftest():
    ok = True

    # 1) 稳定性边界：L=250 mm，U 约 65 m/s
    g64 = mc.paper_growth(paper(64.0, 0.25))[0]
    g66 = mc.paper_growth(paper(66.0, 0.25))[0]
    print("stability: g(64)=%.1f <0, g(66)=%.1f >0" % (g64, g66))
    ok &= (g64 < 0 < g66)

    # 2) 描述函数极限环
    lc = mc.paper_limit_cycle(paper(74.0, 0.25))
    print("describing function: B*=%.1f Pa, f=%.1f Hz"
          % (lc["B"], lc["f"] / TWOPI))
    ok &= (80.0 < lc["B"] < 200.0)

    # 3) 慢流定常解：B ~ 230 Pa，phi ~ -1.72 rad
    r = solve_slowflow(paper(74.0, 0.25))
    print("slow flow: A=%.2f m/s, B=%.1f Pa, phi=%.3f rad"
          % (r["A"], r["B"], r["phi"]))
    ok &= (180.0 < r["B"] < 300.0)
    ok &= (-1.85 < r["phi"] < -1.55)

    # 4) 标度律端点
    d = mc.PAPER_DEFAULTS
    print("scaling: d(0)=%.3f, d(800)=%.3f, m(0)=%.2e, m(800)=%.2e"
          % (d["d1"], d["d1"] + d["d2"] * 800,
             d["m1"], d["m1"] + d["m3"] * 800 ** 2))
    ok &= (3.0 < (d["d1"] + d["d2"] * 800) / d["d1"] < 4.0)

    print("selftest:", "PASS" if ok else "FAIL")
    return bool(ok)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", type=int, default=None)
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        raise SystemExit(0 if selftest() else 1)
    todo = a.only if a.only else [6, 7, 9, 10, 11, 15]
    fns = {6: fig06, 7: fig07, 9: fig09, 10: fig10, 11: fig11, 15: fig15}
    for k in todo:
        if k in fns:
            fns[k]()


if __name__ == "__main__":
    main()
