# -*- coding: utf-8 -*-
"""用我们自己的两端口模型画 Claire 同款 (D,U) 图。

模型
----
model_core.delayed_*：
  腔体：p'' + (we/Q) p' + we^2 p = 源
  剪切层：a' = (sigma_s + i omega_s) a + 延迟反馈
  反馈：G = K_e K_r，tau_e=L/(kappa U)，tau_r=L/c

参数（每个 D,U）
---------------
  f_e(D), kappa(D)  来自 DEPTH_TABLE
  Q = 10, St_s = 0.40, L = 80 mm, W = 60 mm, c = 343 m/s
  U = 10–30 m/s
  G 固定为参考工况 (D=120, U=20) 临界增益的 0.8 倍

幅值闭合
--------
  描述函数：G_eff(|p|) = G / [1 + (|p|/A_s)^2]
  B* 由 Re lambda(|p|)=0 求得；A_s = 150 Pa。
  等价近似：B* = A_s sqrt(G/Gcrit - 1)。

输出：depth_out/OUR/
  fig06_OUR_impedance.png
  fig07_OUR_stability.png
  fig09_OUR_params.png
  fig10_OUR_describing.png
  fig11_OUR_limitmap.png
  fig15_OUR_intermittency.png
"""
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams.update({
    "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
    "axes.unicode_minus": False,
})
import matplotlib.pyplot as plt

import model_core as mc
import claire_figs as cf
from q_sweep_core import depth_case, mode_for_u, _param
from scipy.optimize import root

TWOPI = 2.0 * np.pi
Q0 = 10.0
EPS = 0.10
AS = 150.0          # 描述函数饱和幅值 [Pa]
SIG_NU = 30.0       # 间歇判据噪声强度 [rad/s]
TAU_N = 0.5         # 噪声相关时间 [s]

DG = np.arange(50.0, 120.01, 5.0)
UG = np.arange(10.0, 30.01, 1.0)

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "depth_out", "OUR")


# ---------------------------------------------------------------- 基础
def base(D, U, Q=Q0):
    cse = depth_case(D, use_exp=True)
    n, St, phi, ft = mode_for_u(U, cse, False, 0)
    p, G, gc = _param(Q, U, cse, St, phi, n, EPS)
    return p, n, cse, gc, G / (1.0 + EPS)


def _gref():
    return base(120.0, 20.0)[-1] * 0.8


GREF = _gref()


def fixed(D, U):
    p = dict(base(D, U)[0])
    p["G"] = GREF
    p["K_r"] = GREF / p["K_e"] if p["K_e"] else 0.0
    return p


def root_near(p, fe, nscan=900):
    rs = [z for z in mc.delayed_roots(p, nscan=nscan)
          if z.imag > 0 and np.isfinite(z.real)]
    if not rs:
        return None
    return min(rs, key=lambda z: abs(z.imag / TWOPI - fe))


def track_root(p, z0):
    """从 z0 连续跟踪一个根。"""
    def fun(z):
        lam = z[0] + 1j * z[1]
        val = mc.delayed_C(lam, p)
        s = max(abs(mc.delayed_C(1j * z[1], p)), 1e-300)
        return np.array([val.real / s, val.imag / s])

    sol = root(fun, np.array([z0.real, z0.imag]),
               method="hybr", tol=1e-11)
    if not sol.success:
        return None
    z = sol.x[0] + 1j * sol.x[1]
    s0 = max(abs(mc.delayed_C(1j * z.imag, p)), 1e-300)
    if abs(mc.delayed_C(z, p)) / s0 > 1e-6:
        return None
    return z


def _save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, name)
    fig.savefig(path, dpi=155, bbox_inches="tight")
    plt.close(fig)
    print("saved:", path)
    return path


# ---------------------------------------------------------------- 公共地图
_MAPS = None


def maps():
    global _MAPS
    if _MAPS is not None:
        return _MAPS
    nd, nu = DG.size, UG.size
    GR = np.full((nd, nu), np.nan)
    FR = np.full((nd, nu), np.nan)
    GC = np.full((nd, nu), np.nan)
    PH = np.full((nd, nu), np.nan)
    BS = np.full((nd, nu), np.nan)
    for i, D in enumerate(DG):
        for j, U in enumerate(UG):
            p, n, cse, gc, Gc = base(D, U)
            GC[i, j] = Gc
            BS[i, j] = AS * np.sqrt(max(GREF / Gc - 1.0, 0.0))
            we = p["omega_e"]
            om = TWOPI * gc["f"] if gc else we
            Hc = 1.0 / ((1j * om) ** 2 + (we / p["Q"]) * (1j * om)
                        + we ** 2)
            PH[i, j] = float(np.angle(Hc))
            q = fixed(D, U)
            z = root_near(q, cse["f_e"])
            if z is not None:
                GR[i, j] = z.real
                FR[i, j] = z.imag / TWOPI
    _MAPS = (GR, FR, GC, PH, BS)
    return _MAPS


# ---------------------------------------------------------------- Fig. 6
def fig06():
    f = np.linspace(400.0, 900.0, 601)
    w = TWOPI * f
    fig, ax = plt.subplots(2, 2, figsize=(11.0, 7.6))
    cols = plt.cm.viridis(np.linspace(0.05, 0.92, 5))

    # (a)(b) 模型等效开口阻抗：Z ~ 1/(剪切层+延迟)
    for U, col in zip([10.0, 15.0, 20.0, 25.0, 30.0], cols):
        p = fixed(120.0, U)
        lam = 1j * w
        Hs = 1.0 / (lam - p["sigma_s"] - 1j * p["omega_s"])
        delay = np.exp(-1j * w * p["tau"])
        Z = 1.0 / (0.5 * GREF * p["omega_e"]
                   * np.exp(1j * (p["phi_r"] + p["phi_e"]))
                   * delay * Hs)
        ax[0, 0].plot(f, Z.real, color=col, lw=1.5, label="U=%.0f" % U)
        ax[0, 1].plot(f, Z.imag, color=col, lw=1.5)
    ax[0, 0].axhline(0.0, color="0.4", ls="--", lw=1.0)
    ax[0, 0].set_ylabel(r"$\mathrm{Re}(\tilde Z)$")
    ax[0, 1].set_ylabel(r"$\mathrm{Im}(\tilde Z)$")
    ax[0, 0].set_title("(a) 模型等效开口阻抗（D=120 mm）")
    ax[0, 1].set_title("(b) 模型等效开口阻抗虚部")
    ax[0, 0].legend(fontsize=7, ncol=2)

    # (c)(d) 腔体比导纳：A = i(w/we)/[1-(w/we)^2+i(w/we)/Q]
    for D, col in zip([50, 60, 70, 80, 100, 120],
                      plt.cm.YlOrBr(np.linspace(0.3, 0.95, 6))):
        cse = depth_case(D, use_exp=True)
        we = TWOPI * cse["f_e"]
        x = w / we
        A = 1j * x / (1.0 - x ** 2 + 1j * x / Q0)
        ax[1, 0].plot(f, np.abs(A), color=col, lw=1.5,
                      label="D=%.0f" % D)
        ax[1, 1].plot(f, np.angle(A, deg=True), color=col, lw=1.5)
    ax[1, 0].set_ylabel(r"$|\mathcal{A}|$")
    ax[1, 0].set_xlabel("f (Hz)")
    ax[1, 0].set_title("(c) 腔体比导纳模（随 D 移动）")
    ax[1, 0].legend(fontsize=7, ncol=2)
    ax[1, 1].set_ylabel(r"$\angle\mathcal{A}$ (deg)")
    ax[1, 1].set_xlabel("f (Hz)")
    ax[1, 1].set_title("(d) 腔体比导纳相位")
    for a in ax.ravel():
        a.grid(alpha=0.28)
    fig.suptitle("Fig. 6 同款：我们的两端口模型 (D,U)")
    fig.tight_layout()
    return _save(fig, "fig06_OUR_impedance.png")


# ---------------------------------------------------------------- Fig. 7
def fig07():
    GR, FR, GC, PH, BS = maps()

    fig = plt.figure(figsize=(13.8, 8.0))
    gs = fig.add_gridspec(2, 3, hspace=0.36, wspace=0.38)

    axa = fig.add_subplot(gs[0, 0])
    vmax = np.nanpercentile(np.abs(GR), 98)
    im = axa.pcolormesh(UG, DG, GR, shading="auto", cmap="RdBu_r",
                        vmin=-vmax, vmax=vmax)
    axa.contour(UG, DG, GR, levels=[0.0], colors="k", linewidths=1.4)
    axa.set_xlim(UG[0], UG[-1])
    fig.colorbar(im, ax=axa, label=r"$\mathrm{Re}\,\lambda$ (rad/s)")
    axa.set_xlabel("U (m/s)")
    axa.set_ylabel("D (mm)")
    axa.set_title("(a) 增长率（黑线 Re λ=0）")

    axc = fig.add_subplot(gs[0, 1])
    im = axc.pcolormesh(UG, DG, FR, shading="auto", cmap="inferno")
    axc.contour(UG, DG, GR, levels=[0.0], colors="w", linewidths=1.0)
    axc.set_xlim(UG[0], UG[-1])
    fig.colorbar(im, ax=axc, label=r"$f_{cav}$ (Hz)")
    axc.set_xlabel("U (m/s)")
    axc.set_ylabel("D (mm)")
    axc.set_title("(c) 声学分支频率")

    # 根轨迹 D=120
    D0 = 120.0
    Ug = np.arange(10.0, 30.01, 0.5)
    EV = []
    for U in Ug:
        p = fixed(D0, U)
        ev = mc.delayed_roots(p, nscan=900)
        ev = [z for z in ev if z.imag > 0 and np.isfinite(z.real)]
        ev.sort(key=lambda z: z.imag)
        EV.append(ev[:4])
    axb = fig.add_subplot(gs[1, 0])
    axd = fig.add_subplot(gs[1, 1])
    for k in range(4):
        xs, ys = [], []
        for j in range(Ug.size):
            if k < len(EV[j]):
                xs.append(Ug[j])
                ys.append(EV[j][k])
        if xs:
            axb.plot(xs, [z.real for z in ys], lw=1.1, color="0.25")
            axd.plot(xs, [z.imag / TWOPI for z in ys], lw=1.1, color="0.25")
    axb.axhline(0.0, color="r", ls="--", lw=1.0)
    axb.set_xlabel("U (m/s)")
    axb.set_ylabel(r"$\mathrm{Re}\,\lambda$ (rad/s)")
    axb.set_title("(b) D=120 mm：根轨迹实部")
    axd.axhline(depth_case(D0)["f_e"], color="k", ls="--", lw=1.0,
                label=r"$f_e(D)$")
    axd.set_xlabel("U (m/s)")
    axd.set_ylabel(r"$f_{cav}$ (Hz)")
    axd.set_title("(d) D=120 mm：根轨迹频率")
    axd.legend(fontsize=7)

    # 复平面
    axe = fig.add_subplot(gs[0, 2])
    for U in [10, 15, 20, 25, 30]:
        z = root_near(fixed(120.0, U), depth_case(120)["f_e"])
        if z is not None:
            axe.plot(z.real, z.imag / TWOPI, "o", ms=6)
            axe.annotate("%.0f" % U, (z.real, z.imag / TWOPI),
                         textcoords="offset points", xytext=(4, 4),
                         fontsize=7)
    axe.axvline(0.0, color="r", ls="--", lw=1.0)
    axe.set_xlabel(r"$\mathrm{Re}\,\lambda$ (rad/s)")
    axe.set_ylabel(r"$f_{cav}$ (Hz)")
    axe.set_title("(e) D=120 mm 最不稳定根")
    axe.grid(alpha=0.3)

    # 模型闭环谱
    axf = fig.add_subplot(gs[1, 2])
    ff = np.linspace(400.0, 800.0, 601)
    for U, col in zip([10, 15, 20, 25, 30],
                      plt.cm.viridis(np.linspace(0.05, 0.92, 5))):
        p = fixed(120.0, U)
        lam = 1j * TWOPI * ff
        Hc = 1.0 / (lam ** 2 + (p["omega_e"] / p["Q"]) * lam
                    + p["omega_e"] ** 2)
        Hs = 1.0 / (lam - p["sigma_s"] - 1j * p["omega_s"])
        L = (0.5 * p["G"] * p["omega_e"] ** 3
             * np.exp(1j * (p["phi_r"] + p["phi_e"]))
             * np.exp(-lam * p["tau"]) * Hc * Hs)
        Hcl = Hc / (1.0 - L)
        sp = 20.0 * np.log10(np.maximum(np.abs(Hcl), 1e-30))
        axf.plot(ff, sp - np.median(sp) + 80, lw=1.2, color=col,
                 label="%.0f" % U)
    axf.set_xlabel("f (Hz)")
    axf.set_ylabel(r"$S_{pp}$ (dB, arbitrary)")
    axf.set_title("(f) D=120 mm 闭环谱")
    axf.set_ylim(60, 140)
    axf.legend(fontsize=6, ncol=2, title="U")
    axf.grid(alpha=0.3)

    fig.suptitle("Fig. 7 同款：我们的两端口模型，G=0.8 Gcrit(ref)")
    return _save(fig, "fig07_OUR_stability.png")


# ---------------------------------------------------------------- Fig. 9
def fig09():
    fig, ax = plt.subplots(1, 5, figsize=(14.0, 3.6))
    Ds = np.linspace(50, 120, 200)
    fe = np.array([depth_case(D, use_exp=True)["f_e"] for D in Ds])
    ka = np.array([depth_case(D, use_exp=True)["kappa"] for D in Ds])
    ax[0].plot(Ds, fe, lw=1.8, color="0.15")
    ax[0].set_xlabel("D (mm)")
    ax[0].set_ylabel(r"$f_e$ (Hz)")
    ax[0].set_title(r"(a) $f_e(D)$")

    ax[1].plot(Ds, ka, lw=1.8, color="0.15")
    ax[1].set_xlabel("D (mm)")
    ax[1].set_ylabel(r"$\kappa$")
    ax[1].set_title(r"(b) $\kappa(D)$")

    for D, col in zip([50, 80, 120], ["C0", "C1", "C2"]):
        cse = depth_case(D, use_exp=True)
        tau = cse["L"] / (cse["kappa"] * UG)
        ax[2].plot(UG, tau * 1e3, lw=1.6, color=col, label="D=%.0f" % D)
    ax[2].set_xlabel("U (m/s)")
    ax[2].set_ylabel(r"$\tau_e$ (ms)")
    ax[2].set_title(r"(c) $\tau_e=L/(\kappa U)$")
    ax[2].legend(fontsize=7)

    GR, FR, GC, PH, BS = maps()
    im = ax[3].pcolormesh(UG, DG, GC, shading="auto", cmap="viridis")
    fig.colorbar(im, ax=ax[3], label=r"$G_{crit}$")
    ax[3].set_xlabel("U (m/s)")
    ax[3].set_ylabel("D (mm)")
    ax[3].set_title("(d) 临界增益")

    ws = TWOPI * 0.40 * UG / 0.060
    ax[4].plot(UG, ws / TWOPI, lw=1.8, color="C3")
    ax[4].set_xlabel("U (m/s)")
    ax[4].set_ylabel(r"$\omega_s/2\pi$ (Hz)")
    ax[4].set_title(r"(e) $\omega_s=2\pi St_s U/W$")

    for a in ax:
        a.grid(alpha=0.3)
    fig.suptitle("Fig. 9 同款：我们的模型参数 (D,U)")
    fig.tight_layout()
    return _save(fig, "fig09_OUR_params.png")


# ---------------------------------------------------------------- Fig. 10
def fig10():
    GR, FR, GC, PH, BS = maps()

    fig, ax = plt.subplots(2, 2, figsize=(11.0, 7.2))
    cases = [(120.0, 30.0), (100.0, 25.0)]
    for k, ((D, U), col) in enumerate(zip(cases, ["C3", "C0"])):
        p, n, cse, gc, Gc = base(D, U)
        amps = np.linspace(0.0, 300.0, 61)
        gs, fs = [], []
        zprev = None
        for A in amps:
            q = dict(p)
            q["G"] = GREF / (1.0 + (A / AS) ** 2)
            q["K_r"] = q["G"] / q["K_e"] if q["K_e"] else 0.0
            if zprev is None:
                z = root_near(q, cse["f_e"], nscan=700)
            else:
                z = track_root(q, zprev)
                if z is None:
                    z = root_near(q, cse["f_e"], nscan=700)
            if z is not None:
                zprev = z
            gs.append(z.real if z is not None else np.nan)
            fs.append(z.imag / TWOPI if z is not None else np.nan)
        ax[0, 0].plot(amps, gs, lw=1.6, color=col,
                      label="D=%.0f, U=%.0f" % (D, U))
        ax[0, 1].plot(amps, fs, lw=1.6, color=col,
                      label="D=%.0f, U=%.0f" % (D, U))
        b = AS * np.sqrt(max(GREF / Gc - 1.0, 0.0))
        if b > 0:
            ax[0, 0].axvline(b, color=col, ls=":", lw=1.0)
            ax[0, 0].annotate("B*=%.0f" % b, (b, 0.0),
                              textcoords="offset points",
                              xytext=(4, 8 + 14 * k),
                              fontsize=7, color=col)
    ax[0, 0].axhline(0.0, color="k", ls="--", lw=1.0)
    ax[0, 0].set_xlabel(r"$|p|$ (Pa)")
    ax[0, 0].set_ylabel(r"$\mathrm{Re}\,\lambda$ (rad/s)")
    ax[0, 0].set_title("(a) 描述函数：增长率随幅值")
    ax[0, 0].legend(fontsize=8)
    ax[0, 0].grid(alpha=0.3)

    ax[0, 1].set_xlabel(r"$|p|$ (Pa)")
    ax[0, 1].set_ylabel(r"$f_{cav}$ (Hz)")
    ax[0, 1].set_title("(b) 极限环频率")
    ax[0, 1].legend(fontsize=8)
    ax[0, 1].grid(alpha=0.3)

    axb = ax[1, 0]
    im = axb.pcolormesh(UG, DG, BS, shading="auto", cmap="viridis")
    fig.colorbar(im, ax=axb, label="B* (Pa)")
    axb.set_xlabel("U (m/s)")
    axb.set_ylabel("D (mm)")
    axb.set_title("(c) 极限环幅值 B*(D,U)")

    axc = ax[1, 1]
    for D, col in zip([50, 80, 120], ["C0", "C1", "C2"]):
        i = int(np.argmin(np.abs(DG - D)))
        axc.plot(UG, BS[i], "-o", ms=3, lw=1.4, color=col,
                 label="D=%.0f" % D)
    axc.set_xlabel("U (m/s)")
    axc.set_ylabel("B* (Pa)")
    axc.set_title("(d) 固定 D：B*(U)")
    axc.legend(fontsize=8)
    axc.grid(alpha=0.3)

    fig.suptitle("Fig. 10 同款：我们的模型 + Stuart–Landau 描述函数"
                 "（A_s=%.0f Pa）" % AS)
    fig.tight_layout()
    return _save(fig, "fig10_OUR_describing.png")


# ---------------------------------------------------------------- Fig. 11
def fig11():
    GR, FR, GC, PH, BS = maps()
    cse120 = depth_case(120, use_exp=True)
    rho_c = 1.2 * 343.0
    AA = BS / rho_c

    fig = plt.figure(figsize=(13.6, 8.4))
    gs = fig.add_gridspec(2, 3, hspace=0.36, wspace=0.32)

    axa = fig.add_subplot(gs[0, 0])
    im = axa.pcolormesh(UG, DG, BS, shading="auto", cmap="viridis")
    fig.colorbar(im, ax=axa, label="B (Pa)")
    axa.set_xlabel("U (m/s)")
    axa.set_ylabel("D (mm)")
    axa.set_title("(a) 压力振幅 B(D,U)")

    axb = fig.add_subplot(gs[0, 1])
    im = axb.pcolormesh(UG, DG, AA, shading="auto", cmap="magma")
    fig.colorbar(im, ax=axb, label="A (m/s)")
    axb.set_xlabel("U (m/s)")
    axb.set_ylabel("D (mm)")
    axb.set_title("(b) 声速振幅 A=B/(ρc)")

    axc = fig.add_subplot(gs[0, 2])
    im = axc.pcolormesh(UG, DG, PH, shading="auto", cmap="twilight")
    fig.colorbar(im, ax=axc, label=r"$\phi$ (rad)")
    axc.set_xlabel("U (m/s)")
    axc.set_ylabel("D (mm)")
    axc.set_title(r"(c) 相位差 $\phi(D,U)$")

    axd = fig.add_subplot(gs[1, 0])
    for D, col in zip([50, 80, 120], ["C0", "C1", "C2"]):
        i = int(np.argmin(np.abs(DG - D)))
        axd.plot(UG, BS[i], "-o", ms=3, lw=1.4, color=col,
                 label="D=%.0f" % D)
    axd.set_xlabel("U (m/s)")
    axd.set_ylabel("B (Pa)")
    axd.set_title("(d) 固定 D：B(U)")
    axd.legend(fontsize=8)
    axd.grid(alpha=0.3)

    axe = fig.add_subplot(gs[1, 1])
    for D, col in zip([50, 80, 120], ["C0", "C1", "C2"]):
        i = int(np.argmin(np.abs(DG - D)))
        axe.plot(UG, PH[i], "-o", ms=3, lw=1.4, color=col,
                 label="D=%.0f" % D)
    axe.axhline(-np.pi / 2, color="k", ls="--", lw=1.0,
                label=r"$-\pi/2$")
    axe.set_xlabel("U (m/s)")
    axe.set_ylabel(r"$\phi$ (rad)")
    axe.set_title(r"(e) 固定 D：$\phi(U)$")
    axe.legend(fontsize=8)
    axe.grid(alpha=0.3)

    axf = fig.add_subplot(gs[1, 2])
    ok = np.isfinite(BS) & np.isfinite(PH)
    axf.scatter(BS[ok], PH[ok], s=7, c="C0", alpha=0.6)
    axf.set_xlabel("B (Pa)")
    axf.set_ylabel(r"$\phi$ (rad)")
    axf.set_title("(f) 极限环相位")
    axf.grid(alpha=0.3)

    fig.suptitle("Fig. 11 同款：我们的模型极限环地图")
    return _save(fig, "fig11_OUR_limitmap.png")


# ---------------------------------------------------------------- Fig. 15
def fig15():
    GR, FR, GC, PH, BS = maps()

    fig = plt.figure(figsize=(13.4, 4.0))
    gs = fig.add_gridspec(1, 3, wspace=0.34)

    axa = fig.add_subplot(gs[0, 0])
    vmax = np.nanpercentile(np.abs(GR), 98)
    im = axa.pcolormesh(UG, DG, GR, shading="auto", cmap="RdBu_r",
                        vmin=-vmax, vmax=vmax)
    axa.contour(UG, DG, np.abs(GR), levels=[SIG_NU], colors="k",
                linewidths=1.1)
    fig.colorbar(im, ax=axa, label=r"$\bar\nu=\mathrm{Re}\,\lambda$")
    axa.set_xlabel("U (m/s)")
    axa.set_ylabel("D (mm)")
    axa.set_title(r"(a) 增长率（黑线 $|\bar\nu|=\sigma_\nu$）")

    axb = fig.add_subplot(gs[0, 1])
    x = np.abs(GR) / SIG_NU
    y = np.abs(GR) * TAU_N
    axb.scatter(x.ravel(), y.ravel(), s=8, c="C0", alpha=0.6)
    axb.axvline(1.0, color="k", ls="--", lw=1.0)
    axb.axhline(1.0, color="k", ls="--", lw=1.0)
    axb.set_xscale("log")
    axb.set_yscale("log")
    axb.set_xlabel(r"$|\bar\nu|/\sigma_\nu$")
    axb.set_ylabel(r"$|\bar\nu|\tau$")
    axb.set_title(r"(b) 判据平面（$\sigma_\nu=%.0f,\tau=%.2f$）"
                  % (SIG_NU, TAU_N))
    axb.grid(alpha=0.3, which="both")

    axc = fig.add_subplot(gs[0, 2])
    cases = [(120, 10), (120, 20), (120, 30), (80, 20), (50, 20)]
    for D, U in cases:
        nu = GR[int(np.argmin(np.abs(DG - D))),
                int(np.argmin(np.abs(UG - U)))]
        if not np.isfinite(nu):
            continue
        _, eta = cf._vdp_amp_pdf(nu, SIG_NU, TAU_N, seed=int(D + U))
        axc.hist(eta, bins=60, range=(-200, 200), density=True,
                 histtype="step", lw=1.2,
                 label="D=%.0f,U=%.0f" % (D, U))
    axc.set_xlim(-200, 200)
    axc.set_yticks([])
    axc.set_xlabel(r"$\eta$")
    axc.set_title(r"(c) 选定工况的 $\mathcal{P}(\eta)$")
    axc.legend(fontsize=6)

    fig.suptitle("Fig. 15 同款：我们的模型 Re λ(D,U) 与间歇判据", y=1.02)
    fig.subplots_adjust(top=0.80)
    return _save(fig, "fig15_OUR_intermittency.png")


# ---------------------------------------------------------------- 主程序
def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", type=int, default=None)
    a = ap.parse_args()
    fns = {6: fig06, 7: fig07, 9: fig09, 10: fig10,
           11: fig11, 15: fig15}
    for k in (a.only or [6, 7, 9, 10, 11, 15]):
        if k in fns:
            fns[k]()


if __name__ == "__main__":
    main()
