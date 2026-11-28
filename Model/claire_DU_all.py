# -*- coding: utf-8 -*-
"""Claire 六张图的 (D,U) 版本。

映射
----
论文的 L 是侧支腔深度（3/4 波）。我们的扫描量是 D（深度），
用实测深度模态把 D 映射成等效长度：

    L_eff(D) = 3 c / (4 f_e(D))

然后直接使用 Claire 的双振子模型、标度律和慢流方程，
坐标从 (L,U) 换成 (D,U)。

生成：
  fig06_DU_impedance.png
  fig07_DU_stability.png
  fig09_DU_scaling.png
  fig10_DU_describing.png
  fig11_DU_limitmap.png
  fig15_DU_intermittency.png

运行：
  python claire_DU_all.py
  python claire_DU_all.py --only 7 11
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

import model_core as mc
import claire_figs as cf
from q_sweep_core import DEPTH_TABLE

C = 345.0
W = 0.030
RHO = 1.2
ALPHA = 40.0
MODE = 3
TWOPI = 2.0 * np.pi

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "depth_out", "DU")
DS = np.array([50, 60, 70, 80, 90, 100, 110, 120], float)
US = np.arange(10.0, 30.01, 0.5)
U_CUT = [15.0, 20.0, 25.0]


# ---------------------------------------------------------------- 基本量
def f_e(D):
    D = float(D)
    ks = np.array(sorted(DEPTH_TABLE), float)
    fe = np.array([DEPTH_TABLE[int(k)][0] for k in ks])
    fp = np.array([DEPTH_TABLE[int(k)][1] for k in ks])
    fe = np.where(np.isfinite(fe), fe, fp)
    return float(np.interp(D, ks, fe))


def L_eff(D):
    return 3.0 * C / (4.0 * f_e(D))


def paper_D(D, U):
    return mc.paper_params(U, L_eff(D), W=W, c=C, rho=RHO,
                           mode=MODE, alpha=ALPHA)


def _save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, name)
    fig.savefig(path, dpi=155, bbox_inches="tight")
    plt.close(fig)
    print("saved:", path)
    return path


# ---------------------------------------------------------------- Fig. 6
def fig06():
    f = np.linspace(600.0, 1400.0, 801)
    s = 2j * np.pi * f
    fig, ax = plt.subplots(2, 2, figsize=(11.0, 7.6))
    cols = plt.cm.viridis(np.linspace(0.05, 0.92, 5))

    # (a)(b) Z(f) 对 U，固定 D=60
    for U, col in zip([10.0, 15.0, 20.0, 25.0, 30.0], cols):
        p = paper_D(60.0, U)
        co = mc.paper_coeffs(p, 0.0)
        Z = p["n"] * (s ** 2 + 2 * co["m"] * s + co["omega_l"] ** 2) / (
            s ** 2 + 2 * co["d"] * s + co["omega_r"] ** 2)
        ax[0, 0].plot(f, Z.real, color=col, lw=1.5,
                      label="U=%.1f" % U)
        ax[0, 1].plot(f, Z.imag, color=col, lw=1.5)
    ax[0, 0].axhline(W / (2 * 0.062), color="0.35", ls="--", lw=1.0,
                     label="no flow W/2H")
    ax[0, 0].set_ylabel(r"$\mathrm{Re}(\mathcal{Z})$")
    ax[0, 1].set_ylabel(r"$\mathrm{Im}(\mathcal{Z})$")
    ax[0, 0].set_title("(a) 开口比阻抗实部（D=60 mm）")
    ax[0, 1].set_title("(b) 开口比阻抗虚部")
    ax[0, 0].legend(fontsize=7, ncol=2)

    # (c)(d) A(f) 对 D
    for D, col in zip([50, 60, 70, 80, 100, 120],
                      plt.cm.YlOrBr(np.linspace(0.3, 0.95, 6))):
        Le = L_eff(D)
        gam = 2.0 * C / Le
        wa = 2.0 * np.pi * f_e(D)
        A = -gam * s / (s ** 2 + 2.0 * ALPHA * s + wa ** 2)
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
    fig.suptitle("Fig. 6 的 (D,U) 版")
    fig.tight_layout()
    return _save(fig, "fig06_DU_impedance.png")


# ---------------------------------------------------------------- Fig. 7
def _lam(p):
    ev, _ = mc.paper_eigs(p)
    pos = ev[ev.imag >= 0]
    return pos[np.argmax(pos.real)]


def fig07():
    Dg = np.arange(50.0, 120.01, 2.0)
    Ug = np.arange(10.0, 30.01, 0.5)
    G = np.full((Dg.size, Ug.size), np.nan)
    F = np.full((Dg.size, Ug.size), np.nan)
    for i, D in enumerate(Dg):
        for j, U in enumerate(Ug):
            z = _lam(paper_D(D, U))
            G[i, j] = z.real
            F[i, j] = z.imag / TWOPI

    fig = plt.figure(figsize=(13.8, 8.0))
    gs = fig.add_gridspec(2, 3, hspace=0.36, wspace=0.38)

    axa = fig.add_subplot(gs[0, 0])
    vmax = np.nanpercentile(np.abs(G), 99)
    im = axa.pcolormesh(Ug, Dg, G, shading="auto", cmap="RdBu_r",
                        vmin=-vmax, vmax=vmax)
    axa.contour(Ug, Dg, G, levels=[0.0], colors="r", linewidths=1.4)
    # omega_a = omega_r 白线：U = f_e(D) W / Str（只画在 10–30 内）
    Uw = np.array([f_e(D) for D in Dg]) * W / mc.PAPER_DEFAULTS["Str"]
    msk = (Uw >= Ug[0]) & (Uw <= Ug[-1])
    axa.plot(Uw[msk], Dg[msk], "w-", lw=1.3)
    fig.colorbar(im, ax=axa, label=r"$\mathrm{Re}\,\lambda_m$ (rad/s)")
    axa.set_xlim(Ug[0], Ug[-1])
    axa.set_xlabel("U (m/s)")
    axa.set_ylabel("D (mm)")
    axa.set_title("(a) 增长率地图（U=10–30：无 Re λ=0 边界）")

    axc = fig.add_subplot(gs[0, 1])
    im = axc.pcolormesh(Ug, Dg, F, shading="auto", cmap="inferno")
    axc.contour(Ug, Dg, G, levels=[0.0], colors="w", linewidths=1.0)
    fig.colorbar(im, ax=axc, label=r"$\mathrm{Im}\,\lambda_m/2\pi$ (Hz)")
    axc.set_xlim(Ug[0], Ug[-1])
    axc.set_xlabel("U (m/s)")
    axc.set_ylabel("D (mm)")
    axc.set_title("(c) 频率地图")

    # (b)(d) D=60 mm 根轨迹
    D0 = 60.0
    EV = []
    for U in Ug:
        ev = mc.paper_eigs(paper_D(D0, U))[0]
        EV.append(ev[np.argsort(ev.imag)])
    EV = np.asarray(EV)
    axb = fig.add_subplot(gs[1, 0])
    axd = fig.add_subplot(gs[1, 1])
    for k in range(EV.shape[1]):
        axb.plot(Ug, EV[:, k].real, lw=1.0, color="0.25")
        axd.plot(Ug, EV[:, k].imag / TWOPI, lw=1.0, color="0.25")
    axb.axhline(0.0, color="r", ls="--", lw=1.0)
    axb.set_xlabel("U (m/s)")
    axb.set_ylabel(r"$\mathrm{Re}\,\lambda$ (rad/s)")
    axb.set_title("(b) D=60 mm：根轨迹实部")
    axd.axhline(f_e(D0), color="k", ls="--", lw=1.0,
                label=r"$f_e(D)$")
    axd.plot(Ug, mc.PAPER_DEFAULTS["Str"] * Ug / W, "k--", lw=1.0,
             label=r"$\omega_r/2\pi$")
    axd.set_xlabel("U (m/s)")
    axd.set_ylabel(r"$\mathrm{Im}\,\lambda/2\pi$ (Hz)")
    axd.set_title("(d) D=60 mm：根轨迹频率")
    axd.legend(fontsize=7)

    # (e) 复平面
    axe = fig.add_subplot(gs[0, 2])
    for U in [10, 15, 20, 25, 30]:
        z = _lam(paper_D(50.0, U))
        axe.plot(z.real, z.imag / TWOPI, "o", ms=6)
        axe.annotate("%.0f" % U, (z.real, z.imag / TWOPI),
                     textcoords="offset points", xytext=(4, 4),
                     fontsize=7)
    axe.axvline(0.0, color="r", ls="--", lw=1.0)
    axe.set_xlabel(r"$\mathrm{Re}\,\lambda_m$ (rad/s)")
    axe.set_ylabel(r"$\mathrm{Im}\,\lambda_m/2\pi$ (Hz)")
    axe.set_title("(e) D=50 mm 最不稳定根")
    axe.grid(alpha=0.3)

    # (f) 模型谱
    axf = fig.add_subplot(gs[1, 2])
    ff = np.linspace(700.0, 1200.0, 601)
    for U, col in zip([10, 15, 20, 25, 30],
                      plt.cm.viridis(np.linspace(0.05, 0.92, 5))):
        sp = cf._spectrum_db(paper_D(50.0, U), ff)
        axf.plot(ff, sp - np.median(sp) + 80, lw=1.2, color=col,
                 label="%.0f" % U)
    axf.set_xlabel("f (Hz)")
    axf.set_ylabel(r"$S_{pp}$ (dB, arbitrary)")
    axf.set_title("(f) D=50 mm 模型谱")
    axf.set_ylim(60, 140)
    axf.legend(fontsize=6, ncol=2, title="U")
    axf.grid(alpha=0.3)

    fig.suptitle("Fig. 7 的 (D,U) 版：L_eff(D)=3c/(4 f_e(D))")
    return _save(fig, "fig07_DU_stability.png")


# ---------------------------------------------------------------- Fig. 9
def fig09():
    amp = np.linspace(0.0, 800.0, 401)
    d = mc.PAPER_DEFAULTS
    data = [
        (d["Stl"] * np.ones_like(amp), r"$St_l$", "0.375"),
        (d["Str"] * np.ones_like(amp), r"$St_r$", "0.461"),
        (d["d1"] + d["d2"] * amp, r"$dW/U$", "0.273 + 8.03e-4 |p|"),
        (d["m1"] + d["m3"] * amp ** 2, r"$mWM^3/c$",
         "2.75e-4 + 3.90e-10 p²"),
        (np.full_like(amp, d["n0"]), r"$n_0=n/M^2$", "11.8"),
    ]
    fig, ax = plt.subplots(1, 5, figsize=(14.0, 3.6))
    for k, (x, lab, txt) in enumerate(data):
        ax[k].plot(x, amp, "-", lw=1.8, color="0.15")
        ax[k].plot(x[::16], amp[::16], "o", ms=3.0,
                   color=plt.cm.viridis(0.55))
        ax[k].set_xlabel(lab)
        ax[k].set_title("(%s) %s" % ("abcde"[k], lab), fontsize=10)
        ax[k].text(0.05, 0.92, txt, transform=ax[k].transAxes,
                   fontsize=7, va="top")
        ax[k].grid(alpha=0.3)
    ax[0].set_ylabel(r"$|p|$ (Pa)")
    fig.suptitle("Fig. 9 的 (D,U) 版：标度律本身与 D 无关，"
                 "对每个 D 使用同一组标度")
    fig.tight_layout()
    return _save(fig, "fig09_DU_scaling.png")


# ---------------------------------------------------------------- Fig. 10
def fig10():
    cases = [(50.0, 30.0), (60.0, 25.0)]
    fig, ax = plt.subplots(2, 2, figsize=(11.0, 7.2))
    for (D, U), col in zip(cases, ["C3", "C0"]):
        p = paper_D(D, U)
        amps = np.linspace(0.0, 800.0, 321)
        gs, fs = zip(*[mc.paper_growth(p, amp=a)[:2] for a in amps])
        gs = np.asarray(gs)
        fs = np.asarray(fs) / TWOPI
        lc = mc.paper_limit_cycle(p)
        ax[0, 0].plot(amps, gs, lw=1.6, color=col,
                      label="D=%.0f, U=%.0f" % (D, U))
        ax[0, 1].plot(amps, fs, lw=1.6, color=col,
                      label="D=%.0f, U=%.0f" % (D, U))
        if lc:
            ax[0, 0].axvline(lc["B"], color=col, ls=":", lw=1.0)
            ax[0, 0].annotate("B*=%.0f" % lc["B"], (lc["B"], 0.0),
                              textcoords="offset points", xytext=(4, 8),
                              fontsize=7, color=col)
    ax[0, 0].axhline(0.0, color="k", ls="--", lw=1.0)
    ax[0, 0].set_xlabel(r"$|p|$ (Pa)")
    ax[0, 0].set_ylabel(r"$\mathrm{Re}\,\lambda_m$ (rad/s)")
    ax[0, 0].set_title("(a) 增长率随幅值")
    ax[0, 0].legend(fontsize=8)
    ax[0, 0].grid(alpha=0.3)

    ax[0, 1].set_xlabel(r"$|p|$ (Pa)")
    ax[0, 1].set_ylabel(r"$\mathrm{Im}\,\lambda_m/2\pi$ (Hz)")
    ax[0, 1].set_title("(b) 极限环频率")
    ax[0, 1].legend(fontsize=8)
    ax[0, 1].grid(alpha=0.3)

    # 时域：取 D=50, U=30
    p = paper_D(50.0, 30.0)
    sim = mc.paper_simulate(p, T=0.40, dt=5e-6, amp0=0.5, seed=1)
    t, pr, env = sim["t"], sim["p"], sim["env"]
    ax[1, 0].plot(t, pr, lw=0.6, color="0.3")
    ax[1, 0].plot(t, env, lw=1.5, color="C3")
    ax[1, 0].plot(t, -env, lw=1.5, color="C3")
    ax[1, 0].set_xlabel("t (s)")
    ax[1, 0].set_ylabel("p (Pa)")
    ax[1, 0].set_title("(c) D=50, U=30：p(t) 与包络")
    ax[1, 0].grid(alpha=0.3)

    ax[1, 1].hist(env, bins=50, density=True, color="C0", alpha=0.65)
    ax[1, 1].set_xlabel("B (Pa)")
    ax[1, 1].set_ylabel(r"$\mathcal{P}(B)$")
    ax[1, 1].set_title("(d) 包络 PDF（模型）")
    ax[1, 1].grid(alpha=0.3)

    fig.suptitle("Fig. 10 的 (D,U) 版：描述函数与极限环")
    fig.tight_layout()
    return _save(fig, "fig10_DU_describing.png")


# ---------------------------------------------------------------- Fig. 11
def fig11():
    Dg = np.arange(50.0, 120.01, 5.0)
    Ug = np.arange(10.0, 30.01, 1.0)
    A = np.full((Dg.size, Ug.size), np.nan)
    B = np.full((Dg.size, Ug.size), np.nan)
    P = np.full((Dg.size, Ug.size), np.nan)
    for j, U in enumerate(Ug):
        guess = None
        for i, D in enumerate(Dg):
            p = paper_D(D, U)
            g0, _, _ = mc.paper_growth(p)
            if g0 <= 0.0:
                guess = None
                continue
            r = cf.solve_slowflow(p, guess)
            if r is not None:
                A[i, j], B[i, j], P[i, j] = r["A"], r["B"], r["phi"]
                guess = (r["A"], r["b"], r["phi"])

    fig = plt.figure(figsize=(13.6, 8.4))
    gs = fig.add_gridspec(2, 3, hspace=0.36, wspace=0.32)

    axa = fig.add_subplot(gs[0, 0])
    im = axa.pcolormesh(Ug, Dg, B, shading="auto", cmap="viridis")
    fig.colorbar(im, ax=axa, label="B (Pa)")
    axa.set_xlabel("U (m/s)")
    axa.set_ylabel("D (mm)")
    axa.set_title("(a) 压力振幅 B(D,U)")

    axb = fig.add_subplot(gs[0, 1])
    im = axb.pcolormesh(Ug, Dg, A, shading="auto", cmap="magma")
    fig.colorbar(im, ax=axb, label="A (m/s)")
    axb.set_xlabel("U (m/s)")
    axb.set_ylabel("D (mm)")
    axb.set_title("(b) 声速振幅 A(D,U)")

    axc = fig.add_subplot(gs[0, 2])
    im = axc.pcolormesh(Ug, Dg, P, shading="auto", cmap="twilight")
    fig.colorbar(im, ax=axc, label=r"$\phi$ (rad)")
    axc.set_xlabel("U (m/s)")
    axc.set_ylabel("D (mm)")
    axc.set_title(r"(c) 相位差 $\phi(D,U)$")

    axd = fig.add_subplot(gs[1, 0])
    for U, col in zip(U_CUT, ["C0", "C1", "C2"]):
        j = int(np.argmin(np.abs(Ug - U)))
        axd.plot(Dg, B[:, j], "-o", ms=4, lw=1.5, color=col,
                 label="U=%.0f" % U)
    axd.set_xlabel("D (mm)")
    axd.set_ylabel("B (Pa)")
    axd.set_title("(d) 固定 U：B(D)")
    axd.legend(fontsize=8)
    axd.grid(alpha=0.3)

    axe = fig.add_subplot(gs[1, 1])
    for U, col in zip(U_CUT, ["C0", "C1", "C2"]):
        j = int(np.argmin(np.abs(Ug - U)))
        axe.plot(Dg, P[:, j], "-o", ms=4, lw=1.5, color=col,
                 label="U=%.0f" % U)
    axe.axhline(-np.pi / 2, color="k", ls="--", lw=1.0,
                label=r"$-\pi/2$")
    axe.set_xlabel("D (mm)")
    axe.set_ylabel(r"$\phi$ (rad)")
    axe.set_title(r"(e) 固定 U：$\phi(D)$")
    axe.legend(fontsize=8)
    axe.grid(alpha=0.3)

    axf = fig.add_subplot(gs[1, 2])
    ok = np.isfinite(B)
    axf.scatter(B[ok], P[ok], s=7, c="C0", alpha=0.6)
    axf.set_xlabel("B (Pa)")
    axf.set_ylabel(r"$\phi$ (rad)")
    axf.set_title("(f) 极限环相位")
    axf.grid(alpha=0.3)

    fig.suptitle("Fig. 11 的 (D,U) 版：慢流方程定常极限环")
    return _save(fig, "fig11_DU_limitmap.png")


# ---------------------------------------------------------------- Fig. 15
def fig15():
    Dg = np.arange(50.0, 120.01, 2.0)
    Ug = np.arange(10.0, 30.01, 0.5)
    GR = np.full((Dg.size, Ug.size), np.nan)
    for i, D in enumerate(Dg):
        for j, U in enumerate(Ug):
            GR[i, j] = _lam(paper_D(D, U)).real

    sig_nu = 30.0
    tau = 0.05
    fig = plt.figure(figsize=(13.4, 4.0))
    gs = fig.add_gridspec(1, 3, wspace=0.34)

    axa = fig.add_subplot(gs[0, 0])
    vmax = np.nanpercentile(np.abs(GR), 99)
    im = axa.pcolormesh(Ug, Dg, GR, shading="auto", cmap="RdBu_r",
                        vmin=-vmax, vmax=vmax)
    axa.contour(Ug, Dg, np.abs(GR), levels=[sig_nu], colors="k",
                linewidths=1.1)
    fig.colorbar(im, ax=axa, label=r"$\bar\nu=\mathrm{Re}\,\lambda$")
    axa.set_xlabel("U (m/s)")
    axa.set_ylabel("D (mm)")
    axa.set_title(r"(a) 增长率（黑线 $|\bar\nu|=\sigma_\nu$）")

    axb = fig.add_subplot(gs[0, 1])
    x = np.abs(GR) / sig_nu
    y = np.abs(GR) * tau
    axb.scatter(x.ravel(), y.ravel(), s=8, c="C0", alpha=0.6)
    axb.axvline(1.0, color="k", ls="--", lw=1.0)
    axb.axhline(1.0, color="k", ls="--", lw=1.0)
    axb.set_xscale("log")
    axb.set_yscale("log")
    axb.set_xlabel(r"$|\bar\nu|/\sigma_\nu$")
    axb.set_ylabel(r"$|\bar\nu|\tau$")
    axb.set_title(r"(b) 间歇性判据平面（$\sigma_\nu=30$, $\tau=0.05$）")
    axb.grid(alpha=0.3, which="both")

    axc = fig.add_subplot(gs[0, 2])
    cases = [(50, 15), (50, 20), (50, 25), (60, 15), (60, 20)]
    for D, U in cases:
        nu = _lam(paper_D(D, U)).real
        _, eta = cf._vdp_amp_pdf(nu, sig_nu, tau, seed=int(D + U))
        axc.hist(eta, bins=60, range=(-200, 200), density=True,
                 histtype="step", lw=1.2,
                 label="D=%.0f,U=%.0f" % (D, U))
    axc.set_xlim(-200, 200)
    axc.set_yticks([])
    axc.set_xlabel(r"$\eta$")
    axc.set_title(r"(c) 选定工况的 $\mathcal{P}(\eta)$")
    axc.legend(fontsize=6)

    fig.suptitle("Fig. 15 的 (D,U) 版：局部增长率与间歇判据", y=1.02)
    fig.subplots_adjust(top=0.80)
    return _save(fig, "fig15_DU_intermittency.png")


# ---------------------------------------------------------------- 主程序
def main():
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
