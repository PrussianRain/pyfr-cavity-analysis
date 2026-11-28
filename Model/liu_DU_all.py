# -*- coding: utf-8 -*-
"""用 Liu 约束参数画 Claire 同款 (D,U) 图。

约束
----
1. 逐模态参数来自 Liu 2023（D=120 mm, L=W=80 mm）：
     n: (Q, St_s, phi_r=phi_e [deg])
     3: (7.5704, 1.8725, 6.782)
     4: (10.000, 2.4314, 14.220)
     5: (10.000, 3.0327, 18.308)
     6: (10.000, 3.5260, 58.930)
2. 模态选择用 Rossiter：n_p=round(f_e/f_a)，
   f_a=U/[L(M+1/kappa)]，kappa=kappa(D)。
3. 物理增益 G(U) 由 D=120 mm 的 Liu 工况标定：
   G(U)=Gcrit(D=120,U)*(1+eps)，eps=0.10。
   其他 D 用同一个 G(U)，只改 f_e(D)、kappa(D)。
4. 幅值闭合用 Stuart-Landau 描述函数：
   G_eff(|p|)=G(U)/[1+(|p|/A_s)^2],  A_s=150 Pa。

输出：depth_out/LIU/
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
from scipy.optimize import root
from scipy.interpolate import RectBivariateSpline, griddata

import model_core as mc
import claire_figs as cf
from q_sweep_core import (DEPTH_TABLE, LIU_MODE, liu_target,
                          depth_case, _param)

TWOPI = 2.0 * np.pi
C = 340.3
L = 0.080
W = 0.080
FE_REF = 585.0
KAP_REF = 0.61
EPS = 0.10
AS = 150.0
BMAX = 400.0
SIG_NU = 30.0
TAU_N = 0.5

# 计算网格（加密）与显示网格（插值）
DG = np.arange(50.0, 120.01, 2.5)
UG = np.arange(10.0, 30.01, 0.5)
DD = np.arange(50.0, 120.01, 0.5)
UD = np.arange(10.0, 30.01, 0.1)

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "depth_out", "LIU")


def nearest_n(n):
    return n if n in LIU_MODE else min(LIU_MODE, key=lambda q: abs(q - n))


def mode_params(n):
    return LIU_MODE[nearest_n(n)]


def case_of(D, f_e):
    cse = depth_case(D, use_exp=True)
    return dict(name="D=%g" % D, f_e=float(f_e), L=L, W=W, c=C,
                kappa=float(cse["kappa"]), U=20.0, St_s=0.4,
                phi_deg=0.0, Q0=10.0, use_liu=True, D=D)


def n_for(U, f_e, kap):
    return liu_target(U, f_e, L, C, kap)[0]


def gphys(U):
    """D=120 mm 的 Liu 工况标定的物理增益 G(U)。"""
    n = nearest_n(n_for(U, FE_REF, KAP_REF))
    Q, St, ph = mode_params(n)
    cse = case_of(120.0, FE_REF)
    p, G, gc = _param(Q, U, cse, St, np.deg2rad(ph), n, EPS)
    return G


_GP = {}


def Gp(U):
    if U not in _GP:
        _GP[U] = gphys(U)
    return _GP[U]


def base(D, U):
    cse = depth_case(D, use_exp=True)
    fe = cse["f_e"]
    kap = cse["kappa"]
    n = nearest_n(n_for(U, fe, kap))
    Q, St, ph = mode_params(n)
    c = case_of(D, fe)
    p, G, gc = _param(Q, U, c, St, np.deg2rad(ph), n, EPS)
    return p, n, fe, kap, G / (1.0 + EPS), gc


def fixed(D, U):
    p, n, fe, kap, Gc, gc = base(D, U)
    p = dict(p)
    p["G"] = Gp(U)
    p["K_r"] = p["G"] / p["K_e"] if p["K_e"] else 0.0
    return p, fe, gc


def root_near(p, fe, nscan=900):
    rs = [z for z in mc.delayed_roots(p, nscan=nscan)
          if z.imag > 0 and np.isfinite(z.real)]
    if not rs:
        return None
    return min(rs, key=lambda z: abs(z.imag / TWOPI - fe))


def track_root(p, z0):
    def fun(z):
        lam = z[0] + 1j * z[1]
        val = mc.delayed_C(lam, p)
        s = max(abs(mc.delayed_C(1j * z[1], p)), 1e-300)
        return np.array([val.real / s, val.imag / s])
    sol = root(fun, [z0.real, z0.imag], method="hybr", tol=1e-11)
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


def _fill(M):
    """用最近邻补齐 NaN，便于插值。"""
    M = np.asarray(M, float)
    ok = np.isfinite(M)
    if ok.all():
        return M
    if not ok.any():
        return M
    pts = np.array([(d, u) for i, d in enumerate(DG)
                    for j, u in enumerate(UG) if ok[i, j]])
    val = M[ok]
    dd, uu = np.meshgrid(DG, UG, indexing="ij")
    return griddata(pts, val, (dd, uu), method="nearest")


def dense(M, method="cubic"):
    """把计算网格 (DG,UG) 插值到显示网格 (DD,UD)。"""
    Mi = _fill(M)
    ddd, uuu = np.meshgrid(DD, UD, indexing="ij")
    if method == "nearest":
        pts = np.array([(d, u) for i, d in enumerate(DG)
                        for j, u in enumerate(UG)])
        val = Mi.ravel()
        Md = griddata(pts, val, (ddd, uuu), method="nearest")
    else:
        # 双线性插值，避免双三次在模态跳变处过冲
        spl = RectBivariateSpline(DG, UG, Mi, kx=1, ky=1)
        Md = spl(DD, UD)
    return UD, DD, Md


_MAPS = None


def maps():
    global _MAPS
    if _MAPS is not None:
        return _MAPS
    nd, nu = DG.size, UG.size
    GR = np.full((nd, nu), np.nan)
    FR = np.full((nd, nu), np.nan)
    GC = np.full((nd, nu), np.nan)
    BS = np.full((nd, nu), np.nan)
    PH = np.full((nd, nu), np.nan)
    NN = np.full((nd, nu), np.nan)
    for i, D in enumerate(DG):
        for j, U in enumerate(UG):
            p, n, fe, kap, Gc, gc = base(D, U)
            GC[i, j] = Gc
            NN[i, j] = n
            bs = min(AS * np.sqrt(max(Gp(U) / Gc - 1.0, 0.0)), BMAX)
            BS[i, j] = bs
            om = TWOPI * gc["f"] if gc else TWOPI * fe
            Hc = 1.0 / ((1j * om) ** 2 + (TWOPI * fe / (p["Q"]))
                        * (1j * om) + (TWOPI * fe) ** 2)
            PH[i, j] = float(np.angle(Hc))
            q, _, gcf = fixed(D, U)
            z = root_near(q, gcf["f"] if gcf else fe)
            if z is not None:
                GR[i, j] = z.real
                FR[i, j] = z.imag / TWOPI
    _MAPS = (GR, FR, GC, BS, PH, NN)
    return _MAPS


def _zcurve(p, U, fe):
    lam = 1j * TWOPI * np.linspace(400.0, 900.0, 601)
    Hs = 1.0 / (lam - p["sigma_s"] - 1j * p["omega_s"])
    delay = np.exp(-lam * p["tau"])
    Z = 1.0 / (0.5 * p["omega_e"]
               * np.exp(1j * (p["phi_r"] + p["phi_e"])) * delay * Hs)
    return Z


# ---------------------------------------------------------------- Fig. 6
def fig06():
    f = np.linspace(400.0, 900.0, 601)
    w = TWOPI * f
    fig, ax = plt.subplots(2, 2, figsize=(11.0, 7.6))
    cols = plt.cm.viridis(np.linspace(0.05, 0.92, 5))
    for U, col in zip([10, 15, 20, 25, 30], cols):
        p, fe, gc = fixed(120.0, U)
        Z = _zcurve(p, U, fe)
        ax[0, 0].plot(f, Z.real, color=col, lw=1.5, label="U=%.0f" % U)
        ax[0, 1].plot(f, Z.imag, color=col, lw=1.5)
    ax[0, 0].axhline(0.0, color="0.4", ls="--", lw=1.0)
    ax[0, 0].set_ylabel(r"$\mathrm{Re}(\tilde Z)$")
    ax[0, 1].set_ylabel(r"$\mathrm{Im}(\tilde Z)$")
    ax[0, 0].set_title("(a) 模型等效开口阻抗（D=120 mm，Liu 参数）")
    ax[0, 1].set_title("(b) 模型等效开口阻抗虚部")
    ax[0, 0].legend(fontsize=7, ncol=2)

    for D, col in zip([50, 60, 70, 80, 100, 120],
                      plt.cm.YlOrBr(np.linspace(0.3, 0.95, 6))):
        cse = depth_case(D, use_exp=True)
        n = n_for(20.0, cse["f_e"], cse["kappa"])
        Q = mode_params(n)[0]
        we = TWOPI * cse["f_e"]
        x = w / we
        A = 1j * x / (1.0 - x ** 2 + 1j * x / Q)
        ax[1, 0].plot(f, np.abs(A), color=col, lw=1.5,
                      label="D=%.0f" % D)
        ax[1, 1].plot(f, np.angle(A, deg=True), color=col, lw=1.5)
    ax[1, 0].set_ylabel(r"$|\mathcal{A}|$")
    ax[1, 0].set_xlabel("f (Hz)")
    ax[1, 0].set_title("(c) 腔体比导纳模（Q 取 Liu 逐模态值）")
    ax[1, 0].legend(fontsize=7, ncol=2)
    ax[1, 1].set_ylabel(r"$\angle\mathcal{A}$ (deg)")
    ax[1, 1].set_xlabel("f (Hz)")
    ax[1, 1].set_title("(d) 腔体比导纳相位")
    for a in ax.ravel():
        a.grid(alpha=0.28)
    fig.suptitle("Fig. 6 同款：Liu 约束参数 + 两端口模型 (D,U)")
    fig.tight_layout()
    return _save(fig, "fig06_LIU_impedance.png")


# ---------------------------------------------------------------- Fig. 7
def fig07():
    GR, FR, GC, BS, PH, NN = maps()
    Ud, Dd, GRd = dense(GR, "cubic")
    _, _, FRd = dense(FR, "cubic")
    _, _, NNd = dense(NN, "nearest")

    fig = plt.figure(figsize=(13.8, 8.0))
    gs = fig.add_gridspec(2, 3, hspace=0.36, wspace=0.38)

    axa = fig.add_subplot(gs[0, 0])
    vmax = np.nanpercentile(np.abs(GR), 98)
    im = axa.pcolormesh(Ud, Dd, GRd, shading="auto", cmap="RdBu_r",
                        vmin=-vmax, vmax=vmax)
    axa.contour(Ud, Dd, GRd, levels=[0.0], colors="k", linewidths=1.4)
    axa.set_xlim(UG[0], UG[-1])
    fig.colorbar(im, ax=axa, label=r"$\mathrm{Re}\,\lambda$ (rad/s)")
    axa.set_xlabel("U (m/s)")
    axa.set_ylabel("D (mm)")
    axa.set_title("(a) 增长率（黑线 Re λ=0）")

    axc = fig.add_subplot(gs[0, 1])
    im = axc.pcolormesh(Ud, Dd, FRd, shading="auto", cmap="inferno")
    axc.contour(Ud, Dd, GRd, levels=[0.0], colors="w", linewidths=1.0)
    axc.set_xlim(UG[0], UG[-1])
    fig.colorbar(im, ax=axc, label=r"$f_{cav}$ (Hz)")
    axc.set_xlabel("U (m/s)")
    axc.set_ylabel("D (mm)")
    axc.set_title("(c) 声学分支频率")

    axb = fig.add_subplot(gs[1, 0])
    im = axb.pcolormesh(Ud, Dd, NNd, shading="auto", cmap="tab20b",
                        vmin=2.5, vmax=6.5)
    fig.colorbar(im, ax=axb, label=r"$n_p$",
                 ticks=np.arange(3, 7))
    axb.set_xlabel("U (m/s)")
    axb.set_ylabel("D (mm)")
    axb.set_title(r"(b) Liu 模态选择 $n_p(D,U)$")

    # 根轨迹 D=120
    D0 = 120.0
    Ug = np.arange(10.0, 30.01, 0.5)
    EV = []
    for U in Ug:
        q, fe, gcf = fixed(D0, U)
        ev = [z for z in mc.delayed_roots(q, nscan=900)
              if z.imag > 0 and np.isfinite(z.real)]
        ev.sort(key=lambda z: z.imag)
        EV.append(ev[:4])
    axd = fig.add_subplot(gs[1, 1])
    for k in range(4):
        xs, ys = [], []
        for j in range(Ug.size):
            if k < len(EV[j]):
                xs.append(Ug[j])
                ys.append(EV[j][k])
        if xs:
            axd.plot(xs, [z.imag / TWOPI for z in ys], lw=1.1,
                     color="0.25")
    axd.axhline(FE_REF, color="k", ls="--", lw=1.0,
                label=r"$f_e(D=120)$")
    axd.set_xlabel("U (m/s)")
    axd.set_ylabel(r"$f_{cav}$ (Hz)")
    axd.set_title("(d) D=120 mm：根轨迹频率")
    axd.legend(fontsize=7)

    axe = fig.add_subplot(gs[0, 2])
    for U in [14, 17, 20, 23, 26, 30]:
        q, fe, gcf = fixed(120.0, U)
        z = root_near(q, gcf["f"] if gcf else fe)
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

    axf = fig.add_subplot(gs[1, 2])
    ff = np.linspace(400.0, 900.0, 601)
    for U, col in zip([14, 20, 26, 30],
                      plt.cm.viridis(np.linspace(0.05, 0.92, 4))):
        p, fe, gc = fixed(120.0, U)
        lam = 1j * TWOPI * ff
        Hc = 1.0 / (lam ** 2 + (p["omega_e"] / p["Q"]) * lam
                    + p["omega_e"] ** 2)
        Hs = 1.0 / (lam - p["sigma_s"] - 1j * p["omega_s"])
        Lg = (0.5 * p["G"] * p["omega_e"] ** 3
              * np.exp(1j * (p["phi_r"] + p["phi_e"]))
              * np.exp(-lam * p["tau"]) * Hc * Hs)
        Hcl = Hc / (1.0 - Lg)
        sp = 20.0 * np.log10(np.maximum(np.abs(Hcl), 1e-30))
        axf.plot(ff, sp - np.median(sp) + 80, lw=1.2, color=col,
                 label="%.0f" % U)
    axf.set_xlabel("f (Hz)")
    axf.set_ylabel(r"$S_{pp}$ (dB, arbitrary)")
    axf.set_title("(f) D=120 mm 闭环谱")
    axf.set_ylim(60, 140)
    axf.legend(fontsize=6, ncol=2, title="U")
    axf.grid(alpha=0.3)

    fig.suptitle("Fig. 7 同款：Liu 约束参数，G(U) 由 D=120 mm 标定")
    return _save(fig, "fig07_LIU_stability.png")


# ---------------------------------------------------------------- Fig. 9
def fig09():
    fig, ax = plt.subplots(1, 5, figsize=(14.0, 3.6))
    Us = np.arange(14.0, 30.01, 0.5)
    Qs, Sts, phs = [], [], []
    for U in Us:
        n = n_for(U, FE_REF, KAP_REF)
        Q, St, ph = mode_params(n)
        Qs.append(Q)
        Sts.append(St)
        phs.append(ph)
    ax[0].plot(Us, Qs, lw=1.6, color="0.15")
    ax[0].set_xlabel("U (m/s)")
    ax[0].set_ylabel("Q(n)")
    ax[0].set_title("(a) Liu 逐模态 Q")

    ax[1].plot(Us, Sts, lw=1.6, color="0.15")
    ax[1].set_xlabel("U (m/s)")
    ax[1].set_ylabel("St_s(n)")
    ax[1].set_title("(b) Liu 逐模态 St_s")

    ax[2].plot(Us, phs, lw=1.6, color="0.15")
    ax[2].set_xlabel("U (m/s)")
    ax[2].set_ylabel("phi (deg)")
    ax[2].set_title("(c) Liu 逐模态 phi")

    GR, FR, GC, BS, PH, NN = maps()
    Ud, Dd, GCd = dense(GC, "cubic")
    im = ax[3].pcolormesh(Ud, Dd, GCd, shading="auto", cmap="viridis")
    fig.colorbar(im, ax=ax[3], label=r"$G_{crit}$")
    ax[3].set_xlabel("U (m/s)")
    ax[3].set_ylabel("D (mm)")
    ax[3].set_title("(d) 临界增益")

    Ds = np.linspace(50, 120, 200)
    fe = np.array([depth_case(D, use_exp=True)["f_e"] for D in Ds])
    ax[4].plot(Ds, fe, lw=1.8, color="0.15")
    ax[4].set_xlabel("D (mm)")
    ax[4].set_ylabel(r"$f_e$ (Hz)")
    ax[4].set_title(r"(e) $f_e(D)$")
    for a in ax:
        a.grid(alpha=0.3)
    fig.suptitle("Fig. 9 同款：Liu 约束参数")
    fig.tight_layout()
    return _save(fig, "fig09_LIU_params.png")


# ---------------------------------------------------------------- Fig. 10
def fig10():
    GR, FR, GC, BS, PH, NN = maps()
    fig, ax = plt.subplots(2, 2, figsize=(11.0, 7.2))
    cases = [(120.0, 30.0), (80.0, 25.0)]
    for k, ((D, U), col) in enumerate(zip(cases, ["C3", "C0"])):
        p, n, fe, kap, Gc, gc = base(D, U)
        amps = np.linspace(0.0, 500.0, 101)
        gs, fs = [], []
        zprev = None
        for A in amps:
            q = dict(p)
            q["G"] = Gp(U) / (1.0 + (A / AS) ** 2)
            q["K_r"] = q["G"] / q["K_e"] if q["K_e"] else 0.0
            f0 = gc["f"] if gc else fe
            if zprev is None:
                z = root_near(q, f0, nscan=700)
            else:
                z = track_root(q, zprev) or root_near(q, f0, nscan=700)
            if z is not None:
                zprev = z
            gs.append(z.real if z is not None else np.nan)
            fs.append(z.imag / TWOPI if z is not None else np.nan)
        ax[0, 0].plot(amps, gs, lw=1.6, color=col,
                      label="D=%.0f, U=%.0f" % (D, U))
        ax[0, 1].plot(amps, fs, lw=1.6, color=col,
                      label="D=%.0f, U=%.0f" % (D, U))
        b = min(AS * np.sqrt(max(Gp(U) / Gc - 1.0, 0.0)), BMAX)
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
    Ud, Dd, BSd = dense(BS, "cubic")
    im = axb.pcolormesh(Ud, Dd, BSd, shading="auto", cmap="viridis",
                        vmin=0.0, vmax=BMAX)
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

    fig.suptitle("Fig. 10 同款：Liu 约束参数 + Stuart–Landau"
                 "（A_s=%.0f Pa）" % AS)
    fig.tight_layout()
    return _save(fig, "fig10_LIU_describing.png")


# ---------------------------------------------------------------- Fig. 11
def fig11():
    GR, FR, GC, BS, PH, NN = maps()
    Ud, Dd, BSd = dense(BS, "cubic")
    AAd = BSd / (1.2 * C)
    _, _, PHd = dense(PH, "cubic")
    fig = plt.figure(figsize=(13.6, 8.4))
    gs = fig.add_gridspec(2, 3, hspace=0.36, wspace=0.32)

    axa = fig.add_subplot(gs[0, 0])
    im = axa.pcolormesh(Ud, Dd, BSd, shading="auto", cmap="viridis",
                        vmin=0.0, vmax=BMAX)
    fig.colorbar(im, ax=axa, label="B (Pa)")
    axa.set_xlabel("U (m/s)")
    axa.set_ylabel("D (mm)")
    axa.set_title("(a) 压力振幅 B(D,U)")

    axb = fig.add_subplot(gs[0, 1])
    im = axb.pcolormesh(Ud, Dd, AAd, shading="auto", cmap="magma")
    fig.colorbar(im, ax=axb, label="A (m/s)")
    axb.set_xlabel("U (m/s)")
    axb.set_ylabel("D (mm)")
    axb.set_title("(b) 声速振幅 A=B/(ρc)")

    axc = fig.add_subplot(gs[0, 2])
    im = axc.pcolormesh(Ud, Dd, PHd, shading="auto", cmap="twilight")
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

    fig.suptitle("Fig. 11 同款：Liu 约束参数极限环地图")
    return _save(fig, "fig11_LIU_limitmap.png")


# ---------------------------------------------------------------- Fig. 15
def fig15():
    GR, FR, GC, BS, PH, NN = maps()
    fig = plt.figure(figsize=(13.4, 4.0))
    gs = fig.add_gridspec(1, 3, wspace=0.34)

    axa = fig.add_subplot(gs[0, 0])
    Ud, Dd, GRd = dense(GR, "cubic")
    vmax = np.nanpercentile(np.abs(GR), 98)
    im = axa.pcolormesh(Ud, Dd, GRd, shading="auto", cmap="RdBu_r",
                        vmin=-vmax, vmax=vmax)
    axa.contour(Ud, Dd, np.abs(GRd), levels=[SIG_NU], colors="k",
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
    cases = [(120, 14), (120, 20), (120, 26), (80, 20), (50, 20)]
    for D, U in cases:
        i = int(np.argmin(np.abs(DG - D)))
        j = int(np.argmin(np.abs(UG - U)))
        nu = GR[i, j]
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

    fig.suptitle("Fig. 15 同款：Liu 约束参数下的 Re λ(D,U) 与间歇判据",
                 y=1.02)
    fig.subplots_adjust(top=0.80)
    return _save(fig, "fig15_LIU_intermittency.png")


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
