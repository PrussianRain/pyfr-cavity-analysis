# -*- coding: utf-8 -*-
"""在 Liu 工况上做 Q 扫描：高 Q 腔体对自激频率的牵引。

Liu 基准（D=120 mm, L=W=80 mm, c=340.3, f_e=585 Hz, kappa=0.61）：
    f_a = U / [L (M + 1/kappa)]
    R_d = f_e / f_a
    n_p = round(R_d)
    gamma = n_p/R_d - 1
    f_np = f_a (n_p - gamma)

这里固定 U = 20 m/s（n_p=4，f_np≈587.9 Hz，很接近 f_e），
使用该模态的 St_s/phi（Liu 表），只改变 Q：
    Q = 5 … 300
    G = G_crit(n=4) * (1 + eps)
输出：
    Q_sweep_Liu.csv
    Q_sweep_Liu.png

注意：Liu 的 Q 是逐模态拟合值（n=4 时约 10）；这里扫 Q 是
灵敏度分析，不是重新拟合 Liu。
"""
import os

import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams.update({
    "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
    "axes.unicode_minus": False,
})
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import root

import model_core as mc

C = 340.3
L = 0.080
W = 0.080
KAPPA = 0.61
FE = 585.0
RHO = 1.2
U_FIX = 20.0
EPS = 0.10
Q0 = 10.0                  # Liu n=4 的拟合 Q（参考）

# n_p: (Q0, St_s, phi_r = phi_e [deg])
MODE = {
    3: (7.5704, 1.8725, 6.782),
    4: (10.0000, 2.4314, 14.220),
    5: (10.0000, 3.0327, 18.308),
    6: (10.0000, 3.5260, 58.930),
}


def liu_target(U):
    M = U / C
    fa = U / (L * (M + 1.0 / KAPPA))
    Rd = FE / fa
    n = int(round(Rd))
    gamma = n / Rd - 1.0
    fnp = fa * (n - gamma)
    return n, fa, Rd, gamma, fnp


def _wrap(x):
    return (x + 0.5) % 1.0 - 0.5


def _param(Q, U, St_s, phi, n_branch):
    p = mc.delayed_params(
        f_e=FE, Q=Q, U=U, c=C, L=L, W=W, kappa=KAPPA,
        St_s=St_s, rho=RHO, sigma_s=-50.0, beta_s=1.0e-2,
        phi_r=phi, phi_e=phi,
    )
    G, gc = mc.auto_gain(p, n=n_branch, eps=EPS)
    p["G"] = G
    p["K_r"] = G / p["K_e"] if p["K_e"] else 0.0
    return p, G, gc


def _root_near(p, f0, g0=0.1):
    def fun(z):
        lam = z[0] + 1j * z[1]
        val = mc.delayed_C(lam, p)
        s = max(abs(mc.delayed_C(1j * z[1], p)), 1e-300)
        return np.array([val.real / s, val.imag / s])

    for g in (g0, 0.0, -1.0, 1.0, -5.0):
        sol = root(fun, np.array([g, 2.0 * np.pi * f0]),
                   method="hybr", tol=1e-11)
        if not sol.success:
            continue
        z = sol.x[0] + 1j * sol.x[1]
        if z.imag <= 0:
            continue
        s0 = max(abs(mc.delayed_C(1j * z.imag, p)), 1e-300)
        if abs(mc.delayed_C(z, p)) / s0 < 1e-6:
            return z
    return None


def main():
    n0, fa, Rd, gamma, fnp = liu_target(U_FIX)
    if n0 not in MODE:
        raise RuntimeError("U=%.1f -> n=%d 不在 Liu 模态表" % (U_FIX, n0))
    _, St_s, phi_deg = MODE[n0]
    phi = np.deg2rad(phi_deg)
    print("Liu U=%.1f m/s: n=%d, f_a=%.2f, R_d=%.3f, gamma=%.4f, "
          "f_np=%.2f Hz, St_s=%.4f, phi=%.2f deg"
          % (U_FIX, n0, fa, Rd, gamma, fnp, St_s, phi_deg))

    Qs = np.geomspace(5.0, 300.0, 40)
    rows = []
    for Q in Qs:
        p, G, gc = _param(Q, U_FIX, St_s, phi, n0)
        tau = p["tau_e"] + p["tau_r"]
        zc = _root_near(p, gc["f"])
        rs = [z for z in mc.delayed_roots(p, nscan=3500)
              if z.imag > 0 and np.isfinite(z.real)]
        if zc is not None:
            rs.append(zc)
        uniq = []
        for z in rs:
            if all(abs(z - q) > 1e-3 * max(1.0, abs(z)) for q in uniq):
                uniq.append(z)
        if not uniq:
            rows.append((Q, G, gc["f"], np.nan, np.nan, np.nan, np.nan,
                         np.nan))
            continue
        dom = max(uniq, key=lambda z: z.real)
        fc = (zc.imag / (2 * np.pi)) if zc is not None else np.nan
        gcav = zc.real if zc is not None else np.nan
        fd = dom.imag / (2 * np.pi)
        gdom = dom.real
        alpha = _wrap(n0 - fc * tau) if np.isfinite(fc) else np.nan
        rows.append((Q, G, gc["f"], fc, gcav, fd, gdom, alpha))
        print("Q=%7.2f  f_cav=%7.2f  g_cav=%8.3f  f_dom=%7.2f  "
              "g_dom=%8.3f  alpha=%+.3f"
              % (Q, fc, gcav, fd, gdom, alpha))

    arr = np.array(rows, float)
    here = os.path.dirname(os.path.abspath(__file__))
    np.savetxt(os.path.join(here, "Q_sweep_Liu.csv"), arr, delimiter=",",
               header="Q,G,f_crit,f_cav,growth_cav,f_dom,growth_dom,alpha",
               comments="")

    Q = arr[:, 0]
    fc = arr[:, 3]
    gcav = arr[:, 4]
    fd = arr[:, 5]
    gdom = arr[:, 6]
    alpha = arr[:, 7]

    fig, axs = plt.subplots(2, 2, figsize=(11, 8))
    ax = axs[0, 0]
    ax.semilogx(Q, fc, "o-", ms=3, color="#1f5fa8",
                label="cavity branch n=%d" % n0)
    ax.semilogx(Q, fd, "s--", ms=3, color="#b3402a", label="dominant")
    ax.axhline(FE, color="k", lw=0.8, ls=":", label="f_e=%.0f Hz" % FE)
    ax.axhline(fnp, color="#2ca02c", lw=0.8, ls="--",
               label="Liu f_np=%.1f Hz" % fnp)
    ax.axvline(Q0, color="0.5", lw=0.8, ls="--")
    ax.text(Q0, ax.get_ylim()[0], " Q0=%.1f" % Q0, rotation=90,
            va="bottom", fontsize=8)
    ax.set_xlabel("Q")
    ax.set_ylabel("frequency (Hz)")
    ax.set_title("Liu U=%.1f m/s：f(Q)" % U_FIX)
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=8)

    ax = axs[0, 1]
    ax.semilogx(Q, gcav, "o-", ms=3, color="#1f5fa8",
                label="cavity growth")
    ax.semilogx(Q, gdom, "s--", ms=3, color="#b3402a", label="dominant")
    ax.axhline(0.0, color="0.4", lw=0.8)
    ax.axvline(Q0, color="0.5", lw=0.8, ls="--")
    ax.set_xlabel("Q")
    ax.set_ylabel("Re(λ) (1/s)")
    ax.set_title("growth(Q)")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=8)

    ax = axs[1, 0]
    m = np.isfinite(fc)
    ax.loglog(1.0 / Q[m], np.abs(fc[m] - FE) + 1e-9, "o", ms=4,
              color="#2ca02c")
    if m.sum() > 4:
        coef = np.polyfit(1.0 / Q[m], np.abs(fc[m] - FE), 1)
        xx = np.linspace(0, 1.0 / Q.min(), 50)
        ax.loglog(xx, np.abs(np.polyval(coef, xx)) + 1e-9, "k--",
                  lw=1, label="linear fit")
    ax.set_xlabel("1/Q")
    ax.set_ylabel("|f_cav - f_e| (Hz)")
    ax.set_title("高 Q 牵引：偏差 ~ 1/Q")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=8)

    ax = axs[1, 1]
    ax.semilogx(Q, alpha, "o-", ms=3, color="#9467bd")
    ax.axhline(0.0, color="0.4", lw=0.8)
    ax.axvline(Q0, color="0.5", lw=0.8, ls="--")
    ax.set_xlabel("Q")
    ax.set_ylabel("alpha_model = n - R_d")
    ax.set_title("等效相位延迟 alpha(Q)")
    ax.grid(alpha=0.3, which="both")

    fig.suptitle("Liu 工况 Q 扫描：D=120 mm, L=W=80 mm, "
                 "f_e=585 Hz, U=%.1f m/s, n=%d"
                 % (U_FIX, n0))
    fig.tight_layout()
    fig.savefig(os.path.join(here, "Q_sweep_Liu.png"), dpi=160)
    print("saved:", os.path.join(here, "Q_sweep_Liu.png"))
    print("saved:", os.path.join(here, "Q_sweep_Liu.csv"))
    print("Q=%.1f -> f=%.2f Hz; Q=%.1f -> f=%.2f Hz; f_e=%.1f"
          % (Q[0], fc[0], Q[-1], fc[-1], FE))


if __name__ == "__main__":
    main()
