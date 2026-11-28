# -*- coding: utf-8 -*-
"""Q 扫描分析：高 Q 腔体对自激频率的牵引与模态选择。

用法:
    python q_sweep_analysis.py

固定工况（可在 CASE 里改）：
    f_e = 554.9 Hz, L = 0.12 m, W = 0.03 m, U = 15 m/s,
    kappa = 0.6, St_s = 0.4, phi_r = phi_e = 0.1 rad,
    分支 n = 8（R_d = f_e/f_a ≈ 7.6）。

输出:
    Q_sweep.csv
    Q_sweep.png

读法:
  · f_cav(Q)：腔体分支（n=8）的主导根频率；高 Q 时趋近 f_e；
  · f_dom(Q)：所有分支中增长率最大的根；低 Q 时可能不是腔体分支；
  · growth：对应增长率；高 Q 时腔体分支胜出；
  · n_dom：主导分支的 Rossiter 阶数；Q 增大时锁定到 n=8；
  · |f_cav-f_e| ~ 1/Q：高 Q 牵引公式 δf/f_e ≈ Δφ/(2Q)。

注意：kappa、St_s、phi 是示意值；定量结论请换成你的
Alpha/Howe/MPT 提取值。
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

CASE = dict(
    f_e=554.9, L=0.12, W=0.03, U=15.0, c=343.0,
    kappa=0.60, St_s=0.40, phi=0.10,
    rho=1.2, sigma_s=-50.0, beta_s=1.0e-2,
    n_branch=8, eps=0.10,
)

Q_MIN, Q_MAX, NQ = 5.0, 500.0, 48


def _param(Q, case):
    p = mc.delayed_params(
        f_e=case["f_e"], Q=Q, U=case["U"], c=case["c"],
        L=case["L"], W=case["W"], kappa=case["kappa"],
        St_s=case["St_s"], rho=case["rho"],
        sigma_s=case["sigma_s"], beta_s=case["beta_s"],
        phi_r=case["phi"], phi_e=case["phi"],
    )
    G, gc = mc.auto_gain(p, n=case["n_branch"], eps=case["eps"])
    p["G"] = G
    p["K_r"] = G / p["K_e"] if p["K_e"] else 0.0
    return p, G, gc


def _root_near(p, f0, g0=0.1):
    """在 f0 附近直接解闭环特征方程（高 Q 时扫描法可能漏根）。"""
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


def _wrap(x):
    return (x + 0.5) % 1.0 - 0.5


def main():
    case = CASE
    Qs = np.geomspace(Q_MIN, Q_MAX, NQ)
    rows = []
    for Q in Qs:
        p, G, gc = _param(Q, case)
        tau = p["tau_e"] + p["tau_r"]
        # 腔体分支：从临界频率附近直接解根
        zc = _root_near(p, gc["f"])
        # 所有根：用于判断是否有更低频分支更不稳定
        rs = [z for z in mc.delayed_roots(p, nscan=2500)
              if z.imag > 0 and np.isfinite(z.real)]
        if zc is not None:
            rs.append(zc)
        # 去重
        uniq = []
        for z in rs:
            if all(abs(z - q) > 1e-3 * max(1.0, abs(z)) for q in uniq):
                uniq.append(z)
        rs = uniq
        if not rs:
            rows.append((Q, G, gc["f"], np.nan, np.nan, np.nan, np.nan,
                         np.nan, np.nan))
            continue
        dom = max(rs, key=lambda z: z.real)
        fc = zc.imag / (2 * np.pi) if zc is not None else np.nan
        gcav = zc.real if zc is not None else np.nan
        fd = dom.imag / (2 * np.pi)
        gdom = dom.real
        n_cav = int(round(fc * tau)) if np.isfinite(fc) else 0
        n_dom = int(round(fd * tau))
        alpha_cav = _wrap(n_cav - fc * tau) if np.isfinite(fc) else np.nan
        rows.append((Q, G, gc["f"], fc, gcav, fd, gdom,
                     n_cav, n_dom))
        print("Q=%7.2f  f_cav=%7.2f  g_cav=%8.2f  f_dom=%7.2f  "
              "g_dom=%8.2f  n_dom=%d"
              % (Q, fc, gcav, fd, gdom, n_dom))

    arr = np.array(rows, float)
    here = os.path.dirname(os.path.abspath(__file__))
    np.savetxt(os.path.join(here, "Q_sweep.csv"), arr, delimiter=",",
               header="Q,G,f_crit,f_cav,growth_cav,f_dom,growth_dom,"
                      "n_cav,n_dom", comments="")

    Q = arr[:, 0]
    fc = arr[:, 3]
    gcav = arr[:, 4]
    fd = arr[:, 5]
    gdom = arr[:, 6]
    ndom = arr[:, 8]

    # 主导分支切换到腔体分支的 Q
    cav_sel = np.abs(fd - case["f_e"]) < 0.05 * case["f_e"]
    switch_Q = np.nan
    for i in range(1, len(Q)):
        if cav_sel[i] and not cav_sel[i - 1]:
            switch_Q = Q[i]
            break

    fig, axs = plt.subplots(2, 2, figsize=(11, 8))
    ax = axs[0, 0]
    ax.semilogx(Q, fc, "o-", ms=3, color="#1f5fa8", label="cavity branch n=8")
    ax.semilogx(Q, fd, "s--", ms=3, color="#b3402a", label="dominant root")
    ax.axhline(case["f_e"], color="k", lw=0.8, ls=":",
               label="f_e = %.1f Hz" % case["f_e"])
    if np.isfinite(switch_Q):
        ax.axvline(switch_Q, color="0.5", lw=0.8, ls="--")
        ax.text(switch_Q, ax.get_ylim()[0], " switch Q≈%.0f" % switch_Q,
                rotation=90, va="bottom", fontsize=8)
    ax.set_xlabel("Q")
    ax.set_ylabel("frequency (Hz)")
    ax.set_title("f(Q)：腔体牵引与主导模态")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=8)

    ax = axs[0, 1]
    ax.semilogx(Q, gcav, "o-", ms=3, color="#1f5fa8", label="cavity growth")
    ax.semilogx(Q, gdom, "s--", ms=3, color="#b3402a", label="dominant growth")
    ax.axhline(0.0, color="0.4", lw=0.8)
    ax.set_xlabel("Q")
    ax.set_ylabel("Re(λ) (1/s)")
    ax.set_title("growth(Q)")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=8)

    ax = axs[1, 0]
    m = np.isfinite(fc)
    ax.loglog(1.0 / Q[m], np.abs(fc[m] - case["f_e"]) + 1e-9,
              "o", ms=4, color="#2ca02c")
    if m.sum() > 4:
        coef = np.polyfit(1.0 / Q[m], np.abs(fc[m] - case["f_e"]),
                          1)
        xx = np.linspace(0, 1.0 / Q_MIN, 50)
        ax.loglog(xx, np.abs(np.polyval(coef, xx)) + 1e-9, "k--",
                  lw=1, label="linear fit")
    ax.set_xlabel("1/Q")
    ax.set_ylabel("|f_cav - f_e| (Hz)")
    ax.set_title("高 Q 牵引：偏差 ~ 1/Q")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=8)

    ax = axs[1, 1]
    ax.semilogx(Q, ndom, "o-", ms=3, color="#9467bd")
    ax.axhline(case["n_branch"], color="k", lw=0.8, ls=":")
    ax.set_xlabel("Q")
    ax.set_ylabel("dominant branch n")
    ax.set_title("模态选择：Q 增大锁定到 n=%d" % case["n_branch"])
    ax.grid(alpha=0.3, which="both")

    fig.suptitle("Q sweep: f_e=%.1f Hz, U=%.1f m/s, L=%.0f mm, "
                 "kappa=%.2f, St_s=%.2f"
                 % (case["f_e"], case["U"], case["L"] * 1e3,
                    case["kappa"], case["St_s"]))
    fig.tight_layout()
    fig.savefig(os.path.join(here, "Q_sweep.png"), dpi=160)
    print("saved:", os.path.join(here, "Q_sweep.png"))
    print("saved:", os.path.join(here, "Q_sweep.csv"))
    if np.isfinite(switch_Q):
        print("dominant -> cavity branch around Q ≈ %.1f" % switch_Q)
    print("f_cav: Q=%.0f -> %.2f Hz, Q=%.0f -> %.2f Hz"
          % (Q[0], fc[0], Q[-1], fc[-1]))


if __name__ == "__main__":
    main()
