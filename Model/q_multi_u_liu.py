# -*- coding: utf-8 -*-
"""Liu 工况：多个 Q 取值的 U 扫描曲线。

固定 Liu 基准：
    D=120 mm, L=W=80 mm, c=340.3 m/s, f_e=585 Hz, kappa=0.61
    U=14..30 m/s
    n_p = round(f_e/f_a), 逐模态 St_s/phi 来自 Liu 表
对每个 Q ∈ Q_LIST：
    - 用第 n_p 模态的 St_s、phi；
    - G = G_crit(n_p)*(1+eps)；
    - 解闭环特征方程，取主导根频率 f_dom；
    - 同时记录腔体分支（n_p）的 f_cav。
输出：
    Q_multi_U_Liu.csv
    Q_multi_U_Liu.png

注意：Q 是逐模态拟合值的灵敏度变量；Liu 的 Q0 约为
n=3:7.57, n=4/5/6:10。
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
EPS = 0.10

Q_LIST = [5.0, 10.0, 20.0, 50.0, 100.0, 300.0]
U = np.arange(14.0, 30.01, 0.5)

# n_p: (Q0, St_s, phi_r = phi_e [deg])
MODE = {
    3: (7.5704, 1.8725, 6.782),
    4: (10.0000, 2.4314, 14.220),
    5: (10.0000, 3.0327, 18.308),
    6: (10.0000, 3.5260, 58.930),
}


def liu_target(u):
    M = u / C
    fa = u / (L * (M + 1.0 / KAPPA))
    Rd = FE / fa
    n = int(round(Rd))
    gamma = n / Rd - 1.0
    fnp = fa * (n - gamma)
    return n, fa, Rd, gamma, fnp


def _param(u, Q, St_s, phi, n_branch):
    p = mc.delayed_params(
        f_e=FE, Q=Q, U=u, c=C, L=L, W=W, kappa=KAPPA,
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


def _broken(u, y, n):
    """在模态阶数变化处插入 NaN，避免跨分支画斜线。"""
    u = np.asarray(u, float)
    y = np.asarray(y, float)
    n = np.asarray(n, float)
    order = np.argsort(u)
    u, y, n = u[order], y[order], n[order]
    uu, yy = [], []
    for i in range(len(u)):
        if i > 0 and n[i] != n[i - 1]:
            uu.append(0.5 * (u[i - 1] + u[i]))
            yy.append(np.nan)
        uu.append(u[i])
        yy.append(y[i])
    return np.asarray(uu), np.asarray(yy)


def main():
    rows = []
    for Q in Q_LIST:
        for u in U:
            n, fa, Rd, gamma, fnp = liu_target(u)
            if n not in MODE:
                continue
            _, St_s, phi_deg = MODE[n]
            phi = np.deg2rad(phi_deg)
            p, G, gc = _param(u, Q, St_s, phi, n)
            tau = p["tau_e"] + p["tau_r"]
            zc = _root_near(p, gc["f"])
            rs = [z for z in mc.delayed_roots(p, nscan=2200)
                  if z.imag > 0 and np.isfinite(z.real)]
            if zc is not None:
                rs.append(zc)
            uniq = []
            for z in rs:
                if all(abs(z - q) > 1e-3 * max(1.0, abs(z))
                       for q in uniq):
                    uniq.append(z)
            if not uniq:
                continue
            dom = max(uniq, key=lambda z: z.real)
            fc = zc.imag / (2 * np.pi) if zc is not None else np.nan
            fd = dom.imag / (2 * np.pi)
            gd = dom.real
            nd = int(round(fd * tau))
            rows.append((Q, u, n, fnp, fc, fd, gd, nd))
        print("Q=%.1f done" % Q)

    arr = np.array(rows, float)
    here = os.path.dirname(os.path.abspath(__file__))
    np.savetxt(os.path.join(here, "Q_multi_U_Liu.csv"), arr,
               delimiter=",",
               header="Q,U,n_p,f_target,f_cav,f_dom,growth_dom,n_dom",
               comments="")

    fig, axs = plt.subplots(1, 2, figsize=(13, 5.6))
    colors = plt.cm.viridis(np.linspace(0.05, 0.92, len(Q_LIST)))
    for Q, col in zip(Q_LIST, colors):
        m = np.abs(arr[:, 0] - Q) < 1e-9
        u = arr[m, 1]
        uu, ff = _broken(u, arr[m, 5], arr[m, 2])
        _, gg = _broken(u, arr[m, 6], arr[m, 2])
        axs[0].plot(uu, ff, "-o", ms=3, lw=1.4, color=col,
                    label="Q=%.4g" % Q)
        axs[1].plot(uu, gg, "-", lw=1.4, color=col,
                    label="Q=%.4g" % Q)
    # Liu target
    nt = np.array([liu_target(u)[0] for u in U])
    ft = np.array([liu_target(u)[4] for u in U])
    uu, ff = _broken(U, ft, nt)
    axs[0].plot(uu, ff, "k--", lw=1.6, label="Liu f_np")
    axs[0].axhline(FE, color="0.4", lw=0.8, ls=":")
    axs[0].set_xlabel("U (m/s)")
    axs[0].set_ylabel("frequency (Hz)")
    axs[0].set_title("主导频率 f_dom(U)，不同 Q")
    axs[0].grid(alpha=0.3)
    axs[0].legend(fontsize=7, ncol=2)

    axs[1].axhline(0.0, color="0.4", lw=0.8)
    axs[1].set_xlabel("U (m/s)")
    axs[1].set_ylabel("Re(λ) (1/s)")
    axs[1].set_title("主导分支增长率")
    axs[1].grid(alpha=0.3)
    axs[1].legend(fontsize=7, ncol=2)

    fig.suptitle("Liu 工况多 Q U 扫描：D=120 mm, L=W=80 mm, "
                 "f_e=585 Hz, kappa=0.61")
    fig.tight_layout()
    fig.savefig(os.path.join(here, "Q_multi_U_Liu.png"), dpi=160)
    print("saved:", os.path.join(here, "Q_multi_U_Liu.png"))
    print("saved:", os.path.join(here, "Q_multi_U_Liu.csv"))

    # 控制台摘要：每个 Q 的频率范围与切换点
    for Q in Q_LIST:
        m = np.abs(arr[:, 0] - Q) < 1e-9
        if not m.any():
            continue
        u = arr[m, 1]
        fd = arr[m, 5]
        nd = arr[m, 7]
        sw = u[1:][np.diff(nd) != 0]
        print("Q=%6.2f  f=%.1f..%.1f Hz  n_dom=%s  switches U=%s"
              % (Q, np.nanmin(fd), np.nanmax(fd),
                 sorted(set(nd.astype(int))), np.round(sw, 1)))


if __name__ == "__main__":
    main()
