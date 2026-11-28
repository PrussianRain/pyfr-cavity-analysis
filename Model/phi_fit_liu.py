"""Posterior phi(U) from Liu f_np(U), then fit it and check frequency error.

For each U:
  1. target n_p from Liu Eq. (9)/(13);
  2. solve the delayed model for phi so that f_model = f_np,Liu;
  3. fit phi per mode by a constant (interior median) or a quadratic;
  4. use the fitted phi to predict f and plot the error.

Run:  python phi_fit_liu.py
Outputs: LIU_phi_fit.csv, LIU_phi_fit.png
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import brentq

import model_core as mc

C = 340.3
L = 0.080
W = 0.080
KAP = 0.61
FE = 585.0
MODE = {
    3: (7.5704, 1.8725),
    4: (10.0000, 2.4314),
    5: (10.0000, 3.0327),
    6: (10.0000, 3.5260),
}


def target(U):
    M = U / C
    fa = U / (L * (M + 1.0 / KAP))
    Rd = FE / fa
    n = int(round(Rd))
    g = n / Rd - 1.0
    return n, fa * (n - g)


def model_f(U, phdeg, n, ft):
    Q, St = MODE[n]
    ph = np.deg2rad(phdeg)
    p = mc.delayed_params(
        f_e=FE, Q=Q, U=U, c=C, L=L, W=W, kappa=KAP,
        St_s=St, sigma_s=-50.0, beta_s=1e-2,
        phi_r=ph, phi_e=ph, mode=1)
    br = mc.delayed_critical_gain(p)
    b = min(br, key=lambda d: abs(d["f"] - ft))
    return b["f"]


def solve_phi(U, n, ft, guess):
    Q, St = MODE[n]
    fun = lambda ph: model_f(U, ph, n, ft) - ft
    for span in (30.0, 60.0, 120.0):
        xs = np.arange(guess - span, guess + span + 0.5, 0.5)
        ys = np.array([fun(x) for x in xs])
        roots = []
        for i in range(xs.size - 1):
            if ys[i] == 0.0:
                roots.append(xs[i])
            elif ys[i] * ys[i + 1] < 0.0:
                try:
                    roots.append(brentq(fun, xs[i], xs[i + 1]))
                except Exception:
                    pass
        if roots:
            return min(roots, key=lambda r: abs(r - guess))
    return np.nan


def main():
    Us = np.arange(14.0, 30.01, 0.5)
    rows = []
    last = {3: 5.0, 4: 13.0, 5: 18.0, 6: 59.0}
    for u in Us:
        n, ft = target(u)
        if n not in MODE:
            continue
        ph = solve_phi(u, n, ft, last.get(n, 10.0))
        if np.isfinite(ph):
            last[n] = ph
        rows.append([u, n, ft, ph])
    rows = [r for r in rows if np.isfinite(r[3])]
    arr = np.array(rows)

    fits = {}
    for n in sorted(set(arr[:, 1].astype(int))):
        sub = arr[arr[:, 1] == n]
        us = sub[:, 0]
        ph = sub[:, 3]
        if us.size >= 3:
            co = np.polyfit(us, ph, 2)
        elif us.size == 2:
            co = np.polyfit(us, ph, 1)
        else:
            co = np.array([ph[0]])
        if us.size >= 3:
            med = float(np.median(ph[1:-1]))  # interior points
        else:
            med = float(np.median(ph))
        fits[n] = (co, med, us.size)

    out = []
    for u, n, ft, ph in arr:
        n = int(n)
        co, med, _ = fits[n]
        ph_c = med
        ph_q = float(np.polyval(co, u))
        f_c = model_f(u, ph_c, n, ft)
        f_q = model_f(u, ph_q, n, ft)
        out.append((u, n, ft, ph, ph_c, ph_q, f_c, f_q,
                    100.0 * (f_c - ft) / ft,
                    100.0 * (f_q - ft) / ft))
    out = np.array(out)

    here = os.path.dirname(os.path.abspath(__file__))
    np.savetxt(
        os.path.join(here, "LIU_phi_fit.csv"), out, delimiter=",",
        header=("U,n_p,f_target,phi_post,phi_const,phi_quad,"
                "f_const,f_quad,err_const_pct,err_quad_pct"),
        comments="")

    print("mode fits (phi in deg):")
    for n in sorted(fits):
        co, med, cnt = fits[n]
        print("  n=%d  count=%2d  const=%.2f  poly=%s"
              % (n, cnt, med, np.array2string(co, precision=4)))
    ec = out[:, 8]
    eq = out[:, 9]
    print("constant: max|err|=%.2f%%  rms=%.2f%%"
          % (np.max(np.abs(ec)), np.sqrt(np.mean(ec ** 2))))
    print("quadratic: max|err|=%.2f%%  rms=%.2f%%"
          % (np.max(np.abs(eq)), np.sqrt(np.mean(eq ** 2))))

    # plot
    fig, ax = plt.subplots(3, 1, figsize=(9.0, 8.8), sharex=True,
                           gridspec_kw={"height_ratios": [1.5, 1.2, 1.0]})
    colors = {3: "#2a78d6", 4: "#eb6834", 5: "#3a9d5d", 6: "#8a5cd6"}
    for n in sorted(fits):
        sub = out[out[:, 1] == n]
        ax[0].plot(sub[:, 0], sub[:, 3], "o", ms=4.5,
                   color=colors.get(n, "0.3"), label="posterior n=%d" % n)
        co, med, _ = fits[n]
        uu = np.linspace(sub[:, 0].min(), sub[:, 0].max(), 120)
        ax[0].plot(uu, np.polyval(co, uu), "-", lw=1.4,
                   color=colors.get(n, "0.3"))
        ax[0].plot(sub[:, 0], np.full(sub.shape[0], med), "--", lw=1.0,
                   color=colors.get(n, "0.3"))
    ax[0].set_ylabel(r"$\phi$  [deg]")
    ax[0].set_title(r"Posterior $\phi(U)$ from Liu $f_{np}(U)$; "
                    "solid=quadratic, dashed=constant")
    ax[0].grid(alpha=0.3)
    ax[0].legend(ncol=2, fontsize=8)

    ax[1].plot(out[:, 0], out[:, 2], "k--", lw=1.4, label="Liu target")
    ax[1].plot(out[:, 0], out[:, 6], "s-", ms=3, lw=1.1,
               color="#2a78d6", label="constant phi")
    ax[1].plot(out[:, 0], out[:, 7], "^-", ms=3, lw=1.1,
               color="#eb6834", label="quadratic phi")
    ax[1].set_ylabel("f_np  [Hz]")
    ax[1].grid(alpha=0.3)
    ax[1].legend(fontsize=8)

    ax[2].plot(out[:, 0], out[:, 8], "s-", ms=3, lw=1.1,
               color="#2a78d6", label="constant phi")
    ax[2].plot(out[:, 0], out[:, 9], "^-", ms=3, lw=1.1,
               color="#eb6834", label="quadratic phi")
    ax[2].axhline(0.0, color="0.3", lw=0.8)
    ax[2].axhspan(-0.5, 0.5, color="0.85", alpha=0.4, lw=0)
    ax[2].set_xlabel(r"$U_\infty$  [m/s]")
    ax[2].set_ylabel("error  [%]")
    ax[2].grid(alpha=0.3)
    ax[2].legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(os.path.join(here, "LIU_phi_fit.png"), dpi=160)
    print("saved:", os.path.join(here, "LIU_phi_fit.png"))
    print("saved:", os.path.join(here, "LIU_phi_fit.csv"))


if __name__ == "__main__":
    main()
