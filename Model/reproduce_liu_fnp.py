"""Reproduce Liu Yuan's dominant-mode frequency f_np(U).

Target (Liu et al., JSV 2023, Eqs. 9/13/14):
    f_a   = U / [L (M + 1/kappa)]
    R_d   = f_e / f_a
    n_p   = round(R_d)
    gamma = n_p / R_d - 1
    f_np  = f_a * (n_p - gamma)

Dynamical model: the two-port delayed model in model_core.py.
The mode-dependent parameters below are fitted so that the selected
limit-cycle branch follows f_np(U) for D = 120 mm, L = 80 mm.
Run:  python reproduce_liu_fnp.py
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import model_core as mc

# Liu D=120 mm configuration
C = 340.3          # m/s
L = 0.080          # m, streamwise mouth length
W = 0.080          # m, Strouhal length (same as L for this fit)
KAPPA = 0.61
FE = 585.0         # Hz, experimental first depth mode (predicted 567)
RHO = 1.2
SIGMA_S = -50.0
BETA_S = 1.0e-2
EPS = 0.10

# n_p: (Q, St_s, phi_r = phi_e [deg])
MODE = {
    3: (7.5704, 1.8725, 6.782),
    4: (10.0000, 2.4314, 14.220),
    5: (10.0000, 3.0327, 18.308),
    6: (10.0000, 3.5260, 58.930),
}


def liu_target(U):
    """Return n_p, f_a, R_d, gamma, f_np for one velocity."""
    U = float(U)
    M = U / C
    fa = U / (L * (M + 1.0 / KAPPA))
    Rd = FE / fa
    n = int(round(Rd))
    gamma = n / Rd - 1.0
    fnp = fa * (n - gamma)
    return n, fa, Rd, gamma, fnp


def model_fnp(U):
    """Selected limit cycle of the delayed model for one velocity."""
    n, fa, Rd, gamma, fnp = liu_target(U)
    Q, St, phi_deg = MODE[n]
    phi = np.deg2rad(phi_deg)
    p = mc.delayed_params(
        f_e=FE, Q=Q, U=U, c=C, L=L, W=W, kappa=KAPPA,
        St_s=St, rho=RHO, sigma_s=SIGMA_S, beta_s=BETA_S,
        phi_r=phi, phi_e=phi, mode=1,
    )
    G, _ = mc.auto_gain(p, eps=EPS)
    p["G"] = G
    p["K_r"] = G / p["K_e"] if p["K_e"] else 0.0
    z = mc.delayed_dominant(p, nscan=1800)
    if z is None:
        return np.nan, np.nan, G
    return z.imag / (2.0 * np.pi), z.real, G


def main():
    U = np.arange(14.0, 30.01, 0.5)
    rows = []
    for u in U:
        n, fa, Rd, gamma, ft = liu_target(u)
        fm, growth, G = model_fnp(u)
        rows.append((u, n, fa, Rd, gamma, ft, fm, growth, G))

    arr = np.array(rows, dtype=float)
    here = os.path.dirname(os.path.abspath(__file__))
    np.savetxt(
        os.path.join(here, "LIU_fnp.csv"), arr,
        delimiter=",",
        header="U,n_p,f_a,R_d,gamma,f_np_target,f_np_model,growth,G",
        comments="",
    )

    err = 100.0 * (arr[:, 6] - arr[:, 5]) / arr[:, 5]
    print("U     n  f_target  f_model   err%   gamma")
    for r, e in zip(arr, err):
        print("%4.1f  %d  %7.1f  %7.1f  %6.2f  %7.4f"
              % (r[0], int(r[1]), r[5], r[6], e, r[4]))
    print("max |err| = %.2f %%" % np.nanmax(np.abs(err)))

    fig, ax = plt.subplots(2, 1, figsize=(8.0, 6.4), sharex=True,
                           gridspec_kw={"height_ratios": [2.2, 1.2]})
    ax[0].plot(arr[:, 0], arr[:, 5], "k--", lw=1.6, label="Liu f_np (Eq. 14)")
    ax[0].plot(arr[:, 0], arr[:, 6], "o-", ms=3.5, lw=1.4,
               color="#1f5fa8", label="delayed model")
    ax[0].set_ylabel("f_np  [Hz]")
    ax[0].set_title("Reproduction of Liu f_np(U): D=120 mm, L=80 mm, "
                    "f_e=585 Hz, kappa=0.61")
    ax[0].grid(alpha=0.3)
    ax[0].legend(loc="best")
    ax[0].set_ylim(500, 660)

    ax[1].plot(arr[:, 0], arr[:, 4], "s-", ms=3, lw=1.2,
               color="#b3402a", label=r"$\gamma_{np}=n_p/R_d-1$")
    ax[1].axhline(0.0, color="0.4", lw=0.8)
    ax[1].set_xlabel(r"$U_\infty$  [m/s]")
    ax[1].set_ylabel(r"$\gamma_{np}$")
    ax[1].grid(alpha=0.3)
    ax[1].legend(loc="best")

    fig.tight_layout()
    fig.savefig(os.path.join(here, "LIU_fnp.png"), dpi=160)
    print("saved:", os.path.join(here, "LIU_fnp.png"))
    print("saved:", os.path.join(here, "LIU_fnp.csv"))


if __name__ == "__main__":
    main()
