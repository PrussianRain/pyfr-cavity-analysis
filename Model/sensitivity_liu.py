"""Local sensitivity of Liu f_np(U) and the delayed-model reproduction.

Baseline: D=120 mm, L=80 mm, W=80 mm, f_e=585 Hz, kappa=0.61,
c=340.3 m/s, mode-dependent Q/St/phi from the fitted table.

Run:  python sensitivity_liu.py
Outputs: LIU_sensitivity.csv, LIU_sensitivity.png
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import model_core as mc

C = 340.3
L = 0.080
W = 0.080
KAP = 0.61
FE = 585.0
MODE = {
    3: (7.5704, 1.8725, 6.782),
    4: (10.0000, 2.4314, 14.220),
    5: (10.0000, 3.0327, 18.308),
    6: (10.0000, 3.5260, 58.930),
}
H = 0.02  # 2 % central difference


def target(U, fe=FE, L=L, c=C, kap=KAP):
    M = U / c
    fa = U / (L * (M + 1.0 / kap))
    Rd = fe / fa
    n = int(round(Rd))
    g = n / Rd - 1.0
    return n, fa * (n - g)


def model(U, fe=FE, L=L, c=C, kap=KAP, Q=None, St=None,
          phdeg=None, W=W, sig=-50.0):
    n, ft = target(U, fe, L, c, kap)
    q0, s0, p0 = MODE[n]
    Q = q0 if Q is None else Q
    St = s0 if St is None else St
    ph = np.deg2rad(p0 if phdeg is None else phdeg)
    p = mc.delayed_params(
        f_e=fe, Q=Q, U=U, c=c, L=L, W=W, kappa=kap,
        St_s=St, sigma_s=sig, beta_s=1e-2,
        phi_r=ph, phi_e=ph, mode=1)
    br = mc.delayed_critical_gain(p)
    b = min(br, key=lambda d: abs(d["f"] - ft))
    return b["f"]


def central(fun, p0):
    f0 = fun(p0)
    fp = fun(p0 * (1.0 + H))
    fm = fun(p0 * (1.0 - H))
    return f0, (fp - fm) / 2.0, (fp - fm) / (2.0 * H * f0)


def cases(U):
    n = target(U)[0]
    q0, s0, p0 = MODE[n]
    return [
        ("U", U, lambda x: model(x), lambda x: target(x)[1]),
        ("c", C, lambda x: model(U, c=x), lambda x: target(U, c=x)[1]),
        ("L", L, lambda x: model(U, L=x), lambda x: target(U, L=x)[1]),
        ("kappa", KAP, lambda x: model(U, kap=x),
         lambda x: target(U, kap=x)[1]),
        ("f_e", FE, lambda x: model(U, fe=x),
         lambda x: target(U, fe=x)[1]),
        ("Q", q0, lambda x: model(U, Q=x), None),
        ("St", s0, lambda x: model(U, St=x), None),
        ("phi", p0, lambda x: model(U, phdeg=x), None),
        ("W", W, lambda x: model(U, W=x), None),
        ("sigma", -50.0, lambda x: model(U, sig=x), None),
    ]


def main():
    rows = []
    for U in (16.0, 20.0, 25.0):
        f0, _, _ = central(lambda x: model(U), U)  # baseline
        for name, p0, mfun, tfun in cases(U):
            fm0, df, e = central(mfun, p0)
            et = np.nan
            if tfun is not None:
                _, _, et = central(tfun, p0)
            rows.append((U, name, p0, e, et, df))
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, "LIU_sensitivity.csv"), "w",
              encoding="utf-8") as fh:
        fh.write("U,param,p0,E_model,E_target,df_model_2pct\n")
        for r in rows:
            fh.write("%.2f,%s,%.8g,%.6f,%.6f,%.6f\n" % r)

    print("U    param    E_model  E_target   df(2%)")
    for U in (16.0, 20.0, 25.0):
        print("--- U=%.0f" % U)
        sub = [r for r in rows if r[0] == U]
        for r in sorted(sub, key=lambda z: -abs(z[3])):
            print("  %-6s %8.3f  %8s  %7.2f Hz" % (
                r[1], r[3],
                ("%.3f" % r[4]) if np.isfinite(r[4]) else "  -  ",
                r[5]))

    # Tornado at U=20
    sub = [r for r in rows if r[0] == 20.0]
    sub.sort(key=lambda z: abs(z[5]))
    names = [r[1] for r in sub]
    dfs = np.array([r[5] for r in sub])
    fig, ax = plt.subplots(figsize=(8.0, 5.2))
    ax.barh(names, dfs, color=np.where(dfs >= 0, "#2a78d6", "#eb6834"))
    ax.axvline(0.0, color="0.3", lw=0.9)
    ax.set_xlabel("Δf_model for ±2 % parameter change  [Hz]")
    ax.set_title("Local sensitivity of Liu f_np at U=20 m/s (n_p=4)")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(here, "LIU_sensitivity.png"), dpi=160)
    print("saved:", os.path.join(here, "LIU_sensitivity.png"))
    print("saved:", os.path.join(here, "LIU_sensitivity.csv"))


if __name__ == "__main__":
    main()
