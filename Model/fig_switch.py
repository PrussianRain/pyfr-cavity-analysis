# -*- coding: utf-8 -*-
"""单张图：决定模态切换的变量 R_d(U) = f_e / f_a。

D=120 mm，Liu 工况。
n_p = round(R_d)，R_d 穿过 n+0.5 时发生模态切换。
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

from q_sweep_core import liu_target

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "depth_out", "LIU")

FE = 585.0
L = 0.080
C = 340.3
KAP = 0.61
US = np.arange(14.0, 30.001, 0.05)


def main():
    RD, NP = [], []
    for U in US:
        n, fa, Rd, gam, fnp = liu_target(U, FE, L, C, KAP)
        RD.append(Rd)
        NP.append(n)
    RD = np.asarray(RD)
    NP = np.asarray(NP)

    fig, ax = plt.subplots(figsize=(9.4, 5.2))
    colors = {3: "#4C72B0", 4: "#55A868", 5: "#C44E52", 6: "#8172B2"}
    shades = {3: "#E8EEF7", 4: "#EAF4EC", 5: "#F8E8E8", 6: "#F0EDF8"}

    # 每个 n_p 的背景带
    i = 0
    while i < US.size:
        j = i
        while j + 1 < US.size and NP[j + 1] == NP[i]:
            j += 1
        n = int(NP[i])
        ax.axvspan(US[i] - 0.025, US[j] + 0.025,
                   color=shades.get(n, "0.95"), zorder=0)
        lo, hi = US[i] - 0.025, US[j] + 0.025
        if hi - lo < 0.8:
            xc, ha, yt = lo + 0.05, "left", 6.32
        else:
            xc, ha, yt = 0.5 * (lo + hi), "center", 6.22
        ax.text(xc, yt, r"$n_p=%d$" % n,
                ha=ha, va="top", fontsize=10, color="0.25")
        i = j + 1

    # 切换阈值 n+0.5
    for n in (2.5, 3.5, 4.5, 5.5):
        ax.axhline(n, color="0.55", ls="--", lw=1.0, zorder=1)
        ax.text(US[-1] - 0.15, n + 0.035, r"$n+\frac{1}{2}$",
                ha="right", va="bottom", fontsize=8, color="0.45")

    # R_d(U)
    ax.plot(US, RD, "-", color="0.15", lw=2.2, zorder=3)
    for n, col in colors.items():
        m = NP == n
        ax.plot(US[m], RD[m], "o", ms=3.4, color=col,
                mec="white", mew=0.4, zorder=4)

    # 切换点
    sw = US[1:][np.diff(NP) != 0]
    for U in sw:
        ax.axvline(U, color="0.35", ls=":", lw=1.0, zorder=2)
        n1 = int(NP[np.argmin(np.abs(US - U))])
        n0 = int(NP[np.argmin(np.abs(US - (U - 0.05)))])
        ax.annotate(r"$%d\to%d$" % (n0, n1), (U, 2.58),
                    textcoords="offset points", xytext=(3, 0),
                    fontsize=8, color="0.3", rotation=90,
                    va="bottom")
        ax.text(U + 0.06, 5.98, r"$U=%.1f$" % U, fontsize=7,
                color="0.45", rotation=90, va="top")

    ax.set_xlim(US[0], US[-1])
    ax.set_ylim(2.5, 6.35)
    ax.set_yticks([2.5, 3, 3.5, 4, 4.5, 5, 5.5, 6])
    ax.set_xlabel(r"$U$ (m/s)")
    ax.set_ylabel(r"$R_d=f_e/f_a$")
    ax.set_title(r"D=120 mm：模态切换判据 $R_d(U)$（$n_p=\mathrm{round}(R_d)$）")
    ax.grid(alpha=0.25)

    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, "fig_mode_variable.png")
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print("saved:", path)
    return path


if __name__ == "__main__":
    main()
