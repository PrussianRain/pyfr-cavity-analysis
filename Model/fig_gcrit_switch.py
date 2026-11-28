# -*- coding: utf-8 -*-
"""动力学模型的模态切换：各分支临界增益 Gcrit_n(U)。

对每个 Rossiter 分支 n=3..6，用 Liu 逐模态参数 (Q,St,phi)
计算延迟闭环的临界增益 Gcrit_n(U)。
最低的分支最先失稳；Gcrit_n 曲线交叉处发生模态切换。

输出：depth_out/LIU/fig_gcrit_switch.png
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
from q_sweep_core import LIU_MODE

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "depth_out", "LIU")

C = 340.3
L = 0.080
W = 0.080
FE = 585.0
KAP = 0.61
US = np.arange(14.0, 30.001, 0.1)
NS = [3, 4, 5, 6]


def gcrit(U, n):
    Q, St, ph = LIU_MODE[n]
    p = mc.delayed_params(
        f_e=FE, Q=Q, U=float(U), c=C, L=L, W=W, kappa=KAP,
        St_s=St, rho=1.2, sigma_s=-50.0, beta_s=1.0e-2,
        phi_r=np.deg2rad(ph), phi_e=np.deg2rad(ph))
    br = mc.delayed_critical_gain(p, nscan=4000)
    cand = [d for d in br if d["n"] == n]
    return min(d["G"] for d in cand) if cand else np.nan


def main():
    GC = {n: np.array([gcrit(U, n) for U in US]) for n in NS}
    ST = np.vstack([GC[n] for n in NS])
    DOM = np.nanargmin(ST, axis=0)
    GMIN = np.nanmin(ST, axis=0)

    fig, ax = plt.subplots(figsize=(9.6, 5.4))
    colors = {3: "#4C72B0", 4: "#55A868", 5: "#C44E52", 6: "#8172B2"}
    shades = {3: "#E8EEF7", 4: "#EAF4EC", 5: "#F8E8E8", 6: "#F0EDF8"}

    # 主导模态背景
    i = 0
    while i < US.size:
        j = i
        while j + 1 < US.size and DOM[j + 1] == DOM[i]:
            j += 1
        n = NS[int(DOM[i])]
        ax.axvspan(US[i] - 0.05, US[j] + 0.05,
                   color=shades[n], zorder=0)
        if US[j] - US[i] >= 0.5:
            ax.text(0.5 * (US[i] + US[j]), 2.1e-1,
                    r"$n_p=%d$" % n, ha="center", va="top",
                    fontsize=10, color="0.3")
        i = j + 1

    for n in NS:
        ax.semilogy(US, GC[n], lw=1.6, color=colors[n],
                    label=r"$G_{crit,n=%d}$" % n)
    ax.semilogy(US, GMIN, "k--", lw=2.4, label="最低包络（主导模态）")

    # 切换点
    sw = US[1:][np.diff(DOM) != 0]
    for U in sw:
        ax.axvline(U, color="0.35", ls=":", lw=1.0, zorder=1)
        i1 = int(np.argmin(np.abs(US - U)))
        i0 = max(0, i1 - 1)
        n1, n0 = NS[int(DOM[i1])], NS[int(DOM[i0])]
        ax.annotate(r"$%d\to%d$" % (n0, n1), (U, 4.2e-3),
                    textcoords="offset points", xytext=(3, 0),
                    fontsize=8, color="0.3", rotation=90,
                    va="bottom")
        ax.text(U + 0.06, 1.6e-1, r"$U=%.1f$" % U, fontsize=7,
                color="0.45", rotation=90, va="top")

    ax.set_xlim(US[0], US[-1])
    ax.set_ylim(3.5e-3, 2.2e-1)
    ax.set_xlabel(r"$U$ (m/s)")
    ax.set_ylabel(r"$G_{crit,n}(U)$")
    ax.set_title("动力学模态选择：最低临界增益分支与切换点"
                 "（D=120 mm，Liu 参数）")
    ax.grid(alpha=0.25, which="both")
    ax.legend(fontsize=8, loc="lower right", ncol=2,
              framealpha=0.92)

    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, "fig_gcrit_switch.png")
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print("saved:", path)
    return path


if __name__ == "__main__":
    main()
