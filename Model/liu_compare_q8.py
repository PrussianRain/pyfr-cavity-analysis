# -*- coding: utf-8 -*-
"""Liu D=120 对比图：实验值 vs Liu f_np(U) vs 我们的 Q=8 预测。

固定工况
--------
  D=120 mm, L=W=80 mm, c=340.3 m/s, f_e=585 Hz, kappa=0.61
  Q=8（对全部模态固定）
  St_s/phi 用 Liu 逐模态表（n=3–6）
  G=Gcrit(n)*(1+eps), eps=0.10
  频率取临界分支附近的闭环根（_root_near），即“该阶的预测频率”

实验值
------
默认用 q_sweep_core.LIU_EXP_D120（Liu 2023 Fig.14(a) 的近似数字化点）。
可用 --exp 载入两列 CSV：U,f（带表头或纯数字均可）。

输出
----
  LIU_compare_Q8.png
  LIU_compare_Q8.csv        （稠密 U：公式、Q=8、增长率、Gcrit）
  LIU_compare_Q8_exp.csv    （逐个实验点的误差）

运行
----
  python liu_compare_q8.py
  python liu_compare_q8.py --exp my_exp.csv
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

import q_sweep_core as qs

HERE = os.path.dirname(os.path.abspath(__file__))
C = 340.3
L = 0.080
W = 0.080
FE = 585.0
KAPPA = 0.61
Q = 8.0
EPS = 0.10
U_DENSE = np.arange(13.0, 30.001, 0.1)


def liu_target(u):
    return qs.liu_target(u, FE, L, C, KAPPA)


def model_q8(u):
    """Q=8 两端口模型的选定分支频率/增长率/临界增益。"""
    case = dict(qs.CASE_LIU)
    n, St, phi, _ = qs.mode_for_u(u, case, True, 0)
    p, G, gc = qs._param(Q, u, case, St, phi, n, EPS)
    z = qs._root_near(p, gc["f"])
    if z is None:
        return n, np.nan, np.nan, float(gc["G"])
    return n, float(z.imag / (2.0 * np.pi)), float(z.real), float(gc["G"])


def load_exp(path=None):
    if path is None:
        return np.asarray(qs.LIU_EXP_D120, float)
    try:
        d = np.loadtxt(path, delimiter=",", comments="#")
    except ValueError:
        d = np.loadtxt(path, delimiter=",", skiprows=1)
    if d.ndim != 2 or d.shape[1] < 2:
        raise ValueError("实验 CSV 至少两列 U,f")
    return d[:, :2].astype(float)


def _bands(ax, U, n, y_text):
    colors = {3: "#4C72B0", 4: "#55A868", 5: "#C44E52", 6: "#8172B2"}
    i = 0
    while i < U.size:
        j = i
        while j + 1 < U.size and n[j + 1] == n[i]:
            j += 1
        x0 = U[i] if i == 0 else 0.5 * (U[i - 1] + U[i])
        x1 = U[j] if j == U.size - 1 else 0.5 * (U[j] + U[j + 1])
        ax.axvspan(x0, x1, color=colors.get(int(n[i]), "0.6"),
                   alpha=0.08, lw=0)
        if i > 0:
            ax.axvline(0.5 * (U[i - 1] + U[i]), color="0.55",
                       lw=0.8, ls=":")
        ax.text(0.5 * (x0 + x1), y_text, "n=%d" % int(n[i]),
                ha="center", va="top", fontsize=8, color="0.35")
        i = j + 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default=None,
                    help="实验 CSV（U,f）；缺省用内置 Fig.14(a) 数字化点")
    args = ap.parse_args()

    U = U_DENSE
    rows = []
    for u in U:
        n, fa, Rd, gam, fnp = liu_target(u)
        nn, fm, gr, Gc = model_q8(u)
        rows.append((u, n, fa, Rd, gam, fnp, fm, gr, Gc))
    arr = np.asarray(rows, float)
    uu, nn, fnp, fm = arr[:, 0], arr[:, 1], arr[:, 5], arr[:, 6]
    gr, Gc = arr[:, 7], arr[:, 8]

    np.savetxt(
        os.path.join(HERE, "LIU_compare_Q8.csv"), arr, delimiter=",",
        header="U,n_p,f_a,R_d,gamma,f_np,f_Q8,growth_Q8,Gcrit_Q8",
        comments="")

    exp = load_exp(args.exp)
    erows = []
    for ue, fe in exp:
        n, fa, Rd, gam, ft = liu_target(ue)
        _n_e, fm_e, gr_e, Gc_e = model_q8(ue)
        erows.append((ue, fe, n, ft, fm_e, gr_e,
                      100.0 * (fm_e - ft) / ft,
                      100.0 * (fm_e - fe) / fe,
                      100.0 * (ft - fe) / fe))
    earr = np.asarray(erows, float)
    np.savetxt(
        os.path.join(HERE, "LIU_compare_Q8_exp.csv"), earr, delimiter=",",
        header="U_exp,f_exp,n_p,f_np,f_Q8,growth_Q8,"
               "err_Q8_vs_fnp_pct,err_Q8_vs_exp_pct,err_Liu_vs_exp_pct",
        comments="")

    e_fnp = 100.0 * (fm - fnp) / fnp
    print("Q=8 vs Liu f_np:  max|err| = %.2f %%, mean|err| = %.2f %%"
          % (np.nanmax(np.abs(e_fnp)), np.nanmean(np.abs(e_fnp))))
    e_mod = earr[:, 7]
    e_liu = earr[:, 8]
    print("Q=8 vs 实验:      max|err| = %.2f %%, mean|err| = %.2f %%"
          % (np.nanmax(np.abs(e_mod)), np.nanmean(np.abs(e_mod))))
    print("Liu vs 实验:      max|err| = %.2f %%, mean|err| = %.2f %%"
          % (np.nanmax(np.abs(e_liu)), np.nanmean(np.abs(e_liu))))

    # ---------------- 图 ----------------
    fig, (ax, ax2) = plt.subplots(
        2, 1, figsize=(10.6, 7.4), sharex=True,
        gridspec_kw={"height_ratios": [2.45, 1.0]})
    y0, y1 = 505.0, 668.0
    _bands(ax, uu, nn, y1 - 4.0)

    ax.axhline(FE, color="0.45", lw=0.9, ls=":", label="f_e")
    ax.plot(uu, fnp, "--", lw=1.8, color="#b3402a",
            label="Liu f_np (Eq.14)")
    ax.plot(uu, fm, "-", lw=1.8, color="#1f5fa8",
            label="本文模型 Q=8")
    ax.plot(exp[:, 0], exp[:, 1], "s", ms=6.5, mfc="none",
            mec="#111111", mew=1.3,
            label="Liu 实验 (Fig.14a 数字化)")
    ax.set_ylim(y0, y1)
    ax.set_xlim(uu[0], uu[-1])
    ax.set_ylabel("频率 (Hz)")
    ax.set_title(
        "Liu D=120 对比：实验 vs Liu f_np(U) vs 本文模型 Q=8\n"
        "L=W=80 mm, c=340.3 m/s, f_e=585 Hz, kappa=0.61, "
        "逐模态 St/φ, G=Gcrit(1+%.2f)" % EPS,
        fontsize=11)
    ax.grid(alpha=0.28)
    ax.legend(loc="lower right", fontsize=8, ncol=2)

    stats_txt = (
        "Q=8 vs f_np: max %.2f%%, mean %.2f%%\n"
        "Q=8 vs 实验:  max %.2f%%, mean %.2f%%\n"
        "Liu vs 实验:  max %.2f%%, mean %.2f%%"
        % (np.nanmax(np.abs(e_fnp)), np.nanmean(np.abs(e_fnp)),
           np.nanmax(np.abs(e_mod)), np.nanmean(np.abs(e_mod)),
           np.nanmax(np.abs(e_liu)), np.nanmean(np.abs(e_liu))))
    ax.text(0.99, 0.97, stats_txt, transform=ax.transAxes,
            ha="right", va="top", fontsize=8.2,
            bbox=dict(boxstyle="round,pad=0.35", fc="white",
                      ec="0.78", alpha=0.9))

    ax2.axhline(0, color="0.4", lw=0.8)
    ax2.plot(earr[:, 0], earr[:, 6], "o-", ms=4, lw=1.3,
             color="#1f5fa8", label="Q=8 vs Liu f_np")
    ax2.plot(earr[:, 0], earr[:, 7], "s-", ms=4, lw=1.3,
             color="#2ca02c", label="Q=8 vs 实验")
    ax2.plot(earr[:, 0], earr[:, 8], "^--", ms=3.5, lw=1.1,
             color="#b3402a", label="Liu f_np vs 实验")
    ax2.set_xlabel(r"$U_\infty$  (m/s)")
    ax2.set_ylabel("误差 (%)")
    ax2.set_title("误差（实验点为 Fig.14a 近似数字化）", fontsize=9)
    ax2.grid(alpha=0.28)
    ax2.legend(fontsize=8, ncol=3)

    fig.tight_layout()
    png = os.path.join(HERE, "LIU_compare_Q8.png")
    fig.savefig(png, dpi=165)
    plt.close(fig)
    print("saved:", png)
    print("saved:", os.path.join(HERE, "LIU_compare_Q8.csv"))
    print("saved:", os.path.join(HERE, "LIU_compare_Q8_exp.csv"))


if __name__ == "__main__":
    main()
