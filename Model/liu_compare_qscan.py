# -*- coding: utf-8 -*-
"""Liu 实验：Q 值对频率预测误差的影响。

固定 Liu D=120 工况与逐模态 St/φ，扫描 Q=3–50，
用 Fig.14(a) 的近似数字化实验点计算：
  mean|err|、max|err|、bias
并标出 Q=8、Q=10、最优固定 Q、以及 Liu 逐模态 Q。

输出：
  LIU_compare_Q_scan.png
  LIU_compare_Q_scan.csv

运行：
  python liu_compare_qscan.py
  python liu_compare_qscan.py --exp my_exp.csv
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
CASE = dict(qs.CASE_LIU)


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


def model_f(u, Q):
    n, St, phi, ft = qs.mode_for_u(u, CASE, True, 0)
    p, G, gc = qs._param(Q, u, CASE, St, phi, n, 0.10)
    z = qs._root_near(p, gc["f"])
    return (z.imag / (2.0 * np.pi)) if z is not None else np.nan


def errors(Q, exp):
    e = np.asarray([100.0 * (model_f(ue, Q) - fe) / fe
                    for ue, fe in exp])
    return (np.nanmean(np.abs(e)), np.nanmax(np.abs(e)),
            np.nanmean(e))


def per_mode(exp):
    e = []
    for ue, fe in exp:
        n, St, phi, ft = qs.mode_for_u(ue, CASE, True, 0)
        Qn = qs.LIU_MODE[n][0]
        e.append(100.0 * (model_f(ue, Qn) - fe) / fe)
    e = np.asarray(e)
    return (np.nanmean(np.abs(e)), np.nanmax(np.abs(e)),
            np.nanmean(e))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default=None,
                    help="实验 CSV（U,f）；缺省用内置 Fig.14(a) 数字化点")
    args = ap.parse_args()
    exp = load_exp(args.exp)

    Qs = np.geomspace(3.0, 50.0, 120)
    rows = [(Q,) + errors(Q, exp) for Q in Qs]
    arr = np.asarray(rows, float)
    np.savetxt(
        os.path.join(HERE, "LIU_compare_Q_scan.csv"), arr,
        delimiter=",",
        header="Q,mean_abs_err_pct,max_abs_err_pct,bias_pct",
        comments="")

    i_best = int(np.nanargmin(arr[:, 1]))
    Q_best = float(arr[i_best, 0])
    pm = per_mode(exp)
    e8 = errors(8.0, exp)
    e10 = errors(10.0, exp)

    print("%-10s %8s %8s %8s" % ("Q", "mean|e|%", "max|e|%", "bias%"))
    for q in (5, 6, 7, 7.5704, 8, 9, 10, 12, 15, 20, 30, 50):
        m, mx, b = errors(q, exp)
        print("%-10.4g %8.2f %8.2f %+8.2f" % (q, m, mx, b))
    print("per-mode   %8.2f %8.2f %+8.2f" % pm)
    print("best fixed Q=%.2f: mean=%.2f%%, max=%.2f%%, bias=%+.2f%%"
          % (Q_best, arr[i_best, 1], arr[i_best, 2], arr[i_best, 3]))

    # ---------------- 图 ----------------
    fig, ax = plt.subplots(figsize=(9.2, 5.6))
    ax.semilogx(arr[:, 0], arr[:, 1], "-", lw=1.8, color="#1f5fa8",
                label="mean |err|")
    ax.semilogx(arr[:, 0], arr[:, 2], "--", lw=1.4, color="#b3402a",
                label="max |err|")
    for q, lab, col in ((8.0, "Q=8", "#2ca02c"),
                        (10.0, "Q=10", "#9467bd")):
        ax.axvline(q, color=col, lw=1.0, ls=":")
        ax.text(q, 0.55, lab, color=col, fontsize=8,
                ha="center", va="bottom")
    ax.axvline(Q_best, color="0.3", lw=1.0, ls="-.")
    ax.text(Q_best, 4.75, "best Q=%.1f" % Q_best, color="0.3",
            fontsize=8, ha="left", va="top")
    ax.axhline(pm[0], color="#2ca02c", lw=0.8, ls="--", alpha=0.6)
    ax.text(3.1, pm[0] + 0.05, "per-mode mean %.2f%%" % pm[0],
            color="#2ca02c", fontsize=7.5, va="bottom")
    ax.set_xlabel("Q（固定扫参）")
    ax.set_ylabel("误差 (%)")
    ax.set_title(
        "Liu 实验：Q 对频率误差的影响（D=120, L=W=80 mm, "
        "f_e=585 Hz, kappa=0.61）")
    ax.grid(alpha=0.3, which="both")
    ax.legend(loc="upper right", fontsize=8)
    txt = ("Q=8 : mean %.2f%%, max %.2f%%\n"
           "Q=10: mean %.2f%%, max %.2f%%\n"
           "per-mode: mean %.2f%%, max %.2f%%\n"
           "best fixed Q=%.1f: mean %.2f%%, max %.2f%%"
           % (e8[0], e8[1], e10[0], e10[1], pm[0], pm[1],
              Q_best, arr[i_best, 1], arr[i_best, 2]))
    ax.text(0.99, 0.02, txt, transform=ax.transAxes, ha="right",
            va="bottom", fontsize=8,
            bbox=dict(boxstyle="round,pad=0.35", fc="white",
                      ec="0.78", alpha=0.9))
    fig.tight_layout()
    png = os.path.join(HERE, "LIU_compare_Q_scan.png")
    fig.savefig(png, dpi=165)
    plt.close(fig)
    print("saved:", png)
    print("saved:", os.path.join(HERE, "LIU_compare_Q_scan.csv"))


if __name__ == "__main__":
    main()
