# -*- coding: utf-8 -*-
"""把 Claire 论文的 (L,U) 分析映射到我们的 (D,U)。

映射关系
--------
Claire 的 L 是侧支腔的深度（3/4 波，f_a ≈ 3c/4L）；
我们的 D 是空腔深度（1/4 波深度模态，f_e(D) 由实验/论文表给出）。
我们的流向长度 L 固定，不是扫描量。

因此本模块不用 3c/4L，而用：
    f_e(D), kappa(D)  —— DEPTH_TABLE（论文 7 表 1 / 图 42）
    Rossiter: f_a(U) = U / [L (M + 1/kappa)]
    n_p = round(f_e / f_a),  f_np = f_a (n_p - gamma)
    Lambda(D,U) = 1 / [1 + (2Q (f_np-f_e)/f_e)^2]
    f_cav(D,U)  —— 两端口延迟模型（q_sweep_core.depth_u_scan）

输出：
    depth_out/claire_depth_maps.png
    depth_out/claire_depth_maps.csv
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

from q_sweep_core import (DEPTH_TABLE, depth_case, depth_u_scan,
                          liu_target)

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "depth_out")

# 我们的深度范围（mm）。60/50 只有预测 f_e，勾选实验值时自动退回预测值。
DS = np.array([50, 60, 70, 80, 90, 100, 110, 120], float)
US = np.arange(10.0, 30.01, 1.0)
Q0 = 10.0


_KS = np.array(sorted(DEPTH_TABLE), float)
_FE = np.array([DEPTH_TABLE[int(k)][0] for k in _KS])
_FP = np.array([DEPTH_TABLE[int(k)][1] for k in _KS])
_KA = np.array([DEPTH_TABLE[int(k)][2] for k in _KS])
_FEF = np.where(np.isfinite(_FE), _FE, _FP)


def _fe(D):
    """任意深度（含插值）的 f_e、kappa。"""
    D = float(D)
    fe = float(np.interp(D, _KS, _FEF))
    ka = float(np.interp(D, _KS, _KA))
    return fe, ka


def _maps():
    nd = DS.size
    nu = US.size
    NP = np.full((nd, nu), np.nan)
    FN = np.full((nd, nu), np.nan)
    LAM = np.full((nd, nu), np.nan)
    RD = np.full((nd, nu), np.nan)
    for i, D in enumerate(DS):
        fe, ka = _fe(D)
        cse = depth_case(D, use_exp=True)
        for j, U in enumerate(US):
            n, fa, Rd, gam, fnp = liu_target(
                U, cse["f_e"], cse["L"], cse["c"], cse["kappa"])
            NP[i, j] = n
            FN[i, j] = fnp
            RD[i, j] = Rd
            LAM[i, j] = 1.0 / (1.0 + (2.0 * Q0 *
                                      (fnp - cse["f_e"]) /
                                      cse["f_e"]) ** 2)
    return NP, FN, LAM, RD


def _fcav():
    r = depth_u_scan(DS, US, Q0, use_exp=True)
    nd, nu = DS.size, US.size
    FC = np.full((nd, nu), np.nan)
    for i in range(r["D"].size):
        id_ = int(np.argmin(np.abs(DS - r["D"][i])))
        iu = int(np.argmin(np.abs(US - r["U"][i])))
        FC[id_, iu] = r["f_cav"][i]
    return FC, r


def make():
    os.makedirs(OUT, exist_ok=True)
    NP, FN, LAM, RD = _maps()
    FC, scan = _fcav()

    # 深度方向插值到 1 mm，避免 pcolormesh 出现粗块
    Dd = np.arange(DS[0], DS[-1] + 0.5, 1.0)

    def _dense(M):
        return np.vstack([np.interp(Dd, DS, M[:, j])
                          for j in range(US.size)]).T

    FNd, LAMd, FCd = _dense(FN), _dense(LAM), _dense(FC)
    FEd = np.array([_fe(D)[0] for D in Dd])

    fig = plt.figure(figsize=(13.6, 8.4))
    gs = fig.add_gridspec(2, 3, hspace=0.38, wspace=0.34)

    # (a) 模态阶数
    axa = fig.add_subplot(gs[0, 0])
    im = axa.pcolormesh(US, DS, NP, shading="auto", cmap="tab20b")
    fig.colorbar(im, ax=axa, label=r"$n_p$", ticks=np.arange(2, 11))
    axa.set_xlabel("U (m/s)")
    axa.set_ylabel("D (mm)")
    axa.set_title(r"(a) Rossiter 模态 $n_p=\mathrm{round}(f_e/f_a)$")

    # (b) f_np 与 f_e 等值线
    axb = fig.add_subplot(gs[0, 1])
    im = axb.pcolormesh(US, Dd, FNd, shading="auto", cmap="viridis")
    axb.contour(US, Dd, FNd - FEd[:, None], levels=[0.0],
                colors="w", linewidths=1.2)
    fig.colorbar(im, ax=axb, label=r"$f_{np}$ (Hz)")
    axb.set_xlabel("U (m/s)")
    axb.set_ylabel("D (mm)")
    axb.set_title(r"(b) Rossiter 频率（白线 $f_{np}=f_e(D)$）")

    # (c) 耦合判据
    axc = fig.add_subplot(gs[0, 2])
    im = axc.pcolormesh(US, Dd, LAMd, shading="auto",
                        cmap="RdYlGn", vmin=0.0, vmax=1.0)
    axc.contour(US, Dd, LAMd, levels=[0.5], colors="k",
                linewidths=1.4)
    fig.colorbar(im, ax=axc, label=r"$\Lambda$")
    axc.set_xlabel("U (m/s)")
    axc.set_ylabel("D (mm)")
    axc.set_title(r"(c) 耦合判据 $\Lambda$（黑线 0.5）")

    # (d) 模型腔体分支频率
    axd = fig.add_subplot(gs[1, 0])
    im = axd.pcolormesh(US, Dd, FCd, shading="auto", cmap="magma")
    fig.colorbar(im, ax=axd, label=r"$f_{cav}$ (Hz)")
    axd.set_xlabel("U (m/s)")
    axd.set_ylabel("D (mm)")
    axd.set_title("(d) 两端口模型腔体分支频率")

    # (e) 固定 U 的 D 切片
    axe = fig.add_subplot(gs[1, 1])
    for U, col in zip([15.0, 20.0, 25.0], ["C0", "C1", "C2"]):
        j = int(np.argmin(np.abs(US - U)))
        axe.plot(DS, FC[:, j], "-o", ms=4, lw=1.5, color=col,
                 label=r"$f_{cav}$, U=%.0f" % U)
    axe.plot(DS, [_fe(D)[0] for D in DS], "k--", lw=1.3,
             label=r"$f_e(D)$")
    axe.set_xlabel("D (mm)")
    axe.set_ylabel("frequency (Hz)")
    axe.set_title("(e) 固定 U：f_cav(D) 与 f_e(D)")
    axe.legend(fontsize=7)
    axe.grid(alpha=0.3)

    # (f) 相对失谐
    axf = fig.add_subplot(gs[1, 2])
    DET = (FCd - FEd[:, None]) / FEd[:, None]
    im = axf.pcolormesh(US, Dd, DET, shading="auto", cmap="RdBu_r",
                        vmin=-0.15, vmax=0.15)
    fig.colorbar(im, ax=axf, label=r"$(f_{cav}-f_e)/f_e$")
    axf.set_xlabel("U (m/s)")
    axf.set_ylabel("D (mm)")
    axf.set_title("(f) 相对失谐")

    fig.suptitle("我们的 (D,U) 对应图：深度表 f_e(D)、kappa(D) + 两端口模型"
                 "（Q=%.0f）" % Q0)
    path = os.path.join(OUT, "claire_depth_maps.png")
    fig.savefig(path, dpi=155, bbox_inches="tight")
    plt.close(fig)

    # CSV 长表
    rows = []
    for i, D in enumerate(DS):
        fe, ka = _fe(D)
        for j, U in enumerate(US):
            rows.append((D, U, fe, ka, NP[i, j], FN[i, j], LAM[i, j],
                         RD[i, j], FC[i, j]))
    csv = os.path.join(OUT, "claire_depth_maps.csv")
    np.savetxt(csv, np.asarray(rows, float), delimiter=",",
               header="D_mm,U,fe,kappa,n_p,f_np,Lambda,Rd,f_cav",
               comments="")
    print("saved:", path)
    print("saved:", csv)
    return path, csv


def selftest():
    ok = True
    # D=120/U=20 应该落在 f_e=585 附近、Lambda 较高
    n, fa, Rd, gam, fnp = liu_target(20.0, 585.0, 0.080, 343.0, 0.61)
    print("D=120,U=20: n=%d, f_a=%.1f, f_np=%.1f, Rd=%.2f"
          % (n, fa, fnp, Rd))
    ok &= (np.isfinite(fnp) and 400 < fnp < 800)
    print("selftest:", "PASS" if ok else "FAIL")
    return bool(ok)


if __name__ == "__main__":
    import sys
    if "--selftest" in sys.argv:
        raise SystemExit(0 if selftest() else 1)
    make()
