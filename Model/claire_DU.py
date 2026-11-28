# -*- coding: utf-8 -*-
"""Claire 式图，但坐标是 (D,U)。

对应论文 Fig. 7：
  (a) Re λ_m(D,U) 地图 + Re=0 边界
  (b) Im λ_m/2π(D,U) 地图
  (c) 固定 D 的增长率随 U
  (d) 固定 D 的 f_cav 与 f_e(D)
  (e) 相对失谐 (f_cav-f_e)/f_e
  (f) D=120 mm 的复平面根轨迹

模型：两端口 + 延迟闭环（model_core.delayed_*），
深度参数 f_e(D)、kappa(D) 来自 q_sweep_core.DEPTH_TABLE。
增益 G 固定为参考工况 (D=120 mm, U=20 m/s) 的临界增益；
这样参考点附近 Re λ≈0，其余 (D,U) 的增长率表示
“同一增益下几何/来流改变后是更稳定还是更不稳定”。

输出：
  depth_out/claire_DU_stability.png
  depth_out/claire_DU_stability.csv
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
from q_sweep_core import depth_case, mode_for_u, _param

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "depth_out")

DS = np.array([50, 60, 70, 80, 90, 100, 110, 120], float)
US = np.arange(10.0, 30.01, 1.0)
Q0 = 10.0
REF = (120.0, 20.0)
# 固定增益取参考工况临界增益的 0.8 倍：
# 1.0 时几乎全域略不稳定，看不出边界；0.8 时出现清晰的稳定/不稳定区。
GAIN_FACTOR = 0.8


def _base_param(D, U, Q=Q0):
    cse = depth_case(D, use_exp=True)
    n, St, phi, ft = mode_for_u(U, cse, False, 0)
    p, G, gc = _param(Q, U, cse, St, phi, n, 0.10)
    return p, n, cse


def _ref_gain():
    p, n, cse = _base_param(*REF)
    return p["G"]


def _acoustic_root(p, fe, nscan=1000):
    """取离 f_e 最近的声学根。"""
    rs = [z for z in mc.delayed_roots(p, nscan=nscan)
          if z.imag > 0 and np.isfinite(z.real)]
    if not rs:
        return None
    return min(rs, key=lambda z: abs(z.imag / (2 * np.pi) - fe))


def _maps(G0):
    nd, nu = DS.size, US.size
    GR = np.full((nd, nu), np.nan)
    FR = np.full((nd, nu), np.nan)
    FE = np.full((nd, nu), np.nan)
    for i, D in enumerate(DS):
        for j, U in enumerate(US):
            p, n, cse = _base_param(D, U)
            p["G"] = G0
            p["K_r"] = G0 / p["K_e"] if p["K_e"] else 0.0
            z = _acoustic_root(p, cse["f_e"])
            FE[i, j] = cse["f_e"]
            if z is not None:
                GR[i, j] = z.real
                FR[i, j] = z.imag / (2 * np.pi)
    return GR, FR, FE


def make():
    os.makedirs(OUT, exist_ok=True)
    G0 = _ref_gain() * GAIN_FACTOR
    print("reference G =", G0)
    GR, FR, FE = _maps(G0)

    fig = plt.figure(figsize=(13.8, 8.4))
    gs = fig.add_gridspec(2, 3, hspace=0.38, wspace=0.34)

    # (a) 增长率地图
    axa = fig.add_subplot(gs[0, 0])
    vmax = np.nanpercentile(np.abs(GR), 98)
    im = axa.pcolormesh(US, DS, GR, shading="auto", cmap="RdBu_r",
                        vmin=-vmax, vmax=vmax)
    axa.contour(US, DS, GR, levels=[0.0], colors="k", linewidths=1.3)
    fig.colorbar(im, ax=axa, label=r"$\mathrm{Re}\,\lambda$ (rad/s)")
    axa.set_xlabel("U (m/s)")
    axa.set_ylabel("D (mm)")
    axa.set_title("(a) 增长率地图（黑线 Re λ=0）")

    # (b) 频率地图
    axb = fig.add_subplot(gs[0, 1])
    im = axb.pcolormesh(US, DS, FR, shading="auto", cmap="inferno")
    axb.contour(US, DS, FR - FE, levels=[0.0], colors="w",
                linewidths=1.0)
    fig.colorbar(im, ax=axb, label=r"$f_{cav}$ (Hz)")
    axb.set_xlabel("U (m/s)")
    axb.set_ylabel("D (mm)")
    axb.set_title("(b) 声学分支频率（白线 f_cav=f_e）")

    # (c) 固定 D 的增长率切片
    axc = fig.add_subplot(gs[0, 2])
    for D, col in zip([120, 100, 80, 60], ["C0", "C1", "C2", "C3"]):
        i = int(np.argmin(np.abs(DS - D)))
        axc.plot(US, GR[i], "-o", ms=3, lw=1.4, color=col,
                 label="D=%.0f" % D)
    axc.axhline(0.0, color="k", ls="--", lw=1.0)
    axc.set_xlabel("U (m/s)")
    axc.set_ylabel(r"$\mathrm{Re}\,\lambda$ (rad/s)")
    axc.set_title("(c) 固定 D：增长率随 U")
    axc.legend(fontsize=7)
    axc.grid(alpha=0.3)

    # (d) 固定 D 的 f_cav 与 f_e(D)
    axd = fig.add_subplot(gs[1, 0])
    for D, col in zip([120, 100, 80, 60], ["C0", "C1", "C2", "C3"]):
        i = int(np.argmin(np.abs(DS - D)))
        axd.plot(US, FR[i], "-o", ms=3, lw=1.4, color=col,
                 label="D=%.0f" % D)
        axd.axhline(FE[i, 0], color=col, ls=":", lw=1.0)
    axd.set_xlabel("U (m/s)")
    axd.set_ylabel("frequency (Hz)")
    axd.set_title("(d) f_cav(U)（点线为 f_e(D)）")
    axd.legend(fontsize=7)
    axd.grid(alpha=0.3)

    # (e) 相对失谐
    axe = fig.add_subplot(gs[1, 1])
    DET = (FR - FE) / FE
    im = axe.pcolormesh(US, DS, DET, shading="auto", cmap="RdBu_r",
                        vmin=-0.15, vmax=0.15)
    fig.colorbar(im, ax=axe, label=r"$(f_{cav}-f_e)/f_e$")
    axe.set_xlabel("U (m/s)")
    axe.set_ylabel("D (mm)")
    axe.set_title("(e) 相对失谐")

    # (f) D=120 的复平面根轨迹
    axf = fig.add_subplot(gs[1, 2])
    i = int(np.argmin(np.abs(DS - 120)))
    for j, U in enumerate(US):
        if not np.isfinite(GR[i, j]):
            continue
        axf.plot(GR[i, j], FR[i, j], "o", ms=3.2,
                 color=plt.cm.viridis(j / max(1, US.size - 1)))
    axf.axvline(0.0, color="r", ls="--", lw=1.0)
    axf.set_xlabel(r"$\mathrm{Re}\,\lambda$ (rad/s)")
    axf.set_ylabel(r"$f_{cav}$ (Hz)")
    axf.set_title("(f) D=120 mm：Re–f 根轨迹（颜色=U）")
    axf.grid(alpha=0.3)

    fig.suptitle("Claire 式 (D,U) 稳定性图：两端口模型，"
                 "G = %.1f × Gcrit(D=120, U=20)" % GAIN_FACTOR)
    path = os.path.join(OUT, "claire_DU_stability.png")
    fig.savefig(path, dpi=155, bbox_inches="tight")
    plt.close(fig)

    rows = []
    for i, D in enumerate(DS):
        for j, U in enumerate(US):
            rows.append((D, U, FE[i, j], FR[i, j], GR[i, j],
                         (FR[i, j] - FE[i, j]) / FE[i, j]))
    csv = os.path.join(OUT, "claire_DU_stability.csv")
    np.savetxt(csv, np.asarray(rows, float), delimiter=",",
               header="D_mm,U,fe,f_cav,growth,detuning", comments="")
    print("saved:", path)
    print("saved:", csv)
    return path, csv


def selftest():
    G0 = _ref_gain()
    p, n, cse = _base_param(*REF)
    p["G"] = G0
    p["K_r"] = G0 / p["K_e"] if p["K_e"] else 0.0
    z = _acoustic_root(p, cse["f_e"])
    print("G0=%.4f, root=%s" % (G0, z))
    ok = z is not None and abs(z.real) < 30.0
    print("selftest:", "PASS" if ok else "FAIL")
    return bool(ok)


if __name__ == "__main__":
    import sys
    if "--selftest" in sys.argv:
        raise SystemExit(0 if selftest() else 1)
    make()
