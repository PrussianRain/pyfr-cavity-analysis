# -*- coding: utf-8 -*-
"""Tecplot ASCII ordered-zone 导出（Suite 共用）。

约定：
  · 输入 gu/gv 为米，fields 为 (ny,nx) 实数组；
  · 可选 mask（固体/无效）；默认取所有场的有限交集；
  · smooth_mm > 0 时逐场做 NaN 感知高斯平滑，平滑后仍恢复原掩膜；
  · 输出 I=nx, J=ny, DATAPACKING=BLOCK, ZONETYPE=ORDERED；
  · 无效点写 0，最后一个变量 valid=1/0 供 Tecplot Value Blanking。
"""
import os

import numpy as np

from flow_core import smooth_2d


def write_tecplot(path, gu, gv, fields, title="", zone="",
                  mask=None, smooth_mm=0.0, x_scale=1e3, y_scale=1e3,
                  x_name="X_mm", y_name="Y_mm"):
    gu = np.asarray(gu, float)
    gv = np.asarray(gv, float)
    ny, nx = len(gv), len(gu)
    names = list(fields)
    arrays = []
    for name in names:
        a = np.asarray(fields[name], float)
        if a.shape != (ny, nx):
            raise ValueError("场 %s 形状 %s，应为 (%d,%d)"
                             % (name, a.shape, ny, nx))
        arrays.append(a)

    if mask is None:
        ok = np.ones((ny, nx), bool)
        for a in arrays:
            ok &= np.isfinite(a)
    else:
        ok = np.asarray(mask, bool).copy()

    sm = float(smooth_mm or 0.0)
    if sm > 0:
        arrays = [smooth_2d(np.where(ok, a, np.nan), gu, gv, sm)
                  for a in arrays]
    out = [np.where(ok, np.nan_to_num(a, nan=0.0), 0.0) for a in arrays]
    valid = ok.astype(float)

    X, Y = np.meshgrid(gu * float(x_scale), gv * float(y_scale))
    cols = [(x_name, X), (y_name, Y)]
    cols += [(n, a) for n, a in zip(names, out)]
    if "valid" not in names:
        cols.append(("valid", valid))

    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write('TITLE = "%s"\n' % (title or "PyFR Suite Tecplot export"))
        fh.write("VARIABLES = " + ", ".join('"%s"' % n for n, _ in cols)
                 + "\n")
        fh.write('ZONE T="%s", I=%d, J=%d, DATAPACKING=BLOCK, '
                 'ZONETYPE=ORDERED\n' % (zone or "zone", nx, ny))
        for _, a in cols:
            np.savetxt(fh, np.asarray(a, float).ravel(order="C"),
                       fmt="%.8g")
    return path, os.path.getsize(path)
