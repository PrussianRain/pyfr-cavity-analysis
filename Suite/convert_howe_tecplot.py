# -*- coding: utf-8 -*-
"""Convert howe.npz to a Tecplot ASCII ordered zone (.dat).

Usage:
  python convert_howe_tecplot.py <howe.npz> [out.dat] [--smooth-mm 0.5]

--smooth-mm applies a NaN-aware Gaussian smooth (mm) to the fields before
writing.  It removes the ~1 mm column striations at the cavity mouth that
come from differentiating the interpolated slice velocity; 0.5 mm is
negligible at 555 Hz (acoustic wavelength ~0.62 m).
"""
import argparse
import os

import numpy as np
from scipy.ndimage import gaussian_filter


def _smooth(a, gu, gv, mm):
    """NaN-aware normalized Gaussian smooth on a regular grid (mm)."""
    if mm is None or mm <= 0:
        return np.asarray(a, float)
    a = np.asarray(a, float)
    sx = float(mm) * 1e-3 / abs(gu[1] - gu[0])
    sy = float(mm) * 1e-3 / abs(gv[1] - gv[0])
    nan = ~np.isfinite(a)
    if not nan.any():
        return gaussian_filter(a, (sy, sx), mode="nearest")
    W = gaussian_filter((~nan).astype(float), (sy, sx), mode="nearest")
    A = gaussian_filter(np.where(nan, 0.0, a), (sy, sx), mode="nearest")
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(W > 1e-8, A / W, np.nan)


def main(src, dst=None, smooth_mm=0.0):
    d = np.load(src, allow_pickle=True)
    gu = np.asarray(d["gu"], float)      # x [m]
    gv = np.asarray(d["gv"], float)      # y [m]
    ny, nx = np.asarray(d["PH"]).shape

    def arr(k):
        return np.asarray(d[k], float)

    pa_re, pa_im = arr("pa_re"), arr("pa_im")
    ua_re, ua_im = arr("ua_re"), arr("ua_im")
    va_re, va_im = arr("va_re"), arr("va_im")
    PH = arr("PH")
    p11, p12, p21, p22 = arr("P11"), arr("P12"), arr("P21"), arr("P22")
    om0 = arr("om0")

    # Tecplot's ASCII reader rejects the token "nan".  Write invalid points
    # as 0 and keep the "valid" variable for value blanking.
    val_b = (np.isfinite(PH) & np.isfinite(pa_re)
             & np.isfinite(ua_re) & np.isfinite(om0))
    valid = val_b.astype(float)

    def clean(a):
        if smooth_mm and float(smooth_mm) > 0:
            a = _smooth(a, gu, gv, float(smooth_mm))
        return np.where(val_b, np.nan_to_num(a, nan=0.0), 0.0)

    pa_re, pa_im = clean(pa_re), clean(pa_im)
    ua_re, ua_im = clean(ua_re), clean(ua_im)
    va_re, va_im = clean(va_re), clean(va_im)
    PH, p11, p12, p21, p22 = map(clean, (PH, p11, p12, p21, p22))
    om0 = clean(om0)
    pa_mag = np.hypot(pa_re, pa_im)
    pa_ph = np.rad2deg(np.angle(pa_re + 1j * pa_im))
    ua_mag = np.hypot(ua_re, ua_im)
    va_mag = np.hypot(va_re, va_im)

    # C order: for each J (y), I (x) varies fastest — matches I=nx, J=ny
    X, Y = np.meshgrid(gu * 1e3, gv * 1e3)   # mm
    fields = [
        ("X_mm", X),
        ("Y_mm", Y),
        ("PH_W_m3", PH),
        ("P11_W_m3", p11),
        ("P12_W_m3", p12),
        ("P21_W_m3", p21),
        ("P22_W_m3", p22),
        ("pa_mag_Pa", pa_mag),
        ("pa_phase_deg", pa_ph),
        ("pa_re_Pa", pa_re),
        ("pa_im_Pa", pa_im),
        ("ua_mag_m_s", ua_mag),
        ("ua_re_m_s", ua_re),
        ("ua_im_m_s", ua_im),
        ("va_mag_m_s", va_mag),
        ("va_re_m_s", va_re),
        ("va_im_m_s", va_im),
        ("om0_1_s", om0),
        ("valid", valid),
    ]
    base = os.path.splitext(src)[0]
    if dst:
        out = dst
    elif smooth_mm and float(smooth_mm) > 0:
        out = base + "_tecplot_smooth.dat"
    else:
        out = base + "_tecplot.dat"
    f0 = float(d["f0"])
    N = int(d["N"])
    with open(out, "w", encoding="utf-8", newline="\n") as fh:
        fh.write('TITLE = "PyFR deep cavity Howe fields"\n')
        fh.write("VARIABLES = " + ", ".join('"%s"' % k for k, _ in fields)
                 + "\n")
        fh.write('ZONE T="Howe f0=%.3f Hz N=%d", I=%d, J=%d, '
                 'DATAPACKING=BLOCK, ZONETYPE=ORDERED\n' % (f0, N, nx, ny))
        for name, a in fields:
            np.savetxt(fh, np.asarray(a, float).ravel(order="C"),
                       fmt="%.7g")
    print("written", out, "%.2f MB" % (os.path.getsize(out) / 1e6))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("src", help="howe.npz")
    ap.add_argument("dst", nargs="?", default=None, help="output .dat")
    ap.add_argument("--smooth-mm", type=float, default=0.0,
                    help="Gaussian smooth in mm (e.g. 0.5)")
    a = ap.parse_args()
    main(a.src, a.dst, a.smooth_mm)
