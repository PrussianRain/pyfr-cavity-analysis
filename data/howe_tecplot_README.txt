howe_tecplot.dat — Tecplot ASCII ordered zone
================================================
Source: howe.npz (Suite Howe export)
Zone: I=400 (x), J=400 (y), DATAPACKING=BLOCK, ZONETYPE=ORDERED

Variables
---------
1  X_mm           x [mm]
2  Y_mm           y [mm]
3  PH_W_m3        Howe source P_H [W/m^3]
4  P11_W_m3       P11 [W/m^3]
5  P12_W_m3       P12 [W/m^3]
6  P21_W_m3       P21 [W/m^3]
7  P22_W_m3       P22 [W/m^3]
8  pa_mag_Pa      |p_a| [Pa]
9  pa_phase_deg   phase(p_a) [deg]
10 pa_re_Pa       Re(p_a) [Pa]
11 pa_im_Pa       Im(p_a) [Pa]
12 ua_mag_m_s     |u_a| [m/s]
13 ua_re_m_s      Re(u_a) [m/s]
14 ua_im_m_s      Im(u_a) [m/s]
15 va_mag_m_s     |v_a| [m/s]
16 va_re_m_s      Re(v_a) [m/s]
17 va_im_m_s      Im(v_a) [m/s]
18 om0_1_s        Ω0 [1/s]
19 valid          1 = fluid, 0 = solid/invalid

Invalid points are written as 0 (Tecplot ASCII does not accept "nan").
To hide them in Tecplot 360:
  Plot -> Blanking -> Value Blanking
  constraint: valid = 0    (or valid < 0.5)

Smooth version
-------------
howe_tecplot_smooth.dat is the same zone/fields after a NaN-aware 0.5 mm
Gaussian smooth.  It removes the ~1 mm column striations at the cavity
mouth (P22 differentiates the interpolated slice velocity).  At 555 Hz the
acoustic wavelength is ~0.62 m, so 0.5 mm is negligible for the acoustics.

Regenerate:
  python ..\Suite\convert_howe_tecplot.py howe.npz
  python ..\Suite\convert_howe_tecplot.py howe.npz --smooth-mm 0.5
