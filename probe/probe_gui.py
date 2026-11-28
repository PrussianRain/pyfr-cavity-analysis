# -*- coding: utf-8 -*-
"""
probe_gui.py —— probe3d.csv 交互分析界面（时序 + PSD + SPL + 小波时频）

功能
  1. 文件选择 / 读取（自动识别表头，按 (x,y,z) 分组为测点）
  2. 时序信号图：分格或叠图，可选物理量（p/u/v/w/rho）、去均值
  3. 指定时间范围（ms，相对文件首个样本），快捷按钮：全段 / 前/后 50% / 峰值±20 ms
  4. PSD 折线图：Hann/Hamming/矩形/Blackman 窗，Welch 分段平均，对数或线性频率轴
  5. SPL 页：1/3 或 1 倍频程带声压级（可 A 计权），总级 / 带限级，时序 SPL 包络
  6. 小波时频页：Morlet 连续小波（FFT 实现），对数/线性频轴，dB / 线性 /
     无量纲（归一化到本测点或全选最大值，0–1）三种色标，最强频率脊线，
     鼠标悬停给出该时刻的最强频率与电平，能量最大点标注
  7. 坐标可调：手动输入 X/Y 范围、读取当前视图范围、工具栏缩放平移
  8. 导出当前图 PNG、PSD / SPL / 小波数据 CSV
  9. 时序信号按测点拆列导出 CSV：单文件，每个测点（及物理量）一列，
     可选全部物理量、SPL 包络、按 N 点抽稀，作用于勾选测点与当前时间窗；
     p 列先减 101325 Pa（绝对静压 → 脉动压）；所有时域列以 17 位有效数字
     写出（float64 无损往返，小量小数位不会被截断）
 10. 庞加莱 / Floquet 页（三变量）：状态向量 = 前缘 p、远场 p、剪切层 v，
     各自 Z-score；触发可用外部测点（后缘 p / 剪切层 p），也可用状态内
     变量（前缘 p / 远场 p / 剪切层 v，后者自动从状态向量中剔除）；
     触发做窄带通后按上升过零取截面；可选双频各自带通（自动取触发谱
     两个主峰，或手输 f1/f2），每个频带独立做状态带通和返回映射；
     可自动检测稳定段：对触发带通信号做滑窗 RMS，用后 30% 作平台参考，
     找不到平台时明确警告；单频模式可勾选“状态同带通”，只分析目标频带；
     可勾选状态变量（前缘 p / 远场 p / 剪切层 v）；只剩 1 个变量时
     Floquet 退化为标量乘子，相图改用 Hilbert 解析信号 X–H(X)；
     多变量时给 PCA 相图并叠加截面点；输出 Poincaré 距离、仿射/差值
     返回映射 A、Floquet 乘子、条件数与拟合残差，并可导出 CSV/PNG

用法
  python probe_gui.py [probe3d.csv]
  自检：  python probe_gui.py --selftest probe3d.csv
"""
import os
import sys
import traceback
import warnings

import numpy as np
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.patheffects as pe
matplotlib.rcParams.update({
    "font.sans-serif": ["Microsoft YaHei", "SimHei", "SimSun", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "font.size": 9,
})
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk

import tkinter as tk
from tkinter import ttk, filedialog, messagebox

# ---------------------------------------------------------------- 常量 / 配色
SURF, INK1, INK2, MUTED, GRID, BASE = (
    "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7")
C4 = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#8f6bbd", "#d84a79"]
PREF0 = 2e-5                      # 20 µPa
P_ATM = 101325.0                  # 标准大气压 [Pa]：时序导出 p 时先减去
PK_ZP = 16                        # 峰定位用的补零倍数（频率精度 ≈ df/16）
PK_HEAD = 0.13                    # PSD 面板顶部留白比例（给峰标注留位置）

QTY = [("p",   "p      [Pa]"),
       ("u",   "u      [m/s]"),
       ("v",   "v      [m/s]"),
       ("w",   "w      [m/s]"),
       ("rho", "rho    [kg/m³]")]
QTY_LABEL = dict(QTY)
QTY_KEY = {v: k for k, v in QTY}
QTY_UNIT = {"p": "Pa", "u": "m/s", "v": "m/s", "w": "m/s", "rho": "kg/m³"}

WINDOWS = ["Hann", "Hamming", "Blackman", "矩形"]
DEMEAN = ["去均值", "去趋势", "不去"]
WAVE_CMAPS = ["viridis", "magma", "cividis", "Blues"]


# ---------------------------------------------------------------- 数据读取
def _isfloat(s):
    try:
        float(s)
        return True
    except Exception:
        return False


class ProbeData:
    """一个 probe csv 的全部内容，按 (x,y,z) 分成若干时间序列。"""

    def __init__(self, path):
        self.path = path
        self.name = os.path.basename(path)

        with open(path, encoding="utf-8", errors="replace") as fh:
            first = fh.readline()

        cols = [c.strip() for c in first.split(",")]
        if len(cols) < 2 or _isfloat(cols[0]) or _isfloat(cols[1]):
            skip, names = 0, None                       # 没有表头
        else:
            skip, names = 1, [c.lower() for c in cols]

        arr = np.loadtxt(path, delimiter=",", skiprows=skip, comments="#",
                         ndmin=2, dtype=np.float64)
        if arr.size == 0:
            raise ValueError("文件里没有数值数据")

        def idx(name, default):
            if names and name in names:
                return names.index(name)
            if arr.shape[1] <= default:
                raise ValueError("列数不足，找不到 %r 列" % name)
            return default

        it = idx("t", 0)
        ixyz = [idx("x", 1), idx("y", 2), idx("z", 3)]
        icol = {q: idx(q, 4 + k) for k, (q, _) in enumerate(QTY)}

        t_all = arr[:, it]
        kp = np.round(arr[:, ixyz], 6)                  # 测点坐标作为分组键
        keep = np.isfinite(t_all)
        for c in icol.values():
            keep &= np.isfinite(arr[:, c])
        t_all, kp = t_all[keep], kp[keep]
        arr = arr[keep]

        keys, inv, cnt = np.unique(kp, axis=0, return_inverse=True, return_counts=True)
        inv = inv.ravel()
        order = np.argsort(inv, kind="stable")
        bounds = np.concatenate([[0], np.cumsum(cnt)])

        self.series = []
        for j, xyz in enumerate(keys):
            m = order[bounds[j]:bounds[j + 1]]
            o = np.argsort(t_all[m], kind="stable")     # 时间单调
            m = m[o]
            s = {"label": "pt%d" % j, "xyz": tuple(float(v) for v in xyz),
                 "t": t_all[m], "q": {q: arr[m, c] for q, c in icol.items()}}
            s["fs"] = 1.0 / np.median(np.diff(s["t"])) if len(m) > 1 else 0.0
            s["n"] = len(m)
            self.series.append(s)

        self.t0 = min(s["t"][0] for s in self.series)
        self.t1 = max(s["t"][-1] for s in self.series)
        self.fs = float(np.median([s["fs"] for s in self.series if s["fs"] > 0]))
        for s in self.series:
            s["rel"] = (s["t"] - self.t0) * 1e3          # ms

    # ---- 便捷访问
    def labels(self):
        return [s["label"] for s in self.series]

    def summary(self):
        return ("%s\n%d 测点 × %d 点   fs = %.3f kHz\n"
                "t = %.6f .. %.6f s   (%.2f ms)\n"
                "采样间隔 dt = %.4g s   df(整段) = %.2f Hz"
                % (self.name, len(self.series), self.series[0]["n"], self.fs / 1e3,
                   self.t0, self.t1, (self.t1 - self.t0) * 1e3,
                   1.0 / self.fs, self.fs / self.series[0]["n"]))

    def short(self):
        return ("%s   %d 测点 × %d 点   fs=%.3f kHz   %.2f ms"
                % (self.name, len(self.series), self.series[0]["n"],
                   self.fs / 1e3, (self.t1 - self.t0) * 1e3))


# ---------------------------------------------------------------- PSD
def _window(name, n):
    if name == "矩形":
        return np.ones(n)
    if name == "Hamming":
        return np.hamming(n)
    if name == "Blackman":
        return np.blackman(n)
    return np.hanning(n)


def _seg_plan(n, nseg, overlap):
    """Welch 分段方案：返回 (段长, 步进, 实际平均段数)。"""
    nseg = int(max(1, min(int(nseg), max(1, n // 16))))
    seglen = max(8, n // nseg)
    step = max(1, int(round(seglen * (1.0 - float(overlap) / 100.0))))
    cnt = 1 + max(0, (n - seglen) // step)
    return seglen, step, cnt


def psd_welch(x, fs, winname="Hann", nseg=1, overlap=50, demean="去均值", nfft=None,
              pad=None):
    """单边 PSD，Parseval 归一到密度 [unit²/Hz]：∫P df ≈ var(x)。

    nfft > seglen（或 pad=k 等价于 nfft=k*seglen）时补零：只插值、不增加信息，
    频率网格变密，峰位置能落到 bin 之间；倍频程带积分也不会出现空带。
    """
    x = np.asarray(x, float)
    n = len(x)
    if n < 16:
        raise ValueError("样本太少（%d 点）" % n)
    seglen, step, _ = _seg_plan(n, nseg, overlap)
    w = _window(winname, seglen)
    U = float((w ** 2).sum())
    if nfft is not None:
        nf = int(max(nfft, seglen))
    elif pad:
        nf = int(seglen * max(1, int(pad)))
    else:
        nf = seglen
    f = np.fft.rfftfreq(nf, 1.0 / fs)
    even = (nf % 2 == 0)
    idx = np.arange(seglen)

    acc = np.zeros(len(f))
    cnt = 0
    start = 0
    while start + seglen <= n:
        seg = x[start:start + seglen]
        if demean == "去均值":
            seg = seg - seg.mean()
        elif demean == "去趋势":
            seg = seg - np.polyval(np.polyfit(idx, seg, 1), idx)
        X = np.fft.rfft(seg * w, n=nf)
        P = 2.0 * np.abs(X) ** 2 / (fs * U)
        P[0] /= 2.0
        if even:
            P[-1] /= 2.0
        acc += P
        cnt += 1
        start += step
    P = acc / max(cnt, 1)
    info = {"nseg": cnt, "seglen": seglen, "df": fs / seglen,
            "df_fft": fs / nf,
            "enbw": fs * U / (seglen * float(w.mean()) ** 2) / 1.0,
            "overlap": 100.0 * (1 - step / seglen) if seglen else 0.0}
    return f, P, info


def _background(y, span):
    """局部中值背景（按 span 点分组取中值再插值），用来算峰的突出度。"""
    n = len(y)
    span = max(1, int(span))
    if span >= n:
        return np.full(n, float(np.median(y)))
    edges = np.arange(0, n, span)
    med = np.array([np.median(y[a:a + span]) for a in edges])
    centers = edges + 0.5 * span
    return np.interp(np.arange(n), centers, med)


def find_peaks(f, y, ntop=3, fmin=40.0, fmax=None, min_sep=None, prom_db=3.0,
               band=None):
    """在（已补零的）谱线上找显著峰，返回 [(f, y), ...]，按幅值降序。

    y 必须是 dB。判据：
      · 局部极大值（不必平滑，补零网格已经足够密）
      · 高出局部中值背景 prom_db 以上（把噪声毛刺挡掉）
      · 两个峰之间至少隔 min_sep Hz（默认一个分辨率元）
    """
    y = np.asarray(y, float)
    f = np.asarray(f, float)
    sel = f >= fmin
    if fmax:
        sel &= f <= fmax
    ii = np.where(sel)[0]
    if len(ii) < 9:
        return []
    fs_, ys_ = f[ii], y[ii]
    step = float(fs_[1] - fs_[0]) if len(fs_) > 1 else 1.0
    if step <= 0:
        return []

    bg = _background(ys_, band if band else max(9.0 / step, 9))
    loc = np.where((ys_[1:-1] > ys_[:-2]) & (ys_[1:-1] >= ys_[2:]))[0] + 1
    if len(loc) == 0:
        return []
    loc = loc[(ys_[loc] - bg[loc]) >= prom_db]
    if len(loc) == 0:
        return []
    loc = loc[np.argsort(ys_[loc])[::-1]]

    if min_sep is None:
        min_sep = 2.0 * step
    out = []
    for i in loc:
        y0, y1, y2 = ys_[i - 1], ys_[i], ys_[i + 1]
        den = (y0 - 2 * y1 + y2)
        d = 0.5 * (y0 - y2) / den if den != 0 else 0.0
        d = float(np.clip(d, -1.0, 1.0))
        fi = float(fs_[i] + d * step)
        yi = float(y1 - 0.25 * (y0 - y2) * d)
        if any(abs(fi - o[0]) < min_sep for o in out):
            continue
        out.append((fi, yi))
        if len(out) >= ntop:
            break
    return out


# ---------------------------------------------------------------- 小波
def freq_grid(f1, f2, nf, logf=True):
    """频率网格；对数网格保证 pcolormesh 各格宽度合理。"""
    f1 = max(float(f1), 1e-3)
    f2 = max(float(f2), f1 * 1.01)
    nf = int(max(8, min(nf, 2000)))
    return np.geomspace(f1, f2, nf) if logf else np.linspace(f1, f2, nf)


def freq_edges(f, logf=True):
    """pcolormesh 需要的频带边界（cell edges）。"""
    f = np.asarray(f, float)
    if len(f) < 2:
        return np.array([f[0] * 0.9, f[0] * 1.1])
    e = np.empty(len(f) + 1)
    if logf:
        e[1:-1] = np.sqrt(f[:-1] * f[1:])
        e[0] = f[0] ** 2 / e[1]
        e[-1] = f[-1] ** 2 / e[-2]
    else:
        e[1:-1] = 0.5 * (f[:-1] + f[1:])
        e[0] = max(0.0, f[0] - 0.5 * (f[1] - f[0]))
        e[-1] = f[-1] + 0.5 * (f[-1] - f[-2])
    return e


def morlet_cwt(x, fs, freqs, omega0=6.0):
    """复 Morlet 连续小波变换（纯 numpy FFT 实现）。

    小波  psi(t) = exp(i·2πf·t) · exp(-t²/2σ²)，σ = ω0/(2πf)，
    即相对带宽 Δf/f = 1/ω0 的恒 Q 分析。频域实现：对每个 f 乘一个
    单边高斯带通后 IFFT；两端按 4σ 镜像延拓，减小边界截断影响。

    返回 W(f, n)：复小波系数。对幅值 A 的正弦，|W| ≈ A，
    因此局部 RMS = |W|/√2（与 PSD 的谱积分在单音上一致）。
    """
    x = np.asarray(x, float)
    n = len(x)
    if n < 16:
        raise ValueError("样本太少（%d 点）" % n)
    freqs = np.asarray(freqs, float)
    sigma = omega0 / (2.0 * np.pi * freqs)          # 秒
    pad = int(np.ceil(4.0 * sigma.max() * fs))      # 样点
    pad = int(min(max(pad, 0), n))
    xp = np.pad(x, pad, mode="reflect") if pad else x
    nfft = 1 << int(np.ceil(np.log2(len(xp))))
    X = np.fft.fft(xp, nfft)
    nu = np.fft.fftfreq(nfft, 1.0 / fs)

    W = np.empty((len(freqs), n), complex)
    k2 = 2.0 * np.pi ** 2
    for i, (f, s) in enumerate(zip(freqs, sigma)):
        H = np.exp(-k2 * s * s * (nu - f) ** 2)
        H[nu <= 0] = 0.0                            # 解析小波：只保留正频率
        W[i] = 2.0 * np.fft.ifft(X * H)[pad:pad + n]
    return W


def block_mean(A, block, t=None):
    """沿时间轴按 block 点求均值（能量平均），返回 (均值, 时间中心, 边界)。

    t 给定时边界用真实时间（ms），否则用样点序号。
    """
    A = np.asarray(A)
    n = A.shape[1]
    block = int(max(1, min(block, n)))
    idx = np.arange(0, n, block)
    cnt = np.diff(np.append(idx, n)).astype(float)
    M = np.add.reduceat(A, idx, axis=1) / cnt
    c = idx + (cnt - 1) / 2.0
    if t is not None:
        t = np.asarray(t, float)
        dt = float(np.median(np.diff(t))) if len(t) > 1 else 0.0
        centers = t[np.clip(np.round(c).astype(int), 0, n - 1)]
        b0 = t[idx] - 0.5 * dt
        b1 = t[np.minimum(idx + cnt.astype(int), n) - 1] + 0.5 * dt
    else:
        centers, b0, b1 = c, idx - 0.5, idx + cnt - 0.5
    edges = np.append(b0, b1[-1])
    return M, centers, edges


def _medfilt1(y, k):
    """一维滑动中值（numpy 实现），用于把脊线抹平一点。"""
    y = np.asarray(y, float)
    k = int(max(1, min(k, len(y))))
    if k <= 1:
        return y
    pad = k // 2
    yp = np.pad(y, (pad, k - 1 - pad), mode="edge")
    return np.median(np.lib.stride_tricks.sliding_window_view(yp, k), axis=1)


# ---------------------------------------------------------------- 庞加莱 / Floquet
PF_TARGETS = [
    ("p_LE",  "p", (0.000, -0.010, 0.030)),   # 前缘附近
    ("p_far", "p", (0.080,  0.470, 0.030)),   # 远场
    ("v_mid", "v", (0.040,  0.013, 0.030)),   # 剪切层中部
]
# 触发信号若取自状态向量，必须把该变量从状态向量中剔除；
# 否则截面条件 X 落在超平面上，A 不可辨识。
# 第四项 = 被剔除的状态变量名（None 表示外部触发，不剔除）
PF_TRIGGERS = {
    "te":      ("后缘 p", "p", (0.080, 0.013, 0.030), None),
    "midp":    ("剪切层 p", "p", (0.040, 0.013, 0.030), None),
    "far":     ("远场 p", "p", (0.080, 0.470, 0.030), "p_far"),
    "leading": ("前缘 p", "p", (0.000, -0.010, 0.030), "p_LE"),
    "vmid":    ("剪切层 v", "v", (0.040, 0.013, 0.030), "v_mid"),
}


def _nearest_series(series, xyz):
    """按坐标找最近的测点，返回 (series, 距离 m)。"""
    best, bd = None, np.inf
    xyz = np.asarray(xyz, float)
    for s in series:
        d = float(np.linalg.norm(np.asarray(s["xyz"], float) - xyz))
        if d < bd:
            best, bd = s, d
    return best, bd


def _bandpass_fft(x, dt, f0, frac=0.25):
    """FFT 零相位带通：保留 f0(1±frac)，边缘余弦过渡。"""
    x = np.asarray(x, float)
    n = len(x)
    if n < 8 or not np.isfinite(f0) or f0 <= 0 or dt <= 0:
        return x - x.mean()
    x0 = x - x.mean()
    F = np.fft.rfft(x0)
    fr = np.fft.rfftfreq(n, dt)
    lo = max(0.0, float(f0) * (1.0 - frac))
    hi = float(f0) * (1.0 + frac)
    H = np.zeros_like(fr)
    H[(fr >= lo) & (fr <= hi)] = 1.0
    w = 0.2 * (hi - lo)
    if w > 0:
        a = (fr >= lo) & (fr < lo + w)
        H[a] = 0.5 * (1.0 - np.cos(np.pi * (fr[a] - lo) / w))
        b = (fr > hi - w) & (fr <= hi)
        H[b] = 0.5 * (1.0 + np.cos(np.pi * (fr[b] - (hi - w)) / w))
    return np.fft.irfft(F * H, n)


def _analytic_signal(x):
    """FFT Hilbert 解析信号：z = x + i H(x)，用于一维相图。"""
    x = np.asarray(x, float)
    n = len(x)
    X = np.fft.fft(x - x.mean())
    h = np.zeros(n)
    h[0] = 1.0
    if n % 2 == 0:
        h[1:n // 2] = 2.0
        h[n // 2] = 1.0
    else:
        h[1:(n + 1) // 2] = 2.0
    return np.fft.ifft(X * h)


def detect_stable_start(t, x, dt, f0, win_cycles=4.0, tol=0.12,
                        tail_frac=0.30, min_windows=6):
    """用滑窗 RMS 找触发信号进入平台段的起点。

    参考值取最后 tail_frac 段的中值；从最早位置开始，要求其后至少
    80% 窗口落在 ±tol 内且均值也落在 ±tol 内。找不到时 found=False。
    """
    t = np.asarray(t, float)
    x = np.asarray(x, float)
    base = {"found": False, "start_s": float(t[0]) if len(t) else 0.0,
            "start_index": 0, "rms": np.array([]), "win_s": np.nan,
            "ref": np.nan, "ratio": np.nan, "n_windows": 0,
            "first_rms": np.nan, "last_rms": np.nan,
            "drop_frac": 0.0, "reason": ""}
    if len(x) < 32 or not np.isfinite(f0) or f0 <= 0 or dt <= 0:
        base["reason"] = "频率或样本不足"
        return base
    xf = _bandpass_fft(x, dt, f0)
    w = max(1, int(round(win_cycles / f0 / dt)))
    n = len(xf) // w
    if n < min_windows:
        base["reason"] = "窗口数不足（%d < %d）" % (n, min_windows)
        return base
    rms = np.array([np.sqrt(np.mean(xf[i * w:(i + 1) * w] ** 2))
                    for i in range(n)])
    tail = max(1, int(round(tail_frac * n)))
    ref = float(np.median(rms[-tail:]))
    third = max(1, n // 3)
    first = float(np.mean(rms[:third]))
    last = float(np.mean(rms[-third:]))
    ratio = first / last if last > 0 else np.inf
    out = dict(base)
    out.update({"rms": rms, "win_s": w * dt, "ref": ref, "ratio": ratio,
                "n_windows": n, "first_rms": first, "last_rms": last})
    if not np.isfinite(ref) or ref <= 0:
        out["reason"] = "参考 RMS 无效"
        return out
    for i in range(0, n - tail + 1):
        tail_rms = rms[i:]
        ok = np.mean(np.abs(tail_rms - ref) <= tol * ref)
        h = max(1, len(tail_rms) // 2)
        trend = abs(float(np.mean(tail_rms[h:]))
                    - float(np.mean(tail_rms[:h])))
        if (ok >= 0.98
                and abs(float(np.mean(tail_rms)) - ref) <= 0.3 * tol * ref
                and trend <= 0.3 * tol * ref):
            span = float(t[-1] - t[0]) if len(t) > 1 else 0.0
            out.update({
                "found": True, "start_index": int(i * w),
                "start_s": float(t[i * w]),
                "drop_frac": ((float(t[i * w]) - float(t[0])) / span
                              if span > 0 else 0.0),
                "reason": ""})
            return out
    out["reason"] = "未找到满足容差的平台段"
    return out


def poincare_floquet(series, lo, hi, trigger="te", min_period_ms=0.0,
                     fit="affine", drop_pct=10.0, max_dist=0.005,
                     freq=None, filter_state=False, band_frac=0.25,
                     auto_start=False, stable_tol=0.12,
                     stable_win_cycles=4.0, state_sel=None):
    """三变量庞加莱截面 + Floquet 乘子。

    状态向量 = [前缘 p, 远场 p, 剪切层 v]，按坐标最近匹配。
    触发信号可取自外部测点（后缘 p / 剪切层 p），也可取状态内变量
    （远场 p / 前缘 p / 剪切层 v）；后者会从状态向量中剔除该变量，
    避免截面条件使 A 不可辨识。
    先按窗口统计量做 Z-score，再返回 X_k、距离 d_k、返回映射 A 及特征值。
    """
    if trigger not in PF_TRIGGERS:
        raise ValueError("未知触发信号：%s" % trigger)
    tlabel, tq, txyz, drop_name = PF_TRIGGERS[trigger]
    ts, td = _nearest_series(series, txyz)
    if ts is None or td > max_dist:
        raise ValueError("找不到触发测点 %s（最近 %.1f mm）"
                         % (tlabel, td * 1e3))

    sel = (set(state_sel) if state_sel
           else {name for name, _, _ in PF_TARGETS})
    picks, names = [], []
    for name, q, xyz in PF_TARGETS:
        if name not in sel or name == drop_name:
            continue
        s, d = _nearest_series(series, xyz)
        if s is None or d > max_dist:
            raise ValueError("找不到 %s 附近 (%.3f,%.3f,%.3f) 的测点（最近 %.1f mm）"
                             % (name, *xyz, d * 1e3))
        picks.append((s, q))
        names.append(name)
    N = len(picks)
    if N < 1:
        raise ValueError("状态向量为空")

    # 统一时间轴：取触发测点在窗口内的时间
    t0 = np.asarray(ts["t"], float)
    m = (t0 >= lo) & (t0 <= hi)
    t = t0[m]
    if len(t) < 32:
        raise ValueError("时间窗内样本太少（%d）" % len(t))
    raw = np.column_stack([
        np.interp(t, s["t"], s["q"][q]) for s, q in picks])

    # 触发信号：状态向量之外的独立测点 p
    sraw = np.interp(t, ts["t"], ts["q"][tq])
    dt = float(np.median(np.diff(t))) if len(t) > 1 else 0.0

    # 指定频率优先；否则从触发信号自动找主峰
    ftrig = float(freq) if (freq is not None and freq > 0) else np.nan
    if not np.isfinite(ftrig) and len(sraw) > 8 and dt > 0:
        x = sraw - sraw.mean()
        Fp = np.abs(np.fft.rfft(x * np.hanning(len(x))))
        fr = np.fft.rfftfreq(len(x), dt)
        sel = fr >= 50.0
        if sel.any():
            ftrig = float(fr[sel][np.argmax(Fp[sel])])

    # 稳定段检测（自动）或固定丢弃比例（手动）
    stable = None
    if auto_start:
        stable = detect_stable_start(t, sraw, dt, ftrig,
                                     stable_win_cycles, stable_tol)
        drop = 0.0
        if stable["found"] and stable["start_index"] > 0:
            k0 = stable["start_index"]
            if len(t) - k0 >= 32:
                t, raw, sraw = t[k0:], raw[k0:], sraw[k0:]
            else:
                stable["found"] = False
                stable["reason"] = "稳定起点后样本不足"
    else:
        drop = float(np.clip(drop_pct, 0.0, 90.0)) / 100.0
        n0 = int(len(t) * drop)
        if len(t) - n0 < 24:
            raise ValueError("丢弃瞬态后样本太少（%d）" % (len(t) - n0))
        t, raw, sraw = t[n0:], raw[n0:], sraw[n0:]

    # 各自带通：触发信号总是带通；双频模式下状态变量也带通
    sflt = _bandpass_fft(sraw, dt, ftrig, band_frac)
    if filter_state:
        raw = np.column_stack([
            _bandpass_fft(raw[:, j], dt, ftrig, band_frac)
            for j in range(N)])

    mean = raw.mean(axis=0)
    std = raw.std(axis=0)
    std = np.where(std > 1e-30, std, 1.0)
    Ztraj = (raw - mean) / std
    sd = float(sflt.std())
    s = (sflt - sflt.mean()) / (sd if sd > 1e-30 else 1.0)

    # 上升过零（线性插值交点时间）
    ii = np.where((s[:-1] <= 0.0) & (s[1:] > 0.0))[0]
    if len(ii) < 3:
        raise ValueError("触发信号上升过零太少（%d）" % len(ii))
    den = s[ii + 1] - s[ii]
    frac = np.where(np.abs(den) > 1e-30, -s[ii] / den, 0.0)
    tc = t[ii] + frac * (t[ii + 1] - t[ii])

    # 最小触发间隔：0 = 按中位周期自动取 0.8T
    if min_period_ms and min_period_ms > 0:
        sep = min_period_ms * 1e-3
    else:
        dts = np.diff(tc)
        sep = 0.8 * float(np.median(dts)) if len(dts) else 0.0
    keep = [0]
    for k in range(1, len(tc)):
        if tc[k] - tc[keep[-1]] >= sep:
            keep.append(k)
    tc = tc[keep]
    if len(tc) < N + 3:
        raise ValueError("有效周期数太少（%d，至少 %d）" % (len(tc), N + 3))

    Xraw = np.column_stack([np.interp(tc, t, raw[:, j]) for j in range(N)])
    X = (Xraw - mean) / std
    d = np.linalg.norm(np.diff(X, axis=0), axis=1)

    if fit == "difference":
        dX = np.diff(X, axis=0)
        D, Y = dX[:-1], dX[1:]
        coef, *_ = np.linalg.lstsq(D, Y, rcond=None)
        A = coef.T
        b = np.zeros(N)
    else:
        D = np.column_stack([X[:-1], np.ones(len(X) - 1)])
        Y = X[1:]
        coef, *_ = np.linalg.lstsq(D, Y, rcond=None)
        A = coef[:N].T
        b = coef[N]
    cond = float(np.linalg.cond(D))
    pred = D @ coef
    resid = float(np.linalg.norm(Y - pred) /
                  max(np.linalg.norm(Y), 1e-30))
    eig = np.linalg.eigvals(A)
    eig = eig[np.argsort(np.abs(eig))[::-1]]
    dtc = np.diff(tc)
    period = float(np.median(dtc)) if len(dtc) else np.nan
    return {"names": names, "N": N, "t": tc, "Xraw": Xraw, "X": X,
            "d": d, "A": A, "b": b, "eig": eig, "cond": cond,
            "resid": resid, "period": period,
            "f": (1.0 / period if period and period > 0 else np.nan),
            "n": len(tc), "trigger": trigger, "trigger_name": tlabel,
            "fit": fit, "trigger_f0": ftrig,
            "ttraj": t, "Ztraj": Ztraj,
            "filter_state": bool(filter_state), "band_frac": band_frac,
            "mean": mean, "std": std, "drop_pct": drop_pct,
            "drop_used_pct": 100.0 * drop, "stable": stable}


def detect_pf_frequencies(series, lo, hi, trigger="te"):
    """从触发信号 PSD 里取两个分离的主峰，用于双频各自带通。"""
    if trigger not in PF_TRIGGERS:
        raise ValueError("未知触发信号：%s" % trigger)
    tlabel, tq, txyz, _ = PF_TRIGGERS[trigger]
    ts, td = _nearest_series(series, txyz)
    if ts is None or td > 0.005:
        raise ValueError("找不到触发测点 %s（最近 %.1f mm）"
                         % (tlabel, td * 1e3))
    m = (ts["t"] >= lo) & (ts["t"] <= hi)
    t = np.asarray(ts["t"], float)[m]
    x = np.asarray(ts["q"][tq], float)[m]
    if len(x) < 64:
        raise ValueError("触发信号样本太少（%d）" % len(x))
    dt = float(np.median(np.diff(t)))
    fs = 1.0 / dt
    f, P, _ = psd_welch(x, fs, "Hann", 1, 0.0, "去均值")
    y = 10.0 * np.log10(np.maximum(P, 1e-300))
    pk = find_peaks(f, y, ntop=8, fmin=50.0, prom_db=3.0)
    if len(pk) < 2:
        raise ValueError("触发信号只找到一个主峰")
    fs_ = [p[0] for p in pk]
    f1 = fs_[0]
    for cand in fs_[1:]:
        if abs(cand - f1) > 0.15 * max(f1, cand):
            return sorted([f1, cand])
    raise ValueError("两个主峰太近，无法分开带通")


# ---------------------------------------------------------------- SPL
def a_weight_db(f):
    """IEC 61672 A 计权（dB），用于把窄带谱换成 A 计权级。"""
    f = np.asarray(f, float)
    f2 = f ** 2
    ra = ((12194.0 ** 2) * f2 ** 2 /
          ((f2 + 20.6 ** 2) * np.sqrt((f2 + 107.7 ** 2) * (f2 + 737.9 ** 2))
           * (f2 + 12194.0 ** 2)))
    return 20.0 * np.log10(np.maximum(ra, 1e-30)) + 2.00


def band_total(f, P, pref, flo, fhi, aweight=False):
    """指定频带内的总声压级（dB）。"""
    m = (f >= flo) & (f <= fhi)
    if m.sum() < 2:
        return np.nan
    Pw = P * 10 ** (a_weight_db(f) / 10.0) if aweight else P
    p2 = float(np.trapezoid(Pw[m], f[m]))
    return 10 * np.log10(max(p2, 1e-300) / pref ** 2)


# ---------------------------------------------------------------- 可滚动容器
class ScrollFrame(ttk.Frame):
    def __init__(self, master, width=372, **kw):
        super().__init__(master, **kw)
        self.canvas = tk.Canvas(self, borderwidth=0, highlightthickness=0,
                                width=width, background=SURF)
        vsb = ttk.Scrollbar(self, orient="vertical", command=self.canvas.yview)
        self.canvas.configure(yscrollcommand=vsb.set)
        vsb.pack(side="right", fill="y")
        self.canvas.pack(side="left", fill="both", expand=True)
        self.inner = ttk.Frame(self.canvas)
        self._win = self.canvas.create_window((0, 0), window=self.inner, anchor="nw")
        self.inner.bind("<Configure>", self._on_inner)
        self.canvas.bind("<Configure>", self._on_canvas)
        self.canvas.bind("<Enter>", lambda e: self.canvas.bind_all("<MouseWheel>", self._wheel))
        self.canvas.bind("<Leave>", lambda e: self.canvas.unbind_all("<MouseWheel>"))

    def _on_inner(self, _e=None):
        self.canvas.configure(scrollregion=self.canvas.bbox("all"))

    def _on_canvas(self, e):
        self.canvas.itemconfigure(self._win, width=e.width)

    def _wheel(self, e):
        self.canvas.yview_scroll(int(-e.delta / 120), "units")


# ---------------------------------------------------------------- 主窗口
class App(tk.Tk):
    def __init__(self, initial=None):
        super().__init__()
        self.title("probe 时序 / PSD / SPL / 小波时频 分析")
        self.geometry("1480x880+60+20")
        self.minsize(1180, 700)
        try:
            self.configure(background=SURF)
            ttk.Style(self).theme_use("vista")
        except Exception:
            pass

        self.data = None
        self.probe_vars = []          # [(label, BooleanVar)]
        self.ax_time = []
        self.ax_psd = []
        self.ax_spl = []
        self.ax_wave = []
        self.ax_pf = []
        self._psd_cache = None
        self._pf_cache = None
        self._spl_cache = []
        self._wave_raw = []           # [(label, t_ms, freqs, rms), ...]
        self._wave_key = None         # 小波计算缓存键
        self._wave_hover = []         # [(ax, text, index), ...] 悬停读数
        self._wave_vmin = None
        self._wave_vmax = None
        self._wave_unit = "dB"
        self._wave_gmaxs = []

        left = ScrollFrame(self, width=372)
        left.pack(side="left", fill="y", padx=(6, 0), pady=6)
        self.ctrl = left.inner

        right = ttk.Frame(self)
        right.pack(side="left", fill="both", expand=True, padx=6, pady=6)
        self._build_status(right)          # 底部信息栏（始终可见）
        self._build_tabs(right)

        self._build_controls(left.inner)

        self.bind("<Control-o>", lambda e: self.choose_file())
        self.bind("<F5>", lambda e: self.redraw())

        if initial and os.path.isfile(initial):
            self.path_var.set(os.path.abspath(initial))
            self.load()

    # ============================================================ 控件
    def _build_controls(self, par):
        r = 0

        # --- 文件
        f1 = ttk.LabelFrame(par, text=" 数据文件 ")
        f1.pack(fill="x", padx=4, pady=(4, 6))
        self.path_var = tk.StringVar()
        e = ttk.Entry(f1, textvariable=self.path_var, width=42)
        e.grid(row=0, column=0, columnspan=3, sticky="we", padx=6, pady=(6, 3))
        ttk.Button(f1, text="浏览…", width=8,
                   command=self.choose_file).grid(row=1, column=0, padx=(6, 3), pady=(0, 6), sticky="w")
        ttk.Button(f1, text="读取", width=8,
                   command=self.load).grid(row=1, column=1, padx=3, pady=(0, 6), sticky="w")
        ttk.Button(f1, text="重新绘图", width=10,
                   command=self.redraw).grid(row=1, column=2, padx=(3, 6), pady=(0, 6), sticky="w")
        f1.columnconfigure(0, weight=1)

        # --- 测点
        f2 = ttk.LabelFrame(par, text=" 测点 / 物理量 ")
        f2.pack(fill="x", padx=4, pady=6)
        self.probe_box = ttk.Frame(f2)
        self.probe_box.pack(fill="x", padx=6, pady=(6, 2))
        ttk.Label(f2, text="（读取文件后出现）", foreground=MUTED).pack(anchor="w", padx=6)
        self.probe_hint = f2.winfo_children()[-1]

        rowq = ttk.Frame(f2)
        rowq.pack(fill="x", padx=6, pady=(4, 6))
        ttk.Label(rowq, text="物理量").pack(side="left")
        self.qty_var = tk.StringVar(value=QTY[0][1])
        cb = ttk.Combobox(rowq, textvariable=self.qty_var, values=[v for _, v in QTY],
                          width=14, state="readonly")
        cb.pack(side="left", padx=(4, 8))
        cb.bind("<<ComboboxSelected>>", lambda e: self.redraw())

        rowl = ttk.Frame(f2)
        rowl.pack(fill="x", padx=6, pady=(0, 6))
        ttk.Label(rowl, text="布局").pack(side="left")
        self.layout_var = tk.StringVar(value="分格")
        for v in ("分格", "叠图"):
            ttk.Radiobutton(rowl, text=v, value=v, variable=self.layout_var,
                            command=self.redraw).pack(side="left", padx=(4, 2))

        rowb = ttk.Frame(f2)
        rowb.pack(fill="x", padx=6, pady=(0, 8))
        ttk.Button(rowb, text="全选", width=7,
                   command=lambda: self._set_all(True)).pack(side="left")
        ttk.Button(rowb, text="全不选", width=8,
                   command=lambda: self._set_all(False)).pack(side="left", padx=4)

        # --- 时间范围
        f3 = ttk.LabelFrame(par, text=" 时间范围（相对首个样本，ms） ")
        f3.pack(fill="x", padx=4, pady=6)
        g = ttk.Frame(f3)
        g.pack(fill="x", padx=6, pady=(6, 2))
        ttk.Label(g, text="起").grid(row=0, column=0, sticky="w")
        self.t1_var = tk.StringVar(value="0")
        ttk.Entry(g, textvariable=self.t1_var, width=11).grid(row=0, column=1, padx=(4, 10))
        ttk.Label(g, text="止").grid(row=0, column=2, sticky="w")
        self.t2_var = tk.StringVar(value="")
        ttk.Entry(g, textvariable=self.t2_var, width=11).grid(row=0, column=3, padx=(4, 0))

        g2 = ttk.Frame(f3)
        g2.pack(fill="x", padx=6, pady=(2, 8))
        ttk.Button(g2, text="全段", width=6, command=self._range_full).pack(side="left")
        ttk.Button(g2, text="前 50%", width=8, command=lambda: self._range_frac(0, .5)).pack(side="left", padx=3)
        ttk.Button(g2, text="后 50%", width=8, command=lambda: self._range_frac(.5, 1)).pack(side="left", padx=3)
        ttk.Button(g2, text="峰值 ±20 ms", width=12, command=self._range_peak).pack(side="left", padx=3)

        # --- PSD
        f4 = ttk.LabelFrame(par, text=" PSD 设置 ")
        f4.pack(fill="x", padx=4, pady=6)
        gg = ttk.Frame(f4)
        gg.pack(fill="x", padx=6, pady=(6, 2))
        ttk.Label(gg, text="窗函数").grid(row=0, column=0, sticky="w")
        self.win_var = tk.StringVar(value="Hann")
        cbw = ttk.Combobox(gg, textvariable=self.win_var, values=WINDOWS,
                           width=10, state="readonly")
        cbw.grid(row=0, column=1, padx=(4, 10))
        cbw.bind("<<ComboboxSelected>>", lambda e: self.redraw())
        ttk.Label(gg, text="分块").grid(row=0, column=2, sticky="w")
        self.nseg_var = tk.StringVar(value="1")
        sp = ttk.Spinbox(gg, from_=1, to=200, width=6, textvariable=self.nseg_var,
                         command=self.redraw)
        sp.grid(row=0, column=3, padx=(4, 0))
        sp.bind("<Return>", lambda e: self.redraw())

        gg2 = ttk.Frame(f4)
        gg2.pack(fill="x", padx=6, pady=(2, 2))
        ttk.Label(gg2, text="重叠 %").grid(row=0, column=0, sticky="w")
        self.ov_var = tk.StringVar(value="50")
        self.sp_ov = ttk.Spinbox(gg2, from_=0, to=95, increment=5, width=6,
                                 textvariable=self.ov_var, command=self._on_ov)
        self.sp_ov.grid(row=0, column=1, padx=(1, 10))
        self.sp_ov.bind("<Return>", lambda e: self._on_ov())
        self.sp_ov.bind("<FocusOut>", lambda e: self._on_ov())
        ttk.Label(gg2, text="校正").grid(row=0, column=2, sticky="w")
        self.demean_var = tk.StringVar(value=DEMEAN[0])
        cbd = ttk.Combobox(gg2, textvariable=self.demean_var, values=DEMEAN,
                           width=7, state="readonly")
        cbd.grid(row=0, column=3, padx=(4, 0))
        cbd.bind("<<ComboboxSelected>>", lambda e: self.redraw())

        # 分块 / 重叠的实际效果提示
        gg2b = ttk.Frame(f4)
        gg2b.pack(fill="x", padx=6, pady=(0, 2))
        self.psd_hint_var = tk.StringVar(value="")
        ttk.Label(gg2b, textvariable=self.psd_hint_var, foreground=MUTED,
                  font=("Consolas", 8)).pack(side="left")

        gg3 = ttk.Frame(f4)
        gg3.pack(fill="x", padx=6, pady=(2, 2))
        ttk.Label(gg3, text="纵轴").grid(row=0, column=0, sticky="w")
        self.unit_var = tk.StringVar(value="dB")
        ttk.Radiobutton(gg3, text="dB", value="dB", variable=self.unit_var,
                        command=self.redraw).grid(row=0, column=1, padx=(4, 2))
        ttk.Radiobutton(gg3, text="线性", value="lin", variable=self.unit_var,
                        command=self.redraw).grid(row=0, column=2, padx=(2, 10))
        ttk.Label(gg3, text="参考").grid(row=0, column=3, sticky="w")
        self.pref_var = tk.StringVar(value="2e-5")
        ttk.Entry(gg3, textvariable=self.pref_var, width=8).grid(row=0, column=4, padx=(4, 0))

        gg4 = ttk.Frame(f4)
        gg4.pack(fill="x", padx=6, pady=(2, 2))
        ttk.Label(gg4, text="横轴").grid(row=0, column=0, sticky="w")
        self.fx_var = tk.StringVar(value="对数")
        for v in ("对数", "线性"):
            ttk.Radiobutton(gg4, text=v, value=v, variable=self.fx_var,
                            command=self.redraw).grid(row=0, column=1 + ("对数", "线性").index(v),
                                                      padx=(4, 2))
        ttk.Label(gg4, text="峰标注").grid(row=0, column=3, padx=(8, 0))
        self.npk_var = tk.StringVar(value="3")
        ttk.Spinbox(gg4, from_=0, to=10, width=4, textvariable=self.npk_var,
                    command=self.redraw).grid(row=0, column=4, padx=(4, 0))

        gg5 = ttk.Frame(f4)
        gg5.pack(fill="x", padx=6, pady=(2, 2))
        ttk.Label(gg5, text="标注线 [Hz]").pack(side="left")
        self.marks_var = tk.StringVar(value="325, 557")
        me = ttk.Entry(gg5, textvariable=self.marks_var, width=14)
        me.pack(side="left", padx=4)
        me.bind("<Return>", lambda e: self.redraw())

        self.tspl_var = tk.BooleanVar(value=False)
        gg6 = ttk.Frame(f4)
        gg6.pack(fill="x", padx=6, pady=(0, 8))
        ttk.Checkbutton(gg6, text="时序画 SPL 包络", variable=self.tspl_var,
                        command=self.redraw).pack(side="left")
        ttk.Label(gg6, text="窗").pack(side="left", padx=(8, 0))
        self.tsplw_var = tk.StringVar(value="5")
        e = ttk.Entry(gg6, textvariable=self.tsplw_var, width=5)
        e.pack(side="left", padx=3)
        e.bind("<Return>", lambda ev: self.redraw())
        ttk.Label(gg6, text="ms").pack(side="left")

        # --- SPL
        f4b = ttk.LabelFrame(par, text=" SPL ")
        f4b.pack(fill="x", padx=4, pady=6)
        h2 = ttk.Frame(f4b)
        h2.pack(fill="x", padx=6, pady=6)
        self.aw_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(h2, text="A 计权", variable=self.aw_var,
                        command=self.redraw).pack(side="left")
        ttk.Label(h2, text=" 带限").pack(side="left", padx=(6, 0))
        self.spl1_var = tk.StringVar(value="20")
        self.spl2_var = tk.StringVar(value="20000")
        e1 = ttk.Entry(h2, textvariable=self.spl1_var, width=6)
        e1.pack(side="left", padx=(4, 1))
        ttk.Label(h2, text="–").pack(side="left")
        e2 = ttk.Entry(h2, textvariable=self.spl2_var, width=7)
        e2.pack(side="left", padx=(1, 2))
        for ee in (e1, e2):
            ee.bind("<Return>", lambda ev: self.redraw())
        ttk.Label(h2, text="Hz").pack(side="left")

        # --- 小波
        f4c = ttk.LabelFrame(par, text=" 小波时频（Morlet） ")
        f4c.pack(fill="x", padx=4, pady=6)

        w1 = ttk.Frame(f4c)
        w1.pack(fill="x", padx=6, pady=(6, 2))
        ttk.Label(w1, text="ω0").grid(row=0, column=0, sticky="w")
        self.wom_var = tk.StringVar(value="6")
        sp = ttk.Spinbox(w1, from_=2, to=40, increment=1, width=6,
                         textvariable=self.wom_var, command=self.redraw)
        sp.grid(row=0, column=1, padx=(4, 10))
        sp.bind("<Return>", lambda e: self.redraw())
        ttk.Label(w1, text="频点数").grid(row=0, column=2, sticky="w")
        self.wnf_var = tk.StringVar(value="160")
        sp2 = ttk.Spinbox(w1, from_=16, to=800, increment=16, width=6,
                          textvariable=self.wnf_var, command=self.redraw)
        sp2.grid(row=0, column=3, padx=(4, 0))
        sp2.bind("<Return>", lambda e: self.redraw())

        w2 = ttk.Frame(f4c)
        w2.pack(fill="x", padx=6, pady=(2, 2))
        ttk.Label(w2, text="f").pack(side="left")
        self.wf1_var = tk.StringVar(value="20")
        self.wf2_var = tk.StringVar(value="")
        e1 = ttk.Entry(w2, textvariable=self.wf1_var, width=7)
        e1.pack(side="left", padx=(4, 1))
        ttk.Label(w2, text="–").pack(side="left")
        e2 = ttk.Entry(w2, textvariable=self.wf2_var, width=8)
        e2.pack(side="left", padx=(1, 3))
        ttk.Label(w2, text="Hz").pack(side="left")
        for ee in (e1, e2):
            ee.bind("<Return>", lambda ev: self.redraw())
        self.wlog_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(w2, text="对数", variable=self.wlog_var,
                        command=self.redraw).pack(side="left", padx=(6, 0))

        w3 = ttk.Frame(f4c)
        w3.pack(fill="x", padx=6, pady=(2, 2))
        ttk.Label(w3, text="色标").pack(side="left")
        self.wdb_var = tk.StringVar(value="dB")
        for txt, val in (("dB", "dB"), ("线性", "lin"), ("无量纲", "nd")):
            ttk.Radiobutton(w3, text=txt, value=val, variable=self.wdb_var,
                            command=self._wave_mode_changed).pack(side="left", padx=(4, 1))

        w3b = ttk.Frame(f4c)
        w3b.pack(fill="x", padx=6, pady=(0, 2))
        ttk.Label(w3b, text="动态").pack(side="left")
        self.wdr_var = tk.StringVar(value="60")
        self.sp_dr = ttk.Spinbox(w3b, from_=10, to=140, increment=5, width=5,
                                 textvariable=self.wdr_var, command=self.redraw)
        self.sp_dr.pack(side="left", padx=(4, 2))
        self.sp_dr.bind("<Return>", lambda e: self.redraw())
        ttk.Label(w3b, text="dB").pack(side="left")
        ttk.Label(w3b, text="   归一").pack(side="left")
        self.wnorm_var = tk.StringVar(value="本测点最大")
        self.cb_norm = ttk.Combobox(w3b, textvariable=self.wnorm_var,
                                    values=["本测点最大", "全部测点最大"],
                                    width=11, state="disabled")
        self.cb_norm.pack(side="left", padx=(3, 0))
        self.cb_norm.bind("<<ComboboxSelected>>", lambda e: self.redraw())

        w4 = ttk.Frame(f4c)
        w4.pack(fill="x", padx=6, pady=(2, 2))
        ttk.Label(w4, text="范围").pack(side="left")
        self.wvmin_var = tk.StringVar(value="")
        self.wvmax_var = tk.StringVar(value="")
        ev1 = ttk.Entry(w4, textvariable=self.wvmin_var, width=7)
        ev1.pack(side="left", padx=(4, 1))
        ttk.Label(w4, text="–").pack(side="left")
        ev2 = ttk.Entry(w4, textvariable=self.wvmax_var, width=7)
        ev2.pack(side="left", padx=(1, 3))
        for ee in (ev1, ev2):
            ee.bind("<Return>", lambda ev: self.redraw())
        ttk.Label(w4, text="留空自动", foreground=MUTED).pack(side="left")

        w5 = ttk.Frame(f4c)
        w5.pack(fill="x", padx=6, pady=(2, 2))
        ttk.Label(w5, text="色图").grid(row=0, column=0, sticky="w")
        self.wcmap_var = tk.StringVar(value=WAVE_CMAPS[0])
        cbm = ttk.Combobox(w5, textvariable=self.wcmap_var, values=WAVE_CMAPS,
                           width=9, state="readonly")
        cbm.grid(row=0, column=1, padx=(4, 10))
        cbm.bind("<<ComboboxSelected>>", lambda e: self.redraw())
        self.wridge_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(w5, text="峰值脊线", variable=self.wridge_var,
                        command=self.redraw).grid(row=0, column=2, padx=(4, 0))

        self.wave_hint_var = tk.StringVar(value="")
        ttk.Label(f4c, textvariable=self.wave_hint_var, foreground=MUTED,
                  font=("Consolas", 8), wraplength=340,
                  justify="left").pack(anchor="w", padx=6, pady=(2, 6))

        # --- 庞加莱 / Floquet
        f4d = ttk.LabelFrame(par, text=" 庞加莱 / Floquet（三变量） ")
        f4d.pack(fill="x", padx=4, pady=6)
        ttk.Label(f4d, text="状态向量：前缘 p · 远场 p · 剪切层 v\n"
                            "（用其中某个变量触发时，该变量自动从状态中剔除）",
                  foreground=MUTED, font=("Consolas", 8),
                  wraplength=340, justify="left").pack(
            anchor="w", padx=6, pady=(6, 2))
        pp = ttk.Frame(f4d)
        pp.pack(fill="x", padx=6, pady=(2, 2))
        ttk.Label(pp, text="触发").pack(side="left")
        self.pf_trigger_var = tk.StringVar(value="后缘 p（外部，推荐）")
        cbt = ttk.Combobox(pp, textvariable=self.pf_trigger_var,
                           values=["后缘 p（外部，推荐）",
                                   "剪切层 p（外部）",
                                   "远场 p（作触发）",
                                   "前缘 p（作触发）",
                                   "剪切层 v（作触发）"],
                           width=15, state="readonly")
        cbt.pack(side="left", padx=(4, 8))
        cbt.bind("<<ComboboxSelected>>", lambda e: self.redraw())
        ttk.Label(pp, text="最小周期").pack(side="left")
        self.pf_minp_var = tk.StringVar(value="0")
        e = ttk.Entry(pp, textvariable=self.pf_minp_var, width=6)
        e.pack(side="left", padx=(3, 1))
        e.bind("<Return>", lambda ev: self.redraw())
        ttk.Label(pp, text="ms(0=自动)").pack(side="left")

        pq = ttk.Frame(f4d)
        pq.pack(fill="x", padx=6, pady=(2, 2))
        ttk.Label(pq, text="拟合").pack(side="left")
        self.pf_fit_var = tk.StringVar(value="仿射返回映射")
        cbf = ttk.Combobox(pq, textvariable=self.pf_fit_var,
                           values=["仿射返回映射", "差值映射"],
                           width=11, state="readonly")
        cbf.pack(side="left", padx=(4, 8))
        cbf.bind("<<ComboboxSelected>>", lambda e: self.redraw())
        ttk.Label(pq, text="丢弃前").pack(side="left")
        self.pf_drop_var = tk.StringVar(value="10")
        e = ttk.Entry(pq, textvariable=self.pf_drop_var, width=5)
        e.pack(side="left", padx=(3, 1))
        e.bind("<Return>", lambda ev: self.redraw())
        ttk.Label(pq, text="%").pack(side="left")

        pd = ttk.Frame(f4d)
        pd.pack(fill="x", padx=6, pady=(2, 2))
        self.pf_dual_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(pd, text="双频各自带通",
                        variable=self.pf_dual_var,
                        command=self.redraw).pack(side="left")
        ttk.Label(pd, text="  f1").pack(side="left")
        self.pf_f1_var = tk.StringVar(value="0")
        e = ttk.Entry(pd, textvariable=self.pf_f1_var, width=6)
        e.pack(side="left", padx=(3, 1))
        e.bind("<Return>", lambda ev: self.redraw())
        ttk.Label(pd, text="f2").pack(side="left")
        self.pf_f2_var = tk.StringVar(value="0")
        e = ttk.Entry(pd, textvariable=self.pf_f2_var, width=6)
        e.pack(side="left", padx=(3, 1))
        e.bind("<Return>", lambda ev: self.redraw())
        ttk.Label(pd, text="Hz(0=自动)").pack(side="left")

        pst = ttk.Frame(f4d)
        pst.pack(fill="x", padx=6, pady=(2, 2))
        ttk.Label(pst, text="状态变量").pack(side="left")
        self.pf_use_LE_var = tk.BooleanVar(value=True)
        self.pf_use_far_var = tk.BooleanVar(value=True)
        self.pf_use_vmid_var = tk.BooleanVar(value=True)
        for var, lab in ((self.pf_use_LE_var, "前缘 p"),
                         (self.pf_use_far_var, "远场 p"),
                         (self.pf_use_vmid_var, "剪切层 v")):
            ttk.Checkbutton(pst, text=lab, variable=var,
                            command=self.redraw).pack(side="left",
                                                      padx=(4, 0))

        ps = ttk.Frame(f4d)
        ps.pack(fill="x", padx=6, pady=(2, 2))
        self.pf_auto_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(ps, text="稳定段检测",
                        variable=self.pf_auto_var,
                        command=self.redraw).pack(side="left")
        ttk.Label(ps, text="  容差").pack(side="left")
        self.pf_tol_var = tk.StringVar(value="12")
        e = ttk.Entry(ps, textvariable=self.pf_tol_var, width=4)
        e.pack(side="left", padx=(3, 1))
        e.bind("<Return>", lambda ev: self.redraw())
        ttk.Label(ps, text="%  窗").pack(side="left")
        self.pf_win_var = tk.StringVar(value="4")
        e = ttk.Entry(ps, textvariable=self.pf_win_var, width=4)
        e.pack(side="left", padx=(3, 1))
        e.bind("<Return>", lambda ev: self.redraw())
        ttk.Label(ps, text="周期").pack(side="left")
        self.pf_statebp_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(ps, text="状态同带通",
                        variable=self.pf_statebp_var,
                        command=self.redraw).pack(side="left", padx=(8, 0))

        pb = ttk.Frame(f4d)
        pb.pack(fill="x", padx=6, pady=(4, 2))
        ttk.Button(pb, text="导出庞加莱/Floquet CSV", width=20,
                   command=self.export_pf_csv).pack(side="left")
        self.pf_hint_var = tk.StringVar(value="")
        ttk.Label(f4d, textvariable=self.pf_hint_var, foreground=MUTED,
                  font=("Consolas", 8), wraplength=340,
                  justify="left").pack(anchor="w", padx=6, pady=(2, 6))

        # --- 坐标
        f5 = ttk.LabelFrame(par, text=" 坐标范围（作用于当前标签页） ")
        f5.pack(fill="x", padx=4, pady=6)
        gr = ttk.Frame(f5)
        gr.pack(fill="x", padx=6, pady=(6, 2))
        ttk.Label(gr, text="X 最小").grid(row=0, column=0, sticky="w")
        self.xmin_var = tk.StringVar()
        ttk.Entry(gr, textvariable=self.xmin_var, width=10).grid(row=0, column=1, padx=(4, 8))
        ttk.Label(gr, text="X 最大").grid(row=0, column=2, sticky="w")
        self.xmax_var = tk.StringVar()
        ttk.Entry(gr, textvariable=self.xmax_var, width=10).grid(row=0, column=3, padx=(4, 0))
        gr2 = ttk.Frame(f5)
        gr2.pack(fill="x", padx=6, pady=2)
        ttk.Label(gr2, text="Y 最小").grid(row=0, column=0, sticky="w")
        self.ymin_var = tk.StringVar()
        ttk.Entry(gr2, textvariable=self.ymin_var, width=10).grid(row=0, column=1, padx=(4, 8))
        ttk.Label(gr2, text="Y 最大").grid(row=0, column=2, sticky="w")
        self.ymax_var = tk.StringVar()
        ttk.Entry(gr2, textvariable=self.ymax_var, width=10).grid(row=0, column=3, padx=(4, 0))
        gr3 = ttk.Frame(f5)
        gr3.pack(fill="x", padx=6, pady=(2, 8))
        ttk.Button(gr3, text="应用", width=7, command=self.apply_axes).pack(side="left")
        ttk.Button(gr3, text="取当前范围", width=11, command=self.read_axes).pack(side="left", padx=4)
        ttk.Button(gr3, text="清空", width=7,
                   command=lambda: [v.set("") for v in (self.xmin_var, self.xmax_var,
                                                       self.ymin_var, self.ymax_var)]).pack(side="left")
        ttk.Label(f5, text="留空 = 自动；工具栏可框选缩放，Home 复位",
                  foreground=MUTED).pack(anchor="w", padx=6, pady=(0, 6))

        # --- 导出
        f6 = ttk.LabelFrame(par, text=" 导出 ")
        f6.pack(fill="x", padx=4, pady=6)
        row = ttk.Frame(f6)
        row.pack(fill="x", padx=6, pady=6)
        ttk.Button(row, text="当前图 PNG", width=12, command=self.save_png).pack(side="left")
        ttk.Button(row, text="当前页 CSV", width=11, command=self.save_csv).pack(side="left", padx=4)

        # --- 时序导出（按测点拆列）
        f6b = ttk.LabelFrame(par, text=" 时序导出（按测点拆列） ")
        f6b.pack(fill="x", padx=4, pady=(0, 8))

        t1 = ttk.Frame(f6b)
        t1.pack(fill="x", padx=6, pady=(6, 2))
        self.ts_allq_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(t1, text="全部物理量 p / u / v / w / rho",
                        variable=self.ts_allq_var).pack(side="left")

        t2 = ttk.Frame(f6b)
        t2.pack(fill="x", padx=6, pady=(2, 2))
        self.ts_env_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(t2, text="附 SPL 包络",
                        variable=self.ts_env_var).pack(side="left")
        ttk.Label(t2, text="窗").pack(side="left", padx=(8, 0))
        self.ts_envw_var = tk.StringVar(value="5")
        e = ttk.Entry(t2, textvariable=self.ts_envw_var, width=5)
        e.pack(side="left", padx=(3, 2))
        ttk.Label(t2, text="ms").pack(side="left")

        t3 = ttk.Frame(f6b)
        t3.pack(fill="x", padx=6, pady=(2, 2))
        ttk.Label(t3, text="抽稀  每").pack(side="left")
        self.ts_step_var = tk.StringVar(value="1")
        sp = ttk.Spinbox(t3, from_=1, to=100000, width=7,
                         textvariable=self.ts_step_var)
        sp.pack(side="left", padx=(3, 2))
        ttk.Label(t3, text="点取 1").pack(side="left")
        ttk.Label(t3, text="（1 = 不抽稀）", foreground=MUTED).pack(side="left", padx=(4, 0))

        t4 = ttk.Frame(f6b)
        t4.pack(fill="x", padx=6, pady=(4, 6))
        ttk.Button(t4, text="导出时序 CSV", width=14,
                   command=self.export_time_csv).pack(side="left")
        ttk.Label(t4, text="作用于勾选测点 + 时间窗", foreground=MUTED).pack(
            side="left", padx=(6, 0))

    def _build_status(self, par):
        f7 = ttk.LabelFrame(par, text=" 信息 / 统计 ")
        f7.pack(side="bottom", fill="x", padx=0, pady=(6, 0))
        wrap = ttk.Frame(f7)
        wrap.pack(fill="x", padx=6, pady=6)
        self.log = tk.Text(wrap, height=8, width=40, wrap="none", relief="flat",
                           background=SURF, foreground=INK2, font=("Consolas", 9))
        ys = ttk.Scrollbar(wrap, orient="vertical", command=self.log.yview)
        self.log.configure(yscrollcommand=ys.set)
        ys.pack(side="right", fill="y")
        self.log.pack(side="left", fill="both", expand=True)
        self.log.configure(state="disabled")
        self._say("选择文件后点『读取』，或按 Ctrl+O。")

    def _say(self, txt):
        self.log.configure(state="normal")
        self.log.delete("1.0", "end")
        self.log.insert("1.0", txt)
        self.log.configure(state="disabled")

    # ============================================================ 标签页
    def _build_tabs(self, par):
        self.nb = ttk.Notebook(par)
        self.nb.pack(fill="both", expand=True)

        self.fig_t = Figure(figsize=(8.6, 6.4), dpi=100, facecolor=SURF)
        ft = ttk.Frame(self.nb)
        self.can_t = FigureCanvasTkAgg(self.fig_t, master=ft)
        tb_t = NavigationToolbar2Tk(self.can_t, ft, pack_toolbar=False)
        tb_t.update()
        tb_t.pack(side="bottom", fill="x")
        self.can_t.get_tk_widget().pack(fill="both", expand=True)
        self.nb.add(ft, text="  时序信号  ")

        self.fig_p = Figure(figsize=(8.6, 6.4), dpi=100, facecolor=SURF)
        fp = ttk.Frame(self.nb)
        self.can_p = FigureCanvasTkAgg(self.fig_p, master=fp)
        tb_p = NavigationToolbar2Tk(self.can_p, fp, pack_toolbar=False)
        tb_p.update()
        tb_p.pack(side="bottom", fill="x")
        self.can_p.get_tk_widget().pack(fill="both", expand=True)
        self.nb.add(fp, text="  PSD  ")

        self.fig_s = Figure(figsize=(8.6, 6.4), dpi=100, facecolor=SURF)
        fs_ = ttk.Frame(self.nb)
        self.can_s = FigureCanvasTkAgg(self.fig_s, master=fs_)
        tb_s = NavigationToolbar2Tk(self.can_s, fs_, pack_toolbar=False)
        tb_s.update()
        tb_s.pack(side="bottom", fill="x")
        self.can_s.get_tk_widget().pack(fill="both", expand=True)
        self.nb.add(fs_, text="  SPL  ")

        self.fig_w = Figure(figsize=(8.6, 6.4), dpi=100, facecolor=SURF,
                            layout="constrained")
        fw = ttk.Frame(self.nb)
        self.can_w = FigureCanvasTkAgg(self.fig_w, master=fw)
        tb_w = NavigationToolbar2Tk(self.can_w, fw, pack_toolbar=False)
        tb_w.update()
        tb_w.pack(side="bottom", fill="x")
        self.can_w.get_tk_widget().pack(fill="both", expand=True)
        self.nb.add(fw, text="  小波时频  ")
        self.can_w.mpl_connect("motion_notify_event", self._on_wave_hover)

        self.fig_f = Figure(figsize=(10.4, 6.6), dpi=100, facecolor=SURF)
        ff = ttk.Frame(self.nb)
        self.can_f = FigureCanvasTkAgg(self.fig_f, master=ff)
        tb_f = NavigationToolbar2Tk(self.can_f, ff, pack_toolbar=False)
        tb_f.update()
        tb_f.pack(side="bottom", fill="x")
        self.can_f.get_tk_widget().pack(fill="both", expand=True)
        self.nb.add(ff, text="  庞加莱 / Floquet  ")

        self.nb.bind("<<NotebookTabChanged>>", self._on_tab)

        for fig in (self.fig_t, self.fig_p, self.fig_s, self.fig_w,
                    self.fig_f):
            fig.text(0.5, 0.5, "读取文件后显示", ha="center", va="center",
                     color=MUTED, fontsize=12)
        self.can_t.draw()
        self.can_p.draw()
        self.can_s.draw()
        self.can_w.draw()
        self.can_f.draw()

    # ============================================================ 文件
    def choose_file(self):
        init = os.path.dirname(self.path_var.get()) or os.getcwd()
        p = filedialog.askopenfilename(
            title="选择 probe 数据文件", initialdir=init,
            filetypes=[("CSV / 文本", "*.csv *.dat *.txt"), ("全部文件", "*.*")])
        if p:
            self.path_var.set(p)
            self.load()

    def load(self):
        p = self.path_var.get().strip().strip('"')
        if not p or not os.path.isfile(p):
            messagebox.showwarning("提示", "文件不存在：\n%s" % p)
            return
        self._say("读取中…\n%s" % p)
        self.config(cursor="watch")
        self.update_idletasks()
        try:
            data = ProbeData(p)
        except Exception:
            self.config(cursor="")
            self._say("读取失败：\n" + traceback.format_exc(limit=3))
            messagebox.showerror("读取失败", traceback.format_exc(limit=3))
            return
        self.config(cursor="")
        self._on_loaded(data)

    def _on_loaded(self, data):
        self.data = data
        self._psd_cache = None
        self._pf_cache = None
        self._wave_key = None
        self._wave_raw = []
        self._wave_gmaxs = []

        for w in self.probe_box.winfo_children():
            w.destroy()
        self.probe_hint.pack_forget()
        self.probe_vars = []
        for j, s in enumerate(data.series):
            v = tk.BooleanVar(value=True)
            ttk.Checkbutton(self.probe_box,
                            text="%s  (%+.3f, %+.3f, %+.3f)" % (s["label"], *s["xyz"]),
                            variable=v, command=self.redraw).pack(anchor="w")
            self.probe_vars.append((s["label"], v))

        # 时间范围默认整段
        self.t1_var.set("0")
        self.t2_var.set("%.3f" % ((data.t1 - data.t0) * 1e3))
        self._clear_axes()

        self._say(data.summary())
        self.redraw()

    # ============================================================ 选取
    def _set_all(self, on):
        for _, v in self.probe_vars:
            v.set(on)
        self.redraw()

    def selected(self):
        if self.data is None:
            return []
        keep = {lab for lab, v in self.probe_vars if v.get()}
        return [s for s in self.data.series if s["label"] in keep]

    def time_window(self):
        """返回 (t_lo, t_hi) 绝对秒；非法输入自动退回整段。"""
        d = self.data
        lo = 0.0
        hi = (d.t1 - d.t0) * 1e3
        try:
            lo = float(self.t1_var.get())
        except Exception:
            lo = 0.0
        try:
            hi = float(self.t2_var.get())
        except Exception:
            hi = (d.t1 - d.t0) * 1e3
        lo, hi = sorted((max(0.0, lo), max(0.0, hi)))
        if hi - lo < 1e-6:
            hi = (d.t1 - d.t0) * 1e3
            lo = 0.0
        return d.t0 + lo * 1e-3, d.t0 + hi * 1e-3

    # ---- 时间范围快捷
    def _range_full(self):
        d = self.data
        if d is None:
            return
        self.t1_var.set("0")
        self.t2_var.set("%.3f" % ((d.t1 - d.t0) * 1e3))
        self.redraw()

    def _range_frac(self, a, b):
        d = self.data
        if d is None:
            return
        T = (d.t1 - d.t0) * 1e3
        self.t1_var.set("%.3f" % (a * T))
        self.t2_var.set("%.3f" % (b * T))
        self.redraw()

    def _range_peak(self):
        d = self.data
        sel = self.selected() or (d.series[:1] if d else [])
        if not sel:
            return
        s = sel[0]
        q = QTY_KEY.get(self.qty_var.get(), "p")
        x = s["q"][q] - s["q"][q].mean()
        k = 15
        env = np.convolve(np.abs(x), np.ones(k) / k, mode="same")
        i = int(np.argmax(env))
        tp = s["rel"][i]
        T = (d.t1 - d.t0) * 1e3
        self.t1_var.set("%.3f" % max(0.0, tp - 20.0))
        self.t2_var.set("%.3f" % min(T, tp + 20.0))
        self.redraw()

    # ============================================================ 绘图
    def redraw(self):
        if self.data is None:
            return
        self.draw_time()
        self.draw_psd()
        self.draw_spl()
        # 小波页计算量大，只在它可见时绘制；切页由 _on_tab 触发
        idx = self.nb.index(self.nb.select())
        if idx == 3:
            self.draw_wave()
        elif idx == 4:
            self.draw_pf()

    def _on_ov(self):
        """重叠框：箭头/回车/失焦都立即生效。"""
        self.redraw()

    def _sync_psd_hint(self, n, fs):
        """显示当前「分块 / 重叠」实际得到的分段方案。"""
        try:
            nseg = max(1, int(float(self.nseg_var.get())))
        except Exception:
            nseg = 1
        try:
            ov = float(self.ov_var.get())
        except Exception:
            ov = 0.0
        ov = min(max(ov, 0.0), 95.0)
        seglen, step, cnt = _seg_plan(n, nseg, ov)
        try:
            self.sp_ov.configure(state="normal" if nseg > 1 else "disabled")
        except Exception:
            pass
        txt = ("段长 %d 点 · 步进 %d · 平均 %d 段 · df %.2f Hz"
               % (seglen, step, cnt, fs / seglen))
        if nseg <= 1:
            txt += "（分块=1，重叠无效）"
        self.psd_hint_var.set(txt)

    def _qty(self):
        return QTY_KEY.get(self.qty_var.get(), "p")

    def _pref(self):
        try:
            return float(self.pref_var.get())
        except Exception:
            return PREF0

    def draw_time(self):
        fig = self.fig_t
        App._clear(fig)
        self.ax_time = []
        d = self.data
        sel = self.selected()
        if not sel:
            fig.text(0.5, 0.5, "没有勾选测点", ha="center", va="center",
                     color=MUTED, fontsize=12)
            self.can_t.draw_idle()
            return

        q = self._qty()
        unit = QTY_UNIT[q]
        lo, hi = self.time_window()
        stacked = self.layout_var.get() == "分格"

        if stacked:
            n = len(sel)
            axs = fig.subplots(n, 1, sharex=True, squeeze=False)[:, 0]
            pairs = list(zip(sel, axs))
        else:
            axs = [fig.subplots(1, 1)]
            pairs = [(s, axs[0]) for s in sel]
        self.ax_time = list(axs)

        for j, (s, ax) in enumerate(pairs):
            m = (s["t"] >= lo) & (s["t"] <= hi)
            if m.sum() < 2:
                ax.text(0.5, 0.5, "所选时间范围内无样本", transform=ax.transAxes,
                        ha="center", va="center", color=MUTED)
                continue
            tt = s["rel"][m]
            y = s["q"][q][m]
            y = y - y.mean()
            c = C4[j % len(C4)]
            rms = float(np.sqrt(np.mean(y ** 2)))
            if self.tspl_var.get():
                # 滑动 rms 包络 → SPL 时间历程
                try:
                    win_ms = max(0.2, float(self.tsplw_var.get()))
                except Exception:
                    win_ms = 5.0
                k = max(3, int(round(win_ms * 1e-3 * s["fs"])))
                pad = np.pad(y ** 2, (k // 2, k - k // 2 - 1), mode="edge")
                env = np.sqrt(np.convolve(pad, np.ones(k) / k, mode="valid"))
                yplot = 20 * np.log10(np.maximum(env, 1e-30) / self._pref())
                ylab = "SPL  [dB re %.3g %s]" % (self._pref(), unit)
            else:
                yplot = y
                ylab = "%s′  [%s]" % (q, unit)
            ax.plot(tt, yplot, lw=0.9, color=c)
            if not self.tspl_var.get():
                ax.axhline(0.0, color=BASE, lw=0.8)
            if stacked:
                ax.set_title("%s (%+.3f, %+.3f, %+.3f)   rms = %.4g %s"
                             % (s["label"], *s["xyz"], rms, unit),
                             loc="left", fontsize=9, color=INK1, pad=4)
            else:
                ax.plot([], [], color=c,
                        label="%s (%+.2f,%+.3f)  rms %.4g" % (s["label"], s["xyz"][0],
                                                             s["xyz"][1], rms))
            ax.set_ylabel(ylab, color=INK2, fontsize=8.5)
            self._style(ax)

        for ax in axs:
            ax.set_xlim((lo - d.t0) * 1e3, (hi - d.t0) * 1e3)
        axs[-1].set_xlabel("t − t_start  [ms]", color=INK2)
        if not stacked:
            axs[0].legend(frameon=True, fontsize=8, labelcolor=INK2, loc="best",
                          facecolor=SURF, edgecolor=GRID, framealpha=0.85)

        fig.suptitle("时序信号  %s  q = %s′%s   窗口 %.1f–%.1f ms"
                     % (d.name, q, "（SPL 包络）" if self.tspl_var.get() else "",
                        (lo - d.t0) * 1e3, (hi - d.t0) * 1e3),
                     color=INK1, fontsize=10.5, x=0.012, ha="left")
        self._finish(fig)
        self.can_t.draw_idle()

    def draw_psd(self):
        fig = self.fig_p
        App._clear(fig)
        self.ax_psd = []
        d = self.data
        sel = self.selected()
        if not sel:
            fig.text(0.5, 0.5, "没有勾选测点", ha="center", va="center",
                     color=MUTED, fontsize=12)
            self.can_p.draw_idle()
            return

        q = self._qty()
        unit = QTY_UNIT[q]
        lo, hi = self.time_window()
        pref = self._pref()
        logx = self.fx_var.get() == "对数"
        dbmode = self.unit_var.get() == "dB"
        try:
            nseg = max(1, int(float(self.nseg_var.get())))
        except Exception:
            nseg = 1
        try:
            ov = float(self.ov_var.get())
        except Exception:
            ov = 50.0
        try:
            npk = max(0, int(float(self.npk_var.get())))
        except Exception:
            npk = 0

        stacked = self.layout_var.get() == "分格"
        if stacked:
            axs = fig.subplots(len(sel), 1, sharex=True, squeeze=False)[:, 0]
            pairs = list(zip(sel, axs))
        else:
            axs = [fig.subplots(1, 1)]
            pairs = [(s, axs[0]) for s in sel]
        self.ax_psd = list(axs)

        store, lines = [], []
        for j, (s, ax) in enumerate(pairs):
            m = (s["t"] >= lo) & (s["t"] <= hi)
            x = s["q"][q][m]
            try:
                f, P, info = psd_welch(x, s["fs"], self.win_var.get(), nseg, ov,
                                       self.demean_var.get())
            except Exception as e:
                ax.text(0.5, 0.5, str(e), transform=ax.transAxes, ha="center",
                        va="center", color=MUTED)
                continue
            y = 10 * np.log10(np.maximum(P, 1e-300) / pref ** 2) if dbmode else P
            c = C4[j % len(C4)]
            ax.plot(f[1:], y[1:], lw=1.0, color=c,
                    label="%s  N=%d, df=%.1f Hz" % (s["label"], m.sum(), info["df"]))
            if logx:
                ax.set_xscale("log")
            if not dbmode:
                ax.set_yscale("log")
            if stacked:
                ax.set_title("%s (%+.3f, %+.3f, %+.3f)" % (s["label"], *s["xyz"]),
                             loc="left", fontsize=9, color=INK1, pad=4)
            pref_lbl = ("20 µPa" if abs(pref - 2e-5) < 1e-15
                        else "%.3g %s" % (pref, unit))
            ax.set_ylabel(("dB re %s" % pref_lbl) if dbmode
                          else ("PSD  [%s²/Hz]" % unit), color=INK2, fontsize=8.5)
            self._style(ax)

            # 峰标注：用补零谱定位（频率精度不受 df 限制），数值取同一谱线
            pk = []
            if npk:
                try:
                    fp, Pp, _ = psd_welch(x, s["fs"], self.win_var.get(), nseg, ov,
                                          self.demean_var.get(),
                                          nfft=info["seglen"] * PK_ZP)
                    yp = 10 * np.log10(np.maximum(Pp, 1e-300) / pref ** 2)
                    pk = find_peaks(fp, yp, npk, fmin=max(20.0, fp[1]),
                                    min_sep=2.0 * info["df"],
                                    band=max(9.0, 3.0 * info["df"] / (fp[1] - fp[0])))
                except Exception:
                    pk = []
                if stacked or j == 0:
                    # 峰上打标记，数值集中列在面板左上角（峰挨得近时文字必然重叠）
                    parts = []
                    for i, (fm, ym) in enumerate(sorted(pk, key=lambda t: t[0]), 1):
                        yv = ym if dbmode else 10 ** (ym / 10) * pref ** 2
                        ax.plot([fm], [yv], marker="v", ms=4.5, color=c,
                                mec="white", mew=0.6, zorder=6, clip_on=False)
                        parts.append(("%d) %.0f Hz  %.1f dB" % (i, fm, ym)) if dbmode
                                     else ("%d) %.0f Hz  %.3g" % (i, fm, yv)))
                    ax.text(0.012, 0.972, "     ".join(parts), transform=ax.transAxes,
                            fontsize=7, color=c, va="top", ha="left", zorder=6)

            rms_td = float(np.sqrt(np.mean((x - x.mean()) ** 2))) if len(x) else 0.0
            rms_psd = float(np.sqrt(np.trapezoid(P, f)))
            store.append((s["label"], f, P))
            b1, b2 = self._spl_band(s["fs"])
            l_sp = band_total(f, P, pref, b1, b2, self.aw_var.get())
            lines.append("%-4s N=%5d  df=%7.2f Hz  段=%d  时域 rms=%.4g  谱积分=%.4g  %s"
                         "  SPL%.0f–%.0fHz=%.1f %s"
                         % (s["label"], m.sum(), info["df"], info["nseg"],
                            rms_td, rms_psd,
                            ("OASPL=%.1f dB" % (20 * np.log10(max(rms_td / pref, 1e-30)))
                             if dbmode else ""),
                            b1, b2, l_sp, "dB(A)" if self.aw_var.get() else "dB"))
            if pk:
                if dbmode:
                    s_pk = " | ".join("%.0f Hz %.1f dB" % (fm, ym) for fm, ym in pk)
                else:
                    s_pk = " | ".join("%.0f Hz %.3g" % (fm, 10 ** (ym / 10) * pref ** 2)
                                      for fm, ym in pk)
                lines.append("     " + s_pk)

        if stacked:
            axs[-1].set_xlabel("$f$  [Hz]", color=INK2)
            for ax in axs[:-1]:
                ax.set_xlabel("")
        else:
            axs[0].set_xlabel("$f$  [Hz]", color=INK2)
            axs[0].legend(frameon=False, fontsize=8, labelcolor=INK2, loc="lower left")

        fs = sel[0]["fs"]
        n0 = int(((sel[0]["t"] >= lo) & (sel[0]["t"] <= hi)).sum())
        self._sync_psd_hint(n0, fs)
        for ax in axs:
            for fm in self._marks():
                if fm > 0:
                    ax.axvline(fm, color=BASE, lw=0.8, ls=":", zorder=1)
            ax.set_xlim(20.0 if logx else 0.0, fs / 2)
            # 顶部留出余量，否则峰标注会压到面板标题上
            y_lo, y_hi = ax.get_ylim()
            ax.set_ylim(y_lo, y_hi + PK_HEAD * (y_hi - y_lo))

        fig.suptitle("PSD  %s  q = %s   窗口 %.1f–%.1f ms   %s窗   fs=%.2f kHz"
                     % (d.name, q, (lo - d.t0) * 1e3, (hi - d.t0) * 1e3,
                        self.win_var.get(), fs / 1e3),
                     color=INK1, fontsize=10.5, x=0.012, ha="left")
        self._finish(fig)
        self.can_p.draw_idle()

        self._psd_cache = store
        self._last_psd_lines = lines

        # 更新信息栏（前两行概况，后接每测点统计）
        d_ = self.data
        txt = [d_.short(),
               "窗口 %.1f–%.1f ms  N=%d  |  %s窗 分块 %d 重叠 %s%% 校正 %s 纵轴 %s"
               % ((lo - d_.t0) * 1e3, (hi - d_.t0) * 1e3, int((hi - lo) * d_.fs),
                  self.win_var.get(), nseg, self.ov_var.get(),
                  self.demean_var.get(), self.unit_var.get())] + lines
        self._say("\n".join(txt))

    def _spl_band(self, fs):
        """带限 SPL 的频率上下限（自动夹到 20 Hz .. fs/2）。"""
        try:
            b1 = float(self.spl1_var.get())
        except Exception:
            b1 = 20.0
        try:
            b2 = float(self.spl2_var.get())
        except Exception:
            b2 = fs / 2.0
        b1 = max(b1, 0.0)
        b2 = min(max(b2, b1 + 1.0), fs / 2.0)
        return b1, b2

    def draw_spl(self):
        fig = self.fig_s
        App._clear(fig)
        self.ax_spl = []
        d = self.data
        sel = self.selected()
        if not sel:
            fig.text(0.5, 0.5, "没有勾选测点", ha="center", va="center",
                     color=MUTED, fontsize=12)
            self.can_s.draw_idle()
            return

        q = self._qty()
        unit = QTY_UNIT[q]
        lo, hi = self.time_window()
        pref = self._pref()
        aw = bool(self.aw_var.get())
        logx = self.fx_var.get() == "对数"
        try:
            nseg = max(1, int(float(self.nseg_var.get())))
        except Exception:
            nseg = 1
        try:
            ov = float(self.ov_var.get())
        except Exception:
            ov = 50.0

        stacked = self.layout_var.get() == "分格"
        if stacked:
            axs = fig.subplots(len(sel), 1, sharex=True, squeeze=False)[:, 0]
            pairs = list(zip(sel, axs))
        else:
            axs = [fig.subplots(1, 1)]
            pairs = [(s, axs[0]) for s in sel]
        self.ax_spl = list(axs)

        cache = []
        lims = []
        for j, (s, ax) in enumerate(pairs):
            m = (s["t"] >= lo) & (s["t"] <= hi)
            x = s["q"][q][m]
            if len(x) < 64:
                ax.text(0.5, 0.5, "样本太少（<64 点）", transform=ax.transAxes,
                        ha="center", va="center", color=MUTED)
                continue
            f, P, info = psd_welch(x, s["fs"], self.win_var.get(), nseg, ov,
                                   self.demean_var.get())
            df = float(info["df"])
            # 每个 bin 的级别：P·Δf 就是把该 bin 的能量折算成等效声压
            Pw = P * 10 ** (a_weight_db(f) / 10.0) if aw else P
            L = 10 * np.log10(np.maximum(Pw * df, 1e-300) / pref ** 2)
            tot = 10 * np.log10(max(float(np.sum(Pw * df)), 1e-300) / pref ** 2)
            b1, b2 = self._spl_band(s["fs"])
            l_band = band_total(f, P, pref, b1, b2, aw)
            c = C4[j % len(C4)]
            ax.plot(f[1:], L[1:], lw=1.0, color=c,
                    label="%s  N=%d, df=%.1f Hz" % (s["label"], m.sum(), df))
            if logx:
                ax.set_xscale("log")
            if stacked:
                ax.set_title("%s (%+.3f, %+.3f, %+.3f)" % (s["label"], *s["xyz"]),
                             loc="left", fontsize=9, color=INK1, pad=4)
            unit_lbl = "dB(A)" if aw else "dB"
            ax.set_ylabel("SPL  [%s re %.3g %s]" % (unit_lbl, pref, unit),
                          color=INK2, fontsize=8.5)
            self._style(ax)
            rms_td = float(np.sqrt(np.mean((x - x.mean()) ** 2)))
            extra = ("" if aw else
                     "     时域 %.1f dB" % (20 * np.log10(max(rms_td / pref, 1e-30))))
            ax.text(0.012, 0.972,
                    "总级 %.1f %s     %.0f–%.0f Hz : %.1f %s%s"
                    % (tot, unit_lbl, b1, b2, l_band, unit_lbl, extra),
                    transform=ax.transAxes, fontsize=7.5, color=c,
                    va="top", ha="left", zorder=6)
            lims.append((ax, L[1:]))
            cache.append((s["label"], f, L))

        # 纵轴范围：分格时各自取，叠图时取并集（否则后画的点会把前面的截掉）
        if lims:
            groups = ([(ax, yv) for ax, yv in lims] if stacked else
                      [(axs[0], np.concatenate([yv for _, yv in lims]))])
            for ax, yv in groups:
                lo_d, hi_d = float(np.nanmin(yv)), float(np.nanmax(yv))
                pad = max(0.06 * (hi_d - lo_d), 3.0)
                ax.set_ylim(lo_d - pad, hi_d + 3.2 * pad)

        fs = sel[0]["fs"]
        for ax in axs:
            ax.set_xlim(20.0 if logx else 0.0, fs / 2.0)
            for bv in self._spl_band(fs):
                if ax.get_xlim()[0] < bv < ax.get_xlim()[1]:
                    ax.axvline(bv, color=BASE, lw=0.8, ls=":", zorder=1)

        if stacked:
            axs[-1].set_xlabel("$f$  [Hz]", color=INK2)
            for ax in axs[:-1]:
                ax.set_xlabel("")
        else:
            axs[0].set_xlabel("$f$  [Hz]", color=INK2)
            axs[0].legend(frameon=False, fontsize=8, labelcolor=INK2, loc="lower left")

        self._spl_cache = cache
        fig.suptitle("SPL  %s  q = %s   窗口 %.1f–%.1f ms   %s窗%s   fs=%.2f kHz"
                     % (d.name, q, (lo - d.t0) * 1e3, (hi - d.t0) * 1e3,
                        self.win_var.get(), "（A 计权）" if aw else "", fs / 1e3),
                     color=INK1, fontsize=10.5, x=0.012, ha="left")
        self._finish(fig)
        self.can_s.draw_idle()

    # ============================================================ 小波时频
    @staticmethod
    def _fnum(s, default):
        try:
            v = float(str(s).strip())
            return v if np.isfinite(v) else default
        except Exception:
            return default

    def _wave_mode_changed(self):
        """色标在 dB / 线性 / 无量纲 之间切换。"""
        nd = self.wdb_var.get() == "nd"
        try:
            self.sp_dr.configure(state="normal" if self.wdb_var.get() == "dB"
                                 else "disabled")
            self.cb_norm.configure(state="readonly" if nd else "disabled")
        except Exception:
            pass
        for v in (self.wvmin_var, self.wvmax_var):   # 单位变了，旧范围不再适用
            v.set("")
        self.redraw()

    def _wave_settings(self, fs):
        """读取小波控件并夹到合理范围。"""
        w0 = self._fnum(self.wom_var.get(), 6.0)
        w0 = float(np.clip(w0, 2.0, 40.0))
        try:
            nf = int(float(self.wnf_var.get()))
        except Exception:
            nf = 160
        nf = int(np.clip(nf, 16, 800))
        fmax_lim = fs / 2.0
        f1 = self._fnum(self.wf1_var.get(), 20.0)
        f2 = self._fnum(self.wf2_var.get(), fmax_lim)
        f1 = float(np.clip(f1, 0.5, fmax_lim / 1.01))
        f2 = float(np.clip(f2, f1 * 1.01, fmax_lim))
        return {"w0": w0, "nf": nf, "f1": f1, "f2": f2,
                "logf": bool(self.wlog_var.get())}

    def draw_wave(self):
        fig = self.fig_w
        App._clear(fig)
        self.ax_wave = []
        self._wave_hover = []
        d = self.data
        sel = self.selected()
        if not sel:
            fig.text(0.5, 0.5, "没有勾选测点", ha="center", va="center",
                     color=MUTED, fontsize=12)
            self.can_w.draw_idle()
            return

        q = self._qty()
        unit = QTY_UNIT[q]
        lo, hi = self.time_window()
        pref = self._pref()
        fs = float(np.median([s["fs"] for s in sel]))
        st = self._wave_settings(fs)
        w0, nf, f1, f2, logf = st["w0"], st["nf"], st["f1"], st["f2"], st["logf"]
        freqs = freq_grid(f1, f2, nf, logf)
        fe = freq_edges(freqs, logf)
        mode = self.wdb_var.get()
        dbmode = mode == "dB"
        ndmode = mode == "nd"
        cmap = self.wcmap_var.get() or WAVE_CMAPS[0]

        # ---- 计算（结果按参数缓存，改色标/色图时只重绘）
        key = (id(d), tuple(s["label"] for s in sel), q,
               round(lo, 9), round(hi, 9), w0, nf,
               round(f1, 6), round(f2, 6), logf, self.demean_var.get())
        if key == self._wave_key and self._wave_raw:
            raw = self._wave_raw
        else:
            raw = []
            for s in sel:
                m = (s["t"] >= lo) & (s["t"] <= hi)
                x = s["q"][q][m].astype(float)
                if len(x) < 32:
                    raw.append((s["label"], None, None, freqs, None))
                    continue
                dm = self.demean_var.get()
                if dm == "去均值":
                    x -= x.mean()
                elif dm == "去趋势":
                    xx = np.arange(len(x), dtype=float)
                    x -= np.polyval(np.polyfit(xx, x, 1), xx)
                W = morlet_cwt(x, s["fs"], freqs, w0)
                block = int(max(1, np.ceil(len(x) / 1200.0)))
                Pd, tc, te = block_mean(np.abs(W) ** 2, block, s["rel"][m])
                raw.append((s["label"], tc, te, freqs,
                            np.sqrt(Pd / 2.0).astype(np.float32)))
            self._wave_raw = raw
            self._wave_key = key

        # ---- 显示矩阵与色标范围
        Zs = []
        self._wave_gmaxs = [1.0] * len(raw)
        if ndmode:
            # 无量纲：|W| 除以本测点（或全部已选测点）全段最大值
            if self.wnorm_var.get() == "本测点最大":
                gs = [max(float(c[4].max()), 1e-30) if c[4] is not None else 1.0
                      for c in raw]
            else:
                g = max([float(c[4].max()) for c in raw if c[4] is not None] + [1e-30])
                gs = [g] * len(raw)
            self._wave_gmaxs = gs
            Zs = [None if c[4] is None else c[4].astype(float) / gs[i]
                  for i, c in enumerate(raw)]
        else:
            for lab, tc, te, ff, rms in raw:
                Zs.append(None if rms is None else
                          (20.0 * np.log10(np.maximum(rms, 1e-30) / pref)
                           if dbmode else rms.astype(float)))

        vmin_man = self._num(self.wvmin_var.get())
        vmax_man = self._num(self.wvmax_var.get())
        dr = 60.0
        if ndmode:
            lo_auto, hi_auto = 0.0, 1.0
        else:
            vv = [Z[::2, ::4].ravel() for Z in Zs if Z is not None]
            allv = np.concatenate(vv) if vv else np.array([0.0])
            allv = allv[np.isfinite(allv)]
            if len(allv) == 0:
                allv = np.array([0.0, 1.0])
            hi_auto = float(np.percentile(allv, 99.9))
            if dbmode:
                dr = float(np.clip(self._fnum(self.wdr_var.get(), 60.0), 5.0, 140.0))
                lo_auto = hi_auto - dr
            else:
                lo_auto = 0.0
        vmin = lo_auto if vmin_man is None else vmin_man
        vmax = hi_auto if vmax_man is None else vmax_man
        if dbmode:                       # 只填一端时，另一端按动态范围推
            if vmin_man is None and vmax_man is not None:
                vmin = vmax_man - dr
            elif vmax_man is None and vmin_man is not None:
                vmax = vmin_man + dr
        if not np.isfinite(vmin) or not np.isfinite(vmax) or vmax <= vmin:
            vmin, vmax = (lo_auto, hi_auto) if hi_auto > lo_auto else (0.0, 1.0)

        # ---- 绘图：热图不叠放，每个测点一个面板
        n = len(sel)
        axs = fig.subplots(n, 1, squeeze=False)[:, 0]
        self.ax_wave = list(axs)
        meshes = []
        got_legend = False
        for j, (ax, item, Z) in enumerate(zip(axs, raw, Zs)):
            lab, tc, te, ff, rms = item
            ax.set_facecolor(SURF)
            if Z is None:
                ax.text(0.5, 0.5, "所选时间范围内样本太少（<32 点）",
                        transform=ax.transAxes, ha="center", va="center", color=MUTED)
                continue
            pm = ax.pcolormesh(te, fe, Z, cmap=cmap, vmin=vmin, vmax=vmax,
                               shading="flat", rasterized=True)
            meshes.append(pm)
            if logf:
                ax.set_yscale("log")
            ax.set_xlim((lo - d.t0) * 1e3, (hi - d.t0) * 1e3)
            ax.set_ylim(fe[0], fe[-1])

            if self.wridge_var.get():
                ipk = np.argmax(rms, axis=0)
                r = _medfilt1(ff[ipk], 7)
                ln, = ax.plot(tc, r, color=INK1, lw=0.9, alpha=0.95, zorder=6,
                              label="最强频率")
                ln.set_path_effects([pe.Stroke(linewidth=2.4, foreground="white",
                                               alpha=0.9), pe.Normal()])
                if not got_legend:
                    ax.legend(frameon=True, fontsize=7.5, labelcolor=INK2,
                              loc="lower right", facecolor=SURF,
                              edgecolor=GRID, framealpha=0.85)
                    got_legend = True

            i, k = np.unravel_index(int(np.argmax(rms)), rms.shape)
            L = 20.0 * np.log10(max(float(rms[i, k]) / pref, 1e-30))
            if ndmode:
                stxt = ("最强 %.0f Hz @ %.2f ms  %.3f (%.1f dB)"
                        % (ff[i], tc[k], float(Z[i, k]), L))
            elif dbmode:
                stxt = "最强 %.0f Hz @ %.2f ms  %.1f dB" % (ff[i], tc[k], L)
            else:
                stxt = ("最强 %.0f Hz @ %.2f ms  %.3g %s"
                        % (ff[i], tc[k], float(rms[i, k]), unit))
            ax.text(0.012, 0.975, stxt,
                    transform=ax.transAxes, fontsize=7.5, color=INK1,
                    va="top", ha="left", zorder=8,
                    bbox=dict(facecolor=SURF, alpha=0.78, edgecolor="none", pad=1.5))
            ax.set_title("%s (%+.3f, %+.3f, %+.3f)" % (lab, *sel[j]["xyz"]),
                         loc="left", fontsize=9, color=INK1, pad=4)
            ax.set_ylabel("$f$  [Hz]", color=INK2, fontsize=8.5)
            self._style(ax)
            for fm in self._marks():
                if fe[0] < fm < fe[-1]:
                    ax.axhline(fm, color="white", lw=0.8, ls=":", alpha=0.75, zorder=5)

            txt = ax.text(0.995, 0.975, "", transform=ax.transAxes,
                          ha="right", va="top", fontsize=7.5, color=INK1, zorder=9,
                          visible=False,
                          bbox=dict(facecolor=SURF, alpha=0.8, edgecolor="none", pad=1.5))
            self._wave_hover.append((ax, txt, j))

        axs[-1].set_xlabel("t − t_start  [ms]", color=INK2)
        for ax in axs[:-1]:
            ax.set_xlabel("")

        if meshes:
            cb = fig.colorbar(meshes[0], ax=list(axs), pad=0.012, fraction=0.035)
            if ndmode:
                cbl = ("归一化幅值（无量纲，1 = %s）"
                       % ("本测点最大" if self.wnorm_var.get() == "本测点最大"
                          else "全选最大"))
            elif dbmode:
                cbl = "dB re %.3g %s" % (pref, unit)
            else:
                cbl = "RMS  [%s]" % unit
            cb.set_label(cbl, color=INK2, fontsize=8.5)
            cb.ax.tick_params(colors=MUTED, labelsize=8, length=3)
            cb.outline.set_visible(False)

        # ---- 分辨率提示
        dt_ms = w0 / (2.0 * np.pi * freqs) * 1e3
        span = (hi - lo) * 1e3
        hint = ("f %.4g–%.4g Hz · %d 点 · Δt(波包σ) %.3g–%.3g ms · 边缘约 1 个波包不可靠"
                % (freqs[0], freqs[-1], len(freqs), dt_ms[-1], dt_ms[0]))
        if dt_ms[0] > span / 4.0:
            hint += "\n⚠ 低频波包已接近记录长度，低频随时间变化不可信"
        self.wave_hint_var.set(hint)

        fig.suptitle("小波时频  %s  q = %s  Morlet ω0=%.0f  %d 点  窗口 %.1f–%.1f ms  fs=%.2f kHz"
                     % (d.name, q, w0, len(freqs), (lo - d.t0) * 1e3,
                        (hi - d.t0) * 1e3, fs / 1e3),
                     color=INK1, fontsize=10.5, x=0.012, ha="left")
        self._finish(fig, tight=False)
        self.can_w.draw_idle()

    # ============================================================ 庞加莱 / Floquet
    def _pf_settings(self):
        trig = {"后缘 p（外部，推荐）": "te",
                "剪切层 p（外部）": "midp",
                "远场 p（作触发）": "far",
                "前缘 p（作触发）": "leading",
                "剪切层 v（作触发）": "vmid"}.get(
            self.pf_trigger_var.get(), "te")
        fit = ("difference" if "差值" in self.pf_fit_var.get()
               else "affine")
        minp = self._fnum(self.pf_minp_var.get(), 0.0)
        drop = self._fnum(self.pf_drop_var.get(), 10.0)
        dual = bool(self.pf_dual_var.get())
        f1 = float(self._fnum(self.pf_f1_var.get(), 0.0) or 0.0)
        f2 = float(self._fnum(self.pf_f2_var.get(), 0.0) or 0.0)
        auto = bool(self.pf_auto_var.get())
        tol = float(np.clip(self._fnum(self.pf_tol_var.get(), 12.0) or 12.0,
                            1.0, 50.0)) / 100.0
        win = float(np.clip(self._fnum(self.pf_win_var.get(), 4.0) or 4.0,
                            1.0, 20.0))
        statebp = bool(self.pf_statebp_var.get())
        state_sel = []
        if self.pf_use_LE_var.get():
            state_sel.append("p_LE")
        if self.pf_use_far_var.get():
            state_sel.append("p_far")
        if self.pf_use_vmid_var.get():
            state_sel.append("v_mid")
        return (trig, fit, float(minp or 0.0), float(drop or 0.0),
                dual, f1, f2, auto, tol, win, statebp, state_sel)

    @staticmethod
    def _pf_stable_txt(res):
        s = res.get("stable")
        if not s:
            return ""
        if s.get("found"):
            return ("稳定段 %.3f s（丢弃 %.1f%%）"
                    % (s["start_s"], 100.0 * s.get("drop_frac", 0.0)))
        return ("⚠ 未找到稳定段（首/末 RMS %.2f；%s）"
                % (s.get("ratio", np.nan), s.get("reason", "")))

    def _pf_phase(self, ax, res, tag, color):
        """带通后状态轨迹的 PCA 相图 + 庞加莱截面点。"""
        if not isinstance(res, dict):
            ax.set_axis_off()
            return
        Z = res.get("Ztraj")
        X = res.get("X")
        if Z is None or Z.shape[1] < 1:
            ax.text(0.5, 0.5, "%s\n没有可用状态轨迹" % tag,
                    transform=ax.transAxes, ha="center", va="center",
                    color=MUTED, fontsize=9)
            ax.set_axis_off()
            return
        if Z.shape[1] == 1:
            z = _analytic_signal(Z[:, 0])
            tc = res["t"]
            tt = res["ttraj"]
            zi = np.interp(tc, tt, z.imag)
            ax.plot(z.real, z.imag, lw=0.6, color=color, alpha=0.65,
                    zorder=2)
            ax.scatter(X[:, 0], zi, s=14, facecolors="white",
                       edgecolors=color, linewidths=0.8, zorder=3)
            ax.set_xlabel("$X$", color=INK2, fontsize=8)
            ax.set_ylabel(r"$\mathcal{H}(X)$", color=INK2, fontsize=8)
            ax.set_title("%s  相图（解析信号）" % tag, loc="left",
                         fontsize=9, color=INK1)
            ax.text(0.02, 0.97, "Hilbert 变换：X–H(X)",
                    transform=ax.transAxes, fontsize=7, color=INK2,
                    va="top")
            ax.set_aspect("equal", adjustable="datalim")
            self._style(ax)
            return
        Zc = Z - Z.mean(axis=0)
        _, S, Vt = np.linalg.svd(Zc, full_matrices=False)
        basis = Vt[:2].T
        Y = Zc @ basis
        Xp = (X - Z.mean(axis=0)) @ basis
        ax.plot(Y[:, 0], Y[:, 1], lw=0.6, color=color, alpha=0.65,
                zorder=2)
        ax.scatter(Xp[:, 0], Xp[:, 1], s=14, facecolors="white",
                   edgecolors=color, linewidths=0.8, zorder=3)
        ax.set_xlabel("PC1", color=INK2, fontsize=8)
        ax.set_ylabel("PC2", color=INK2, fontsize=8)
        ax.set_title("%s  相图（PCA）" % tag, loc="left", fontsize=9,
                     color=INK1)
        var = (S ** 2) / max(float(np.sum(S ** 2)), 1e-30)
        ax.text(0.02, 0.97, "PC1 %.0f%% / PC2 %.0f%%"
                % (100 * var[0], 100 * var[1]), transform=ax.transAxes,
                fontsize=7, color=INK2, va="top")
        ax.set_aspect("equal", adjustable="datalim")
        self._style(ax)

    def _pf_panel(self, ax, ax2, res, tag, color):
        """画一个频带的 d_k 与乘子；res 为异常时显示错误文本。"""
        if not isinstance(res, dict):
            ax.text(0.5, 0.5, "%s\n%s" % (tag, res), transform=ax.transAxes,
                    ha="center", va="center", color=MUTED, fontsize=9,
                    wrap=True)
            ax.set_axis_off()
            ax2.set_axis_off()
            return np.nan, True
        k = np.arange(1, len(res["d"]) + 1)
        ax.semilogy(k, np.maximum(res["d"], 1e-300), "o-", ms=3.0, lw=0.9,
                    color=color)
        ax.set_xlabel("周期序号 $k$", color=INK2, fontsize=8)
        ax.set_ylabel(r"$\|X_{k+1}-X_k\|_2$", color=INK2, fontsize=8)
        ax.set_title("%s  %d 周期  f=%.1f Hz"
                     % (tag, res["n"], res["f"]), loc="left",
                     fontsize=9, color=INK1)
        self._style(ax)

        th = np.linspace(0, 2 * np.pi, 361)
        ax2.plot(np.cos(th), np.sin(th), ls="--", lw=0.8, color=BASE,
                 zorder=1)
        ev = res["eig"]
        ax2.scatter(ev.real, ev.imag, s=24, color=color, zorder=3,
                    edgecolors="white", linewidths=0.5)
        for i, z in enumerate(ev):
            ax2.annotate("%d" % (i + 1), (z.real, z.imag),
                         textcoords="offset points", xytext=(4, 4),
                         fontsize=7.0, color=INK2)
        lim = max(1.15, 1.15 * float(np.max(np.abs(ev))) if len(ev) else 1.0)
        ax2.set_xlim(-lim, lim)
        ax2.set_ylim(-lim, lim)
        ax2.set_aspect("equal", adjustable="box")
        ax2.set_xlabel(r"Re$(\mu)$", color=INK2, fontsize=8)
        ax2.set_ylabel(r"Im$(\mu)$", color=INK2, fontsize=8)
        mu = float(np.max(np.abs(ev))) if len(ev) else np.nan
        bad = (not np.isfinite(mu) or mu > 1.0 or res["resid"] > 0.25
               or res["cond"] > 1e6)
        ax2.set_title("%s  |μ|max=%.4f" % (tag, mu), loc="left",
                      fontsize=9, color=INK1)
        self._style(ax2)
        return mu, bad

    def draw_pf(self):
        fig = self.fig_f
        App._clear(fig)
        self.ax_pf = []
        self._pf_cache = None
        d = self.data
        if d is None:
            fig.text(0.5, 0.5, "读取文件后显示", ha="center", va="center",
                     color=MUTED, fontsize=12)
            self.can_f.draw_idle()
            return
        lo, hi = self.time_window()
        (trig, fit, minp, drop, dual, f1, f2, auto, tol,
         win, statebp, state_sel) = self._pf_settings()
        fit_txt = "仿射返回映射" if fit == "affine" else "差值映射"

        if dual:
            try:
                if f1 > 0 and f2 > 0:
                    freqs = [f1, f2]
                else:
                    auto = detect_pf_frequencies(d.series, lo, hi, trig)
                    freqs = [f1 if f1 > 0 else auto[0],
                             f2 if f2 > 0 else auto[1]]
                if min(freqs) <= 0 or max(freqs) >= 0.5 * d.fs:
                    raise ValueError("频率超出 0–fs/2")
                if abs(freqs[1] - freqs[0]) < 0.05 * max(freqs):
                    raise ValueError("f1 和 f2 太接近")
                results = []
                for f in freqs:
                    try:
                        results.append(poincare_floquet(
                            d.series, lo, hi, trig, minp, fit, drop,
                            freq=f, filter_state=True,
                            auto_start=auto, stable_tol=tol,
                            stable_win_cycles=win,
                            state_sel=state_sel))
                    except Exception as e:
                        results.append(e)
                self._pf_cache = {"dual": True, "freqs": freqs,
                                  "results": results}
            except Exception as e:
                fig.text(0.5, 0.5, "双频带通\n%s" % e, ha="center",
                         va="center", color=MUTED, fontsize=11, wrap=True)
                self.pf_hint_var.set(str(e))
                self.can_f.draw_idle()
                return

            axs = fig.subplots(2, 3, squeeze=False)
            self.ax_pf = list(axs.flat)
            hs, ref = [], None
            for row, (f, res) in enumerate(zip(freqs, results)):
                mu, bad = self._pf_panel(axs[row, 0], axs[row, 1], res,
                                         "f=%.1f Hz" % f,
                                         C4[row % len(C4)])
                self._pf_phase(axs[row, 2], res, "f=%.1f Hz" % f,
                               C4[row % len(C4)])
                if isinstance(res, dict):
                    ref = ref or res
                    hs.append("f=%.1f: 周期 %d · |μ|max=%.4f · cond=%.2e"
                              " · 残差=%.3g%s · %s"
                              % (f, res["n"], mu, res["cond"], res["resid"],
                                 " ⚠" if bad else "",
                                 self._pf_stable_txt(res)))
                else:
                    hs.append("f=%.1f: %s" % (f, res))
            state_txt = (", ".join(ref["names"]) if ref else "?")
            trig_txt = (ref["trigger_name"] if ref else PF_TRIGGERS[trig][0])
            fig.suptitle(
                "双频各自带通  %s   状态 [%s]   触发 %s   "
                "f1=%.1f  f2=%.1f Hz   %s"
                % (d.name, state_txt, trig_txt, freqs[0], freqs[1],
                   fit_txt), color=INK1, fontsize=10.5, x=0.012,
                ha="left")
            self._finish(fig)
            self.can_f.draw_idle()
            self.pf_hint_var.set("\n".join(hs))
            return

        try:
            res = poincare_floquet(
                d.series, lo, hi, trig, minp, fit, drop,
                freq=(f1 if f1 > 0 else None), filter_state=statebp,
                auto_start=auto, stable_tol=tol, stable_win_cycles=win,
                state_sel=state_sel)
        except Exception as e:
            fig.text(0.5, 0.5, "庞加莱 / Floquet\n%s" % e,
                     ha="center", va="center", color=MUTED, fontsize=11,
                     wrap=True)
            self.pf_hint_var.set(str(e))
            self.can_f.draw_idle()
            return
        self._pf_cache = res
        axs = fig.subplots(1, 3,
                           gridspec_kw={"width_ratios": [1.2, 1, 1]})
        self.ax_pf = list(axs)
        mu, bad = self._pf_panel(axs[0], axs[1], res, "单频", C4[0])
        self._pf_phase(axs[2], res, "单频", C4[0])
        fig.suptitle(
            "庞加莱 / Floquet  %s   状态 [%s]   触发 %s（主峰 %.1f Hz）  "
            "%s   %d 周期   f=%.2f Hz"
            % (d.name, ", ".join(res["names"]), res["trigger_name"],
               res["trigger_f0"], fit_txt, res["n"], res["f"]),
            color=INK1, fontsize=10.5, x=0.012, ha="left")
        self._finish(fig)
        self.can_f.draw_idle()
        self.pf_hint_var.set(
            "周期 %d · f=%.2f Hz · 触发主峰 %.1f Hz · |μ|max=%.4f · "
            "cond=%.2e · 残差=%.3g%s · %s"
            % (res["n"], res["f"], res["trigger_f0"], mu, res["cond"],
               res["resid"], "  ⚠ 检查收敛/残差" if bad else "  ✓ 可接受",
               self._pf_stable_txt(res)))

    def export_pf_csv(self):
        if self.data is None:
            return
        if self._pf_cache is None:
            self.draw_pf()
        res = self._pf_cache
        if res is None:
            messagebox.showinfo("提示", "当前没有可导出的庞加莱/Floquet 结果。")
            return
        p = filedialog.asksaveasfilename(
            title="导出庞加莱 / Floquet", defaultextension=".csv",
            initialfile="_gui_poincare.csv",
            initialdir=os.path.dirname(self.path_var.get()) or os.getcwd(),
            filetypes=[("CSV", "*.csv")])
        if not p:
            return
        base = os.path.splitext(p)[0]
        try:
            if isinstance(res, dict) and res.get("dual"):
                bases = []
                for f, r in zip(res["freqs"], res["results"]):
                    if isinstance(r, dict):
                        b = "%s_f%.1f" % (base, f)
                        self._write_pf_files(b, r)
                        bases.append(b)
                if not bases:
                    raise ValueError("两个频带都没有可导出的结果")
                self._say("已保存 %d 个频带：%s"
                          % (len(bases), "，".join(bases)), clear=False)
            else:
                n = self._write_pf_files(base, res)
                self._say("已保存 %s_poincare.csv 等 %d 个文件"
                          % (base, n), clear=False)
        except Exception:
            tb = traceback.format_exc(limit=3)
            self._say("庞加莱/Floquet 导出失败：\n" + tb, clear=False)
            messagebox.showerror("导出失败", tb)

    def _write_pf_files(self, base, res):
        names = res["names"]
        n = len(res["t"])
        cols = [np.arange(1, n + 1), res["t"], res["X"], res["Xraw"]]
        hdr = (["cycle", "t_s"] + ["%s_z" % k for k in names]
               + ["%s_raw" % k for k in names])
        np.savetxt(base + "_poincare.csv", np.column_stack(cols),
                   delimiter=",", header=",".join(hdr), comments="",
                   fmt="%.9g")
        np.savetxt(base + "_distance.csv",
                   np.column_stack([np.arange(1, len(res["d"]) + 1),
                                    res["t"][:-1], res["d"]]),
                   delimiter=",", header="k,t_s,d", comments="", fmt="%.9g")
        np.savetxt(base + "_A.csv", res["A"], delimiter=",",
                   header=",".join(names), comments="", fmt="%.9g")
        ev = res["eig"]
        np.savetxt(base + "_eigs.csv",
                   np.column_stack([np.arange(1, len(ev) + 1),
                                    ev.real, ev.imag, np.abs(ev),
                                    np.degrees(np.angle(ev))]),
                   delimiter=",",
                   header="i,real,imag,abs,angle_deg", comments="",
                   fmt="%.9g")
        nfile = 5
        Z = res.get("Ztraj")
        tt = res.get("ttraj")
        if Z is not None and len(tt) == len(Z) and Z.shape[1] >= 2:
            Zc = Z - Z.mean(axis=0)
            _, S, Vt = np.linalg.svd(Zc, full_matrices=False)
            Y = Zc @ Vt[:2].T
            np.savetxt(base + "_trajectory.csv",
                       np.column_stack([tt, Y, Z]), delimiter=",",
                       header=",".join(["t_s", "PC1", "PC2"]
                                       + ["%s_z" % k for k in names]),
                       comments="", fmt="%.9g")
            var = (S ** 2) / max(float(np.sum(S ** 2)), 1e-30) * 100.0
            pca = np.column_stack([np.arange(1, len(S) + 1), var, Vt])
            np.savetxt(base + "_pca.csv", pca, delimiter=",",
                       header=",".join(["component", "explained_percent"]
                                       + list(names)),
                       comments="", fmt="%.9g")
            nfile += 2
        elif Z is not None and len(tt) == len(Z) and Z.shape[1] == 1:
            z = _analytic_signal(Z[:, 0])
            np.savetxt(base + "_trajectory.csv",
                       np.column_stack([tt, z.real, z.imag]),
                       delimiter=",", header="t_s,X,HilbertX",
                       comments="", fmt="%.9g")
            nfile += 1
        with open(base + "_summary.txt", "w", encoding="utf-8-sig",
                  newline="\n") as fh:
            fh.write("# PyFR probe Poincare / Floquet\n")
            fh.write("state = %s\n" % ",".join(names))
            fh.write("trigger = %s\n" % res["trigger"])
            fh.write("trigger_name = %s\n" % res["trigger_name"])
            fh.write("fit = %s\n" % res["fit"])
            fh.write("cycles = %d\n" % res["n"])
            fh.write("period_s = %.9g\n" % res["period"])
            fh.write("f_Hz = %.9g\n" % res["f"])
            fh.write("trigger_f0_Hz = %.9g\n" % res["trigger_f0"])
            fh.write("filter_state = %s\n" % res["filter_state"])
            fh.write("band_frac = %.3g\n" % res["band_frac"])
            fh.write("drop_pct = %.3g\n" % res["drop_pct"])
            fh.write("drop_used_pct = %.3g\n" % res["drop_used_pct"])
            s = res.get("stable")
            if s:
                fh.write("stable_found = %s\n" % s.get("found"))
                fh.write("stable_start_s = %.9g\n" % s.get("start_s", 0.0))
                fh.write("stable_drop_frac = %.9g\n"
                         % s.get("drop_frac", 0.0))
                fh.write("stable_first_last_ratio = %.9g\n"
                         % s.get("ratio", np.nan))
                fh.write("stable_n_windows = %d\n"
                         % s.get("n_windows", 0))
                fh.write("stable_reason = %s\n"
                         % (s.get("reason", "") or "-"))
            fh.write("cond = %.9g\n" % res["cond"])
            fh.write("resid = %.9g\n" % res["resid"])
            fh.write("mean = %s\n" % ",".join("%.9g" % v
                                              for v in res["mean"]))
            fh.write("std = %s\n" % ",".join("%.9g" % v
                                             for v in res["std"]))
            fh.write("eig = %s\n" % ",".join(
                "%.9g%+.9gj" % (z.real, z.imag) for z in ev))
        return nfile

    def _on_wave_hover(self, ev):
        """鼠标悬停：光标处的值 + 该时刻的最强频率。"""
        if not self._wave_hover or not self._wave_raw:
            return
        pref = self._pref()
        mode = self.wdb_var.get()
        unit = QTY_UNIT[self._qty()]
        hit = False
        for ax, txt, j in self._wave_hover:
            item = self._wave_raw[j] if j < len(self._wave_raw) else None
            if (ev.inaxes is not ax or item is None or item[4] is None
                    or ev.xdata is None or ev.ydata is None):
                if txt.get_visible():
                    txt.set_visible(False)
                continue
            lab, tc, te, ff, rms = item
            gmax = (self._wave_gmaxs[j]
                    if j < len(self._wave_gmaxs) and self._wave_gmaxs[j] else 1.0)
            i = int(np.argmin(np.abs(ff - ev.ydata)))
            k = int(np.argmin(np.abs(tc - ev.xdata)))
            ip = int(np.argmax(rms[:, k]))                # 该时刻最强频率
            v = float(rms[i, k])
            vp = float(rms[ip, k])
            if mode == "nd":
                s = ("t = %.2f ms\n光标 %.0f Hz  %.3f\n最强 %.0f Hz  %.3f  (%.1f dB)"
                     % (tc[k], ff[i], v / gmax, ff[ip], vp / gmax,
                        20 * np.log10(max(vp / pref, 1e-30))))
            elif mode == "dB":
                s = ("t = %.2f ms\n光标 %.0f Hz  %.1f dB\n最强 %.0f Hz  %.1f dB"
                     % (tc[k], ff[i], 20 * np.log10(max(v / pref, 1e-30)),
                        ff[ip], 20 * np.log10(max(vp / pref, 1e-30))))
            else:
                s = ("t = %.2f ms\n光标 %.0f Hz  %.3g %s\n最强 %.0f Hz  %.3g %s"
                     % (tc[k], ff[i], v, unit, ff[ip], vp, unit))
            txt.set_text(s)
            txt.set_visible(True)
            hit = True
        if hit:
            self.can_w.draw_idle()

    # ---- 公共样式
    @staticmethod
    def _style(ax):
        ax.grid(True, which="major", color=GRID, lw=0.7)
        ax.grid(True, which="minor", color=GRID, lw=0.4, alpha=0.6)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(BASE)
        ax.tick_params(colors=MUTED, labelsize=8.5, length=3)
        ax.set_facecolor(SURF)

    @staticmethod
    def _clear(fig):
        # 清屏时共享的对数轴会被重置为 (0,1)，matplotlib 报一句无害的警告
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            fig.clear()

    @staticmethod
    def _finish(fig, tight=True):
        fig.set_facecolor(SURF)
        if not tight:                      # 已用 constrained layout（带色标的图）
            return
        try:
            fig.tight_layout(rect=[0, 0, 1, 0.955])
        except Exception:
            pass

    def _marks(self):
        out = []
        for tok in self.marks_var.get().replace(";", ",").split(","):
            tok = tok.strip()
            if not tok:
                continue
            try:
                out.append(float(tok))
            except Exception:
                pass
        return out

    # ============================================================ 坐标
    def _active_axes(self):
        idx = self.nb.index(self.nb.select())
        return (self.ax_time, self.ax_psd, self.ax_spl, self.ax_wave,
                self.ax_pf)[idx]

    def _active_canvas(self):
        idx = self.nb.index(self.nb.select())
        return (self.can_t, self.can_p, self.can_s, self.can_w,
                self.can_f)[idx]

    @staticmethod
    def _num(v):
        try:
            s = str(v).strip()
            return float(s) if s else None
        except Exception:
            return None

    def apply_axes(self):
        axes = self._active_axes()
        if not axes:
            return
        x1, x2 = self._num(self.xmin_var.get()), self._num(self.xmax_var.get())
        y1, y2 = self._num(self.ymin_var.get()), self._num(self.ymax_var.get())
        logx = axes[0].get_xscale() == "log"
        logy = axes[0].get_yscale() == "log"
        for ax in axes:
            if x1 is not None and x2 is not None and x2 > x1 and (not logx or x1 > 0):
                ax.set_xlim(x1, x2)
            if y1 is not None and y2 is not None and y2 > y1 and (not logy or y1 > 0):
                ax.set_ylim(y1, y2)
        self._active_canvas().draw_idle()

    def read_axes(self):
        axes = self._active_axes()
        if not axes:
            return
        x1, x2 = axes[0].get_xlim()
        y1, y2 = axes[0].get_ylim()
        self.xmin_var.set("%.6g" % x1)
        self.xmax_var.set("%.6g" % x2)
        self.ymin_var.set("%.6g" % y1)
        self.ymax_var.set("%.6g" % y2)

    def _clear_axes(self):
        for v in (self.xmin_var, self.xmax_var, self.ymin_var, self.ymax_var):
            v.set("")

    def _sync_axes_entries(self):
        self._clear_axes()

    def _on_tab(self, _e=None):
        """切页时清空坐标输入；小波页按需绘制（它比 PSD/SPL 贵）。"""
        self._sync_axes_entries()
        if self.data is not None:
            idx = self.nb.index(self.nb.select())
            if idx == 3:
                self.draw_wave()
            elif idx == 4:
                self.draw_pf()

    # ============================================================ 导出
    def _time_export_opts(self):
        """读取时序导出控件（全部物理量 / SPL 包络 / 抽稀）。"""
        try:
            step = max(1, int(float(self.ts_step_var.get())))
        except Exception:
            step = 1
        try:
            win_ms = max(0.2, float(self.ts_envw_var.get()))
        except Exception:
            win_ms = 5.0
        return {"allq": bool(self.ts_allq_var.get()),
                "env": bool(self.ts_env_var.get()),
                "win_ms": win_ms, "step": step}

    def export_time_csv(self):
        """时序信号按测点拆列导出：单个 CSV，每个测点（及物理量）一列。"""
        d = self.data
        if d is None:
            messagebox.showinfo("提示", "先读取一个数据文件。")
            return
        if not self.selected():
            messagebox.showinfo("提示", "至少勾选一个测点。")
            return
        p = filedialog.asksaveasfilename(
            title="保存时序信号（按测点拆列）", defaultextension=".csv",
            initialfile=os.path.splitext(d.name)[0] + "_timeseries.csv",
            initialdir=os.path.dirname(self.path_var.get()) or os.getcwd(),
            filetypes=[("CSV", "*.csv")])
        if not p:
            return
        try:
            self._write_time_csv(p)
        except Exception:
            self._say("导出失败：\n" + traceback.format_exc(limit=3))
            messagebox.showerror("导出失败", traceback.format_exc(limit=3))

    def _write_time_csv(self, p, sel=None):
        """把当前时间窗内的时序信号写成宽表 CSV。

        · 首两列 t_s / t_rel_ms（相对文件首样本）
        · 之后每个 (测点, 物理量) 一列，列名含测点标签与坐标
        · 各测点时间戳一致时共用一条时间轴；不一致时取时间戳并集，
          缺失处写 NaN，绝不插值
        · 可选附 SPL 包络列（去均值后滑动 RMS → dB re pref）
        """
        d = self.data
        sel = sel or self.selected()
        if not sel:
            raise ValueError("没有勾选测点")
        lo, hi = self.time_window()
        opt = self._time_export_opts()
        step, use_env, win_ms = opt["step"], opt["env"], opt["win_ms"]
        qs = [q for q, _ in QTY] if opt["allq"] else [self._qty()]
        pref = self._pref()

        masks = [(s["t"] >= lo) & (s["t"] <= hi) for s in sel]
        ts = [s["t"][m] for s, m in zip(sel, masks)]
        if not any(len(t) for t in ts):
            raise ValueError("当前时间窗内没有样本")

        same = all(len(t) == len(ts[0]) and
                   np.allclose(t, ts[0], rtol=0.0, atol=1e-12) for t in ts)
        if same:
            tu = None
            t_use = ts[0][::step]
        else:
            tu = np.unique(np.concatenate([t for t in ts if len(t)]))
            t_use = tu[::step]
        if len(t_use) == 0:
            raise ValueError("当前时间窗内没有样本")

        cols = [t_use, (t_use - d.t0) * 1e3]
        hdr = ["t_s", "t_rel_ms"]
        fmt = ["%.9g", "%.9g"]

        for s, m, t in zip(sel, masks, ts):
            if same:
                def take(y, _step=step):
                    return np.asarray(y, float)[::step]
            else:
                pos = np.searchsorted(tu, t)
                buf = np.full(len(tu), np.nan)

                def take(y, _pos=pos, _buf=buf, _step=step):
                    _buf.fill(np.nan)
                    _buf[_pos] = np.asarray(y, float)
                    return _buf[::step].copy()

            xyz = "x%+.3f_y%+.3f_z%+.3f" % s["xyz"]
            for q in qs:
                y = np.asarray(s["q"][q][m], float)
                if q == "p":
                    # 绝对静压 → 脉动压，量级从 1e5 降到 Pa 级
                    y = y - P_ATM
                    name = "p-101325"
                else:
                    name = q
                # 17 位有效数字保证 float64 无损往返，小量小数位不被截断
                vfmt = "%.17g"
                vals = take(y) if len(y) else np.full(len(t_use), np.nan)
                unit = (QTY_UNIT[q].replace("³", "^3").replace("²", "^2")
                        .replace("µ", "u").replace("μ", "u"))
                hdr.append("%s_%s_%s[%s]" % (name, s["label"], xyz, unit))
                cols.append(vals)
                fmt.append(vfmt)

                if not use_env:
                    continue
                hdr.append("SPL_%s_%s_%s[dB]" % (q, s["label"], xyz))
                fmt.append("%.2f")
                if len(y) == 0:
                    cols.append(np.full(len(t_use), np.nan))
                    continue
                yc = y - y.mean()
                k = max(3, int(round(win_ms * 1e-3 * s["fs"])))
                k = min(k, max(len(yc), 1))
                pad = np.pad(yc ** 2, (k // 2, k - k // 2 - 1), mode="edge")
                env = np.sqrt(np.convolve(pad, np.ones(k) / k, mode="valid"))
                env = 20.0 * np.log10(np.maximum(env, 1e-30) / pref)
                cols.append(take(env))

        mat = np.column_stack(cols)
        np.savetxt(p, mat, delimiter=",", header=",".join(hdr),
                   comments="", fmt=fmt, encoding="utf-8")

        note = "时域列未去均值，均以 17 位有效数字写出（float64 无损）。"
        if "p" in qs:
            note = ("时域列未去均值；p 列已减 101325 Pa；"
                    "所有时域列均以 17 位有效数字写出（float64 无损）。")
        if use_env:
            note += "\nSPL 列先去均值，再算 %.3g ms 窗滑动 RMS。" % win_ms
        msg = ("已保存 %s\n%d 行 × %d 列 · %d 测点 · 物理量 %s · 时间窗 %.3f–%.3f ms"
               " · 抽稀 1/%d%s\n%s"
               % (p, mat.shape[0], mat.shape[1], len(sel),
                  "/".join(qs), (lo - d.t0) * 1e3, (hi - d.t0) * 1e3, step,
                  "（附 SPL 包络 %.3g ms 窗）" % win_ms if use_env else "",
                  note))
        if not same:
            msg += "\n各测点时间戳不一致：按并集对齐，缺失处为 NaN（未插值）。"
        self._say(msg)
        return mat.shape

    def save_png(self):
        idx = self.nb.index(self.nb.select())
        fig, default = ((self.fig_t, "_gui_time.png"),
                        (self.fig_p, "_gui_psd.png"),
                        (self.fig_s, "_gui_spl.png"),
                        (self.fig_w, "_gui_wave.png"),
                        (self.fig_f, "_gui_poincare.png"))[idx]
        p = filedialog.asksaveasfilename(
            title="保存图片", defaultextension=".png", initialfile=default,
            initialdir=os.path.dirname(self.path_var.get()) or os.getcwd(),
            filetypes=[("PNG", "*.png"), ("PDF", "*.pdf"), ("SVG", "*.svg")])
        if not p:
            return
        fig.savefig(p, dpi=170, facecolor=SURF, bbox_inches="tight")
        self._say("已保存 %s" % p)

    def save_csv(self):
        idx = self.nb.index(self.nb.select())
        if idx == 0:                       # 时序页：按测点拆列导出
            self.export_time_csv()
            return
        if idx == 4:
            self.export_pf_csv()
            return
        if idx == 3:
            if not any(c[4] is not None for c in self._wave_raw):
                messagebox.showinfo("提示", "还没有小波数据，先画一次小波时频。")
                return
            p = filedialog.asksaveasfilename(
                title="保存小波时频数据", defaultextension=".csv", initialfile="_gui_wave.csv",
                initialdir=os.path.dirname(self.path_var.get()) or os.getcwd(),
                filetypes=[("CSV", "*.csv")])
            if p:
                self._write_wave_csv(p)
            return
        if idx == 2:
            if not self._spl_cache:
                messagebox.showinfo("提示", "还没有 SPL 数据，先画一次 SPL。")
                return
            p = filedialog.asksaveasfilename(
                title="保存倍频程 SPL", defaultextension=".csv", initialfile="_gui_spl.csv",
                initialdir=os.path.dirname(self.path_var.get()) or os.getcwd(),
                filetypes=[("CSV", "*.csv")])
            if p:
                self._write_spl_csv(p)
            return
        if not self._psd_cache:
            messagebox.showinfo("提示", "还没有 PSD 数据，先画一次 PSD。")
            return
        p = filedialog.asksaveasfilename(
            title="保存 PSD 数据", defaultextension=".csv", initialfile="_gui_psd.csv",
            initialdir=os.path.dirname(self.path_var.get()) or os.getcwd(),
            filetypes=[("CSV", "*.csv")])
        if p:
            self._write_csv(p)

    def _write_spl_csv(self, p):
        """窄带 SPL 表：f + 每个测点的每 bin 级别（dB）。"""
        cache = self._spl_cache
        same = all(len(c[1]) == len(cache[0][1]) and
                   np.array_equal(c[1], cache[0][1]) for c in cache)
        cols, hdr = [], []
        if same:
            cols.append(cache[0][1])
            hdr.append("f[Hz]")
        for lab, f, L in cache:
            if not same:
                cols.append(f)
                hdr.append("f[Hz]")
            cols.append(L)
            hdr.append("spl_%s" % lab)
        n = min(len(c) for c in cols)
        np.savetxt(p, np.column_stack([c[:n] for c in cols]), delimiter=",",
                   header=",".join(hdr), comments="", fmt="%.4f")
        self._say("已保存 %s（%d 行 × %d 列）" % (p, n, len(hdr)))
        return n

    def _write_wave_csv(self, p):
        """长表：t_ms, f_Hz, 每个测点一列电平（dB re pref）。"""
        cache = [c for c in self._wave_raw if c[4] is not None]
        if not cache:
            messagebox.showinfo("提示", "当前没有可用的小波数据。")
            return 0
        pref = self._pref()
        nf, nt = cache[0][4].shape
        stride = int(max(1, np.ceil(nf * nt / 1e6)))
        tt = cache[0][1][::stride]
        ff = cache[0][3]
        cols = [np.repeat(tt, nf), np.tile(ff, len(tt))]
        hdr = ["t_ms", "f_Hz"]
        for lab, tc, te, fq, rms in cache:
            L = 20.0 * np.log10(np.maximum(rms.astype(float), 1e-30) / pref)
            cols.append(L[:, ::stride].T.ravel())
            hdr.append("LdB_%s" % lab)
        n = min(len(c) for c in cols)
        fmt = ["%.6g", "%.6g"] + ["%.2f"] * len(cache)
        np.savetxt(p, np.column_stack([c[:n] for c in cols]), delimiter=",",
                   header=",".join(hdr), comments="", fmt=fmt)
        msg = "已保存 %s（%d 行 × %d 列" % (p, n, len(hdr))
        if stride > 1:
            msg += "，时间轴每 %d 点抽取" % stride
        self._say(msg + "）\nCSV 列始终为 dB re pref = %.6g %s（不随色标模式变化）"
                  % (pref, QTY_UNIT[self._qty()]))
        return n

    def _write_csv(self, p):
        pref = self._pref()
        fs_ = [c[1] for c in self._psd_cache]
        same = all(len(f) == len(fs_[0]) and np.array_equal(f, fs_[0]) for f in fs_)
        cols, hdr = [], []
        if same:                                   # 频率轴共用一列
            cols.append(fs_[0])
            hdr.append("f[Hz]")
        for lab, f, P in self._psd_cache:
            if not same:
                cols.append(f)
                hdr.append("f[Hz]")
            cols += [P, 10 * np.log10(np.maximum(P, 1e-300) / pref ** 2)]
            hdr += ["psd_%s" % lab, "db_%s" % lab]
        n = min(len(c) for c in cols)
        np.savetxt(p, np.column_stack([c[:n] for c in cols]), delimiter=",",
                   header=",".join(hdr), comments="", fmt="%.6e")
        self._say("已保存 %s（%d 行 × %d 列）" % (p, n, len(hdr)))
        return n


# ---------------------------------------------------------------- 入口
def main():
    argv = [a for a in sys.argv[1:]]
    selftest = "--selftest" in argv
    argv = [a for a in argv if a != "--selftest"]
    initial = argv[0] if argv else (
        "probe3d.csv" if os.path.isfile("probe3d.csv") else None)

    app = App(initial)

    if selftest:
        def shot():
            if app.data is None:
                app.path_var.set(initial)
                app.load()
            app.draw_time()
            app.draw_psd()
            app.fig_t.savefig("_gui_time.png", dpi=110, facecolor=SURF)
            app.fig_p.savefig("_gui_psd.png", dpi=110, facecolor=SURF)

            # 时序信号拆列导出：默认（当前物理量）与全量 + SPL 包络
            nts = app._write_time_csv("_gui_timeseries.csv")
            app.ts_allq_var.set(True)
            app.ts_env_var.set(True)
            app.ts_step_var.set("2")
            nts2 = app._write_time_csv("_gui_timeseries_allq.csv")
            app.ts_allq_var.set(False)
            app.ts_env_var.set(False)
            app.ts_step_var.set("1")
            print("时序导出：默认 %s；全量+包络 %s" % (nts, nts2))

            # 叠图 + 时间窗 + Welch 分段
            app.layout_var.set("叠图")
            app.t1_var.set("30")
            app.t2_var.set("50")
            app.nseg_var.set("4")
            app.demean_var.set("去趋势")
            app.redraw()
            app.fig_t.savefig("_gui_time_overlay.png", dpi=110, facecolor=SURF)
            app.fig_p.savefig("_gui_psd_welch.png", dpi=110, facecolor=SURF)

            # 手动坐标（PSD 页）
            app.nb.select(1)
            app.xmin_var.set("300")
            app.xmax_var.set("1200")
            app.ymin_var.set("0")
            app.ymax_var.set("85")
            app.apply_axes()
            app.fig_p.savefig("_gui_psd_axes.png", dpi=110, facecolor=SURF)
            print("当前视图范围读回：", end="")
            app.read_axes()
            print(app.xmin_var.get(), app.xmax_var.get(),
                  app.ymin_var.get(), app.ymax_var.get())

            n = app._write_csv("_gui_psd.csv")

            # SPL 页：窄带折线 / A 计权 / 叠图
            app.layout_var.set("分格")
            app.t1_var.set("0")
            app.t2_var.set("")
            app.nseg_var.set("1")
            app.demean_var.set("去均值")
            app.nb.select(2)
            app.draw_spl()
            app.fig_s.savefig("_gui_spl.png", dpi=110, facecolor=SURF)
            ns = app._write_spl_csv("_gui_spl.csv")
            app.aw_var.set(True)
            app.draw_spl()
            app.fig_s.savefig("_gui_spl_aw.png", dpi=110, facecolor=SURF)
            app.layout_var.set("叠图")
            app.draw_spl()
            app.fig_s.savefig("_gui_spl_overlay.png", dpi=110, facecolor=SURF)
            print("SPL 行数 = %d，每点总级 = %s"
                  % (ns, ", ".join("%s %.1f dB" % (c[0], 10 * np.log10(
                      max(float(np.sum(10 ** (c[2][1:] / 10.0))), 1e-30)))
                      for c in app._spl_cache)))

            # 小波时频页：
            app.nb.select(3)
            app.layout_var.set("分格")
            app.draw_wave()
            app.fig_w.savefig("_gui_wave.png", dpi=110, facecolor=SURF)
            nw = app._write_wave_csv("_gui_wave.csv")
            app.wdb_var.set("lin")
            app.draw_wave()
            app.fig_w.savefig("_gui_wave_lin.png", dpi=110, facecolor=SURF)
            app.wdb_var.set("nd")
            app.wridge_var.set(True)
            app.wlog_var.set(True)
            app.draw_wave()
            app.fig_w.savefig("_gui_wave_nd.png", dpi=110, facecolor=SURF)
            app.wdb_var.set("dB")
            app.wridge_var.set(False)
            app.wlog_var.set(False)
            app.draw_wave()
            app.fig_w.savefig("_gui_wave_linaxis.png", dpi=110, facecolor=SURF)

            class _Ev(object):
                pass
            ev = _Ev()
            ev.inaxes = app.ax_wave[0] if app.ax_wave else None
            ev.xdata, ev.ydata = 20.0, 1000.0
            app._on_wave_hover(ev)
            t_db = app._wave_hover[0][1].get_text() if app._wave_hover else None
            app.wdb_var.set("nd")
            app.draw_wave()
            ev.inaxes = app.ax_wave[0] if app.ax_wave else None
            app._on_wave_hover(ev)
            t_nd = app._wave_hover[0][1].get_text() if app._wave_hover else None
            app.wdb_var.set("dB")
            print("小波：%d 行 CSV；dB 读数 %r；无量纲读数 %r" % (nw, t_db, t_nd))

            # 时序 SPL 包络
            app.tspl_var.set(True)
            app.draw_time()
            app.fig_t.savefig("_gui_time_spl.png", dpi=110, facecolor=SURF)
            app.tspl_var.set(False)

            # 庞加莱 / Floquet（三变量）
            app.nb.select(4)
            app.draw_pf()
            app.fig_f.savefig("_gui_poincare.png", dpi=110,
                              facecolor=SURF, bbox_inches="tight")
            pf = app._pf_cache
            if isinstance(pf, dict) and pf.get("dual"):
                for f, r in zip(pf["freqs"], pf["results"]):
                    if isinstance(r, dict):
                        app._write_pf_files("_gui_poincare_test_f%.1f" % f, r)
                        mu = (float(np.max(np.abs(r["eig"])))
                              if len(r["eig"]) else np.nan)
                        print("双频 f=%.1f Hz：%d 周期，f=%.2f Hz，"
                              "|mu|max=%.4g，cond=%.2e，resid=%.3g"
                              % (f, r["n"], r["f"], mu, r["cond"],
                                 r["resid"]))
                    else:
                        print("双频 f=%.1f Hz 失败：%s" % (f, r))
            elif isinstance(pf, dict):
                app._write_pf_files("_gui_poincare_test", pf)
                mu = float(np.max(np.abs(pf["eig"]))) if len(pf["eig"]) else np.nan
                print("庞加莱/Floquet：%d 周期，f=%.2f Hz，|mu|max=%.4g，"
                      "cond=%.2e" % (pf["n"], pf["f"], mu, pf["cond"]))
            else:
                print("庞加莱/Floquet：无结果（%s）" % app.pf_hint_var.get())
            print("SELFTEST OK  probes=%d  fs=%.1f  csv_rows=%d  wave_rows=%d"
                  % (len(app.data.series), app.data.fs, n, nw))
            app.after(150, app.destroy)
        app.after(300, shot)

    app.mainloop()


if __name__ == "__main__":
    main()

