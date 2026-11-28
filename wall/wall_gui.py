# -*- coding: utf-8 -*-
"""
wall_gui.py —— PyFR 壁面压力分析 (PyFRWall)

配套 fullcase 里的 [soln-plugin-wallsource]：读取 wall-p.h5（壁面 Gauss 点上的
压力时间序列 + 静态几何），做

  · 活文件自动快照（清掉 SWMR 超级块标志，原文件不动）
  · 壁面分区：口部平板（y=0）/ 腔底（y=−120）/ 两片展向侧壁（z=0,60）/
    上下游端壁（x=0,80）—— y 是上下（深度），z 是展向
  · 时间平均、RMS、dB、6 个频带的 RMS、指定频率的复幅值/相位
  · 壁面分布云图（点选任意位置看时程）
  · 探针时程 / Welch PSD / 时频图
  · 瞬时压力动画（原始快照逐帧回放）+ GIF
  · 导出 PNG / CSV / VTU / Tecplot

用法
  python wall_gui.py [wall-p.h5]
  自检：python wall_gui.py --selftest [wall-p.h5]

依赖：numpy、scipy、h5py、matplotlib、tkinter（不需要 VTK / meshio）
"""
import csv
import glob
import io
import os
import struct
import sys
import time
import traceback
import warnings

import h5py
import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree

import matplotlib
matplotlib.use("TkAgg")
matplotlib.rcParams.update({
    "font.sans-serif": ["Microsoft YaHei", "SimHei", "SimSun", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "font.size": 9,
})
from matplotlib.colors import BoundaryNorm, LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk

import tkinter as tk
from tkinter import ttk, filedialog, messagebox

try:
    from PIL import Image
except Exception:                                   # GIF 导出需要 Pillow
    Image = None

# ---------------------------------------------------------------- 常量
SURF, INK1, INK2, MUTED, GRID, BASE = (
    "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7")
C4 = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#8f6bbd", "#d84a79"]

P_REF = 20e-6            # 空气参考声压 [Pa]
GS_NODE = 0.8611363115940526   # 4 点 Gauss-Legendre 最外圈节点
CAV = (0.0, 0.08, -0.12, 0.0, 0.0, 0.06)   # x0,x1,y0,y1,z0,z1

DEFAULT_BANDS = [(60, 150), (150, 280), (280, 400),
                 (400, 520), (520, 660), (660, 800)]
BAND_NAMES = ["m1", "m2", "m3", "m4", "m5", "m6"]

AXIS_NAME = {0: "x", 1: "y", 2: "z"}
AX = {"x": 0, "y": 1, "z": 2}

REGION_LABEL = {0: "其他", 1: "腔壁", 2: "前唇平台", 3: "后唇平台", 4: "口周围边条"}
PANEL_DEFS = [
    ("plate", "口部平板  y = 0   (x–z)", "x", "z", "y", 0.0),
    ("bottom", "腔底  y = −120 mm   (x–z)", "x", "z", "y", -0.12),
    ("span0", "展向侧壁  z = 0   (x–y)", "x", "y", "z", 0.0),
    ("span1", "展向侧壁  z = 60 mm   (x–y)", "x", "y", "z", 0.06),
    ("x0", "上游端壁  x = 0   (z–y)", "z", "y", "x", 0.0),
    ("x1", "下游端壁  x = 80 mm   (z–y)", "z", "y", "x", 0.08),
]


def app_dir():
    if getattr(sys, "frozen", False):
        return os.path.dirname(os.path.abspath(sys.executable))
    return os.path.dirname(os.path.abspath(__file__))


def _fnum(s, default=None):
    try:
        v = float(str(s).strip())
        return v if np.isfinite(v) else default
    except Exception:
        return default


def window_fn(name, n):
    """窗函数：Hann / Hamming / Blackman / 矩形（与 probe 一致）。"""
    if name == "矩形":
        return np.ones(n)
    if name == "Hamming":
        return np.hamming(n)
    if name == "Blackman":
        return np.blackman(n)
    return np.hanning(n)


def _seg_plan(n, nseg, overlap):
    """Welch 分段方案（与 probe 一致）：返回 (段长, 步进, 实际段数)。"""
    nseg = int(max(1, min(int(nseg), max(1, n // 16))))
    seglen = max(8, n // nseg)
    step = max(1, int(round(seglen * (1.0 - float(overlap) / 100.0))))
    cnt = 1 + max(0, (n - seglen) // step)
    return seglen, step, cnt


def psd_welch(x, fs, winname="Hann", nseg=1, overlap=50, demean="去均值",
              nfft=None, pad=None):
    """单边 PSD，Parseval 归一到密度 [unit²/Hz]：∫P df ≈ var(x)。

    与 probe_gui.py 的 psd_welch 完全同一套逻辑：
      · 按“分块数” nseg 分段（seglen = n // nseg），重叠换算成步进；
      · 校正：去均值 / 去趋势 / 不去；
      · 补零（nfft 或 pad=k → nfft = k*seglen）只插值不加信息；
      · P = 2|X|²/(fs·Σw²)，DC/Nyquist 减半，再对段平均。
    """
    x = np.asarray(x, float)
    n = len(x)
    if n < 16:
        raise ValueError("样本太少（%d 点）" % n)
    seglen, step, _ = _seg_plan(n, nseg, overlap)
    w = window_fn(winname, seglen)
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
            "enbw": fs * U / (seglen * float(w.mean()) ** 2),
            "overlap": 100.0 * (1 - step / seglen) if seglen else 0.0}
    return f, P, info


def short_time_psd(x, fs, nperseg=128, overlap=0.75, window="Hann",
                   demean="去均值"):
    """短时 PSD -> (f, t, S[nf, nt])；同样只依赖 numpy。"""
    n = len(x)
    nperseg = int(max(8, min(nperseg, n)))
    step = max(1, int(round(nperseg * (1.0 - overlap))))
    w = window_fn(window, nperseg)
    sc = 2.0 / (fs * float((w * w).sum()))
    idx = np.arange(nperseg)
    frames, times = [], []
    for s in range(0, n - nperseg + 1, step):
        seg = x[s:s + nperseg]
        if demean == "去均值":
            seg = seg - seg.mean()
        elif demean == "去趋势":
            seg = seg - np.polyval(np.polyfit(idx, seg, 1), idx)
        X = np.fft.rfft(seg * w)
        p = (X.real ** 2 + X.imag ** 2) * sc
        p[0] *= 0.5
        if nperseg % 2 == 0:
            p[-1] *= 0.5
        frames.append(p)
        times.append((s + 0.5 * nperseg) / fs)
    f = np.fft.rfftfreq(nperseg, 1.0 / fs)
    if not frames:
        return f, np.zeros(1), np.zeros((len(f), 1))
    return f, np.asarray(times), np.asarray(frames).T


def memory_gb():
    try:
        if os.name == "nt":
            import ctypes
            from ctypes import wintypes

            class MS(ctypes.Structure):
                _fields_ = [("dwLength", wintypes.DWORD),
                            ("dwMemoryLoad", wintypes.DWORD),
                            ("ullTotalPhys", ctypes.c_ulonglong),
                            ("ullAvailPhys", ctypes.c_ulonglong),
                            ("ullTotalPageFile", ctypes.c_ulonglong),
                            ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong),
                            ("ullAvailVirtual", ctypes.c_ulonglong),
                            ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
            m = MS()
            m.dwLength = ctypes.sizeof(MS)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)):
                return m.ullTotalPhys / 2**30, m.ullAvailPhys / 2**30
        else:
            pages = os.sysconf("SC_PHYS_PAGES")
            size = os.sysconf("SC_PAGE_SIZE")
            return pages * size / 2**30, pages * size / 2**30
    except Exception:
        pass
    return 0.0, 0.0


# ---------------------------------------------------------------- 活文件快照
M32 = 0xFFFFFFFF


def _rot(x, k):
    return ((x << k) | (x >> (32 - k))) & M32


def lookup3(d, iv=0):
    """Bob Jenkins lookup3 —— HDF5 元数据校验和。"""
    n0 = len(d)
    a = b = c = (0xDEADBEEF + n0 + iv) & M32
    k = n = n0
    k = 0
    while n > 12:
        a = (a + int.from_bytes(d[k:k+4], "little")) & M32
        b = (b + int.from_bytes(d[k+4:k+8], "little")) & M32
        c = (c + int.from_bytes(d[k+8:k+12], "little")) & M32
        a = (a - c) & M32; a ^= _rot(c, 4);  c = (c + b) & M32
        b = (b - a) & M32; b ^= _rot(a, 6);  a = (a + c) & M32
        c = (c - b) & M32; c ^= _rot(b, 8);  b = (b + a) & M32
        a = (a - c) & M32; a ^= _rot(c, 16); c = (c + b) & M32
        b = (b - a) & M32; b ^= _rot(a, 19); a = (a + c) & M32
        c = (c - b) & M32; c ^= _rot(b, 4);  b = (b + a) & M32
        n -= 12
        k += 12
    t = d[k:k + n]
    if n == 0:
        return c
    if n >= 12: c = (c + (t[11] << 24)) & M32
    if n >= 11: c = (c + (t[10] << 16)) & M32
    if n >= 10: c = (c + (t[9] << 8)) & M32
    if n >= 9:  c = (c + t[8]) & M32
    if n >= 8:  b = (b + (t[7] << 24)) & M32
    if n >= 7:  b = (b + (t[6] << 16)) & M32
    if n >= 6:  b = (b + (t[5] << 8)) & M32
    if n >= 5:  b = (b + t[4]) & M32
    if n >= 4:  a = (a + (t[3] << 24)) & M32
    if n >= 3:  a = (a + (t[2] << 16)) & M32
    if n >= 2:  a = (a + (t[1] << 8)) & M32
    if n >= 1:  a = (a + t[0]) & M32
    c ^= b; c = (c - _rot(b, 14)) & M32
    a ^= c; a = (a - _rot(c, 11)) & M32
    b ^= a; b = (b - _rot(a, 25)) & M32
    c ^= b; c = (c - _rot(b, 16)) & M32
    a ^= c; a = (a - _rot(c, 4)) & M32
    b ^= a; b = (b - _rot(a, 14)) & M32
    c ^= b; c = (c - _rot(b, 24)) & M32
    return c


def patch_superblock(path):
    """把一份拷贝的 SWMR/写标志清掉，并把 EOA 改成真实文件长度。"""
    n = os.path.getsize(path)
    with open(path, "r+b") as fh:
        sb = bytearray(fh.read(48))
        if sb[:8] != b"\x89HDF\r\n\x1a\n":
            raise ValueError("不是 HDF5 文件：%s" % path)
        if sb[8] == 3:                       # superblock v3 才有这个 48 B 头
            sb[11] = 0
            sb[28:36] = struct.pack("<Q", n)
            sb[44:48] = struct.pack("<I", lookup3(bytes(sb[:44]), 0))
            fh.seek(0)
            fh.write(bytes(sb))


def is_live(path):
    """PyFR 正在写的 wall-p.h5：只读打开会被 HDF5 拒绝。"""
    try:
        with h5py.File(path, "r"):
            return False
    except OSError as e:
        s = str(e)
        return ("already open for write" in s) or ("file is already open" in s)


def snapshot_file(src, dst, progress=None, chunk=64 << 20):
    n = os.path.getsize(src)
    done = 0
    with open(src, "rb") as fi, open(dst, "wb") as fo:
        while True:
            b = fi.read(chunk)
            if not b:
                break
            fo.write(b)
            done += len(b)
            if progress is not None:
                progress(done, n)
    patch_superblock(dst)
    return dst


# ---------------------------------------------------------------- 面板 / 栅格
class Panel:
    """一个平面上的墙壁面：按“面中心”分箱成 (ny,nx) 栅格图。

    每个面 16 个 Gauss 点先取平均（复数量取复平均），再放到面中心所在的
    栅格；这样分辨率正好是网格面，不会因为 Gauss 点重叠而糊掉，洞口也
    保持空白（NaN），不会被邻居填满。
    """

    def __init__(self, key, label, uax, vax, X, mask):
        self.key, self.label = key, label
        self.uax, self.vax = AX[uax], AX[vax]
        self.uax_name, self.vax_name = uax, vax
        self.mask = mask
        self.idx = np.flatnonzero(mask)
        self.u = X[self.idx, self.uax]
        self.v = X[self.idx, self.vax]
        self.nface = len(self.idx) // 16
        self.fx = X[self.idx].reshape(self.nface, 16, 3).mean(axis=1)
        u, v = self.fx[:, self.uax], self.fx[:, self.vax]
        du = float(u.max() - u.min()) or 1e-3
        dv = float(v.max() - v.min()) or 1e-3
        pad_u, pad_v = 0.02 * du, 0.02 * dv
        self.umin, self.umax = float(u.min()) - pad_u, float(u.max()) + pad_u
        self.vmin, self.vmax = float(v.min()) - pad_v, float(v.max()) + pad_v
        # 分辨率 ~ 每个面一格
        aspect = du / dv
        nx = int(round(np.sqrt(max(self.nface, 1) * aspect)))
        ny = max(1, int(round(self.nface / max(nx, 1))))
        self.nx = int(np.clip(nx, 40, 500))
        self.ny = int(np.clip(ny, 24, 500))
        self.ix = np.clip(((u - self.umin) / (self.umax - self.umin)
                           * (self.nx - 1)).round().astype(int), 0, self.nx - 1)
        self.iy = np.clip(((v - self.vmin) / (self.vmax - self.vmin)
                           * (self.ny - 1)).round().astype(int), 0, self.ny - 1)
        self.flat = self.iy * self.nx + self.ix
        self.count = np.bincount(
            self.flat, minlength=self.nx * self.ny).reshape(self.ny, self.nx)
        self.valid = self.count > 0
        if self.valid.any():
            dist, ind = distance_transform_edt(
                ~self.valid, return_distances=True, return_indices=True)
            self.fill = ind
            self.fill_ok = dist <= 1.5      # 只补单格小孔，不填真洞
        else:
            self.fill, self.fill_ok = None, None
        self.tree = cKDTree(np.column_stack([
            X[self.idx, self.uax], X[self.idx, self.vax]]))
        self.fu, self.fv = u, v
        self.ax = None

    def extent_mm(self):
        return (self.umin * 1e3, self.umax * 1e3,
                self.vmin * 1e3, self.vmax * 1e3)

    def binned(self, vals, cat=False):
        """vals: 本面板的逐点值（长度 = len(idx)）；返回 (ny,nx) 栅格。

        cat=True 用于离散量（区域号）：取每格第一个面的值，不做平均。
        """
        nb = self.nx * self.ny
        cnt = np.maximum(self.count, 1)
        fv = np.asarray(vals).reshape(self.nface, 16)
        if np.iscomplexobj(fv):
            fv = fv.mean(axis=1)
            re = np.bincount(self.flat, weights=fv.real,
                             minlength=nb).reshape(self.ny, self.nx)
            im = np.bincount(self.flat, weights=fv.imag,
                             minlength=nb).reshape(self.ny, self.nx)
            out = (re + 1j * im) / cnt
        elif cat:
            fv = fv.astype(np.float64).mean(axis=1)
            flat = np.full(nb, np.nan)
            cells, first = np.unique(self.flat, return_index=True)
            flat[cells] = fv[first]
            out = flat.reshape(self.ny, self.nx)
        else:
            fv = fv.astype(np.float64).mean(axis=1)
            s = np.bincount(self.flat, weights=fv,
                            minlength=nb).reshape(self.ny, self.nx)
            out = s / cnt
        if self.fill is not None:
            filled = out[self.fill[0], self.fill[1]]
            out = np.where(self.valid, out,
                           np.where(self.fill_ok, filled, np.nan))
        else:
            out = np.where(self.valid, out, np.nan)
        return out


def make_regions(X):
    x, y, z = X[:, 0], X[:, 1], X[:, 2]
    region = np.zeros(len(X), np.int32)
    cav = ((x >= 0) & (x <= 0.08) & (y >= -0.12) & (y <= 1e-6) &
           (z >= 0) & (z <= 0.06))
    region[cav] = 1
    plate = np.abs(y) < 1e-6
    region[plate & (x < 0)] = 2
    region[plate & (x > 0.08)] = 3
    region[plate & (x >= 0) & (x <= 0.08)] = 4
    return region


# ---------------------------------------------------------------- 数据
class WallData:
    def __init__(self, path, progress=None):
        self.src_path = os.path.abspath(path)
        self.path = self.src_path
        self.snapped = False
        if is_live(self.path):
            dst = os.path.splitext(self.path)[0] + "_snap.h5"
            snapshot_file(self.path, dst, progress)
            self.path = dst
            self.snapped = True
        self.f = h5py.File(self.path, "r")
        a = self.f.attrs
        self.p_ref = float(a.get("wallsource-p-ref", 0.0))
        self.surface = str(a.get("wallsource-surface", "?"))
        if "wall" not in self.f:
            raise ValueError("文件里没有 /wall 数据集：%s" % self.path)
        d = self.f["wall"]
        if d.ndim != 2:
            raise ValueError("/wall 是三维（fields=all）；本程序只处理纯压力场。")
        self.nt, self.npts = int(d.shape[0]), int(d.shape[1])
        self.t = np.asarray(self.f["wall_t"][:], float)
        self.X = np.asarray(self.f["wall_p"][:], float)
        self.dA = np.asarray(self.f["wall_dA"][:], float)
        self.nrm = np.asarray(self.f["wall_n"][:], float)
        self.region = make_regions(self.X)
        self.qidx = (np.asarray(self.f["wall_q"][:], np.int32)
                     if "wall_q" in self.f else -np.ones(self.npts, np.int32))
        self.dt = float(np.median(np.diff(self.t))) if self.nt > 1 else 1.0
        self.fs = 1.0 / self.dt
        self.nface = self.npts // 16
        self.stats_path = os.path.splitext(self.path)[0] + "_wallstats.npz"
        self.stats = None
        self.panels = []
        for key, lab, ua, va, pa, pv in PANEL_DEFS:
            mask = np.abs(self.X[:, AX[pa]] - pv) < 1e-9
            if mask.any():
                self.panels.append(Panel(key, lab, ua, va, self.X, mask))

    # ---- 基本读取
    def read_frame(self, k):
        return np.asarray(self.f["wall"][int(k), :], float)

    def read_series(self, i):
        return np.asarray(self.f["wall"][:, int(i)], float)

    def summary(self):
        return ("%s\n%d 个 Gauss 点（%d 面） × %d 时次   dt=%.4g s (fs=%.1f Hz)"
                "   跨度 %.2f ms\np_ref=%.4g Pa   表面 %s"
                % (os.path.basename(self.path), self.npts, self.nface,
                   self.nt, self.dt, self.fs, (self.t[-1] - self.t[0]) * 1e3,
                   self.p_ref, self.surface))

    # ---- 统计
    def compute_stats(self, f0=None, bands=None, progress=None):
        """时间平均 / RMS / 频带 RMS / f0 复幅值相位；结果按 f0、频带缓存。"""
        bands = list(bands or DEFAULT_BANDS)
        N, n = self.nt, self.npts
        w = np.hanning(N)
        wsum, wsum2 = float(w.sum()), float((w * w).sum())
        df = self.fs / N
        freqs = np.fft.rfftfreq(N, 1.0 / self.fs)
        bins = [(max(1, int(round(lo / df))), min(len(freqs) - 1,
                                                  int(round(hi / df))))
                for lo, hi in bands]
        nb = len(bands)

        if progress:
            progress(0.0, "读取时间平均…")
        total, avail = memory_gb()
        nbytes = N * n * 8
        budget = min(0.55 * total, 0.80 * avail) if total > 0 else nbytes
        use_ram = nbytes < budget * 2**30
        W = None
        if use_ram:
            W = np.asarray(self.f["wall"][:], float)
            mean = W.mean(axis=0)
        else:
            mean = np.zeros(n)
            step = 64
            for a in range(0, N, step):
                b = min(a + step, N)
                mean += self.f["wall"][a:b, :].sum(axis=0)
            mean /= N

        # f0：自动 = 谱峰（先用抽样点估）
        if f0 is None or f0 <= 0:
            idx = np.linspace(0, n - 1, min(3000, n)).astype(int)
            if W is not None:
                S = W[:, idx] - mean[idx]
            else:
                S = np.asarray(self.f["wall"][:, idx], float) - mean[idx]
            Xs = np.fft.rfft(S * w[:, None], axis=0)
            P = (Xs.real ** 2 + Xs.imag ** 2).sum(axis=1)
            m = freqs >= 50.0
            if m.any():
                f0 = float(freqs[m][np.argmax(P[m])])
            else:
                f0 = float(freqs[np.argmax(P)])
        expi = np.exp(-2j * np.pi * float(f0) * self.t)

        rms = np.zeros(n)
        band = np.zeros((nb, n))
        acc = np.zeros(n, complex)
        S_ens = np.zeros(len(freqs))

        chunk = 20000 if use_ram else 12000

        def _proc(Wc, i0, i1):
            i1 = min(i1, n)
            rms[i0:i1] = np.sqrt((Wc * Wc).mean(axis=0))
            X = np.fft.rfft(Wc * w[:, None], axis=0)
            S_ens[:] += (X.real ** 2 + X.imag ** 2).sum(axis=1)
            for bi, (k0, k1) in enumerate(bins):
                V = X[k0:k1 + 1]
                band[bi, i0:i1] = np.sqrt(
                    2.0 * (V.real ** 2 + V.imag ** 2).sum(axis=0)
                    / (N * wsum2))
            acc[i0:i1] = (Wc * w[:, None] * expi[:, None]).sum(axis=0)

        nch = (n + chunk - 1) // chunk
        for c, i0 in enumerate(range(0, n, chunk), 1):
            i1 = min(i0 + chunk, n)
            if W is not None:
                Wc = W[:, i0:i1] - mean[i0:i1]
            else:
                Wc = np.asarray(self.f["wall"][:, i0:i1], float) - mean[i0:i1]
            _proc(Wc, i0, i1)
            if progress:
                progress(c / nch, "统计 %d/%d 块" % (c, nch))

        amp = (2.0 * np.abs(acc) / wsum)
        phase = np.degrees(np.angle(acc))
        st = dict(mean=mean, rms=rms, band=band, amp=amp, phase=phase,
                  f0=float(f0), bands=np.asarray(bands, float),
                  freqs=freqs, S_ens=S_ens, fs=self.fs, dt=self.dt,
                  nt=N, npts=n)
        self.stats = st
        try:
            np.savez(self.stats_path, **st)
        except Exception:
            pass
        return st

    def compute_frequency(self, f0, progress=None):
        """只重算某个频率的复幅值/相位（复用已有的 mean）。"""
        st = self.stats
        if st is None:
            return self.compute_stats(f0=f0, progress=progress)
        N, n = self.nt, self.npts
        w = np.hanning(N)
        expi = np.exp(-2j * np.pi * float(f0) * self.t)
        acc = np.zeros(n, complex)
        chunk = 20000
        nch = (n + chunk - 1) // chunk
        for c, i0 in enumerate(range(0, n, chunk), 1):
            i1 = min(i0 + chunk, n)
            Wc = np.asarray(self.f["wall"][:, i0:i1], float) - st["mean"][i0:i1]
            acc[i0:i1] = (Wc * w[:, None] * expi[:, None]).sum(axis=0)
            if progress:
                progress(c / nch, "f0 重算 %d/%d 块" % (c, nch))
        st["amp"] = 2.0 * np.abs(acc) / w.sum()
        st["phase"] = np.degrees(np.angle(acc))
        st["f0"] = float(f0)
        try:
            np.savez(self.stats_path, **st)
        except Exception:
            pass
        return st

    def load_stats(self, f0=None, bands=None):
        """匹配缓存（文件 mtime / f0 / 频带一致）则返回，否则 None。"""
        if not os.path.exists(self.stats_path):
            return None
        try:
            z = np.load(self.stats_path)
            if int(z["nt"]) != self.nt or int(z["npts"]) != self.npts:
                return None
            if abs(float(z["dt"]) - self.dt) > 1e-12:
                return None
            if bands is not None and not np.allclose(z["bands"], bands):
                return None
            if f0 is not None and f0 > 0 and abs(float(z["f0"]) - f0) > 1e-9:
                return None
            st = {k: z[k] for k in z.files}
            st["f0"] = float(st["f0"])
            self.stats = st
            return st
        except Exception:
            return None

    def close(self):
        try:
            self.f.close()
        except Exception:
            pass


# ---------------------------------------------------------------- VTU
def _write_nums(fh, arr, fmt):
    a = np.asarray(arr).ravel()
    for a0 in range(0, len(a), 20000):
        fh.write(" ".join(np.char.mod(fmt, a[a0:a0 + 20000])))
        fh.write("\n")


def face_quads(X, dA):
    """每个面 16 点 -> 9 个四边形（Gauss 点外扩 1/0.8611 到面角）。"""
    nf = len(X) // 16
    G = X.reshape(nf, 16, 3)
    cen = G.mean(axis=1, keepdims=True)
    Xv = (cen + (G - cen) / GS_NODE).reshape(-1, 3)
    cells = []
    for i in range(3):
        for j in range(3):
            cells.append([i * 4 + j, i * 4 + j + 1,
                          (i + 1) * 4 + j + 1, (i + 1) * 4 + j])
    cells = np.asarray(cells)
    faces = (np.arange(nf)[:, None, None] * 16 +
             cells[None]).reshape(-1, 4)
    return Xv, faces


# ---------------------------------------------------------------- Tecplot
def _tec_text(s):
    """Tecplot ASCII 文字：单位符号转写，其余非 ASCII 字符删掉。"""
    s = (str(s).replace("²", "^2").replace("³", "^3")
         .replace("µ", "u").replace("μ", "u")
         .replace("−", "-").replace("σ", "sigma")
         .replace("±", "+-").replace("′", "'"))
    return s.encode("ascii", "ignore").decode("ascii")


TEC_WALL_UNITS = {
    "p_mean": "Pa", "p_rms": "Pa", "p_rms_dB": "dB",
    "amp_f0": "Pa", "phase_f0": "deg", "region": "-",
}
for _nm in BAND_NAMES:
    TEC_WALL_UNITS["%s_rms" % _nm] = "Pa"
    TEC_WALL_UNITS["%s_rms_dB" % _nm] = "dB"


def _tec_var(k):
    u = TEC_WALL_UNITS.get(k)
    return "%s [%s]" % (k, u) if u else k


def write_tecplot(path, xyz, quads, fields, title="", zone="wall"):
    """壁面四边面网格 → Tecplot ASCII（FEQUADRILATERAL）。

    只写有效点；含无效点的四边形会被剔除，因此文件里不会出现 NaN。
    返回 (点数, 四边形数, 标量数)。
    """
    xyz = np.asarray(xyz, float)
    quads = np.asarray(quads, np.int64)
    keys = list(fields)
    vals = [np.asarray(fields[k], float) for k in keys]
    for k, v in zip(keys, vals):
        if len(v) != len(xyz):
            raise ValueError("场 %s 长度 %d 与点数 %d 不一致"
                             % (k, len(v), len(xyz)))

    valid = np.isfinite(xyz).all(axis=1)
    for v in vals:
        valid &= np.isfinite(v)
    if not valid.all():
        idx = np.flatnonzero(valid)
        if len(idx) < 4:
            raise ValueError("有效壁面点太少，无法导出 Tecplot")
        remap = np.full(len(xyz), -1, np.int64)
        remap[idx] = np.arange(len(idx), dtype=np.int64)
        qok = valid[quads].all(axis=1)
        quads = remap[quads[qok]] + 1          # Tecplot 连接表 1 基
        if len(quads) == 0:
            raise ValueError("没有四角都有效的四边形")
        xyz = xyz[idx]
        vals = [v[idx] for v in vals]
    else:
        quads = quads + 1

    names = ["x [m]", "y [m]", "z [m]"] + [_tec_var(k) for k in keys]
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write('TITLE = "%s"\n' % _tec_text(title))
        fh.write("VARIABLES = " + " ".join('"%s"' % n for n in names) + "\n")
        fh.write('ZONE T="%s", N=%d, E=%d, DATAPACKING=POINT, '
                 'ZONETYPE=FEQUADRILATERAL\n'
                 % (_tec_text(zone), len(xyz), len(quads)))
        mat = np.column_stack([xyz[:, 0], xyz[:, 1], xyz[:, 2]] + vals)
        np.savetxt(fh, mat, fmt="%.9g", delimiter=" ")
        np.savetxt(fh, quads, fmt="%d", delimiter=" ")
    return len(xyz), len(quads), len(keys)


def write_vtu(path, xyz, quads, fields, title=""):
    n, m = len(xyz), len(quads)
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write('<?xml version="1.0"?>\n')
        fh.write('<VTKFile type="UnstructuredGrid" version="1.0" '
                 'byte_order="LittleEndian">\n<UnstructuredGrid>\n')
        fh.write('<Piece NumberOfPoints="%d" NumberOfCells="%d">\n' % (n, m))
        fh.write('<Points>\n<DataArray type="Float64" NumberOfComponents="3" '
                 'format="ascii">\n')
        _write_nums(fh, xyz, "%.7g")
        fh.write('</DataArray>\n</Points>\n<Cells>\n')
        conn = np.asarray(quads, np.int64).ravel()
        offs = np.arange(4, 4 * m + 1, 4, dtype=np.int64)
        types = np.full(m, 9, np.uint8)          # VTK_QUAD = 9
        for name, arr, fmt in (("connectivity", conn, "%d"),
                               ("offsets", offs, "%d"),
                               ("types", types, "%d")):
            typ = "UInt8" if name == "types" else "Int64"
            fh.write('<DataArray type="%s" Name="%s" format="ascii">\n'
                     % (typ, name))
            _write_nums(fh, arr, fmt)
            fh.write('</DataArray>\n')
        fh.write('</Cells>\n<PointData>\n')
        for k, arr in fields.items():
            fh.write('<DataArray type="Float32" Name="%s" format="ascii">\n'
                     % k)
            _write_nums(fh, np.asarray(arr, np.float32), "%.6g")
            fh.write('</DataArray>\n')
        fh.write('</PointData>\n</Piece>\n</UnstructuredGrid>\n</VTKFile>\n')
    return n, m


# ---------------------------------------------------------------- 可滚动容器
class ScrollFrame(ttk.Frame):
    def __init__(self, master, width=400, **kw):
        super().__init__(master, **kw)
        self.canvas = tk.Canvas(self, borderwidth=0, highlightthickness=0,
                                width=width, background=SURF)
        self.vsb = ttk.Scrollbar(self, orient="vertical",
                                 command=self.canvas.yview)
        self.canvas.configure(yscrollcommand=self.vsb.set)
        self.vsb.pack(side="right", fill="y")
        self.canvas.pack(side="left", fill="both", expand=True)
        self.inner = ttk.Frame(self.canvas)
        self._win = self.canvas.create_window((0, 0), window=self.inner,
                                              anchor="nw")
        self.inner.bind("<Configure>", self._on_inner)
        self.canvas.bind("<Configure>", self._on_canvas)
        self.canvas.bind_all("<MouseWheel>", self._wheel)

    def _on_inner(self, _e=None):
        self.canvas.configure(scrollregion=self.canvas.bbox("all"))

    def _on_canvas(self, e):
        self.canvas.itemconfigure(self._win, width=e.width)

    def _wheel(self, e):
        try:
            if self.winfo_containing(e.x_root, e.y_root) is None:
                return
            self.canvas.yview_scroll(int(-e.delta / 120), "units")
        except Exception:
            pass


# ---------------------------------------------------------------- 界面
class App(tk.Tk):
    def __init__(self, path=None):
        super().__init__()
        self.title("PyFR 壁面压力分析")
        self.geometry("1520x920+40+20")
        self.minsize(1200, 760)
        try:
            self.configure(background=SURF)
            ttk.Style(self).theme_use("vista")
        except Exception:
            pass

        self.data = None
        self.sel = -1
        self.stats = None
        self.anim = None
        self._anim_job = None
        self._anim_playing = False
        self._anim_index = 0
        self._busy = False
        self._panel_axes = {}
        self._var = "rms"

        left = ScrollFrame(self, width=400)
        left.pack(side="left", fill="y", padx=(6, 0), pady=6)
        right = ttk.Frame(self)
        right.pack(side="left", fill="both", expand=True, padx=6, pady=6)
        self._build_status(right)
        self._build_figure(right)
        self._build_controls(left.inner)

        self.protocol("WM_DELETE_WINDOW", self._on_close)
        self.path_var.set(path or "")
        if path:
            self.after(300, self.load)

    def _on_close(self):
        self._anim_pause()
        if self.data is not None:
            self.data.close()
        self.destroy()

    # ============================================================ 控件
    def _build_controls(self, par):
        f1 = ttk.LabelFrame(par, text=" 数据文件 ")
        f1.pack(fill="x", padx=4, pady=(4, 6))
        self.path_var = tk.StringVar()
        ttk.Entry(f1, textvariable=self.path_var, width=42).pack(
            fill="x", padx=6, pady=(6, 2))
        row = ttk.Frame(f1)
        row.pack(fill="x", padx=6, pady=(2, 4))
        ttk.Button(row, text="浏览…", width=8,
                   command=self.choose_file).pack(side="left")
        ttk.Button(row, text="读取", width=7,
                   command=self.load).pack(side="left", padx=4)
        ttk.Button(row, text="重新统计", width=10,
                   command=self.compute).pack(side="left")
        self.info_lbl = ttk.Label(f1, text="选择 wall-p.h5 后点“读取”",
                                  foreground=MUTED, wraplength=380,
                                  justify="left")
        self.info_lbl.pack(anchor="w", padx=6, pady=(0, 6))

        f2 = ttk.LabelFrame(par, text=" 统计 / 频率 ")
        f2.pack(fill="x", padx=4, pady=6)
        r = ttk.Frame(f2)
        r.pack(fill="x", padx=6, pady=(6, 2))
        ttk.Label(r, text="f0").pack(side="left")
        self.f0_var = tk.StringVar(value="0")
        ttk.Entry(r, textvariable=self.f0_var, width=9).pack(
            side="left", padx=(4, 2))
        ttk.Label(r, text="Hz（0 = 自动取谱峰）",
                  foreground=MUTED).pack(side="left")
        r2 = ttk.Frame(f2)
        r2.pack(fill="x", padx=6, pady=(2, 2))
        ttk.Label(r2, text="频带").pack(side="left")
        self.bands_var = tk.StringVar(value=",".join(
            "%g-%g" % b for b in DEFAULT_BANDS))
        ttk.Entry(r2, textvariable=self.bands_var, width=40,
                  font=("Consolas", 8)).pack(side="left", padx=4)
        ttk.Label(f2, text="格式：60-150,150-280,…（Hz）", foreground=MUTED,
                  font=("Consolas", 8)).pack(anchor="w", padx=6)
        ttk.Button(f2, text="计算统计（平均/RMS/频带/f0）", width=28,
                   command=self.compute).pack(padx=6, pady=6, anchor="w")
        self.stat_lbl = ttk.Label(f2, text="尚未计算", foreground=MUTED,
                                  wraplength=380, justify="left")
        self.stat_lbl.pack(anchor="w", padx=6, pady=(0, 6))

        f3 = ttk.LabelFrame(par, text=" 显示 ")
        f3.pack(fill="x", padx=4, pady=6)
        r = ttk.Frame(f3)
        r.pack(fill="x", padx=6, pady=(6, 2))
        ttk.Label(r, text="变量").pack(side="left")
        self.var_cb = ttk.Combobox(r, values=[], width=30, state="readonly")
        self.var_cb.pack(side="left", padx=4)
        self.var_cb.bind("<<ComboboxSelected>>", lambda e: self.show_map())
        r2 = ttk.Frame(f3)
        r2.pack(fill="x", padx=6, pady=(2, 2))
        ttk.Label(r2, text="色标").pack(side="left")
        self.cmin_var, self.cmax_var = tk.StringVar(), tk.StringVar()
        e = ttk.Entry(r2, textvariable=self.cmin_var, width=9)
        e.pack(side="left", padx=(4, 1))
        e.bind("<Return>", lambda ev: self.show_map())
        ttk.Label(r2, text="–").pack(side="left")
        e = ttk.Entry(r2, textvariable=self.cmax_var, width=9)
        e.pack(side="left", padx=(1, 3))
        e.bind("<Return>", lambda ev: self.show_map())
        ttk.Label(r2, text="留空自动", foreground=MUTED).pack(side="left")
        ttk.Button(f3, text="显示分布", width=10,
                   command=self.show_map).pack(padx=6, pady=(2, 6), anchor="w")

        f4 = ttk.LabelFrame(par, text=" 动画 ")
        f4.pack(fill="x", padx=4, pady=6)
        r = ttk.Frame(f4)
        r.pack(fill="x", padx=6, pady=(6, 2))
        ttk.Label(r, text="区域").pack(side="left")
        self._anim_label2key = {lab: k for k, lab, *_ in PANEL_DEFS}
        self.anim_region_var = tk.StringVar(value=PANEL_DEFS[0][1])
        cb = ttk.Combobox(r, textvariable=self.anim_region_var,
                          values=[lab for _, lab, *_ in PANEL_DEFS],
                          width=22, state="readonly")
        cb.pack(side="left", padx=4)
        cb.bind("<<ComboboxSelected>>", lambda e: self.show_anim())
        ttk.Label(r, text="帧率").pack(side="left", padx=(8, 0))
        self.anim_fps = tk.StringVar(value="10")
        ttk.Spinbox(r, from_=1, to=60, width=4,
                    textvariable=self.anim_fps).pack(side="left", padx=3)
        self.anim_loop = tk.BooleanVar(value=True)
        ttk.Checkbutton(r, text="循环", variable=self.anim_loop).pack(
            side="left", padx=(4, 0))
        r2 = ttk.Frame(f4)
        r2.pack(fill="x", padx=6, pady=(2, 2))
        self.anim_btn = ttk.Button(r2, text="播放", width=6,
                                   command=self.anim_toggle)
        self.anim_btn.pack(side="left")
        ttk.Button(r2, text="上一帧", width=7,
                   command=lambda: self.anim_step(-1)).pack(side="left", padx=3)
        ttk.Button(r2, text="下一帧", width=7,
                   command=lambda: self.anim_step(1)).pack(side="left")
        ttk.Label(r2, text="GIF 帧数").pack(side="left", padx=(8, 0))
        self.anim_nframes = tk.StringVar(value="60")
        ttk.Spinbox(r2, from_=2, to=1000, width=5,
                    textvariable=self.anim_nframes).pack(side="left", padx=3)
        r3 = ttk.Frame(f4)
        r3.pack(fill="x", padx=6, pady=(2, 2))
        ttk.Label(r3, text="色标").pack(side="left")
        self.anim_cmin, self.anim_cmax = tk.StringVar(), tk.StringVar()
        e = ttk.Entry(r3, textvariable=self.anim_cmin, width=8)
        e.pack(side="left", padx=(4, 1))
        e.bind("<Return>", lambda ev: self._draw_anim())
        ttk.Label(r3, text="–").pack(side="left")
        e = ttk.Entry(r3, textvariable=self.anim_cmax, width=8)
        e.pack(side="left", padx=(1, 3))
        e.bind("<Return>", lambda ev: self._draw_anim())
        ttk.Label(r3, text="留空自动", foreground=MUTED).pack(side="left")
        self.anim_scale_var = tk.DoubleVar(value=0)
        self.anim_scale = ttk.Scale(f4, from_=0, to=1,
                                    variable=self.anim_scale_var,
                                    command=self._anim_slider)
        self.anim_scale.pack(fill="x", padx=6, pady=(2, 2))
        ttk.Button(f4, text="导出 GIF", width=10,
                   command=self.save_gif).pack(padx=6, pady=(2, 6),
                                               anchor="w")

        f4b = ttk.LabelFrame(par, text=" 选点 ")
        f4b.pack(fill="x", padx=4, pady=6)
        self.sel_lbl = ttk.Label(f4b, text="在左侧云图上单击选点",
                                 foreground=MUTED, wraplength=380,
                                 justify="left")
        self.sel_lbl.pack(anchor="w", padx=6, pady=(6, 2))
        r = ttk.Frame(f4b)
        r.pack(fill="x", padx=6, pady=(0, 6))
        ttk.Button(r, text="清除", width=7,
                   command=self.clear_sel).pack(side="left")
        ttk.Button(r, text="点时程/频谱", width=12,
                   command=self.show_point).pack(side="left", padx=4)

        f4c = ttk.LabelFrame(par, text=" PSD / 时频设置 ")
        f4c.pack(fill="x", padx=4, pady=6)
        r = ttk.Frame(f4c)
        r.pack(fill="x", padx=6, pady=(6, 2))
        ttk.Label(r, text="窗").pack(side="left")
        self.spec_win = tk.StringVar(value="Hann")
        cb = ttk.Combobox(r, textvariable=self.spec_win,
                          values=["Hann", "Hamming", "Blackman", "矩形"],
                          width=9, state="readonly")
        cb.pack(side="left", padx=4)
        cb.bind("<<ComboboxSelected>>", lambda e: self.show_point())
        ttk.Label(r, text="校正").pack(side="left", padx=(6, 0))
        self.psd_correct = tk.StringVar(value="去均值")
        cb2 = ttk.Combobox(r, textvariable=self.psd_correct,
                           values=["去均值", "去趋势", "不去"], width=7,
                           state="readonly")
        cb2.pack(side="left", padx=3)
        cb2.bind("<<ComboboxSelected>>", lambda e: self.show_point())

        r = ttk.Frame(f4c)
        r.pack(fill="x", padx=6, pady=(2, 2))
        ttk.Label(r, text="PSD 分块").pack(side="left")
        self.psd_nseg = tk.StringVar(value="1")
        ttk.Spinbox(r, from_=1, to=200, width=5,
                    textvariable=self.psd_nseg,
                    command=self.show_point).pack(side="left", padx=3)
        ttk.Label(r, text="重叠").pack(side="left", padx=(6, 0))
        self.psd_ov = tk.StringVar(value="50")
        ttk.Spinbox(r, from_=0, to=95, increment=5, width=4,
                    textvariable=self.psd_ov,
                    command=self.show_point).pack(side="left", padx=3)
        ttk.Label(r, text="%  补零").pack(side="left")
        self.psd_pad = tk.StringVar(value="1")
        ttk.Spinbox(r, from_=1, to=16, width=3,
                    textvariable=self.psd_pad,
                    command=self.show_point).pack(side="left", padx=3)
        ttk.Label(r, text="×").pack(side="left")

        r = ttk.Frame(f4c)
        r.pack(fill="x", padx=6, pady=(2, 2))
        ttk.Label(r, text="PSD 上限").pack(side="left")
        self.psd_fmax = tk.StringVar(value="0")
        ttk.Entry(r, textvariable=self.psd_fmax, width=6).pack(
            side="left", padx=3)
        ttk.Label(r, text="Hz（0=fs/2）").pack(side="left")
        ttk.Label(r, text="纵轴").pack(side="left", padx=(6, 0))
        self.psd_unit = tk.StringVar(value="dB")
        for v in ("dB", "线性"):
            ttk.Radiobutton(r, text=v, value=v, variable=self.psd_unit,
                            command=self.show_point).pack(side="left")

        r = ttk.Frame(f4c)
        r.pack(fill="x", padx=6, pady=(2, 2))
        ttk.Label(r, text="参考").pack(side="left")
        self.psd_pref = tk.StringVar(value="2e-5")
        ttk.Entry(r, textvariable=self.psd_pref, width=7).pack(
            side="left", padx=3)
        ttk.Label(r, text="Pa  横轴").pack(side="left")
        self.psd_xlog = tk.StringVar(value="对数")
        for v in ("对数", "线性"):
            ttk.Radiobutton(r, text=v, value=v, variable=self.psd_xlog,
                            command=self.show_point).pack(side="left")

        r = ttk.Frame(f4c)
        r.pack(fill="x", padx=6, pady=(2, 2))
        ttk.Label(r, text="时频段长").pack(side="left")
        self.stft_nper = tk.StringVar(value="0")
        ttk.Spinbox(r, from_=0, to=8192, increment=8, width=6,
                    textvariable=self.stft_nper,
                    command=self.show_point).pack(side="left", padx=3)
        ttk.Label(r, text="点  重叠").pack(side="left")
        self.stft_ov = tk.StringVar(value="75")
        ttk.Spinbox(r, from_=0, to=95, increment=5, width=4,
                    textvariable=self.stft_ov,
                    command=self.show_point).pack(side="left", padx=3)
        ttk.Label(r, text="%").pack(side="left")
        r = ttk.Frame(f4c)
        r.pack(fill="x", padx=6, pady=(2, 2))
        ttk.Label(r, text="时频上限").pack(side="left")
        self.stft_fmax = tk.StringVar(value="0")
        ttk.Entry(r, textvariable=self.stft_fmax, width=7).pack(
            side="left", padx=3)
        ttk.Label(r, text="Hz  dB").pack(side="left")
        self.stft_dbmin, self.stft_dbmax = tk.StringVar(), tk.StringVar()
        e = ttk.Entry(r, textvariable=self.stft_dbmin, width=6)
        e.pack(side="left", padx=2)
        e.bind("<Return>", lambda ev: self.show_point())
        ttk.Label(r, text="–").pack(side="left")
        e = ttk.Entry(r, textvariable=self.stft_dbmax, width=6)
        e.pack(side="left", padx=2)
        e.bind("<Return>", lambda ev: self.show_point())
        r = ttk.Frame(f4c)
        r.pack(fill="x", padx=6, pady=(2, 6))
        ttk.Button(r, text="应用并重画", width=11,
                   command=self.show_point).pack(side="left")
        ttk.Button(r, text="恢复默认", width=9,
                   command=self._spec_defaults).pack(side="left", padx=4)
        ttk.Label(f4c, text="PSD 与 probe 一致：按“分块数”分段、段内校正、"
                            "补零只插值；时频段长 0=自动 min(128,N/4)",
                  foreground=MUTED, font=("Consolas", 8), wraplength=350,
                  justify="left").pack(anchor="w", padx=6, pady=(0, 6))

        f5 = ttk.LabelFrame(par, text=" 导出 ")
        f5.pack(fill="x", padx=4, pady=(6, 8))
        r = ttk.Frame(f5)
        r.pack(fill="x", padx=6, pady=(6, 2))
        ttk.Label(r, text="输出目录").pack(side="left")
        self.out_var = tk.StringVar()
        ttk.Entry(r, textvariable=self.out_var, width=25).pack(
            side="left", padx=4, fill="x", expand=True)
        ttk.Button(r, text="…", width=3,
                   command=self.choose_out).pack(side="left")
        r2 = ttk.Frame(f5)
        r2.pack(fill="x", padx=6, pady=(2, 2))
        ttk.Button(r2, text="当前图 PNG", width=11,
                   command=self.save_png).pack(side="left")
        ttk.Button(r2, text="壁面点表 CSV", width=12,
                   command=self.save_table).pack(side="left", padx=4)
        r3 = ttk.Frame(f5)
        r3.pack(fill="x", padx=6, pady=(2, 2))
        ttk.Button(r3, text="点时程 CSV", width=10,
                   command=self.save_series).pack(side="left")
        ttk.Button(r3, text="壁面 VTU", width=10,
                   command=self.save_vtu).pack(side="left", padx=4)
        r4 = ttk.Frame(f5)
        r4.pack(fill="x", padx=6, pady=(2, 2))
        ttk.Button(r4, text="壁面 Tecplot", width=12,
                   command=self.save_tecplot).pack(side="left")
        ttk.Button(r4, text="分截面 Tecplot", width=13,
                   command=self.save_tecplot_sections).pack(
            side="left", padx=(4, 0))
        ttk.Label(f5, text="VTU / Tecplot：面网格 + 全部统计量；"
                           "分截面一次写 6 个 .dat",
                  foreground=MUTED, font=("Consolas", 8)).pack(
            anchor="w", padx=6, pady=(0, 6))

    def _build_status(self, par):
        f = ttk.LabelFrame(par, text=" 信息 / 日志 ")
        f.pack(side="bottom", fill="x", pady=(6, 0))
        prow = ttk.Frame(f)
        prow.pack(fill="x", padx=6, pady=(6, 2))
        self.pbar = ttk.Progressbar(prow, mode="determinate")
        self.pbar.pack(side="left", fill="x", expand=True)
        self.plbl = ttk.Label(prow, text="就绪", foreground=MUTED,
                              width=40, anchor="w")
        self.plbl.pack(side="left", padx=(8, 0))
        wrap = ttk.Frame(f)
        wrap.pack(fill="x", padx=6, pady=(2, 6))
        self.log = tk.Text(wrap, height=6, width=40, wrap="none",
                           relief="flat", background=SURF, foreground=INK2,
                           font=("Consolas", 9))
        ys = ttk.Scrollbar(wrap, orient="vertical", command=self.log.yview)
        self.log.configure(yscrollcommand=ys.set)
        ys.pack(side="right", fill="y")
        self.log.pack(side="left", fill="both", expand=True)
        self.log.configure(state="disabled")
        self._say("选择 wall-p.h5（活文件会自动快照），点“读取”。")

    def _build_figure(self, par):
        self.nb = ttk.Notebook(par)
        self.nb.pack(fill="both", expand=True)
        self.fig_m, self.can_m = self._add_tab("  壁面分布  ",
                                               "读取并计算统计后显示")
        self.fig_p, self.can_p = self._add_tab("  点时程 / 频谱  ",
                                               "在壁面分布图上单击选点")
        self.fig_a, self.can_a = self._add_tab("  瞬时动画  ",
                                               "读取数据后播放壁压快照")

    def _add_tab(self, title, placeholder):
        fig = Figure(figsize=(8.8, 6.8), dpi=100, facecolor=SURF)
        frame = ttk.Frame(self.nb)
        canvas = FigureCanvasTkAgg(fig, master=frame)
        tb = NavigationToolbar2Tk(canvas, frame, pack_toolbar=False)
        tb.update()
        tb.pack(side="bottom", fill="x")
        canvas.get_tk_widget().pack(fill="both", expand=True)
        self.nb.add(frame, text=title)
        fig.text(0.5, 0.5, placeholder, ha="center", va="center",
                 color=MUTED, fontsize=12)
        canvas.draw_idle()
        canvas.mpl_connect("button_press_event", self._on_click)
        return fig, canvas

    # ============================================================ 日志 / 状态
    def _say(self, txt, clear=True):
        self.log.configure(state="normal")
        if clear:
            self.log.delete("1.0", "end")
        self.log.insert("end", txt + "\n")
        self.log.see("end")
        self.log.configure(state="disabled")
        self.update_idletasks()

    def _busy_on(self, msg):
        self._busy = True
        self.config(cursor="watch")
        try:
            self.plbl.configure(text=msg[:48])
        except Exception:
            pass
        self._say(msg)

    def _busy_off(self):
        self._busy = False
        self.config(cursor="")
        try:
            self.plbl.configure(text="就绪")
        except Exception:
            pass

    def _prog(self, frac, msg=None):
        try:
            self.pbar.configure(maximum=1000, value=int(1000 * frac))
            if msg:
                self.plbl.configure(text=msg[:48])
        except Exception:
            pass
        try:
            self.update()
        except Exception:
            pass

    # ============================================================ 文件
    def choose_file(self):
        init = os.path.dirname(self.path_var.get().strip()) or app_dir()
        p = filedialog.askopenfilename(
            title="选择 wall-p.h5", initialdir=init,
            filetypes=[("HDF5", "*.h5 *.hdf5"), ("全部", "*.*")])
        if p:
            self.path_var.set(p)
            self.load()

    def choose_out(self):
        p = filedialog.askdirectory(title="选择输出目录",
                                    initialdir=self.out_var.get().strip()
                                    or app_dir())
        if p:
            self.out_var.set(p)

    def _default_out(self):
        p = self.path_var.get().strip()
        d = os.path.dirname(p) if p else app_dir()
        return os.path.join(d, "wall_out")

    def load(self):
        if self._busy:
            return
        p = self.path_var.get().strip().strip('"')
        if not p or not os.path.isfile(p):
            messagebox.showwarning("提示", "文件不存在：\n%s" % p)
            return
        self._busy_on("读取 %s …" % os.path.basename(p))
        try:
            if self.data is not None:
                self.data.close()
            t0 = time.time()
            self.data = WallData(p, progress=lambda a, b: self._prog(
                a / max(b, 1), "快照拷贝 %.0f%%" % (100.0 * a / max(b, 1))))
            self._say(self.data.summary(), clear=False)
            if self.data.snapped:
                self._say("检测到 PyFR 正在写该文件，已拷贝快照并修补 SWMR "
                          "超级块：\n  %s" % self.data.path, clear=False)
            self.info_lbl.configure(text=self.data.summary())
            if not self.out_var.get().strip():
                self.out_var.set(self._default_out())
            self._say("读取用时 %.2f s" % (time.time() - t0), clear=False)
            self._busy_off()
            self.compute()
        except Exception:
            self._busy_off()
            tb = traceback.format_exc(limit=4)
            self._say("读取失败：\n" + tb)
            messagebox.showerror("读取失败", tb)

    # ============================================================ 统计
    def _bands(self):
        out = []
        for part in str(self.bands_var.get()).replace("，", ",").split(","):
            part = part.strip()
            if not part:
                continue
            try:
                lo, hi = part.replace("–", "-").split("-")
                lo, hi = float(lo), float(hi)
                if hi > lo > 0:
                    out.append((lo, hi))
            except Exception:
                pass
        return out or list(DEFAULT_BANDS)

    def compute(self):
        if self._busy or self.data is None:
            return
        f0 = _fnum(self.f0_var.get(), 0.0) or 0.0
        bands = self._bands()
        self._busy_on("计算壁面统计…")
        try:
            st = self.data.load_stats(f0=None if f0 <= 0 else f0,
                                      bands=bands)
            if st is None:
                t0 = time.time()
                old = self.data.stats
                if (old is not None and f0 > 0 and
                        np.allclose(old["bands"], np.asarray(bands, float))):
                    # 只换了 f0：复用 mean / 频带，只重算复幅值
                    st = self.data.compute_frequency(f0, progress=self._prog)
                    self._say("重算 f0 = %.2f Hz，用时 %.1f s"
                              % (f0, time.time() - t0), clear=False)
                else:
                    st = self.data.compute_stats(
                        f0=f0 if f0 > 0 else None, bands=bands,
                        progress=self._prog)
                    self._say("统计完成，用时 %.1f s" % (time.time() - t0),
                              clear=False)
            else:
                self._say("读缓存统计：%s" % self.data.stats_path,
                          clear=False)
            self.stats = st
            self.f0_var.set("%.2f" % st["f0"])
            self._update_vars()
            self.stat_lbl.configure(
                text="f0 = %.2f Hz   N=%d   fs=%.0f Hz   频带 %s"
                     % (st["f0"], st["nt"], st["fs"],
                        " / ".join("%g–%g" % (lo, hi) for lo, hi in bands)))
            self._say("f0 = %.2f Hz；RMS 中位 %.3f Pa，最大 %.2f Pa"
                      % (st["f0"], np.median(st["rms"]), st["rms"].max()),
                      clear=False)
            self._busy_off()
            self.show_map()
            self.show_anim()
            self.after(150, self._auto_sel)
        except Exception:
            self._busy_off()
            tb = traceback.format_exc(limit=4)
            self._say("统计失败：\n" + tb)
            messagebox.showerror("统计失败", tb)

    def _auto_sel(self):
        """默认选 RMS 最大的点。"""
        if self.data is None or self.stats is None:
            return
        if self.sel < 0:
            self.select_point(int(np.argmax(self.stats["rms"])))

    # ============================================================ 变量
    def _update_vars(self):
        st = self.stats
        if st is None:
            return
        vals = [("rms", "p_rms  [Pa]"),
                ("rms_db", "p_rms  [dB re 20 µPa]"),
                ("mean", "p_mean  [Pa]")]
        for i, (lo, hi) in enumerate(st["bands"]):
            vals.append(("m%d" % (i + 1),
                         "%s  %g–%g Hz  [Pa]" % (BAND_NAMES[i], lo, hi)))
            vals.append(("m%d_db" % (i + 1),
                         "%s  %g–%g Hz  [dB re 20 µPa]"
                         % (BAND_NAMES[i], lo, hi)))
        vals += [("amp", "复幅值 @ %.1f Hz  [Pa]" % st["f0"]),
                 ("phase", "相位 @ %.1f Hz  [°]" % st["f0"]),
                 ("region", "区域")]
        self._var_labels = dict(vals)
        self._var_keys = [k for k, _ in vals]
        self.var_cb.configure(values=[lab for _, lab in vals])
        self.var_cb.set(dict(vals).get(self._var, vals[0][1]))
        self.var_cb.bind("<<ComboboxSelected>>", self._var_changed)

    def _var_changed(self, _e=None):
        lab = self.var_cb.get()
        for k, v in self._var_labels.items():
            if v == lab:
                self._var = k
                break
        self.show_map()

    def _values(self):
        st = self.stats
        v = self._var
        if v == "rms":
            return st["rms"], "p_rms  [Pa]", "viridis", None
        if v == "rms_db":
            db = 20 * np.log10(np.maximum(st["rms"], 1e-12) / P_REF)
            return db, "p_rms  [dB re 20 µPa]", "viridis", None
        if v == "mean":
            return st["mean"] + self.data.p_ref, "p_mean  [Pa]", "viridis", None
        if v.startswith("m") and v.endswith("_db"):
            i = int(v[1:-3]) - 1
            db = 20 * np.log10(np.maximum(st["band"][i], 1e-12) / P_REF)
            lo, hi = st["bands"][i]
            return (db, "%s  %g–%g Hz  [dB re 20 µPa]"
                    % (BAND_NAMES[i], lo, hi), "viridis", None)
        if v.startswith("m") and v[1:].isdigit():
            i = int(v[1:]) - 1
            return st["band"][i], "%s RMS  [Pa]" % BAND_NAMES[i], "viridis", (0, None)
        if v == "amp":
            return st["amp"], "复幅值 @ %.1f Hz  [Pa]" % st["f0"], \
                "viridis", (0, None)
        if v == "phase":
            z = st["amp"] * np.exp(1j * np.radians(st["phase"]))
            return z, "相位 @ %.1f Hz  [°]" % st["f0"], "twilight", \
                (-180, 180)
        if v == "region":
            return self.data.region.astype(float), "区域", "region", (0.5, 4.5)
        return st["rms"], "p_rms  [Pa]", "viridis", None

    def _cmap(self, name):
        if name == "region":
            cmap = matplotlib.colors.ListedColormap(
                ["#d9d8d2", "#2a78d6", "#eb6834", "#1baf7a", "#eda100"])
            return cmap
        return matplotlib.colormaps.get_cmap(name)

    # ============================================================ 壁面分布
    def show_map(self):
        if self.stats is None:
            return
        vals, label, cmap_name, fixed = self._values()
        vmin = _fnum(self.cmin_var.get(), None)
        vmax = _fnum(self.cmax_var.get(), None)
        if fixed is not None:
            if vmin is None:
                vmin = fixed[0]
            if vmax is None and fixed[1] is not None:
                vmax = fixed[1]
        if vmin is None or vmax is None or vmax <= vmin:
            finite = vals[np.isfinite(vals)]
            if np.iscomplexobj(finite):
                finite = np.abs(finite)
            if finite.size == 0:
                finite = np.array([0.0, 1.0])
            if fixed is not None and fixed[0] == 0:
                vmin, vmax = 0.0, float(np.percentile(finite, 99))
            else:
                vmin = float(np.percentile(finite, 1))
                vmax = float(np.percentile(finite, 99))
        if vmax <= vmin:
            vmax = vmin + 1.0
        cmap = self._cmap(cmap_name)
        fig, canvas = self.fig_m, self.can_m
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fig.clear()
        self._panel_axes = {}

        pos = {"plate":  [0.05, 0.63, 0.80, 0.33],
               "span0":  [0.05, 0.36, 0.24, 0.20],
               "span1":  [0.32, 0.36, 0.24, 0.20],
               "bottom": [0.59, 0.36, 0.24, 0.20],
               "x0":     [0.05, 0.07, 0.24, 0.20],
               "x1":     [0.32, 0.07, 0.24, 0.20]}
        norm = None
        if self._var == "region":
            norm = BoundaryNorm([0.5, 1.5, 2.5, 3.5, 4.5], cmap.N)
        im = None
        for p in self.data.panels:
            ax = fig.add_axes(pos.get(p.key, [0.6, 0.05, 0.24, 0.22]))
            self._panel_axes[p.key] = ax
            p.ax = ax
            z = p.binned(vals[p.idx], cat=(self._var == "region"))
            if np.iscomplexobj(z):
                if self._var == "phase":
                    # 单频幅值 / 总 RMS 太小的格子相位是噪声，屏蔽掉
                    rr = p.binned(self.stats["rms"][p.idx])
                    z = np.where(np.abs(z) >= 0.25 * rr,
                                 np.angle(z, deg=True), np.nan)
                else:
                    z = np.angle(z, deg=True)
            m = np.ma.masked_invalid(z)
            im = ax.imshow(m, origin="lower", extent=p.extent_mm(),
                           cmap=cmap, vmin=None if norm else vmin,
                           vmax=None if norm else vmax, norm=norm,
                           aspect="equal",
                           interpolation="nearest" if self._var == "region"
                           else "bilinear")
            ax.set_title(p.label, fontsize=8, color=INK1, pad=2)
            ax.set_xlabel("%s [mm]" % p.uax_name, fontsize=7, color=INK2)
            ax.set_ylabel("%s [mm]" % p.vax_name, fontsize=7, color=INK2)
            ax.tick_params(colors=MUTED, labelsize=6.5, length=2)
            for s in ax.spines.values():
                s.set_color(BASE)
            ax.set_facecolor(SURF)
        if im is not None:
            cax = fig.add_axes([0.885, 0.10, 0.014, 0.80])
            cb = fig.colorbar(im, cax=cax)
            cb.set_label(label, color=INK2, fontsize=8.5)
            cb.ax.tick_params(colors=MUTED, labelsize=7, length=2)
            cb.outline.set_visible(False)
        fig.suptitle("%s   %s   N=%d   f0=%.1f Hz"
                     % (os.path.basename(self.data.path), label,
                        self.stats["nt"], self.stats["f0"]),
                     color=INK1, fontsize=10, x=0.01, ha="left")
        self._draw_sel_markers()
        canvas.draw_idle()

    def _draw_sel_markers(self):
        if self.sel < 0 or self.data is None:
            return
        for p in self.data.panels:
            if p.ax is None or not p.mask[self.sel]:
                continue
            k = int(np.searchsorted(p.idx, self.sel))
            if k >= len(p.idx) or p.idx[k] != self.sel:
                continue
            p.ax.plot(p.u[k] * 1e3, p.v[k] * 1e3, "o", ms=6, mfc="none",
                      mec=C4[1], mew=1.4, zorder=5)

    # ============================================================ 选点
    def _on_click(self, event):
        if self.data is None or event.inaxes is None or event.xdata is None:
            return
        for p in self.data.panels:
            if p.ax is not event.inaxes:
                continue
            d, i = p.tree.query([event.xdata * 1e-3, event.ydata * 1e-3])
            u, v = p.u[i], p.v[i]
            px = p.ax.transData.transform((u * 1e3, v * 1e3))
            if np.hypot(px[0] - event.x, px[1] - event.y) > 12:
                return
            self.select_point(int(p.idx[i]))
            return

    def select_point(self, i):
        self.sel = int(i)
        X = self.data.X[i]
        st = self.stats
        txt = ("点 #%d   (%.2f, %.2f, %.2f) mm   面 %d   q=%d\n"
               "区域 %s   dA=%.3e m²\n"
               "p_mean=%.3f Pa   p_rms=%.3f Pa   复幅值@%.1f=%.3f Pa"
               % (i, X[0] * 1e3, X[1] * 1e3, X[2] * 1e3, i // 16,
                  int(self.data.qidx[i]),
                  REGION_LABEL.get(int(self.data.region[i]), "?"),
                  self.data.dA[i],
                  st["mean"][i] + self.data.p_ref, st["rms"][i],
                  st["f0"], st["amp"][i]))
        self.sel_lbl.configure(text=txt)
        self.show_point()
        self.show_map()

    def clear_sel(self):
        self.sel = -1
        self.sel_lbl.configure(text="在左侧云图上单击选点")
        self.show_map()

    # ============================================================ 点时程
    def show_point(self):
        if self.sel < 0 or self.stats is None:
            return
        i = self.sel
        st = self.stats
        p = self.data.read_series(i) + self.data.p_ref
        pm = st["mean"][i] + self.data.p_ref
        fl = p - pm
        t = self.data.t
        fs = self.data.fs
        fig, canvas = self.fig_p, self.can_p
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fig.clear()
        ax = fig.add_axes([0.075, 0.72, 0.86, 0.22])
        ax.plot(t * 1e3, fl, color=C4[0], lw=1.0)
        ax.set_xlabel("t [ms]", color=INK2, fontsize=7.5)
        ax.set_ylabel("p′ [Pa]", color=INK2, fontsize=7.5)
        ax.set_title("点 #%d   区域 %s   p_mean=%.2f Pa   p_rms=%.2f Pa"
                     % (i, REGION_LABEL.get(int(self.data.region[i]), "?"),
                        pm, st["rms"][i]), color=INK1, fontsize=9,
                     loc="left")
        self._style(ax)

        ax2 = fig.add_axes([0.075, 0.40, 0.86, 0.24])
        N = len(t)
        win = self.spec_win.get() if hasattr(self, "spec_win") else "Hann"
        demean = self.psd_correct.get() if hasattr(self, "psd_correct") \
            else "去均值"
        nseg = int(_fnum(self.psd_nseg.get(), 1) or 1) \
            if hasattr(self, "psd_nseg") else 1
        ov = float(np.clip(_fnum(self.psd_ov.get(), 50), 0, 95)) \
            if hasattr(self, "psd_ov") else 50.0
        pad = int(np.clip(_fnum(self.psd_pad.get(), 1), 1, 64)) \
            if hasattr(self, "psd_pad") else 1
        pref = _fnum(self.psd_pref.get(), P_REF) if hasattr(self, "psd_pref") \
            else P_REF
        if not pref or pref <= 0:
            pref = P_REF
        dbmode = (self.psd_unit.get() == "dB") \
            if hasattr(self, "psd_unit") else True
        # 与 probe 完全一致：输入原始时序，段内再做校正
        f, P, info = psd_welch(p, fs, win, nseg, ov, demean,
                               pad=pad if pad > 1 else None)
        y = 10 * np.log10(np.maximum(P, 1e-300) / pref ** 2) if dbmode else P
        ax2.plot(f[1:], y[1:], color=C4[1], lw=1.1)
        ax2.axvline(st["f0"], color=MUTED, lw=0.8, ls=":")
        logx = (self.psd_xlog.get() == "对数") \
            if hasattr(self, "psd_xlog") else False
        if logx:
            ax2.set_xscale("log")
        if not dbmode:
            ax2.set_yscale("log")
        fmax = _fnum(self.psd_fmax.get(), 0) if hasattr(self, "psd_fmax") \
            else 0
        if not fmax or fmax <= 0:
            fmax = fs / 2
        ax2.set_xlim(20.0 if logx else 0.0, min(fmax, fs / 2))
        ax2.set_xlabel("f [Hz]", color=INK2, fontsize=7.5)
        pref_lbl = ("20 µPa" if abs(pref - P_REF) < 1e-15
                    else "%.3g Pa" % pref)
        ax2.set_ylabel(("dB re %s" % pref_lbl) if dbmode
                       else "PSD  [Pa²/Hz]", color=INK2, fontsize=7.5)
        rms_td = float(np.sqrt(np.mean((p - p.mean()) ** 2)))
        rms_psd = float(np.sqrt(np.trapezoid(P, f)))
        ax2.set_title("Welch PSD  N=%d  %s窗  分块=%d  重叠=%.0f%%  "
                      "df=%.2f Hz  时域 rms=%.4g  谱积分=%.4g  f0=%.1f Hz"
                      % (N, win, info["nseg"], info["overlap"], info["df"],
                         rms_td, rms_psd, st["f0"]),
                      color=INK1, fontsize=8.5, loc="left")
        self._style(ax2)
        ax2.grid(True, which="both", color=GRID, lw=0.5, alpha=0.7)

        ax3 = fig.add_axes([0.075, 0.06, 0.80, 0.24])
        npg = int(_fnum(self.stft_nper.get(), 0) or 0) \
            if hasattr(self, "stft_nper") else 0
        if npg <= 0:
            npg = int(min(128, max(16, N // 4)))
        npg = int(np.clip(npg, 8, N))
        ovg = float(np.clip(_fnum(self.stft_ov.get(), 75), 0, 95)) \
            / 100.0 if hasattr(self, "stft_ov") else 0.75
        ff, tt, S = short_time_psd(fl, fs, nperseg=npg, overlap=ovg,
                                   window=win, demean=demean)
        Sd = 10 * np.log10(np.maximum(S, 1e-30) / P_REF**2)
        fmax2 = _fnum(self.stft_fmax.get(), 0) if hasattr(self, "stft_fmax") \
            else 0
        if not fmax2 or fmax2 <= 0:
            fmax2 = fs / 2
        m = ff <= min(fmax2, fs / 2)
        if not m.any():
            m = np.ones_like(ff, bool)
        vmin = _fnum(self.stft_dbmin.get(), None) \
            if hasattr(self, "stft_dbmin") else None
        vmax = _fnum(self.stft_dbmax.get(), None) \
            if hasattr(self, "stft_dbmax") else None
        if vmin is None or vmax is None or vmax <= vmin:
            vmin = float(np.percentile(Sd[m], 5))
            vmax = float(np.percentile(Sd[m], 99.5))
        pc = ax3.pcolormesh(tt * 1e3, ff[m], Sd[m], shading="auto",
                            cmap="magma", vmin=vmin, vmax=vmax)
        ax3.set_ylim(0, min(fmax2, fs / 2))
        ax3.set_xlabel("t [ms]", color=INK2, fontsize=7.5)
        ax3.set_ylabel("f [Hz]", color=INK2, fontsize=7.5)
        ax3.set_title("时频图（%s，nperseg=%d，重叠 %.0f%%，%d 帧）"
                      % (win, npg, 100 * ovg, S.shape[1] if S.ndim == 2
                         else 0), color=INK1, fontsize=9, loc="left")
        cax = fig.add_axes([0.89, 0.06, 0.012, 0.24])
        cb = fig.colorbar(pc, cax=cax)
        cb.set_label("dB", color=INK2, fontsize=7.5)
        cb.ax.tick_params(colors=MUTED, labelsize=6.5, length=2)
        cb.outline.set_visible(False)
        self._style(ax3)
        canvas.draw_idle()

    def _spec_defaults(self):
        self.spec_win.set("Hann")
        self.psd_correct.set("去均值")
        self.psd_nseg.set("1")
        self.psd_ov.set("50")
        self.psd_pad.set("1")
        self.psd_fmax.set("0")
        self.psd_unit.set("dB")
        self.psd_pref.set("2e-5")
        self.psd_xlog.set("对数")
        self.stft_nper.set("0")
        self.stft_ov.set("75")
        self.stft_fmax.set("0")
        self.stft_dbmin.set("")
        self.stft_dbmax.set("")
        self.show_point()

    @staticmethod
    def _style(ax):
        ax.set_facecolor(SURF)
        ax.tick_params(colors=MUTED, labelsize=7, length=2)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(BASE)

    # ============================================================ 动画
    def show_anim(self):
        if self.data is None or self.stats is None:
            return
        self._draw_anim()

    def _anim_panel(self):
        lab = self.anim_region_var.get() if hasattr(self, "anim_region_var") \
            else ""
        key = getattr(self, "_anim_label2key", {}).get(lab, "plate")
        for p in self.data.panels:
            if p.key == key:
                return p
        return self.data.panels[0]

    def _anim_range(self):
        st = self.stats
        p = self._anim_panel()
        r = np.percentile(np.abs(st["rms"][p.idx]), 99.0)
        a = 2.5 * float(max(r, 1e-3))
        lo = _fnum(self.anim_cmin.get(), None)
        hi = _fnum(self.anim_cmax.get(), None)
        if lo is not None and hi is not None and hi > lo:
            return lo, hi
        return -a, a

    def _draw_anim(self):
        if self.data is None or self.stats is None:
            return
        p = self._anim_panel()
        fig, canvas = self.fig_a, self.can_a
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fig.clear()
        ax = fig.add_axes([0.08, 0.12, 0.74, 0.78])
        vmin, vmax = self._anim_range()
        vals = np.zeros(len(p.idx))
        cmap = LinearSegmentedColormap.from_list(
            "bwo", ["#2a78d6", SURF, "#eb6834"], N=256)
        im = ax.imshow(p.binned(vals).real, origin="lower",
                       extent=p.extent_mm(), cmap=cmap, vmin=vmin,
                       vmax=vmax, aspect="equal", interpolation="bilinear")
        cax = fig.add_axes([0.84, 0.12, 0.016, 0.78])
        cb = fig.colorbar(im, cax=cax)
        cb.set_label("p′ [Pa]", color=INK2, fontsize=8.5)
        cb.ax.tick_params(colors=MUTED, labelsize=7, length=2)
        cb.outline.set_visible(False)
        ax.set_xlabel("%s [mm]" % p.uax_name, color=INK2)
        ax.set_ylabel("%s [mm]" % p.vax_name, color=INK2)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.set_facecolor(SURF)
        ax.tick_params(colors=MUTED, labelsize=7, length=2)
        self._anim_ax = ax
        self._anim_im = im
        self._anim_panel_obj = p
        self.anim_scale.configure(to=max(0, self.data.nt - 1))
        self.anim_scale_var.set(0)
        self._anim_set_frame(0)
        canvas.draw_idle()

    def _frame_values(self, k):
        p = self._anim_panel_obj
        w = self.data.read_frame(k)
        return (w - self.stats["mean"])[p.idx]

    def _anim_set_frame(self, k, draw=True):
        if self.data is None or self.stats is None:
            return
        k = int(np.clip(k, 0, self.data.nt - 1))
        self._anim_index = k
        p = self._anim_panel_obj
        z = p.binned(self._frame_values(k))
        self._anim_im.set_data(z.real)
        t = self.data.t[k]
        self._anim_ax.set_title(
            "%s   帧 %d/%d   t = %.5f s   （p′ = p − 时均）"
            % (p.label, k + 1, self.data.nt, t),
            fontsize=9, color=INK1, loc="left")
        if draw:
            self.can_a.draw_idle()

    def _anim_slider(self, _v=None):
        try:
            k = int(round(self.anim_scale_var.get()))
        except Exception:
            return
        self._anim_set_frame(k)

    def anim_toggle(self):
        if self._anim_playing:
            self._anim_pause()
            return
        if self.data is None:
            return
        self._anim_playing = True
        self.anim_btn.configure(text="暂停")
        self._anim_tick()

    def _anim_pause(self):
        self._anim_playing = False
        try:
            self.anim_btn.configure(text="播放")
        except Exception:
            pass
        if self._anim_job is not None:
            try:
                self.after_cancel(self._anim_job)
            except Exception:
                pass
            self._anim_job = None

    def _anim_tick(self):
        if not self._anim_playing:
            return
        k = self._anim_index + 1
        if k >= self.data.nt:
            if not self.anim_loop.get():
                self._anim_pause()
                return
            k = 0
        self.anim_scale_var.set(k)
        self._anim_set_frame(k)
        try:
            fps = max(1, int(_fnum(self.anim_fps.get(), 10)))
        except Exception:
            fps = 10
        self._anim_job = self.after(int(1000 / fps), self._anim_tick)

    def anim_step(self, d):
        self._anim_pause()
        self._anim_set_frame(self._anim_index + d)

    # ============================================================ 导出
    def _out_path(self, ext, name):
        out = self.out_var.get().strip() or self._default_out()
        os.makedirs(out, exist_ok=True)
        return os.path.join(out, name + ext)

    def _stem(self):
        return os.path.splitext(os.path.basename(self.data.path))[0] \
            if self.data else "wall"

    def save_png(self):
        if self.data is None:
            return
        idx = self.nb.index(self.nb.select())
        fig = [self.fig_m, self.fig_p, self.fig_a][idx]
        p = self._out_path(".png", "%s_%s" % (
            self._stem(), ["map", "point", "anim"][idx]))
        fig.savefig(p, dpi=150, facecolor=SURF, bbox_inches="tight")
        self._say("已保存 %s" % p, clear=False)

    def save_series(self):
        if self.sel < 0 or self.stats is None:
            messagebox.showinfo("提示", "先选一个点。")
            return
        i = self.sel
        p = self.data.read_series(i) + self.data.p_ref
        p = p - self.stats["mean"][i] - self.data.p_ref
        path = self._out_path(".csv", "%s_point%05d" % (self._stem(), i))
        with open(path, "w", encoding="utf-8", newline="\n") as fh:
            fh.write("# wall point %d  x=%.6f y=%.6f z=%.6f  region=%s\n"
                     % (i, *self.data.X[i],
                        REGION_LABEL.get(int(self.data.region[i]), "?")))
            fh.write("t_s,p_pa\n")
            np.savetxt(fh, np.column_stack([self.data.t, p]),
                       delimiter=",", fmt="%.9g")
        self._say("已保存 %s" % path, clear=False)

    def save_table(self):
        if self.stats is None:
            return
        st = self.stats
        cols = [self.data.X[:, 0], self.data.X[:, 1], self.data.X[:, 2],
                self.data.nrm[:, 0], self.data.nrm[:, 1], self.data.nrm[:, 2],
                self.data.dA, self.data.region.astype(float),
                st["mean"] + self.data.p_ref, st["rms"],
                20 * np.log10(np.maximum(st["rms"], 1e-12) / P_REF)]
        hdr = ["x_m", "y_m", "z_m", "nx", "ny", "nz", "dA_m2", "region",
               "p_mean_Pa", "p_rms_Pa", "p_rms_dB"]
        for i, (lo, hi) in enumerate(st["bands"]):
            b = st["band"][i]
            cols.append(b)
            hdr.append("%s_%g_%g_Hz_rms_Pa" % (BAND_NAMES[i], lo, hi))
            cols.append(20 * np.log10(np.maximum(b, 1e-12) / P_REF))
            hdr.append("%s_%g_%g_Hz_rms_dB" % (BAND_NAMES[i], lo, hi))
        cols += [st["amp"], st["phase"]]
        hdr += ["amp_%0.2f_Hz_Pa" % st["f0"], "phase_%0.2f_Hz_deg" % st["f0"]]
        path = self._out_path(".csv", "%s_pointtable" % self._stem())
        with open(path, "w", encoding="utf-8", newline="\n") as fh:
            fh.write("# PyFR wall point table | file=%s | N=%d | f0=%.4f Hz | "
                     "fs=%.1f Hz\n" % (os.path.basename(self.data.path),
                                       st["nt"], st["f0"], st["fs"]))
            fh.write(",".join(hdr) + "\n")
            np.savetxt(fh, np.column_stack(cols), delimiter=",",
                       fmt="%.7g")
        self._say("已保存 %s（%d 点）" % (path, len(cols[0])), clear=False)

    def _wall_fields(self, idx):
        """按点索引取全部壁面统计量（VTU / Tecplot / 分截面共用）。"""
        st = self.stats
        idx = np.asarray(idx, np.int64)
        fields = {
            "p_mean": st["mean"][idx] + self.data.p_ref,
            "p_rms": st["rms"][idx],
            "p_rms_dB": 20 * np.log10(np.maximum(st["rms"][idx], 1e-12) / P_REF),
            "amp_f0": st["amp"][idx],
            "phase_f0": st["phase"][idx],
            "region": self.data.region[idx].astype(np.float32),
        }
        for i, (lo, hi) in enumerate(st["bands"]):
            b = st["band"][i][idx]
            fields["%s_rms" % BAND_NAMES[i]] = b
            fields["%s_rms_dB" % BAND_NAMES[i]] = 20 * np.log10(
                np.maximum(b, 1e-12) / P_REF)
        return fields

    def _wall_surface_data(self):
        """整块壁面四边面网格 + 全部统计量（VTU / Tecplot 共用）。"""
        Xv, faces = face_quads(self.data.X, self.data.dA)
        return Xv, faces, self._wall_fields(np.arange(len(self.data.X)))

    def save_vtu(self):
        if self.stats is None:
            return
        Xv, faces, fields = self._wall_surface_data()
        path = self._out_path(".vtu", "%s_wall" % self._stem())
        self._busy_on("写出 VTU（%d 点 / %d 四边形）…"
                      % (len(Xv), len(faces)))
        try:
            n, m = write_vtu(path, Xv, faces, fields)
            self._busy_off()
            self._say("已保存 %s（%d 点，%d 四边形，%d 个标量）"
                      % (path, n, m, len(fields)), clear=False)
        except Exception:
            self._busy_off()
            tb = traceback.format_exc(limit=4)
            self._say("VTU 失败：\n" + tb, clear=False)
            messagebox.showerror("VTU 失败", tb)

    def save_tecplot(self):
        """壁面统计量 → Tecplot ASCII（FEQUADRILATERAL，全部标量）。"""
        if self.stats is None:
            messagebox.showinfo("提示", "先计算统计量。")
            return
        st = self.stats
        Xv, faces, fields = self._wall_surface_data()
        path = self._out_path(".dat", "%s_wall" % self._stem())
        title = ("PyFR wall | %s | f0=%.2f Hz | N=%d | fs=%.1f Hz | "
                 "npts=%d | nface=%d"
                 % (os.path.basename(self.data.path), st["f0"], st["nt"],
                    st["fs"], self.data.npts, self.data.nface))
        self._busy_on("写出 Tecplot（%d 点 / %d 四边形）…"
                      % (len(Xv), len(faces)))
        try:
            n, m, nf = write_tecplot(path, Xv, faces, fields, title=title)
            self._busy_off()
            self._say("已保存 %s（%d 点，%d 四边形，%d 个标量）"
                      % (path, n, m, nf), clear=False)
        except Exception:
            self._busy_off()
            tb = traceback.format_exc(limit=4)
            self._say("Tecplot 失败：\n" + tb, clear=False)
            messagebox.showerror("Tecplot 失败", tb)

    def save_tecplot_sections(self):
        """6 个壁面平面分别写 Tecplot ASCII（每个平面一个 .dat + 索引）。"""
        if self.stats is None:
            messagebox.showinfo("提示", "先计算统计量。")
            return
        panels = self.data.panels
        if not panels:
            messagebox.showinfo("提示", "当前数据没有可识别的壁面平面。")
            return
        out = self.out_var.get().strip() or self._default_out()
        os.makedirs(out, exist_ok=True)
        st = self.stats
        plane = {"plate": "y=0 (x-z)", "bottom": "y=-120 mm (x-z)",
                 "span0": "z=0 (x-y)", "span1": "z=60 mm (x-y)",
                 "x0": "x=0 (z-y)", "x1": "x=80 mm (z-y)"}
        self._busy_on("写出 %d 个壁面截面 Tecplot…" % len(panels))
        self.pbar.configure(maximum=len(panels), value=0)
        rows = []
        try:
            total = 0
            for j, pnl in enumerate(panels, 1):
                idx, nf = pnl.idx, pnl.nface
                if len(idx) % 16:
                    raise ValueError("平面 %s 的点数 %d 不是 16 的倍数"
                                     % (pnl.key, len(idx)))
                Xp = self.data.X[idx].reshape(nf, 16, 3)
                Xv, faces = face_quads(Xp.reshape(-1, 3),
                                       self.data.dA[idx])
                fields = self._wall_fields(idx)
                name = "%s_%s.dat" % (self._stem(), pnl.key)
                path = os.path.join(out, name)
                title = ("PyFR wall section | %s | %s | f0=%.2f Hz | "
                         "N=%d | fs=%.1f Hz | nface=%d"
                         % (self._stem(), plane.get(pnl.key, pnl.key),
                            st["f0"], st["nt"], st["fs"], nf))
                n, m, _ = write_tecplot(path, Xv, faces, fields,
                                        title=title, zone=pnl.key)
                total += n
                rows.append((name, pnl.key, plane.get(pnl.key, ""),
                             n, m, os.path.getsize(path)))
                self.pbar.configure(value=j)
                try:
                    self.plbl.configure(text="截面 Tecplot %d/%d"
                                       % (j, len(panels)))
                except Exception:
                    pass
                self.update()
            ipath = os.path.join(out, "_sections_index.csv")
            with open(ipath, "w", encoding="utf-8", newline="") as fh:
                wr = csv.writer(fh)
                wr.writerow(["file", "panel", "plane", "n_points",
                             "n_quads", "bytes"])
                wr.writerows(rows)
            self._busy_off()
            self._say("已保存 %d 个截面 Tecplot 到 %s（合计 %d 点）；索引 %s"
                      % (len(rows), out, total, ipath), clear=False)
        except Exception:
            self._busy_off()
            tb = traceback.format_exc(limit=4)
            self._say("分截面 Tecplot 失败：\n" + tb, clear=False)
            messagebox.showerror("分截面 Tecplot 失败", tb)

    def save_gif(self):
        if Image is None:
            messagebox.showwarning("提示", "需要 Pillow 才能导出 GIF。")
            return
        if self.data is None or self.stats is None:
            return
        p = self._anim_panel()
        path = self._out_path(".gif", "%s_%s" % (self._stem(), p.key))
        vmin, vmax = self._anim_range()
        cmap = LinearSegmentedColormap.from_list(
            "bwo", ["#2a78d6", SURF, "#eb6834"], N=256)
        fig = Figure(figsize=(7.2, 4.6), dpi=110, facecolor=SURF)
        ax = fig.add_axes([0.09, 0.13, 0.76, 0.76])
        im = ax.imshow(p.binned(np.zeros(len(p.idx))).real, origin="lower",
                       extent=p.extent_mm(), cmap=cmap, vmin=vmin,
                       vmax=vmax, aspect="equal", interpolation="bilinear")
        cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
        cb.set_label("p′ [Pa]", color=INK2, fontsize=8)
        cb.ax.tick_params(colors=MUTED, labelsize=7, length=2)
        cb.outline.set_visible(False)
        ax.set_xlabel("%s [mm]" % p.uax_name, color=INK2, fontsize=8)
        ax.set_ylabel("%s [mm]" % p.vax_name, color=INK2, fontsize=8)
        ax.tick_params(colors=MUTED, labelsize=7, length=2)
        nfr = int(np.clip(_fnum(self.anim_nframes.get(), 60), 2, 1000))
        frames = []
        ks = np.linspace(0, self.data.nt - 1, nfr).round().astype(int)
        self._busy_on("导出 GIF：%d 帧…" % nfr)
        try:
            for j, k in enumerate(ks):
                im.set_data(p.binned(self._frame_values(k)).real)
                ax.set_title("%s   t = %.5f s" % (p.label, self.data.t[k]),
                             fontsize=8, color=INK1, loc="left")
                buf = io.BytesIO()
                fig.savefig(buf, format="png", facecolor=SURF)
                buf.seek(0)
                frames.append(Image.open(buf).convert("P",
                                                      palette=Image.ADAPTIVE))
                self._prog((j + 1) / nfr, "GIF %d/%d" % (j + 1, nfr))
            fps = max(1, int(_fnum(self.anim_fps.get(), 10)))
            frames[0].save(path, save_all=True, append_images=frames[1:],
                           duration=int(1000 / fps), loop=0)
            self._busy_off()
            self._say("已保存 %s（%d 帧）" % (path, nfr), clear=False)
        except Exception:
            self._busy_off()
            tb = traceback.format_exc(limit=4)
            self._say("GIF 失败：\n" + tb, clear=False)
            messagebox.showerror("GIF 失败", tb)

    # ============================================================ 自检
    def selftest(self):
        try:
            if self.data is None:
                self.load()
            self.compute()
            self.update()
            if self.sel < 0 and self.stats is not None:
                self.select_point(int(np.argmax(self.stats["rms"])))
            self.fig_m.savefig("_selftest_wall_map.png", dpi=110,
                               facecolor=SURF, bbox_inches="tight")
            self.save_table()
            self.save_series()
            print("SELFTEST OK  points=%d faces=%d nt=%d f0=%.2f "
                  "rms_med=%.3f rms_max=%.3f"
                  % (self.data.npts, self.data.nface, self.data.nt,
                     self.stats["f0"], np.median(self.stats["rms"]),
                     self.stats["rms"].max()))
        except Exception:
            print("SELFTEST FAILED")
            traceback.print_exc()
        finally:
            self.after(200, self.destroy)


def main():
    argv = [a for a in sys.argv[1:]]
    selftest = "--selftest" in argv
    argv = [a for a in argv if a != "--selftest"]
    path = argv[0] if argv else None
    if not path:
        here = app_dir()
        for pat in (os.path.join(here, "*.h5"),
                    os.path.join(os.getcwd(), "*.h5")):
            c = sorted(glob.glob(pat))
            if c:
                path = c[0]
                break
    app = App(path)
    if selftest:
        app.after(400, app.selftest)
    app.mainloop()


if __name__ == "__main__":
    main()
