# -*- coding: utf-8 -*-
"""
把 PyFR 正在写的 wall-p.h5（SWMR）拷一份快照并修补超级块，然后打印结构。

PyFR 用 libver='latest' 打开文件并在第一个样本后切到 SWMR 写模式：
  · 超级块状态位带写/SWMR 标志 → 只读打开报 “already open for write”；
  · 文件尾地址 EOA 只在完整 flush 时更新 → 直接读会报 addr overflow。
两处都在前 48 字节（v3 超级块）里，且被 offset 44 的元数据校验和覆盖。
做法：拷贝 → 清标志、把 EOA 改成真实文件长度、重算 lookup3 校验和。
原文件不动，PyFR 继续写。

用法
  python wallp_snapshot.py [wall-p.h5] [--out 快照.h5] [--no-copy]
    --no-copy 只打印结构，要求文件本来就能打开（已快照过）。
"""
import argparse
import os
import struct
import sys

import numpy as np

M32 = 0xFFFFFFFF


def _rot(x, k):
    return ((x << k) | (x >> (32 - k))) & M32


def lookup3(d, iv=0):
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


def snapshot(src, dst):
    n = os.path.getsize(src)
    with open(src, "rb") as fi, open(dst, "wb") as fo:
        while True:
            b = fi.read(64 << 20)
            if not b:
                break
            fo.write(b)
    patch_superblock(dst)
    return dst


def patch_superblock(path):
    n = os.path.getsize(path)
    with open(path, "r+b") as fh:
        sb = bytearray(fh.read(48))
        if sb[:8] != b"\x89HDF\r\n\x1a\n":
            raise ValueError("不是 HDF5 文件")
        if sb[8] != 3:
            raise ValueError("超级块版本 %d，只支持 v3" % sb[8])
        sb[11] = 0
        sb[28:36] = struct.pack("<Q", n)
        sb[44:48] = struct.pack("<I", lookup3(bytes(sb[:44]), 0))
        fh.seek(0)
        fh.write(bytes(sb))


def main():
    import h5py

    ap = argparse.ArgumentParser(description="wall-p.h5 快照 + 结构")
    ap.add_argument("path", nargs="?",
                    default=r"wall-p.h5")
    ap.add_argument("--out", default=None)
    ap.add_argument("--no-copy", action="store_true")
    a = ap.parse_args()
    src = os.path.abspath(a.path)
    if not os.path.isfile(src):
        sys.exit("文件不存在：%s" % src)
    try:
        h5py.File(src, "r").close()
        dst = src
        print("可以直接打开：%s" % src)
    except OSError as e:
        if a.no_copy:
            sys.exit("需要快照：%s" % e)
        dst = a.out or os.path.splitext(src)[0] + "_snap.h5"
        print("活文件（SWMR），拷贝快照 →\n  %s" % dst)
        snapshot(src, dst)
        print("  源 %.2f GB，快照 %.2f GB" % (os.path.getsize(src) / 2**30,
                                              os.path.getsize(dst) / 2**30))
    with h5py.File(dst, "r") as f:
        print("\n属性：")
        for k in f.attrs:
            print("  %-26s %s" % (k, f.attrs[k]))
        print("\n数据集：")
        for k in sorted(f):
            d = f[k]
            print("  %-12s %-20s %s" % (k, d.shape, d.dtype))
        if "wall_t" in f:
            t = f["wall_t"][:]
            if len(t) > 1:
                print("\nN=%d  t=%.6f..%.6f s  dt=%.4g s (fs=%.1f Hz)  跨度 %.2f ms"
                      % (len(t), t[0], t[-1], t[1] - t[0], 1 / (t[1] - t[0]),
                         (t[-1] - t[0]) * 1e3))
        if "wall_p" in f and "wall_dA" in f and "wall_n" in f:
            X, dA, n = f["wall_p"][:], f["wall_dA"][:], f["wall_n"][:]
            print("点数 %d（%d 面 × %d）" % (len(X), len(X) // 16, 16))
            print("sum dA = %.8f m²   sum dA.n = (%.6f, %.6f, %.6f) m²"
                  % (dA.sum(), *(dA[:, None] * n).sum(0)))


if __name__ == "__main__":
    main()
