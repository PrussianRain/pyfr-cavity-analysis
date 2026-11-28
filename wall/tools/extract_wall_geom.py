# -*- coding: utf-8 -*-
"""
从 PyFR v1 格式 .pyfrm 提取指定边界的表面几何：面心 x_src、有向面积 dA·n、单位外法向 n。
纯 h5py + numpy。

面槽 -> 局部顶点集：把 pyfr/shapes.py 里该面槽的参考投影函数 dense 采样，
投影点云与单元参考顶点重合的那些，就是该面上的顶点（对 hex/tet/pyr 都成立）。
顶点集是无序的，环序在每个物理面上现算（按面内极角排序），法向符号由单元形心定。
"""
import sys
import numpy as np
import h5py

if len(sys.argv) < 2:
    print('usage: python extract_wall_geom.py mesh.pyfrm [bc]')
    raise SystemExit(1)
MESH = sys.argv[1]
BC = sys.argv[2] if len(sys.argv) > 2 else 'cavitywall'

f = h5py.File(MESH, 'r')
codec = [c.decode() for c in f['codec']]
verts = f['nodes'][:]['location']

STD1 = {
    'hex': [(-1, -1, -1), (1, -1, -1), (-1, 1, -1), (1, 1, -1),
            (-1, -1, 1), (1, -1, 1), (-1, 1, 1), (1, 1, 1)],
    'tet': [(-1, -1, -1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1)],
    'pyr': [(-1, -1, -1), (1, -1, -1), (-1, 1, -1), (1, 1, -1), (1, 1, 1)],
}
# pyfr/shapes.py 里各面槽的参考投影 (kind, proj)
FACES = {
    'hex': [('quad', lambda s, t: (s, t, -1)), ('quad', lambda s, t: (s, -1, t)),
            ('quad', lambda s, t: (1, s, t)), ('quad', lambda s, t: (s, 1, t)),
            ('quad', lambda s, t: (-1, s, t)), ('quad', lambda s, t: (s, t, 1))],
    'tet': [('tri', lambda s, t: (s, t, -1)), ('tri', lambda s, t: (s, -1, t)),
            ('tri', lambda s, t: (-1, t, s)), ('tri', lambda s, t: (s, t, -s - t - 1))],
    'pyr': [('quad', lambda s, t: (s, t, -1)),
            ('tri', lambda s, t: (s + (t + 1) / 2, (t - 1) / 2, t)),
            ('tri', lambda s, t: ((1 - t) / 2, -s - (t + 1) / 2, t)),
            ('tri', lambda s, t: (-s - (t + 1) / 2, (1 - t) / 2, t)),
            ('tri', lambda s, t: ((t - 1) / 2, s + (t + 1) / 2, t))],
}


def slot_vertices(et):
    P = np.array(STD1[et], float)
    out = {}
    for fidx, (kind, proj) in enumerate(FACES[et]):
        g = np.linspace(-1, 1, 121)
        S, T = np.meshgrid(g, g)
        if kind == 'tri':
            m = (S + T) <= 0            # 标准三角形 (s,t): s+t<=0, s>=-1, t>=-1
            S, T = S[m], T[m]
        cloud = np.array([proj(s, t) for s, t in zip(S.ravel(), T.ravel())])
        keep = []
        for i, p in enumerate(P):
            d = np.linalg.norm(cloud - p, axis=1).min()
            if d < 1e-6:
                keep.append(i)
        out[fidx] = tuple(keep)
    return out


TAB = {et: slot_vertices(et) for et in STD1}
print('面槽 -> 局部顶点号（投影采样得到）：')
for et in TAB:
    for fidx, c in TAB[et].items():
        print('  %-4s f%d -> %s' % (et, fidx, c))

groups = {}
for et in f['eles']:
    F = f[f'eles/{et}']['faces']
    for fidx in range(F.shape[1]):
        b = F['off'][:, fidx] == -1
        for c in np.unique(F['cidx'][:, fidx][b]):
            groups.setdefault(codec[c], []).append((et, fidx, int(np.sum((F['cidx'][:, fidx] == c) & b))))
print('\n各边界面组的面元数：')
for name in sorted(groups):
    print('  %-18s %6d' % (name, sum(n for *_, n in groups[name])))

want = 'bc/' + BC
cidx_want = codec.index(want)

X, SAREA, N, ETYPE = [], [], [], []
for et, fidx, _ in groups[want]:
    c = list(TAB[et][fidx])
    enodes = f[f'eles/{et}']['nodes']
    F = f[f'eles/{et}']['faces']
    sel = np.flatnonzero((F['off'][:, fidx] == -1) & (F['cidx'][:, fidx] == cidx_want))
    for j in sel:
        q = verts[enodes[j][c]]
        cen = q.mean(axis=0)
        n0 = np.cross(q[1] - q[0], q[2] - q[0])
        n0 /= np.linalg.norm(n0)
        e1 = q[0] - cen; e1 /= np.linalg.norm(e1)
        e2 = np.cross(n0, e1)
        order = np.argsort(np.arctan2((q - cen) @ e2, (q - cen) @ e1))
        q = q[order]                                    # 环序
        nv = np.zeros(3)
        for k in range(1, len(q) - 1):
            nv += 0.5 * np.cross(q[k] - q[0], q[k + 1] - q[0])
        a = np.linalg.norm(nv)
        cel = verts[enodes[j]].mean(axis=0)
        sgn = 1.0 if np.dot(nv, cen - cel) > 0 else -1.0
        # dA 恒为正，外法向带符号
        X.append(cen); SAREA.append(a); N.append(sgn * nv / a); ETYPE.append(et)

X, SAREA, N = np.array(X), np.array(SAREA), np.array(N)
print('\n%s：%d 个面元' % (want, len(SAREA)))
print('  Σ dA·n = (%+.6f, %+.6f, %+.6f) m^2   <- 闭合面应为 (0,0,0)'
      % tuple((SAREA[:, None] * N).sum(axis=0)))
print('  Σ|dA| = %.6f m^2' % abs(SAREA).sum())
print('  |dA| min/median/max = %.3e / %.3e / %.3e m^2'
      % (abs(SAREA).min(), np.median(abs(SAREA)), abs(SAREA).max()))
print('  面心范围  x %.4f..%.4f   y %.4f..%.4f   z %.4f..%.4f'
      % (X[:, 0].min(), X[:, 0].max(), X[:, 1].min(), X[:, 1].max(), X[:, 2].min(), X[:, 2].max()))
u, cnt = np.unique(np.round(N, 4), axis=0, return_counts=True)
print('  法向分布：')
for v, c_ in zip(u, cnt):
    if c_ < 5:
        continue
    m = np.all(np.isclose(N, v), axis=1)
    print('     (%+.2f,%+.2f,%+.2f) x%-5d  面积 %+.6f m^2   面心离该平面 max %.2e m'
          % (*v, c_, SAREA[m].sum(), np.ptp(X[m] @ v)))
np.savez('wall_geom_%s.npz' % BC, x=X, dA=SAREA, n=N, etype=np.array(ETYPE))
print('\n已存 wall_geom_%s.npz' % BC)
f.close()
