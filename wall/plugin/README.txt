PyFR 壁面压力导出插件 [soln-plugin-wallsource]
==============================================
本目录里的 wallsource.py 是 2026-09-30 的版本（修过 MPI 多进程下
vcan 收集顺序的错误），也是 fullcase\wallsource.py 的副本。

它不做 FWH 积分，只把 FWH / 壁压分析需要的东西写出来：
  · 面元几何（一次写入）：Gauss 点坐标 x_src、面积 dA、外法向 n，
    以及来源（单元类型 / 全局单元号 / 面内 Gauss 点号）
  · 壁面压力时间序列 p(x_src, t)，可选 dp/dt 和完整原始变量
点/面积/法向直接取自 PyFR 的 SurfaceIntegrator，与内置 fwh 插件用的是
同一套面元，便于区分“公式差异”和“离散差异”。


安装（release 布局，手动）
-------------------------
1) 把 wallsource.py 复制到
       <site-packages>/pyfr/plugins/wallsource.py
2) 在同一个目录的 __init__.py 里加一行：
       from pyfr.plugins.wallsource import WallSourcePlugin
3) 检查注册：
       python -c "from pyfr.plugins import BaseSolnPlugin; \
                  from pyfr.util import subclass_where; \
                  print(subclass_where(BaseSolnPlugin, name='wallsource'))"

顺序很重要：PyFR 启动时会实例化 INI 里所有 *-plugin-* 段。如果加了
[soln-plugin-wallsource] 但插件没装，会报
    KeyError: No subclasses of BasePlugin ...
所以先装插件、再加 INI 段（或先注释掉）。


INI 段（示例见 soln-plugin-wallsource.example.ini）
---------------------------------------------------
[soln-plugin-wallsource]
surface      = {cavitywall, shearfront, shearback, shearside}
quad-deg     = 6            ; order 3 的 4x4 面点，信息完整
point-stride = 1
file         = wall-p.h5
file-dataset = wall
nsteps       = 1000         ; 采样间隔（或写 dt）
tstart       = 0.0
precision    = double       ; single 时建议 p-ref = p_inf
p-ref        = p_inf        ; 存 (p - p-ref)；0 = 绝对压力
no-slip      = true
write-dpdt   = false
fields       = p            ; p | all

数据量：bytes = npts × nvars × itemsize × 采样率 × 时长。
本算例 17 408 面 × 16 = 278 528 点；dt=2e-5（50 kHz）时，
14 ms 的 float64 纯压力数据约 1.5 GB。


输出（HDF5，仅 root rank 写）
-----------------------------
/wall        (nt, npts)      p - p_ref；fields=all 时 (nt, npts, nvars)
/wall_t      (nt,)           采样时间 [s]
/wall_p      (npts, 3)       Gauss 点坐标
/wall_dA     (npts,)         面积
/wall_n      (npts, 3)       外法向
/wall_q      (npts,)         面内 Gauss 点号 0..15
/wall_eidx   (npts,)         全局单元号
/wall_etype  (npts,)         单元类型号
属性：wallsource-surface / -quad-deg / -fields / -npts / -sum-dA /
      -sum-dAn / -point-stride / -p-ref，以及 mesh-uuid

点序与 MPI 进程数无关，重启后仍可续写。
读一个点：f['wall'][:, k]；坐标 f['wall_p'][k]；面积 f['wall_dA'][k]。


启动时应看到（用于核对轴序/符号）
---------------------------------
[wallsource] 278528 surface points (point-stride=1), 1 variables, ...
[wallsource]   sum|dA| = 0.08960000 m^2
[wallsource]   sum dA.n = (+0.00000000, -0.05600000, +0.00000000) m^2
本算例：腔壁 0.0384 + 前唇平台 0.0140 + 口周围边条 0.0064 +
后唇平台 0.0308；dA.n 的 -0.056 是平板净面积（含洞口 0.08×0.06 的开口）。
