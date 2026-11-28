PyFR 壁面压力分析程序 (PyFRWall)
================================

配套 fullcase 的 [soln-plugin-wallsource]：读 wall-p.h5（壁面 Gauss 点上的
压力时间序列 + 静态几何），做统计、云图、点探针和瞬时动画。

目录
  PyFRWall.exe        打包好的程序（PyInstaller onefile）
  wall_gui.py         源码
  PyFRWall.spec       打包配置
  plugin/             壁面压力导出插件（装进 PyFR）+ 安装说明 + INI 示例
  tools/              命令行走廊：
                        wallp_snapshot.py   活文件快照 + 结构检查
                        extract_wall_geom.py 从 .pyfrm 抽壁面几何（给外部 FWH）
  demo_*.png / .gif   示例图（源码发行版未包含）

启动
  双击 PyFRWall.exe。
  程序会自动在 exe 目录找第一个 .h5；否则点“浏览…”选 wall-p.h5。
  活文件（PyFR 正在写）会自动拷贝一份 <名字>_snap.h5 并修补 SWMR
  超级块，原文件不动。1.5 GB 约 12 s。
  源码运行：python wall_gui.py [wall-p.h5]
  自检：python wall_gui.py --selftest wall-p.h5
        PyFRWall.exe --selftest wall-p.h5


数据从哪来
  PyFR 里的插件 plugin/wallsource.py（装法见 plugin/README.txt）在求解
  过程中写出 wall-p.h5：
    /wall       (nt, npts)    p - p_ref（p-ref 默认 p_inf）
    /wall_t     (nt,)         采样时间
    /wall_p     (npts, 3)     Gauss 点坐标
    /wall_dA    (npts,)       面积
    /wall_n     (npts, 3)     外法向
    /wall_q     (npts,)       面内 Gauss 点号 0..15
    /wall_eidx  (npts,)       全局单元号
    /wall_etype (npts,)       单元类型号
  点序与 MPI 进程数无关，重启可续写。


界面
  左栏（可滚动）：
    数据文件   读取 / 重新统计；下方显示点数、面数、时次、fs、p_ref、表面名
    统计/频率  f0（0 = 自动取谱峰）、频带列表、计算按钮
    显示       变量、色标范围
    动画       区域、帧率、播放/上一帧/下一帧、GIF 帧数、色标、进度滑杆
    选点       当前点信息；“在云图上单击”即可选点
    PSD/时频设置 窗、分块/重叠/校正/补零、PSD 上限/纵轴/参考/横轴、
               时频段长/重叠/上限/dB；“应用并重画”/“恢复默认”
    导出       当前图 PNG / 壁面点表 CSV / 点时程 CSV / 壁面 VTU /
               壁面 Tecplot（整块）/ 分截面 Tecplot（6 个 .dat）
  右侧三个标签页：
    壁面分布   6 个平面（坐标约定：x 流向，y 上下/深度，z 展向）：
                 口部平板  y = 0      (x–z，顶视)
                 腔底      y = −120   (x–z)
                 展向侧壁  z = 0 / 60 (x–y)
                 上下游端壁 x = 0 / 80 (z–y，y 竖直)
               共享一个色标。
    点时程/频谱  p′(t)、Welch PSD（dB re 20 µPa²/Hz）、时频图；
               窗、段长、重叠、频率上限、dB 范围都可调（见下）
    瞬时动画   选一个区域，逐帧回放原始壁压快照 p′ = p − 时均；可导出 GIF
  右下角常驻进度条 + 状态文字。


壁面 Tecplot 导出
  · ASCII 格式：ZONETYPE=FEQUADRILATERAL、DATAPACKING=POINT；
  · 每个面 16 点 → 9 个四边形，含 x/y/z 和全部统计量：
    p_mean, p_rms, p_rms_dB, amp_f0, phase_f0, region,
    m1_rms…m6_rms 以及 m1_rms_dB…m6_rms_dB；
  · 含无效点的四边形会被剔除，文件里不写 NaN；
  · “壁面 Tecplot”写整块壁面；“分截面 Tecplot”按 6 个平面分别写：
    口部平板 y=0、腔底 y=-120、展向侧壁 z=0/60、上下游端壁 x=0/80，
    文件名为 <数据名>_plate.dat / _bottom.dat / _span0.dat / _span1.dat /
    _x0.dat / _x1.dat，并写 _sections_index.csv；
  · Tecplot 360 直接打开 .dat，Contour 选变量即可画壁面云图。


变量与算法
  p_rms         sqrt(⟨(p-⟨p⟩)²⟩)                    [Pa]
  p_rms dB      20 log10(p_rms / 20 µPa)            [dB]
  p_mean        ⟨p⟩ + p_ref（绝对静压）              [Pa]
  m1..m6        频带 RMS：2Σ_{k∈band}|X_k|²/(N·Σw²) 的平方根，
                X = rfft(w·(p-⟨p⟩))，w = Hann 窗    [Pa]
                默认频带 60–150 / 150–280 / 280–400 / 400–520 / 520–660 /
                660–800 Hz（界面上可改）
  m1..m6 dB     20 log10(m_i / 20 µPa)                [dB]
  amp @ f0      A = 2|acc|/Σw，acc = Σ_t w (p-⟨p⟩) e^{-i2πf0 t}  [Pa]
  phase @ f0    arg(acc)，幅值小于 99 分位 10% 的格子屏蔽（相位是噪声）[°]
  region        1 腔壁 / 2 前唇平台 / 3 后唇平台 / 4 口周围边条
  f0 自动 = 用 3000 个抽样点估的集合谱峰（>50 Hz）

  统计按“面”分箱：每面 16 个 Gauss 点先取平均（复量取复平均），再放到
  面中心所在的栅格；栅格分辨率 ≈ 每个面一格。洞口/没有面的地方保持空白，
  只有 1.5 格以内的小孔会被邻居补齐。


选点
  在任一分布图上单击，取最近的 Gauss 点（12 像素内），右侧点页显示：
  坐标、面号、面内 Gauss 点号、区域、dA、p_mean、p_rms、该频率复幅值。
  默认自动选 RMS 最大的点。
  点时程 CSV：t_s,p_pa（脉动量）。


点时程 / 频谱设置
  点页的三张图由下面这组参数控制；改完点“应用并重画”（或按回车）。
  PSD 的算法与 分析程序\probe 的 psd_welch **完全一致**（同一份代码逻辑，
  432 组参数组合逐位对拍无差异）：
    窗          Hann / Hamming / Blackman / 矩形（PSD 与时频共用）
    分块 nseg   段长 = N // nseg（nseg 限 1..N/16），默认 1
    重叠        0–95 %，默认 50 %（nseg=1 时不起作用）
    校正        去均值 / 去趋势 / 不去（在每一段内做）
    补零        1..16 倍；只加密频率网格、不增加信息，峰位能落在 bin 之间
    PSD 上限    0 = fs/2；对数横轴从 20 Hz 起（避免 log(0)）
    纵轴        dB / 线性；线性时 y 轴自动取对数
    参考        dB 的参考压力，默认 2e-5 Pa（20 µPa）
    横轴        对数 / 线性
  时频：
    时频段长    0 = 自动 min(128, N/4)；Δf = fs/段长，同时也是频率分辨率
    时频重叠    0–95 %，默认 75 %
    时频上限    纵轴最大频率，0 = fs/2 Hz
    时频 dB     留空自动（5 % / 99.5 % 分位）；填了就固定色标上下限
  规律：分块 nseg ↑ → 段长 ↓、Δf ↑、平均段数 ↑；重叠 ↑ → 段数 ↑、计算量 ↑。
  默认：Hann、分块 1、重叠 50 %、去均值、不补零、dB、对数横轴、参考 20 µPa；
        时频 128 点、75 %、上限 fs/2、dB 自动。
  PSD 标题会显示 N、窗、实际段数、重叠、df、时域 rms、谱积分；时频标题显示
  段长、重叠、帧数。


动画
  区域可选 6 个平面之一；帧就是原始采样时刻（不插值），滑杆/播放/循环。
  色标默认 ±2.5 ×（该区域 RMS 的 99 分位），可手动填。GIF 用独立的
  离屏图逐帧渲染，帧率、帧数可调。


导出
  当前图 PNG      三个标签页当前显示的图
  壁面点表 CSV    每个 Gauss 点一行：
                  x,y,z,nx,ny,nz,dA,region,p_mean,p_rms,p_rms_dB,
                  m1..m6,amp_f0,phase_f0
  点时程 CSV      当前选中点
  壁面 VTU        每个面 9 个四边形（Gauss 点外扩 1/0.8611 到面角，
                  面积校验中位数 1.000），点数据含上面全部标量，
                  ParaView 直接打开。ASCII，约 36 MB。
  需要光滑着色的 .vtp 时，仍可用 fullcase\newstats\wall_smooth.py
  把 VTU 转成合并顶点 + Gouraud 的 VTP。


缓存
  统计结果写到 <h5 名>_wallstats.npz（与 h5 同目录，约 22 MB）：
  mean / rms / band / amp / phase / f0 / bands / 集合谱。
  再次打开同文件、同 f0、同频带时直接读缓存（<1 s）。
  改 f0 只重算复幅值（一遍扫描，约 15 s）；改频带则整体重算。


注意事项
  · wall-p.h5 存的是 p - p_ref，程序显示 p_mean 时加回 p_ref；
    脉动量与 p_ref 无关。
  · single 精度 + p_ref=0 时，1e5 Pa 的 float32 ULP 约 0.008 Pa，对几 Pa
    的脉动偏大。插件默认 p-ref=p_inf、precision=double。
  · 内存：统计时若整段数据能放进内存（< min(55% 总内存, 80% 可用)），
    一次性载入；否则按列分块读（慢一些，但内存占用小）。
    278 528 点 × 710 时次的 float64 约 1.5 GB。
  · 六个平面是“按平面展开”，不是一张连续展开图：口部边缘的点会同时
    出现在平板和腔壁两个面板里，这是正常的。
  · 栅格分辨率由面数决定（平板 160×56）；再细只会插值，不会有更多信息。
  · 相位图默认屏蔽低幅值区；要看全图可在代码里把 lim 改成 0。
  · 动画读的是原始采样时刻，数据只有 14 ms，所以“动画”是慢放而不是
    实时；帧率只控制回放速度。
  · 本程序不做 FWH 远场积分，也不做壁面几何/曲率处理；几何抽取仍用
    tools/extract_wall_geom.py。


与 fullcase 里旧脚本的对应
  read_wallp.py           → 内置自动快照 + tools/wallp_snapshot.py
  newstats/wall_vtu.py    → 本程序“壁面 VTU”（同样的 9 四边形/面）
  newstats/wall_preview.py→ 本程序壁面分布图（matplotlib，不需要 VTK）
  newstats/wall_smooth.py → 仍保留（VTP 光滑），本程序不替代
  newstats/diag_h5.py     → 点时程 + Welch PSD + 频带图 + 动画
  extract_wall_geom.py    → tools/ 里保留（给外部 FWH 用）


重新打包
  pyinstaller --noconfirm PyFRWall.spec
  依赖：numpy、scipy、h5py、matplotlib、tkinter、Pillow（GIF）
  不需要 VTK / meshio / pandas。
