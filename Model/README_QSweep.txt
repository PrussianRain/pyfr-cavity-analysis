Q 扫描 UI（高 Q 腔体频率牵引 / 模态选择）
================================================
2026-11-14

位置
----
.\Model\
    q_sweep_core.py   计算核心
    q_sweep_gui.py    UI 入口
    PyFRQSweep.spec   PyInstaller 配置
    README_QSweep.txt 本文件

运行
----
  python q_sweep_gui.py
  python q_sweep_gui.py --smoke
  python q_sweep_gui.py --selftest

依赖：numpy、scipy、matplotlib、tkinter。


一、功能页
----------
1) 固定 U：Q 扫描
   固定 U、f_e、L/W、kappa、St_s、phi、分支 n；
   扫 Q（对数/线性），G=G_crit(n)*(1+eps)。
   输出：
     f_cav(Q)      腔体分支频率；
     f_dom(Q)      所有根中增长率最大的频率；
     growth(Q)     增长率；
     |f_cav-f_e| ~ 1/Q；
     alpha(Q) = n - R_d。

2) 多 Q：U 扫描
   固定若干 Q，扫 U；
   每个 U 取 n_p=round(f_e/f_a) 和该模态的 St_s/phi（Liu 表）；
   输出 f_dom(U)、growth(U)，并与 Liu f_np 对比。
   模态切换处曲线会断开（不画跨分支斜线）。

3) 极限环 / 时域
   输入 Q、U、T、dt、目标 p_rms、噪声、seed；
   “仿真当前 Q/U”给出：
     p(t)+包络、极限环相图、p 的 PSD；
   “Q–幅值扫描”对第 3 节 Q 列表逐个仿真，
     给出 p_rms(Q)。

4) 论文变深度
   输入深度列表（默认 120,110,100,90,80,70）、U 范围和 Q；
   每个 D 自动用表 1 的 f_e 和图 42 的 kappa；
   左图：Rossiter alpha=0 频率（实线）与 f_e（虚线）；
   右图：f_e(D)、kappa(D)。
   用于看不同深度下 Rossiter 模态何时扫过深度共振、
   以及耦合/锁定的趋势。

5) Liu 验证（专用页）
   固定 Liu 参数：D=120, L=W=80 mm, f_e=585 Hz, kappa=0.61；
   每个 U 用 Liu 逐模态 Q/St/phi（n=3–6），
   G=G_crit(n)*(1+0.1)。
   左图：模型 f(U) + Liu f_np(Eq.14) + Liu 实验点（Fig.14a）；
   右图：模型相对公式/实验的误差 (%)。
   “载入实验 CSV”可替换内置近似点，CSV 至少两列 U,f。
   内置点是 Fig.14(a) 的近似数字化，只用于趋势对比；
   精确对比请载入原始实验数据。

6) 耦合判据
   定义
     Lambda = 1 / [1 + (2Q (f_target - f_e)/f_e)^2]
   Lambda=1：Rossiter 频率正落在 f_e；
   Lambda=0.5：失谐 = f_e/(2Q)，即半个腔体线宽；
   Lambda>0.5 视为“耦合区”。
   左图：Lambda(U)，每个 D 一条；
   右图：D–U 平面的 Lambda 图，黑线为 Lambda=0.5 边界。
   注意：这是“腔体响应/线宽”判据，用 Rossiter alpha=0 和
   f_e/Q，不依赖模型根的噪声；用于快速判断哪些 D–U 组合
   可能发生声共振锁定。

7) 模态竞争（G_n(U)）
   对 U 范围内每个点、每个 n，用该模态的 Q/St/phi
   （勾选 Liu 时取 LIU_MODE[n]，否则用 Q0/St_s/phi）
   计算临界增益 Gcrit_n(U)。
   Gcrit 最低的分支 = 最先失稳的主导模态；Gop=Gcrit_n*(1+eps)。
   四幅图：
     (a) Gcrit_n(U) 各阶曲线 + 黑虚线主导包络 + 背景带
         （带颜色=该 U 的主导 n，分界即切换点）；
     (b) Gcrit_n/Gcrit_dom，=1 即主导，越接近 1 竞争越强；
     (c) 当前 U 的各阶 Gcrit 柱状图，黑框=主导，横线=Gop；
     (d) 各阶临界分支频率 f_n(U)，与 f_e 虚线对照。
   背景带分界看“增益切换”，图 (d) 看“频率/失谐”因素；
   两者一起可区分是增益主导还是锁频主导。
   “阶数 n”支持 “3,4,5,6” 或 “3-6”；U 范围用第 3 节。
   阈值 eps 用第 1 节的 G eps。

预设：
  · 订正工况 585/15（启动默认）：f_e=585, L=W=80 mm, c=340.3,
    kappa=0.61, U=15, Q0=10；R_d=5.25 -> n=5，
    St_s=3.0327, phi=18.308°（Liu 逐模态）。
  · Liu D=120：f_e=585, L=W=80 mm, c=340.3, kappa=0.61,
    U=20, Liu 逐模态参数（n=3: Q0=7.57；n=4/5/6: Q0=10）。
  · 当前空腔 554.9 Hz：f_e=554.9, L=120, W=30, U=15,
    kappa=0.60, St_s=0.40, phi=5.73°, n=8。
  · 论文变深度 D=70–120：L=80, W=60 mm, c=343；
    f_e、kappa 按论文表 1 / 图 42 随 D 取：
      D=120: f_e=585 (预测567), kappa=0.610
      D=110: f_e=622 (609),      0.615
      D=100: f_e=670 (658),      0.620
      D= 90: f_e=706 (715),      0.630
      D= 80: f_e=755 (784),      0.640
      D= 70: f_e=800 (869),      0.650
      D= 60/50 只有预测 f_e=977/1119，kappa=0.660/0.670
    “用实验 f_e”勾选时取实验值，否则取预测值；
    D 改变后点“按 D 更新”写回 f_e/kappa。
  · 自定义：保留输入，不改。

“Liu 逐模态 St_s/phi”勾选时，St/phi 由 n 自动查表；
不勾选时使用界面里的 St_s/phi。


二、怎么读
----------
高 Q 牵引公式（单分支、小失配）：

    delta_f / f_e ≈ Delta_phi / (2Q)

所以：
  · Q 大：f 趋近 f_e，|f-f_e| ~ 1/Q；
  · Q 小：频率更跟随延迟/Liu 频率；
  · 模态切换仍由 n_p=round(f_e/f_a) 和延迟相位决定，
    Q 不改变切换位置（在本工具的单分支扫描里）。

Liu 的 Q 是逐模态拟合值（约 7.6–10）。把 Q 扫到 100–300
是灵敏度分析，不是重新拟合 Liu；高 Q 结果会明显偏离
Liu f_np，这是高 Q 腔体牵引，不是数值错误。


三、参数
--------
f_e：未耦合腔体声共振（probe/MPT）。
L/W：Liu 或你的空腔几何；W 是 Strouhal 长度。
kappa：涡对流速度比（Alpha 的模态 kappa）。
St_s：剪切层 Strouhal 数；Liu 模式表或 Alpha。
phi：phi_r=phi_e，唇口/边缘端口相位；Alpha/实验。
n：分支阶数；0=auto（Liu 公式 round(R_d)）。
eps：G=G_crit*(1+eps)，比较“刚好在阈值之上”。


四、已知限制
------------
· 单模态、集中参数；不含空间模态形状。
· 固定 n_p=round(R_d) 的扫描不包含“Q 改变分支竞争”的效应；
  要看模态竞争，需要比较所有分支的 G_crit/增长率。
· Q 变化时 St_s/phi 固定；物理上 Q 改变可能伴随端口相位变化。
· 不含非线性饱和/噪声；幅值需回到 Model 的时域页。
· Liu 参数只对 D=120 mm, L=W=80 mm 有效；其他几何需重新拟合。


五、打包
--------
  cd 分析程序\Model
  python -m PyInstaller --noconfirm --clean PyFRQSweep.spec
  copy dist\PyFRQSweep.exe .
2026-11-26 精简版：与 PyFRModel.spec 使用同一套 excludes，
去掉 PyQt/PySide/wx、未使用的 matplotlib 后端、scipy 的
signal/io/ndimage/stats 等子包，以及 pandas/numba/torch/vtk
等重型库；exe 约 61.5 MB（旧版约 214 MB）。保留 PIL/fontTools
和 scipy.optimize 实际依赖的 sparse/spatial/linalg/special/fft。

onefile 解压目录固定为：
  .\Model\_runtime_tmp
启动前该目录必须存在；正常退出会自动清理 _MEI*。若把 exe
移到别的机器/盘，请改 spec 的 runtime_tmpdir 或设回 None。
旧版备份：PyFRQSweep_20261115.exe。
