PyFR 深腔流声综合分析（Suite）
================================================
2026-11-13

把独立程序（切片 / MPT-2D / MPT-3D / Howe / Alpha / 探针 / 壁面压力 /
动力学模型）的全部功能合并到一个 11 页入口；原有各独立程序保持不变。

位置
----
.\Suite\
  suite_app.py        统一界面（入口）
  suite_engine.py     独立计算进程（MPT / Howe / Fig14 / 谱峰 / SPOD-MPT）
  suite_pages_extra.py 切片 / 探针 / 壁面 / 动力学模型页
  slice_core.py       PyFRSlice 纯计算核心（无 Tk/matplotlib）
  flow_core.py        POD/SPOD/DMD/SPOD-MPT 纯计算
  tecplot_core.py     Tecplot ASCII 导出
  PyFRSuite.spec      PyInstaller 打包配置
  PyFRSuite.exe       打包后的单文件程序
  README.txt          本文件

Suite 直接复用：
  ..\Howe\howe_core.py      ..\MPT\mpt_core.py
  ..\MPT\mpt3d_core.py      ..\Alpha\alpha_core.py
  ..\probe\probe_gui.py     ..\wall\wall_gui.py
  ..\Model\model_core.py
打包时上述 core/模块一起打进 exe；运行时不需要原目录。


一、页面顺序（左侧流程栏实时 ✓/·）
----------------------------------
① 流场数据 → ② 流场 / 模态 → ③ 切片分析 → ④ MPT 分解
→ ⑤ 口部耦合 → ⑥ Howe → ⑦ 反馈 / α
→ ⑧ 测点 / 探针 → ⑨ 壁面压力 → ⑩ 动力学模型 → ⑪ 导出

· 同一份 2D/3D 快照只读一次；改切面/盒子/文件列表后相关结果自动失效。
· 口部耦合直接使用 MPT 的 ψ、p_A、v̂、ρv，不重新解 Poisson。
· 所有数值结果在 ⑪ 导出页统一保存；各页也可保存当前图/当前页数据。


二、各页功能
------------
① 流场数据
   选 .pyfrs（按 mesh-uuid 自动找 .pyfrm）→ 读取元数据；
   2D 切面（z/厚度/nx/ny/范围/插值/屏蔽）→ 读取 2D 快照；
   3D 盒子（x/y/z 范围、nx/ny/nz）→ 读取 3D 快照。
   默认 2D 400²（x −10..90，y −130..10 mm）；
   3D 120×120×40（z 0..60 mm）。
   “聚焦腔体”“按 0.5λ 设远场范围”。

② 流场 / 模态
   用 ① 的 2D z 平面快照：p、p′、rho、u、v、|U|、ω_z、|S|、
   Q(2D)、T；时均/RMS/TKE；σ 高斯平滑保留固体掩膜。
   POD / SPOD / DMD / SPOD-MPT（联合 [rho,rho*u,rho*v,p]），
   模态实部/虚部/幅值/相位、能量谱/λ(f)/|λ|(f)。
   导出流场 CSV、模态谱 CSV、当前图 PNG。

③ 切片分析（独立 PyFRSlice 全部功能）
   任意 X / Y / Z 平面；位置、厚度 ±h、显示范围、聚焦/全区域、
   屏蔽腔外固体；3D-IDW / 线性 / 最近；nx×ny；σ 平滑；并行进程。
   瞬时场：p、p′、rho、u、v、w、|U|、T、Mach、ω_x/y/z、|ω|、
           |S|、Q；色图（双极/蓝橙/…）、等比例、色标。
   统计量：TKE、u/v/w 均值与 RMS、p_mean/p_rms。
   模态：POD / SPOD / DMD，模态 + 谱，模态 CSV/谱 CSV。
   动画：瞬时序列 / POD 重构 / DMD 重构 / SPOD 带通重构；
         多选模态或频率、每频前 N 阶、±邻带、叠加时均；
         播放/暂停/上一帧/下一帧/循环/fps/GIF。
   Howe：P11/P12/P21/P22/P1/P2/PH/Ω0；总压 f0 或 SPOD p 模态；
         四项积分、∫P⁺/∫P⁻/∫|P|/R。
   导出：当前图 PNG、当前场 CSV、原始点 VTU、模态 CSV、
         谱 CSV、Howe CSV、GIF、批量导出本目录（CSV/VTU）。
   说明：VTU 用原始 DG 解点；CSV/显示是规则网格。

④ MPT 分解
   维度 2D/3D；方法 密度源（快速）/ 完整线性（S_H+S_A）。
   数据源：原始流场 f0 DFT / SPOD 模态（仅 2D）。
   顶部边界：p_A=0 / 全 Neumann / 无反射 Sommerfeld /
   远场 Neumann + 入口 Dirichlet（文献）/ Liu & Gaitonde 开放空腔
   远场 ψ 线积分（仅 2D）。
   显示 p_A/p_H/p 的幅值、实部、相位、|p_A|/|p|，
   相位场 p_A(θ)/p_H(θ)/p(θ)；深度剖面 x=40 mm。
   3D 切片 x/y/z、色标 min/max、屏蔽腔外固体、VTU/剖面 CSV/
   相位 PNG-GIF；“流场谱峰”自动填 f0。

⑤ 口部耦合
   2D/3D；相位同步 |v̂(x)|+cosΔΦ(x)（Ho & Kim Fig.14）；
   质量流率 q_A/q_H、dm_A/dt、dm_H/dt、χ；流向积分；
   Fig.14 多频 f1/f2/f3（3×2 联图），参考 χ 可选总压/p_A；
   3D 展向平均；CSV/NPZ 导出。

⑥ Howe
   声压源：MPT-2D 密度源/完整线性、总压 f0、COMSOL（p 求 u_a
   或直接用 u,v）；展向宽 [mm]；3D 展向平均；切片平滑 [mm]。
   COMSOL：平滑 [mm]、自动/手动对齐 (dx,dy,缩放)。
   显示 P_H/P11..P22/|P_H|/p_a/u_a/ω′/Ω0；显示平滑。
   瞬时 P(t)：相位滑杆、播放/暂停、fps、步长；查询点 x,y
   打印 P11..PH/Ω0/ω′/p_a/u_a/v_a；分区 CSV。
   信息栏：∫P⁺、∫P⁻、∫|P|、R、主导项。

⑦ 反馈 / α
   一键 κ→γ→α→边缘力。参数 U∞、c、L、D、f_e、n、δ；
   场 ω_z/v、方法 f0 复幅值/DMD、x0/x1、rank、3D 展向平均。
   κ 来源：模态法（推荐）/ q_H 相位（自动）；
   参考相位：唇口 u_a / 唇口 p_A / 腔底 p_A / 唇口总压；
   可扣 ωD/c。
   输出模态幅值/相位、γ_cum(x)、α 预算（φ_rec、φ_form、
   α_edge、α_emit、α_eff、闭合残差）、F(t)/χ(t)、φ_Fχ、φ_Fω。
   导出反馈 NPZ、α CSV、κ 模态 NPZ。

⑧ 测点 / 探针（独立 ProbeGUI 全部功能）
   读 probe CSV（自动识别表头，按 (x,y,z) 分组）；
   多测点勾选、分格/叠图；时间范围（全段/前后 50%/峰值±20 ms）。
   时序、Welch PSD（窗、分块、重叠、校正、补零、dB/线性、
   对数/线性频率轴、峰标注）、SPL（1/3 倍频程、A 计权、
   总级/带限级）、Morlet 小波时频（对数频率、峰值脊线、
   dB/线性）、坐标范围应用/取当前/清空。
   导出当前图 PNG、当前页 CSV。

⑨ 壁面压力（独立 PyFRWall 全部功能）
   读 wall-p.h5（活文件自动快照）；统计 f0（0=自动谱峰）、
   频带列表；p_rms、p_rms dB、p_mean、m1..m6、amp、phase、
   region；六个平面共享色标；单击选点。
   点时程、Welch PSD（窗/分块/重叠/校正/补零/上限）、
   STFT 时频；瞬时动画（区域、fps、循环、滑杆、GIF）。
   导出当前图 PNG、壁面点表 CSV、点时程 CSV、壁面 VTU。

⑩ 动力学模型（独立 PyFRModel 全部功能）
   两端口 + 延迟：稳定性/根轨迹、扫描 U、时域/极限环
   （目标 p_rms、加性/乘性噪声、seed、β_s 标定）、
   涡—边缘相位、参数提取（导入 Alpha NPZ/手工/回填）。
   文献双振子（JFM 2021）：本征值、B(L) 分岔、U–L 稳定性图。
   Liu f_np 复现（D=120 mm）：逐模态预设、f_np(U) 曲线、γ_np。
   导出模型 NPZ、当前图 PNG。

⑪ 导出
   当前图 PNG、MPT NPZ/切片 CSV/VTU/剖面/相位序列/相位 GIF、
   Howe NPZ/积分 CSV、耦合 CSV/NPZ、反馈 NPZ、α CSV、κ NPZ、
   流场 CSV、模态谱 CSV、综合报告 TXT。
   切片：当前图 PNG/当前场 CSV/原始点 VTU/动画 GIF。
   探针：当前图 PNG/当前页 CSV。
   壁面：当前图 PNG/点表 CSV/点时程 CSV/VTU。
   模型：结果 NPZ/当前图 PNG。
   Tecplot ASCII（I×J BLOCK，ORDERED，可 σ 高斯平滑）：
     流场、MPT 切片（含 S_H/S_A）、Howe、POD/SPOD/DMD 模态、
     口部 q_A/q_H 的 x–θ 图。无效点写 0，末列 valid 供
     Value Blanking。


三、运行与自检
--------------
  python suite_app.py
  python suite_app.py --sol 解.pyfrs --mesh 网格.pyfrm
  python suite_app.py --selftest
        Howe + MPT2D + MPT3D + 完整线性 + Alpha + 动力学模型
  python suite_app.py --uitest
        页签/关键控件/回调齐全性检查（不读大数据）
  python suite_app.py --engine-test
        独立计算进程（合成 Fig14）
  python suite_app.py --slice-test --sol 解.pyfrs --mesh 网格.pyfrm
        切片页多进程池（读 2 个快照，60×60）
  python suite_app.py --smoke --sol 解.pyfrs --mesh 网格.pyfrm
        真实数据小网格冒烟（2D/3D/MPT/Howe/反馈）

窗口版：
  PyFRSuite.exe --selftest   → SUITE_selftest.log
  PyFRSuite.exe --uitest     → SUITE_features.log
  PyFRSuite.exe --slice-test ... → SUITE_slice.log
  PyFRSuite.exe --smoke ...  → SUITE_smoke.log
异常：SUITE_error.log（exe 旁）


四、打包
--------
  cd 分析程序\Suite
  python -m PyInstaller --noconfirm PyFRSuite.spec
  copy dist\PyFRSuite.exe .
onefile 启动会把约 550 MB 解压到 %TEMP%\_MEI*；C: 空间不足会
启动失败。spec 的 hiddenimports 已包含 slice_core、suite_pages_extra、
probe_gui、wall_gui、model_core。


五、说明
--------
· 单频 f0 的线性频域结果；谐波需改 f0 另算。
· MPT-2D/3D 都支持密度源和完整线性。
· MPT SPOD-MPT 目前 2D；切片模态/动画支持任意 X/Y/Z。
· 动力学模型是集中参数/单模态，给频率/相位/增长率/定性幅值，
  不替代 Howe/MPT/LES 的定量声压。
· 8 个快照只能验证流程；定量结论请用完整时间序列。
