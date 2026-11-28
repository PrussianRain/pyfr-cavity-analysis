压力分解 MPT（Doak 动量势，线性频域）
================================================
2026-11-04

位置
----
.\MPT\
  二维快速版
    mpt_gui.py        图形界面（z 平面）
    mpt_core.py       核心（PyFR 读取 + 2D MPT + 验证）
    PyFRMPT.spec / PyFRMPT.exe
  三维完整空间版
    mpt3d_gui.py      图形界面（3D 盒子 + 任意切片）
    mpt3d_core.py     核心（3D 体积提取 + 3D DFT + 3D Poisson）
    PyFRMPT3D.spec / PyFRMPT3D.exe
  README.txt          本文件

三维版与二维版方法相同（线性频域 Doak MPT），区别只是空间：
二维在 z 平面解 2D Poisson；三维在 x/y/z 盒子里解 3D Poisson，能看
展向变化和三维声模态。三维 Poisson 用矩阵自由 BiCGSTAB + Jacobi
预条件（直接解在 3D 的 fill-in 太大）。

运行
----
  python mpt_gui.py
  python mpt_gui.py --sol 解.pyfrs --mesh 网格.pyfrm
  python mpt_gui.py --selftest      无界面自检

依赖：numpy、scipy、h5py、matplotlib、tkinter。


一、方法：线性频域 Doak MPT
----------------------------
Doak 动量势理论把动量密度分成有旋和无旋两部分：

    ρ u = B − ∇ψ,        ∇·B = 0
    ∇²ψ = ∂ρ/∂t

频域（单频 f0，复幅值）下：

    ∇²ψ̂ = i ω ρ̂
    p̂_A = i ω ψ̂                （声学压力）
    p̂_H = p̂ − p̂_A              （水动力压力）

推导：不可压/无旋水动力部分没有密度脉动，ψ̂≈0，p̂_A≈0，压力全部留在
p̂_H；四分之一波声模态的密度脉动给出 p̂_A。因此它能把“剪切层涡压”
和“腔内声压”分开。

与 Ho & Kim (2021) 的关系：
  · 他们用的是完整 Doak MPT（含线性/非线性源项 S_H、S_A，并忽略熵分量）；
  · 本程序是其**线性频域版本**：默认只保留密度源项，解一次 Poisson；
    2D 也可选“完整线性（S_H+S_A）”，把 3D 源项令 ∂/∂z=0、B_z=0 后
    解 ψ̂、ψ̂_A、S_H、S_A、p_A、p_H。低 Mach、单频主导的腔体声场下
    这是合理近似；宽带/强非线性/熵源不在模型内。
  · 本程序也不做 Howe 的 P_H 四项；它只做压力分解。

边界条件
  · 界面默认：顶部（y 最大）无反射（Sommerfeld），
    其余外边界和固体壁面为 Neumann（声硬壁）；
  · 也可选顶部 p_A=0（近似口部压力释放）；
  · “无反射（Sommerfeld）”：顶部改为
        ∂p_A/∂n + i k p_A = 0,  k = ω/c0
    2D 用顶部单侧差分 Robin 行，3D 用顶部 Robin 行；其余壁面仍
    Neumann。它是一阶吸收边界，斜入射/强散射时仍有少量反射；
  · “远场 Neumann + 入口 Dirichlet（文献）”：物面/远场 Neumann，
    入口面 ψ=0；这是韩帅斌等/相关 MPT 文献的设置。注意它要求入口
    与远场之间有合适的无反射流动/海绵层；只有 2D 切片、没有入口
    sponge 时可能过约束，p_A 会偏大，宜作对照而不是默认；
  · “Liu & Gaitonde 开放空腔（远场 ψ 积分）”：开放空腔，左/上/右
    远场 B'≈0，沿边界积分 ψ=-∫[(ρu)'dx+(ρv)'dy] 给 Dirichlet 值；
    物面 Neumann；ψ_A 的远场值取 ψ。仅 2D，且要求边界确实在远场
    （有旋脉动已衰减到很小）；sponge 区不要纳入 Poisson 域；
  · “全 Neumann（封闭）”只适合封闭腔对比；开口腔不要用（会改变
    声模态和幅值）；全 Neumann 解只到常数，求解时钉在离壁面最远的
    内部点（不再钉 row-major 第一个流体点，避免腔底左下角伪值）；
  · 顶部边界应放在口部附近或之上；若放得太远（例如 y=+0.5 m），
    顶部 Dirichlet 会强迫一个不真实的压力节点。本算例建议
    y max = 0..+20 mm；需要保留大域时用无反射边界而不是远场 Dirichlet。


二、流场数据
------------
1. 选一个 .pyfrs；程序按 mesh-uuid 自动找 .pyfrm。
2. 在 z=const 取厚度 h 的薄层，插值到 nx×ny 规则网格
   （3D-IDW / 线性 / 最近；默认 3D-IDW + 腔外固体屏蔽）。
3. 对同目录所有 .pyfrs：
     均值 u,v,p,ρ
     f0 复幅值 û,v̂,p̂,ρ̂（Hann 窗，实际 tcurr）
4. 默认范围与 slice 的“聚焦腔体”一致：
     x −10..90 mm、y −130..10 mm；400×400 约 0.25×0.35 mm。
   顶部 y=+10 mm 是 Dirichlet 边界；口部在 y=0。
5. 多文件用进程池并行（自动核数/内存）；快照读入后缓存，改 f0 不重读
   （切面/网格变了才重读）。


三、界面怎么用
--------------
1. 『1. 流场数据』：选 .pyfrs，自动找 .pyfrm → 读取流场。
2. 『2. 切面与网格』：z 位置、厚度、nx/ny、插值、x/y 范围；
   默认聚焦腔体；下方显示网格间距。
3. 『3. MPT 设置』：
   · f0：实际锁频；也可点“流场谱峰”；
   · c0：声速；ρ0：密度（现在只用于记录/参考）；
   · 顶部边界：默认 p_A=0（开口）。
4. 『4. 计算』：计算 MPT。右下角进度条分三阶段：
     读取快照（n/N）→ DFT 均值/复幅值（N/N）→ 解 Poisson；
   「取消」只对读取阶段有效。
5. 显示下拉：
     |p_A|、|p_H|、|p|、p_A 实部、p_H 实部、p 实部、
     p_A 相位、p_H 相位、|p_A|/|p|、p_A(θ)、p_H(θ)、p(θ)
   相位图会屏蔽 |p|<2% 的噪声点；色标可手填或自动。
   『相位 θ』滑杆用于 p_A(θ)/p_H(θ)/p(θ)：p(θ)=Re(p̂ e^{iθ})，
   θ=0 对应 DFT 时间原点（与 Howe 工具一致）。
6. 『深度剖面』页：腔底中线 x=40 mm 的 |p_A|、|p_H|、|p| 随 y 的剖面；
   信息栏给出节点/腹点位置。
7. 导出：PNG、CSV（x_m/y_m + 全部场）、VTU、Tecplot ASCII（.dat，
   FETRIANGLE，含全部场）、NPZ、剖面 CSV。
8. 『导出相位序列』：一个周期分 N 个相位（默认 8，2–72），输出
     phase_series.npz：theta_deg + pa/ph/p 的 [N,ny,nx]（或 [N,ny,nx,nz]）
     phase_XXX.png：当前切片/显示场的逐相位图
     phase_series.gif：上述帧的动画
   这是**单频 f0 的谐波重建**（Ho & Kim 2021 的 |P|cos(Φ−Φ0) 同样做法），
   不含 2f0 以上谐波和湍流瞬时成分；要看完整瞬时场需时域逐相位 MPT。
9. 『5. 相位同步』（Ho & Kim 2021 Fig. 14 的做法）：沿口部 y≈0 取
   竖向速度 f0 复幅值 v̂(x)（默认展向平均），与腔底平均声压 χ 比较
        ΔΦ(x) = arg[v̂(x)] − arg[χ]
   输出两个联图：上 |v̂(x)|，下 cosΔΦ(x)（>0 同相/声场驱动，
   <0 反相）。参考 χ 可选腔底 p_A（默认）或腔底总压 p。
   图下信息栏给出腔口 cos 均值、cos>0.5 的占比、|v̂| 峰位置；
   『导出 CSV』写 x_mm,v_abs,v_phase_deg,dphi_deg,cos_dphi。
   计算 MPT 后会自动算一次；改了口部 y/参考后点『计算/更新』。
10. 『6. 口部质量流率』（Ho & Kim 2021 Fig. 13）：在口部平面分解
        ρv = B_y − ∂ψ/∂y
        q_A = −∂ψ/∂y        （声学/无旋部分）
        q_H = B_y = ρv + ∂ψ/∂y  （水动力/有旋部分）
    给出 ṁ_A=∫q_A dx（二维为单位展向 kg/(m·s)；三维再乘 z 展向，
    单位 kg/s）、ṁ_H、两者相位，以及 dm_A/dt 与腔底 χ 的相位差/相关。
    『口部通量』页：上两张 x–θ 云图（q_A、q_H 随相位），下为
    dm_A/dt、dm_H/dt、χ 的归一化时程，用来看 Ho & Kim Eq.(3.10) 的
    “dm_A/dt ∝ χ”是否成立。计算 MPT 后自动更新；『导出 NPZ』给
    theta_deg、x_mm、qA_map、qH_map、qA_hat、qH_hat、m_a、m_h、chi。
11. 『Q 相位 / 对流』页（Ho & Kim 2021 Fig. 16 的信息）：基频下用
    Q≈−∇²p_H/(2ρ0) 构造复 Q，沿选定 y 线计算 Q 与 −∇²p_H 的相位。
    相位以腔口上游角 x=0 为 0，线性拟合只用 0..腔口长度 L 这一段
    （不再把 x<0 的上游段算进去）；斜率给 Uc=2πf0/|dΦ/dx| 和对流
    波长，填 U∞ 可给 k=Uc/U∞。可导出 CSV
    （x_mm, phase_Q_deg, phase_neg_lap_deg, q_abs, lap_abs）。


三维版怎么用（PyFRMPT3D.exe / mpt3d_gui.py）
------------------------------------------
1. 选 .pyfrs/.pyfrm → 读取流场。
2. 『2. 三维盒子与网格』：
     x −10..90 mm，y −130..10 mm，z 0..60 mm（默认聚焦腔体）；
     nx×ny×nz 默认 120×120×40（约 0.84×1.17×1.5 mm）。
3. f0、c0、顶部边界（默认 p_A=0）→ 计算 MPT 3D。
   进度条：读取快照 → DFT（逐快照计数）→ 各次 Poisson 的
   BiCGSTAB 迭代数；完整线性依次显示 ψ、ψ_A、S_H/S_A、p_A、p_H。
4. 『切片云图』：切片选 z（x–y）/ y（x–z）/ x（z–y），填位置或点
   “中间”；显示 |p_A|、|p_H|、|p|、实部、相位、|p_A|/|p|、
   p_A(θ)/p_H(θ)/p(θ)。
   『相位 θ』滑杆给出 Re(p̂ e^{iθ})，即一个周期内该相位的瞬时谐波场。
5. 『深度剖面』：x=40 mm、z=中面的幅值剖面。
6. 『导出相位序列』：N 个相位（默认 8）→
     phase_series.npz：theta_deg + pa/ph/p 的 [N,ny,nx,nz]
     phase_XXX.png + phase_series.gif：当前切片/显示场的逐相位动画
   注意是单频 f0 的谐波重建；谐波 2f0/3f0 需把 f0 改成对应频率另算。
7. 『5. 相位同步』页（Ho & Kim 2021 Fig. 14）：沿口部 y≈0 的展向平均
   v̂(x) 与腔底平均 χ 的相位差，画 |v̂(x)| 和 cosΔΦ(x)；
   cos>0 表示该处剪切层受声场驱动/锁相。默认 χ 用腔底 p_A，
   可切总压；计算 MPT 后自动更新，『导出 CSV』给逐 x 数据。
8. 『Fig.14 多频』页（Ho & Kim 2021 Fig. 14 的 f1/f2/f3 版）：
   左栏第 7 节填 f1/f2/f3（可点“按 f0 谐波填充”），选口部 y、
   展向平均、参考 χ（腔底总压 p 快 / 腔底 p_A 逐频 MPT 慢）。
   点“计算/更新”后画 3×2 联图：
     左列 |v̂(x_s,f_i)|，右列 cos(Φ_v−Φ_χ)(x_s)；
     x_s=x/L，0..1；cos>0 同相/声场驱动，cos<0 反相。
   这是**多频**版本；单频页仍保留。『导出 CSV』给
   f_Hz,x_over_L,v_abs,v_phase_deg,dphi_deg,cos_dphi。
9. 『6. 口部质量流率』（Fig. 13）：口部平面 q_A=−∂ψ/∂y（声学）、
   q_H=B_y=ρv+∂ψ/∂y（水动力）；『口部通量』页画 x–θ 云图与
   dm_A/dt、dm_H/dt、χ 的归一化时程，检验 dm_A/dt ∝ χ。
   导出 NPZ（theta_deg、x_mm、qA_map、qH_map、qA_hat、qH_hat、
   m_a、m_h、chi）。
10. 导出：PNG、切片 CSV、3D 点云 VTU（ParaView 可开）、NPZ、
   剖面 CSV。

完整线性 MPT（新，2026-11-04；2D 支持 2026-11-11）
  · 2D 版 mpt_gui 的方法下拉也可选『完整线性（S_H+S_A）』：
    令 ∂/∂z=0、B_z=0，其余步骤与 3D 相同。
  · 3D 版方法下拉选『完整线性（S_H+S_A）』：
      1. ψ̂: ∇²ψ = iωρ̂；ψ̂_A: ∇²ψ_A = iω p̂/c²
      2. B̄ = mean(ρu)，B̂ = (ρu)_hat + ∇ψ̂
      3. S_H = Unnikrishnan & Gaitonde (2020) Eq.(B.1)
         S_A = Eq.(B.2)（含平均流对流/折射）
      4. ∇²p_H = S_H，∇²p_A = S_A
  · 与“密度源（快速）”相比：p_A 含平均流项，8 快照示例差约 6.5%；
    p_H 对边界/平均场敏感，宜定性看。
  · 合成验证（纯声场）：p_A 恢复 5.9e-4，p_H 泄漏 0，
    p_A+p_H−p 残差 1.1e-4。
  · 8 快照（Δf=500 Hz）不是收敛单频，源项梯度噪声大，残差可达
    ~1.4，不能当物理结论；346 快照需重算后再判断。
  · 非线性 S_NLH/S_NLA/S_NLMIX 尚未实现。论文 Fig. 25 的量级：
    一阶源比二阶大一个量级以上；S_NLA 对 p_A 无可察觉影响，
    S_NLH 对 p_H 有可见贡献，S_NLMIX 较小。对单频 f0，非线性项
    主要产生 DC/2f；若要做谐波/饱和，再升级时域逐快照版本。

并行度（2026-11-10）：
  · 读 .pyfrs + 3D 插值：ProcessPoolExecutor，每个进程一个快照；
    auto_nproc 按 CPU/内存自动定进程数，Windows 下最多 61
    （ProcessPoolExecutor 硬限制）；可用环境变量 PYFR_MPT_NPROC=N
    强制指定，但也会被夹到 61。
  · DFT：单遍按快照分块，用线程并行（NumPy 大数组释放 GIL）；
    默认 min(CPU,32) 线程，可用 PYFR_MPT_DFT_THREADS=N 覆盖。
    1 TB 内存机器可放心设 32/64。
  · 3D Poisson / 完整线性：仍串行（SciPy BiCGSTAB）。

三维注意事项：
  · Poisson 用矩阵自由 BiCGSTAB + Jacobi（直接解在 3D 的 fill-in
    太大）；网格越大、迭代越久。
  · 内存约为 快照数 × 5 场 × nx·ny·nz × 4 B；346 个快照、
    120×120×40 约 4 GB。
  · 仍是线性频域 MPT（密度源），不含 Ho & Kim 完整 MPT 的非线性
    源项 S_H/S_A；空间是完整三维。
  · 顶部边界放在口部附近（y=0..+20 mm）；盒子不要包含过多固体。
  · 3D 合成验证：声压恢复 8.6e-5、水动力压力 1.7e-4、纯水动力泄漏 0。
    8 快照 80×80×24：声能占比 0.13，与二维版（0.125）接近。
  · 自检：PyFRMPT3D.exe --selftest → MPT3D_selftest.log。


四、结果怎么读
--------------
· |p_A| 应在腔内呈深度驻波：腔底腹点、口部附近节点；沿 x 近似均匀。
· |p_H| 集中在口部剪切层、下游角点和分离区；这是涡压。
· 声能占比 = ∫|p_A|²/∫|p|²：衡量总压里有多少是声的。
  若这个比例很小，说明总压主要被水动力压力占据——这也解释了为什么
  直接用“总压 f0 分量”做 Howe 会被污染。
· 节点/腹点位置：信息栏给出；四分之一波应在腔底为腹点、口部附近为节点。
· 如果 |p_A| 在腔内不是驻波、或沿 x 剧烈变化，检查：
    - 顶部边界位置是否合理；
    - f0 是否真的是该声模态；
    - 网格范围是否把口部/腔底切掉；
    - 声速 c0 是否对。

注意：本程序输出的是“线性频域 MPT 的声/水动力压力”，不是完整
Doak MPT。绝对幅值来自流场总压的 f0 分量；没有额外的声学标定。
位相基准是 DFT 的时间原点，和 Howe 工具一致。


五、已验证
----------
mpt_core.py --selftest（合成场）：
  · 四分之一波声压 + 局部水动力压力：
      声压恢复相对误差 1.1e-5
      水动力压力恢复相对误差 2.1e-5
  · 纯水动力场（ρ̂=0）：p_A 泄漏 0
  · 顶部 Dirichlet / Neumann 边界均验证；Neumann 封闭腔仅作对比。

8 快照示例（仅验证流程，Δf=500 Hz）：
  · N=8，f0=554.9 Hz，|p|max=55 Pa，|p_A|max=2.98 Pa，
    |p_H|max=54.9 Pa，声能占比 0.125；
  · 剖面节点 y≈+10 mm、腹点 y≈−119 mm，符合四分之一波趋势；
  · 计算约 37 s（160×160）。
（8 快照不能作为物理结论。）


六、打包
--------
  cd 分析程序\MPT
  python -m PyInstaller --noconfirm PyFRMPT.spec
  copy dist\PyFRMPT.exe .
onefile 启动会在 %TEMP% 解压约 550 MB；C: 空间不足会启动失败。
窗口版自检：PyFRMPT.exe --selftest；结果写到 exe 旁 MPT_selftest.log，
异常写到 MPT_error.log。


七、限制
--------
· 线性频域：只保留密度源项；不含熵源、非线性源项、宽带；
· 二维 z 平面 + 展向均匀假设；三维声场需要逐 z 分解或三维 Poisson；
· 顶部 Dirichlet 是开口的近似；远场辐射/反射未建模；
· 声速取常数；平均流对声传播的影响未包含（低频/低 Mach 近似）；
· 网格 0.25–0.5 mm；Poisson 在流体掩膜上解，固体壁面为 Neumann；
· 单频；多频/谐波需要分别计算。
