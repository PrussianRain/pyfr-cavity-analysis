深腔流声耦合动力学模型（独立版）
================================================
2026-11-05

位置
----
.\Model\
  model_gui.py     图形界面（入口）
  model_core.py    计算核心（两套模型 + 自检）
  PyFRModel.spec   PyInstaller 打包配置
  PyFRModel.exe    打包后的单文件程序（构建后出现）
  README.txt       本文件

参考
----
C. Bourquard, A. Faure-Beaulieu & N. Noiray,
“Whistling of deep cavities subject to turbulent grazing flow:
 intermittently unstable aeroacoustic feedback”,
J. Fluid Mech. 909 (2021) A19, doi:10.1017/jfm.2020.984.

本模块不依赖 Howe/MPT/Alpha 的运行时文件；只复用它们的导出结果
（Alpha NPZ）做参数提取。


一、两套模型
------------
A. 文献双振子（“文献双振子”页）
   腔体导纳
       A(s) = rho*c*uhat/phat = -gamma*s/(s^2+2*alpha*s+omega_a^2)
   口部剪切层阻抗
       Z(s) = phat/(rho*c*uhat)
            = n*(s^2+2*m*s+omega_l^2)/(s^2+2*d*s+omega_r^2)
   消去 u：
       u'' + 2*alpha*u' + omega_a^2*u = -gamma*p'
       p'' + 2*beta*p' + omega_r^2*p = mu*u' + sigma*u
   beta=(2d+n*gamma)/2, mu=2n(m-alpha), sigma=n(omega_l^2-omega_a^2)。
   非线性：dW/U=d1+d2|p|，mWM^3/c=m1+m3p^2，得到超临界 Hopf、
   极限环和噪声间歇。参数 n0,d1,d2,m1,m3,Stl,Str 取自文献。
   这套模型能定量复现文献的稳定性边界、频率和 B≈150 Pa。

   U=74 m/s, L=250 mm, W=30 mm, c=345 m/s, mode=3, alpha=40 时：
       f≈987.6 Hz, growth≈+27.8 1/s, B≈120 Pa
   与文献图 7/10/11 一致，可作为程序正确性的基准。

B. 两端口 + 延迟（主模型，第 2–4 页）
   腔体（高 Q 受迫振子，储能 + 阻抗相位）：
       p'' + (omega_e/Q)*p' + omega_e^2*p = S_e(t)
   剪切层（Stuart-Landau / van der Pol 非线性放大器）：
       a' = [sigma_s + i*omega_s - beta_s*|a|^2]*a + S_r(t)
   唇口感受性端口：
       S_r = K_r*omega_e*p(t-tau_r)/(rho*c)*exp(i*phi_r)
   边缘散射端口：
       S_e = rho*c*omega_e^2*K_e*a(t-tau_e)*exp(i*phi_e)
             （勾“边缘源 ∝ da/dt”时多一个 i*omega/omega_e，即 +90°）
   其中
       tau_e = L/(kappa*Uinf)     涡对流（Rossiter 的 kappa）
       tau_r = L/c                边缘→唇口的声传播/感受性延迟
       G = K_e*K_r                环路增益
   线性化闭环：
       (omega_e^2-lam^2+i*lam*omega_e/Q)*(lam-sigma_s-i*omega_s)
         = (G/2)*omega_e^3*(lam/omega_e)^q
           *exp(i*(phi_r+phi_e))*exp(-lam*(tau_e+tau_r))
   lam=growth+i*omega 的复根给出频率牵引、增长率和锁频窗口。
   因子 1/2 来自“实源 p 驱动复幅值 a”的半个傅里叶分量；已用
   4x4 实矩阵本征值校验。

   相位预算：
       phi_extra = phi_c + phi_s + phi_r + phi_e + q*pi/2
       phi_extra - omega*(tau_e+tau_r) = 2*pi*n
       alpha = wrap(-phi_extra/2/pi) = n - R_d (mod 1)
       R_d = f*(tau_e+tau_r),  gamma = n/R_d - 1
   所以 alpha 不是经验常数，而是
       腔体阻抗相位 + 剪切层相位 + 两个端口相位
   在锁定频率上的等效分数相位；gamma 是同一件事的失谐写法。
   高 Q 时腔体相位斜率大，频率被“拉”在 f_e 附近；低 Q/远离
   共振时其它分支可能先失稳（程序的分支图会显示）。


二、页面与操作
--------------
1) 稳定性/根轨迹
   左栏设 U∞、c、L、W、rho、f_e、Q、kappa、St_s、模态阶数，
   以及 sigma_s、beta_s、K_e、G(auto/值)、epsilon、phi_r、phi_e、
   分支 n。
   点“线性根/稳定性”：
     · 左图：闭环复本征值（Re vs f），星为主根；
     · 右图：所有相位分支的 f–G_crit，星为当前分支；
     · 信息栏：G/G_crit、根 f/growth、phi_extra、alpha、R_d、n、gamma。
   G=auto 时取当前分支 G_crit*(1+epsilon)；默认选临界增益最低的
   分支（最先失稳的模态）。指定“分支 n”时只在该 Rossiter 模内选。

2) 锁频与 alpha
   点“扫描 U”（左栏第 3 节给 U 范围/点数）：
     · 左上：所有相位分支 f(U)，颜色=Rossiter n，星=当前根；
     · 右上：alpha(U)，折到 ±0.5；星=当前 alpha；
     · 左下：gamma(U)；右下：当前根的环路相位预算柱状图。
   注意：不同 n 的分支会在 U 上交叉/跳变，这是多模态竞争；
   不是数值错误。要看单一分支，先在第 1 页选 n，再扫描。

3) 时域/极限环
   设 T、dt、目标 p_rms、加性噪声、sigma_s 乘性噪声、seed。
   勾“按目标幅值标定 beta_s”：由目标 p_rms 和线性模态增长
   反推饱和系数，并用接近极限环的初值出发，避免长瞬态。
   输出：p(t)+包络、PSD（标 f_e 与模型 f）、|a|(t)。
   无噪声时是确定性极限环；有噪声时可见幅值调制/间歇。

4) 涡—边缘相位
   设 t_c（最近距离时刻）、U_c、h、涡宽、是否 dF/dt：
     · 距离–时间；
     · 边缘力 F~Gamma 与 dF/dt；
     · 腔体滤波后的 p_far；
     · 标出 t_c 与 p_far 峰。
   这是“最近距离 ≠ 辐射峰”的最小模型：
       t_peak - t_c ≈ (90°(取导数) + phi_cavity)/(2*pi*f)
   腔体相位和导数相位共同造成延迟，不需要涡撞击瞬间发声。

5) 参数提取
   可“导入 Alpha NPZ…”（Alpha 的 alpha_f*.npz / kappa 模态 NPZ），
   也可手工填 f0、U∞、L、kappa、f_e、Q，点“计算提取参数”：
       f_a=1/(tau_c+tau_a), R_d=f0/f_a, n=round(R_d),
       gamma=n/R_d-1, alpha=n-R_d
   同时列出 Alpha 的 alpha_edge/alpha_eff/phi_rec/phi_form 作对照。
   “把提取值填入模型”把 U/L/f_e/kappa/Q/n 写回左栏。

6) 文献双振子
   默认 U=74, L=250, W=30, c=345, mode=3, alpha=40。
   点“计算文献图”：本征值、B(L) 分岔、U–L 稳定性图。
   可改 alpha（=omega_a/2Q）看 Q 对稳定边界的影响。

7) Liu f_np 复现（D=120 mm）
   固定：L=80 mm, W=80 mm, f_e=585 Hz, kappa=0.61, c=340.3。
   逐模态参数表（Q, St_s, phi_r=phi_e）已内置；按当前 U 自动取
   n_p=round(R_d)。
   · “载入当前 U 的模态参数”：把对应 n_p 的 Q/St/phi 和固定值
     写回左栏，之后可点“线性根/稳定性”看该点；
   · “计算 f_np(U) 曲线”：扫 U=14–30 m/s，画 Liu Eq.(14) 的
     f_np(U) 与延迟模型极限环频率，并画 gamma_np(U)。
   全段 max|err| ~0.8%；模态切换处两者一起锯齿跳变。
   参数是逐模态拟合值，Q 为有效阻尼（7.6–10），不要把 Q 当纯声学 Q。

8) 说明
   公式、参数、alpha 读法、噪声间歇条件。


三、参数怎么取
--------------
f_e：未耦合腔体声共振（腔底谱峰/实验/几何），不要用耦合后的音调。
Q  ：腔体品质因数；高 Q 深腔取 100–300。Q 低时 487 Hz 分支可能
     比 555 Hz 增长快，程序会如实显示。
kappa：用 Alpha 模块的模态 kappa（omega_z/v 的 DMD 或 f0 复幅值）。
sigma_s：剪切层线性增长率，负值（线性稳定）；由锁频窗口/增长率标定。
beta_s：饱和系数；勾“按目标幅值标定”后由目标 p_rms 反推。
G  ：环路增益；auto 时取 G_crit*(1+epsilon)，epsilon 控制离阈值多远。
phi_r, phi_e：由 Alpha 的 phi_rec / 边缘力相位或实验标定。

Liu f_np 复现页的逐模态参数（D=120 mm, L=80, W=80, f_e=585,
kappa=0.61）：
   n_p=3: Q=7.5704, St_s=1.8725, phi=6.782 deg
   n_p=4: Q=10.000, St_s=2.4314, phi=14.220 deg
   n_p=5: Q=10.000, St_s=3.0327, phi=18.308 deg
   n_p=6: Q=10.000, St_s=3.5260, phi=58.930 deg
phi_r=phi_e=phi；Q 为有效阻尼，不是纯声学 Q。这套参数只对
上述固定值有效；改 f_e/L/kappa 需重新拟合。
tau_e, tau_r：默认 L/(kappa*U∞) 与 L/c；这是 Rossiter 的
     “对流 + 声传播”两个延迟，不要把它们合成一个可调延迟。

注意：两端口模型是集中参数/单模态模型，幅值单位靠 K_e、beta_s
标定；它给的是频率、相位、增长率和定性的幅值趋势，不是定量声压
预测。定量声压/声功率仍用 Howe/MPT 或 LES。


四、alpha 的读法
----------------
模型 alpha = n - R_d 是锁频后的分数相位；Alpha 的 alpha_edge 是
q_H 账本（唇口 + 对流非均匀）。两者不必相等：
  · alpha_edge 只含“唇口+形成”；
  · alpha_model 还含腔体阻抗相位和边缘散射相位。
比较两者可以回答“腔体储能/阻抗贡献了多少 alpha”。
高 Q、锁频窗口内 alpha 非零；窗口外应趋于 0（或换分支）。


五、噪声与间歇
--------------
时域页的加性噪声和 sigma_s 乘性噪声对应文献的 xi 与 chi。
当 |sigma_s/sigma_noise|~O(1) 且 |sigma_s*tau_noise|~O(1) 时会出现
间歇：p 的 PDF 有中心峰（间歇安静）或重尾（阵发高幅）。
文献的双振子页也支持同样的噪声机制（核心函数 paper_simulate）。


六、自检
--------
  python model_core.py --selftest
  python model_gui.py --selftest
自检内容：
  · 文献本征值 f=987.6 Hz, growth=27.8；B≈120 Pa；
  · 无耦合腔体根；
  · 临界增益分支与 alpha/gamma 自洽；
  · 闭环根满足特征方程；
  · 相位预算 alpha 与 n-R_d 一致；
  · 时域标定 p_rms≈120 Pa；
  · 涡—边缘辐射峰晚于最近距离；
  · 衰减法 Q 估计。


七、打包
--------
  cd 分析程序\Model
  python -m PyInstaller --noconfirm --clean PyFRModel.spec
  copy dist\PyFRModel.exe .
2026-11-25 精简版：spec 里用 excludes 去掉了 PyQt/PySide/wx、
未使用的 matplotlib 后端、scipy 的 signal/io/ndimage/stats 等
子包，以及 pandas/numba/torch/vtk 等重型库；exe 约 61.5 MB
（旧版约 215 MB）。保留 PIL/fontTools，因为 TkAgg 显示和字体
管理需要；保留 scipy.optimize 实际依赖的 sparse/spatial/linalg/
special/fft。

onefile 仍会解压到临时目录。由于本机 C: 空间为 0，spec 里
runtime_tmpdir 固定为：
  .\Model\_runtime_tmp
启动前该目录必须存在；正常退出会自动清掉里面的 _MEI*。强杀
窗口会留下 _MEI*，确认没有 PyFRModel 进程后删掉即可。若要把
exe 移到别的机器/盘，请改 spec 的 runtime_tmpdir 或设回 None。

冻结版不使用 scipy.signal：hilbert / welch / 二阶腔体滤波都改成
纯 numpy 实现，避免 PyInstaller 下 “name 'obj' is not defined”。
日志写到 exe/脚本所在目录（用 sys.argv[0]），不写进 _MEI。


八、已知限制
------------
· 单频/窄带、单模态集中参数；不含空间模态形状。
· 两端口模型的 1/2 因子是复幅值约定；已用实矩阵校验。
· alpha 是分数相位，跨 n 分支会跳 1；比较时固定 n 或固定参考。
· 文献双振子的 alpha 是腔体声阻尼（rad/s），不是 Rossiter alpha；
  界面里分别标注，避免混淆。
· 时域标定 beta_s 只保证 p_rms 量级，不保证波形细节。
