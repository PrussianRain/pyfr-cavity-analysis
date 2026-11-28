# PyFR Cavity Analysis

**深腔流声耦合分析工具箱：PyFR iLES 后处理 + 低阶动力学模型**

A source-first, open-source toolkit for deep-cavity aeroacoustic analysis:
post-processing of PyFR high-order iLES data (slice, probe, wall pressure,
MPT, Howe, Alpha, Doak three-mode decomposition, integrated Suite) and a
low-order two-port delayed model for frequency pulling and mode competition.

> 这是研究代码，不是经过认证的工程软件。使用前请阅读 `LICENSE` 与
> `docs/DATA.md`；不要把实验数据、CFD 原始数据或个人路径提交到公开仓库。

## 1. 能做什么

| 方向 | 模块 | 入口 |
|---|---|---|
| PyFR 截面流场、POD/SPOD/DMD、动画 | `slice/` | `python slice/pyfr_slice_gui.py` |
| 探针时程、PSD、SPL、小波时频 | `probe/` | `python probe/probe_gui.py` |
| 壁面压力统计、云图、PSD、动画 | `wall/` | `python wall/wall_gui.py` |
| Doak MPT 压力分解（2D/3D） | `MPT/` | `python MPT/mpt_gui.py` / `mpt3d_gui.py` |
| Howe 涡声功率与四项分解 | `Howe/` | `python Howe/howe_gui.py` |
| Rossiter α 测量与相位预算 | `Alpha/` | `python Alpha/alpha_gui.py` |
| Doak 三模态 Helmholtz 分解（声/涡/热） | `Doak3M/` | `python Doak3M/doak_gui.py` |
| 两端口 + 延迟低阶模型、Q 扫描、模态竞争 | `Model/` | `python Model/model_gui.py` / `q_sweep_gui.py` |
| 11 页集成入口 | `Suite/` | `python Suite/suite_app.py` |

`Suite` 直接复用其他模块的 core，并保留独立的单模块 GUI；两者可以并存。

## 2. 快速开始

要求：Python 3.10–3.12（在 Windows 11 + Python 3.12 上测试），
`tkinter`（Windows 官方 Python 安装包自带；Linux 需 `python3-tk`）。

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python Suite\suite_app.py
```

单独运行某个模块：

```powershell
python Model\model_gui.py
python Model\q_sweep_gui.py
python slice\pyfr_slice_gui.py
python Howe\howe_gui.py
```

无界面自检：

```powershell
python scripts\run_selftests.py
```

## 3. 数据

本仓库是**纯源码发行版**，不包含任何原始数据或示例数据文件
（CSV / TXT / PNG / GIF 样本均已移除）：

- PyFR `.pyfrs` / `.pyfrm`；
- `wall-p.h5`；
- COMSOL 声场导出、探针 CSV、模型输出 CSV/图；
- `data/*.npz`、`data/*.dat`、`data/mpt_slice.csv` 等。

代码中保留参数预设（`CASE_LIU`、`CASE_CAVITY`、`DEPTH_TABLE`、
`LIU_MODE`、`LIU_EXP_D120` 等），用于默认自检和示例脚本；运行脚本会在本地
重新生成 CSV/PNG 输出。输入格式、字段含义和如何生成大文件见
`docs/DATA.md`。

## 4. 物理与模型

`Model` 使用两端口 + 延迟闭环：

- 腔体：`p'' + (ω_e/Q)p' + ω_e² p = S_e(t)`；
- 剪切层：`a' = [σ_s + iω_s − β_s|a|²]a + S_r(t)`；
- 唇口/边缘端口：`S_r = K_r ω_e p(t−τ_r)/(ρc) e^{iφ_r}`，
  `S_e = ρc ω_e² K_e a(t−τ_e) e^{iφ_e}`；
- `τ_e = L/(κU)`，`τ_r = L/c`，`G = K_eK_r`。

相位预算给出 `α = n − R_d`、`γ = n/R_d − 1`；线性化牵引形式是
延迟/腔体/剪切层的三振子加权平均。模态竞争用各阶 `Gcrit_n(U)` 的最低
包络解释：门槛最低的模态最先失稳。

同时提供：

- Claire (JFM 2021) 双振子模型复现（`Model/claire_figs.py` 等）；
- Liu (JSV 2023) `f_np(U)` 逐模态复现与 Q=8 对比
  （`Model/liu_compare_q8.py`、`liu_compare_qscan.py`）；
- D–U 深度图、Q 扫描、模态切换判据。

## 5. 验证状态

已在本地测试：

- `Model/model_core.py --selftest`：PASS（10 项）；
- `Model/q_sweep_core.py`、`Model/q_sweep_gui.py --selftest`：PASS；
- `Model/model_gui.py --smoke`、`Model/q_sweep_gui.py --smoke`：通过；
- Liu `f_np(U)` 全段最大误差约 0.8%；Q=8 时对 Liu 公式 mean 0.19%、
  对 Fig.14(a) 近似数字化实验 mean 1.31%；
- 3D iLES 示例工况（D=120, L=80, W=60, U=14.88 m/s）：
  COMSOL 583.29 Hz vs 实验 585 Hz，公式 567 Hz（3.17% 低）。

不同模块的验证程度不同；详见 `docs/VALIDATION.md`。已知限制包括单模态
集中参数、有效 Q/St/φ、绝对幅值标定、实验点为近似数字化等。

## 6. 引用

如果本工具对你的研究有帮助，请引用：

- Bourquard, Faure-Beaulieu & Noiray, *J. Fluid Mech.* **909** (2021) A19.
- Liu et al., *Journal of Sound and Vibration* (2023), `f_np` 相关公式.
- 以及本仓库的 `CITATION.cff`（请把作者/DOI 替换为你的信息）。

## 7. 许可证

MIT License，见 `LICENSE`。如果你需要 Apache-2.0 或 GPL-3.0，可在
发布前替换许可证文件，并同步更新 `CITATION.cff` 与 `README`。

## 8. 贡献

见 `CONTRIBUTING.md`。请不要提交：

- 大型 `.pyfrs/.pyfrm/.h5/.npz` 原始数据；
- 未脱敏的实验数据、个人信息、绝对路径；
- 有版权限制的论文 PDF/翻译。

## 9. 目录

```
Alpha/ Doak3M/ Howe/ MPT/ Model/ probe/ slice/ Suite/ wall/ data/
docs/ examples/ scripts/
```
