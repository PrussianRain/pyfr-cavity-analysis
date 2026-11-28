# Probe

探针时程分析 GUI：读取 PyFR 探针导出的 CSV，做 PSD、SPL、小波时频和
多探针对比。

## 启动

```powershell
python probe_gui.py
python probe_gui.py your_probe.csv
```

本源码发行版**不包含示例 CSV**；请提供你自己的探针数据。

## 输入

两种 CSV：

1. **场表**（每行一个时刻/探针点）：

   ```
   t, x, y, z, rho, u, v, w, p
   ```

   `p` 为绝对压力（Pa）。

2. **时程表**（固定探针的时间序列）：

   ```
   t_s, t_rel_ms, p-101325_pt0_x..._y..._z...[Pa], ...
   ```

   第一列是绝对时间，第二列是相对时间（ms），其余列是各探针的
   `p - p_ref`（Pa）。列名里带探针编号和坐标。

## 输出

- 当前导出 CSV（默认写在启动目录）；
- PNG 图、SPL/PSD 曲线、时频图。

## 说明

- 采样率从 `t` 列自动估计；非均匀采样会给出提示。
- 参考声压默认 20 µPa；可在界面修改。
- `--selftest` 也需要你提供一个 CSV 路径。

## 依赖

`numpy`, `scipy`, `matplotlib`, `tkinter`。
