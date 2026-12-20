# Godard / Gardner 分阶段定时恢复批量测试

在项目根目录 的 CMD 中运行：

```bat
rem 请先在项目根目录打开 CMD
.venv\Scripts\python.exe -u -B final\scripts\run_separate_timing_batch_101_120.py
```

默认依次测试 sp101—sp120，每份数据分别运行 Godard 和 Gardner。每次只启动一个测试进程。

只测试 sp101：

```bat
.venv\Scripts\python.exe -u -B final\scripts\run_separate_timing_batch_101_120.py --start 101 --end 101
```

只测试 Godard：在命令末尾添加 `--algorithms godard`；只测试 Gardner 添加 `--algorithms gardner`。

也可用配套 CMD 文件运行，参数相同：

```bat
final\scripts\run_separate_timing_batch_101_120.cmd --start 101 --end 101
```

## 处理流程

1. 沿用已有接收前处理，完成下变频、数据截取和导频辅助相位校正，缓存其输出的双路接收波形。
2. 沿用当前流式频差估计器，包含模式 1 捕获及模式 2 跟踪。估计器内部仍使用逐块频差与相位反馈；这一阶段生成的校正波形不送入后续 DSP，仅保留最终累计频差和检测轨迹。
3. 将缓存波形的读取位置重置到起点，用最终频差作固定比例三次样条重采样；重新初始化定时恢复器，仅开启一阶相位环，逐块采用原有频域相移补偿采样相位。不继承频差检测阶段的 `tr_tao`，也不把最终 `tr_tao` 作为整段数据的固定补偿量。
4. 完成匹配滤波与符号抽取。电噪声与总噪声采用同一最终频差进行重采样及后续滤波。
5. 沿用现有载波恢复、偏振解复用、相位校正和参数估计流程。

该流程延续 `test_separate_frequency_phase_sp101.py` 的处理位置和两阶段实现。它在接收前处理之后重采样，不等同于 `DSP_FLL_test_v0.py` 在原始 ADC 信号与导频上重采样、重新运行前处理的流程。

环路系数沿用当前分阶段测试：Godard 模式 1 为原系数，Gardner 模式 1 的 `imag_kp`、`imag_ki` 为原系数的 4.5 倍；两者模式 2 的四个 `phi_2nd_kp/ki` 系数均为原系数的 5 倍。没有增加新的锁定切换规则。两种检测器各用对应的测试模块，不同时启动另一个检测器。

本脚本不额外截断原始采样长度，也不设置定时恢复块数上限；接收前处理仍按现有帧长度及可用数据选择处理范围。末尾不足一个完整定时处理块的数据不补零、不外推。

## 输出

结果位于 `final\results\separate_timing_batch_101_120`。

`参数估计与频差汇总.csv` 可直接用 Excel 打开。每行对应一份数据的一种检测算法，包含最终检测频差、信噪比、探测效率、电噪声、信道透过率、过量噪声、渐近安全密钥率及最终一阶环输出。

每份数据保存在 `godard\sp101` 或 `gardner\sp101` 等子目录：

- `parameters.json`：参数估计结果与最终频差。
- `frequency_ppm.png/pdf`、`frequency_estimation_trace.csv`：频差估计过程。
- `tr_tao.png/pdf`、`phase_only_trace.csv`：固定频差补偿后的一阶环输出。
- `acquisition_trace.csv`：模式 1 捕获过程。
- `timing_stages.json`：最终频差、一阶环输出、末段波动和漂移。
- `timing_metadata.json`：接收机处理信息及噪声使用的最终频差。
- `run.log`：本次测试日志。

汇总中的最终频差取估计器最后一次输出，不额外进行尾段平均，也不自动宣称已收敛；稳定程度可结合曲线和 `timing_stages.json` 检查。`tr_tao` 单位为 ADC 采样点。

若某份数据处理失败，汇总保留错误信息及此前已得到的频差，再继续测试下一份；负过量噪声保留并在 JSON 中标记，不选择性删除。每完成一份数据就更新汇总。

临时数组位于 `final\cache\separate_timing_batch_101_120`，每份测试成功后删除其临时数组。需要保留时添加 `--keep-cache`。重跑同一范围会覆盖该范围的本脚本结果。

脚本使用项目现有的发送端光子数记录 `final\cache\sp101_ppm_noise_comparison\tx_power.json`，接收数据来自 `26`，噪声数据沿用 `spne102_ch1.mat` 和 `spnt102_ch1.mat`。均直接读取现有文件。


