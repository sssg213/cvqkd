# CV-QKD 数字时钟同步

本项目研究高斯调制相干态 CV-QKD 接收机中的采样相位恢复和采样频差补偿。主要对比 Gardner 时域检测与 Godard 频域检测在分阶段补偿和联合跟踪两种构型下的表现。

[关键结果与适用条件](docs/results.md) · [定时恢复实现](final/scripts/timing_1219/timing_engine.py) · [完整测试参数](final/scripts/timing_1219/README.md)

## 实验版本

| 版本 | 内容 | 入口 |
|---|---|---|
| 2026-12-24 双偏振仿真 | 26 km 仿真，构型一的混合鉴相、高斯数据区鉴相与 Chin 适配方案。运行需另备本地 0914 平台 | [测试代码与运行说明](experiments/chin_config1_dual_20261224/) · [本轮结果](experiments/chin_config1_dual_20261224/published/) |
| 早期定时恢复对照 | 两种环路构型、两种检测器及光纤采集记录的离线处理 | [原测试入口](final/scripts/timing_1219/) · [原结果](docs/results.md) |

两轮的帧结构和比较对象不同。12 月 24 日实验的 `matched` 指等辅助功率预算，早期对照的同名选项指统一插值方法。

## 无采集数据时如何使用

仓库包含离线处理与时钟仿真的测试代码、运行说明和选定结果。早期的纯高斯信号仿真可直接运行。双偏振仿真需另备本地 0914 平台，光纤实验需另备采集数据。

建议使用 Python 3.12 或 3.13。在根目录创建虚拟环境。Windows CMD 下执行

```cmd
py -3.13 -m venv .venv
.venv\Scripts\activate.bat
python -m pip install -r requirements.txt
```

Linux 云端使用

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

以下命令均从项目根目录执行。第一行只检查仿真计划。第二行用合成波形对比两种构型与两种检测器。第三、四行分别生成鉴相曲线和开环误差统计。

```bash
python -B final/scripts/timing_1219/run_supplement.py sim --dry-run
python -B final/scripts/timing_1219/run_supplement.py sim --snrs=-3 --phase=0 --ppm=0.28 --widths 128 --seeds 1 --blocks 512 --staged-path matched
python -B final/scripts/run_ted_s_curve_test.py
python -B final/scripts/run_ted_average_length_snr_test.py
```

在无桌面环境中可设置 `MPLBACKEND=Agg`。绘制中文图表需要本机有中文字体。生成的文件在 `final/results/`，中间文件在 `final/cache/` 与 `final/logs/`。这些目录不进入版本控制。

## 代码入口

| 用途 | 路径 |
|---|---|
| 统一的仿真、频差注入和接收机对照 | [run_supplement.py](final/scripts/timing_1219/run_supplement.py) |
| 开环观测、相位斜率估频、PI 环路、NCO 与插值 | [timing_engine.py](final/scripts/timing_1219/timing_engine.py) |
| 检测器实现 | [Gardner](final/scripts/gardner_clearcode3promax.py) 和 [Godard](final/scripts/godard_nco_lagrange.py) |
| 采样相位与天然频差测试 | [相位恢复](final/scripts/run_phase_recovery_tests.py) 和 [天然频差](final/scripts/run_natural_frequency_tests.py) |
| 帧内等长窗口的开环比较 | [audit_timing_windows.py](final/scripts/audit_timing_windows.py) |
| 两组原始离线接收入口 | [有采样频差](DSP_FLL_test_v0.py) 和 [无采样频差](DSP_TEST.py) |
| 信号生成、匹配滤波、接收 DSP、参数估计及密钥率 | `qosst_alice/`、`qosst_core/`、`qosst_bob/`、`qosst_skr/` |
| 26 km 光路实验的两阶段批处理与原始环路对照 | [分阶段处理](final/scripts/run_separate_timing_batch_101_120.py) 和 [环路批处理](final/scripts/run_timing_batch_101_120.py) |

## 只在本地使用实验数据

- `sp101–sp120` 含天然采样频差，没有逐条外部频差真值。`sp201–sp220` 无采样频差，仍可能带有静态采样相位偏移。已知频差注入使用后一组中的单条记录。
- 完整接收流程从本地 `26/` 读取发送序列、训练和符号文件、双通道接收记录及噪声标定。文件名和波形格式见 [数据读取函数](tr_algorithm_tests/system_tests/run_first_order_system_metrics.py)。在没有光路数据的环境中使用 `sim`。
- 等长窗口检查需要先在本地生成两组 2 sps 前端缓存。原批处理另需本地标定文件 `final/cache/sp101_ppm_noise_comparison/tx_power.json`，其计算方法见 [photon_number](final/scripts/run_sp101_ppm_noise_comparison.py)。新对照实验请优先使用统一入口。
- `matched` 在两种构型中统一使用四点拉格朗日插值。`fft` 在分阶段路径使用样条重采样及频域相移。比较两种构型的结果时要说明插值口径。

## 代码来源

保留了 QOSST 各模块的原始版权声明。相应模块使用 GNU GPL v3 或后续版本，见 [许可文本](LICENSES/GPL-3.0.txt)。本仓库收录离线实验依赖的模块，省略硬件控制环境、原始采集、逐条实测处理结果、模型权重、论文草稿和开发历史。导出副本中的机器专用输入路径和调试输出路径已改为相对路径。
