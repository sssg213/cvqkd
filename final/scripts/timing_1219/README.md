# 26 km 采样定时补测

入口是同目录的 `run.cmd`。在 Windows 的 CMD 窗口粘贴下面的命令。脚本自动切换到项目根目录，使用项目的 `.venv\Scripts\python.exe`。一次只运行一个完整接收机任务。下列数量是按参数计算的计划行数。

## 1　先设置路径

```cmd
rem 请先在项目根目录打开 CMD
set "TR=final\scripts\timing_1219\run.cmd"
```

每次新开 CMD 窗口重新执行以上两行。也可以把下文的 `%TR%` 换成 `final\scripts\timing_1219\run.cmd`。若在自己的批处理文件中调用多条命令，每行前加 `call`。

```cmd
%TR% observe --dry-run
%TR% observe --ids 101,201 --blocks 512 --trace
%TR% system --ids 201 --blocks 1024 --trace
```

第一条只显示计划。第二条读两组各一条的短缓存，两种构型、两种检测器、三种窗口，共 24 行。第三条用一条记录跑四种组合及固定选相基准，共 5 行。短帧用于检查是否能走通流程。正式比较按相同帧长重新汇总。

## 2　原始光路记录

| 记录 | 已知条件 | 脚本中的用途 |
|---|---|---|
| sp101–sp120 | 有天然采样频率偏差，未给出逐条真值 | 保留原波形。比较估计值、补偿前后观测斜率、稳态抖动与系统参数 |
| sp201–sp220 | 无采样频率偏差，静态相位仍可能非零 | 无频差组、初始相位恢复和基准处理 |
| sp201 | 上述无频差组中的一条 | 人工注入默认用这一条。注入试验只接受一条 sp2，禁止叠加到 sp1 |

**推荐先做等长窗口对照。** 一次跑全部 40 条，通过分组字段区分两批。每条取 2304 个连续块。共 40 × 3 × 4 = 480 行，默认不跑参数估计。

```cmd
%TR% observe
```

**再做小批量的系统级窗口对照。** 各取两条，原始帧长，每条 12 个恢复条件和 1 个固定选相，合计 52 行。选取的编号可改。若要将窗口的系统级结论推广到全部记录，再去掉 `--ids 101,102,201,202`，共 520 行。

```cmd
%TR% observe --ids 101,102,201,202 --pe
```

**两组原波形的完整接收机比较。** 每条只用整块窗口，默认 10240 个块，四组合和一次固定选相共 200 行。

```cmd
%TR% system
```

如需按组分批运行，可**用以下两条替代**上面一条。两次会分别保存输出目录。

```cmd
%TR% system --ids 101-120
%TR% system --ids 201-220
```

`observe` 默认用统一的四点拉格朗日插值做受控比较。`system` 等仅有整块窗口的任务默认走分阶段的样条重采样和频域移相流程。若要把两类任务放在一起比较，请显式统一 `--staged-path matched`、帧长和输入，例如 `%TR% system --staged-path matched`。带 `--pe` 的窗口对照已包含该设置下的整块结果，可直接使用，无须重复跑同一批。

## 3　人工注入和纯高斯仿真

以下各行是独立任务。`phase`、`frequency` 和 `dynamic` 删除 `--pe` 可只测定时。`system`、`sensitivity` 始终跑完整后端。`sim` 不产生系统密钥率。

| 任务 | 目的及默认设置 | 下列命令对应的行数 |
|---|---|---:|
| phase | 0、±0.4、±0.49 UI，无附加频差。额外加入一阶环和最大方差选相 | 44 |
| frequency | 0、±0.14、±0.28 ppm，四分之一帧、半帧、整帧 | 87 |
| dynamic | 平均 0.28 ppm，恒定、前半 0 后半 0.56、反向变化，帧中相位连续 | 18 |
| sensitivity | 0、±0.05、±0.10、±0.15 UI，与同均方根的线性漂移配对，固定选相和已知误差反校 | 25 |
| sim | 纯高斯，无额外参考。输入采样信噪比 −6、−3、0 dB，初相位 0、±0.4 UI，频差 0、±0.28 ppm，窗口 64、128 符号，3 个种子 | 648 |

```cmd
%TR% phase --ids 201 --pe --add-phase-only --variance --trace
%TR% frequency --ids 201 --pe
%TR% dynamic --ids 201 --pe --trace
%TR% sensitivity --ids 201
%TR% sim
```

`sensitivity` 默认关闭跟踪，专门测残余误差对系统的影响。加 `--with-loops` 会在每个条件再加四种恢复组合。`sim` 默认只有三个种子，适合初筛，正式报告捕获比例时应增加独立种子并报告分母。重复注入同一条光路记录不能增加独立采集数。

若只想先比较很少的工况、换估频方式或单独跑一个算法，可以挑一行。

```cmd
%TR% frequency --ids 201 --blocks 10240 --ppm=0,0.28 --pe --trace
%TR% frequency --ids 201 --blocks 10240 --ppm=0,5 --pe
%TR% system --ids 101,201 --estimator both --add-phase-only
%TR% observe --ids 101,201 --arch staged --detector Gardner --estimator second
%TR% observe --ids 101,201 --arch joint --detector Godard
%TR% sim --snrs=-3 --phase=-0.49,0,0.49 --ppm=0 --widths 64,128,192 --seeds 1,2,3,4,5
```

含负数的列表建议使用 `--ppm=-0.28,0,0.28` 这样的等号写法。空格分隔各选项，逗号分隔列表。`--blocks` 取 128 至 10240 内的 8 的整数倍。要在相同输出里自动配对，需在同一条命令中包含待比较的条件。

## 4　结果和续跑

每条任务在启动时打印输出目录与日志路径。默认按测试名、是否做系统评估、参数和源码摘要区分目录。成功完成一行即以临时文件替换当前 CSV，保存以前已完成的行。请勿在运行时用 Excel 锁住正在写的文件。

```text
final\results\timing_1219\<任务名>_<pe 或 timing>\<配置摘要>\
    timing_runs.csv
    timing_summary.csv
    paired_algorithm_comparison.csv
    test_metadata.json
    diagnostic.png
    diagnostic.pdf
    traces\sp201_<case_id>.csv.gz
final\logs\timing_1219\
final\cache\timing_1219\
```

- `timing_runs.csv` 是逐条件结果。`stage=done` 表示计算完成，跟踪是否达到选定的诊断条件另看 `captured`。`input`、`injection`、`timing`、`correction`、`receiver`、`pe`、`skr` 指示失败阶段，详情见 `error`。
- `timing_summary.csv` 给出分组样本数、均值、样本标准差、捕获数和收敛时间分位数。单个样本的样本标准差为空。统计使用对应环节的有效值。
- `paired_algorithm_comparison.csv` 的 `delta_*` 按 `comparison` 指明的方向相减。包括 Godard 减 Gardner、联合减分阶段、数据区减混合区、恢复后减基准等。系统指标仅在双方参数估计有效且保留的 Alice 符号数和内容一致时配对，检查 `shared_pe_symbols`。
- `test_metadata.json` 保存选项、输入分组、算法及源文件摘要。诊断图展示一组固定条件的截面，完整扫描以 CSV 为准。`--trace` 额外保存逐块轨迹，可用 pandas 直接读 `.csv.gz`。
- 按 Ctrl+C 可中断。再次输入**原命令**会跳过已有行，包括已记录的失败。原命令末尾加 `--retry` 可重算失败项和未完成项。原命令末尾加 `--summary-only` 可从现有 CSV 重建汇总和图。改动编号、帧长、`--trace` 等会进入不同目录。不要在同一个目录并发跑两个进程。

```cmd
%TR% observe --retry
%TR% observe --summary-only
```

## 5　方法和结果解释

- 新建的 2 sps 离线对照实现，沿用 `final/scripts/gardner_clearcode3promax.py` 的定点 Gardner 检测器与 `godard_nco_lagrange.py` 的 Godard 复相关。每 256 个符号更新一次，32 块滑动平均。Godard 先平均复相关再取相角，Gardner 按读指针方向统一符号。默认 Kp 为 0.025、Ki 为 0.00008，均为这套补测的起始设置。同系数不能直接说明等效环路带宽相同。
- 构型一 `staged_slope` 先用一阶环去掉前四分之一后拟合相位轨迹斜率，固定重采样比，再重新启动一阶环。`--estimator second` 使用二阶环后半段频率状态均值，`--estimator both` 同时保留两种估计器。估频第一遍使用共同的 NCO 与四点插值。第二遍 `fft` 用三次样条校频加重叠保护的频域移相，`matched` 将校频和相位修正合并到同一个四点拉格朗日读指针。
- 构型二 `joint` 用 PI、NCO 和四点拉格朗日插值联合跟踪。`--add-phase-only` 增加只开一阶环的对照。原生产接收机参数与这里的 256 符号更新周期不同，比较新旧结果前须统一条件。
- `full` 观察全部 256 个符号。`mixed` 观察 [0,128)，`data` 观察 [80,208)，均为零基半开区间。只改变检测器读取的时段，保留完整时间轴。`data` 仅限制鉴相输入，整套光路接收机仍依赖已有帧结构。纯高斯仿真用滚降 0.30 的 RRC 和复高斯白噪声。
- 人工误差加在前端降至 2 sps 后、定时恢复前。正频差表示随时间增长要向后读样。逆映射使用 33 抽头 Kaiser 加窗 sinc。真实帧内的信号和两路标定噪声使用相同注入映射，各方法按 X 通道求得的同一轨迹处理四路。`fixed` 使用未注入波形的一次固定选相，sp1 用起始 128 块，sp2 用同长度干净记录。`known` 只反校已知注入量并沿用固定选相，作为插值损失参考。`variance` 从首 64 块的两个采样相位中选方差较大者。
- 采样率 1 GSa/s，符号率 0.5 GBaud，1 UI 对应 2000 ps。`injected_ppm` 仅表示新增频差。sp1 这一列为零且没有绝对频差真值。`estimated_ppm` 是估频器输出，`applied_slope_ppm` 是实际读指针的后半段拟合斜率。`pre_probe_ppm` 与 `post_probe_ppm` 来自后半段同一数据区的开环 Godard 观测，适合作为辅助诊断，存在噪声和解缠误差。
- `trajectory_jitter_ps` 是后半段去线性趋势的读指针抖动。`residual_ps_rms`、`residual_ppm` 只用于仿真和 sp2 校准参考。sp2 有已知零频差，初始静态相位取波形估计值。`captured` 默认为连续 64 块误差在 ±0.05 UI 内且后半段至少 95% 在界内。该阈值用于诊断，可用 `--tol`、`--hold` 调整。`capture_us` 为最终满足条件时首次连续入界的起点。分阶段的该时间仅指第二遍跟踪，不含首遍估频等待。`nco_crossings` 为整数采样索引变化数，`tail_branch` 和 `branch_changes` 才涉及相对参考的整符号分支。
- 系统评估沿用已有匹配滤波、均衡、载波恢复与参数估计，标定编号 102。后端按原流程每块两侧各去 5 个数据符号，再统一剔除首尾各 8 个块。保留 `valid_symbols`、`retention` 及相关峰诊断。`excess_noise_snu` 为原始估计，`xi_negative` 标出负值。渐近密钥率按项目点估计约定用 max(0, ξ)，β 为 0.96。`skr_success=False` 的零值占位不参与统计，`skr_success=True` 的零值保留。该指标用于算法比较，不能作为有限码长安全下界。
- 短缓存只用于定时。完整接收机优先只读已有 `final/cache/fiber_clock_system` 缓存，其余通过 `fiber_clock_system_adapter.py` 在新缓存目录中生成。记录较多时预留磁盘空间，40 条完整四通道 complex128 波形本身约 12.5 GiB，另有上下文、日志和轨迹开销。
