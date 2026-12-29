# 计时字段、证据与查重

主表 `efficiency.csv` 共有 41 行。9 行复用独占稳态计时，1 行标注 Recog 07 NF 待核对，24 行为 Adaptive 的开发闭环，7 行为既有外部基线。所有时钟单位为 ms，峰值显存单位为 MiB。空格表示无此项或无独立记录。来源按 `docs/results/<origin>/<source>` 定位，多文件以竖线分隔。`timing_sources.csv` 逐文件列出摘要。`timing_checks.json` 区分公开复算与原回执复核。

## 直接影响 NF 的读数

| 任务与口径 | 请求 / 计时数 | P50 | P95 | 超窗 |
|---|---:|---:|---:|---:|
| Recog 07 NF 独占本地 | 待核对 | — | — | — |
| T1 NF 跨机含打包 | 1,576 | 188.85 | 209.25 | 219 |
| T2 NF 跨机含打包 | 4,627 | 187.73 | 216.77 | 805 |
| UniVTAC NF 独占本地 | 100 | 131.77 | 132.68 | 2 |
| U1 NF 跨机含打包 | 132 | 190.23 | 203.24 | 132 |

T2 NF 的工作端 P95 为 145.20 ms，16 次超过 200 ms。端到端 P95 为 216.77 ms。二者按请求分别取分位，不可将分位差解释为网络延迟。闭环等待推理期间物理时钟暂停，成功率和工作端耗时都不能证明真机实时达标。

## 本地固定输入

- `clock=local_plan` 取已打包的 CPU 图像、双指与本体进入 `Worker.plan`，至 CPU 收到动作、门与噪声。含传感编码、标准化、投影、10 步中点法、20 次速度评估、反归一化与回读。计时前后做 CUDA 同步，读墙钟。不含采集、历史打包、排队、序列化、跨机与仿真。
- 同一张独占 H200，batch 1、训练种子 0、FP32 策略、matmul high、策略 autocast 关闭。视觉编码沿用原生 BF16 autocast，冻结特征保留 FP16 舍入。Recog 07 取验证示范 1201007 的 t=52，有效过去 31 步。UniVTAC 取验证示范 83 的 t=16，有效过去 16 步。`cohort` 核对任务、种子、输入、环境、代码与计时协议。两任务的输入和窗口不同。
- `cold_start_ms` 从初始化 CUDA 到首个 CPU 计划完成，包含加载和 `first_plan_ms`。初始三个请求和各阶段 20 次预热不计入稳态。每阶段独立取 100 次。`peak_allocated_mib` 为完整规划稳态峰值分配字节数除以 2²⁰，不采用预留显存。
- `current` 与 `past` 为当前图和严格过去图的视觉编码，`touch` 为双指编码，V 不执行。`sensors` 为完整编码。`model` 含记忆投影、速度函数构造、20 次调用与反归一化，无门观测器。`velocity20` 在已构造的速度函数上完成中点积分。检索嵌于每次速度调用内，无独立计时，`retrieval_ms` 留空。分项使用设备驻留输入的同步墙钟，范围重叠，均不可相加。原始 CUDA event 指标另存历史 `data/timing_steady.csv`。
- `active_params` 采用 `data/models.csv` 的 `active_tensor_numel`，按终点探针非零梯度张量所含元素计，不计冻结编码器。该量与本批连通及可训练参数量一致，不能解释为每个标量在每次请求均有贡献。Recog 07 NF 的 24,124,170 仅来自既有训练记录。待交用户结果状态为 `user_completed_pending_import`，是否覆盖同条件计时未知。表中 `pending_user_timing_scope` 不预设用户硬件、种子、窗口或指标。

## 在线开发闭环

- `clock=online_roundtrip` 从客户端开始历史打包至收到推理回复。Recog 07 为 4/20 秒，UniVTAC 为 8/60 秒。用未舍入时限严判 `>`。所有首请求、长尾与失败场都保留。每个规划请求一票，末块执行不足一个前缀仍计一次。跨种子直接合并请求取 NumPy 线性分位数。场次、种子、请求分别由 `episodes`、`train_seeds`、`n` 表示。相邻请求并非独立样本。
- `pack` 含客户端打包和检查，`client` 为打包后等待回复的全部时间，`worker` 嵌在 client 内。每请求总往返等于 pack 加 client。T_000、T_001 各缺 138 个分项时钟，总往返和 worker 保留。`pack_n` 与 `client_n` 单列实际分母。原始 U1 的 `worker_ms` 是总往返，`compute_ms` 才是工作端。逐种子见终局 `data/online_latency.csv`。
- `worker_mean_ms`、`roundtrip_other_mean_ms`、`control_other_mean_ms` 和 `outside_control_mean_ms` 由 `wall/trials.csv` 按累计时间除以请求总数。依次对应工作端、总往返减工作端、控制段减总往返、整场墙钟减控制段。第二项含打包、通信和等待，第三项含推进、渲染、观测和记录。没有可拆出的纯网络、排队或纯仿真等待时钟。平台控制段与复位范围详见原 `wall/README.md`。

## 外部基线与排除项

- `legacy_roundtrip` 从旧 `casr_development/deployment_efficiency.csv` 复用五行。Recog 07 ACT-Tactile 使用 L20 上的进程间往返，包含输入拷贝、收发、校验与入队。Recog 07 ACT-RGB、DP-RGB 跨机，从当前图像拷贝计至回复校验。UniVTAC ACT-RGB、DP-RGB 从组包计至收到回复。旧组仅训练种子 0，场景编号见 group，不能作为 Adaptive 同步重测或等价复位。UniVTAC RGB 被 VT 表再次引用，仅计一次。
- `vt_roundtrip` 从 `vt_baselines_20261228_173154/uni_packets.csv` 的 45 个请求复算。含组包、发送、推理与回传记录，不含随后落盘。`block` 是 H200 同步动作块生成，包含编码器钩子，不覆盖完整 Worker，不能直接与 Adaptive 的 `worker` 比较。`manifest_params` 取外部原训练参数口径，和内部活跃参数分列。
- 原始查重核对 660 场终局签收，67,792 个在线请求、384 组时钟统计、9 组本地测量。42 个部署检查各 3 个请求，输入和历史长度变化，无稳态协议，排除全部 126 次。旧 36 维 Query、S3 Query、时间窗研究和插入任务测速均不移作 NF。没有 Recog 07 DP-Tactile 同条件终局计时可报。既有外部 35 场共 1,910 次请求，分组复核，不并入内部请求数。
- 对应代码为 `scripts/adaptive_timing.py`、`adaptive_timing_core.py`、`adaptive_infer.py`、`adaptive_tac_rollout.py`、`adaptive_lab_sim.py`、`adaptive_wall_time.py`、`eval_univtac_vt.py`、`univtac_vt_worker.py`、`eval_univtac.py`、`eval_tacmind_pi.py` 及 `tacmind_rollout.py`。仅作时钟边界索引。本次没有运行原计时、推理或仿真入口。

补充索引见 `guide/timing_inventory.csv`。路径相对于 `docs/results`，`source_rows` 为证据文件数据行数。各文件粒度不同，包含同源明细和汇总，行数不可相加。
