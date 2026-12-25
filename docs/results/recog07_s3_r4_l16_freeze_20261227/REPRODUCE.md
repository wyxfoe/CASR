# Recog 07 封板复核说明

## 读取范围

本地以研究仓库根目录为工作目录，运行键为 `recog07_s3_r4_l16_freeze_20261227`。以下命令只读既有实验数据，复算结果写到新位置。整轮授权用完后，保留 `control/closed.json` 和全部认领、开始及回执记录。不要清空或复用授权。

```bash
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 TZ=Asia/Shanghai
export PYTHONPATH="$PWD/scripts:$PWD:$PWD/runs/fm_boundary_20261225/checks_av/deps"
ID=recog07_s3_r4_l16_freeze_20261227
R="$PWD/runs/$ID"
D="$PWD/docs/results/$ID"
(cd "$D" && sha256sum --check SHA256SUMS)
python scripts/recog07_freeze_reconcile.py --run "$R"
python scripts/recog07_freeze_rollout_archive.py --scene-dir "$R/rollout/R4/vision/s0/scene_9000"
```

全量复核在本轮 `lfpilot` 环境运行。需要 NumPy、SciPy、CPU 可用的 PyTorch、OpenCV 和带 libx264 的 PyAV。本地视频使用 PyAV 17.1.0。仿真与推理环境见 [版本清单](versions.json)。

```bash
# 从已核验的逐场记录复算表格。两个输出路径均须尚不存在。
python scripts/recog07_freeze_report.py tables --run "$R" --out "$R/analysis/recheck"
python scripts/recog07_freeze_dispatch_audit.py --run "$R" \
  --tables "$R/analysis/recheck" --out "$R/control/recheck"
```

第二条命令会在 CPU 上读取六个完整恢复断点，核对优化器、调度、采样流、原生验证与部署身份，再逐场从官方结果、回执和轨迹独立统计成功率、连续性、跟踪误差，和评分表交叉核对，并依次完整解码视频。任一场缺失就拒绝签发完整验收文件。`recog07_freeze_reconcile.py` 可单独报告缺口。若只核对某一场，在该脚本追加 `--window R4 --mode query --scene 9000` 即可。

原始处理按下列顺序进行，均使用已接收的输入。命令拒绝覆盖原文件。若需独立复算，给 `R` 指向另一个仅包含 `control`、`train`、`rollout` 归档及空 `analysis` 的离线副本，保持项目键目录名。不要重新执行训练、推理和仿真。

```bash
# 单场评分和录像举例
python scripts/recog07_freeze_report.py score --run "$R" --window R4 --mode query --scene 9000
python scripts/recog07_freeze_report_video.py episode --run "$R" --window R4 --mode query --scene 9000
# 该场六份评分均齐备时按相同仿真时刻合成
python scripts/recog07_freeze_report_video.py compare --run "$R" --scene 9000
```

## 数据与代码版本

- 起点 `163c80260877063f48ffc61901ee8823ab165c4a`。训练与官方仿真执行版 `5c955150e9d96575e6262e9da30782acb9991f66`。传输附加包 `fc9a4cea5b738fdb32c789b75fa7abfd8eb67a48`。原判据来自 TacMind `c32136505ccd13ff919e7bb9623d27617e1466b2`。预检、缓存、传输和封板核验分别记录版本。
- [训练键](train_plan.csv)、[闭环键](rollout_plan.csv)、[协议](protocol.json)、[开训放行](preflight.json)、[预处理与通路](joined.json) 及 [指标](metrics.json) 均在模型结果揭晓前锁定。80 条训练、10 条验证产生 20,933、2,318 个窗口。正式测试仅核对清单。训练分片和标定见 `train/features/complete.json`，原始输入审计见 `train/data_audit.json`。
- 9 维条件为当前 7 关节与双指实测量，训练窗口估计均值及标准差。监督为同刻起连续 16 条真实指令。起点历史重复首帧。控制 20 Hz，每 4 步重新规划，10 次中点积分，20 次速度调用。噪声只依赖 seed、任务、场景与请求时刻。训练、验证和部署使用同一采样函数。
- 视觉为两路 256×256 输入，冻结 V-JEPA 2，空间池化至 4×4。R4 每两步取帧，时间槽为 2。L16 同样间隔，8 槽按前后各 4 槽逐格 FP32 均值，回存 FP16。两组均为 64×1024，投影后 64×512。原连续 Temporal AE 使用 32 帧，左右依次各 8 个 token。单条输入与批处理数值核对见 [开训检查](preflight.json)。
- 使用 6 张 H200 同时训练，每组 seed 0，每批 128，共 8,000 次更新。AdamW、预热 250 步、余弦调度、梯度范数裁剪 1。仅验证 `native`，4 个配对噪声样本。按键核对 [六组权重与随机摘要](models.csv)。真实启动参数保留在 `control/leases/<键>/command`，对应 `control/logs/<键>.log` 与 `exitcode`。
- 每场使用独立的 L20 Isaac Sim 5.1 进程。首场 R4 Vision 9000 计入预算，复核完成才继续。其余仅在前一场的退出码、回执和内容核验通过后放行。原始结果与策略部署身份由 `reset_entered.json`、`requests.json`、`results.json` 和 `completed.json` 绑定到同一授权。

## R4 Query 部署记录

固定验证示范 1201007 的请求 0、4、52。规定批量原生验证与部署的 16 步全块最大差不得超过臂关节 5 mrad、夹爪 0.05，同时要求同一设备单条原生推理与 Worker 逐值一致。预先规定视觉、触觉特征相对 L2 容差分别为 0.05、0.005。

R4 Query 的 L20 检查中，请求 4 的输入和噪声一致，同机单条结果逐值相同，但与批量原生验证最大相差 29.527 mrad，前四步为 11.922 mrad。该配置在复位前拒收。回到原缓存和训练所用 H200 环境，用同一策略、样本、噪声和容差检查，三次视觉特征与原缓存逐值相同，全块最大差为 0.5085 mrad。原错误记录为 `control/deploy_R4-query-s0.failed.json`，通过记录为 `control/deploy_h200_R4-query-s0.json`，两者的复位数均为零。

仅 R4 Query 由 H200 推理。两端通过私有 Unix 套接字和 SSH 转发，保留原始 Worker、Runner、官方接口和 L20 唯一复位权。附加包只更换传输入口，两端核对同一授权、启动标记及每个请求的输入和动作摘要。可用 `python scripts/recog07_freeze_dispatch_link.py --run "$R" --verify 9000` 逐场复核。其他五组在 L20 同机推理。设备与批大小可能改变数值，现有检查不能单独量化两者对成功率的影响。不得据此把胜负单独归因于视觉历史或检索机制。

## 时间轴和分母

- 双视角和双指图像均为 RGB uint8 的 HWC 紧密排列，图像、状态索引为 0…T，命令为 0…T−1。每条命令作用于下一实测状态。逐帧时间、偏移和校验和在 `frames.json`。0 时刻至终态全程 20 fps。先结束的画格标记结束并保留末帧。
- 以 100 Hz 的对象分指 gel 力为准，持续至少 5 tick 记为探查。短间隔合并，未明确撤离且期间没有持续探查其他盖时，同盖只计一次。首次明确选择以带载提拉尝试或实物提起中最早可确认的证据为准。分母为可确认选择的场数。未选择和未知分列。
- 错盖放弃要求无错误提起，连续 3 个状态抬腕至少 15 mm，实际与指令开度均超过 40 mm，且该盖无载。正确放弃率以能判断的错盖探查为分母。再探查率以能判断的正确放弃为分母，要求下次探查新对象。重复率以明确放弃后的可判定后续探查为分母，已排除集合含误弃的目标盖。
- 提起要求物体根升高至少 15 mm、离 TCP 不超过 60 mm、该盖有载，连续 3 个状态。以可判定回合数为分母，另存底面升幅校验。放置统计限正确提起且可判定的回合，沿用官方稳定放置判定。分母为零则为 N/A。`-1` 在事件表中代表未知，空值代表不适用或没有相应时刻。以各指标的未知数列为准。
- 连续性以 80 条训练示范 22,053 对相邻真实控制目标差的最大值向上取整。每 50 ms 的七轴限值依次为 37、70、38、62、16、25、52 mrad，向量 L2 上限为 94 mrad。首条与实测初值比较，此后相邻实发目标比较，任一步超出任一项即为该场未达标。该规则只描述训练指令范围。跟踪误差为控制器处理后目标与执行后实测对齐，先每场平均，再取模型的场次中位数。
- 每条命令 t 只能读取请求 r = 4 floor(t/4) 的历史。事件表分别记录首次触觉包可读、撤离与下一目标运动的生成请求。Vision 同样保存观测，触觉不进入动作读出。完整请求记录在本地 `analysis/tables/requests.csv` 及每场 `requests.json`。

## 审计文件

- [专项与全库检查](tests.json)逐次记录代码修订、命令、退出码和日志 SHA。开训前最早一轮 CPU 合成夹具未给训练回执填 `scene_seed=None`，导致预算测试 1 项失败。补全夹具后 6/6，见 `control/logs/budget0{1,2}.log`。没有改动真实授权条件。专项测试包含在全库中。
- [固定输入部署检查](deployment_checks.csv)保留六个通过配置及一个拒收配置的所有三条请求。对应设备、特征误差、输入字节和噪声哈希逐项可查。
- 2026-12-26 00:42 北京时间，发现本地外层锁进程结束，退出码 143。00:42:14 在原账本上重新持有排他锁。相邻两次授权签发于 00:39:04 和 00:42:51，期间只有已授权的 R4 Vision 9001 在执行。逐键文件锁、执行端的 GPU 租约、开始标记与回执未变，未新增或重发授权。
- [原始文件索引](archive_index.csv)列出相对于项目运行根目录的文件与散列。[场次核验](verified_scenes.csv)另列授权消费、回执、日志和跨机证据。[视频索引](videos.csv)列出可播放文件、帧数、时间戳验证和 SHA。[初态差异](initial_differences.csv)比较每个场景全部 15 对模型在官方复位和第一条控制前的实测状态。旋转差用相对旋转角，四元数正负号等价。

## 持久归档

- 本地 `runs/recog07_s3_r4_l16_freeze_20261227/` 包含全部六份权重和恢复断点、逐步状态、四路无损原图、单场和同步 MP4、评分与终审。完整逐请求表及其哈希保存在 `analysis/tables/`。Git 只发布轻量结果及索引。
- H200 的 `/data/wyx/casr_20261221/recog07_s3_r4_l16_freeze_20261227/` 保留训练、共享特征与跨机推理回执。在该根目录下对 [cache.sha256](cache.sha256) 运行 `sha256sum --quiet --check` 可核对 365 个文件。每个示范的清单在总表中按规范化 JSON 内容计算摘要，文件索引则按实际字节计算。两种摘要分别复核。本地仅存全量特征的清单、统计及部署校验所需样本。
- L20 项目根为 `~/casr_20261222/recog07_s3_r4_l16_freeze_20261227/`，保留全部场次的原生记录。相对路径为 `rollout/{R4,L16}/{vision,parallel,query}/s0/scene_<seed>/`。图像在 `raw/{agentview,wristview,gsmini_left,gsmini_right}.rgb`，两相机均 448×448，双指均高 240、宽 320。每一帧的字节摘要与每次请求实际使用的预处理输入均已对照。
