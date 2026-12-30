# Table 3 复算说明

## 公共数据复算

本轮限定 TacMind-Bench Recog 07 的 20 个开发场景。公开入口只消费已去标识化的数值记录，不导入策略，不调用 GPU，不发起网络请求。使用 Python 3.10 和 NumPy 1.26.4。在仓库根目录或轻量包根目录执行以下命令，最后一个参数必须是新的目录。

```bash
R=docs/results/table3_direct_temporal_20261231_043228
P=scripts/casr_direct_temporal
export PYTHON=python3
bash "$P/reproduce.sh" "$R" "$PWD/table3_cpu_check"
```

该入口先检验 `SHA256SUMS`，再从 `per_episode.csv`、`models.csv`、`renderers.csv` 和 `reset_inputs.csv` 构建结果。它重新计算主表、绝对表、附录、阶段分母、配对胜平负、交互差、严格初态子集及工作簿，并逐文件与公开结果比对。私有重采样序号可由相同入口重新生成。压缩格式版本可能影响 ZIP 封装，数值以 CSV 为准。可选的 TeX 版面检查需另装 pdfLaTeX、booktabs、geometry 和 Poppler。

```bash
bash "$P/proof.sh" "$R" "$PWD/table3_proofs"
```

`statistics/estimates.py` 按场景抽样次数加权。独立实现 `crosscheck.py` 重新生成 PCG64 抽样序号，直接索引每个场景的观测值，用排序和分位位置复算区间，同时检查两种差值方向和 LaTeX 中的数字。历史编号 Table 3 的 Current 记录在此只作为来源。本文表格统一使用变体减各自 Long 的百分点差，不能直接沿用旧的差值列。

## 固定数据来源

| 已归档工作 | 提交 | 角色 |
|---|---|---|
| 原始 Adaptive 证据 | `c9a37c55810116ac5284dec0be8b436d319578cc` | 原始模型、协议、事件定义 |
| 历史 Current | `1be564b6d3731a90cca03d1879436ecc857aa7a0` | V_CUR、NF_CUR 的当前观测协议 |
| 历史时空消融 | `1ab5b29a2397063ed349577bdf742a09dd9d4676` | 600 场基线、Short 特征库、空间平均和评分 |
| 新增执行代码 | `3a14970806c73be4ce74226ddba1c02e19beb2c4` | 模型注册、训练、服务、原生环境采集 |
| 控制器 | `921501c5ae2f623061151d95ec5911b9e78b2699` | 准入和排他派发 |

历史 600 行逐场文件的 SHA-256 为 `89c7d37f1b01c8509d5370b916e33d4ff3548be5ee12ef2f49e54cc3ae5205ab`，历史 30 行模型索引为 `44912acda5b1f351c9c3c8c407ad9b858e4840196c17f3968d2b6687815ea379`。本轮执行时使用的源文件清单、控制器脚本、历史来源和协议分别由 `source_checks.json`、`frozen_manifest.json` 与 `protocol.json` 绑定。源包为在执行提交上运行 `git archive --format=tar "$REV" scripts tacloop` 的结果。清单包含 `./archive.sha256`，它记录 tar 摘要和文件名 `$REV.tar`。解包后建立清单时还没有外部依赖的符号链接。

```bash
REV=3a14970806c73be4ce74226ddba1c02e19beb2c4
D=$(mktemp -d)
git archive --format=tar "$REV" scripts tacloop > "$D/$REV.tar"
(
  cd "$D"
  mkdir frozen
  sha256sum "$REV.tar" > frozen/archive.sha256
  tar -xf "$REV.tar" -C frozen
  cd frozen
  find . -type f -print0 | LC_ALL=C sort -z | xargs -0 sha256sum > ../source.sha256
  sha256sum ../source.sha256
)
```

清单摘要应为 `c5ba06d47975ca803f176e2d9bd03e5b0e3a2b04741f38997cba30756b437a5a`。执行包只读，派发与收集脚本是单独固定的控制进程。旧实验的默认注册表及官方判据保持原样。

## 私有记录的重新评分

以下入口需要原始训练和回合归档，以及既有 CPU 评分依赖。公共复算不需要私有图像。设置 `RUNS` 为原始运行目录的共同父目录，设置 `STUDY` 为历史时空消融提交中 `docs/results/st44_45_20261230_022604` 的路径。设置 `WORK` 为空的私有输出目录。保留既有机器人学依赖的搜索路径。

```bash
export CUDA_VISIBLE_DEVICES='' CASR_DIRECT_TEMPORAL=1
export PYTHONPATH="$PWD/scripts:$PWD:$PYTHONPATH"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
A=$RUNS/adaptive_20261229_013742
B=$RUNS/table3_20261230_020507
S=$RUNS/st44_45_20261230_022604
D=$RUNS/table3_direct_temporal_20261231_043228
m=scripts.casr_direct_temporal
python -m "$m.statistics.endpoints" --historical-models "$STUDY/models.csv" \
  --adaptive "$A" --st "$S" --supplement "$D" --out "$WORK/model"
python -m "$m.native" --study "$STUDY" --models "$STUDY/models.csv" --out "$WORK/history" \
  history --adaptive "$A" --current "$B" --st "$S"
python -m "$m.native" --study "$STUDY" --models "$WORK/model/models.csv" --out "$WORK/ledger" \
  merge --history "$WORK/history" --supplement "$D"
python -m "$m.statistics.audit" --episodes "$WORK/ledger/per_episode.csv" \
  --models "$WORK/model/models.csv" --adaptive "$A" --st "$S" --current "$B" \
  --supplement "$D" --legacy-reset "$STUDY/reset/reset_pairs.csv" --out "$WORK/audit"
python -m "$m.statistics" --episodes "$WORK/ledger/per_episode.csv" \
  --models "$WORK/model/models.csv" --renderers "$WORK/ledger/renderers.csv" \
  --resets "$WORK/audit/reset_inputs.csv" --draws-out "$WORK/draws.npz" --out "$WORK/stats"
python -m "$m.check_movies" "$D" "$WORK/ffmpeg" --final
```

主控复算回读原生终局、观测时钟、动作块、噪声、传感器摘要与物理轨迹，按冻结的 `stages` 重新评分。独立核验使用 `statistics/physical.py` 的物理提起和终局几何计算，并独立检查接触事件、控制跟踪、数据集和模型身份。原始模型二进制另由存储端复读，不能仅凭终点 JSON 证明其存在。`evidence.py` 分别消费训练存储和两份原始数据存储的独立 SHA-256 记录。未脱敏的位姿表、逐帧哈希日志、四路图像、视频、权重和地址均留在私有存储中。

## 实验操作记录

本节记录已执行的过程。公共复算入口不会重新训练或派发场景。

1. 对已授权的可达主机使用 `survey.py` 搜索名称、训练清单、终点与闭环。在已有计算归档根目录以只读方式执行 `weight_audit.py`，对两个特征库执行 `bank_audit.py LONG SHORT`。使用 `inventory.py RUNS STUDY SURVEY NEW_AUDIT` 和 `protocol.py NEW_RUN RUNS NEW_AUDIT REV PACKAGE` 生成并固定计划。在 `missing_*.csv` 中，“缺失”表示启动时的状态。最终状态见执行清单。
2. 工作进程使用独立运行目录和 `CASR_DIRECT_TEMPORAL=1`，在导入模块前设置。工作进程必须通过 `scripts/adaptive_lease.sh` 的 UUID、源码和锁校验。在预检和六个匹配训练前分别验证两库的 90 个分片及两个父参照。通过 `python -m scripts.casr_direct_temporal.gates RUN` 后，按清单单卡执行 `python -m scripts.casr_direct_temporal.engine.fit MODE SEED`。没有复用已训练的父模型参数。
3. 终点通过 `gates RUN --accept MODE --seed SEED` 后，单模型运行 `scripts/adaptive_infer.py --run RUN --task recog07 --seed SEED --check MODE`。在相同步号 0、4、52 核对单条回放与混合批次，两种检查均保留原门槛。使用 `dispatch.py RUN MODE bind SEED` 固定模型和模型注册表，每条推理通道使用独立套接字。
4. 采集入口与进程级 Isaac 配置见[仿真协议](../../../scripts/casr_direct_temporal/sim/README.md)。两个通道分别派发 `dispatch.py RUN MODE issue SESSION RELEASE 0 1`，首场成功归档、计入预算后才派发 `1 60`。区间右端不含。收集器按相同划分执行 `collect.py STAGING ARCHIVE MODE BEGIN END`。记录原生终局后先校验每个归档成员，解码完整视频，再确认两个独立存储端的摘要，才释放临时缓冲。发生中断时必须先识别已有官方终局。
5. 评估保存首帧与全部后续帧。在时刻 t 发出的 16 步目标从专家命令 t 开始，控制周期 50 ms，每块最多执行 4 步。物理频率 100 Hz，每控制步包含 5 个物理步，最长 552 控制步。热身阶段的负索引取起始样本，真实历史长度是 min(t,31)，仅第一步屏蔽第二次读取。32 帧双指触觉始终保留。详见[统计口径](../../../scripts/casr_direct_temporal/statistics/README.md)。

## 推理回执和时钟

在私有运行目录使用相同环境复读服务日志。

```bash
python -m scripts.casr_direct_temporal.service_check --run "$D" \
  --short "$D/control/h200_evidence/control/logs/service_short01.log" \
  --current "$D/control/h200_evidence/control/logs/service_cur01.log" \
  --out "$WORK/service"
```

按模型、训练种子、场景和控制步配对服务端与模拟器记录。`deployment_latency.csv` 的 all 行按全部请求统计分位数。`episode_timing.csv` 按回合统计，`wall_time_delays.csv` 列出往返超过 10 秒的原始请求，仅描述等待时间。`event_readback.csv` 和 `unmatched_sensor_events.csv` 沿用归档事件匹配结果，不改变评分。

`historical_storage.csv` 中 `primary_reread` 表示本轮复读原始压缩包，`legacy_readback_receipt` 表示本轮仅可查历史校验凭据。新增 120 个归档包另在两份独立存储复读。原始大文件路径、外部存储索引和未脱敏日志留在私有包中。
