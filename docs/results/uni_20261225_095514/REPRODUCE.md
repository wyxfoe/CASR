# S3 复算、训练来源与执行记录

2026-12-25 · `uni_20261225_095514` · UniVTAC `clean51/grasp_classify`。本轮封账。下面第一节读取已收集的证据，后面的派发命令仅记录本次历史执行。禁止把已有场次当作待跑场次。

## 1　从已有数据复算

完整原始包保存在本地持有数据的检出目录。仅克隆 Git 可以读报告和结构化结果，不含权重、视频、原始数据、日志或连接设置。必须保留归档源码及其对应 Git 对象。代码与上游 `tac-loop` 按本地原布局相邻。

```bash
export CASR_EVIDENCE_REPO=/home/sia/Workspace/IROS2027/tacloop
export PATH=/home/sia/miniforge3/envs/lfpilot/bin:$PATH
cd "$CASR_EVIDENCE_REPO"
R="$CASR_EVIDENCE_REPO/runs/uni_20261225_095514"
O="$R/orchestrator"
export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD/scripts:$PWD:$PWD/runs/fm_boundary_20261225/checks_av/deps"
python scripts/check_forward.py
python -m pytest -q tests/
bash scripts/s3_campaign_replay.sh
```

[离线复算脚本](../../../scripts/s3_campaign_replay.sh)会创建独立的 `orchestrator/checks/replay.XXXXXXXX/`，逐项执行以下检查。它不分配加速卡、不执行训练和仿真、不抽取新的试验样本。训练对齐包含对已有验证输入的 CPU 数值核验。

1. `s3_campaign_ledger.py` 从原始控制记录、物体状态、各端命令及传输证据独立计算分母、双垫命中、跟踪、三条通路和 GPU 时间。原始判定逐状态一致才接受。
2. `s3_train_report.py`、`s3_campaign_accept.py` 与 `s3_train_alignment.py` 逐项验权、重建训练抽样和验证导出。分别对照保存的下发前验收与三时刻的在线验证。
3. `s3_eval_verify.py` 独立核对两个新模型的全部请求、轨迹、控制器记录和原始帧。在临时目录重新封装视频。`s3_eval_report.py` 对历史 Vision 和两个新模型统一计分。所有样本按任务、模式、训练来源、场景和尝试号核对。
4. `s3_probe_report.py` 从原始无损请求及现有预测记录重建 15 个原始键、480 个唯一键及其配对。`s3_probe_figures.py` 重绘方向分布和首块曲线。每个原始键与噪声表中相应的 draw 0 完全相同。
5. `s3_campaign_report.py` 核对主表、逐场与逐噪声预测。`s3_campaign_publish.py` 对比训练 4 张、闭环 10 张和离线 14 张 CSV。独立视频清单只允许本地绝对路径不同，两份视频的字节哈希须一致。最终用 `diff -qr` 对照 `artifacts/verified/`。本轮已从新目录执行通过。

需要重新导出同步片时，只读取既有帧和状态。原件保留在 `artifacts/media`、`artifacts/S3_gallery` 和 `artifacts/S3_gallery.zip`。以下命令写入新的临时目录。

```bash
VOUT=$(mktemp -d "$O/checks/films.XXXXXXXX")
python scripts/s3_campaign_media.py --evidence "$CASR_EVIDENCE_REPO" \
  --run "$R" --out "$VOUT/media"
python scripts/s3_campaign_gallery.py --analysis "$R/eval/analysis" \
  --media "$VOUT/media" --out "$VOUT/S3_gallery"
```

## 2　版本、原始证据和实验边界

| 对象 | 取值 |
|---|---|
| 研究分支 | `research/casr-tacmind-pilot` |
| 共同起点与历史交付 | `2041245a1db2f7b40d5d5c4431c817e352ac66c3` |
| 三阶段远端代码 | `ad138fb28c6d6324abeab7033d8de4337576a9fe` |
| 归档 241 文件 SHA-256 | `35a26ac68c563342d79feb0e5c8da638d63c13c20921debdc9729e10d7edf4f2` |
| 官方 UniVTAC 版本 | `d541e5568227ca3b66104d294f63c80acad7c52c` |
| 官方任务源码 SHA-256 | `8fa90936310ff445a72eb716a53d68d88a4f6d272c4d684110f468cefcfcf500` |
| [预先冻结的协议](protocol.json) | `ced16595bf9b145123ce0bc52fefc00526fd0bd01ce9910c84bc03bc997357e9` |
| [作业和场景清单](plan.json) | `49249ee2ef6ecd772b6523d7706e6e72434ad546d65e84b0e2af2073a9b33642` |
| 数据划分 | `161d06fe1c802318d49947f12b8868094c1838c49c0e01bc6b1de097119afd6d` |
| 特征缓存 | `9673cbbbafabc269c9bbc09970ce4e2b022d7e5b54ee551c13653206f07c99fc` |
| 训练抽样顺序 | `9bea9bed4bcd1526bf3c736377a5d40ebf546b751edf6ca5285201d0ec781acf` |

[训练表](training.csv)列出各自训练版本、配置、训练采样顺序、初始化、权重及验收 SHA-256。[作业账本](ledger.csv)关联每场 `run_id/job_id/schema/mode/variant/seed/step/scene/attempt/trace_sha256`。历史 Vision 的训练版本 `eeff358`、闭环版本 `8fe2f8d` 与上次研究交付提交分别记录。训练前 10:04:53 UTC 写入协议及清单，10:04:54 完成三阶段锁定。训练、评估和离线 GPU 进程全程使用同一归档。

相对 `CASR_EVIDENCE_REPO` 的原始路径如下。`R` 代表本轮运行根，`mode` 为 parallel 或 query，`scene` 为 8800 至 8804。

| 证据 | 相对位置 |
|---|---|
| 原始基准、开发轨迹与缓存 | `runs/univtac_20261223/unidev01/`，历史训练入口另用 `runs/uni_20261225_083247/b/unidev01/` |
| Vision 权重和验证 | `runs/uni_20261225_083247/b/s3/train/` |
| Vision 原始回合、无损输入、验收 | `runs/uni_20261225_083247/b/s3/{sim,inputs,verified}/` |
| Parallel 与 Query 的终步模型 | `R/train/<mode>/01/train/{policy.pt,train_verified.json,manifest.json,progress.jsonl,validation_inputs.npz,val.npz}` |
| 新闭环 | `R/eval/<mode>/01/sim/<scene>_<mode>/{trajectory.npz,controller.npz,result.json,rgb.zip}` |
| 原始请求包 | `R/eval/<mode>/01/inputs/`，含逐请求状态、感知、噪声、积分与实际通路记录 |
| 逐状态轨迹及完整来源索引 | `R/eval/analysis/{projection.csv,videos.csv,checks.json}` |
| 离线 480 个首块 | `R/probe/records/blocks/<mode>_<scene>_<draw>/result.npz`，精确相对路径在 [noise_draws.csv](noise_draws.csv) 的 `result_file` |
| 原始 CLI 与进程 | `R/orchestrator/jobs/<job_id>/01/<role>/meta/{command.txt,process.json,exit_code}`，具体命令路径见 [processes.csv](processes.csv) |
| 原始日志与审查 | `R/orchestrator/{jobs,logs,checks,delivery}/`、`R/{train,eval,probe}/status.json` |
| 运行脚本归档 | `R/orchestrator/archives/ad138fb28c6d6324abeab7033d8de4337576a9fe/{source.tar,files.sha256}` |

本地 `orchestrator/checks/master/` 保留机器与进程标识。公开的 `processes.csv` 和 `training_checks.json` 使用统一的卡号别名，移除主机名与 PID。[checks.json](checks.json) 中 `files` 校验随报告发布的数据文件，`master_files` 对应本地独立复算目录，二者用途不同。报告、原始权重与研究结果分开保存。

## 3　实现与验收

- **模型来源**　[独立契约](../../../scripts/s3_campaign_contract.py)将本轮作业与旧 32 维的同名模型隔离。历史注册表按模式查找的 Parallel、Query 权重不适用。新训练清单没有预填历史权重。闭环派发前按批次、训练作业、S3、模式、native、8 维、seed 0、step 8000、配置和权重 SHA-256 核对。新入口保留原有 Vision 源码指纹及默认行为。
- **数据与训练**　[装载](../../../scripts/s3_train_load.py)与[训练](../../../scripts/s3_train_run.py)共用 `build_readout(mode, 8, device)`。输入先取未标准化原始列 0–7，首指单侧位置只除以 0.04 m 一次。训练集拟合四个统计向量，监督为示范 `q[t+1]` 起的未来 16 步实测位置。没有 S1 物理置零、重新平衡或新增截断。参数、训练时长、验证集误差与权重见 [TRAINING.md](TRAINING.md)。
- **加载和通路**　同构模型的 `fusion` 是普通属性，仅检查 state dict 形状不足。除严格载入外，[Route](../../../scripts/uni_eval_worker.py#L107) 观察每次真实调用的查询增量和直连残差。验收包括 4 个真实错配拒收、旧维度和回执错配的负例。每端验证轨迹 83 的 t=0、8、16，各时刻 20 次速度评估。三种模式的共享输入 12 项逐字节一致。三组 CPU 对在线验证最大机械臂差依次为 0.1194、0.1212、0.1075 mrad，首指为 0.1551、0.1639、0.1923 µm。这里的 CPU 误差与使用原计算精度回放 Vision 的五次零误差是两组不同核验。
- **官方闭环**　[原生执行](../../../scripts/eval_univtac.py#L71)经过预抓持后开始，位置目标、`force=False`、物理 120 Hz、控制 60 Hz。每次以 `noise(0, TASK, scene, t)` 开始，采用 10 步中点法、20 次速度评估，16 步预测，执行前 8 步或在官方终止时缩短。无平滑或重选。轨迹检查 `target[t]` 等于本次前缀，实测对齐 `q[t+1]`，物理步计数每条增加 2。首次、第二次和第三次规划另有积分记录。每场首请求前核对模型、回执与环境身份。
- **评分**　[官方几何复核](../../../scripts/uni_eval_metrics.py#L29)、[B 的轨迹统计](../../../scripts/s3_eval_metrics.py#L119)和[主控独立评分](../../../scripts/s3_campaign_score.py#L49)分别检查首达和成功。只允许目标首次成功或 300 步上限结束。错垫完整位姿只用于诊断。重规划同刻改写用 `predicted[k,0] − predicted[k−1,8]`，实跳用 `target[8k] − target[8k−1]`。两者均按七关节逐轴取绝对值再取最大。仅在 t=8 应用第二次门槛。表格同时保留更严格的全程门槛与最坏时刻。
- **离线**　[离线入口](../../../scripts/s3_probe_run.py)只读取自然初态包和各自权重。原始噪声复算通过后，Vision 复用五个 draw 0，再补 155 个键。Parallel 和 Query 各 160 个。相同场景和 draw 必须共享逐元素一致的噪声与初态。对每个 `mode/scene/draw` 只保存一个输出块。共 160 组噪声、480 块、9,600 次速度调用。验证集和单测不计入这些键。在线入口没有噪声选择选项。

## 4　算力、命令和时段

本地 CPU 使用 lfpilot，Python 3.10.22、PyTorch 2.7.0+cu128、NumPy 1.26.4、Matplotlib 3.10.9 和已有的 PyAV 17.1.0。导出使用 ffmpeg、ffprobe、Noto Sans CJK，Firefox 查看本地页面。

| 角色 | 环境 | 运行前资源 |
|---|---|---|
| 训练、策略推理、固定初态 | H200，驱动 560.35.05，Python 3.10.22，PyTorch 2.7.0+cu126，NumPy 1.26.4，Transformers 4.57.6 | 每卡 143,771 MiB，系统可用约 905 GiB，数据盘余 1.4 TiB |
| 单实例仿真 | L20，驱动 580.178.04，Isaac Sim 5.1，Python 3.11.15，PyTorch 2.10.0+cu128，NumPy 1.26.4 | 单卡 46,068 MiB，系统可用约 16 GiB，磁盘余 308 GiB |

下表按进程启动与结束时间显示，UTC，截到秒。完整时间与回执摘要见 [processes.csv](processes.csv)。锁按照实际主机与 GPU UUID 设置，下表卡号为展示别名。

| 作业 | 设备 | 2026-12-25 UTC | 交付 |
|---|---|---|---|
| train_s3_parallel | H200-0 | 10:05:01–10:07:05 | 8,000 步 |
| train_s3_query | H200-1 | 10:05:03–10:07:08 | 8,000 步 |
| probe_vision0 | H200-2 | 10:05:38–10:05:47 | 原噪声 5 块 |
| probe_vision-rest | H200-2 | 10:05:57–10:06:13 | 155 块 |
| probe_parallel | H200-2 | 10:07:35–10:07:52 | 160 块 |
| probe_query | H200-2 | 10:07:57–10:08:14 | 160 块 |
| s3_parallel | H200-0 / L20-0 | 10:07:36–10:13:41 / 10:07:36–10:13:43 | 91 请求，713 指令，3/5 |
| s3_query | H200-1 / L20-0 | 10:14:04–10:19:23 / 10:14:03–10:19:25 | 92 请求，720 指令，3/5 |

历史 Vision 另有 122 请求、964 指令、2/5。总计 305 个请求、6,100 次在线速度调用、2,397 条实发指令、2,412 个实测状态（含每场初态）。所有 10 个本轮进程均以 0 退出。训练与在线复用同一物理卡的时段无重叠。H200 最多占三卡，L20 从未同时运行两个实例。复查 GPU 进程、共享锁与本批进程均无残留。配置、身份和传输清单按 `attempt=01` 保留，未重复启动回合。

**历史命令记录**　[主控入口](../../../scripts/s3_campaign_launch.py)复用 `campaign_launch.py`、`campaign_launch_peer.sh`、`campaign_shared_ledger.py` 的归档、传输、物理卡和 Isaac 锁。每个双端作业经独立 SSH 标准流和 [socketpair](../../../scripts/casr_stdio.py#L29)相连，无共享监听端口。只给授权的仿真进程传递许可参数。下列是已执行命令的参数化记录。变量 GPU 对应当时锁定的物理 UUID，连接凭据不归档到 Git。

```text
python -u scripts/s3_campaign_launch.py pin --root "$R" --phase "$PHASE"
python -u scripts/s3_campaign_launch.py stage --root "$R" --phase "$PHASE" --job "$JOB" --hgpu "$HGPU"
python -u scripts/s3_campaign_launch.py start --root "$R" --phase "$PHASE" --job "$JOB"
python -u scripts/s3_campaign_launch.py fetch --root "$R" --phase "$PHASE" --job "$JOB"
python scripts/s3_campaign_accept.py --run "$R" --evidence "$CASR_EVIDENCE_REPO" --job "$TRAIN_JOB"
```

- `pin` 分别针对 train、eval、probe 执行一次。train 与 eval 的 `JOB` 为 s3_parallel 和 s3_query，probe 的 `JOB` 依次为 vision0、vision-rest、parallel、query。
- 每个训练任务 fetch 后先对 `TRAIN_JOB` 单独执行 accept，再放行相应模型。eval 阶段的 stage 另传 `--lgpu "$LGPU"`，start 另传 `--accept-nvidia-eula`。阶段输出和实际 argv 见本地 `orchestrator/logs/`、`orchestrator/jobs/`。启动入口拒绝同一作业的重复执行。
- 实际下发的四个入口是 `s3_train_run.py`、`s3_probe_run.py`、`s3_eval_worker.py`、`s3_eval_sim.py`。封存包哈希与相应两端记录的 SHA 均已对齐。

## 5　独立工作树、测试与异常

本地 `orchestrator/worktrees/{a,b,c,main}` 对应 `research/uni_20261225_095514_{a,b,c,main}` 四个隔离分支。A、B、C 使用独立的 train、eval、probe 目录。主控独占远端、公共契约、合并和推送。按文件前缀审查后逐个 cherry-pick，最终工作树相应作用域无差异。

| 分工 | 子分支提交，按顺序 | 主控集成提交，按顺序 | 独立测试通过 |
|---|---|---|---:|
| A 训练与对齐 | `f0d4b80` `1cf05e6` `af661bc` `be26b24` | `4f58285` `ba35613` `3a2186e` `ff99df9` | 48 |
| B 闭环与统一评分 | `dac8724` `d540c6b` `9c9227d` `64b4d0f` | `dc1aed9` `060ac30` `0a1a6f2` `fd0621e` | 63 |
| C 首块与噪声分布 | `38b1f84` `ce72548` `8889317` | `ad138fb` `d4def2e` `b67ade9` | 26 |

各组的回归用例有重叠，不能把三组数字相加。调度前冻结版本通过 `python scripts/check_forward.py` 的 7/7 与 `python -m pytest -q tests/` 的 268 项。集成版本通过前向 7/7、S3 定向测试 78 项、全套 315 项。实际记录保存在 `orchestrator/{runtime,integration,final_clean}_{forward,pytest}.log`、`orchestrator/focused.log` 以及 `orchestrator/delivery/`。

**异常与恢复**

1. 第一次本地准备 `probe_vision0` 时，旧主机映射没有 probe 键。出现 `KeyError` 的位置在远端部署前，未启动 GPU 进程，未产生离线键。失败现场见 `orchestrator/unstaged/probe_vision0_no_remote/` 与 `orchestrator/logs/probe_vision0_stage.log`。主控 `953eff4` 将新角色显式映射到已有 H200 主机。独立角色、作业键、设备锁及回执均保留。
2. 主控预审发现本地评分代码将模式索引写死为 0。`119b50b` 改为使用各自的模式索引并加强下发前核验。发生在消费两种新策略的结果之前，不涉及策略动作。上述两处是封存包与交付代码中已部署文件的全部差异。远端归档没有热替换。其余为后续新增的分析、测试和交付工具。
3. Parallel 8801 的 t=0 跨机请求异常延迟完整保留。既有证据不能拆分网络、排队与写盘。七场官方失败均保留，无缺失、补跑或阈值调整。五场 Vision 取自[历史批次](../uni_20261225_083247/b/README.md)，不与当前新回合混作同一次现场复位。

[研究判断](README.md) · [录像索引](video_index.md) · [数据与复算校验](checks.json) · [终步模型复核](training_checks.json) · [离线键检查](probe_checks.json)
