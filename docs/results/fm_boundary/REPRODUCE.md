# 复算路径与证据边界

## 固定版本和单位

- 本地仓库实际为 `/home/sia/Workspace/IROS2027/tacloop`，分支 `research/casr-tacmind-pilot`。开始时本地、远程均是 `20d1dd34bde11e863c7bb6664a0c31a4c82de0c5`，工作树干净。历史汇总中记录的审计修订是 `7770a6b`。重新构建 104 个权重的清单后，除生成清单的 Git 修订外逐字段一致。历史训练修订以 manifest 为准，不能用现在的 HEAD 代替。
- UniVTAC 源码 `d541e5568227ca3b66104d294f63c80acad7c52c`，数据 `e1aee7b0c95543b535e0146b2de3ee1bc6ddaabd`，IsaacLab `3c6e67bb5c7ada942a6d1884ab69338f57596f77`。四个 FM 的训练与缓存记录为 `771e0a5dd713a3331f0dfc052a1d1be7124c008e`。每个训练日志实际 8,000 步，batch 128，seed 0，训练窗口顺序哈希 `9bea9bed4bcd1526bf3c736377a5d40ebf546b751edf6ca5285201d0ec781acf`。
- `unidev01/policy/grasp_classify/vision_s0/policy.pt` 的 SHA-256 为 `5382814f248568ff069d16586eb78ca80edec5e0bbb2c8c999d1a89474961d0d`。历史 control02 / rgb01 部署包为 `72790bfbd4ab3f379665c196f6c741a243f0ab92269ced0a2efc9ed39a9fa0b8`。首轮只读复算后，判据提交为 `f03382e`，采集入口为 `e48387c`。新运行独立存放，原评估、权重、控制器、训练与成功判据不变。
- 除明确注明外，所有 t 为零基命令索引，J1–J7 对应前七个关节。轨迹中的臂为 rad，指位为 m。表中臂为 mrad，首指为 µm，`_SI` 保持原单位。轨迹以回合为统计单位。合并分位数时先求每回合 P50 和 P95，再取各自中位数，最大值跨回合取最大。相同场景的不同模型和补录不构成独立场景。所有比较为描述性结果。

## 从代码到接收端

| 环节 | 可检查的位置 | 核对内容 |
|---|---|---|
| UniVTAC 训练样本 | `scripts/univtac_data.py:protocol,sensors,aligned`、`scripts/train_univtac.py:prepare,load,policy_spec`、`scripts/train_openvitac_native.py:native_windows` | HDF5 依次为七关节、首指、次指。首指单侧位置除以 0.04 m，次指留在诊断中。当前 q[t] 配 q[t+1:t+17]，16 条 515 个有效窗，逐元素等于缓存。训练目标为绝对位置。 |
| 观测 | `scripts/openvitac_transfer.py:pack_history`、`scripts/eval_univtac.py:policy_input,snapshot,trial`、`scripts/univtac_worker.py:Policies.block` | 同一观测左填充至 32 帧，传最近 9 个状态、视频偏移 −6/−4/−2/0、双指 32 帧。先根据真实输入计算再另存 JPEG。Vision 沿原生路径，模拟器特权状态没有进入模型。 |
| 条件与损失 | `scripts/openvitac_fm.py:75,115–141`、`scripts/train_univtac.py:133–176` | 当前状态加 lag 1/4/8 的当前减过去，不除时间。均值和总体标准差用训练集 float64 拟合，标准差下限 1e−5 后存 float32。xτ=(1−τ)ε+τy，速度目标 y−ε，ε 为标准高斯，τ 均匀。三个独立生成器用 seed 加 1000/2000/3000。训练 BF16 自动混合精度。 |
| 推理 | `scripts/train_tacmind.py:noise,readout`、`scripts/openvitac_readout.py:build_readout`、`scripts/train_casr_crossed.py:bind`、`roboverse_learn/il/utils/models/flow_net.py:163–179` | 默认流 0 经 window_seed 与任务、场景、t、sample 在 CPU 产生 (16,8) 噪声。动作从纯噪声开始。本体经过线性 cond_embed 进入四层普通 DiT，首层后读取视频。每块独立采样，没有把旧计划后半块当作初值或硬约束。 |
| 积分和解码 | `scripts/openvitac_fm.py:sample`、`scripts/univtac_worker.py:71–110`、`scripts/fm_vision_probe.py:integrate` | H200 上原高精度配置，FM 张量 float32。τ 从 0 到 1，10 个显式中点区间，实际 20 次网络调用。先用起点速度求半步位置，再用中点速度推进整步。逐次检查半步、时刻、终点和输出。反标准化为 y × ys + ym，只有首指再乘 0.04。 |
| 重规划 | `scripts/eval_univtac.py:23–41,84–113`、`scripts/train_native_rgb.py`、`scripts/train_rgb_baseline.py:offsets` | 60 Hz 指令，每条 2 个 120 Hz 物理 tick。FM、ACT 取 [0,8)，DP 取 [1,9)。ACT 当前帧，DP 相邻两帧。DP 存 16 项，首项移出后重叠 7 项，不能补齐第 8 项。 |
| 物理 | UniVTAC `task_config/clean51.yml`、`envs/grasp_classify.py:78–112`、`envs/_base_task.py:883–1025,1030–1091`、`envs/robot/robot.py:138–157`、`envs/robot/robot_cfg.py:26–69` | pre_move 完成夹持并提起，专家 place 期间保持闭合。源码 move 默认 force=True，可直写整组位置。评估 qpos、force=False，单首指目标广播到双指。采集和评估手臂 PD 默认值分别为 80/4、1250000/2500。发布 HDF5 缺逐 tick 的强制写入记录，不能把源码差异当成单独的因果实验证明。 |
| 目标读回 | IsaacLab `source/isaaclab/isaaclab/assets/articulation/articulation.py:184–219,1057–1079,1848–1861`、`scripts/eval_fm_boundary.py:Observer` | 同一控制边界读 IsaacLab joint_pos_target、_joint_pos_target_sim 和 PhysX get_dof_position_targets。控制后第 t+1 行对应指令 t。读取关节速度目标与 PD 增益。读取当次观测双指 press_depth 图最大正压入，单位 mm，不能当成力。没有额外 render、step 或传给策略的状态字段。 |
| OpenViTac | `scripts/collect_openvitac_native.py`、`scripts/eval_openvitac_native.py:53–114`、`scripts/openvitac_native_worker.py`、`scripts/openvitac_policy.py:20–34` | 训练标签为当步专家原始指令的选取值，逐窗核对 commands[ticks[:,1]−1]。状态取双指均值后除 0.04 并限制 [0,1]。blocks 末维乘 0.04 后裁至 [0,0.039] m。核对 requested 与 120 Hz actual 逐 tick 重复关系，用 observed[2t]，最后不足 2 tick 取末态。actual 记录执行接口，未单独读回底层 PD。 |
| TacMind | `scripts/tacmind_features.py:windows`、`scripts/tacmind_rollout.py`、`scripts/tacmind_worker.py:86–100`、`scripts/tacmind_observer.py:256–307,343–361` | 当步专家指令，观测 9 维含独立双指，条件 36 维。控制器输入先乘官方 arm_scale 加 arm_offset，再与 arm_processed、applied_targets 和 joints[t+1] 比较。夹爪裁至 [−1,1] 后用各任务 closed / open 转成米。20 Hz、前缀 4，第二次 t=4，第三次 t=8。ACT 和 DP 只存执行前缀，重叠差留空。 |

源码位于 CASR 分支，外部仓库分别在 `runs/univtac_20261223/{UniVTAC,IsaacLab}` 和本地导入的 `roboverse_learn`。外部代码以训练 manifest 记录的文件哈希核对。

## 已运行的命令和复算方法

本地使用 `lfpilot` Python 3.10。下方 `D` 指本次结果。脚本拒绝覆盖已有输出，复算可用新的 `A`。图和统计脚本可直接读本地封存文件，无需再仿真。

```bash
cd /home/sia/Workspace/IROS2027/tacloop
export PATH=/home/sia/miniforge3/envs/lfpilot/bin:$PATH
export PYTHONPATH="$PWD"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=3
U=runs/univtac_20261223
D=runs/fm_boundary_20261225
A=$(mktemp -d runs/fm_recheck.XXXXXXXX)
python scripts/audit_main_artifacts.py --out "$A/original_inventory.json"
python scripts/fm_boundary_audit.py --inventory "$A/original_inventory.json" --out "$A"
python scripts/fm_reference_check.py --root "$A" --out "$A/reference_checks"
python scripts/fm_vision_probe.py prepare --source "$U/output/control02" --out "$A/jpeg_inputs"
for src in jpeg exact; do
    python scripts/report_fm_probe.py --source "$D/${src}_probe" --out "$A/${src}_metrics"
done
python scripts/verify_fm_campaign.py --root "$D" --name fm_native01 --out "$A/base"
python scripts/verify_fm_campaign.py --root "$D" --name fm_single01 --pair fm_native01 --out "$A/single"
python scripts/summarize_fm_boundary.py --root "$D" --runs fm_native01_verified fm_single01_verified --out "$A/review"
python scripts/fm_condition_projection.py --root "$D" --names fm_native01 fm_single01 --out "$A/projection"
python scripts/fm_evidence_manifest.py --root "$D" --names fm_native01 fm_single01 --out "$A/evidence"
python scripts/plot_fm_boundary.py --root "$D" --runs observed fm_native01_verified fm_single01_verified --out "$A/aligned"
python scripts/publish_fm_boundary.py --root "$D" --out "$A/public"
```

初次执行先单独运行 `fm_boundary_audit.fit` 拟合并保存 `D/training_reference`，再传入 `--reference "$D/training_reference"`。上面的无缓存路径将两步一起运行。全量重算需要项目外的原数据、权重、训练缓存和仿真日志。仅有 Git 时可查看 [已提交汇总](data/index.json)。验证权重、采集包和日志用 [evidence.json](data/evidence.json) 与本地 `D/evidence/evidence.csv`。

### 两机执行留档

下列为**已完成任务的命令记录**。它们需要授权的离线 H200 模型目录、匹配的 L20 Isaac 环境和只属于当前实验的输出名。记录用于核对，常规复算跳过这部分。原部署修订 `e48387c`，两次部署包 SHA-256 均为 `8b87c6660eb0341d927bbc5b0a8755ad86151a4b37cdbd43e6692be0622288f2`。在模型机用 `/data/wyx/casr_20261221/unidev01`，仿真机用 `/home/ubuntu/casr_20261222/uni51`。模型机无外网。文件以 `rsync -rt --checksum --partial-dir=.rsync-partial` 断点传输，仿真 `fetch` 按远端 SHA-256 清单核对，模型包逐项核对输入回执。

```bash
# 在本地核对实际执行的入口。三元组依次为主机、已认证的控制套接字、根目录。
stage=(bash scripts/stage_univtac_sim.sh "$U" "$L20" "$L20_SOCKET" "$L20_BASE"
       "$H200" "$H200_SOCKET" "$H200_BASE")
# 首次原版无损记录
"${stage[@]}" fm_native fm_native01 --accept-nvidia-eula
"${stage[@]}" fetch fm_native01
# 无损复算通过并记录 decision.md 后的唯一诊断
"${stage[@]}" fm_physical_zero fm_single01 --accept-nvidia-eula
"${stage[@]}" fetch fm_single01
```

H200 离线复算使用历史部署源码。将 `scripts/fm_vision_probe.py`、`scripts/fm_delayed_replay.py`、`scripts/fm_late_replay.py` 及 `D/jpeg_inputs` 传到下面的 `P`。两批无损输入由相应 worker 在 `P` 内产生。实际顺序是 JPEG 离线复算、原版无损采集、精确重放和 t=16 延迟案例、单变量闭环、后续改写复算。最后一步只读，无训练。完整原始模型输出、校验和控制记录都已下载。

```bash
cd /data/wyx/casr_20261221
source casr_offline_env.sh
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
export PYTHONNOUSERSITE=1 MALLOC_ARENA_MAX=2 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
R="$PWD/unidev01"
P="$R/fm_boundary_20261225"
S="$R/sources/72790bfbd4ab3f379665c196f6c741a243f0ab92269ced0a2efc9ed39a9fa0b8"
export PYTHONPATH="$S/scripts:$S" CUDA_VISIBLE_DEVICES=7
python -u "$P/fm_vision_probe.py" run --root "$R" --source "$P/jpeg_inputs" --out "$P/jpeg_probe"
python -u "$P/fm_vision_probe.py" run --root "$R" --source "$P/fm_native01" --out "$P/exact_probe" --lossless
python -u "$P/fm_delayed_replay.py" --root "$R" --source "$P/fm_native01" --out "$P/delayed"
python -u "$P/fm_late_replay.py" --root "$R" --source "$P/fm_single01" --out "$P/late"
```

## 字段与数据入口

| 相对于本地仓库 | 说明 |
|---|---|
| `runs/univtac_20261223/output/{control02,rgb01,replay02}` | 20 FM、10 ACT / DP、专家回放 13 和 83。每个策略原始包只有 result.json、trajectory.npz、rgb.zip，缺无损输入、压入深度和 PhysX 读回。专家回放按原脚本直接发送录制的 q[i]，只有 post，没有首帧 pre，不能把其早期差分当成同场景、同偏移对照。 |
| `runs/casr_main_experiments/reports/{artifacts_final,failure_analysis}.json` | 数据、权重与轨迹入口，具体来源逐行保存在 [per_episode.csv](data/per_episode.csv) 和本地 `D/observed/sparse.csv`。OpenViTac 原始指令来自 `runs/openvitac_20261215/native01`。TacMind 原始来源为 `runs/bench_dev_20261221` 与 `runs/isaac_visual_diagnosis`。 |
| `runs/univtac_20261223/output/{fm_native01,fm_single01}` | 相同协议的两批新增 Vision 回合。sim.log、exit_code、source.sha256、command.txt、plan.json、complete.json。各场景的 trajectory.npz 为原始预测、目标、q、物体和成功记录。controller.npz 给出接收目标、送模拟器缓冲、PhysX 回读和双指最大压入。rgb.zip 保留原生画面。 |
| `D/training_reference`、`D/reference_checks` | 原始训练集路径和哈希、归一化尺度、有效窗口、专家运动及第一份计划检查。 |
| `D/observed`、`D/{fm_native01,fm_single01}_verified` | 逐回合 episodes、每次规划 boundaries、所有轴有符号分解 signed、每个重叠时刻 overlap、前三次完整计划 plans、状态与逐步发令 steps、逐回合逐通道 per_channel 及聚合 channels。这些是 CSV。非 UniVTAC 的 steps 仅导出首四个执行前缀，完整回合仍用于所有时序统计并保留在原始文件。新增两组的 requests 同时保留 condition、x_native 和实际输入 x，通道分析按处理前实测回投。 |
| `D/{fm_native01,fm_single01}` | 190 和 55 份无损输入包及 inputs.json。每包有传入的 state、rgb、touch、vis、tact、本体条件、标准化值、噪声、输出。首三块另有中点轨迹。两组共有时刻的噪声逐元素相同。 |
| `D/jpeg_probe`、`D/exact_probe`、`D/delayed`、`D/late` | 含损预演、精确重放、延迟到 t=16 的案例、复发离线检查。复发检查按首次超过 50 及 t≥16 最大同刻改写选取相邻两次请求，只在原传感历史离线复算。八个固定噪声流 0–7，每次用原始任务、场景和时刻。draw 8 是重用首次整块噪声，未纳入样本标准差。 |
| `D/review`、`D/projection`、`D/evidence` | 轨迹与通道汇总、线性本体投影、逐文件证据校验。已入库 [data/index.json](data/index.json) 链接本地原件哈希。 |
| `D/aligned/first_three_plans.pdf`、`D/aligned/pages.csv` | 198 页，每条策略记录一页，含历史 188、原版无损 5、单变量 5。专家没有策略预测块，分开统计。每页选择第二次同刻改写的最坏关节，缺尾段时选实跳最大关节。圆圈表示实际下发，叉为同一条指令执行后的实测，后续动作仍来自正常重规划。 |

当步变化先在同轴上求有符号差，再作最大绝对差或 MAE。`old` 是前一份未执行尾部首项，`new` 是当前份的首个执行项。`prev`、`sent`、`pre`、`post` 分别为上一条下发、本条下发、执行前和执行后实测。跨平台采用各自前缀。首指物理变化分为首条相对初态的偏差、后续指令变化、两端跟踪残差之差。仅当差分区间横跨复位才计首条偏差。观察越界（含未重规划时刻）和作为输入的首次越界分别报告。历史 ACT、DP 和外部基线只作事后投影。任务失败时刻采用官方终止，筛查超限与任务失败的时间分开。

## 异常、限制与验证

- 早期 control01 日志有 BrokenPipeError，不能仅看退出码。control02 沿用完全相同的 plan，验证后仅复用 6 条封存回合。rgb01 的 Python 退出 0、外层桥接退出 1，历史 grep 无法识别回车后的 RESULT。调用原有 `report_univtac.verify_termination` 核对 10 条日志、调用数和传输收据。历史文件保持原样。L20 原始插入及预设目录核查只见稀疏裁剪文件和汇总，未见隐藏的完整轨迹。
- 本轮首次训练统计复算时缺 HDF5 解码插件，改为读取原项目已有的 Zstd 插件路径。稀疏旧记录用原 `report_tacmind_trials.clipping` 解码。历史 manifest 的 receipt 是映射，新采集的 receipt 是单个 SHA-256，后者的分项清单在 files。修正汇总读取后重新校验。失败尝试未计入结果。
- 无损复算在同一份 packet 内比较，不能把跨回合物理状态认作相同。所有轨迹涉及同一训练种子。复发离线复算沿用已经发生偏移的状态，不能据此推断提前干预后的整回合结果。控制器目标与实际力矩不同，未记录逐物理子步的接触力或底层约束冲量。
- `python scripts/check_forward.py` 通过 7/7。`pytest -q tests/test_fm_boundary.py` 通过 8/8。默认环境全量 137 通过、3 项因 PyAV 缺失跳过。只在测试进程临时暴露 RoboTwin 环境已有的 PyAV 17.1.0，`PYTHONPATH="$PWD/$D/checks_av/deps:$PWD" pytest -q tests/` 通过 140/140。日志见 `D/checks02` 和 `D/checks_av`。
- 在独立目录 `D/reproduced` 重新拟合训练统计并读取原始轨迹，复核原版与诊断记录。对上述流程生成的 10 组 CSV 和汇总图 `comparison.png` 逐文件执行 `cmp`，全部字节一致。汇总步骤沿用封存输入，未重复运行仿真或模型，198 页 PDF 单独以哈希核验。日志见 `D/reproduced.log`。
