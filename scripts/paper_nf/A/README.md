# 外部基线审查与 Recog 07 ACT-Tactile 证据

本目录只处理外部开发基线。静态清单按原有训练种子和历史终局冻结，后续执行状态由主控账本管理。旧 RGB 均为单列对照。DPX 是 Adaptive 的内部残差对照，不占 DP-Tactile 的键。

## 本地 CPU 复算

从仓库根目录运行。RUNS 指向原始归档根，PUB 指向已提交的 docs/results，DEST 指向独立产物父目录。依赖原有 Python 环境及归档内的 HDF5 压缩插件。所有输出目录必须是新目录。每条命令串行执行。

```bash
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD/scripts:$PWD:${PYTHONPATH:-}"
PUB="${PUB:-$PWD/docs/results}"
python -m paper_nf.A.external --runs "$RUNS" --results "$PUB" --out "$DEST/external"
python -m paper_nf.A.legacy --runs "$RUNS" --results "$PUB" --out "$DEST/legacy_t1"
python -m pytest -q -p no:cacheprovider --basetemp="$DEST/test_tmp" tests/paper_nf/A
```

- external 交付 checkpoint_manifest.csv、per_episode.csv、main_results.csv 和 eligibility.csv。相对路径以 RUNS 为根。静态清单以任务、方法、训练种子、场景为键，15 个已有 VT 终局、55 个派发前候选和 80 个未核验到原生权重的键共 150 个。缺权重不进成败分母。旧 RGB 的 20 场仅出现在历史表。
- 原始 T1 终局由 report_tacmind_trials 与公开 nominal_sources、main_results 双向核对。legacy 另对 ACT-Tactile s0 的五场复算原评分器可判定的阶段，保留空值和不合格事件。690 次规划由已实发前缀复核，原请求包摘要缺失。9000 的两路相机只有 JPEG，双指为 PNG，可复核当前垫活动。9001 至 9004 无原像素。五场双视角均记未核验。
- U1 复用 vt_baselines 的终局、请求包审查与视频解码记录。从旧轨迹复算首达、成功、连续性和七轴跟踪 MAE，并核对原结果、请求清单、权重与视频摘要。rough 与 plain 的首达正确率等权，未到达计入各类分母。all_mae 为每场 mrad，汇总取场景中位数。各方法只计 s0，初始姿态可能不同，只按同场景描述。
- 两组目录均在最后写出 SHA256SUMS 与 READY。进入对应目录后可用 `sha256sum -c SHA256SUMS` 校验。

## 单场增量导出

EP 指向主控已验收的单场原始目录，MEDIA 指向其 extract 目录。第二条命令可直接用于已存在的 READY，无需重跑第一条。

```bash
python -m paper_nf.A.act extract --episode "$EP" --out "$MEDIA"
python -m paper_nf.A.visibility --episode "$EP" --score "$MEDIA/score.json" --out "$OUT"
```

extract 保留原生判据，核对四路原图、轨迹、逐次输入、动作与前缀，生成 score.json、summary.json、video.json、video.mp4 和 READY。visibility 只读原件与已封存的 extract，校验两份摘要并用原触觉评分器复核时钟。两者的 READY 均为目录内产物的 SHA256 字典。

| 文件 | 内容 |
|---|---|
| requests.csv | queue、mode、seed、scene、t 唯一定位请求。保留选择前、当次、之后，以及无明确选择的全部请求和末尾不足四步的前缀。 |
| actions.csv | request_t 关联请求。action_t 为 trajectory.npz 实发命令下标，offset 为块内位置，state_after 为动作后状态。sent_d 与 actual_d 分别为处理后目标和下一实测 TCP 相对动作前 TCP 的位移，单位 mm。 |
| events.json | 原评分器逐探查记录，另附同垫当帧活动。无事件为列表空值。 |
| summary.json | 终局身份、原始摘要、阶段时钟、分阶段请求计数与可见性。 |

测量沿用 adaptive_tac_visibility 的实测投影与 timeline_recog_pixels 的双尺度原判据。agentview 和 wristview 分列可见性、448 原尺度、256 诊断尺度与原因。current 为 1 表示至少一路可见，0 表示两路均不可见，−1 表示不可判。只测水平盖位置。诊断缩放独立于 ACT 的实际抗锯齿预处理。ACT 只接收时刻 t，history_source_indices 恒为空列表，history_supplies_position 不适用。不得将位置可见解释成识别了材质或实际使用了视觉线索。

触觉首次可读沿用 first_fusion_read_t，at_or_after_read 以发出请求的 t 比较，无读时留空。first_touch_tick 为从 1 开始的 100 Hz 力时钟。图像确认和 same_pad_active_at_request 分列，避免把过去图像当作 ACT 当帧输入。at_turn 使用错触放弃确认后到另一盖的 next_motion_t 所属请求。评分器要求三条连续处理后目标距下一物体至多 60 mm，且第 1 步与第 3 步实测距离均缩短。turn_new 为 1 表示新目标，为 0 表示回访。无实测转向时不以再次接触代替。多事件用竖线按事件顺序分隔。

## 权重、动作与归档键

| 开发基线 | 权重相对 RUNS 的目录 | 观测和执行 |
|---|---|---|
| Recog 07 ACT-Tactile | bench_dev_20261221/policy/act01/recog/07/act_tactile_s{0,1,2} | 九维关节，两路 448×448 RGB 和左右 320×240 GSmini 彩色原图。浮点除 255 后抗锯齿缩至 256×256，仅 RGB 做 ImageNet 归一化。ACT 零潜变量，预测 A[t:t+16]，执行槽 [0,4)。 |
| Recog 07 旧 RGB | bench_dev_20261221/policy/rgb01/recog/07/{act,diffusion}_s0 | 双 448 RGB，无触觉。ACT 执行 [0,4)，DP 的标签从 A[t−1] 开始，执行 [1,5)。 |
| U1 两种 VT | vt_baselines_20261228_173154/uni/models/grasp_classify/{act,diffusion}_s0 | 头、腕、双指四路 256×256，均做 ImageNet 归一化。ACT 两指独立编码，DP 共用视觉编码器。ACT 预测 q[t+1:t+17]，执行 [0,8)。DP 从 q[t] 开始，执行 [1,9)。 |
| U1 旧 RGB | univtac_20261223/rgbnative01/grasp_classify/{act,diffusion}_s0 | 双 256 RGB，无触觉，执行槽沿用对应的 U1 方法。 |

- Recog 07 以 20 Hz 发送七轴绝对目标和归一化夹爪指令，物理时钟 100 Hz，最多 552 步。原 ACT-Tactile 用训练集 80 段的全部 22,133 行拟合状态和动作统计量，float32 标准差下限 0.01。其余 LeRobot 原模型统计量按各自训练集复核，下限 1e−6。U1 的七轴状态和第一指位置组成八维输入，第一指以米除以 0.04，输出恢复米，控制 60 Hz，物理 120 Hz，最多 300 步。
- ACT 使用当帧、零潜变量，无时间集成。DP 使用前一帧与当帧，首帧按原协议重复。使用原 EMA 权重，DDIM 推理 20 步，训练时间步 100，clip_sample 关闭，每次在线请求一个采样。原 seed 0 的请求随机种子取字符串 `0/{native_task}/{scene}/{t}/rgb_dev` 的 SHA256 前四字节按小端解析。
- T1 原 ACT-Tactile 终局位于 bench_dev_20261221/l20/devrecog07acta/recog/07/act_tactile/results.json。U1 两组 VT 的原终局位于 vt_baselines_20261228_173154/uni/sim/{scene}_{policy}/result.json。脚本只读已有记录。缺失的 Recog 07 DP-Tactile 和 U1 s1、s2 不替换权重。

## 主控接口

以下只描述主控独占资源下的原生入口，CPU 审查无需启动。ROOT 下的 TacMind、hdf5、policy 可只读链接到已核验原件。CHECK 为一次性原生预检回执，REVISION 为部署修订。已通过的预检沿用原文件，run 重新核对输入哈希并保留两次代码修订。

```bash
ENTRY="$CODE/scripts/paper_nf/A/act.py"
"$WORKER" -u "$ENTRY" preflight --root "$ROOT" --revision "$REVISION" --out "$CHECK"
"$SIM" -u "$ENTRY" run --root "$ROOT" --revision "$REVISION" --worker "$WORKER" --worker-path "$EXTRA" --preflight "$CHECK" --queue "$Q"
```

预检只使用原验证记录的 0、31、63 三帧，三份权重共九次，零 reset。原生推理继承 tacmind_act_worker.Policy.predict，保留训练适配器与控制桥。主控锁定场景后原子投放 ready.json，字段为 seed、scene、checkpoint_sha256 和 out。目标后缀为 rollout/recog07/act_tactile_s{seed}/{scene}。active.json 为已领取请求，done.json 的 ok 表示归档完成，success 单独表示任务成败。异常时检查原生 results.json 与 failed.json，已保留官方终局不得重跑。队列无自动派发、恢复或重试。
