# Audit of the A/B/C/D mechanism screen

## 2026-12-30 · Cap Retrieval 跨设备复位与读取时间

[540 个直接配对](results/st44_45_20261230_022604/reset/reset_pairs.csv)的布局、第一份噪声和计数器一致。L20 与 RTX 5090 跨设备的 420 对均有瓶盖位姿差异，单轴最大约 0.00507 mm。无严格物理初态匹配可估，不能把该子集上的差值写成零。同在 L20 的两组 Long 与 Current 共 120 对物理初态完全匹配，RGB 首帧哈希仍不同。桌面兼容处理及适用范围见[设备说明](results/st44_45_20261230_022604/resource_plan.md)。

CASR 的本机独占、在线工作端与跨机往返 P95 分别为 128.52、144.48、215.15 ms。后两项均从 6,203 次自然请求各自汇总。仿真等待时物理时钟暂停，本机单次规划满足执行窗口无法推出端到端实时性。历史可见性只标目标位置，与纹理身份和最终策略选择分开解释。

## 2026-12-29 · 物理复位、观测匹配与触觉路径

**假设与对照**　核对物理复位相同、首个观测完全相同和触觉路径开放能否相互替代。对照冻结协议、请求摘要、已留存的原图、历史掩码及固定训练探针。

**实测**　[14:46 的复核](results/adaptive_20261229_013742/evidence_1446/README.md)中，Recog 07 的 1,848 对跨模式回合均满足物理复位匹配，首个双视角 RGB 包逐字节相同的为 0 对。首批场景 9000 的 Full 和 D 在相同位置和噪声下，两路图像的逐通道平均绝对差分别为 1.302 和 1.427，取值范围 0–255。两指图像完全相同。UniVTAC 预抓持后，实测初态严格相同为 0/90 对。已有初始触觉的 15 次 NF 仍要到第 8 步才开放历史路径。

**解释与局限**　严格复位约束关节、物体和目标位姿。不能用它推断相机像素相同，也无法从哈希差异判断其他场次的差异幅度。已有探针表明 NF 在有过去画面的训练窗口上对触觉有局部梯度，无法据此识别闭环中某条指令是否因触觉改变。独立训练的 NF 和 V 在首块动作不同，也不能被解释成首块使用了触觉。

**复核方式**　[分开核算首包与物理条件](../scripts/adaptive_first_packet.py)，[逐个 NF 请求核对时间和历史掩码](../scripts/adaptive_nf_clocks.py)。保留原有配对资格和官方计分。[回看 9106](results/adaptive_20261229_013742/HISTORY.md)时还要区分首触可读、撤离、转向和首次明确选择。

## 2026-12-29 · 终点模型的精度、路由与梯度口径

**假设与对照**　同一组权重和归一化发生数值回放偏差时，先固定原缓存、随机键、设备和批位置，再单独核对矩阵乘法精度。比较同一损失下单窗向量与批平均后的方向。

**实测**　Recog 03 的 Parallel s1，轨迹 20006、帧 0、draw 3、第 16 步 J2。H200 的 PyTorch `highest` 与历史最大差 14.419 mrad，恢复原 `high` 后首批 192 块逐值相等。四臂 state dict 形状相同，融合模式来自构造配置，应同时核实 manifest 和原生计算图。共享投影整体方向与分投影方向可能不同，负点积不等于合梯度逆查询。

**解释、局限与后续**　原生预测复核保留历史算术条件，局部梯度统一按 FP32 报告。不得用 CPU 重新编码的数值替代历史缓存，也不能由终点单次梯度倒推训练轨迹。详见[逐调用精度记录](results/hybrid_audit_20261228_230819/data/recog03_calls.csv)及[复核说明](results/hybrid_audit_20261228_230819/REPRODUCE.md)。

## 2026-12-28 · UniVTAC 目标距离与闭环初态

**假设与对照**　核对视频标注和官方位姿记录的物理单位，并分别比较相同场景编号的 RGB 与双指模型在预抓持后的实测值。

**实测**　`report_univtac.assess` 的汇总字段已换算至毫米，返回的距离序列仍为米。首次离线渲染直接标成毫米，使画面读数缩小 1,000 倍。对标注做单位换算并加入回归测试后，使用原始 PNG 重新导出。10 条轨迹及全部评分一致，20 条无文字相机视频的哈希保持不变。场景 8801 两次 DP 的初始物体位置差为 0.026 mm，预抓持后机械臂最大单关节差为 191.26 mrad。ACT 对应关节差为 133.90 mrad。

**解释与局限**　相同编号可配对，不能视为机械臂初态完全相同。两个外部基线的 RGB 与 VT 共 20 场，模型输入时刻的首指位置除以 0.04 m 后范围为 0.16338–0.18774。计入 DP 重复首帧的 233 个输入时刻中没有越界。历史范围裁剪在这些样本上不会改变数值。

**下一步**　论文使用[已核验视频及输入索引](results/vt_baselines_20261228_173154/video_index.md)，保留逐场初态差异和失败记录。

## 2026-12-28 · DP 重载检查取决于噪声调度器的瞬时状态

**假设与对照**　固定真实观测、权重与初始噪声，检查 LeRobot DP 在零更新反传之后与 safetensors 重载之后是否输出相同的完整动作块。另在同一对象上对照训练损失使用过的调度器和计算损失前保留的部署调度器。

**实测**　首次 UniVTAC 检查失败，三个来自训练首批的样本共 384 个输出标量，最大绝对差 0.000290632。diffusers 0.33.1 的 `DDIMScheduler.add_noise` 会把不在权重文件中的 `alphas_cumprod` 移到 CUDA。该系数数组搬回 CPU 后逐值相等，但使用两种设备状态采样，最大输出差复现到同一个数值。沿用历史 RGB 终步 EMA 的部署路径，重载差和显式初始噪声与原生采样差均为 0。校验容差未变。

**解释与局限**　这个差异发生在混用训练实例和部署实例的自检中，不能据此解释实际任务失败。首次自检没有调用优化器，没有进入仿真。正式训练、终步 EMA 与在线模型沿用原生调度器。

**下一步**　复算时使用[实际部署检查路径](../scripts/vt_baselines/training.py)和[本批次协议](results/vt_baselines_20261228_173154/PROTOCOL.md)。历史 RGB 的夹爪状态有范围裁剪，新 VT 使用不裁剪的第一指位置除以 0.04。18 条示范上的最大差为 1 个 float32 舍入单位，不能从示范推断所有闭环状态都在范围内。

## 2026-12-26 · Recog 07 的单样本一致性与跨设备动作差

**假设与对照**　同一策略、输入字节和噪声能否在冻结特征的批量验证与在线 Worker 上产生接近的 16 步动作？预先固定示范 1201007 的 t=0、4、52 和全块最大差 5 mrad、夹爪 0.05。另在 Worker 所在卡核对单样本原生调用，要求逐值相同。

**实测**　[部署明细](results/recog07_s3_r4_l16_freeze_20261227/deployment_checks.csv)保留未通过的检查。R4 Query 在 L20 的 t=4 单样本调用完全一致，但相对 H200 批量验证的全块最大差为 29.527 mrad，前四步为 11.922 mrad。同一输入的视觉特征相对 L2 差为 3.993%，低于 5% 的特征门槛。R4 Vision 和 Parallel 在该请求的全块差分别为 1.071 和 0.994 mrad。改由原训练环境 H200 部署 R4 Query，三个请求的视觉特征与缓存逐值相同，最大动作差为 0.509 mrad。两次部署核验均未进入仿真。

**解释与局限**　逐值一致的单样本对照可排查请求打包与解码，仍须检查相对缓存的最终物理目标误差。上述值未单独分解硬件、批大小与数值计算路径的影响。仅 R4 Query 使用 H200 推理，其余五组使用 L20，所有仿真均为 L20。报告跨设备限制，保留原容差和失败回执。

**下一步**　随[封板报告](results/recog07_s3_r4_l16_freeze_20261227/README.md)交接，不增加复位或额外实验。

## 2026-12-25 · 三个容易改变视觉历史结论的时间边界

- **首触时刻和可读请求有别。** 100 Hz 连续五次载荷要到第 5 次才能确认。常规开发 4/20 的确认请求比起点代理晚一轮。再核对胶垫新图像，专家训练有 36/80 条、验证有 5/10 条比起点代理晚一轮。要追溯生成动作的请求。[逐事件](results/timeline64_20261225_111130/events.csv)
- **目标标签和输入分开计数。** FR3 的 stand_release 在 293 个未来动作区间里，却未出现在任何合法视觉或触觉输入里。两指各有 85,442 / 128,173 个相邻 JPEG 相同，32 行触觉历史只有 11–12 张不同图像。已核对段首，Draw 的抓管画面不能跨段使用。[逐段锚点](results/timeline64_20261225_111130/clock/fr3_anchors.csv)
- **可见位置、相位和记忆容量是三种量。** 接近时刻被包含不代表恰好采到，更不能代替实际像素。L4 和 L16 的端点相同，后者保住原生近期信息。两路共 64 个视觉向量只限定输出。D32 的输入为 12 MiB，峰值 allocated 1690.32 MiB，不能用最终特征的 128 KiB 代替。计时必须分开冷启动、独立 GPU 事件和全请求墙钟。[计时与指纹](results/timeline64_20261225_111130/perf_summary.csv)

[完整核查](results/timeline64_20261225_111130/README.md)保留了开发缺图、工作区角色冲突、独立审查未知与首次封包失败。

## 2026-12-25 · S3 的权重身份、复位与选向

- **同名模型可串用。** 旧注册表按融合模式返回的是 32 维历史权重，且 `fusion` 是普通属性。新入口先按作业、维度、训练步、配置和终步摘要验权，再对每次调用检查实际残差。4 个真实互换负例全部拒收。旧入口未改。[终步校验](results/uni_20261225_095514/training_checks.json)
- **同场景仍需核对复位。** 8801 的 Vision 与 Query 初始 J3 相差 116.04 mrad，物体位置差仅约 0.02 mm。固定历史观测回答第一块的策略差异，不能代替后续真实闭环。[逐对复位](results/uni_20261225_095514/pairs.csv)
- **第八步的符号不够。** 8803 Vision 在状态 8 为 +0.90 mm，状态 9 为 −2.91 mm。首块第 16 步 J7 已为 +44.97 mrad。Parallel 的物体到状态 250 才回到正侧，仍超时。保留同一帧三轴和姿态判据。[位移与首达](results/uni_20261225_095514/README.md)
- **历史首帧的可识别范围。** 五个无损包都把初态重复为 9 个状态、4 帧图像和 32 帧触觉。初始动作改变不能证明不同历史帧被重新选择。每种策略的 160 个离线键只来自五个观测。[输入核验](results/uni_20261225_095514/observations.csv)
- **端到端计时。** Parallel 8801 首次跨机往返 29.777 秒，模型计时 93.482 ms。全部 305 个请求往返均超过 133.33 ms。仿真等待，场次保留。未查明长等待具体环节。[逐请求记录](results/uni_20261225_095514/requests.csv)
- **本地调度和评分。** 初次准备 probe 时旧主机映射缺键，发生在远端派发之前。主控初版评分索引固定为 0，已在读取新策略结果前按真实模式修正。部署包不变。[异常与恢复](results/uni_20261225_095514/REPRODUCE.md)

## 2026-12-25 · 复发时间、错垫与历史记录覆盖

- [四策略证据](results/uni_20261225_083247/a/TRACE.md) 中 S1 的 20 个首次请求均未处理，后续 302/302 个请求至少有一个首指差分触发。越界物理量置零后仍按训练均值与分母变换。这里的触发率不能外推到其他传感器。
- 场景 8801 的 Query 在状态 32 水平接近，高度仍差 20.695 mm，下一状态就回退，t=40 才触发首警。警报不能倒过来解释先前的选向或回退。记录 t 对应执行前状态，执行后使用 t+1。三种 S1 的实际通路已逐请求检查。
- [训练与部署](results/uni_20261225_083247/b/TRAINING.md) 使用相同样本顺序。更改本体投影维度会改变随机初始化的消耗，不能当作仅删列的同权重干预。全程 MAE 低还可能由长期停在错垫造成。跨机诊断等待含通信，不能视为网络前向时间。
- [六任务原始覆盖](results/uni_20261225_083247/c/METHODS.md) 规定稀疏终局、补录、专家及预设分开。静态 Parallel 9001 原始峰值 7.3207，补录峰值 1.0590。不能借用补录的逐步时序定位原始峰值之前的第一个物理偏差。

## 2026-12-25 · 首指微动和重规划的反馈

- 首指单侧位置 / 0.04 后差分的最小标准差 1e−5 在物理单位仅 0.4 µm。成功专家回放也会超出
  FM 训练范围。绝对位置和 lag 1、4、8 要分开查，t=1 已经发生的变化直到 t=8 才作为条件进入模型。
- 相同场景种子无法保证预抓后 q 相同。JPEG 回放首个动作块最大误差 13.49 mrad。
  无损输入、特征和噪声可对各自回合精确重放。不要用不同回合之间的差当作配对输入的求积误差。
- [实际诊断](results/fm_boundary/README.md) 中第九条恢复不能保证全程无异常。8801 后期即使三项均设为物理零仍然发散。
  对 TacMind 插入原始轨迹缺字段的部分必须与补录分开。5σ 是检查线，任务之间的原生速度范围也不同。

## 2026-12-25 · 同刻计划与跟踪不能混用

`max(abs(target[8]-q[8]))` 同时包含前步欠跟踪、旧计划自身增量、重规划改写和下发转换。逐轴相加后才可取绝对值。UniVTAC 的 228.39 mrad 是目标与实测之差，原始 20 条 FM 同刻计划改写为 221.06 mrad。DP 把首个执行项对齐索引 1。OpenViTac 用 120 Hz 实测中的第 16 帧，TacMind 需比较物理关节目标并区分第 4 与第 8 步边界。见 [预案](results/fm_boundary/PREREGISTRATION.md)。

## UniVTAC policy and launcher evidence, 25 December

* The RGB trial simulator exited 0. The old launcher exited 1 because its
  line-start grep missed all ten carriage-return-prefixed RESULT records.
  Both logs are retained. Only that known archive is accepted after checking
  its digest, all ten unique rows, worker request count, successful interpreter exit,
  transfer hashes, state traces and official terminal predicates. Subsequent launches
  normalize the log reader's line endings. No simulator output or action is edited.
* For all 20 FM rollouts the first out-of-training-range condition occurs
  at the second request, 8/60 s. The three finger difference scales at lags
  1, 4, 8 are 0.400, 0.787, 1.344 micrometres. The largest standardized finger
  difference at that point ranges from 7.48 to 92.56. The largest absolute
  arm history score is 1.73. Normalization matches all four saved checkpoints.
  Report both the command relative to the pre-step state and tracking error
  after the command. The logs do not establish what caused the large command.
* Under the official pre_move planner, matching scene IDs across the six policies
  allows up to 0.5775 mm object position difference and 0.18943 rad norm of
  initial joint differences. Do not claim matched joint state. The two successful
  validation replays use different scenes from the policy trials.

## Native evaluation and replay, 24 December

* At UniVTAC d541e55 the standalone smoke script requests `eval_test`, while the
  PD configuration accepts only `collect` and `eval`. The official replay and policy
  evaluation both use `eval`. They do not require changing the controller. Isaac 5.1
  must load its bundled CUDA 12.8 PyTorch libraries together even when the compiled
  extensions use the CUDA 12.6 toolkit. The cuRobo planner also needs scikit-image
  at scene construction. Importing the library alone does not exercise this path.
* Recog 07 scale_085 reached 20 validated results and a final simulator receipt.
  The forwarding client exited 143 before the remote process finished. Its final
  shell exit status and source sidecar are unavailable. The local source archive
  and all 30 received files are retained. The simulator, policy worker, shell
  entry and observation scripts match the first two looks. Count each scene once.
* A moving time stamp cannot validate a tactile video. At Recog 03 seed 9000,
  ACT, ACT Tactile and Diffusion Policy have one unique raw CRC on each pad.
  The sustained contact records are also empty. Recog 07 Hybrid has one unique
  left frame and 11 right frames. These are sensor observations in the recorded
  runs. Keep the videos and flag the still intervals.

## Completion and numerical cross-checks

* Hardness stage01 ran seven complete rows using the initial IPC wait, then nine with
  the longer host wait, as traced by the launch logs ending NiiByQu6, LHYd7XXj and
  XMU5wj46. Kit did not publish the process-local timing ledger. No exchange duration
  or count was imputed. The supervisor now records the wrapper hash, requested timeout
  and completed file hashes separately even if the child skips Python cleanup.
* A dropped plug in the Dynamic 00 Parallel replay travels metres. A float32 vs float64
  pose projection differed by about four micrometres at 8.1 m. The video renderer
  checks projection agreement with 2 µm absolute plus eight float32 epsilons times
  distance. This change affects only postprocessing. All scores and thresholds come
  from the original official records.

## Development IPC timeouts

OpenViTac Hardness Vision 7804 lost four attempts to the host's 20 ms tactile worker
watchdog at PhysX updates 1441, 2288, 1356 and 1384. Preserve these logs and incomplete
recordings. They are infrastructure errors. Count only full episodes. The opt-in
`--ipc-wait` recovery waits up to one second for the exact same target step in the
original exchange call. The default bounded lag, stale frame checks, actions, physics
clock and task criteria are preserved. Keep per-process `ipc_*.json` receipts with the
corresponding completed episode names. Wall-clock throughput may differ.

## Development control recordings

* The historical insertion ledger contains clipped targets only on out-of-bounds
  steps. A repeated seed may follow a different path. Keep its object states separate
  from the original command timestamps. The first Precision 04 Parallel 9001 clip
  was −1.00299 at step 3, the first magnitude above 1.1 occurred at step 205 and the
  peak was +7.32071 at step 278. The original episode stores no synchronized poses.
* A PhysX callback without any actor headers cannot establish absence of contact.
  The two collider meshes give sampled separation at 20 Hz. Use the native filtered
  gel and case histories at 100 Hz for gripper contact. A near mesh gap cannot
  establish an impulse or the absence of contact between samples.
* Recog cap #0 is smooth. Resolve the horizontal cap using the task goal and verify
  the per-body sensor filter order. For Recog 07, archive-vs-live first-frame arm
  errors exceed 5 mrad on Vision and Parallel. Offline and online singleton paths
  on L20 match exactly. Keep the two failed cross-device checks in the record.
* In OpenViTac, pad contact_count can be nonzero at rest. Use contact_vertices.
  A temporary loss of one pad does not prove a drop. The official release and
  retraction gate can fail even after placement on the correct plate.
* In Kit 6.1 publish the completed action traces and peer receipts before leaving
  the simulator context. The first M03 layout replay produced all four intact
  records but the outer script reported failure after shutdown. The six replay
  traces were independently matched to the original measured state sequences.

**M02.** The first g107 quartet had invisible targets in both recordings of layout 0.
The input check ran before the geometry comparison. All four recordings were reacquired
with identical parameters and retained separately. No geometry was dropped.
The ACT Tactile worker also needs the benchmark camera definitions through the dataset contract.
The first smoke job failed before training. Upstream archive v2 includes these sources.


**D01–D04.** The downloaded GSmini v2 release contains lossless H.264 RGB blocks.
The physical arm targets require the recorded affine transform. A table of measured
positions alone cannot certify action supervision. The two OpenViTac classification
tasks failed when expert measurements were replayed in place of commands on the
development seeds. Keep command replay separate from feedback-policy success.


**SIM-12 and FR3-01.** The first replay built the model under inference mode
and failed the native-prediction tolerance. The second hit a duplicate mask
argument on the loop path. We excluded both reports, kept the original
tolerance, restored the training-time construction and precision, and applied
the mask at the actual positional argument. Only report_03 enters the tables.
The first FR3 run (dit01) stopped with exit 143. All six modes were fitted
again in dit02. Checkpoint, validation and code hashes were verified separately
for the 5090 and H20 groups. The two Query controls are device-matched anchors.

**SIM-13.** The earlier FR3 encoder is a deterministic continuous autoencoder.
No evidence here compares a Gaussian latent VAE against VQ. A shared codebook
may use nearly every code and still assign identical sequences to distinct
masses at handoff. We count a geometry only once across the copied layouts.
The public simulations provide future states. The controlled layout benchmark
and FR3 provide expert commands. Keep these endpoints separate.

**SIM-14.** The first Hybrid report hit a structural-null assertion that
belonged to Query. Both paths are live in Hybrid. We restricted these
equalities to the disabled paths in Vision, Query and Parallel, added a
regression test and reran the report on the unchanged weights. The native
replay tolerance remains 1e-6. No failed report enters the release.

**SIM-07 through SIM-10.** In the released sorting videos, plate locations
are fixed. A class-to-side rule can solve the direction choice without reading
the location. In the live Weight task, the unused block also rests on a
class-dependent side. The new cohort fixes its position, varies plate layout
independently and reserves whole geometry groups. The first measured finger
position after lift was 2.936 mm. The old policies sent 4.018–4.165 mm.
The new simulator traces log the actual actuator command alongside the state.
See [SIM-09](EXPERIMENTS.md#sim-09) for the failed transfer attempts.

The later OpenViTac screen uses future measured joint states, a four-sample history and a
60 Hz observation stream. The operational reference in that screen is state hold.
The simulator's Panda scalar is the mean finger position in metres. The released
dataset uses the sum of the two finger positions divided by 0.08 m. Convert the scalar
by dividing by 0.04 m at input and multiplying by 0.04 m at output. A small measured
opening can occur even when the fingers close in empty space. See SIM-04 in the
[experiment log](EXPERIMENTS.md) for the recorded timeout. The FR3 audit below uses
the original command labels and is unchanged.

For SIM-05/06, the 464 windows outside the small, stable gripper-opening subset
contribute 95.88% of squared joint error for the shared-loop policy. They also
account for 93.07% of squared displacement from the current state. The subset
is defined by opening and its history alone. It does not identify the transition
to pulling or diagnose an architectural fault. In the stable subset, a direct
tactile residual outperformed the query-only model on all ten validation episodes.
See the [matched comparison](EXPERIMENTS.md#sim-06) before interpreting gains over vision.

This audit covers the original four training runs, common evaluation windows, baselines and
sampling diagnostics. The existing policy weights, target alignment, split and denominators are
unchanged. FIT-01 uses a separate run directory. See [the experiment log](EXPERIMENTS.md).

## 1. Metric definitions, as implemented

The source of record is `r2()` and `summarize()` in `scripts/eval_policy.py`. Predictions and targets are stacked to `(N, H, Da)` with `N` windows,
`H = 16` action slots, `Da = 8` raw action channels, and `anchor` is `a[t]`.

At horizon `h` with index `k = h - 1`, sum over windows separately for each channel.

- `SSE_c = sum_n (pred[n,k,c] - true[n,k,c])^2`
- `SST_c = sum_n (true[n,k,c] - mean_n true[n,k,c])^2`

- `D = true[:, k, :] - anchor`
- `SST_delta_c = sum_n (D[n,c] - mean_n D[n,c])^2`
- `action_r2  = mean_c (1 - SSE_c / (SST_c + 1e-9))`
- `delta_r2   = mean_c (1 - SSE_c / (SST_delta_c + 1e-9))` since the anchor cancels in the numerator
- `zero_base  = mean_c (1 - sum_n D[n,c]^2 / (SST_delta_c + 1e-9))`
- `adj_error  = mean over (n, k' < k, c) of (diff(pred) - diff(true))^2`
- `adj_variance = mean over (j < k, c) of var_n(diff(true)[n, j, c])`
- `adjacent_diff_nmse = adj_error / adj_variance`

The R² values give each of eight channels equal weight. These action errors use raw units
after `PolicyNormalization.raw_action`. Flow MSE is a separate objective in standardized
coordinates. At t+1 there is no adjacent transition, so the adjacent metrics are null.

The following two effects are preserved.

1. `adj_error` is uncentred while `adj_variance` is centred. A constant predictor
   therefore scores `(mean^2 + var) / var`, which exceeds 1 whenever the mean
   transition is non-zero. Verified in `tests/test_metrics.py`.
2. `delta_r2` and `adjacent_diff_nmse` have `SST`/`variance` denominators that go
   to ~1e-6 for the least-moving channel. When the model's error is 100x larger
   than the motion itself, both explode. They are reported unmodified. They are
   not interpreted as model quality.

## 2. Training coverage and fairness

Replayed from the cache with the actual `episode_groups` and `batches` functions in
`scripts/train_policy.py` via `scripts/eval_baselines.py`.

| quantity | value |
|---|---:|
| training episodes in the split | 174 |
| training windows available | 83,311 |
| batches per epoch at bs=8 | 10,493 |
| steps actually run | 1,500 |
| fraction of one epoch | 14.3% |
| episodes actually visited | 27 of 174 |
| windows actually consumed | 11,907 |

The sampler shuffles over **episodes only** (`torch.randperm` over episode ids),
then walks each episode's windows in temporal order. The shuffle generator is
seeded `(seed + epoch) mod 2**64`, which is independent of the model RNG, so the
episode order is a deterministic function of the seed alone.

The old 12,450 count included unconsumed windows of the last episode. The actual
training iterator stops after 24 windows of ep012. The exposure hash over the
ordered episode counts is `38d7788f26eae7be`. A separate SHA-256 over every
ordered (episode, t) pair is recorded by `scripts/eval_baselines.py`.

Given the same groups and seed, all four policies used the same schedule. This is a
sampler replay. The manifests list 174 eligible episodes. Only 27 supply gradient updates.
The training-split normalizer and frozen tactile encoder use the wider training split.

The replayed order for seed 0 follows.

    ep188 ep199 ep161 ep144 ep064 ep125 ep179 ep038 ep082 ep086 ep203 ep214
    ep021 ep168 ep059 ep027 ep213 ep087 ep063 ep095 ep136 ep210 ep010 ep187
    ep123 ep056 ep012

The policy alone has 17,499,657 trainable parameters. The video projection and embeddings
add 542,208. Each original manifest records 18,041,865 total trainable parameters. The table
counts gradient participation in the policy alone after opening zero-initialized gates.

| fusion | total | receives gradient | idle | idle tensors |
|---|---:|---:|---:|---|
| vision | 17,499,657 | 16,710,664 | 788,993 | entire tactile branch (`casr.q_act/k_tac/v_tac`, `norm_z`, `tac_gate`) |
| parallel | 17,499,657 | 17,499,657 | 0 | — |
| query | 17,499,657 | 17,499,656 | 1 | `casr.tac_gate` |
| hybrid | 17,499,657 | 17,499,657 | 0 | — |

The idle count in the `vision` arm is the 0.79M tactile projection kept deliberately
so parameter counts match across arms.

## 3. Sampling-start audit (is any action R2 taken from a GT-contaminated start?)

- `scripts/eval_policy.py:97-99` draws `latent` from a seeded `torch.Generator` and
  passes it as `shape=` to `policy.sample`. All reported action metrics start from
  Gaussian noise. Verified.
- `compute_loss` is given the injected `noise` and `tau`, so the reported flow MSE
  is the training objective's value, not an inference result.
- `VisuoTactileFlowPolicy.forward` in eval mode calls `sample(shape=torch.zeros(...))`.
  Use `sample` with the original seeded starts in reporting paths.
- `scripts/check_roundtrip.py:42,61` uses `shape=x_tau`, i.e. the noisy ground-truth
  action as the sampling start. It is a determinism check only and must never be
  quoted as a prediction result.

## 4. Modality sensitivity (existing checkpoints, 128 val windows)

`sensitivity = ||a_real - a_intervened|| / ||a_real - mean(a_real)||`, with the
intervention being a deterministic donor swap of the whole modality sequence and
everything else held fixed. Values are per horizon, from the shipped run.

| arm | fusion / read | tactile -> action | video -> action |
|---|---|---:|---:|
| A | vision / fixed | 0.0000 | 0.0497 / 0.0512 / 0.0522 |
| B | vision / refresh | 0.0000 | 0.0419 / 0.0408 / 0.0433 |
| C | query / fixed | 0.1008 / 0.0986 / 0.0985 | 0.0504 / 0.0451 / 0.0491 |
| D | query / refresh | 0.0846 / 0.0899 / 0.0873 | 0.0278 / 0.0246 / 0.0273 |

(t+1 / t+8 / t+16.)

- A and B are exactly 0 because `fusion=vision` removes every tactile path, so the
  metric is structurally zero there and cannot be used to argue "tactile is useless".
- C and D are non-zero, so touch does reach the action whenever the query carries it.
- C is more sensitive than D on these probes. Changes in the output establish input
  dependence. Only paired error or behavior comparisons can establish its usefulness.

## 5. Current scope

| Check | Outcome | Evidence |
|---|---|---|
| Forward path and metrics | Seven forward checks, including fixed = reuse in eval, and four metric tests pass | `scripts/check_forward.py`, `tests/test_metrics.py` |
| Exposure and baselines | 11,907 matched decisions, 83,311 training decisions, 128 common validation windows | AUD-02, AUD-08 |
| Read swap | Four swapped runs plus original modes, all keyed to the original validation set | AUD-09 |
| Tactile and video controls | Paired on A and C, one sampling start, approximate phase donors | AUD-10/11 |
| Sampling and error decomposition | Eight starts on both read modes of every arm, 8,192 chunks | AUD-12/13 |
| State history | Training-only lag diagnostic, 128-window and complete validation probes | AUD-15 |

Open questions include independently annotated contact phases, a calibrated unloaded reference,
and the relationship between retrieval changes and downstream corrections. The trajectories
have no verified contact labels for a contact/non-contact split in this audit.

### Split identity across arms

The following eligible episode sets match in all four manifests.

    train sha256 7bbcc5a799...   val b7cf7c0f7c...   test f126e4e2df...
    used: train 174 episodes, val 22 episodes, seed 0

## 6. Historical 32-window smoke check

Per-dimension export, 32 held-out windows, raw action units. `hold` predicts that
the action at `t+k` equals the current action; its error is exactly the displacement
the policy has to produce, so `hold_rmse == motion_rms` by construction.

| arm | horizon | joints RMSE | hold RMSE | ratio |
|---|---|---:|---:|---:|
| A vision/fixed | t+1 | 0.1206 | 0.0047 | 25.7x |
| A | t+8 | 0.1254 | 0.0330 | 3.8x |
| A | t+16 | 0.1334 | 0.0582 | 2.3x |
| C query/fixed | t+1 | 0.1057 | 0.0047 | 22.5x |
| C | t+8 | 0.1084 | 0.0330 | 3.3x |
| C | t+16 | 0.1198 | 0.0582 | 2.1x |

Gripper ratios are 12.8× / 1.6× / 1.4× for A. The channel mean computed from held-out
targets is a descriptive comparison only (joint RMSE about 0.24). The ordering follows.

    hold  <<  policy  <  channel-mean predictor

The absolute-action R² denominator measures the spread of each channel across windows.
Approximating each window's pose can score highly while missing most of its future motion.
A single constant set to the evaluation mean gives R² close to zero. The small denominator
for delta R² is a separate issue. The 32-window ratios must stay separate from the
128-window paired results.

## 7. Baseline and queue audit, 2026-12-15

**Hypothesis.** The old queue had stopped without producing scores.
**Control.** Check processes, exit codes, arguments and parsed artifacts individually.
**Measurement.** The old random 20k probe finished and its scores were reproduced.
The launcher then used a missing path and printed ROUND_DONE despite the failed swap.
The numeric-only replacement reproduces the old metrics and the 11,907-window exposure.
**Interpretation.** `sample(load_cams=False)` still reads tactile images. Random
access to compressed streams can spend hours decompressing data a linear probe never uses.
**Limit.** A running process or completion banner alone cannot confirm a result.
**Next.** Compare episode and time keys, targets, anchors and prediction hashes.
See AUD-08 for the 128-window results and the two distinct hold references.

## 8. Intervention harness audit

**Hypothesis.** The previous intervention script could evaluate all selected windows as written.
**Control.** Trace the output of `held_out_windows` and the default tactile modes.
**Measurement.** Iterating over the grouping dictionary produced episode names,
while the next lookup required (episode, t). The default donor also had no implementation.
The legacy field `read_tv` is an L1 distance from the first solver call.
**Interpretation.** No score can be inferred from that harness before repair.
**Limit.** Matching normalized progress is a phase proxy. A training-average template
includes contact and cannot stand in for a calibrated no-contact measurement.
**Next.** Keep the two distances distinct. AUD-10/11 reproduced the original predictions,
donor sensitivities and the structural zero of arm A. Only paired error measures are used
when discussing predictive benefit.

## 9. Orthogonal energy checks

**Hypothesis.** The poor scores might arise from one unlucky start or a constant offset per chunk.
**Control.** For errors with time on the last axis, use `P = 11ᵀ/16` and `I−P` to split
constant and centered components per window, joint and draw. Compute the mean across starts
and the population variance for each projection. Reconstruct percentile intervals by literally
concatenating the sampled episodes, including repeated episodes.
**Measurement.** Across the eight arm/mode settings, 600 independent checks including 48 confidence
intervals matched the report within 3.33×10⁻¹⁶. In A/C the linear time trend explains 3.57%/3.55%
of total joint MSE. Other centered deviations explain 33.48%/29.90%. Joint first-difference
RMSE over all 15 transitions is .10934/.09318 against .00357 for hold. Each arm wins 0 of 128
windows against hold for t+1 and for the full chunk when comparing mean squared risk over starts.
**Interpretation.** A large offset coexists with substantial within-chunk errors. A single outlier
or start cannot explain the near-term deficit.
**Limit.** Correcting the offset with future observations is an oracle diagnostic. Centered
deviations can include timing errors and curvature. They do not identify jitter on their own.
**Next.** Reuse the same definitions on the fixed eight-episode fit check.

## 10. The two hold references have different inputs

**Hypothesis.** The current command may carry information missing from the measured joint state.
**Control.** Compare measured state to historical commands on training decisions. Test a Ridge model
with the current state and the backward difference over one decision interval. Keep labels unchanged.
**Measurement.** The closest historical command for joints is seven or eight frames earlier in
164 of 174 training episodes. The two-frame matched Ridge beats command hold on full-validation
joint RMSE at t+8 and t+16 in 22 of 22 episodes. At t+1 the count is zero.
**Interpretation.** Measured state history is a useful control at longer horizons. The eight-channel
average can obscure opposite trends for joints and the gripper.
**Limit.** The lag is descriptive. Tracking dynamics, collection delays and trajectory speed can
all contribute. The extra state history is unavailable as a direct input in the original policy.
**Next.** Keep the two information sets separate and report the gripper separately. See AUD-15.
