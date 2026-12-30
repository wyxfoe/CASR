# CASR 研究交接

## 2026-12-31 · Recog 07 的 Direct 时间上下文补齐

[中文研究报告](results/table3_direct_temporal_20261231_043228/README.md) · [论文 Table 3](results/table3_direct_temporal_20261231_043228/table3.tex) · [720 场原始计数](results/table3_direct_temporal_20261231_043228/per_episode.csv) · [CPU 复算](results/table3_direct_temporal_20261231_043228/REPRODUCE.md) · [验收记录](results/table3_direct_temporal_20261231_043228/verification.json)

本分支从 `1ab5b29` 继承 600 个历史开发回合，为 3 个种子的 D_SHORT 与 D_CUR 各补 60 场。共 36 个终点和 720 个唯一回合。新权重来自 6 次独立的 8,000 步匹配训练。新增 39 场成功、81 场有效超时。正式终局没有重跑。所有进程已退出，租约已释放。旧版命名为 Table 3 的实验只提供已有 Current 对照。

- Direct 的正确提起次数由 Current 的 16/60 提高到 Long 的 40/60 与 Short 的 44/60。对应完整任务成功为 14、24、25。Short 下 CASR 比 Direct 多完成 11 场，成功率配对差为 +18.3 个百分点，95% 区间 [+3.3, +31.7]。成功率的三项时间交互区间均覆盖零，Vision 在四种配置中的成功数均最高。
- Long 和 Current 在 L20，Short 和 Spatial Average 在 RTX 5090。两个渲染平台之间没有严格匹配物理初态的子集。同平台同场景的双视角首包也有像素差异。原 Long 的 180 个图像包只复用历史复读凭据，已重读原始终局、轨迹与本地视频。
- **已收口。** 仅使用 `bash scripts/casr_direct_temporal/reproduce.sh docs/results/table3_direct_temporal_20261231_043228 新目录` 即可用 CPU 复算。归档中的启动清单记录实验前缺口，不能用于再次派发。等待负责人审阅。

## 2026-12-30 · Cap Retrieval 的空间和时间对照

[4.4 与 4.5 中文结论](results/st44_45_20261230_022604/README.md) · [图 4](results/st44_45_20261230_022604/figures/fig4.pdf) · [图 5](results/st44_45_20261230_022604/figures/fig5.pdf) · [复算](results/st44_45_20261230_022604/REPRODUCE.md)

仅新增 V_SPAVG、D_SPAVG、NF_SPAVG、V_SHORT、NF_SHORT。15 个模型、300 场均有终局。另只读引用 V、D、NF 的 180 场和已封存 Table 3 的 120 场 Current。CASR 为 NF。历史局部信息保留时 Direct 的成功率高 20.0 个百分点，CASR 低 8.3 个百分点。CASR 长窗比短窗少成功 8 场。注意原策略与新变体使用不同渲染设备，详见[复位复核](results/st44_45_20261230_022604/reset/reset_summary.csv)。不可据此断言 CASR 更依赖局部信息或延长历史能提高成功率。

五组签发完毕。复核从空目录离线重建，不恢复训练或闭环。私有视频按[逐场索引](results/st44_45_20261230_022604/independent/video_index.csv)在各自批次的 `runs/` 下查阅。共享基线和 Table 3 均保留原版本。

## 2026-12-29 · NF 的开发集证据已收口

[中文简报](results/paper_nf_20261229_210100/README.md) · [数据表](results/paper_nf_20261229_210100/RESULTS.md) · [时间轴](results/paper_nf_20261229_210100/TIMELINE.md) · [复算](results/paper_nf_20261229_210100/REPRODUCE.md)。分支 `research/casr-nf-evidence-20261229_210100`，父提交 `ae61eb8`。旧 Adaptive 终局未改动，不恢复任何旧队列。

- 复用内部 660 场和外部 VT 15 场。仅用原 ACT-Tactile 权重补 55 场。Recog 07 的 ACT-Tactile 为 T1 1/15、T2 1/45。UniVTAC 两种外部 VT 均仅有种子 0，各 5/5。共 730 场已核验、80 个缺模型键不计分。旧 RGB 单列。
- NF 在 T1、T2、U1 分别为 8/15、20/45、13/15。T2 相对 D 多 2 场，差值区间跨零，V 为 28/45。NF 在 T2 选择前有 78 次位置能由过去补回，不能据此归因转向成功。
- 用户已完成 NF 离线推理，覆盖待核。使用[导入模板](results/paper_nf_20261229_210100/tables/nf_user_import_template.csv)与私有待审目录，禁止重复推理或用旧 Query、Full 代填。Recog 07 的 NF 独占计时亦待核对。当前不启动新实验。
- 私有批次 `runs/paper_nf_20261229_210100`。新增录像见 `M/external/media/<book>/video.mp4`，ep195 专家素材见 `D/fr3`。只公开相对索引与摘要。

## 2026-12-29 · Adaptive 已完成，等待审查

主目录为 [adaptive_20261229_013742](results/adaptive_20261229_013742/README.md)，独立分支 `research/casr-adaptive-adaptive_20261229_013742`。起点 `eddabf03`，训练 `44fef51`，部署 `5dd196e`。未合入默认分支。复算用[只读入口](results/adaptive_20261229_013742/REPRODUCE.md)，不要执行已封存的派发命令。新增预算为零。原 14:46 简报是中途记录，统一使用终局表。

- 90/90 份训练、T1 150/150、T2 450/450、U1 60/60，均有有效记录。417 次官方失败全部保留。模型与恢复状态留在 H200，传感归档按[逐场清单](results/adaptive_20261229_013742/data/archive_index.csv)查找。[同步与单场录像](results/adaptive_20261229_013742/video_index.md)可在授权工作区本地查看。全部服务、租约和派发已结束。
- T2 的 Full 对 DPX 为 14/45 对 12/45。三种子的成功差分别是 −2、0、+4。V 完成 28/45。U1 中 NF 比 V 多完成 1 场，Full 与 D 各 9/15。严格复位和首请求观测一致性见[输入核对](results/adaptive_20261229_013742/initial/README.md)。不能据此认定触觉调制历史查询稳定有益。
- [事后 NF 分析](results/adaptive_20261229_013742/comparison/README.md)与[触碰后再选择](results/adaptive_20261229_013742/after/README.md)单列。NF 首次请求虽然可取得双指数据，历史掩码令触觉无法影响首块动作。NF 未进入 F1，也没有 Recog 07 同条件独占测速。F2 与 V-Current、NF-Current 仅登记，未派发。
- 优先看 [9106 的相反证据](results/adaptive_20261229_013742/HISTORY.md) 和 9101 训练种子 0、2 的放置反转。旧私有归档测试锁定了公共工厂源码哈希，回放需检出原修订。新分支的测试与例外详见[核验记录](results/adaptive_20261229_013742/TESTS.md)。

## 2026-12-29 · Hybrid 诊断完成，等待研究负责人审查

[报告](results/hybrid_audit_20261228_230819/README.md) · [冻结口径](results/hybrid_audit_20261228_230819/PROTOCOL.md) · [程序和数据复核](results/hybrid_audit_20261228_230819/REPRODUCE.md) · [唯一权重清单](results/hybrid_audit_20261228_230819/data/policies.csv)

从 `03df6ed` 开始，三名独立 Agent 分别核验计算图、激活值与梯度。合计 96 份终点权重、132 个任务和模型组合。使用 FR3 dit02、TacMind 旧版 36 维 caps01/caps12、SIM-14 原始权重，旧 M04 与 S1 只做历史复核。无新训练、干预、仿真、测试集访问或真机动作。探针和测试均在独立目录。详细证据保存在 `runs/hybrid_audit_20261228_230819/`，TacMind 两项完整冻结特征保存在 H200 同名工作区。运行锁已释放。

**可用结论**　未发现通路串接、重复残差或门遗漏。主任务在共享触觉读出上的直连梯度为查询梯度的 5.07–7.11 倍。三个触觉注意力投影拼接后，90 个固定批次中直连梯度均更大，合梯度均未逆查询。拆开看，触觉注意力的查询和键投影各有 10/90 组逆查询。数据支持局部不对称与局部分歧。归档缺少训练中间态，无法证明它们导致性能变化。Recog 03 的 Hybrid 关节误差低于 Query，保留为反例。

**后续边界**　历史论文结果不变。继续区分终点梯度、物理动作误差和闭环成功。S3 没有匹配 Hybrid。未启动新模型、动态门控、追加干预或闭环。

## 2026-12-28 · 外部视触觉基线补充完成，等待论文审查

[中文研究报告与两张主表](results/vt_baselines_20261228_173154/README.md) · [复算入口](results/vt_baselines_20261228_173154/REPRODUCE.md) · [输入审计](results/vt_baselines_20261228_173154/PROTOCOL.md) · [视频索引](results/vt_baselines_20261228_173154/video_index.md)

- 从 `30846d5` 接续，独立批次 `runs/vt_baselines_20261228_173154/`。原始预测、训练日志、终步权重、双指与双视角原图、视频均已同步到本地。批次清单 `manifest.json` 的 SHA-256 为 `5383d272e2c475466507260f46095bfcd6cf894c38ed4ccaaaa1ba0d84b02ff3`。开发预算全部用完。H200 的 26 个训练锁、8 个卡锁和 L20 的 GPU、Isaac 锁均已释放。无待续跑任务。
- **FR3** 新增 24 个模型，历史 96 个模型只读复算。CASR 的关节误差在两套设备上都低于 Parallel，Draw 和 Dispense 的配对区间均在有利方向。Vision 在八个设备与任务组合中的七个更低。外部基线为 H200，必须与 RTX 5090、H20 两组分开呈现。没有真机闭环结果。
- **UniVTAC** 新增 2 个模型和 10 场正常闭环。ACT 的 RGB 和双指版分别为 5/5、5/5，DP 分别为 4/5、5/5。CASR、Parallel、Vision 分别为 3/5、3/5、2/5。DP 的平衡首次到达正确率为 66.7% 和 100%。8801 的两版 DP 预抓持后关节初态最大差达 191.26 mrad，不能作单因素因果解释。
- **验收**　[训练和仿真回执](results/vt_baselines_20261228_173154/release.json)、[测试](results/vt_baselines_20261228_173154/tests.json)和[评分哈希](results/vt_baselines_20261228_173154/audit.json)已归档。前向 7/7、专项 38 项、全库 595 项通过。复用时只执行 CPU 复算。Recog 07 封板和正式留出集均未动用。本轮停止，不自动安排追加实验。

## 2026-12-26 · Recog 07 收口，等待审查

**本轮已封板。** [主报告](results/recog07_s3_r4_l16_freeze_20261227/README.md) · [完整性复核](results/recog07_s3_r4_l16_freeze_20261227/acceptance.json) · [复算路径](results/recog07_s3_r4_l16_freeze_20261227/REPRODUCE.md)

- 项目键 `recog07_s3_r4_l16_freeze_20261227`，基准 `163c802`，正式执行代码 `5c95515`，独立传输包 `fc9a4ce`，终审代码 `1723f5a`。6 个模型均完成 8,000 步。30 次复位、30 次官方判定、10 次成功、20 次超时。北京时间 01:54:03 在原账本关闭派发，三端关闭标记相同。不得重开键、补场或追加实验。
- Vision 从 2/5 到 3/5，Parallel 从 2/5 到 1/5，Query 两窗均为 1/5，分别只在 9003 和 9001 成功。ΔCASR 为 +20 个百分点，来自 Parallel 下降。R4 Query 在 4 场正确提起后仅成功放置 1 场。该组因 L20 部署检查超限使用 H200 推理，其余五组使用 L20，详见[部署记录](results/recog07_s3_r4_l16_freeze_20261227/deployment_checks.csv)。
- 本地 `runs/recog07_s3_r4_l16_freeze_20261227/` 保留 `control` 账本与日志、`train` 断点、`rollout` 四路无损像素和轨迹、`analysis/videos` 30 份逐场与 5 份比较视频。完整特征在 H200。按[复算说明](results/recog07_s3_r4_l16_freeze_20261227/REPRODUCE.md)只读核验。最终代码前向 7/7，专项 159 项和全库 557 项通过。无新增授权。

## 已完成 · 2026-12-25 · 双平台时间轴与 64 token 计时

**当前停止，等待研究负责人审查。** [主报告](results/timeline64_20261225_111130/README.md) · [复算](results/timeline64_20261225_111130/REPRODUCE.md) · [数据字典](results/timeline64_20261225_111130/DATA.md) · [验收记录](results/timeline64_20261225_111130/TESTS.md)

- 唯一运行键 `timeline64_20261225_111130`，起点 `d762fa1`，分支 `research/casr-tacmind-pilot`。三组已封存，主控已复核、合并。角色末提交 A `6dc67d5`、B `174545d`、C `3204220`。代码交付点 `5bc7586`。新增入口均为只读研究或独立计时脚本。
- 原始归档、指令和日志留在 `runs/timeline64_20261225_111130/{recog,fr3,perf,integration}`。原始设备批次在 `perf/remote`，实际部署版本 `d287429`。H200 唯一租约 `lease01` 已释放，校验与 16 批计时全部退出 0。三组无待办、无新增后台作业。不要重派发、重冻候选或覆盖已有结果。
- Recog 07 的 14 次训练新增只补回一个特定位置，验证主票 0/10。后续探查有补充案例。缺图的 9002–9004 包含 10 条值得核对的 s1 非目标首触。FR3 段首已在持管，四档都不能恢复撤出前画面。不要把图像可见性当作 Query 收益。
- 唯一建议为保留 Recog 原生 R4 和候选 L16。若负责人后续确认，才考虑相同当前 9 维本体下匹配训练和常规闭环。本轮只用既有 36 维 Query 测算成本。未训练、未运行新闭环、未读取正式留出负载、未启动真机。

## 已收口 · 2026-12-25 · S3 触觉融合与目标选择

[研究报告与三行主表](results/uni_20261225_095514/README.md) · [版本与复算](results/uni_20261225_095514/REPRODUCE.md) · [视频时间点](results/uni_20261225_095514/video_index.md) · [作业账本](results/uni_20261225_095514/ledger.csv)

**本轮已完成，等待研究负责人审查。** 只读复用 `uni_20261225_083247/b/s3` 的 Vision。Parallel、Query 从相同随机初始化各训练到第 8,000 步，各完成 8800–8804 的五场自然闭环。全部预算已用完。无待补场景、失败重试或遗留 GPU 进程。不要把旧的 32 维同名策略加载到本轮。

- 官方成功 Vision 2/5、Parallel 3/5、Query 3/5。两种融合都只新增 8801 一次成功，plain 保持 2/2。8800、8803 都先到错误绿垫。15/15 全程满足连续性规则。
- 8801 的第八步方向差异在共用初态和 32 组共享噪声下稳定。各自复位存在 J3 差异。初始感知历史由重复帧填充，不能据此证明跨帧检索。Parallel 与 Query 的任务胜负相同。
- 原始证据、传输回执和 19 份录像在 `runs/uni_20261225_095514/`。直接打开 `artifacts/S3_gallery/index.html`。用 `bash scripts/s3_campaign_replay.sh` 从本地数据复算。环境及原始数据根见复算说明。
- 主控部署代码 `ad138fb`，集成后的公开表去除主机、PID 与设备 UUID。已核对 28 张分析表、305 次请求、2,397 条指令和 480 个离线键。全部失败均保留。无需重新派发或启动任何真实设备。

## 已收口 · 2026-12-25 · 三项并行研究

[四个研究判断](results/uni_20261225_083247/README.md) · [实际版本和复算](results/uni_20261225_083247/REPRODUCE.md) · [录像索引](results/uni_20261225_083247/video_index.md) · [结果清单](results/uni_20261225_083247/data/ledger.csv)

- 基线 `d3a135a`。批次 `runs/uni_20261225_083247/` 中 `a/`、`b/`、`c/` 分别保存独立证据。`orchestrator/` 保留实际运行清单、双端退出码及复核日志，`artifacts/UniVTAC_gallery/index.html` 可离线浏览。两项训练及 25 次新增开发闭环均完成，无待续任务。勿再次调度。
- [A](results/uni_20261225_083247/a/README.md) 沿用 Vision 的 `fm_single01`，其余模型沿用原权重。S1 有 14/20 完整成功、13/20 全程连续。8801 仅 Parallel、Hybrid 同时满足。Query 在高度达标前已回退。
- [B](results/uni_20261225_083247/b/README.md) 使用 seed 0、同 515 个训练窗口、每项 8,000 步。S2 成功 3/5、全程 2/5，S3 成功 2/5、全程 5/5。S3 的 3 次失败都先到错误的绿色目标。S1 保留为本任务开发参照。没有替换默认本体输入。
- [C](results/uni_20261225_083247/c/README.md) 对 196 次常规回合分阶段，50 次早期插入缺完整轨迹。240 条官方预设与补录、重试不进入常规分母。未发现足以把六项任务归为同一差分故障的证据。
- **停在研究审查。** 唯一建议是下一轮固定 S3，在同五个编号比较 Parallel、Query 和已有 Vision 的选向、全程连续性与官方成功。本轮未执行。不得自动启动新训练、正式评估或真机。

## 已完成 · 2026-12-25 · FM 重规划

[第九条指令报告](results/fm_boundary/README.md) · [复核命令](results/fm_boundary/REPRODUCE.md) · [预案](results/fm_boundary/PREREGISTRATION.md)

- 已复算七任务历史记录。UniVTAC Vision seed 0、8800–8804，`fm_native01` 0/5，
  `fm_single01` 4/5。早期改写受三个首指差分的放大影响。8801 后续复发，其他平台没有同样的早期证据。
- 本地 `runs/fm_boundary_20261225/` 保存训练统计、原始无损输入、噪声、逐轴结果、两组校验和 198 页对齐图。
  仿真原件在 `runs/univtac_20261223/output/{fm_native01,fm_single01}`。两机任务均已结束。
- 只保留显式诊断入口，原行为不变。停止在这批开发结果，不重复运行、不自动推广或选新模型，不计入下列 226 次开发主表。

## 最新交接 · 2026-12-25

[三基准结果](results/casr_development/README.md) · [D06](results/casr_development/d06_recommendation.md) ·
[命令与证据](results/casr_development/command_index.md)

- 已完成 226 条常规开发闭环与 240 条官方预设。最后九个预设的本地进程退出 0，逐组远端启动退出 0。
  原始文件在 `runs/bench_dev_20261221/l20/std07_*`，数据汇总在
  `runs/casr_main_experiments/tacmind_generalization`。其中 20 行 nominal 与常规闭环相同，禁止重计。
- 2026-12-25 06:32 UTC 复核本机、L20、H20 和 H200，无 CASR 训练、评测或采集在跑。
  `scripts/package_casr_development.py --verify` 检查交付内容，无须重新运行策略。
- Recog 07 默认环境 Query 3/5，Parallel 0/5，视觉 DP 3/5。预设下 Query 14/60，
  Parallel 12/60，Vision 21/60。没有稳定领先证据。完整报告与七份核心交付在
  `runs/casr_main_experiments/reports`，Git 中只留小型表格、图、文档、摘要与程序。
- 下一步是负责人审查开发结果。保持正式留出、真机运动和 1,800 次评估冻结。历史中所有计划均不能自动重启。
  长工作每 10 小时用新上下文 Agent 接续，按 AGENTS.md 交接。下文从新到旧保留历史。

常规开发闭环已经复核 226/226，训练 seed 0，三基准按任务单列。
`runs/casr_main_experiments/reports/{main_results,failure_analysis,deployment_efficiency}.csv`
与同名 JSON 可追溯到逐回合文件。325 条 H.264 共 135,953 帧，含多视角、历史短程和复现录像，
录像索引为该目录的 `video_index.md`。TacMind 逐步证据见 `runs/isaac_visual_diagnosis/README.md`。
UniVTAC 新增 RGB 对照 `rgb01`，10 条完整。复核日志须保留原启动器退出 1 和仿真进程退出 0
两个状态。第 9 步异常见 `univtac_grasp_classify/tracking`。
泛化只使用 Recog 07 的 12 种官方配置，凭日志、哈希与 `report_tacmind_generalization.py`
复核。下文为各阶段历史记录，勿依照旧分母重复提交训练或评测。

UniVTAC 首 20 次控制结果在 `runs/univtac_20261223/output/control02`，含 6 条复用，
模型和仿真通道的日志在同级 `logs/control02-bridge` 目录。用 `report_univtac_tracking.py`
对照训练统计与真实状态。正常 Recog 07 的场景 9004 有逐步记录，无原始 RGB，
时间轴从 `plot_casr_development.py --figures contact` 导出。

UniVTAC 官方重放通过 2/2。环境和入口见 `scripts/build_univtac.sh`、
`scripts/stage_univtac_sim.sh` 与 `scripts/univtac_peer.sh`。仅正式的 `eval` 支持本版控制器。
`scripts/report_univtac.py` 复核逐步评分、姿态、控制分频、动作前缀与初始状态，
将原版 10 fps 回放按 60 Hz 实际控制时钟另存。独立预设和测试集不得混入开发指标。

第三个公开仿真基准已确定为 UniVTAC。只做正常任务与官方环境预设。保留历史机理结果，
禁用新增干预。已完成 OpenViTac 56、TacMind 140 次正常闭环，权重、视频和回执留在 runs 下。
用 `scripts/compile_casr_results.py` 按原始评测源分离复现与得分，`scripts/audit_casr_media.py` 对照解码回执。
FR3 见 `docs/FR3_DEVELOPMENT.md`，未经另行授权不得启动机器人。

Recog 07 同步八策略片为 `runs/isaac_visual_diagnosis/recog_07/seed_9000/comparison_eight.mp4`。
普通 ACT 2/5、Diffusion Policy 3/5。OpenViTac 的 ACT/DP 使用
`stage_rgb_baselines.sh` 的 `rgbnative01` 组及 `run_openvitac_native.py --family rgb`。
旧五策略仍按原始协议校验，补充模型写在单独目录。泛化复算用
`report_tacmind_generalization.py`。UniVTAC 首个任务是官方 clean51 的 grasp_classify，
16 训练和 2 验证，视频和指尖图像来自官网记录，动作标签按官方未来实测关节位置处理。
使用 `fetch_univtac.py`、`univtac_data.py`、`stage_univtac_train.sh`。仿真结果应等运行回执。

两项插入专家和六策略视频已在 `runs/isaac_visual_diagnosis/{precision_04,dynamic_00}/seed_9000/`
同步，包含 `comparison.mp4` 和 `expert_vs_query.mp4`。核验记录见
`runs/casr_main_experiments/tacmind_insertion/insertion_diagnostics.{csv,json}`，补录不增加分母。
Hardness 内部 15/16，保留 7807 Hybrid 超时与四次 IPC 中断日志。恢复运行的证据要同时查
`transport_*.json` 和各启动日志，不能假定 Kit 一定会执行 Python finally。

四任务每项六策略的 120 次 TacMind 名义闭环复核完成。Recog 03 为 2/30，Recog 07 为 5/30，
两插入共 0/60。同步识别视频在 `runs/isaac_visual_diagnosis/recog_{03,07}/seed_9000/comparison.mp4`。
后续附加基线和标准泛化各自单列表格。Hardness 的触觉进程通信若超时，使用
`run_openvitac_native.py --ipc-wait` 并核对 `ipc_*.json`。不得降低物理频率或放宽允许的滞后。

2026-12-23 优先执行 OpenViTac、TacMind-Bench 和 UniVTAC 的正常闭环、
代表性策略、官方泛化与 FR3 离线部署准备。主指标仅为完整任务成功率。
不新增人为干预或新场景。旧消融和 M03 只作辅助证据。下文历史优先级不再生效。
Weight 五模型 20 回合与 Recog 内部 40 回合已核验。Weight 同步片为
`runs/casr_main_experiments/videos/openvitac_weight/seed_7800/comparison.mp4`。
Recog 07 Query 成功录像为 `runs/isaac_visual_diagnosis/recog_07/seed_9000/query/overview.mp4`。
UniVTAC 仅使用官方 isaac51 分支及同版本数据，独立目录 `runs/univtac_20261223`。
不启动真实机器人。

M03 已收口。视频在 `runs/casr_main_experiments/videos/m03_crossed/`，含 `comparison.mp4` 和
`handoff_quarter.mp4`。逐回合数据、配对和置信区间在同一实验根目录的 `reports/m03_*`。
跨机取回完成的 TacMind 回合后运行 `scripts/sync_tacmind_evidence.sh` 复核远端和本地哈希。


Recog 07 复现核对见 `l20/pilotpre03` 和 `l20/valrecog07singlea`。
运行 `stage_tacmind_sim.sh singleton` 前需要 1201007.npz 原始验证特征。
M03 用 `scripts/report_physical.py m03` 与 `scripts/render_physical.py m03` 核验和渲染。



Precision 04 的 Expert、Vision、Query 已在本机 `runs/isaac_visual_diagnosis/precision_04/seed_9000/`。
原始仿真结果在 `runs/bench_dev_20261221/l20/`，按运行名独立保存。
Weight 用 `scripts/run_openvitac_native.py` 连接传感器与原生模型，按完整回合续跑。
`stage_native_train.sh seed0` 只用于缺失的训练，已有 Weight 内部权重直接复用。



M03 的 `runs/openvitac_20261215/crossed/challenge_1222b/takeover` 已经 288/288，
原始复算为同级 `m03_full_1222.json`。单独的视频复现不计入这 288 次。
Recog 回放保存在 `runs/bench_dev_20261221/l20/replayrecog{03,07}a`。


当前只推进 M03 的 12 组、Weight 的 4 个场景、Recog 03/07 与两个插入任务的开发闭环。
使用 `research/casr-tacmind-pilot`，以 6cdc997 后续版本继续。禁止实际真机运动。
`stage_tacmind_sim.sh` 与 `stage_pi_control.sh` 支持 Recog。原 50 个插入回合没有录像。
重新录制的诊断场景不重复计入分母。


T01、T02 的 `stage_pi_control.sh check` 已在两项上重现第一帧。在线运行指定
`run` 和开发任务，完成后用 `report_tacmind_trials.py --pi05` 复算。
O01–O03 的四个内部模型由 `stage_native_train.sh` 调度，π0.5 由
`stage_openvitac_pi.sh` 运行。四步加载检查使用拉抽屉的前三个训练编号。
未确认正式实验时不调用留出划分。


## 主实验优先

仅按五个主任务推进 T01、T02、O01、O02、O03。开发预算不计入正式 1,800 次。
两项插入任务各有六个策略的三种子训练结果。D05 与 ACT Tactile 的 50 次
开发闭环均为零。第六种策略 π0.5 先在两台机器间核验第一帧，随后再上同一组开发场景。
OpenViTac 三项使用单独采集的真实指令，公开的未来状态标签不能直接用于下发。
OpenVTLA 还需要获授权的 AnyTouch2 权重。暂不追加机制消融或动用正式留出。


已核验 [M02 内容消融](results/tacmind_pilot/m02_content.json) 与
[π0.5 插入开发对照](results/tacmind_pilot/pi05_insert.json)。H200 的 `content01`
共 24 个模型，同一几何上 Query 空间均值为 152/288，时间均值为 286/288。
完整和全局均值分别为 288/288 与 0/288。Parallel 四组均为 288/288。
`pi01dev` 已完成 8 个模型，`pi12dev` 补充识别两任务其余 4 个模型。
L20 采集权重分拣第三条时受 32 GB 内存压力阻塞，保留前两条，改用每进程两条。
本机分担 Pull Drawer。三任务命令记录与训练入口为 `scripts/stage_native_train.sh`。


新增 M02 视频内容匹配重训方案，入口为 `scripts/casr_memory.py`。
π0.5 每个最终权重在 H200 用 `check_tacmind_pi.sh` 二次核验，配对报告由
`report_tacmind_pi.py` 生成。FR3 空间验证合并 36 个新增和 24 个复用的 H20 结果。


FR3 `time01` 的 48 次训练和验证复算完成，取滴管、滴碘伏的完整 Query
优于同机 Parallel，查询触觉干预区间仍含零。下一组为同机 Vision 和空间均值对照。
ACT Tactile 开发闭环每任务 0/5，和 D05 分开记录。详见[台账](EXPERIMENTS.md)。


完成 48 个连续 AE、144 个触觉消融策略和 12 个 ACT Tactile 的配对复算。
`docs/results/tacmind_pilot/extensions` 中 204 份记录分开于 M01/Loop 的 204 个模型。
Recog 03/07 八格中置换 Query 触觉的代价区间均高于零。四任务主模型
离线 RMSE 都低于相同更新预算的 ACT Tactile，Query 未稳定超过 Parallel。
H20 的 `time01` 使用训练与验证冻结特征。H200 的 `pis0` 仅用于 4 步原生训练及
重载核对，开发微调首批为 `pi01dev`，后续瓶盖种子为 `pi12dev`。
L20 的 `actprecision01`、`actdynamic01` 是 D05 外部对照。
OpenViTac 的 `native01` 仅作真实命令开发，和已发布的无动作数据分开。


D05 已核对 40/40 个官方回合。静态、动态均 0/20，各模型各 0/5。
L20 的两组完整命令记录位于 `d05precision01`、`d05dynamic01`。
`scripts/report_tacmind_trials.py` 从原始文件重算，正式测试保持封存。
H200 已完成 12 个 ACT Tactile、48 个触觉 AE 和 144 个 M04 策略，
待汇总。π0.5 的离线解释器、分词器和 812 个权重张量已在 H200 校验。
H20 补做 FR3 四子任务的时间槽对照，取训练及验证特征，禁止读测试集。


## 2026-12-22 · 新几何和架构对照

`challenge_1222b/offline01` 的 M02 完成。Query 正常 288/288，对调查询端为 0；
Hybrid 正常 288/288，换查询端仍 288，换直连归零。独立几何只有 12 个。
原验证模型全部冻结。在 `docs/results/tacmind_pilot` 可查 M02 和 204 个 TacMind
模型的逐项结果。Loop 与 Query 的误差差值在四项任务均跨零。
H200 `act01` 和 `sensor01` 分别承载外部基线和 M04，成功以完整输出文件为准。
原 `acts0` 缺少相机依赖，修复上游打包范围后的 `acts1` 是 10 步联调。


M01 的 48 个全视频与 144 个重训模型均完成，`report_matched` 复核通过。
在 16 个任务模型组合中，改变过去帧顺序的配对区间全部跨零。
M02 最初的 g107 在布局 0 两种质量下均未渲染出目标。保留原始数据，
仅按同几何重新采集完整四元组。原组不参与模型比较。


M02 复现原三几何验证的六种策略，种子 0 的六种干预预测最大差均为零。
M03 在四个原模型之外预设两种 Query 干预，分别只在接管首块换同布局异质量触觉，
或六次重规划均用同质量反布局的接触前视频。6 种执行次序平衡，共 12 组 × 4 场景 × 6 臂。
M04 保留共同尺度。每个任务的参考模板对照和窗口均值对照在不同卡上运行。


**D02 完成。** 静态、动态各一条训练示范回放成功。L20 运行名 `expert02`
只采纳 Precision 04，动态初始化失败，单独补齐 `cuda-core[cu12]==0.7.0`
后由 `dynexpert01` 完成。D05 运行名为 `d05precision01`、`d05dynamic01`。
不得把两个专家示范或预检成功计入策略成绩。


D02 的 `plan01` 按官方流程从两项任务各 80 个训练头生成，控制器与相机均 80/80。
Dynamic 00 的示范成功径向阈值是 2 mm，官方当前场景为 3 mm。原轨迹回放与
策略评分要分别标记阈值，禁止混合比较。40 次开发评估使用 9000–9004，
Precision 04 最多 293 步，Dynamic 00 最多 422 步。


## L20 和独立几何开发集

L20 的 `deploy01` 在线推理对齐已通过，共 24 个窗口，P95 最多 141.6 ms。
评分只认官方完整回合，单独的推理检查不计入 40 次。M02 采集目录为
`runs/openvitac_20261215/crossed/challenge_1222/expert`，预先固定 g100–g111，
每组含两布局与两质量。原始划分和所有正式测试仍未开放。


## 2026-12-22 · 论文实验批次

D03 已有 9 组完整回放，60 Hz 指令 9/9、未来状态 0/9。D05、X01、M01
已训练 48 个 H200 主模型，均有离线干预。当前证据支持检查视频历史和触觉直连，
没有支持查询稳定优于直接融合。详细数字见[台账](EXPERIMENTS.md)。
正式测试种子与 FR3 留出轨迹保持封存，推理时干预不能替代同条件训练。


## 新开发批次 · 先做控制接口与触觉查询对照

D01、D04 已完成，四个 GSmini 任务各 100 条，1,413 项场景资产齐全。
D02 已核对四任务 86,014 步物理目标与 2,048 帧 RGB。D03 的两个分类任务显示，
在相同仿真初态下使用未来测量作为目标可能使专家也失败。见[实验台账](EXPERIMENTS.md)。
已有仿真状态预测结果保留离线含义。闭环开发的首要对照是同一命令目标下的
Vision / Parallel / Query / Hybrid，后两者分别对照 Vision 和 Parallel。
H200 使用独立离线环境，开发数据及结果位于项目专用目录。没有启动正式 1,800 回合。


## 2026-12-21 · 本轮已收口

先看[中文简报](results/casr_studies/brief_zh.pdf)、[论文稿](CASR_MANUSCRIPT.md)和
[汇总文件说明](CASR_STUDIES.md)。实验计划和追加对照在[运行记录](CASR_SUBTASK_PLAN.md)。
详细结论和负结果见实验台账 SIM-12、FR3-01、SIM-13、SIM-14。

**假设**　当任务变多，离散触觉可能优于连续表示。**对照**　冻结一套三任务编码器，
枚举一、二、三任务策略。**实测**　固定 64 码的 VQ 平均关节误差分别高出
0.363、0.426、0.479 mrad。差距随任务数的变化区间跨零。双布局下只用查询时，
仿真 AE 72/72，VQ 19/72，VQ 量化前 71/72。有直接残差时，连续 AE 的 Hybrid
只换查询触觉仍为 72/72，换直接触觉为 0/72。
**解释**　保留连续 AE 和普通四层 FM-DiT。Query 检验检索是否足够，Hybrid
对 Parallel 检验其增量。没有证据把重读或硬量化定为默认配置。
**局限**　仅离线。双布局只有 3 个验证几何。真机各段单独拟合，不具备自动切换。
**下一步**　目前没有待续训练。冻结实验协议后再进行新几何、正式测试和闭环评估。

### 已核验的目录
仿真 159 次新增训练已结束，原 27 个对照按哈希复用。真机帧索引和特征在
`runs/fr3_subtasks_20261217`，仿真补充在
`runs/openvitac_20261215/crossed/weight_v1/models/components_1217`。
真机的当前主干为四层普通 FM-DiT，第一层后读出，另做 K=4 Query 的两种循环对照。
均用绝对目标和 8,000 步，每种子独立训练。只报告通过输出及协议校验的结果。
仅使用 `dit02` 和 H20 的 `loops01`，排除中断的 dit01。SIM-12 干预使用 report_03。
仿真触觉比较另存 `runs/openvitac_20261215/vq_multitask_v1`，不更换 FR3 冻结触觉模型。
2026-12-20 已完成 72 个 5090 普通模型和 36 个 H20 循环对照的回传与校验。
两组分别见 `dit_report`、`loop_report`。比较限同机。取液时 Query 对纯视觉
有 0.38% 的微小改善，区间跨零。四段没有一致的重读收益。详见台账 FR3-01。
SIM-13 已完成 12 对编码器与 93 个公开任务策略，在 `policy_report` 复算。双布局迁移
含 48 个原始、18 个探索性和 12 个复用模型，在 `crossed_report` 校验。SIM-14
新增 15 个模型及独立路径干预，在 `path_report` 汇总。不要把复用权重算作新训练。
脚本未覆盖任何已有模型。真机分段帧表、指标、种子和摘要可随 Git 获取，权重和
逐窗口预测保留在本机。导出图表使用 `scripts/export_casr_studies.py`。

此前进展截至 2026-12-16。按 README → 本文 → AGENTS → ARCHITECTURE → AUDIT_FINDINGS →
EXPERIMENTS 阅读。实验定义和负结果见[台账](EXPERIMENTS.md)，命令见[复现指南](REPRODUCIBILITY.md)。

## 早期结论 · 双布局交接与视频检索

**假设**　触觉能通过查询选择视频中的相关信息，给已有直接触觉的动作策略带来增益。
**对照**　SIM-10 与 SIM-11 已完成。独立生成 96 条训练、12 条验证示范，
未生成测试几何。在相同预算下训练 30 份模型，均为四层 FM-DiT。输入位置使用
当前噪声动作的投影，第一层后读取额外利用时间和本体。所有方案推理都从标准高斯开始。
**实测**　四个直接触觉配置的配对方向正确数均从普通 FM 的 0/72 提高到成组训练的 72/72。
输入处仅查询的方向正确率为 81.25%，三次训练分别为 95.83%、50%、97.92%。
Hybrid 换查询触觉与换直接触觉的 MSE 增量分别为 .008 与 869.92 mrad²。
**解释**　最稳定的结果是成组训练改善方向选择。查询通路有时能独立工作，尚无稳定的
并联增益。第一层后读取的 Parallel 首段误差最低，.893 mrad，作为当前工程基线。
**局限**　仅三个独立验证几何。辅助损失与起点采样共同改变。没有证据支持可靠目标定位、
循环重读优越或完整任务成功。以前的八次滑落来自发布集模型，新模型只完成离线评估。
**下一步**　先使用下列材料写作。需要正式扩展时再拆分训练条件，冻结架构后评估未见几何。

[英文实验段落](CASR_MANUSCRIPT.md) · [LaTeX 主表及方法](CASR_RESULTS.tex) ·
[正式结果图](results/casr_crossed/handoff.png) · [逐臂 CSV](results/casr_crossed/results.csv)
· [实验台账](EXPERIMENTS.md#sim-10d)

所有交叉实验文件在 `runs/openvitac_20261215/crossed/weight_v1`，
正式目录 `models/fm` 和 `models/factorial`，干预位于后者的 `localization`。
`pilot01` 和 `fit8_*` 为训练内试跑，不参与验证汇总。
采集在执行中遇到一次触觉超时和显存增长，均在保留既有结果的前提下续采。
108 条记录及校验值已齐。两段无效预抓视频均来自训练组，改用同场景同布局另一重量
的有效画面，两种重量一律共用同一段视频。全部验证画面均通过可见性检查。

## 发布集与此前的物理测试

SIM-07/08 每任务三对训练种子，共 18 个模型。Weight、Hardness、Pull Drawer 的 Hybrid
相对 Parallel 全窗关节 RMSE 降幅为 −.63%、+.41%、+.24%。三项均随训练种子变号。
[SIM-09](EXPERIMENTS.md#sim-09) 的 8 条轨迹经校验恢复汇总。原始入口为
`runs/openvitac_20261215/retrieval_report` 和 `closed_loop/wc_transfer_01`。
H20 的四份分拣任务模型和验证数组已取回。本轮没有待收尾的训练或仿真进程。

## 已完成的短任务准备

**假设**　先验证动作生成。**对照**　原有四层 FM-DiT 与状态保持、四帧匀速外推。
**实测**　[SIM-01](EXPERIMENTS.md) 完成。80 条示范训练后，Pull Drawer、Hardness、
Weight 的离线整段关节 RMSE 分别为 .006649、.009938、.010043。
**解释**　三个短任务均能生成优于两种基线的动作段。
**局限**　未来状态监督，单训练种子。这个对比没有独立检验 Loop。

SIM-02 完成，加入触觉后 16 步关节误差降 2.22%、6.55%、10.68%，但首步均变差。
SIM-03 的连续回放仅给一次真实历史，可在 48 步内检查漂移。SIM-04 首次 Isaac
拉抽屉计时为 375.97 秒含 reset，另有首次启动开销。仅本体版一次尝试未夹住把手，
超时 0/1，不作总体成功率。
SIM-05 完成，普通骨干触觉调制查询在 Pull Drawer 的整段误差为 3.368 mrad，
小开度稳定段为 .936 mrad。循环固定读取为 3.339 和 .758 mrad，整段改善区间跨零。

464 个小开度稳定段以外的窗口占循环版平方误差的 95.88%，也占保持误差的 93.07%。
接近与抓取衔接仅留作部署排查，不据此调整架构或样本权重。
16 份权重和对应验证数组均已核查，前向 7/7，pytest 47/47。
本轮没有继续运行的训练任务。文档和新脚本尚未提交。实验在本地
`runs/openvitac_20261215`。原汇总 `paired_validation.json`，新对照 `sim06_routing.json`，回放 `rollout48/`，
单次仿真 `closed_loop/pd_abs_01/`。H20 的 `code2/runs` 同名目录保留两个分拣任务。
不混合原 FR3 数据。下文是此前 FR3 任务的交付记录。

## 本次指定的五项接手工作已完成

| 顺序 | 工作 | 交付与结果 | 台账 |
|---|---|---|---|
| 1 | 本地环境与自检 | `scripts/check_forward.py` 7/7，补入本机现有 PyAV 后完整 pytest 32/32，无跳过 | AUD-14 |
| 2 | H20 后台盘点 | 旧探针最终退出 0。旧队列因脚本路径错误漏跑交换，随后独立补齐。四个原始 checkpoint 的 SHA-256 前后一致 | AUD-14 |
| 3 | 同窗基线 | 128 窗口，22 条验证轨迹，2,000 次 episode 配对 bootstrap。t+1 关节 RMSE 依次为指令 hold .00340、实测保持 .03057、单帧 Ridge 匹配 .02737、全量 .02725 | AUD-08 |
| 4 | 推理期读模式交换 | 已运行 `scripts/run_read_mode_swap.sh`。A/C 改为 refresh，起点 0 的 t+1 八通道 MSE 升 139.5%/227.3%。B/D 改为 fixed 仅降 7.4%/3.4% | AUD-09 |
| 5 | 误差分解与采样方差 | 四臂、两种读法、每窗 8 个配对起点，共 8,192 个动作块。A/C 整段关节 MSE 的偏移占 62.95%/66.55%，采样占 42.87%/41.00%，两项重叠 | AUD-12/13 |

**产物**　基线与汇总在 `runs/diag_20261215/{baseline,sampling_summary}.json`，
逐窗预测在同目录的 `baseline.npz` 和 `{A,B,C,D}/{fixed,refresh}.npz`。
交换输出为 `runs/mech_{A,C}/eval_refresh.json` 与 `runs/mech_{B,D}/eval_fixed.json`。
[诊断图](figures/casr_diagnostics.png) · [完整数字、区间和协议](EXPERIMENTS.md)

**范围**　以下单帧对照和四臂结果是五项交付的主体。两帧状态、条件干预及 8 条轨迹
拟合是独立补充项。额外积分对照 FIT-02 已停止，未产生可用结果。当前没有本轮在跑的任务。

## 早期 FR3 整轨决策

**假设**　先验证原结构的动作生成能力，再判断触觉调制查询（H1）与逐轮重查询（H2）是否有益。

**对照**　A 为 vision/fixed，B 为 vision/refresh，C 为 query/fixed，D 为 query/refresh。
同一 174/22/22 划分、seed=0、bs=8、K=4、nfe=10。每臂训练 1,500 步，只覆盖
27 条、11,907 个决策点，曝光顺序摘要 `38d7788f26eae7be`。每臂策略本体 17,499,657
个可训练参数，加视频投影和位置嵌入为 18,041,865。四臂参数总数一致，梯度参与度不同。

**实测**　同一 22 条验证轨迹的 128 个窗口，窗口选择 seed=0，采样起点 0…7。
关节 RMSE 先平均各起点的平方误差再开根号，动作按原始单位计分。

| 方法 | t+1 | t+8 | t+16 | 整段 |
|---|---:|---:|---:|---:|
| 保持指令 `action[t]` | .00340 | .02417 | .04718 | .02912 |
| 保持实测 `state[t]` | .03057 | .04823 | .06853 | .05113 |
| 单帧状态 Ridge，匹配曝光 | .02737 | .04543 | .06557 | .04826 |
| 两帧状态 Ridge，匹配曝光 | .01088 | .02185 | .03698 | .02475 |
| A | .11990 | .12350 | .12738 | .12462 |
| B | .18142 | .18313 | .18663 | .18529 |
| C | .10604 | .11257 | .11606 | .11241 |
| D | .20929 | .21078 | .21269 | .21461 |

**解释**　原始动作 R² 比较跨窗口的姿态差异。t+1 关节位移极小，A、C 的 RMSE 仍为指令
hold 的 35.24、31.17 倍，在 128 个窗口上按 8 次平均平方误差计分的 t+1 胜数均为 0。
原策略直接看到当前实测本体、触觉与视频历史。指令 hold 另有当前目标，历史探针另有前一
决策的实测状态。即使与单帧实测方法比较，A/C 也落后。保留 Looped DiT，暂缓机制主张。

**局限**　一个训练种子。2,000 次 episode 配对 bootstrap 仅反映验证轨迹重采样，
保留重复抽中的全部窗口。八个高斯起点不能代替训练重复。策略评估只覆盖这 128 个验证窗口。
旧 32 窗口逐维导出仅作冒烟检查。全量验证仅用于数值基线。未用 test，未做闭环。
不得用 attention、敏感度、绝对 R² 或单个 loss 支持控制收益。

**下一步**　五项任务到此收口。若继续研究，优先解决训练内动作拟合，再讨论 H1/H2 的机制贡献。
本轮未实现 relative action。禁止改分母、改划分、加网络模块、恢复 VQ、扫描 K、复写旧权重。

## 已完成的诊断

| 台账 | 实测与解释 | 仍不能推出 |
|---|---|---|
| AUD-14 自检 | 旧版 20k 探针实际结束，旧队列的交换路径错误。已独立重跑并检查每项输出 | ROUND_DONE 本身不能证明执行成功 |
| AUD-08 基线 | 单帧 8 维 state 或 16 维 proprio，匹配及全量训练 Ridge 都输给指令 hold | 单帧结果不能排除利用历史信息的捷径 |
| AUD-15 状态历史 | 在 174 条训练轨迹中，164 条的关节实测最接近 7 或 8 帧前的指令。两帧 Ridge 在全验证 10,471 个窗口整段关节 RMSE 低于 hold 23.22%，夹爪高 26.71% | 实测滞后不能直接认定时间戳错误。保留 t+1 |
| AUD-09 交换 | 八起点 t+1 八通道 MSE 中，A/C 换 refresh 增 156.5%/222.1%，B/D 换 fixed 降 9.9%/2.9% | 同权重切换有影响，仍有权重差异，不能分摊因果比例 |
| AUD-10/11 干预 | C 比 A 的 t+1 关节 RMSE 低 11.56%，但 C 触觉 donor 的误差差值区间跨零，训练均值模板使整段八通道 MSE 降 4.50%。打乱视频使 A/C 误差上升 | H1 尚未证实。干预只有起点 0，均值模板含接触帧 |
| AUD-12/13 分解 | A/C 整段关节 MSE 的偏移占 62.95%/66.55%，采样占 42.87%/41.00%。B/D 主要损失来自随初值变化的段内形状 | 偏移与采样项重叠。用未来真值消除偏移后 A/C 仍是 hold 整段 RMSE 的 2.60/2.23 倍 |

[策略误差图](figures/casr_diagnostics.png) · [历史状态对照图](figures/state_history.png) ·
[六段式实验记录与区间](EXPERIMENTS.md) · [决策与待解问题](RESEARCH_ROADMAP.md)

## 补充记录　FIT-01 已完成，主判据未通过

2026-12-15 12:20 UTC 本地 RTX 5090 启动。H20 另有任务，远端未启动 FIT。
C 的 query/fixed 结构从头训练，绝对目标，限定 ep001、002、003、004、005、007、008、009，
每轮 541 批，12 个完整 epoch，末步 6,492。只缓存冻结编码，重新计算可训练视频头。
归一化和连续 AE 沿用 174 条训练轨迹。8 条都来自 LT 批次，不能代表全训练集。
13:02 UTC 完成训练，权重摘要 `06abdbada747389b…`，峰值分配 14.53 GiB。
参与更新的 79 个参数张量均完成 6,492 步，独立核算的归一化统计与权重文件一致。
8 条轨迹的全部 4,291 个训练窗口的 t+1 关节 RMSE 为 .07649，是指令 hold 的 **23.18 倍**。
8 条轨迹全部落后，同训练数据的单帧 Ridge 也优于策略。整段 RMSE .07814 对 .02789。
逐窗偏移占整段关节 MSE 的 86.24%，事后去掉偏移仍有 .02899。仅跨窗全局偏差占 13.88%。
这说明存在训练内误差，不能全归于泛化。单次固定预算失败不能排除架构在其他设置下拟合的可能。

判据使用起点 0。训练内两个对照的 t+1 关节 RMSE 为实测保持 .0278338、同 8 条拟合的
单帧 Ridge .0231716。训练内和验证各 128 窗口、各 8 个起点的 t+1 关节 RMSE 为
.07875 和 .08380。三组预测的统一校验已通过，详见 `runs/diag_20261215/fit_local/fit_summary.json`。

## 文件与复核

- 本地仓库为 `~/Workspace/IROS2027/tacloop`，有连字符的 `../tac-loop/work/d1/cache_all`
  放本地 NPZ。接手时 `main` 和 `origin/main` 同为 `ab3a810`，本轮新增代码和文档在工作区。
- H20 地址 `ubuntu@172.18.0.46`，代码 `/Workspace_mount/tacloop/code2` 为文件拷贝。
  原始权重只在 H20 的 `code2/runs/mech_{A,B,C,D}/policy.pt`。本轮执行前后核对 SHA-256，
  权重不变。原始 manifest、`eval_val.json` 和四份交换报告在本地 `runs/mech_*/` 也有副本。
- H20 的 `code2/scripts` 保留原版本。第一次交换使用原 `scripts/run_read_mode_swap.sh`。
  更新过的远端诊断脚本放在 `code2/runs/diag_20261215/scripts/`，通过摘要校验。
  同步时需逐文件核对。旧 `train_policy.py` 与本地接手版本差异位于配置记录函数。
- 诊断根目录 `runs/diag_20261215/` 在本地和 H20 都有。关键文件为 `baseline.{json,npz}`、
  `{A,B,C,D}/{fixed,refresh}.{json,npz}`、`sampling_summary.json`、`int_{A,C}.{json,npz}`。
  四臂原生起点 0 的预测摘要与旧评估逐位一致，交换关节和夹爪 RMSE 最大差 1.67×10⁻¹⁶。
- 仅本地有 `state_history.{json,npz}`、`val_all_numeric/`、`fit_local/`。
  FIT 权重路径为 `runs/overfit8_query_fixed_20261215/policy.pt`，配置 `2cd809d44f68c90e…`。
  启动时的源码清单、工作区补丁、诊断源码快照、训练日志在 `fit_local/`。
  所有 `runs/` 文件均由 Git 忽略。禁止提交数据、权重或凭据。

## 此前的 FR3 交接注意事项

1. 先按本文开头的顺序阅读，再核对工作区与 `git log -3 --oneline`。
   运行 `python scripts/check_forward.py` 和 `python -m pytest -q tests/`。
   本地使用 lfpilot，缺 PyAV 可按[复现指南](REPRODUCIBILITY.md)补入已有安装。
2. 查阅以上五项结果及台账，保留旧权重，不复写已有实验，不重排错误的旧队列。
3. H1 尚未证实，H2 在当前预算下为负。相对动作继续暂缓。后续训练或改目标需另定任务。
4. 外部数据状态见[数据文档](DATASETS.md)。仓库已有通用读取层，TacMind 真数据与训练管线
   的端到端接入仍待验证。recog/03 曾遇 HF 429。OpenViTac 优先核验真实 GelSight mini
   的视频和指令对齐，当前真实 Xense 副本缺视频。外部数据不混入本轮训练。
5. 每完成一项同步更新本文和台账，按假设、对照、实测、解释、局限、下一步记录。
