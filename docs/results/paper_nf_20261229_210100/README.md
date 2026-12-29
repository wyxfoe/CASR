# CASR (NF) · Section 4 开发集证据

**NF 在两个瓶盖识别队列都比直接融合 D 多成功 2 场，但都低于纯视觉 V。** 在较大的 T2 队列，NF 选对和提对目标的次数都少于 D。双方都提对的 20 对里，NF 多完成 4 场。NF 与 D 的总差随训练种子变号，场景级区间跨零。UniVTAC 的内部点估计以 NF 最高，但预抓持后实测初态不同。现有结果支持报告具体任务的表现，尚不足以声称稳定的触觉收益或检索优势。

[完整数据表与逐场结果](RESULTS.md) · [实际前向](READOUT.md) · [自然接触与反例](TIMELINE.md) · [复算](REPRODUCE.md) · [验收](TESTS.md)

| 位置 | 数据与图源 | 可用范围 |
|---|---|---|
| 4.2 开发闭环 | [主表](tables/main_results.csv) · [逐场](tables/per_episode.csv) · [逐初态](tables/scene_results.csv) · [成功率图](figures/success.pdf) | 回执齐全的 730 场。外部无对应权重的 80 项不进分母。 |
| 4.2 FR3 | [七轴与夹爪 RMSE](tables/fr3_results.csv) · [轨迹与种子配对](tables/fr3_effects.csv) · [同轨示范帧](fr3/fr3_keyframes.csv) | 现有验证集值可用。NF 待导入。专家示范图仅限本地。 |
| 4.3 融合与消融 | [胜平负及区间](tables/paired_effects.csv) · [逐初态差](tables/paired_scenes.csv) · [阶段分母](tables/stage_metrics.csv) · [提起与放置图](figures/paired_lifts.pdf) | 保留原始消融及负结果。预设主比较为 T2 Full−DPX，NF 为开发后选定。 |
| 4.4 事件与可见性 | [逐回合时间轴](timeline/history/history_events.csv) · [可见性](timeline/history/history_coverage.csv) · [接触时间轴图](timeline/figures/natural_contact_timeline.pdf) · [双向反例](timeline/figures/paired_outcomes.pdf) | 600 场内部 Recog 07。位置、目标纹理身份与策略选择分列。 |
| 4.5 动作条件读出 | [六请求核对](attention/summary/README.md) · [门与注意力](attention/figures/overview.pdf) · [动作槽](attention/figures/action_maps.pdf) · [空间格](attention/figures/spatial.pdf) | 两场自然执行中已发出的六次请求，仅作行为证据。 |
| 控制开销 | [耗时表](tables/efficiency.csv) · [口径](guide/EFFICIENCY.md) · [命令连续性](tables/recog_tracking.csv) | 独占本地、在线工作端、往返分开。Recog 07 NF 独立测速覆盖范围待核对。 |

## 完整任务成功

| 方法 | T1，原 5 个初态 | T2，同域新增 15 个初态 | U1，5 个预抓持场景 |
|---|---:|---:|---:|
| V | 10/15（66.7%） | 28/45（62.2%） | 12/15（80.0%） |
| D | 6/15（40.0%） | 18/45（40.0%） | 9/15（60.0%） |
| **CASR (NF)** | **8/15（53.3%）** | **20/45（44.4%）** | **13/15（86.7%）** |
| Full | 4/15（26.7%） | 14/45（31.1%） | 9/15（60.0%） |
| ACT-Tactile | 1/15（6.7%） | 1/45（2.2%） | 5/5（100%） |
| DP-Tactile | N/A | N/A | 5/5（100%） |

- **Recog 07。** T1 和 T2 使用训练种子 0、1、2。T2 目标槽位 0、1、2 的场景数为 8、7、0，不能外推跨域泛化。内部 NF−D 的 15 对与 45 对全部满足实测初态匹配。首帧触觉和噪声指纹一致，RGB 没有逐位一致的配对。用相同初态分析，不主张逐像素相同。
- **UniVTAC。** NF 在 rough 为 7/9、plain 为 6/6，平衡首达 88.9%，全程连续 15/15，跟踪 MAE 中位数 0.374 mrad。两次失败都在 8800，种子 0、1 到达另一侧。外部仅有种子 0。同种子下 NF 和 V 各 4/5、D 3/5、Full 2/5。实测预抓持初态未严格匹配，按同编号描述。[共同种子](tables/single_seed_reference.csv) · [旧 RGB 结果](tables/rgb_summary.csv)
- **外部负结果。** ACT-Tactile 在 T2 为 0/15、0/15、1/15。35/45 未形成明确选择，有明确选择时 3/10 选对，3/45 提对，提对后 1/3 完成。另两场未达到放置几何要求。全程连续性 0/45，首个指令增量越界出现在初始时刻的有 20 场，后续出现的有 25 场。唯一成功的 9103 种子 2 也有越界。不能从这一指标单独判定失败原因。与 NF 的 45 对 T2 初态匹配，双指首帧 45 对相同，双路 RGB 首帧 0 对相同。 [外部当前画面统计](tables/act_current_coverage.csv) 与 [权重核验](audit/weights.csv) 单列。旧 T1 种子 0 的 9000 只有有损 RGB 与原触觉，9001–9004 无原图。保留官方成绩，未重新采集。

## NF 相对 D 的两场差距来自哪里？

按同场景、同种子配对。在每个场景内先对训练种子求均值，再按场景重采样 10,000 次。括号为描述性 95% 区间，单位为百分点。

| 对比 | 胜 / 平 / 负 | 成功率差 | 种子 0 / 1 / 2 成功数差 |
|---|---:|---:|---:|
| T1 NF−D | 5 / 7 / 3 | +13.3（−13.3，+40.0） | +2 / 0 / 0 |
| T2 NF−D | 10 / 27 / 8 | +4.4（−13.3，+22.2） | −3 / +5 / 0 |
| T2 NF−V | 5 / 27 / 13 | −17.8（−35.6，+2.2） | −3 / −4 / −1 |
| T2 NF−Full | 14 / 23 / 8 | +13.3（−6.7，+31.1） | +3 / +6 / −3 |
| T2 Full−DPX | 8 / 31 / 6 | +4.4（−6.7，+15.6） | −2 / 0 / +4 |

T2 中，NF 与 D 分别有 10 和 4 场无明确选择。可判首选时，NF 选对 25/35，D 选对 29/41。正确提起为 25/45 和 30/45，提起后完成为 20/25 和 18/30。NF 提对却未完成的 5 场都未达到放置几何要求。D 有 10 场未达到几何要求，另 2 场未完成释放。[逐场核对](tables/lift_without_success.csv)

- **双方提对。** T2 有 20 对，双方都完成 10 对，仅 NF 完成 6 对，仅 D 完成 2 对，都失败 2 对。仅 NF 提对的 5 对中完成 4 次，仅 D 提对的 10 对中完成 6 次，另 10 对均未提对。总差为 $(6-2)+(4-6)=2$。
- **T1 对照。** 6 对双方提对，其中 3 对都完成，3 对仅 NF 完成。仅 NF 提对完成 2/2，仅 D 提对完成 3/4，另 3 对均未提对。总差为 $3+(2-3)=2$。这些子集由运行后的行为决定，不能把条件完成率解释为检索对放置的因果效应。[原始交叉表](tables/paired_lifts.csv)

## 接触后仍可访问的线索

NF 在 T2 有 78 次选择前请求可从严格过去补回目标位置，58 次发生在触觉可读后或当次。到了实际转向，60 次中有 54 次当前已可见、6 次不可判。没有可确认只能依靠历史定位的转向，合格分母为零。9106 中 V 和 NF 都成功，9104 失败例对早期外部视觉槽的注意力反而更高。动作位置之间有可测的注意力变化，无法据此断言操作因此改善。Full−NH 也不能替代 NF 的历史消融。[证据链](TIMELINE.md)

## FR3 与运行成本

- **FR3。** 原划分按 218 条整轨分为 174/22/22，正式测试封存。Cap、Draw、Dispense、Gauze 有效训练轨迹为 170/167/167/164，验证为 22/22/22/21，验证窗口为 4,057/2,890/1,735/1,321。对专家绝对指令 $A[t+1:t+17]$ 按平方误差和与元素数微平均。H200 的 F1 既有四种配置中 V 的七轴误差点估计最低，依次为 28.954、18.629、17.077、23.223 mrad。用户的 NF 离线数据仍为 `user_completed_pending_import`，这里不对其排名。[空模板](tables/nf_user_import_template.csv) · [导入口径](REPRODUCE.md) · [旧版本](tables/historical_index.csv) · [双布局与 AE 附表](tables/legacy_auxiliary.csv)
- **专家图。** [ep195](guide/FR3.md) 为验证集同一条真实示范，12 个时刻、48 张同步图。未从画面确认液滴，不报告滴液成功或端到端策略执行。
- **延迟。** T2 NF 共有 4,627 次请求。工作端 P95 为 145.20 ms，16 次超过 200 ms。含打包的端到端 P95 为 216.77 ms，805 次超窗。U1 NF 独占 H200 本地 P95 为 132.68 ms，2/100 超过 133.33 ms。在线跨机 P95 为 203.24 ms，132/132 超窗。仿真等待期间物理时钟暂停，不能据此声称真机可实时部署。检索在速度场内，未单独计时。

## 核账与来源

原有 90 份内部权重、660 条内部终局和 15 条外部 VT 终局复用。五份可用外部 VT 权重只补 55 场 ACT-Tactile。Recog 07 缺三种子的 DP-Tactile，UniVTAC 缺两个外部方法各自种子 1、2，对应 60 和 20 个不可执行键。未新训模型、未新增内部闭环、未重复用户离线推理。原内部 243 次成功、417 次失败全部保留。跨任务总数只用于核账。

[库存](tables/inventory.csv) · [训练与权重](tables/checkpoint_manifest.csv) · [覆盖](tables/coverage.csv) · [唯一账本](tables/job_ledger.csv) · [派发前计划](tables/frozen_plan.json) · [执行](execution.json) · [独立核验](audit/audit.json) · [交叉检查](crosscheck.json) · [图表索引](figure_index.csv) · [内部录像](../adaptive_20261229_013742/video_index.md) · [外部录像](tables/external_media.csv)
