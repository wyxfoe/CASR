# CASR 论文 Section 4.2 · FR3 与 UniVTAC 视触觉外部基线

2026-12-28 · `vt_baselines_20261228_173154` · 基于 `30846d5` 的独立补充开发实验

**核心结论**　FR3 的离线预测和 UniVTAC 的闭环结果给出不同排序。两组历史 CASR 在四项 FR3 任务上的七轴关节 RMSE 均低于新增的 ACT-Tactile 和 DP-Tactile。相对同机 Parallel，差异最明确的是 Draw 与 Dispense。UniVTAC 上 CASR 与 Parallel 都成功 3/5，两个外部视触觉基线和 ACT-RGB 都成功 5/5。当前证据不支持 CASR 的普遍优势，也不支持将离线预测改善直接解释为更高的操作成功率。

| 论文主表 | Markdown | CSV | 英文 booktabs |
|---|---|---|---|
| Table 1 · FR3 | [查看](table1.md) | [未舍入值](table1.csv) | [table1.tex](table1.tex) |
| Table 2 · UniVTAC | [查看](table2.md) | [未舍入值](table2.csv) | [table2.tex](table2.tex) |

[输入、动作时序与评分](PROTOCOL.md) · [逐场视频与证据](video_index.md) · [复算及数据路径](REPRODUCE.md) · [验收记录](release.json) · [测试](tests.json)

## Table 1 · FR3 四项真实示范的离线预测

**假设**　使用同一批真实示范，CASR 能降低未来指令预测误差。分别比较外部视触觉基线、普通触觉融合和纯视觉策略。

**对照**　218 条示范按 174/22/22 固定划分。只使用训练和验证，正式测试保持封存。每个任务独立训练，种子 0、1、2，8,000 次更新，有效批量 128。沿用 dit02 的合法决策时刻，以原始控制指令 A[t+1] 至 A[t+16] 为目标。ACT 确定性推理一次，DP 与 FM 每窗固定四组噪声。对所有有效窗口、采样、训练种子、16 步和七轴汇总平方和与元素数后取根。夹爪按开度比例单列。

**实测**　下表单位为 mrad，越小越好。A 为新增结果，B、C 逐项复算已有归档。不同分组采用不同硬件与图像表征。Full 和 Avg 分开报告。

| Panel | Method | Slots | Cap | Draw | Dispense | Gauze |
|---|---|---|---:|---:|---:|---:|
| A / H200 | ACT-Tactile | Native | 42.771 | 23.909 | 25.438 | 31.648 |
| A / H200 | DP-Tactile | Native | 44.157 | 23.922 | 25.822 | 30.557 |
| B / RTX 5090 | Vision | Full | 25.988 | 15.977 | 14.253 | 19.269 |
| B / RTX 5090 | Parallel | Full | 26.425 | 16.259 | 16.020 | 19.729 |
| B / RTX 5090 | CASR | Full | 26.116 | 15.917 | 14.742 | 19.487 |
| C / H20 | Vision | Full | 26.036 | 15.782 | 14.270 | 19.106 |
| C / H20 | Parallel | Full | 26.304 | 16.362 | 15.719 | 19.614 |
| C / H20 | CASR | Full | 26.125 | 15.998 | 14.670 | 19.452 |
| C / H20 | Parallel | Avg | 26.156 | 16.434 | 15.953 | 20.224 |
| C / H20 | CASR | Avg | 26.390 | 16.023 | 15.072 | 19.661 |

**外部对照**　跨分组描述性比较中，CASR 的两组 Full 在四项上的关节 RMSE 相对 ACT-Tactile 低 33.09%–42.33%，相对 DP-Tactile 低 33.12%–43.19%。这是八个逐任务对比的范围。Vision 在四个任务同样低于两个外部基线。外部方法使用原生 ResNet-18 通路，历史内部模型使用冻结视频特征，触觉模型另用连续触觉 AE。优化器、历史长度和动作模型也有差异，无法把整段差距归因于触觉检索。

**夹爪**　CASR 的两组 Full 在四项上的夹爪 RMSE 也低于两种新基线。但与同机 Parallel 比较时，CASR 在 Cap、Gauze 较低，在 Draw、Dispense 较高。七轴关节与夹爪的结论不能互换。

### 同设备的 CASR 与直接融合

正数表示 CASR 比 Parallel 的关节 RMSE 低，按 `100 × (Parallel − CASR) / Parallel` 计算。表中为百分比及 95% 配对区间。每次有放回抽取整条验证轨迹与训练种子，两个方法使用同一组抽取结果，重复 2,000 次。每条轨迹内的窗口保持在一起。

| Full 时间槽 | Cap | Draw | Dispense | Gauze |
|---|---:|---:|---:|---:|
| RTX 5090 | 1.17 [−0.45, 2.87] | 2.10 [0.35, 3.93] | 7.98 [4.82, 10.61] | 1.23 [−0.89, 3.28] |
| H20 | 0.68 [−0.86, 2.25] | 2.22 [0.50, 4.18] | 6.68 [3.84, 9.93] | 0.82 [−0.95, 2.62] |

**解释**　Draw 和 Dispense 的方向在两个设备分组一致，区间均在零以上。Cap、Gauze 的点估计方向一致，区间均包含零。两套训练使用相同的验证示范，不能当作两份独立数据。

**局限**　相对纯视觉的证据更弱。Vision 在八个设备与任务组合中有七个关节 RMSE 更低，唯一例外是 RTX 5090 的 Draw。Dispense 上 CASR 相对 Parallel 的误差降幅最大，但两组 Vision 都仍比 CASR 低。改善直接融合的预测误差和证明触觉带来净收益是两个不同问题。

**时间槽**　保留 H20 的 Full 和 Avg 两组。Avg 将每个相机和位置的两个时间槽取均值再复制，时序信息可能已通过上下文化编码保留。CASR 的 Full 相对 Avg 在 Cap、Draw、Dispense、Gauze 上的误差分别低 1.01%、0.15%、2.67%、1.06%。只有 Dispense 的未校正区间排除零，范围为 0.15%–5.75%。Parallel 的 Full 在 Gauze 同样有 3.02% 的相对降幅，区间为 1.11%–4.71%。不能把时间槽收益视为查询路径独有。

[含夹爪的汇总](fr3_summary.csv) · [区间与配对差值](fr3_contrasts.csv) · [逐种子](fr3_seed.csv) · [逐轨迹平方和及分母](fr3_trajectory.csv) · [训练证据](fr3_training.csv)

## Table 2 · UniVTAC 的任务成败与目标选择

**假设**　双指观测能让模型更常先到正确区域，并提高官方成功率。

**对照**　全部采用 clean51 的官方预抓持和 8800–8804 号开发场景。新模型各训练一次，训练种子为 0。复用并重新计分旧 RGB 与 S3 的 25 场，加上本轮唯一的 10 场。表中粗糙与光滑两列均为官方成功数。平衡首达率对两类首次到达正确率取等权均值。后续纠正只改变最终成败。

| 策略 | 官方成功 | 粗糙 | 光滑 | 平衡首达率 | 全程连续 | 跟踪 MAE 中位数，mrad |
|---|---:|---:|---:|---:|---:|---:|
| ACT-RGB | 5/5 | 3/3 | 2/2 | 100% | 4/5 | 0.606 |
| DP-RGB | 4/5 | 2/3 | 2/2 | 66.7% | 4/5 | 0.382 |
| ACT-Tactile | 5/5 | 3/3 | 2/2 | 100% | 4/5 | 0.561 |
| DP-Tactile | 5/5 | 3/3 | 2/2 | 100% | 5/5 | 0.403 |
| Vision | 2/5 | 0/3 | 2/2 | 50.0% | 5/5 | 0.229 |
| Parallel | 3/5 | 1/3 | 2/2 | 66.7% | 5/5 | 0.379 |
| CASR | 3/5 | 1/3 | 2/2 | 66.7% | 5/5 | 0.382 |

**实测**　所有方法都完成了两场光滑物体任务。区分方法的是三场粗糙物体任务。

- **ACT** 的 RGB 版本已在五场都首达正确且成功，双指版本保持相同结果。ACT-Tactile 在 8801 成功，但第二次重规划的同刻改写为 56.485 mrad，指令跳变为 53.158 mrad，全程跟踪 MAE 为 1.594 mrad，未通过连续性判据。
- **DP** 的两个版本在 8800 和 8801 的首次到达不同。8800 中，RGB 版在第 31 步先到错误绿垫，第 163 步纠正并成功。双指版首块 J7 变化为 +0.537 mrad，按冻结阈值属于方向未定，物体在前八步已向正确侧移动 3.132 mm，第 39 步首达橙垫并成功。8801 中，RGB 版第 32 步先到绿垫并最终超时，双指版第 38 步首达橙垫并成功。故首达正确从 3/5 变为 5/5，官方成功只多一场。DP-RGB 的平衡最终成功率为 83.3%，与平衡首达率 66.7% 不同。
- **CASR 和 Parallel** 的逐场成败及首达选择完全相同。相比 Vision，两者仅在 8801 多一次成功。8800 和 8803 均先到错误绿垫且未纠正。三种 S3 模型全程连续性均为 5/5，Vision 的跟踪误差最低，却只成功两场。控制跟踪和目标选择必须分别讨论。

**解释**　两种外部模型接入双指后表现出的变化不同。ACT 的 RGB 版本在本批次没有新增成功空间。DP 的差异集中在粗糙物体的目标选择。CASR 这五场与直接融合持平，成功数低于两种外部视触觉基线。现有结果无法证明触觉是完成此任务的必要条件。

**局限**　同编号的预抓持后状态存在差异。DP 唯一新增成功的 8801，两个版本物体初始位置仅相差 0.026 mm，J3 却相差 191.26 mrad。两种 ACT 在该场最大轴差为 133.90 mrad。此外，ACT 的双指为两个独立 ResNet-18，参数量从 51.56M 增至 73.89M。DP 复用共享图像编码器，条件向量变宽，参数量从 266.74M 增至 274.08M。这里报告的是完整实现的开发结果，不能把差异归为单一传感器的净效应。DP 双指版跨机往返中位数为 148.09 ms，超过 8 步对应的 133.33 ms，实时控制能力尚未验证。

[逐场结果及哈希](uni_scenes.csv) · [选定对照](uni_pairs.csv) · [全部两两初态差](all_reset_pairs.csv) · [视频和模型输入](video_index.md) · [训练清单](uni_training.csv)

## Section 4.2 可采用的表述

> On the FR3 validation demonstrations, CASR had lower 16-step joint prediction RMSE than both tactile baselines in all four subtasks. These cross-panel comparisons include differences in hardware and visual representation. Within the matched hardware panels, CASR reduced RMSE relative to direct tactile fusion by 2.10–2.22% on Draw and 6.68–7.98% on Dispense. The vision-only model had lower RMSE than CASR in seven of eight task–hardware comparisons.
>
> On the five UniVTAC development scenes, ACT-Tactile and DP-Tactile each succeeded in 5/5 trials, compared with 5/5 for ACT-RGB and 4/5 for DP-RGB. With tactile inputs, DP's class-balanced first-arrival accuracy increased from 66.7% to 100%, while ACT's remained at 100%. CASR and Parallel succeeded in the same three scenes, compared with two successes for Vision. These seed-matched observations are descriptive because post-grasp states varied across runs.

**验收**　24 个 FR3 与 2 个 UniVTAC 终步模型共 208,000 次优化更新。闭环按唯一场景清单执行 10 次，无重跑。所有新模型训练和验证退出码为 0。没有重训任何历史模型、改动成功判据或启动真机。首次 DP 自检的调度器差异与视频单位标注修复见[审计记录](../../AUDIT_FINDINGS.md)。

从预测和原始物理轨迹独立复核 FR3 的 40 个主表数值、120 个模型记录、2,610 行分轨迹统计及 UniVTAC 的 35 场。两次完整报告生成结果逐字节一致。置信区间来自配对整轨与训练种子的重采样，没有多重比较校正。UniVTAC 只报告一个训练种子的开发样本，单场成败对应 20 个百分点。未把这些回合计作正式评估。

**下一步**　将两张表按上述证据边界用于论文审查，保留负结果。本批次到此结束。
