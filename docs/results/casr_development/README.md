# CASR 三基准开发闭环 · 2026-12-25

[中文结论](research_summary_zh.md) · [D06 建议](d06_recommendation.md) · [实验清单](experiment_status.csv) · [复核命令](command_index.md) · [资源快照](resources.csv)

**本轮常规闭环 226 次，另有 240 次官方预设闭环。** 两组分母分开。
每个策略使用训练种子 0。既往短程接管、专家、补录、离线窗口与未完成尝试不计入常规任务。

![七任务各策略的完整任务成功次数和分母](figures/nominal_success.png)

## 常规开发场景

[完整任务成功率](main_results.csv) · [逐回合结果](failure_analysis.csv) · [阶段指标](stage_summary.csv) · [部署效率](deployment_efficiency.csv)

- 按任务和策略读取成功次数与分母。空值表示没有可支持的记录。未运行的外部基线在图里留空。
- [同编号比较](paired_results.csv) 中 `query_only`、`reference_only` 是仅一方成功的次数。
  只按任务、场景编号和预设配对。OpenViTac 的四次只含两种初始摆法，备用物块提供类别线索。
  UniVTAC 从预抓持开始，规划产生初态差异。同编号不保证逐关节一致。
- OpenViTac 的抓取要求双指持续接触 50 ms。提起还要求原点高度至少 20 mm。
  保持指双侧接触移至任一盘且途中未有一侧连续丢失 50 ms。分类按双侧提起后持续 50 ms 进入的第一个盘判定。
  正确放置另核对末态位置、高度、直立与释放。官方完整任务还要求回撤。各列分母都是全组回合。
- Recog 有效接触为胶垫的物体特异载荷在 100 Hz 连续为正 5 帧。同物体的间隔不足 100 ms 时合并。
  首次有效提起要求抬高 15 mm 持续 3 个控制采样，传感器有载荷且末端距离在 60 mm 内。
  选择看首次提起的对象。`contact_to_selection_s_n` 单列可测时长的样本数，未选择时留空。
- 插入早期 50 次缺少连续物体状态。诊断重复的录像单列于 `separate_repeat`，只将原评测计入分母。
- `roundtrip` 为该部署下的策略请求耗时，包含传输。墙钟速率还包括模拟和渲染耗时。
  参数量列按清单口径填写。不同设备、输入编码器及传输方式不能直接等同。

## 同一组场景的官方泛化

![分光照、相机和尺寸的开发成功率](figures/recog07_generalization.png)

[240 个逐回合结果](generalization_episodes.csv) · [预设及分类汇总](generalization_groups.csv) · [按场景拆分](generalization_by_scene.csv)

TacMind Recog 07 中，场景 9000 至 9004 跨 12 个环境预设重复。参考用的 20 个默认回合只在常规组计分。
Query 总计 14/60，Parallel 12/60，Vision 21/60，Hybrid 9/60。与 Parallel 比较，Query 在光照下多 4 次，
相机下少 2 次，物体尺寸下持平。4 次两者均成功，38 次两者均失败，其余 18 次仅一方成功。
场景 9001 的两者分别为 8/12 和 3/12，9004 为 0/12 和 6/12。不能把这些次数作为独立场景数。
环境由上游配置生成。没有更改传给策略的观测数据。

## 接触时间线与本地视频

![Recog 07 场景 9004 的瓶盖高度、接触与提起时间](figures/recog07_scene9004.png)

该图使用默认环境下的逐步状态。9004 没有原始 RGB，视频看 9000。以下路径相对于仓库根目录。
全部 325 个本地 H.264 的路径和哈希可查 [媒体清单](media_checks.csv)，本地可点击目录在
`runs/casr_main_experiments/reports/video_index.md`。近静止标记保留在表内，时间超过一秒的 28 个文件均为触觉录像。

|任务|本地同步视频|
|---|---|
|Recog 07| `runs/isaac_visual_diagnosis/recog_07/seed_9000/comparison_eight.mp4` |
|Recog 03| `runs/isaac_visual_diagnosis/recog_03/seed_9000/comparison_eight.mp4` |
|Precision 04| `runs/isaac_visual_diagnosis/precision_04/seed_9000/comparison.mp4` |
|Dynamic 00| `runs/isaac_visual_diagnosis/dynamic_00/seed_9000/comparison.mp4` |
|Weight| `runs/casr_main_experiments/videos/openvitac_weight/seed_7800/comparison_eight.mp4` |
|Hardness| `runs/casr_main_experiments/videos/openvitac_hardness/seed_7800/comparison_eight.mp4` |
|Grasp classify| `runs/casr_main_experiments/videos/univtac_grasp_classify/seed_8800/comparison.mp4` |

两项插入同目录还有 `expert_vs_query.mp4`。独立专家与策略片、慢放及状态证据见
`runs/isaac_visual_diagnosis/README.md`。标准泛化保留结果和裁剪轨迹，没有逐预设录像。
FR3 仅读取验证集观测，协议在仓库 `docs/FR3_DEVELOPMENT.md`。

## 溯源

[训练清单](model_inventory.csv) · [常规评测原件索引](nominal_sources.csv) · [泛化评测回执](generalization_sources.csv) · [数据与版本](experiment_manifest.json) · [文件摘要](SHA256SUMS)

104 份训练产物按任务、策略和训练种子区分。48 个种子 0 的模型进入常规闭环。
90 份核对本地文件，14 份 π0.5 核对远端权重哈希和本地回执。旧版 M03、Pull Drawer 和 FR3 离线数据不参与模型排名。
大视频、原始日志和权重不进入 Git。
