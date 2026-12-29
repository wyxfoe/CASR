# B 组复算与 NF 用户表导入

适用版本为 `adaptive_20261229_013742` 的北京时间 2026-12-29 20:34:20 终局。程序只读 CSV、压缩 CSV 和 JSON，使用 Python 3.10 与 NumPy。输入清单 [inputs.sha256](inputs.sha256) 固定两批终局和历史参照。所有输出写入新目录，完成后才写 `READY`。每个目录附带 `manifest.json` 与 `SHA256SUMS`。

## 从脱敏材料复算

在仓库根执行。将 `LIFTS` 指向随表交付的 `object_lifts.csv`。它只含回合键、评分摘要和三种盖子的首次提起状态。原公开 `after/object_lifts.csv` 只含 180 场，本次增补至 600 场，不能混用。设置 `OUT` 为未占用的目录。

```bash
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD/scripts:$PWD" PYTHONDONTWRITEBYTECODE=1
python -m scripts.paper_nf.B.build --results docs/results --lifts "$LIFTS" --out "$OUT"
(cd "$OUT" && sha256sum --check SHA256SUMS)
python -m pytest -q -p no:cacheprovider tests/paper_nf/B
```

有权限访问已封存目录时，可以在上述步骤之前从终局评分重新提取时钟。设置 `RUN` 为原 Adaptive 归档根目录，`FROZEN` 为新目录。此步骤核对 `control/live_final` 的 660 份控制回执、660 份媒体回执及 660 份评分。无需读视频、原始观测和权重。原评分脚本已完成的物理重建仍以终局独立复核为准。

```bash
python -m scripts.paper_nf.B.extract --results docs/results --run "$RUN" --out "$FROZEN"
(cd "$FROZEN" && sha256sum --check SHA256SUMS)
LIFTS="$FROZEN/object_lifts.csv"
```

另可运行 `python scripts/adaptive_packet_check.py --data docs/results/adaptive_20261229_013742/data` 复核原始公开包。用同一组输入、不同的新 `OUT` 重复生成后，可用 `diff -r` 比较两目录。

## 表与分母

- `per_episode.csv` 一行一个官方终局，保留所有失败。唯一键由 `protocol_id,queue,task,mode,seed,scene,scene_seed,noise_id` 组成。训练种子为 `seed`，环境种子等于场景编号。噪声编号为 0，按场景和请求时刻取值。`book` 对应封存回执。U1 的回合划分摘要原本空缺，另列模型的训练划分摘要。
- `main_results.csv` 使用 `queue,task,mode,seed`，汇总行为 `seed=all`。成功率和区间取值 0–1。三个队列分别统计，按场景列出三种子成败的表为 `scene_results.csv`。外部单种子应对照相同的内部种子，按列名对齐。外部闭环由主控单列，不进入 B 的 660 场。`internal_scope.csv` 标明原矩阵之外的条件。
- `paired_effects.csv` 的 `primary=1` 仅指预设 T2 Full−DPX 全量成功率。新增 NF 比较属于开发期分析。胜平负按同场景同种子逐键计，交互项按两项之差的符号计。先在场景内平均种子差，再给每个独立场景相同权重。以随机种子 20261229 有放回抽场景 10,000 次，取 2.5% 与 97.5% 分位数，差值与区间单位为百分点。未校正多重比较。每个种子的结果和全量、严格子集分别列出。五场小样本优先查看 `paired_scenes.csv`。
- `subset=all` 保留同键结果，`strict` 子集另要求复位、初始关节、物体和目标位姿符合原协议。列 `strict,rgb_equal,touch_equal,noise_equal` 是相应匹配数，后三列只核对首请求包。U1 预抓持后严格匹配 0/90 对，严格差值为 N/A。Recog 07 严格复位相同也有相机字节差异。T2 是默认域 15 个独立开发初态，目标槽位计数为 8、7、0。
- `paired_lifts.csv` 对每种双边对照，将提起关系和官方成败交叉计数。`pairs` 是完整分母，`cell_n` 是当前提起关系的对数。`contribution_pp` 在格内按成败差记分，格外记零，四格相加恢复完整成功率差。区间不能逐格相加。`lift_without_success.csv` 单列全部提对未完成的键，按未满足几何、未释放和未稳定区分最终达到的条件，不判定失败原因。
- `stage_metrics.csv` 区分合格分母、未知和不适用。无合格分母时数值为 N/A。首触使用 100 Hz 的物理拍，触觉可读和选择请求使用 20 Hz 的发令步。首个可读传感包在 V 中仍可记录，V 无触觉路径。无确认接触的 NF 9112 种子 1、无图像确认的 DPX 9113 种子 1 均保留。首选只在有明确选择的回合计正确率。
- `rejection` 和 `reexploration` 按合格接触事件计，后者要求下一次探查转向未探过的对象。沿用 [原再选择定义](../../adaptive_reselection.py) 核对全程首选，另从首次正确放弃的确认状态开始查找闭夹牵引或每个物体的首次提起指令。`later_choice` 在放弃后有可判记录的回合计，`later_correct` 在有明确后续选择者中计。`earlier_plan` 单列请求先于确认的情形。条件放置 `placement` 只对正确提起者计，分母随策略变化，不能据此归因。
- U1 的 `stratum` 为 rough、plain 或 all。平衡首达率等权平均两类首达正确率。`strict_all` 是全程动作连续达标，`all_mae_mrad_median` 是逐回合七关节跟踪 MAE 的中位数。动作连续性与严格初态匹配使用各自独立的判据。

## FR3 与历史附表

`fr3_results.csv` 分任务、版本、槽位、设备和训练种子列出验证集 16 步绝对指令误差。Cap、Draw、Dispense、Gauze 各有 22、22、22、21 条验证轨迹，每种子窗口数为 4057、2890、1735、1321。七轴关节为 mrad，夹爪为开度比例。关节先将 rad² 平方误差求和，除以七轴元素数，开根后乘 1000。夹爪单独聚合，不裁剪。不从这些误差推断真机成功率。

- `F1` 使用 H200、8 维本体及分开的当前与严格过去视觉。V、D、Full、IS 有逐轨迹平方误差。单轴另见 `fr3_axes.csv`。NF 行只标原 F1 未包含该条件。用户已完成的离线推理单列在 `nf_user_status.csv`，覆盖范围待核对。
- `fr3_effects.csv` 为 F1 配对 RMSE 差。固定种子时只重采样整条轨迹，交叉口径同时重采样轨迹和训练种子。两臂使用相同索引，每次保留重复轨迹的全部重叠窗口与抽样。各 10,000 次，种子 20261229。F1 主表汇总区间用交叉口径。保留原 Full 对照，另列三项开发期对照。
- `dit02,loops01,time01,space01` 均属旧 32 维本体。VT 归档中的旧 CASR 对应 Query，Avg 是旧时间槽均值。同一权重仅保留一次。可取得逐轨迹统计的旧行按原协议做 2,000 次交叉重采样，种子 20261217。只有历史汇总的行标 `published_summary`，不推算置信区间。若由主控选择将已归档的两组 H200 外部 FR3 结果一起输出，给 `build` 加 `--include-vt-fr3`，避免再手工追加同一批次。
- `historical_index.csv` 提供相对 `docs/results` 的来源索引。`legacy_auxiliary.csv` 单列 SIM-13a 未来实测状态和 SIM-13b 双布局专家指令的原生统计。前者 macro 按任务等权，后者的 72 个布局方向配对来自 3 个验证几何。两类结果皆不并入 NF 或正常开发闭环。

## 私有用户表导入

保留原始文件。将数据按原粒度映射到空白的 `nf_user_import_template.csv`，一行一个指标。设置 `USER_TABLE` 为该私有映射表，`STAGING` 为新的私有目录。命令不会改动基表，无需重新推理。

```bash
python -m scripts.paper_nf.B.import_nf --results docs/results --input "$USER_TABLE" \
    --baseline "$OUT/fr3_results.csv" --out "$STAGING"
```

| 字段 | 可与 F1 对照的取值 |
|---|---|
| task, subtask, split | FR3，Cap / Draw / Dispense / Gauze，val |
| model_version, mode, label, horizon | adaptive_v1，NF，absolute_command_t+1_to_t+16，16 |
| source, weight_id, hardware | 来源用脱敏短标识。权重标识和硬件未知可留空。不要填写路径、连接信息或姓名 |
| granularity, train_seed, seed_count | summary 为已汇总表，种子栏留空或 all，种子数未知可空。seed 与 trajectory 需给单个训练种子，种子数留空或 1 |
| record_id | 仅逐轨迹行需要，格式如 ep000，按验证轨迹号匹配 |
| sample_unit, sample_count, draws | window，每个种子的验证窗口数，4。逐轨迹行给该轨迹窗口数 |
| metric, unit, value | joint_rmse 用 rad 或 mrad，gripper_rmse 用 fraction。只有汇总值时保留原值和单位 |
| aggregation | reported_micro 表示用户报告的微平均，micro_sse 表示可由平方误差和复算 |
| sse, sse_unit, element_count | 与数值单位匹配的 rad2、mrad2 或 fraction2。元素数为窗口数 × 种子数 × 4 × 16 × 通道数。逐轨迹行须提供三项，汇总表有三项时须注明种子数，value 可空 |

合格记录按原粒度保存在私有 `nf_user_records.csv`。仅同一训练种子内的完整轨迹网格可合并，保留各自的平方误差和与元素数。逐种子记录不会自动生成跨种子汇总。汇总值不会拆成逐场记录或生成方差和区间。空模板保持 `user_completed_pending_import`。其他任务、缺失口径、重复键及不兼容数值按行号和原因进入 `nf_user_conflicts.csv`，退出码为 2。此时 `READY` 只表示复核文件已写全，仍须检查 `nf_user_status.csv`。复核后从原始基表向新目录重做导入。导入目录仅作私有审阅，未经同意不发布。
