# NF 证据包复算

## 公开复算

在本分支仓库根目录执行。仅用 CPU 读取 Git 中的冻结表格和摘要。不会加载策略、连接仿真服务、申请设备或执行预测。保留仓库中的历史结果目录，不能只下载本文件夹。

本次精确复算环境为 Linux、Python 3.10.22、NumPy 1.26.4、Matplotlib 3.10.9、FreeType 2.6.1、Pillow 12.3.0，字体 DejaVu Sans。脚本固定渲染元数据与 SVG ID。字体、压缩库和绘图库版本差异可能改变文件字节。

```bash
set -euo pipefail
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$PWD/scripts:$PWD"
export MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1
P=docs/results/paper_nf_20261229_210100
B=$(mktemp -d)
export MPLCONFIGDIR="$B/font-cache"
python -m paper_nf.master.reproduce --root "$P" --out "$B/review"
python tests/paper_nf/C/check_bundle.py --root "$B/review/timeline" \
  --base "$P/timeline" --supplement "$P/timeline/supplement"
cat "$B/review/review.json"
```

脚本拒绝已有输出目录。结果按相对文件名及 SHA256 逐项匹配。主表、明细、时间轴、图形均比较实际文件，另核对中文数据表、图表索引和跨来源一致性记录。下列命令可单独复算数值，避免字体环境干扰。

```bash
python -m paper_nf.master.tables --frozen "$P/inputs" --out "$B/tables"
diff -qr "$P/tables" "$B/tables"
python -m paper_nf.master.reference --tables "$B/tables" --out "$B/RESULTS.md"
cmp "$P/RESULTS.md" "$B/RESULTS.md"
python -m paper_nf.master.crosscheck --root "$P"
```

## 证据来源

- 父提交 `ae61eb877813e4ac85a1f6383f8962d1ec564b39`。以北京时间 2026-12-29 20:34:20 的 [Adaptive 封存快照](../adaptive_20261229_013742/checks/snapshot.json) 为准。旧的中间快照不参与计算。[模型与训练指纹](../adaptive_20261229_013742/data/models.csv) 和 [原回合](../adaptive_20261229_013742/data/episodes.csv) 保持原样。内部训练与部署版本分别为 `44fef51c16a0753d9e8ed9154fb02f2c0fae1c47`、`5dd196eb02bfe2a350563ba02daa27f597ebdcae`。
- 本轮计划的 SHA256 为 `165e2bea8ccd35e0f19d4cf57d4004ac758cd8c5a4abb8da7b9e5ae9713c8a38`。[冻结计划](tables/frozen_plan.json) 的候选清单与 [终局账本](tables/job_ledger.csv) 分工不同。前者记录派发前的状态，后者给出实际回执或缺失原因。唯一键包含协议、队列、任务、策略、训练种子、场景、环境种子和噪声标识。原生方法没有相应噪声字段时沿用其原生口径。录像、归档复制与重新打包均不计为回合。
- [主表输入清单](inputs/inputs.json) 覆盖脱敏历史回执证明、外部逐场与逐请求统计、测量初态差、必要的跟踪和视频指纹、旧 RGB 对照及原始提起事件。计划锁定的是派发时的清单。公开清单另补全 UniVTAC 外部归一化摘要，具体核对见 [freeze.py](../../../scripts/paper_nf/master/freeze.py)。[补充材料索引](source_index.csv) 记录不同工作区移交的分组文件。`external/` 与 `timing/` 是各自移交时的静态版本。纳入新增 ACT 后请使用 `tables/`。
- [统计实现](../../../scripts/paper_nf/B/README.md) 包含逐轨迹 RMSE 聚合、配对单位与条件分母。[计时口径](guide/EFFICIENCY.md) 覆盖 41 行历史与待核项。整合版 [efficiency.csv](tables/efficiency.csv) 另含两行本轮 ACT 的 L20 同机 socket 往返计时。算法成功率仅用官方终局，技术中断、无权重和用户待导入分别记账。
- [时间轴与完整补录](../../../scripts/paper_nf/C/README.md) 的最后一节对应本次实际使用的补充标注。须同时使用 `inputs`、`increment` 和 `supplement`。只使用前两项会漏掉其余策略的 78 场无选择回合与 21 次选择后转向。压缩录像的核查结果单列。
- [注意力复核](attention/summary/REPRODUCE.md) 记录六条已执行请求。公开的聚合表足以生成三幅诊断图。私有的逐头归档、原始投影张量与原始请求只用于已有复核。子工作区版本号、当时未推送的说明及阶段统计指各自交接时点。最终以本研究分支、[独立核对](crosscheck.json) 及 [测试记录](TESTS.md) 为准。
- [FR3 画面来源](guide/FR3.md) 和 [材料提取记录](guide/REPRODUCE.md) 对应同一专家示范。私有图内嵌相机与触觉原图，Git 只收录帧号、说明与校验值。公开复算可检查 [图表映射](figure_index.csv)，无法用散列还原私有像素。

## 授权归档的原始回执复核

以下可选步骤要求有本机私有归档及原始依赖。`RUNS` 指向现有项目的 `runs` 根目录，`N` 为本轮私有运行目录，输出使用全新路径。下列均为只读核对，**不要执行派发、训练、仿真重放或测速入口**。

```bash
N="$RUNS/paper_nf_20261229_210100"
python -B -m scripts.paper_nf.F.verify --strict \
  --runs "$RUNS" --results docs/results --locked "$N/M/locked" \
  --external "$N/M/external" --baseline "$N/F/audit/ready.csv" \
  --tables "$P/tables" --out "$B/audit"
(cd "$B/audit" && sha256sum -c READY && sha256sum -c SHA256SUMS)
diff -qr "$P/audit" "$B/audit"
python scripts/paper_nf/master/native.py --inputs "$N/M" --runs "$RUNS" \
  --legacy "$N/M/legacy" --out "$B/raw"
python scripts/paper_nf/master/freeze.py --run "$N" --native "$B/raw" --out "$B/refrozen"
diff -qr "$P/inputs" "$B/refrozen"
```

[F 的独立实现](../../../scripts/paper_nf/F/README.md) 不导入主表生成器。它读取历史凭据和原始终局，独立检查回合身份、权重、计数与配对。授权者可核对 `M/external/rollout`、`M/external/media/<book>/video.mp4`、`M/locked`、`M/current`、`M/projections` 与 `D/fr3`。本次临时取回的 96 个非 NF 归档副本在核验内容、标注及来源摘要后释放，原始归档仍由原持有节点保存。它们不属于公开复算依赖。以上私有步骤需现存的标注交接文件。

## 用户已完成的 NF 离线结果

[模板](tables/nf_user_import_template.csv) 保留原始粒度。未收到表格前，状态为 `user_completed_pending_import`，任务覆盖与硬件未知。FR3 的 `not_evaluated_in_F1` 只描述旧 F1 清单，并不代表用户没有做实验。旧 Query 和 Full 不填入 NF。

收到数据后，在私有目录映射字段并检查适用性。以下命令只对已有表做核对，不执行模型。使用新目录，切勿覆盖本包。

```bash
python -m scripts.paper_nf.B.import_nf --results docs/results --input "$USER_TABLE" \
  --baseline "$P/tables/fr3_results.csv" --out "$B/user_review"
```

FR3 自动合并仅支持同一验证划分、相同绝对指令时钟、16 步、同样采样与同单位。只有汇总值时保留原粒度，不还原方差、置信区间或逐场预测。微平均依赖平方误差和与元素数。未支持的任务和冲突行在私有目录单列，退出码 2 表示需要复核。原表未经许可不公开。
