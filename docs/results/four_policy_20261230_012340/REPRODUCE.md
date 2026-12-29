# 四策略结果复算与版本定位

批次为 `four_policy_20261230_012340`，基于 `c9a37c55810116ac5284dec0be8b436d319578cc`。仅发布代码、脱敏表、文件指纹与复算证据。请从仓库根运行，保留原有 docs/results 下历史研究包的相对位置。

## 无需训练和仿真的公开复算

使用 Python 3.10.22 与 NumPy 1.26.4。在临时目录中重建各表，不读取原始观测、私有权重或外部服务器。

```bash
OUT=$(mktemp -d)
bash scripts/four_policy/master/reproduce.sh "$OUT/rebuilt"
```

入口分两次归并。独立复核包先从历史索引、补充回执和 FR3 存储指纹生成表格，检查两个数据源与主控核对表的一致性。主控脚本再从逐场原生判定、逐轨迹 SSE 和计数复算 300 个场景、36 个仿真种子单元、24 个阶段比例、9 个配对区间和 12 个有数据的 FR3 单元。复算不重新运行策略。命令末尾还会核对 300 条训练版本与执行版本记录。

[训练索引](checkpoint_manifest.csv) 中的版本指训练来源。[作业台账](job_ledger.csv) 中的 revision 沿用这一口径。290 场的执行代码与训练提交不同，见 [完整映射](crosscheck/release_revisions.csv)。220 条历史执行版本来自旧 NF 台账，80 条新增版本来自本次原始回执。早期归档的独立核对表没有补写旧 revision 字段。每场按任务、模型、训练种子、场景号和回执哈希对接。

## 原始材料与独立审查

私有存储以 `runs/` 为根。本批次的 `control/verified`、`control/finals`、`control/collected`、`control/permits`、`control/sealed_services` 分别存放权重校验、终局、归档校验、单次许可和租约日志。实际媒体以 [视频索引](video_index.csv) 中相对路径为准。两台实验机均在同名批次下保留源快照及租约。FR3 完整交接清单为同批次私有根的 `fr3_handoff.csv`，权限 0600。未纳入 Git。

只读原件命令如下。RUNS 取已授权的归档根。部署只需公开复算时可以跳过这一节。

```bash
set -e
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD/scripts:$PWD"
F=docs/results/four_policy_20261230_012340
X="$RUNS/four_policy_20261230_012340"
O=$(mktemp -d)
python -m four_policy.master.catalog "$X" "$F" "$O/models"
python -m four_policy.master.native docs/results "$RUNS" "$X" "$O/master"
python -m four_policy.master.publication "$F" "$O/master" "$O/check" --run "$X" --tables "$F"
python -m four_policy.audit.archive --runs "$RUNS" --run "$X" --results docs/results \
    --out "$O/archive" --require-complete --decode-history
python -m four_policy.audit --archive "$O/archive" --master-native "$O/master/native_check.csv" \
    --checkpoints "$F/checkpoint_manifest.csv" --storage-index "$F/fr3_storage.csv" \
    --coverage "$F/coverage_after.csv" --out "$O/tables" --require-complete
python -m four_policy.audit.release --tables "$O/tables" --against "$F" \
    --archive "$O/archive" --storage-index "$F/fr3_storage.csv" \
    --private-handoff "$X/fr3_handoff.csv"
```

执行时先独立解码历史可用视频，再使用 `--prior-movies` 引用同哈希索引代替上面的 `--decode-history`。新增视频和压缩包逐个解码或校验。另有 20 份 U1 原生录像，不能把两种格式当作额外回合。每场物体与姿态仅用于事后核对。私有原件可重新检查事件和数据流，公开表只能复算所提供的逐项证据。

## 原始执行版本

| 步骤 | 固定版本 | 记录 |
|---|---|---|
| 现场盘点 | `c9a37c55810116ac5284dec0be8b436d319578cc` | [盘点](inventory.csv)、[查重](coverage_before.csv)、[冻结计划](frozen_plan.json) |
| U1 增补及 Recog 训练集缓存 | `03fcaf2c2ae4cb8a258def6b392415928eff0634` | ACT-VT 和 DP-VT 分别增加种子 1、2 |
| Recog DP-VT | `68b9de8eabfbedd14df29cf48ca0b921efda8479` | 种子 0、1、2 的末步 EMA |
| U1 模型服务及渲染 | `3352ceba1e04501c90bf660de30f1f3f7ca2021a` | ua01 与 ud01 各 10 场 |
| Recog 模型服务及渲染 | `485f75c9b8d1a975b50ccd4a77c27b917c55a888` | td01 对应 T1 的 15 场和 T2 的 45 场 |

新增训练在 H200 完成。环境为 PyTorch 2.7.1+cu126、Diffusers 0.33.1。预检更新数为零。训练入口为 `scripts/four_policy/master/train_env.sh`，参数为训练键、`train` 和 [冻结摘要](frozen_plan.sha256)。每键 8,000 次更新、有效批量 128，采样器种子为 1000 加训练种子。[训练核验](training_checks.csv) 逐键保留优化器、学习率、精度、初始化、生成器、窗口、重载误差和文件摘要。[监测的图像通路](stream_checks.csv) 保留 28 份输入证据。新增闭环使用 H200 推理和 L20 原生仿真，按 `model.sh`、`render.sh`、`issue.py` 及 `collect.py` 依次接入、派发和归档。签发与官方终局分开登记，每个键最多消费一次。本批次所有授权键已经封存。

- U1 的 16 条训练、2 条验证轨迹产生 515 / 65 个合法窗口。ACT-VT 从槽 0 执行 8 步，DP-VT 从槽 1 执行 8 步，首条均为 q[t+1]。第一指位置按 0.04 m 缩放。控制与物理频率分别为 60、120 Hz。
- Recog 07 的 80 条训练、10 条验证轨迹产生 20,933 / 2,318 个合法窗口。DP-VT 两帧条件为前帧与当前帧，首帧左填充。槽 0 预测 A[t−1]，执行槽 1 到 4，首条为 A[t]。控制与物理频率分别为 20、100 Hz。DP-VT 使用 100 步训练扩散和 20 步 DDIM，ACT-VT 使用零潜变量。输入顺序和精度见 [协议](protocol_diff.csv)。
- FR3 按 Cap、Draw、Dispense、Gauze 对应 4,057、2,890、1,735、1,321 个验证窗口，覆盖 22、22、22、21 条有效轨迹。目标是专家绝对指令 A[t+1] 到 A[t+16]。ACT-VT 单次确定性预测，DP-VT 和 Vision 各四次已存采样。分别对关节与夹爪累计平方和及元素数，按全体元素求均值后开方。仅关节再乘 1,000 换算到 mrad。
- 配对区间使用 NumPy default_rng(20261230)。每个场景先计算三个种子的平均配对差，再以场景为单位有放回抽取同样数量的场景，共 10,000 次，取第 2.5 与 97.5 百分位。胜负计数保留 3 × 场景数个配对。

原始协议和接口详见 [U1](../../../scripts/four_policy/uni_vt/README.md)、[Recog 07](../../../scripts/four_policy/recog_dp/README.md)、[执行端](../../../scripts/four_policy/sim/README.md) 和 [独立审查](../../../scripts/four_policy/audit/README.md)。

## 测试入口

```bash
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD/scripts:$PWD:$LATENT_A2A"
python scripts/check_forward.py
python -m pytest -q tests/four_policy/ -rs
pytest -q tests/ -rs
```

LATENT_A2A 指向已安装的同版本依赖源码。表格另以 pdfLaTeX、booktabs、10 pt 双栏 article 和 498 pt 正文总宽度编译。4 张表生成 4 页，无溢出。测试细节见 [TESTS](TESTS.md)。
