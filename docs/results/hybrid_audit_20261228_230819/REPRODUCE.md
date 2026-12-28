# 只读复算与证据索引

[主报告](README.md) · [口径](PROTOCOL.md) · [前向审查](TRACE.md) · [原始文件到发布文件的校验表](data/archive.csv) · [复算字节校验](bytecheck.csv) · [测试](TESTS.txt)

## 执行身份

- 批次 `hybrid_audit_20261228_230819`，北京时间 2026-12-28 23:08 起。启动分支 `research/casr-tacmind-pilot`、上游与参考提交均为 `03df6edb268f5bcdc3040a348b96af2dfd58c225`，无未提交改动或后续模型差异。`PROTOCOL.md` 在 23:19:46 固定，SHA-256 为 `1d4425cfd650687c87fef65982661d9875036983f08eeef627b94e7dd705aa05`。诊断与测试集成提交为 `c044aad438ef7d4e2ebd9c8e5f6d6cd45d979604`。新代码仅在 [独立目录](../../../scripts/diagnostics/hybrid_audit) 和 [专项测试](../../../tests/diagnostics/hybrid_audit)。
- 本地仓库 `/home/sia/Workspace/IROS2027/tacloop`，原始外部骨干在相邻 `tac-loop/latent-A2A`。工作区 `runs/hybrid_audit_20261228_230819`，下称 `R`。H200 离线机批次在 `/data/wyx/casr_20261221/hybrid_audit_20261228_230819`，下称 `H`。两项 TacMind 的 `shared/recog0{3,7}/features.npz` 在 H，落盘后在远端复查 SHA-256，分别为 `31d4c6fc…172e5` 和 `6a1f13b2…1d50`。完整哈希见 [samples.csv](data/samples.csv)。其余复算所需的窗口、数值、原生平方误差和探针数据已回到 R。
- A、B、C、M 分别注册在 R 内各自目录的 `registration.json`，工作树为 `control/worktrees/{A,B,C,M}`。A 的源码验收在 CPU，提交 `084382f`。B、C 负责探针和独立审计，主审持锁派发两张 H200，PyTorch 2.7.0+cu126，UUID 分别为 `GPU-b4a6cf1f-9238-453e-dce9-625fd2d22cb9` 和 `GPU-c19fdd59-9ec5-4c0d-5f9e-ab5340ab0f34`。H200 工作结束后在原 RTX 5090 上串行复查正常归档，PyTorch 2.7.0+cu128，`GPU-91497b10-ca2c-c66e-da68-9d1a0561dd98`。没有占用 H20 或 L20。未发现可独立调度的 4090。
- 每次由主审先核对 UUID、计算进程及显存，再用已有 `runs/campaign_locks` 或 H 的上一级 `campaign_locks` 内按主机与 UUID 命名的文件取得非阻塞独占锁。设备隔离为单 UUID，代码核对该设备属性。5090 保留既有媒体进程并检查多次利用率。全部 GPU 作业结束后锁已释放，未遗留本轮计算进程。R 的 `control/*.sh` 和 `*.log` 留存原始命令、失败尝试和运行用时。
- B/C 主任务和双布局分别采用 `217d71f` 与 `268d34a` 的探针，最后一组 35 维共享任务采用 `75e0b2b` 与 `b91ed27`。两处探针差异仅为允许原有 35 维条件。通用加载脚本随归档格式扩展，早期入口的完整字节快照并非全部保留。每个任务实际执行的加载器和探针 SHA 见 [checkpoints.csv](data/checkpoints.csv)，保留 `e2db7660`、`34112902`、`0514aea1`、`459d13b3` 四个加载器版本的记录。不要把最终集成提交当作所有计算的启动版本。

## 数据和历史版本

|来源|相对仓库的权重与输入|核验与边界|
|---|---|---|
|FR3|`runs/fr3_subtasks_20261217/models/dit02`、`features`、`index.json`|原清单 `931c755` 缺两份子任务脚本，按实际源码摘要核对 `b72542d` 与当前源码。训练、验证划分为 174、22 条，Gauze 验证有合法窗口的轨迹为 21 条|
|TacMind|`runs/bench_dev_20261221/policy/{caps01,caps12}/recog/{03,07}` 与 `cache_v1`|原清单 `1bb3ada`，每项 80 条训练、10 条验证。核对旧入口 36 维 full。Recog 07 力时间轴来自 `runs/timeline64_20261225_111130/recog/tactile.csv`|
|双布局|`runs/openvitac_20261215/vq_multitask_v1/{paths/crossed,crossed/ae}`，`crossed/challenge_1222b/{memory_cache,offline01}`|原清单 `b72542d`。两个数据组共享 12 个模型。SIM‑14 全部 396 窗的描述性 RMSE 取 `all_pred`，区别于旧报告仅用 12 个交接起点。M02 取 48 个新几何交接起点，依据原文件单独计分|
|SIM‑14 共享三任务|`runs/openvitac_20261215/vq_multitask_v1/{paths/joint,policies,encoders/shared}`|`b72542d`。每任务每批 48 窗。只取原生 Vision 和连续 AE 的对应权重，目录名中的 vq 不代表使用量化表示|
|历史验证|`runs/bench_dev_20261221/policy/sensor01`、`docs/results/casr_development`、`docs/results/uni_20261225_083247`|旧干预仅复算已保存的预测。闭环只读历史逐场表，Recog 07 开发逐臂核对权重 SHA，预设与 S1 分开计数。[来源哈希](data/history_sources.json)|

[policies.csv](data/policies.csv) 对 96 个唯一权重列出 manifest、配置、划分、终步、门、日志及摘要。84 份训练日志有历史记录的哈希，双布局 12 份日志为本轮首记哈希，另查终步与原清单。FR3 原记录不含窗口顺序摘要，TacMind 逐种子四臂的存档顺序摘要相等。历史缺失的字段记为 NA。`checkpoints.csv` 中的 `val_data` 是训练目录内 `val.npz` 的摘要，各任务真正取用的预测及哈希以 [runs.csv](data/runs.csv) 的 `pred` 和 `pred_sha` 为准。按任务划分的 `cm/cs/ym/ys`、缓存和噪声摘要见 [inputs.json](data/inputs.json)。双布局按原 CUDA 生成器和批形状取噪声，摘要另存为 `cuda_noise`。

## 首选复算方式

只用 CPU，在本机仓库和原始存档上执行。目录 `Q` 由 mktemp 新建，全程不写回原数据。单独重画四图只需从仓库读取 `data`，无需任何权重、机器人或仿真环境。

```bash
set -euo pipefail
cd /home/sia/Workspace/IROS2027/tacloop
export PATH=/home/sia/miniforge3/envs/lfpilot/bin:$PATH
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
R="$PWD/runs/hybrid_audit_20261228_230819"
Q=$(mktemp -d "$R/master/recompute_XXXXXX")
D=docs/results/hybrid_audit_20261228_230819
P=scripts/diagnostics/hybrid_audit
export PYTHONPATH="$PWD/scripts:$PWD:$PWD/runs/fm_boundary_20261225/checks_av/deps"
export MPLCONFIGDIR="$Q/mpl" CASR_EVIDENCE_REPO="$PWD"
python "$P/history.py" --repo "$PWD" --batch "$R" --output "$Q/history"
python "$P/audit_results.py" --out "$R" --dest "$Q/summary"
python "$P/crosscheck.py" --out "$R" --summary "$Q/summary" --history "$Q/history" --dest "$Q/check"
python "$P/inventory.py" --repo "$PWD" --out "$R" --summary "$Q/summary" --dest "$Q/catalog"
python "$P/figures.py" --data "$Q/summary" --dest "$Q/figures" --pdf
diff -rq "$Q/history" "$R/master/history"
diff -rq "$Q/summary" "$R/master/summary02"
diff -rq "$Q/check" "$R/master/crosscheck01"
diff -rq "$Q/catalog" "$R/master/inventory02"
python scripts/check_forward.py
A1_REAL_EVIDENCE=1 pytest -q tests/diagnostics/hybrid_audit/
A1_REAL_EVIDENCE=1 pytest -q tests/
```

[实际核验](bytecheck.csv)以原文件的完整字节为准。脚本重算 17 份汇总、5 份历史结果、2 份交叉检查、4 份清单和 8 张 PNG / PDF，共 36 份逐一一致。首次包装日志结尾手填了 29 份汇总，实际清单为 28 份，不含 8 张图。Git 中的文本统一为 LF，避免以换行差异误判数据变化。用 `sha256sum -c SHA256SUMS` 在本报告目录检查发布文件。无需访问私有数据的重画指令为 `python "$P/figures.py" --data "$D/data" --dest "$(mktemp -d)" --pdf`。

## 原始输入、运行和角色分工

以下为已执行的计算说明。复算使用新目录，保留原始作业的 UUID 检查、非阻塞资源锁和进程占用检查。不要在历史目录运行训练与评估入口。下列变量的含义为 `SRC` 指原始读库根，`NEW` 指新建批次根，`ID` 指独占设备 UUID。代码根与数据根可以不同。

1. 本地从 `runs/fr3_subtasks_20261217` 读取四段的训练与验证缓存。H200 从 `H/shared/weights/runs/bench_dev_20261221` 读取原 `cache_v1`。时间轴仅取 `split=train/val` 且轨迹前缀为 `recog/07/` 的原始行，保留表头和原换行，得到 R 和 H 中的 `shared/contact.csv`。24,601 行、33 字段均与源表对应行一致，摘要为 `276ba0c12544dbcaeca1c3f9da4d19c13c618933643e9ae6c2b88c40e07b57c5`。`prepare.py` 需要显式传此子表，避免读取其他轨迹的事件时间轴。
2. 本地依次执行 `archive.py --repo "$SRC" --out "$NEW" draw dispense cap gauze`、`prepare.py` 同参数。H200 执行 `archive.py --repo "$SRC" --out "$NEW" recog07 recog03` 和 `prepare.py --repo "$SRC" --out "$NEW" --force "$NEW/shared/contact.csv" recog07 recog03`。`sim14.py --repo "$SRC" --out "$NEW" sim14 m02 weight_classify hardness_classify pull_drawer` 使用本地仿真归档。以上是按数据源合并列出的参数，实际按优先级先完成主任务再扩展。所有脚本均在 `$P` 下。按 `shared/<task>/weights.txt` 精确暂存必要文件，复用 H200 已有 TacMind 权重。`ready.json` 约束每组 `inputs.npz`、`features.npz`、`models.json`、`windows.csv`。不移动历史权重。
3. A 使用原注册工作树 `R/control/worktrees/A` 和 `R/A_code`。在 CPU 环境固定 `CUDA_VISIBLE_DEVICES=""`，调用 `$P/code/audit.py --name <新名> --shared` 复核主任务，扩展使用 `--tasks cap gauze crossed` 和 `--tasks recog/03 --shared --recog03-cache "$R/shared/identity/20006.npz"`。`code/consolidate.py --runs <三个批次> --name <新名>` 检查合并。A 脚本保留本机固定路径和注册检查。实际批次为 `primary_01`、`extensions_01`、`recog03_cache_01`，完整命令见 `R/A_code/A1_reproduce_zh.md`。原始 A 报告中的 CPU 偏差由下文精度复核补充。
4. B、C 分别运行下列模板，`ROLE` 分别为 `features` 与 `gradients`，`BS` 分别为 192 和 80。`LABEL` 与任务列表在下表给出。空闲确认、CPU 环境、锁和变量的完整记录见 R 下 `control/{B,C}_*.sh`。原脚本硬编码了历史输出目录，仅供追溯。

```bash
python "$P/run_probe.py" --out "$NEW" --weights "$SRC" --role "$ROLE" \
  --uuid "$ID" --tasks "$@" --modes hybrid query parallel vision --batch "$BS" --label "$LABEL"
```

|LABEL|位置参数|每组正式产物|
|---|---|---|
|primary|draw dispense recog07|R 下 `B_features/primary`、`C_gradients/primary`|
|secondary|cap gauze recog03|各自 `secondary`|
|layouts|sim14 m02|各自 `layouts`|
|shared_sim|weight_classify hardness_classify pull_drawer|各自 `shared_sim`|

`run_probe.py` 先用原生 `sample` 校验首个历史批次，再做前向统计。梯度角色仅在共同的训练与验证窗口上计算。特征和梯度角色都使用实际普通 DiT，校验原始核心文件哈希和权重。任何历史替换分支均不调用。按 `<任务>/<策略>_s<种子>.{npz,json}` 记录结果。输入噪声取原生 draw 0，并在不同策略、种子和五个流时间中固定。训练集子样本使用同一确定性规则，未读取过去优化步骤的噪声。

5. 主审额外运行 `batch_vjp.py` 和 `numerics.py` 于 H200，参数均为 `--out "$NEW" --weights "$SRC" --dest <新目录> --uuid "$ID"`。待上述作业全部退出后，RTX 5090 执行 `numerics.py` 同参数并加 `--layouts --shared`，以及 `verify_m02.py` 同参数。只离线读取已有正常观察，不改变任何输入通路。结果在 R 的 `master/{batch01,precision01,original5090,m02_raw01}`。原始图表为 `master/figures02`，可直接使用同名 PDF 矢量文件。另有本机四页中文审阅版 `master/deliver/CASR_Hybrid_Audit_ZH.pdf`，用 `/usr/bin/python3 "$R/master/brief.py" "$D" "$Q/brief.pdf"` 从发布数据排版，需要 Cairo、Pango 和 Noto CJK。所有阶段的统计重算均不占 GPU。

## 偏差与失败尝试

|现象|定位和处理|影响|
|---|---|---|
|首次小批检查的 B/C 行号不同|B 取前四行，C 取分层四行。对齐 Draw 的 13、25、27、74 和 Recog 07 的 0、8、19、38 后，两组 FM 损失最大差均为 0|`smoke01` 和 `aligned` 留在 H，均不进入正式统计。正式文件按行键重连|
|Recog 03 首次 CPU 重新编码与训练缓存有差别|相同 8 个观察点，视频相对 L2 差 8.45%–10.35%，触觉 0.0414%–0.0419%，动作最大差 564.846 mrad。保留[特征差](data/a_recog03_features.csv)和[初次比较](data/a_recog03_uncached.csv)。恢复原缓存并按 SHA 验证后复核|原始差异可能混合编码精度、设备和执行实现。未将重新编码组当作同输入对照|
|原缓存仍有一个 CPU 差值 14.399 mrad|Parallel s1，轨迹 20006，帧 0，draw 3，第 16 步 J2。H200 原生批 192 对照中，`highest` 对 `high` 的输入起点相同，首次速度相对差 0.0300%，第 18 次调用达 5.36%。前 4 步关节最大差 2.295 mrad，末端达 14.419 mrad。CPU 与 CUDA 同为 `highest` 时该窗最大差 0.0194 mrad|恢复 CUDA `high` 匹配全部 192 块。这是同一预测的算术复现问题，不能外推为 Hybrid 故障。[逐轴](data/a_recog03_axes.csv) · [逐次](data/recog03_calls.csv)|
|共享三任务 plan 的保存位置不同，Vision 缺参考张量|加载器最初拒绝 plan。核对 `train_sim_codes.py`，外层 JSON 另加 Git、GPU、Torch、参数量，补齐四项并严格逐项匹配。Vision 的原生 `load_view("none")` 还需 `reference` 确认张量类型，按原接口传入|保留已经成功校验的 Weight 三个触觉模式，仅处理剩余模式和任务。无权重变化。两版探针只扩展输入宽度检查|
|SIM‑14 和 M02 的简化重放存在浮点差|H200 对原 RTX 5090，双布局与三任务共享组最大关节差分别为 0.157、0.606 mrad。恢复原设备后对应参考值均逐值相同。M02 的简化回放在原设备仍有 0.183 mrad 最大差，288 个 draw 0 双布局判定变化 0 个，分母含四臂|按原始载入和观察打包执行 `verify_m02.py`，视频和三个 AE 的触觉特征一致，576 块完全重现。未单独隔离简化调用的底层数值来源。此处 288 对与历史每策略四次采样的 288 对分母构成不同。[双布局](data/layouts_5090.csv) · [共享三任务](data/shared_5090.csv)|
|清单导出对双布局重复传入 layout 列|CPU 打包中断。改用保留全部原字段的字典合并，重新核验预期行数、窗口键与摘要|只影响清单写出。未重复计算任何模型或改变样本|

时间轴阶段、进度三等分、梯度方向判断和历史行为指标的统计单位均见[主报告](README.md)。主设备记录见 [inputs.json](data/inputs.json) 和 [checkpoints.csv](data/checkpoints.csv)。B/C 各自的独立窗口级摘要留在 `B_features/primary_summary` 和 `C_gradients/review_primary_bc`。它们按各自读数单位复核单窗数值，正文统一使用预先固定的等轨迹口径。
