# 复算与实验复现

本次开发批次为 `adaptive_20261229_013742`。起点为 `eddabf03b99f8eba69bd7be12748fd06ea456a00`，独立分支为 `research/casr-adaptive-adaptive_20261229_013742`。所有命令从研究分支根目录执行。原始观测、权重、主机配置和用户任务书仅在授权存储中保留。

## 1　只有 Git 仓库时

最小复算依赖 Python 3.10 和 NumPy 1.26.4。下面的程序只读公开数字。首个检查逐文件核验交付摘要。独立校验器把四个冻结文件的摘要固定在源码中，从每个示范的误差平方和和每场的实际结果重新计算。它不导入训练器、仿真器或原有评分器。

```bash
RID=adaptive_20261229_013742
D="$PWD/docs/results/$RID"
(cd "$D" && sha256sum --check --quiet SHA256SUMS)
python scripts/adaptive_packet_check.py --data "$D/data"
TMP="$(mktemp -d)"
python scripts/adaptive_publication.py --data "$D/data" --out "$TMP/tables"
python scripts/adaptive_live.py --data "$D/data" --out "$TMP/comparison"
diff -r "$D/comparison" "$TMP/comparison"
python scripts/adaptive_reselection.py --data "$D/data" --lifts "$D/after/object_lifts.csv" --out "$TMP/after"
diff -r "$D/after" "$TMP/after"
python scripts/adaptive_first_packet.py --data "$D/data" --inputs "$D/initial/inputs.csv" --out "$TMP/initial"
diff -r "$D/initial" "$TMP/initial"
python scripts/adaptive_wall_time.py --data "$D/data" --trials "$D/wall/trials.csv" --out "$TMP/wall"
diff -r "$D/wall" "$TMP/wall"
for f in RESULTS.md video_index.md; do
    cmp "$TMP/tables/$f" "$D/$f"
done
```

主比较为 T2 官方完整成功率 Full − DPX。`--allow-partial` 只用于施工期间的独立检查。验收不传该参数。若某项指令报错，保留输入和错误记录，先核对摘要、样本数、键和环境。`data/packet.json` 给出每一份入包文件的 SHA-256 以及解压前后的字节数和摘要。`.gz` 结尾的文件可用 `gzip -dc` 读取。

图表由 `scripts/adaptive_figures.py` 绘制。模型图、FR3、T2 的差值图与逐场网格可以直接从轻量表格生成，不需要模型。重新生成时 PDF 的写入日期可能不同。本批仅生成中文研究结果、图表和录像索引。

```bash
MPLBACKEND=Agg python scripts/adaptive_figures.py --audit "$D/data" --out "$TMP/figures"
```

中文简报中的数值来自同一份数据，短评另存于 [interpretation_zh.json](interpretation_zh.json)。生成器使用 fontTools 4.65.0、Matplotlib 3.10.9 及 Noto Sans CJK 字体合集中的简体中文常规和粗体字形。本机字体包为 `fonts-noto-cjk 1:20220127+repack1-1`。其他系统可以用 `--font-dir` 指定放置 `NotoSansCJK-Regular.ttc` 与 `NotoSansCJK-Bold.ttc` 的目录。生成时只把所用字形嵌入 PDF。

```bash
python scripts/adaptive_diagram.py --out "$TMP/layout"
python scripts/adaptive_brief.py --data "$D/data" --notes "$D/interpretation_zh.json" \
    --out "$TMP/report_zh.pdf"
```

## 2　有完整本地证据时

`R` 指向工作区中的授权证据根目录。公开仓库不包含该目录。在独立 worktree 内执行时，用 `CASR_RUNS` 指向实际 `runs` 目录。CPU 分析环境与已封存的 GPU 环境分开，版本见 [versions.json](data/versions.json)。本地环境包含 PyAV 17.1.0、libx264、Pillow、NumPy、OpenCV、Matplotlib 及项目原有依赖。全库测试还需原项目使用的 RoboVerse 依赖。

```bash
RID=adaptive_20261229_013742
R="$(realpath "${CASR_RUNS:-$PWD/runs}/$RID")"
export CUDA_VISIBLE_DEVICES=""
export PYTHONPATH="$PWD/scripts:$PWD:${PYTHONPATH:-}"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python scripts/check_forward.py
python -m pytest -q tests/adaptive
python -m pytest -q tests/
A="$R/analysis/recheck_$(date -u +%Y%m%d_%H%M%S)"
bash scripts/adaptive_recompute.sh "$R" "$A"
```

复算脚本只调用本地 CPU。它也会按两个平台首批已签收的各两个预定回合编号，从本地原始图像重建首包。`$A/pilots.csv` 应与 `$D/evidence_1446/pilots.csv` 完全一致。`$A/nf` 和 `$A/initial` 分别核对所有 NF 请求的历史掩码和每场首次观测摘要。`$A/wall` 按原回执中的计时边界拆分推理和仿真等待，不会触发新测速。它核对存档租约和远程回读凭证，复算两遍数值，检查各表的一致性。还会重新解码全部逐场视频并导出同步对比。重新生成的录像和 HTML 在 `$A/videos`。其中 `gallery.html` 链接全部单场和同步录像，`history.html` 可按场景、策略和触觉读入状态核对历史帧及当前帧。后者只列第一次明确选择前有历史位置证据的请求，以目标位置最近一次可见的真实输入为默认值，可回看本次请求用到的其他可见历史帧。两个页面都使用本地相对路径。移动导出目录时需保留与原始录像的相对目录结构，或传入原始运行目录重新生成页面。仓库的录像索引始终指向本次交付快照。脚本要求新目录，避免覆盖任何旧结果。

旧归档的可选回归测试把代码文件的字节摘要列为输入。`scripts/train_policy.py` 新增 `architecture="adaptive_v1"` 分派后文件摘要发生了变化。回放旧的 Hybrid A1 和 UniVTAC S3 封存证据时，须在 `eddabf03` 的独立工作树中使用旧源码和相匹配的私有证据。旧校验拒绝在新分支签署这两类历史回放。保留了原有校验。新分支的 `tests/adaptive/test_policy_factory.py` 另行用合成输入核验不带该开关的构造、严格加载与推理。两种检查覆盖的对象不同。

* `train/<task>/<mode>_s<seed>/` 中的 `manifest.json`、`completed.json`、`train.jsonl`、`order.npy`、`eval_val.json`、`predictions.npz` 与 `probes/` 支持复查窗口与原始预测。完整 `model.pt`、`resume.pt` 和冻结特征库在 H200 项目的同名运行目录，保留每个模型的末步权重与恢复状态。对应摘要见 [models.csv](data/models.csv)。
* `rollout/<task>/<mode>_s<seed>/<scene>/` 保存复位记录、逐次输入索引与指纹、门与动作、实测状态以及任务回执。`media/` 同一相对层级有 `score.json` 和 `video.mp4`。`control/grants` 与 `control/receipts` 区分已签发、已受理与有效终局。正常任务失败和流程故障分开核算。
* [archive_index.csv](data/archive_index.csv) 的 `store` 表示授权存储代号。`archive` 相对于该存储的本批目录。无损档案按场保存传感记录，落库先校验成员、字节数及摘要，随后再在存储端读取校验。受控迁移只释放本轮已验证的暂存副本。离线复算使用既有回读记录。需要在线复核存储时由授权主控执行 `scripts/adaptive_evidence.py --verify-remote`，保留既有逐场回读证明。
* `timing/<task>/<mode>_s0/` 存同步计时原文。各组独立冷启动，预热 20 次后测量 100 次。算法时间与传输时钟分别记录。`control/ledger.jsonl` 与 `evidence/hosts` 是分配、释放、设备采样和命令依据。

## 3　训练和部署的真实路径

| 平台 | 训练 / 验证示范 | 训练 / 验证窗口 | 本体 | 16 步目标 | 前缀 |
|---|---:|---:|---|---|---|
| Recog 07 | 80 / 10 | 20,933 / 2,318 | 9 维实测 | 当步至第 15 个后续专家指令 | 20 Hz，4 步 |
| Grasp Classify | 16 / 2 | 515 / 65 | 7 轴与首指位置 | 后续第 1 至 16 步实测位置 | 60 Hz，8 步 |
| Cap | 170 / 22 | 32,255 / 4,057 | 7 轴与夹爪开度 | 后续第 1 至 16 条专家指令 | 仅离线 |
| Draw | 167 / 22 | 22,489 / 2,890 | 同上 | 同上 | 仅离线 |
| Dispense | 167 / 22 | 13,201 / 1,735 | 同上 | 同上 | 仅离线 |
| Gauze | 164 / 21 | 11,137 / 1,321 | 同上 | 同上 | 仅离线 |

**训练调用链**　平台缓存入口 → `adaptive_sensors` 编码双路视觉、连续 AE 的双指 Z 和当前 E → `adaptive_bank.Bank` 选择任务与有效窗口 → `adaptive_train.train` → `adaptive_policy.make_policy` → `train_policy.build_policy` 的 `adaptive_v1` 分支 → `train_casr_crossed.bind` → 第一个块后的读出增量 → `openvitac_fm.loss`。每个任务只使用训练窗口统计本体与动作的均值和总体标准差。动作按 8 个通道跨时域统计，分母下限 `1e-5`。统计及精度协议随权重保存。

**部署调用链**　`adaptive_tac_rollout` 或 `adaptive_lab_sim` 收集真实观测 → `adaptive_client` 经专用通道发送决策时刻、状态、历史长度、按指纹去重的图像与适用的触觉观测（V 不传触觉，NH 只传当前视觉，时间索引另存于回合记录） → `adaptive_infer.Worker` 核对任务、模式、种子、模型摘要、缓存、预检凭据，严格载入第 8,000 步模型和归一化参数 → 相同的 `adaptive_sensors` → `adaptive_policy.physical` 与 `openvitac_fm.sample` → 反归一化后返回 16×8 → 原生控制器执行前缀。对一份请求只做一次传感编码。十步中点法每步调用两次速度网络，积分从 0 到 1，网络调用的流时间为 0、0.05、…、0.95，动作、查询与门随速度调用更新。跨机等待暂停物理仿真。

1. **Recog 07** 使用 100 Hz 物理时钟、20 Hz 指令与原生 TaskSuccessMonitor，最多 552 条指令。T1 为 9000–9004，T2 为 9100–9114。取官方场景生成器的命名物体和碗的 XY，先登记名义初态，再按实测状态核对。同物体最大分量差不超过 0.1 mm 时标记重复。配对时还核对关节与物体姿态，分别保留完整样本和严格子集。
2. **UniVTAC** 沿用 clean51 的预抓持、120 Hz 物理、60 Hz 控制与绝对位置接口。首指输入为物理位置除以 0.04 m，沿用原来的范围处理，目标缩放一次、下发时还原一次。不引入历史本体差分。训练标签是下一步实测值。首个请求没有实际历史画面。
3. **FR3** 按 `split_names` 的 174 条训练与 22 条验证示范筛选 dit02 合法分段。每个决策窗口从 `t=31+8k` 的原网格取样，要求 `t-31` 到 `t+16` 全在同段。分段算法仅用于离线筛选。原生开度为 `clip(1−raw/10000,0,1)`，1 为打开。评价时保留原始预测，包括范围外预测。两台固定相机为 front/high。对齐补充原图后重新编码，没有沿用包含当前帧的旧混合特征。按 174 条训练示范的 674,056 帧复核连续 AE 的原始标定。模板包含接触样本。名义 30 Hz，真实源时钟的年龄分位数见 [fr3_clocks.csv](data/fr3_clocks.csv)。同一示范的不同段不能视为不同机器人。正式留出集未启用。

每组独立训练。种子 0、1、2 按公共参数名映射相同初值，独立随机流产生训练窗口、标准高斯噪声与均匀流时间。对相同任务和种子逐项比较哈希。单次更新为 128 个有放回的窗口，使用 BF16 autocast、fused AdamW、学习率 `2e-4`、权重衰减 `0.01`、250 步预热、余弦下限比例 `0.05`、全局梯度裁剪 1。`loss` 令带噪动作在高斯样本和标准化动作之间线性插值，拟合目标为动作减噪声。没有按验证成绩选点。条件路径、位置和门的公式见 [MODEL.md](MODEL.md)。

## 4　原始执行记录与重新构建条件

唯一运行键、任务版本、完整命令和源码摘要分别见 [frozen.json](data/frozen.json)、[sources.json](data/sources.json)、[commands.csv](data/commands.csv) 及 [models.csv](data/models.csv)。`{R}` 表示节点上的本批目录，`{H}` 表示该授权节点的项目根。命令是实际租约记录，含被隔离的故障启动。不要按行重放至已用目录。每条记录的 `revision` 可在本研究分支历史中检出，`package_sha256` 指向该版本实际分发的 `source.sha256` 清单。

逐场 `revision` 对应推理端，非仿真记录器的版本。记录器按租约及其源码摘要追溯。Recog 最早两场 `T_000` 和 `T_001` 各 138 次请求有总往返与工作端计时，缺少打包和独立客户端时钟，分项统计不补零。新增开发初态按具名瓶盖及碗的复位 XY 最大分量差与先前场景比较，0.1 mm 内记为重复并保留。跨模式严格配对另核对执行首帧。

- `adaptive_plan.py` 根据受控任务书和预先冻结的 `scenes.json` 生成训练、闭环清单。`adaptive_dispatch.py` 打包干净代码，在节点检查文件哈希。私有主机信息通过 `control/hosts.json` 传入。每个别名包含连接参数、目的节点、项目根与批次根。未发布这些连接参数。
- `adaptive_lease.sh` 锁定逻辑键与物理 GPU UUID，再检查活跃进程和显存。`adaptive_sim.sh` 为原生渲染单独加锁。`adaptive_{recog,uni,fr3}_cache.py` 分段建库，`adaptive_check.py` 分离初始化测试副本与正式初始化。`adaptive_train.py` 的单键参数只有 `--run --task --mode --seed`。`adaptive_infer.py --check` 对齐原生输入、噪声与离线动作。`adaptive_release.py` 在工程验证通过后签发其余种子。
- 恢复时使用完整优化器、随机数生成器、窗口顺序、学习率位置和训练步数。闭环执行时使用 `adaptive_rollouts.py` 和 `adaptive_native_queue.py`，场间密封回执，控制器等待上一条完成才放行下一条。`adaptive_preserve.py` 进行逐场无损转存、视频和评分核验。官方终局一经产生就保留。
- 训练及推理使用 H200。仿真使用独占 L20、Isaac Sim 5.1.0 及两平台原有环境。必须具备相应数据、商用仿真器许可、预训练编码器和项目依赖。Git 中没有打包私有模型或受限仿真资源。用户侧的轻量复算不需要这些资源。

## 5　回看 9101 的胜负反转

[两段同步对照](video_index.md)按冻结顺序分别给出首个 Full 负和首个 Full 胜的配对。二者恰好是同一场景的不同训练种子。查看 8.50 s 的对比画面时，已经成功的一侧会停在最后状态。下列命令只摘录两侧当时显示的官方记录和最终记录，先校验已封存的回执和 `goals.json`，不改写评分。控制步从 1 计，状态 0 为复位，状态 `i` 对应目标记录 `i−1`。

```bash
RID=adaptive_20261229_013742
D="$PWD/docs/results/$RID"
R="$(realpath "${CASR_RUNS:-$PWD/runs}/$RID")"
TMP="$(mktemp -d)"
python - "$R" "$D/data/episodes.csv" <<'PY' > "$TMP/goals_9101.json"
import csv, hashlib, json, sys
from pathlib import Path
run, rows = map(Path, sys.argv[1:])
def signed(file, expected):
    data = file.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(file)
    return json.loads(data)
cases = []
with rows.open(encoding="utf-8") as f:
    for r in csv.DictReader(f):
        if (r["queue"] != "T2" or r["scene"] != "9101" or
            r["mode"] not in {"Full", "DPX"} or r["seed"] not in {"0", "2"}):
            continue
        d = run / "rollout" / r["task"] / (r["mode"]+"_s"+r["seed"]) / r["scene"]
        end = signed(d / "completed.json", r["receipt_sha256"])
        h = end["sha256"]["goals.json"]
        g = signed(d / "goals.json", h)
        if len(g) != int(r["steps"]) or str(g[-1]["success"]) != r["success"]:
            raise ValueError(d)
        i = min(len(g), 170)
        cases.append(dict(scene=9101, mode=r["mode"], seed=int(r["seed"]),
                          receipt_sha256=r["receipt_sha256"], goals_sha256=h,
                          state_shown_at_8_5_s=i, shown=g[i-1], terminal_step=len(g), terminal=g[-1]))
if len({(c["mode"], c["seed"]) for c in cases}) != len(cases) or len(cases) != 4:
    raise ValueError("incomplete 9101 evidence")
print(json.dumps(sorted(cases,key=lambda r:(r["seed"],r["mode"])), indent=2, sort_keys=True))
PY
cmp "$TMP/goals_9101.json" "$D/goals_9101.json"
```
