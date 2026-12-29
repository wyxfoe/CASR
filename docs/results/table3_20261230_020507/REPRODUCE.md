# Table 3 复算

所有论文表格可仅用 CPU 从本目录内的脱敏证据重建。代码按本分支提交为准，仿真与训练保留各自的固定版本。表格按 20 个开发场景合并，不能把 T1、T2 的百分比做等权平均。

## 从空目录复算

在仓库根激活项目环境。用 Python 3.10.22、NumPy 1.26.4。完整测试还用到 PyTorch 2.7.0、pytest 9.1.1、PyAV 17.1.0。目标路径必须尚不存在。

```bash
bash scripts/table3/controller/reproduce.sh /tmp/casr_table3_cpu_rebuild
```

可在命令末尾加 `--check-latex`，需要带 booktabs 的 pdflatex。分别按 234、240、252 pt 单栏宽度编译，核对行宽、越界和缺字。表中第一项是正确提起，第二项是唯一主指标完整任务成功。

- `master/episodes.csv` 记录主控直接核对的结果、物理提起起点、复位摘要、噪声和训练端点。主控从这份证据复算 `master/counts.csv` 与 `master/effects.csv`。
- [独立证据](evidence.json) 是另一条提取流程的产物。[独立审计](../../../scripts/table3/audit/) 单独重建模型、逐场、逐种子、配对和 LaTeX。脚本先进行逐文件比较，再对照主控的独立统计。公开重建不访问场景、渲染器、权重和原图。
- [协议](protocol.json)、[开工资产索引](inventory.csv)、[父模型](plan/parents.json)、[训练清单](plan/train_plan.csv)、[场景](plan/scenes.json)、[预定顺序](plan/rollout_plan.csv) 逐一按 [冻结摘要](plan/frozen.json) 检查。冻结摘要 SHA-256 为 `9d86539ab4875edc15636d6ff182fa0a87a4f2b5c3f4b66458f17a4a1b1f641e`。本页和清单以外的发布文件也由 `RELEASE.sha256` 覆盖，独立审计输出维持原 `SHA256SUMS`。

## 从原生证据复算

私有归档根为 `runs/table3_20261230_020507` 和 `runs/adaptive_20261229_013742`。以下命令只读现有轨迹、终局、训练与媒体记录，另写空目录。需要本地历史提交、项目依赖和归档权限。若在隔离工作树中执行，设 `CASR_RUNS` 为原仓库 runs 的绝对路径。旧模型的训练身份由固定签收与端点哈希核验，未把缺少本地副本标成重新读过权重。

```bash
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD/scripts:$PWD${PYTHONPATH:+:$PYTHONPATH}"
base=${CASR_RUNS:-"$PWD/runs"}
run="$base/table3_20261230_020507"
old="$base/adaptive_20261229_013742"
out=$(mktemp -d)
python -m table3.controller.verify --run "$run" --adaptive "$old" --out "$out/master"
python -m table3.audit --run "$run" --video-cache "$out/decode" --out "$out/proof" --require-complete
python -m table3.controller.verify --out "$out/master" --compare "$out/proof"
python -m table3.audit --evidence "$out/proof/evidence.json" --out "$out/rebuilt" --compare "$out/proof" --require-complete
```

新回合位于本批次的 `rollout/recog07/<mode>_s<seed>/<scene>/`。原生 `results.json`、`goals.json`、`completed.json`、`events.jsonl`、`trajectory.npz`、`plans.npz` 和 `requests.json` 共同确定任务结果与时间轴。视频和评分在 `media/recog07/<mode>_s<seed>/<scene>/`。首批四个键保存本地原图，所有新增键的原图压缩包均保留在 L20 与 H200 两处，批次内相对路径为 `evidence/recog07/<mode>_s<seed>/<scene>.tar.zst`，逐场哈希见主控逐场表。旧 V 和 NF 的路径按同一相对键定位到父批次。

## 版本和执行契约

- 基准为 `c9a37c55810116ac5284dec0be8b436d319578cc`。工作树 A 核对在库材料，B 验证非退化计算通路，C 负责原生执行与录像，D 负责独立复算。主控签发任务并整合公共代码。开工时的资产证据单独保留在 [prior](prior/)。
- H200 训练和模型服务使用 `1e4f1a84c12e04875e6d7d76fc7e97927d0b3d18`，源包清单摘要 `ebe171699e224270dc1476c666b6d2d2c6536c247575354c3e3018f087cdb3a6`。独立签发器 [fit.py](../../../scripts/table3/controller/fit.py) 的内容 SHA-256 为 `395b708b895088915ba2103035330bf2db4ddce85ca3186f88b6ce15ed485b06`。训练时间为北京时间 02:27–02:37，峰值七份独立单卡训练。模型端点和校准摘要见 [模型表](models.csv)。
- L20 使用 `11467fbae20765dc0e06278d34d798b27293172a` 的单个 Isaac Sim 5.1 实例。设备租约互斥。远端任务通过 [派发登记](plan/dispatch.json) 绑定 12 份端点，摘要为 `bfbec425c99a06cc8e0864f82cbe54395dfcc42608c87fa9fbdab9e5893f130b`。首四场计入总数，按 [首批签收](plan/pilot.json) 放行其余键。记录判定独立于成功与否。
- 实际训练由固定签发器在租约中调用 `python -u scripts/adaptive_train.py --run "$run" --task recog07 --mode "$mode" --seed "$seed"`。每种子验收命令为 `python -u -m scripts.table3.gates "$run" --accept "$seed"`。部署检查使用 `python -u scripts/adaptive_infer.py --run "$run" --task recog07 --check V_CUR NF_CUR NF_SHARED NF_POST --seed "$seed"`。实际运行参数保存在私有控制目录的命令与日志中。这些是运行记录，复算无需重新派发。
- 80 条训练示范和 10 条验证示范分别产生 20,933、2,318 个窗口。动作是当前时刻起的 16 条绝对指令，当前本体 9 维。批量 128，8,000 次优化更新。命名初始化逐张量与父模式对齐。每个种子的样本、初始噪声、流时间随机流分别偏移 1,000、2,000、3,000。AdamW 学习率 0.0002，衰减 0.01，预热 250 步，余弦下限 0.05，梯度裁剪 1。训练为 BF16，原生验证采用 FP32。每次决策 10 个中点积分步，发前四条。20 Hz 控制、100 Hz 物理、最多 552 条指令，噪声按任务、场景、控制步与 draw 0 定位。
- 正确提起要求横纹瓶盖的根位置相对初态升高至少 15 mm、距 TCP 不超过 60 mm、夹指对该物体有载荷，三个条件同时连续保持三次观测。起点记录第一帧。官方成功来自原生任务监视器逐步结果。提起后超时计提起、计任务失败。严格配对要求 reset 及 initial 的九维关节、三物体与碗的位置和姿态完全匹配，四元数允许整体反号。首帧哈希另核对。保留所有有效终局。
- 以场景为单位，使用 NumPy `default_rng(20261230)` 同时抽取 20 个场景，共 10,000 组。每次保留相应场景中的三个训练种子和全部对照，先在同键内计算差值或交互，再计算抽中键的平均百分点差。报告 2.5% 和 97.5% 分位数。抽样索引的小端 int64 摘要为 `0584efab83399ba8e2a1ea1bb31007ddf8cba9a1f43c4b96a553adca16be2031`。

## 核验双副本原始帧

[归档复读表](archive_readback.csv) 逐场列出两个存储位置共用的相对路径、字节数、成员数量、帧数、终局哈希和整包 SHA-256。表中时间是本批次两份归档都复读通过的时间。先验证发布清单，再在每个有权限的存储端各做一次下面的检查。`RUN_ROOT` 设为该存储上本批次私有目录，`INDEX` 指向已核验表格的绝对路径。检查不解包也不写入实验文件。完整成员校验已由接收端在迁移原图前执行。

```bash
ionice -c3 nice -n 19 python - "$RUN_ROOT" "$INDEX" <<'PY'
import csv, hashlib, sys
from pathlib import Path

root = Path(sys.argv[1]).resolve(strict=True)
with Path(sys.argv[2]).open(newline="") as stream:
    rows = list(csv.DictReader(stream))
assert len(rows) == 240
assert len({(r["mode"], r["seed"], r["scene"]) for r in rows}) == len(rows)
for order, row in enumerate(rows):
    assert int(row["order"]) == order
    path = (root / row["archive"]).resolve(strict=True)
    assert path.is_relative_to(root / "evidence" / "recog07")
    assert path.stat().st_size == int(row["bytes"])
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    assert digest.hexdigest() == row["archive_sha256"], path.name
print(len(rows), "archive hashes verified on this store")
PY
```
