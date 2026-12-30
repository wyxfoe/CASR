# 4.4 和 4.5 的证据与复算

## 公开复算

切换到本报告所在的独立提交，使用 lfpilot 的 CPU 环境。与验证时用相同依赖和字体，可逐字节核对。实际版本为 Python 3.10.22、NumPy 1.26.4、PyTorch 2.7.0、Matplotlib 3.10.9。目标目录须不存在。

```bash
bash scripts/casr_st/controller/reproduce.sh /tmp/casr_st_public_rebuild
```

入口先核对发布文件与原始协议摘要，随后由 [脱敏输入](inputs/) 复算统计和图，再仅用绘图数据重绘图。由独立验收者提取的 [逐场证据](independent/evidence.json) 走独立实现，从模型、终局、阶段、分种子和配对逐项核对。另由主控对照 [初态差值](reset/reset_pairs.csv) 和严格配对数。无需访问服务器或启动模型。公开数据只包含可核查数值和哈希，不含图像、原始视频、设备 UUID 或权重。公开复算可检查统计过程及文件一致性，不能替代对原始传感器流和视频的验收。

## 固定版本

| 用途 | Git 对象或来源 | 身份核验 |
|---|---|---|
| 父实验 | `c9a37c55810116ac5284dec0be8b436d319578cc` | [盘点](inventory.csv)、[引用与新增](reuse_plan.csv) |
| 冻结分析方案 | `afebb1a833b68acdd5fc66e3679f8d2d0c888c27` | [事件选择与配对方向](../../../scripts/casr_st/analysis/analysis_plan.md) |
| Short 库 | `0ccfdcc7ab1c4005d81216581f2063b706dbbffe` | 签名源包按 [打包脚本](../../../scripts/casr_st/controller/package_cache.py) 固定原校准文件，库完成摘要 `0196220ad68d81dcd8db22391ba11c5ec2b9305d7878f93d44ce779e5ca6fe06` |
| 训练与在线推理 | `e19a2725718b39e9a030b7d0feda1262eeee7b20` | 包清单 `ad24c658f73f628c74b8d9dc796c0318f577f4eb6bf4436a6742afc178144f52` |
| 正常观测离线读出 | `d295e675ed4bab4a3c43ee1f2afa2af1319fa85c` | 读取原服务 `5dd196eb02bfe2a350563ba02daa27f597ebdcae` 对应的冻结权重 |
| 补充时钟 | `8f8306a9df04029f052eabfd4e4fac15160ad886` | 以 [原始部署版本映射](../../../scripts/casr_st/controller/timing.py) 指向各自原服务 |
| 渲染和归档 | `b6ac1a82731e8104c6cbb680d14177a536a8f9dc` | 包清单 `5208f5f6d2904a3339ff36688493bc7cc5312cbe8092908dce1a3cf28564d423` |

[训练协议](protocol.json) 的 SHA-256 为 `058d945a416a9bf5d0823e1f844cd930974203639cf1eb51bce006fb5620a2ca`。[冻结清单](plan/frozen.json) 的摘要为 `a58cfd8c901765b1ffb84b430e66c5418b2c799f084e37c6af847bdfb19b43c5`。[部署登记](plan/dispatch.json) 的摘要为 `d539d5830ce216108a2b730d4c90e4b960da76514dc49cacabf9bed88ae92c4b`。签发依据是终点权重、身份和 [前五场记录完整性](plan/pilot.json)。20 个开发场景为 9000–9004、9100–9114。全部三种子及场景在两项比较中按同键对齐。开发结果不作未见域泛化结论。

## 训练与执行口径

- 80 条训练与 10 条验证轨迹，20,933 与 2,318 个窗口。9 维当前本体，8 维绝对专家指令从当步起共 16 步，使用训练统计。批量 128，最终 8,000 次参数更新。AdamW，学习率 0.0002，权重衰减 0.01，250 步预热后余弦下限 0.05，梯度裁剪 1，BF16 训练、FP32 验证。父模式逐名对齐初始化，训练种子加 1,000、2,000、3,000 分别控制窗口、噪声、流时间。
- 当前两相机各自重复四次，经冻结 V-JEPA 2 得到共 32 个当前 token。严格过去的 16 帧，Long 取 `t−31,t−29,…,t−1`，Short 取 `t−16,…,t−1`，历史不足左侧填充本回合首帧，均形成 64 个历史 token。触觉取 `t−31,…,t`。历史可用掩码始终由实际历史长度决定。
- [空间改动](../../../scripts/casr_st/features/__init__.py) 在投影与位置嵌入前，将历史特征按两相机、两个时间槽和每槽 16 格展开，对每组空间格用 FP32 求平均后回填。相机、时间和位置嵌入保留。没有改动当前图像或有效位置数。
- 每次规划固定感知记忆，10 步中点法调用速度场 20 次，执行前四条。物理 100 Hz、控制 20 Hz、上限 552 条。噪声按 `recog/07`、场景、物理控制步及 draw 0 定位。只用原生 TaskSuccessMonitor。正确提起按原规则要求目标根高度升高至少 15 mm、距 TCP 不超过 60 mm、该物体有力载荷，连续三次观测满足。两个指标各自对每个回合最多计一次，超时仍计入分母。
- 对照使用固定 20 场景聚类重采样。随机种子 20261229，重复 10,000 次，同一场景的三个种子和各变体一起抽。交互在同一组匹配键上直接计算。各项另给严格复位子集。零个有效键时无法估计，不能记作提升为零。
- 控制器在已获 UUID 租约的工作区调用 `python -u -m scripts.casr_st.short_bank` 与 `python -u -m scripts.casr_st.controller.fit "$mode" "$seed"`。验收入口为 `python -u -m scripts.casr_st.gates "$run" --accept "$seed"`。部署核验命令为 `python -u scripts/adaptive_infer.py --run "$run" --task recog07 --check V_SPAVG D_SPAVG NF_SPAVG V_SHORT NF_SHORT --seed "$seed"`。实际派发使用 [issue.py](../../../scripts/casr_st/controller/issue.py) 和 [desktop.sh](../../../scripts/casr_st/controller/desktop.sh)。这些是已执行记录，复核时不重新发任务。

## 私有核验

原始资料根为 `runs/st44_45_20261230_022604`，旧 V/D/NF 为 `runs/adaptive_20261229_013742`。Table 3 仅引用 `runs/table3_20261230_020507` 内的 V_CUR、NF_CUR。训练终点在 `train/recog07/<mode>_s<seed>/`，逐回合原生文件在 `rollout/recog07/<mode>_s<seed>/<scene>/`，视频与评分在 `media/recog07/<mode>_s<seed>/<scene>/`。新增轨迹的四路原始帧归档在本批次 H200 和 H20 独立存储的 `evidence/recog07/<mode>_s<seed>/<scene>.tar.zst`。原图包先逐成员校验，再对两份压缩包分别核 SHA-256。首五场另留本地完整原图。其余本地保留原始动作、输入来源、力与位姿、视频和校验索引。详见 [独立视频清单](independent/video_index.csv) 与 [归档清单](independent/archive_index.csv)。

以下为离线核验命令。私有环境需要在 PYTHONPATH 中提供验证过的 PyAV，保留 Git 历史。先导入 Table 3 已确认的逐场清单摘要，不能用活动目录临时生成一个摘要代替。独立重建不读主表，第二次才逐项比较。

```bash
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
export PYTHONPATH="$PWD/scripts:$PWD${PYTHONPATH:+:$PYTHONPATH}"
base=${CASR_RUNS:-"$PWD/runs"}
run="$base/st44_45_20261230_022604"
old="$base/adaptive_20261229_013742"
cur="$base/table3_20261230_020507"
work=$(mktemp -d)
mod=scripts.casr_st.analysis
approved=$(python -c 'import sys,json;print(json.load(open(sys.argv[1]))["per_episode_sha256"])' "$run/control/current_reference.json")
python -B -m "$mod.native" --adaptive-run "$old" --new-run "$run" --current-run "$cur" \
  --current-csv "$cur/M/release/per_episode.csv" --current-sha256 "$approved" --out "$work/native"
python -B -m "$mod.timing" --source "$work/native" --index "$run/timing/all.csv" --out "$work/clock"
python -B -m "$mod" --native "$work/native" --same "$run/M/same01" \
  --attention "$run/M/maps01/inputs" --timing "$work/clock/inputs" --out "$work/result" --complete
python -B -m scripts.casr_st.controller.reset_pairs --new "$run" --adaptive "$old" \
  --current "$cur" --tables "$work/result" --out "$work/reset"
audit=scripts.casr_st.inventory.acceptance
python -B -m "$audit" --run "$run" --fits-only --out "$work/fit"
python -B -m "$audit" --run "$run" --current "$cur" --out "$work/independent" --require-complete
python -B -m "$audit" --evidence "$work/independent/evidence.json" --compare "$work/independent" \
  --tables "$work/result" --out "$work/again" --require-complete
```

已采集的正常请求由 [索引适配器](../../../scripts/casr_st/controller/read_index.py) 对照 `D/schedule01`、`M/verified`、`M/attention_inputs` 建立 `M/index.csv`。NF、V、D 新读出数依次为 272、317、281，另有 6 个既有 NF 请求。870 份传输包的两份原件位于 H20 和 H200 的 `old/packets`，按相对路径排序的哈希清单摘要为 `10544907197ff9034134e898044bd6e233a28a543d6c30e225cf512b37a8f92f`。输入覆盖复核从原始连续画面读取同一组请求，未从 Long 外推缺失偶数帧。完整 CLI 见[分析入口](../../../scripts/casr_st/analysis/README.md)与[独立核验](../../../scripts/casr_st/inventory/acceptance/README.md)。

## Table 3 对账与独占计时

[Current 来源](current_reference.json)为 Table 3 的提交 `1be564b6d3731a90cca03d1879436ecc857aa7a0`。为复核两个独立发布包的交集，将 `TABLE3` 指向该提交的 `docs/results/table3_20261230_020507` 目录。下列命令在空目录生成结果并与[固化摘要](table3_crosscheck.json)逐字节比较。只剔除两个发布包定义不同的来源、状态标签，保留所有共同的实验字段。

```bash
ST=docs/results/st44_45_20261230_022604
tmp=$(mktemp -d)
(cd "$TABLE3" && sha256sum --quiet -c RELEASE.sha256)
python - "$TABLE3" "$ST" "$tmp/joint.json" <<'PY'
from pathlib import Path
import sys, csv, hashlib, json
def index(root,kind):
 out={}
 with (root/(kind+'.csv')).open(newline='') as f:
  for row in csv.DictReader(f):
   if row['mode'] not in ('V','NF','V_CUR','NF_CUR'):continue
   key=(row['mode'],row['seed'])+((row['scene'],) if kind=='per_episode' else ())
   assert key not in out
   out[key]=row
 return out

checks={}
for kind,size in (('models',12),('per_episode',240)):
 left,right=[index(Path(v),kind) for v in sys.argv[1:3]]
 assert len(left)==len(right)==size and left.keys()==right.keys()
 one=next(iter(left))
 cols=sorted(set(left[one]).intersection(right[one]) - {'status','source'})
 assert 'checkpoint_sha256' in cols and 'receipt_sha256' in cols
 if kind=='per_episode': assert {'correct_lift','success','trajectory_sha256','scene','target_lift_i'}<=set(cols)
 bad=[(k,f) for k in sorted(left) for f in cols if left[k][f]!=right[k][f]]
 assert not bad,(kind,len(bad),bad[:5])
 both=[[left[k][f] for f in cols] for k in sorted(left)]
 digest=hashlib.sha256(json.dumps([cols,both],ensure_ascii=True,separators=(',',':')).encode()).hexdigest()
 checks[kind]=dict(columns=cols,matched_keys=len(both),sha256=digest)
 print(kind,len(both),'keys,',len(cols),'fields each',digest)
if len(sys.argv)>3:
 with Path(sys.argv[3]).open('x') as f:
  json.dump(checks,f,sort_keys=True,indent=2);f.write('\n')
PY
cmp "$tmp/joint.json" "$ST/table3_crosscheck.json"
```

V 与 D 采用已核验的同设备独占计时。另四个模式的原始时钟位于本批次 `timing/recog07/<mode>_s0/timing.json`。独占时段与哈希由 `python -B -m scripts.casr_st.controller.clock_index "$run" all.csv --current` 一次性登记。该命令要求目标不存在，公开复算只读已封存的分项与每次测量，不重复计时。核查边界与复用条件见[计时解析器](../../../scripts/casr_st/analysis/timing.py)。

## 核验双副本原始帧

[归档复读表](archive_readback.csv) 逐场列出两个存储位置共用的相对路径、字节数、成员数量、帧数、终局哈希和整包 SHA-256。表中时间是本批次两份归档都复读通过的时间。先验证发布清单，再在每个有权限的存储端各做一次下面的检查。`RUN_ROOT` 设为该存储上本批次私有目录，`INDEX` 指向已核验表格的绝对路径。检查不解包也不写入实验文件。完整成员校验已由接收端在迁移原图前执行。

```bash
ionice -c3 nice -n 19 python - "$RUN_ROOT" "$INDEX" <<'PY'
import csv, hashlib, sys
from pathlib import Path

root = Path(sys.argv[1]).resolve(strict=True)
with Path(sys.argv[2]).open(newline="") as stream:
    rows = list(csv.DictReader(stream))
assert len(rows) == 300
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
