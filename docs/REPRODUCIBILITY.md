# 复现指南

## SIM-13 和 SIM-14 · 触觉表示与多任务

先复现下方 SIM-12，保留双布局原始记录、factorial 特征、已有对照和
`report_03`。公开仿真三项任务的 `data` 与 `cache_v1` 沿用原划分。
每项训练均固定最终步，目录名对应一份实验，不覆盖已有权重。

```bash
PY=/home/sia/miniforge3/envs/lfpilot/bin/python
S=runs/openvitac_20261215
F=runs/fr3_subtasks_20261217
N=vq_multitask_v1
O="$S/$N"
"$PY" scripts/sim_touch_codes.py --root "$S" --name "$N"
"$PY" scripts/train_sim_codes.py --root "$S" --name "$N"
"$PY" scripts/train_sim_specialists.py --root "$S" --name "$N"
"$PY" scripts/report_sim_codes.py --root "$S" --name "$N" --specialists --out "$O/policy_report"
"$PY" scripts/train_codes_crossed.py --root "$S" --name "$N"
"$PY" scripts/recode_crossed.py --root "$S" --name "$N"
"$PY" scripts/report_codes_crossed.py --root "$S" --name "$N" --with-recode --out "$O/crossed_report"
"$PY" scripts/train_sim_paths.py --root "$S" --name "$N"
"$PY" scripts/report_sim_paths.py --root "$S" --name "$N" --out "$O/path_report"
"$PY" scripts/export_casr_studies.py --sim "$S" --fr3 "$F" --out "$O/paper"
```

只有已发布的汇总数据时，可用以下命令重新渲染本批图表和中文报告。
图形使用 Matplotlib 和 NumPy，中文字体使用 Droid Sans Fallback。
简报正文针对本批实验撰写，换数据需同时更新正文。

```bash
python scripts/export_casr_studies.py --data docs/results/casr_studies/data --out runs/casr_replot
```

原始三任务编码器共 12 对。训练后记录 `plan.json` 和 `completed.json` 的输入、源码、
种子、预算与产物摘要。策略用相同的每任务随机流，初始动作是 16×8 标准高斯。
主比较包括 87 个独立拟合，专用编码器共享策略另加 6 个。双布局编码迁移 48 个，
目标域重拟合码心 18 个，另复用 12 个已有模型。SIM-14 加入 6 个公开任务 Hybrid、
6 个双布局 Hybrid 和 3 个双布局 Vision，复用已有 Parallel。切勿将重复核验或不同
推理干预计为额外的训练种子。运行时每个源文件的 SHA-256 比工作区基准提交更精确。

## SIM-12 和 FR3-01

先完成 SIM-10/11，保留原始缓存及所有原始模型。以下命令中的输出名用于空目录。
首次干预重放与原预测偏离，`report_01` 不作证据。第二次循环组的遮蔽钩子与模型位置参数
重复，`report_02` 也不纳入。修正后使用原训练评估路径，保持 1e-6 重放容差。
新训练的 `git` 是基准提交，运行时工作区源码以各自哈希为准。

```bash
PY=/home/sia/miniforge3/envs/lfpilot/bin/python
X=runs/openvitac_20261215/crossed/weight_v1
G="$X/models/components_1217"
"$PY" scripts/train_casr_crossed.py --root "$X" --name components_1217 --study
"$PY" scripts/report_casr_components.py --root "$G" --out "$G/report_03" --probe
F=runs/fr3_subtasks_20261217
"$PY" scripts/fr3_subtasks.py index --out "$F"
"$PY" scripts/fr3_subtasks.py extract --out "$F"
"$PY" scripts/train_fr3_subtasks.py --root "$F" --name dit02 --rev 931c75582c521d01ce11aa6d609219f6622f540b --modes parallel hybrid query state vision touch
"$PY" scripts/report_fr3_subtasks.py --root "$F" --name dit02 --out "$F/dit_report"
```

首次 `dit01` 在开盖训练期间退出 143，目录保留，全部排除。另开 `dit02` 从头训练。
H20 单独复制同一份 `segments.csv`、`index.json` 及 `features` 数组和完整校验清单，
保留同一策略源码、AE 和原始 RoboVerse 依赖。设置对应的 `TACLOOP_JEPA_DIR`。
用 `--name loops01 --modes query loop_fixed loop_refresh` 同机重训三组并在汇总时传入
相同的模式列表。训练前核验冻结特征的完整性，验证噪声由轨迹、决策点和 draw 确定。
训练种子为 0、1、2，采样种子为 0、1、2、3，评估不读取 test。

```bash
"$PY" scripts/train_fr3_subtasks.py --root "$F" --name loops01 --rev 931c75582c521d01ce11aa6d609219f6622f540b --modes query loop_fixed loop_refresh
"$PY" scripts/report_fr3_subtasks.py --root "$F" --name loops01 --modes query loop_fixed loop_refresh --out "$F/loop_report"
```

## 1. 位置

| 内容 | 本地 | 远端 H20 |
|---|---|---|
| 代码 | `~/Workspace/IROS2027/tacloop` | `/Workspace_mount/tacloop/code2`（文件拷贝） |
| 数据缓存 | `../tac-loop/work/d1/cache_all/ep*.npz` | `/Workspace_mount/tacloop/cache_all/ep*.npz` |
| 触觉编码器 | `runs/tactile_ae_v3.pt` | `/Workspace_mount/tacloop/runs/tactile_ae_v3.pt` |
| 策略 checkpoint | `runs/overfit8_query_fixed_20261215/policy.pt` | `code2/runs/mech_{A,B,C,D}/policy.pt` |
| V-JEPA 权重 | `~/Workspace/model/models--facebook--vjepa2-vitl-fpc32-256-diving48` | `/Workspace_mount/tacloop/jepa` |
| 外部数据 | — | `/Workspace_mount/tacloop/bench/` |

## 2. 环境

- 远端 conda 环境 `tacloop`：Python 3.10，torch 2.7.0+cu128，numpy 2.2.6，
  transformers 5.20.2，h5py 3.16.0，pyarrow，pillow。
- GPU：2 × H20（各约 97 GB），16 核，23 GB 内存。
- 本地环境 `/home/sia/miniforge3/envs/lfpilot` 使用 Python 3.10、torch 2.7.0+cu128、
  NumPy 1.26.4、transformers 4.57.6。FIT-01 在 RTX 5090 启用 bfloat16 自动混合精度。

以下环境变量用于 H20。

```bash
export TACLOOP_JEPA_DIR=/Workspace_mount/tacloop/jepa
export PYTHONPATH=/Workspace_mount/tacloop/code2
export HF_ENDPOINT=https://hf-mirror.com     # 直连 huggingface.co 不通
```

## 3. 原始训练配置

```bash
set -euo pipefail
test ! -e runs/reproduce_query_fixed_01
CUDA_VISIBLE_DEVICES=0 python -u scripts/train_policy.py \
  --cache '/Workspace_mount/tacloop/cache_all/ep*.npz' \
  --tok /Workspace_mount/tacloop/runs/tactile_ae_v3.pt \
  --n_loops 4 --fusion query --read_mode fixed \
  --steps 1500 --bs 8 --seed 0 --name reproduce_query_fixed_01
```

输出 `runs/reproduce_query_fixed_01/policy.pt` 与 `manifest.json`（config hash、划分 sha256、
参数量、seed）。重跑应另取新名称。四份原始 manifest 未直接保存采样顺序，须按训练代码重放。

## 4. 原始四臂的诊断

以下命令假设在有本轮脚本的仓库根目录，四个原始权重和各自的 `manifest.json`、
`eval_val.json` 位于 `runs/mech_*/`。确保两个指定 GPU 均可用。主窗口为每条验证轨迹
至少选一个，再不放回补至 128，共 22 条。报告保留原始动作单位和旧版 R² 定义。

```bash
set -euo pipefail
export CACHE='/Workspace_mount/tacloop/cache_all/ep*.npz'
export RUNS="$PWD/runs"
export PY=/home/ubuntu/miniconda3/envs/tacloop/bin/python
export OUT="$RUNS/diag_repro_01"
mkdir "$OUT"

# 可选的单臂确定性与逐维复查
"$PY" scripts/eval_policy.py --ckpt "$RUNS/mech_C/policy.pt" --cache "$CACHE" \
  --split val --windows 128 --seed 0 --check-determinism --json "$OUT/check_C.json"
"$PY" scripts/audit_metrics.py --ckpt "$RUNS/mech_C/policy.pt" --cache "$CACHE" \
  --split val --windows 128 --seed 0 --read-mode fixed \
  --json "$OUT/dim_C.json" --dump "$OUT/dim_C.npz"

# AUD-08。train-limit 只用于复现旧 16 维探针
"$PY" scripts/eval_baselines.py --cache "$CACHE" --split val --windows 128 --seed 0 \
  --train-limit 20000 --train-seed 0 --train-steps 1500 --train-bs 8 --bootstrap 2000 \
  --json "$OUT/baseline.json" --dump "$OUT/baseline.npz"

# AUD-09。已有四份交换报告时跳过，部分完成时按缺项检查日志
swap=("$RUNS"/mech_{A,C}/eval_refresh.json "$RUNS"/mech_{B,D}/eval_fixed.json)
present=0
for file in "${swap[@]}"; do
  if [[ -s "$file" ]]; then present=$((present + 1)); fi
done
if (( present == 0 )); then
  bash scripts/run_read_mode_swap.sh
elif (( present != 4 )); then
  echo "Inspect partial swap results before continuing" >&2
  exit 1
fi

# AUD-12/13。八个单元各自有 128 × 8 个动作块
bash scripts/run_read_mode_swap.sh --sample-both
"$PY" scripts/summarize_sampling.py --root "$OUT" --runs "$RUNS" \
  --json "$OUT/sampling_summary.json"

# AUD-10/11。每次只替换一条流，使用种子 0，核验原生预测摘要
for arm in A C; do
  "$PY" scripts/eval_interventions.py --cache "$CACHE" --split val --windows 128 \
    --ckpt "$RUNS/mech_$arm/policy.pt" --reference "$RUNS/mech_$arm/eval_val.json" \
    --seed 0 --json "$OUT/int_$arm.json" --dump "$OUT/int_$arm.npz"
done
```

本轮 H20 保留 `code2` 旧源码，改动文件在 `code2/runs/diag_20261215/scripts/`。
在 `code2` 设置 `CODE=$PWD`、`PYTHONPATH=$PWD/runs/diag_20261215:$PWD` 后，
将隔离目录内已有脚本的 `scripts/` 前缀替换为 `runs/diag_20261215/scripts/`，
`eval_policy.py` 继续使用原版。H20 的最初执行版一次暂存全部评估输入，本地后续版
按 episode 暂存并按相同窗口种子评估，减少 4,291 窗口的内存峰值。
第一次单种子交换已由原 `code2/scripts/run_read_mode_swap.sh` 生成。新版本遇到已有输出会拒绝重写。
汇总脚本只需 NumPy、四份 manifest、原生和交换 JSON、基线与逐抽样 NPZ/JSON，不需要权重。

**如何读报告**

- `first_draw` 为与原生评估一致的种子 0。`mean_draw` 先对各次单独的平方误差取平均，
  RMSE 再开根号。`ensemble` 先平均同一窗口的 8 个动作块再算误差。
- `components` 在每个窗口和通道内沿 16 槽取误差均值，再计算平方能量。
  `offset_mse + within_mse = total_mse`。形状项可再分为线性时间趋势和非线性余项。
- `mean_prediction_mse + sampling_mse = total_mse`，其中采样项采用 8 次经验总体方差。
  另列 `sampling_var_ddof1`，不混入恒等式。两组分解有交叉，不能把偏移和采样占比直接相加。
- 所有 `vs_*` 为参照减候选的 MSE 差，`contrasts` 按键名左减右。区间在 22 条轨迹上重采样，
  同次抽中的窗口和噪声在两臂完全配对。8 次采样不增加训练种子数。

- 干预 JSON 的 `vs_real.gain_mse` 为原始减干预，实验台账改用干预减原始来表达损害，
  同时反转区间。旧 `read_tv` 是第一次速度场调用的 L1，`all_solver_tv` 才是所有调用的平均 TV。
- `eval_policy.py` 和新采样脚本均以 `window_seed(seed,(episode,t),"sample")` 派生高斯起点。
  未使用 `forward` 的零起点，也未使用含真值的起点。

## 5. 本地历史状态探针与绘图

从 H20 复制 AUD-08 的 `baseline.json`、`baseline.npz` 和采样报告、原生预测数组。
本地已有本轮 `runs/diag_20261215` 的产物，重跑请换到新目录。以下命令以刚复现的
`runs/diag_repro_01` 举例。完整验证只对数值基线运行。

```bash
set -euo pipefail
PY=/home/sia/miniforge3/envs/lfpilot/bin/python
CACHE='/home/sia/Workspace/IROS2027/tac-loop/work/d1/cache_all/ep*.npz'
OUT=runs/diag_repro_01
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
mkdir "$OUT/val_all_numeric"
"$PY" scripts/eval_baselines.py --cache "$CACHE" --split val --windows 10471 --seed 0 \
  --train-steps 1500 --train-bs 8 --train-seed 0 --bootstrap 2000 \
  --json "$OUT/val_all_numeric/baseline.json" --dump "$OUT/val_all_numeric/baseline.npz"
for folder in "$OUT" "$OUT/val_all_numeric"; do
  "$PY" scripts/audit_state_history.py --cache "$CACHE" --root "$folder" \
    --json "$folder/state_history.json" --dump "$folder/state_history.npz"
done
"$PY" scripts/plot_diagnostics.py --root "$OUT" --out "$OUT/casr_diagnostics.png"
"$PY" scripts/plot_diagnostics.py --root "$OUT" --history --out "$OUT/state_history.png"
```

## 6. 固定 8 条轨迹的拟合检查

独立名称，默认训练器仍在线编码。此处仅保留完整冻结批次的特征，每批重新计算可训练投影。
541 批训练加 50 批定期验证，共 591 组缓存。原运行峰值显存 14.53 GiB。
脚本中每 500 步的 val loss 最多 50 批，不能代替最终采样报告。
训练集决策索引按 episode 分批，保留尾批。每轮 4,291 个窗口，共 51,492 次训练曝光。
归一化和 AE 仍基于 174 条训练轨迹，训练内比较的 Ridge 只拟合这 8 条。

```bash
set -euo pipefail
export CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export TACLOOP_JEPA_DIR="$HOME/Workspace/model/models--facebook--vjepa2-vitl-fpc32-256-diving48"
PY=/home/sia/miniforge3/envs/lfpilot/bin/python
CACHE='/home/sia/Workspace/IROS2027/tac-loop/work/d1/cache_all/ep*.npz'
OUT=runs/diag_repro_01
G="$OUT/fit_local"
NAME=overfit8_query_fixed_repro_01
test -s "$OUT/baseline.npz"
test -s runs/mech_C/manifest.json
test ! -e "runs/$NAME"
mkdir "$G"
sha256sum scripts/{train_policy,eval_sampling,train_tactile_vqvae,eval_policy,action_diagnostics,summarize_sampling}.py \
  tacloop/*.py runs/tactile_ae_v3.pt > "$G/source.sha256"
"$PY" -u scripts/train_policy.py --cache "$CACHE" --tok runs/tactile_ae_v3.pt \
  --n_loops 4 --fusion query --read_mode fixed --episodes-train 8 --frozen-batch-cache 600 \
  --steps 6492 --bs 8 --seed 0 --lr 0.0003 --name "$NAME" 2>&1 | tee "$G/fit.log"
CKPT="runs/$NAME/policy.pt"
sha256sum "$CKPT"
"$PY" scripts/eval_sampling.py --ckpt "$CKPT" --cache "$CACHE" --split train-subset \
  --windows 4291 --seed 0 --sample-seeds 0 --out "$G/fit_all"
"$PY" scripts/eval_sampling.py --ckpt "$CKPT" --cache "$CACHE" --split train-subset \
  --windows 128 --seed 0 --out "$G/fit_128"
"$PY" scripts/eval_sampling.py --ckpt "$CKPT" --cache "$CACHE" --split val \
  --windows 128 --seed 0 --out "$G/val_128"
sha256sum -c "$G/source.sha256"
"$PY" scripts/summarize_fit.py --cache "$CACHE" --root "$OUT" --run "runs/$NAME" \
  --json "$G/fit_summary.json"
```

核验 `gate.passed` 即可读取主要判据。它仅使用训练内全部窗口、采样起点 0、
首个预测时距的七个关节。单起点的采样经验方差按构造为零，不用于判断稳定性。
`fit_128` 和 `val_128` 各自用八个起点评估。前者与全量训练预测的重叠部分按键逐位复核。
`config_hash` 包含运行设备、文件路径和 Git 差异，换机或更新代码会改变配置摘要。

本轮本地启动时的 `training.patch` 匹配 manifest 中的 `tracked_diff_sha256`，
源文件清单见 `runs/diag_20261215/fit_local/source.sha256`。运行时的未跟踪诊断源码
另存于 `diagnostic_sources.tar.gz`，后续的本体历史、绘图更新与拟合汇总代码使用当前工作区。

### 6.1 固定权重的积分步数对照（补充计划，已停止）

此项超出本次五项交付，已停止且无评分结果。以下只保留脚本用法。

沿用第 6 节的 `PY`、`G`、`CKPT` 与 `CACHE`。每组先重算 10 步的种子 0 并核验逐位相同，
再用原来的八个起点分别做 20 步积分。模型权重、K、模式和所有窗口保持相同。输出目录必须全新。

```bash
set -euo pipefail
for split in fit_128 val_128; do
  "$PY" scripts/check_solver.py --ckpt "$CKPT" --cache "$CACHE" \
    --reference "$G/$split" --mode fixed --steps 20 --out "$G/solver_$split"
done
```

新 JSON 的 `paired.mse_gain` 为 10 步减 20 步，正值表示加密积分后误差降低。
`paired.paired_prediction_rmse` 直接比较同起点的两次动作预测，度量输出变化。
二者不可相互替代。误差与跨起点方差在 `paired.candidate` 中。

## 7. 自检

```bash
python scripts/check_forward.py     # 7/7：slot 梯度、槽可区分、样本独立、roundtrip、消融语义、fixed≡reuse、全臂
python -m pytest -q tests/          # 指标与数据集适配层
```

本地 `lfpilot` 缺 PyAV 时，以下命令只在测试进程的搜索路径末尾加入现有 Python 3.10 包，
以跑完 TacMind、OpenViTac 的三项可选视频测试。无需变更 conda 环境。

```bash
OMP_NUM_THREADS=2 /home/sia/miniforge3/envs/lfpilot/bin/python -c \
  'import sys, pytest; sys.path.append("/home/sia/miniforge3/envs/RoboTwin/lib/python3.10/site-packages"); import av; sys.exit(pytest.main(["-q", "tests/"]))'
```

## 8. 数据下载（可断点续传）

```bash
export HF_ENDPOINT=https://hf-mirror.com
python - <<'PY'
from huggingface_hub import snapshot_download
snapshot_download("JiaxinShi/TacMind-Bench", repo_type="dataset",
                  allow_patterns=["releases/gsmini/hdf5/dynamic/00/**"],
                  local_dir="/Workspace_mount/tacloop/bench/TacMind-Bench", max_workers=2)
PY
```

HF 会按 5 分钟窗口限流（429）。用低并发 + 退避；不要重复拉元数据。

## 9. 远端操作注意

```bash
# 启动长任务（nohup & 会让 paramiko 读超时）
setsid nohup bash run_x.sh > /tmp/x.log 2>&1 < /dev/null & disown

# 只查看匹配任务，避免误停其他工作
ps -eo pid,comm,args | awk '$2 ~ /^python/ && /train_policy/ {print $1, $0}'

# 进度
grep -h 'val loss' runs/mech_*/train.log | tail
nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv
```

## 10. 已知环境问题

- H20 上 `code2` 不是 git 检出，没有版本标记；改代码后需手动同步并记录 md5。
- 首次跑策略训练前需安装 `transformers`、`h5py`、`pyarrow`（已装）。
- `TACLOOP_JEPA_DIR` 未设置时会去找本地路径并失败。
- 已核验两端各 218 个 NPZ。H20 图像成员为 ZIP_STORED，本地为 ZIP_DEFLATED。
  两端读取 ZIP 成员都不能假定 `np.load(..., mmap_mode="r")` 提供随机访问的内存映射。
  线性探针只应取所需的数值成员。

凭据不写入仓库。远程访问凭据由项目负责人单独管理。

## 11. OpenViTac 离线短任务

在本地 `tacloop` 根目录运行。已完成的结果位于 `runs/openvitac_20261215`。
本次使用现有 lfpilot 的 torch 2.7.0、pyarrow、OpenCV、NumPy、matplotlib 和 transformers。
原版 FlowTransformer 来自相邻 `../tac-loop/latent-A2A` 的 `8f894a9`，依赖
`roboverse_learn/il/utils/models/{flow_net,layers}.py` 和
`roboverse_learn/il/policies/dp/models/diffusion/positional_embedding.py`。
OpenViTac 适配器直接导入这三个文件，哈希见各次 manifest。

**只核验已保存的结果**　以下命令不重新训练。每次选用新汇总路径。
同一 lfpilot 环境、默认 BLAS 线程数下原 15 份与新增并联组的两份汇总逐项一致。更改线程数可能使
bootstrap 的最后几位不同。本机单线程复算有 4 个数值不同，最大绝对差 2.72 × 10⁻²⁰
以内。换环境时按数值容差核验，字节比较只用于相同环境。

```bash
set -euo pipefail
PY=/home/sia/miniforge3/envs/lfpilot/bin/python
S=runs/openvitac_20261215
D=$(mktemp -d "$S/check.XXXXXXXX")
"$PY" scripts/summarize_openvitac.py --root "$S" --drawer-extra vision query loop --out "$D/paired_validation.json"
cmp "$D/paired_validation.json" "$S/paired_validation.json"
"$PY" scripts/summarize_openvitac.py --root "$S" --tasks pull_drawer \
    --modes vision parallel query --out "$D/sim06_routing.json"
cmp "$D/sim06_routing.json" "$S/sim06_routing.json"
"$PY" scripts/plot_openvitac.py --root "$S" --out "$D"
```

**复跑离线训练**　以下是同一台机器上的顺序命令。实际执行时 Pull Drawer 在 5090，
Hardness、Weight 分别在 H20 的 GPU 0、1 上并行，分拣结果已取回本地。H20 仅需相同
Parquet、元数据、划分脚本、骨干和缓存后的 V/VT 特征。H20 本轮文件拷贝的项目根在
`code2/runs/openvitac_20261215`，原版骨干文件相对该目录存放。传入 `--rev ab3a810`
记录本地基线版本。以源码 SHA-256 校验工作区改动。SIM-01/02 最初的训练入口另存于
`runs/openvitac_20261215/train_openvitac_v1.py`，SIM-05 扩展了同一脚本的可选读出参数。

```bash
set -euo pipefail
PY=/home/sia/miniforge3/envs/lfpilot/bin/python
S=$(mktemp -d runs/ovt-repro.XXXXXXXX)
"$PY" scripts/fetch_openvitac.py --root "$S/data"
"$PY" scripts/openvitac_features.py --data "$S/data" --out "$S/cache_v1"
for pair in pd=pull_drawer hc=hardness_classify wc=weight_classify; do
    id=${pair%%=*}
    task=${pair#*=}
    train=("$PY" scripts/train_openvitac.py --data "$S/data" --task "$task")
    "${train[@]}" --stage fit8 --steps 4000 --out "$S/${id}_fit8_abs"
    "${train[@]}" --stage full --steps 10000 --out "$S/${id}_full_abs"
    for mode in v vt; do
        "${train[@]}" --stage full --steps 10000 --features "$S/cache_v1/$task/$mode.npz" \
            --out "$S/${id}_full_$mode"
    done
done
for mode in vision query loop parallel; do
    "$PY" scripts/train_openvitac.py --data "$S/data" --task pull_drawer --stage full \
        --steps 10000 --readout "$mode" --cache "$S/cache_v1/pull_drawer" --out "$S/pd_full_$mode"
done
"$PY" scripts/replay_openvitac.py --root "$S" --out "$S/rollout48"
"$PY" scripts/summarize_openvitac.py --root "$S" --drawer-extra vision query loop --out "$S/paired_validation.json"
"$PY" scripts/summarize_openvitac.py --root "$S" --tasks pull_drawer \
    --modes vision parallel query --out "$S/sim06_routing.json"
"$PY" scripts/plot_openvitac.py --root "$S" --out "$S/figures"
```

训练入口拒绝复用运行目录。缓存先完成双视角及两指的特征提取，再分别按训练集做
PCA。每份终步 `val.npz` 含观测索引、当前状态和历史差、真实轨迹及四次预测。
`progress.jsonl` 中的监控值只覆盖抽样窗口，正式结果读取 `eval_val.json`。
连续回放只加载本体版，避免把原录制画面当作对预测动作的反馈。

SIM-06 仅新增了 `--readout parallel` 训练。汇总脚本校验同骨干各组的配置、缓存描述、
轨迹、种子及源码。对历史入口仅允许从当前脚本还原两处可选模式列表后哈希完全匹配。
后续 SIM-07 沿用此协议，正式比较保留直接触觉通路。

**单次物理计时记录**　官方源码版本 `1bf4d29a91eb52406919f4f6cd1e54e4e379e441`，
独立 Python 3.12 环境由 `uv sync --frozen --no-dev` 创建。一次已授权的本地评估使用
`scripts/run_openvitac_eval.sh`，任务 `pull_drawer`，本体版 `pd_full_abs`，seed 0，
每次执行 8 个目标，每个目标两拍。官方 `summary.json` 的时间含 reset，首次安装扩展
和启动时间另算。保留的评估目录是
`closed_loop/pd_abs_01/pull_drawer_eval_20261216_000937`。脚本不默认同意许可，
未将本轮许可授权写入系统配置。完整物理评估暂缓。

## SIM-07 至 SIM-10

沿用上方的 `PY`、`S` 与缓存。以下仅用于新目录，先完成 SIM-06。已完成的本地结果根
为 `runs/openvitac_20261215`。原运行 Hardness 并联种子 0 的中断目录仍在，
汇总入口识别唯一带 `completed.json` 的同配置 `_s0` 复跑。不同设备训练的校验依据
包括实际代码哈希、预测数组与数据划分。干预在同一设备重放所有模型。

```bash
for pair in pd=pull_drawer hc=hardness_classify wc=weight_classify; do
    id=${pair%%=*}
    task=${pair#*=}
    for seed in 0 1 2; do
        suffix="_s${seed}"
        if [[ "$seed" == 0 ]]; then suffix=""; fi
        for mode in parallel hybrid; do
            if [[ "$id/$mode/$seed" == pd/parallel/0 ]]; then continue; fi
            "$PY" scripts/train_openvitac.py --data "$S/data" --task "$task" --stage full \
                --steps 10000 --readout "$mode" --seed "$seed" --cache "$S/cache_v1/$task" \
                --out "$S/${id}_full_${mode}${suffix}"
        done
    done
done
"$PY" scripts/eval_openvitac_retrieval.py --root "$S" --out "$S/sim08"
"$PY" scripts/report_openvitac_retrieval.py --root "$S" --out "$S/retrieval_report"
```

物理试验还需相同版本的 `$S/OpenViTac` 和其独立环境。以下命令保留默认许可提示。
本轮仅在用户同意的仿真调用中追加 `--accept-nvidia-eula`。SIM-09 若在 Kit 退出时未能
写入汇总，最后一条校验命令加 `--recover` 可据完整的 8 条记录补写缺失文件。
采集按几何先训练后验证，指定的 27 组不含测试集。重复执行时仅跳过校验值吻合的已有示范。

```bash
bash scripts/run_casr_transfer.sh "$S" wc_transfer_01
"$PY" scripts/verify_casr_transfer.py "$S/closed_loop/wc_transfer_01"
bash scripts/run_casr_crossed.sh "$S" weight_v1 27
```

连续重置会增加显存占用。本次前 29 条遇到一次触觉等待超时，恢复后保留 56 条时
渲染器报告无效几何，停止该进程，改为累计 18、22、27 组分批续采。新环境建议从
4、8、12、16、20、24、27 逐次调用，传入相同目录名与递增组数，保持每次新采集不超过
四组。每段进程写独立日志。更换 HEAD 后，程序仍核对原脚本、模拟器版本和记录协议。

在同一个 `S` 下的正式离线运行命令如下。模型名区分普通流匹配 `fm` 和起点配对
`factorial`。每个模型目录均独立保存清单、权重、干预数组与校验值。重复执行会校验
已完成的同配置实验。训练内小试使用单独目录名加 `--pilot`，长试跑另加 `--fit-long`。

```bash
C="$S/crossed/weight_v1"
"$PY" scripts/train_casr_crossed.py --root "$C" --name factorial --objective factorial \
    --sites input --modes query vision parallel hybrid
"$PY" scripts/train_casr_crossed.py --root "$C" --name factorial --objective factorial --sites block1
"$PY" scripts/train_casr_crossed.py --root "$C" --name fm --objective fm
"$PY" scripts/report_casr_crossed.py --base "$C/models/factorial" --objective factorial --controls
"$PY" scripts/report_casr_crossed.py --base "$C/models/fm" --objective fm
"$PY" scripts/probe_casr_crossed.py --base "$C/models/factorial"
```

模型名下的 `summary.json` 使用全部种子、四次采样和三组验证几何。
`localization/summary.json` 报告保持初始动作不变的注意力、视频键值替换与目标盘遮蔽。
每个机位和时间槽遮蔽一个格。独立的几何数很少，区间只作描述。

出版材料从终步权重、原始验证预测和键值干预结果生成。以下导出命令校验完整性及
两种训练方法的特征一致性。若只需要导出，可省略上述两个独立报告命令，
保留干预命令。换用不存在的输出路径以保护已发布的结果。

```bash
"$PY" scripts/export_casr_results.py --base "$C/models" --out "$S/paper_crossed"
```

发布文件位于 [results/casr_crossed](results/casr_crossed)。图中百分比取整数显示，
CSV 保留每种训练法、位置、通路与干预的全精度数值。权重和原始示范保留在本地。
