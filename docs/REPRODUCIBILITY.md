# 复现指南

## 1. 位置

| 内容 | 本地 | 远端 H20 |
|---|---|---|
| 代码 | `~/Workspace/IROS2027/tacloop` | `/Workspace_mount/tacloop/code2`（文件拷贝） |
| 数据缓存 | 无（数据在远端） | `/Workspace_mount/tacloop/cache_all/ep*.npz` |
| 触觉编码器 | — | `/Workspace_mount/tacloop/runs/tactile_ae_v3.pt` |
| 策略 checkpoint | — | `code2/runs/mech_{A,B,C,D}/policy.pt` |
| V-JEPA 权重 | `~/Workspace/model/models--facebook--vjepa2-vitl-fpc32-256-diving48` | `/Workspace_mount/tacloop/jepa` |
| 外部数据 | — | `/Workspace_mount/tacloop/bench/` |

## 2. 环境

- 远端 conda 环境 `tacloop`：Python 3.10，torch 2.7.0+cu128，numpy 2.2.6，
  transformers 5.20.2，h5py 3.16.0，pyarrow，pillow。
- GPU：2 × H20（各约 97 GB），16 核，23 GB 内存。
- 本地分析环境：`/home/sia/miniforge3/envs/lfpilot`（pytest、paramiko）。

环境变量：

```bash
export TACLOOP_JEPA_DIR=/Workspace_mount/tacloop/jepa
export PYTHONPATH=/Workspace_mount/tacloop/code2
export HF_ENDPOINT=https://hf-mirror.com     # 直连 huggingface.co 不通
```

## 3. 训练

```bash
CUDA_VISIBLE_DEVICES=0 python -u scripts/train_policy.py \
  --cache '/Workspace_mount/tacloop/cache_all/ep*.npz' \
  --tok /Workspace_mount/tacloop/runs/tactile_ae_v3.pt \
  --n_loops 4 --fusion query --read_mode fixed \
  --steps 1500 --bs 8 --seed 0 --name mech_C
```

输出 `runs/mech_C/policy.pt` 与 `manifest.json`（config hash、划分 sha256、
参数量、seed、采样计划）。同名不同配置会被拒绝。

## 4. 评估

```bash
# 确定性评估（128 窗口，覆盖全部 22 条 val 轨迹）
python scripts/eval_policy.py --ckpt runs/mech_C/policy.pt \
  --cache '<glob>' --split val --windows 128 --json eval_val.json

# 逐维导出
python scripts/audit_metrics.py --ckpt runs/mech_C/policy.pt --cache '<glob>' \
  --windows 32 --read-mode fixed --json metrics_dim.json --dump preds.npz

# 基线
python scripts/eval_baselines.py --cache '<glob>' --split val --windows 128 --train-limit 20000

# 推理期读模式交换
bash scripts/run_read_mode_swap.sh

# 反事实干预
python scripts/eval_interventions.py --ckpt runs/mech_C/policy.pt --cache '<glob>' --windows 32
```

## 5. 自检

```bash
python scripts/check_forward.py     # 7/7：slot 梯度、槽可区分、样本独立、roundtrip、消融语义、fixed≡reuse、全臂
python -m pytest -q tests/          # 指标与数据集适配层
```

## 6. 数据下载（可断点续传）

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

## 7. 远端操作注意

```bash
# 启动长任务（nohup & 会让 paramiko 读超时）
setsid nohup bash run_x.sh > /tmp/x.log 2>&1 < /dev/null & disown

# 结束任务（不要用 pkill -f，会杀掉自己的 shell）
ps -eo pid,comm,args | awk '$2 ~ /^python/ && /train_policy/ {print $1}' | xargs -r kill

# 进度
grep -h 'val loss' runs/mech_*/train.log | tail
nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv
```

## 8. 已知环境问题

- H20 上 `code2` 不是 git 检出，没有版本标记；改代码后需手动同步并记录 md5。
- 首次跑策略训练前需安装 `transformers`、`h5py`、`pyarrow`（已装）。
- `TACLOOP_JEPA_DIR` 未设置时会去找本地路径并失败。
- 缓存 npz 是**非压缩**的；用 `np.savez_compressed` 会让 memmap 失效并变慢。

凭据不写入仓库。远程访问凭据由项目负责人单独管理。
