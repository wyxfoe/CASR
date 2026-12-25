# 本地复核与运行版本

目标分支为 `research/casr-tacmind-pilot`，批次为 `uni_20261225_083247`。以下前三节只读既有结果，输出使用新目录。原始文件、权重、仿真环境和录像均未存入 Git。单独克隆仓库可以检查方法、汇总表和测试，逐帧复算还需要本机保留的 `runs`。

## 1. 本地环境和身份

在主仓库执行。如果使用独立工作树，请先将 `CASR_EVIDENCE_REPO` 设为含有原始 `runs` 的主仓库绝对路径。CPU 审核使用原有 `lfpilot`、PyAV 依赖、FFmpeg / ffprobe、Noto CJK 字体。主控的 `orchestrator/worktrees` 各树按职责隔离。列出的 SHA 是实际打包版本，后续分析和文档提交不改变已运行版本。

| 阶段 | Git 提交 | 实际归档 SHA-256 |
|---|---|---|
| 历史基准 | `d3a135a5b103ddcc804ee6337d9ec28ce114a312` | 复用原始记录 |
| 三分支公共接口与清单 | `75e20949d7dc9fdecad3d206710c6cf383507f36` | 计划 JSON 为 `73066a29f35c6795e8966f68d7ab7d52002bd3c174fae46f830b4839edecc759` |
| 两项训练 | `eeff3582de02394719c878aa3460431dfb739905` | `9d9c6dec6960466b250e86734fb0d94657df4b4dd3226a0c0d5ecc4ff9ff84bd` |
| 五组闭环 | `8fe2f8d8359d016cd6be61db0428f32fd19ba21c` | `9664c1bf4a8469f296e8fba851475d5f6cb26ecb953f637f7e7d562f6f59fc5f` |

```bash
set -euo pipefail
SRC=$(git rev-parse --show-toplevel)
cd "$SRC"
X=${CASR_EVIDENCE_REPO:-$SRC}
R="$X/runs/uni_20261225_083247"
O="$R/orchestrator"
U="$X/runs/univtac_20261223"
Z=$(mktemp -d "$R/artifacts/report_checks/replicate.XXXXXXXX")
export PATH="/home/sia/miniforge3/envs/lfpilot/bin:$PATH"
export PYTHONPATH="$SRC/scripts:$SRC:$X/runs/fm_boundary_20261225/checks_av/deps"
export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
python scripts/check_forward.py
pytest -q tests/
sha256sum "$O/plan.json"
for rev in eeff3582de02394719c878aa3460431dfb739905 8fe2f8d8359d016cd6be61db0428f32fd19ba21c
do
  git archive --format=tar "$rev" scripts tacloop | sha256sum
  sha256sum --quiet -c "$O/archives/$rev/files.sha256"
done
```

从本轮最终提交复核时，校验归档内的全部文件。若未来更改了训练或评估入口，请使用本轮快照复核。`campaign_shared_index.py` 同样逐文件核查。`orchestrator/resources.json` 记录原始分工，`orchestrator/initial_*.log` 记录机器状态。`orchestrator/jobs/<任务>/01` 保存 `deployment.json`、`started.json`、`returned.json`、`received.json`。每个 `train`、`model` 或 `sim` 子目录的 `meta/` 留有进程命令、主机、PID、UUID、退出码和时间。机器间实时通信开销包含在仿真端等待，不能把两端时间相加当作经过时间。

## 2. 逐样本核对与汇总

`b/unidev01` 是原始缓存、数据和策略的只读引用。训练核对包括原始 HDF5、515 个训练窗口、65 个验证窗口、选列前后统计量、模型状态、进度日志、终步验证和权重 SHA。`campaign_shared_checkpoint.py` 默认只核对训练授权记录。发布开关不用于复算。

```bash
for k in s2 s3
do
  case "$k" in s2) schema=S2 ;; s3) schema=S3 ;; esac
  p="$R/b/$k"
  m="$O/jobs/train_b_$k/01/train/meta"
  python scripts/uni_state_verify.py --root "$R/b/unidev01" --schema "$schema" \
    --tok "$X/runs/tactile_ae_v3.pt" --folder "$p/train" --log "$m/train.log" \
    --exit-code "$m/exit_code" --revision eeff3582de02394719c878aa3460431dfb739905 > "$Z/check_$k.json"
  cmp "$Z/check_$k.json" "$O/verify_$k.json"
  python scripts/campaign_shared_checkpoint.py --root "$R" --schema "$schema"
done
python scripts/campaign_shared_results.py --root "$R" --original "$U" --out "$Z/verified"
python scripts/campaign_shared_ledger.py --root "$R" --verified "$Z/verified" --out "$Z/ledger"
for name in episodes methods jobs
do
  cmp "$R/artifacts/verified/$name.csv" "$Z/verified/$name.csv"
done
cmp "$R/artifacts/receipts/complete/ledger.csv" "$Z/ledger/ledger.csv"
python scripts/campaign_shared_census.py --x "$X" --inventory "$R/c/verified_final" --out "$Z/census"
cmp "$R/artifacts/census/public_tasks.csv" "$Z/census/public_tasks.csv"
python scripts/campaign_shared_index.py --root "$R" --vision "$R/b/movie" --out "$Z/data"
for file in "$Z/data/"*.csv
do
  cmp "$file" "docs/results/uni_20261225_083247/data/$(basename "$file")"
done
```

原版与 S1 四臂逐回合核对见 [A](a/README.md)。[B](b/README.md) 单独复核两次原版 Vision、S1、S2、S3。[C](c/README.md) 追溯六任务的原始计分、完整轨迹、独立补录与预设归档。`campaign_shared_census.py` 重新读取每个常规及预设来源，用场景、控制步数、任务和原生计分核对不同来源。取值为空表示该策略未测。

## 3. 重建四视角录像和对齐图

视频来自仿真记录，渲染不使用环境或模型。单条视频从预抓持结束的状态 0 到终态 T，共 T+1 帧。首末状态跨度为 T/60 秒，文件时长为 (T+1)/60 秒。画面来自保存的 JPEG。精确输入核对使用无损记录。合成图像只用于复盘。

```bash
for job in a_parallel a_query a_hybrid b_s2 b_s3
do
  sub=$(printf '%s' "$job" | tr '_' '/')
  m="$O/jobs/$job/01/model/meta"
  python scripts/uni_eval_verify.py --original "$U" --root "$R/$sub" \
    --worker-exit "$m/exit_code" --worker-log "$m/model.log" --out "$Z/$job"
  cmp "$R/$sub/verified/decisions.csv" "$Z/$job/decisions.csv"
done
python scripts/campaign_shared_references.py --original "$U" --out "$Z/references"
python scripts/campaign_shared_media.py --root "$R" --original "$U" \
  --episodes "$R/artifacts/verified/episodes.csv" --out "$Z/overview"
python scripts/campaign_shared_figures.py --root "$R" --original "$U" \
  --episodes "$R/artifacts/verified/episodes.csv" --out "$Z/figures"
```

## 4. 已执行的任务与恢复规则

本节记录本轮实际调用方式，**不要对现有批次再次运行**。共两次训练与五项双端作业，每组 5 个有序场景。所有远端依赖来自已验证环境。H200 仅使用 `/data/wyx/casr_20261221`，L20 使用 `/home/ubuntu/casr_20261222`，连接走已授权 SSH 控制套接字。`CASR_H200_HOST`、`CASR_H200_SOCKET`、`CASR_L20_HOST`、`CASR_L20_SOCKET` 由本地会话提供。仓库不存登录材料。

1. 公共提交生成 2 个训练键和 25 个评估键。`scripts/campaign_launch.py` 的 `stage` 从干净提交的 `git archive` 发布，逐文件校验后原子落盘。实际部署只含 `scripts`、`tacloop`。`start` 在本机加锁，`campaign_launch_peer.sh` 在远端按主机和物理 GPU UUID 加锁，L20 另加仿真单实例锁。`campaign_launch_exec.py` 保存进程信息。
2. 训练按 `python scripts/campaign_launch.py OP --root R --job b_s2 --train --hgpu GPU_UUID --attempt 01 --candidate 01` 的形式依次执行 `stage`、`start`、`fetch`。`b_s3` 同理，两个训练可并行，公共 stage 串行。未调用默认四臂 launcher。每项验收后，`train_verified.json` 记录最后一步权重及其来源。`campaign_shared_checkpoint.py` 是对本轮实际核对和落盘过程的只读再现，新增的 `--publish` 只允许创建尚不存在的凭据文件。
3. 评估以 `python scripts/campaign_launch.py OP --root R --job JOB --hgpu GPU_UUID --lgpu GPU_UUID --attempt 01 --candidate 01 --accept-nvidia-eula` 运行。仅使用此前获准的仿真许可，顺序固定为 `a_parallel → a_query → a_hybrid → b_s2 → b_s3`，一组双端退出后才启动下一组。真正的 Python 命令逐项记录在 `meta/command.txt`，不使用目录名猜测运行版本。
4. 丢失控制台时先检查物理 GPU、PID、双端 `meta/exit_code` 和已封存结果。`fetch` 采用 rsync 部分传输、校验和与逐文件 SHA-256，已成功取回的文件以硬链接发布。不要手动清空 `started.json` 或重启整组。完整失败回合一律保留。`missing` 按任务、模式、条件、训练种子和场景联合去重。只在明确基础设施中断并核定缺失键后才可恢复，本轮未触发。

## 5. 离线视频目录

在第 1 节初始化的环境里执行以下命令。脚本逐个核查来源摘要和视频哈希，再构建只含 64 份回放、视频目录和校验表的便携压缩包。网页直接读取本地文件，无需连接仿真机。

```bash
python scripts/campaign_shared_gallery.py --root "$R" --out "$Z/UniVTAC_gallery"
(cd "$Z/UniVTAC_gallery" && sha256sum --quiet -c SHA256SUMS)
```

复核中最初在单独工作树直接寻找被忽略的 `runs`，以及把复算拆成两个临时目录时缺少前一节的表。第 1 节现可通过 `CASR_EVIDENCE_REPO` 指向证据仓库，第 3 节直接读取已核对的交付表。两次路径错误均发生在本地复核，未接触在线执行。修正后两份训练核验、五组逐回合表、55 份单路视频、七路正常与慢放视频和两张汇总图均已在独立目录重建比对。
