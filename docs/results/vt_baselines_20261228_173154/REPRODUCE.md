# 复算与归档指南

本轮编号为 `vt_baselines_20261228_173154`。以下路径中 `X` 表示持有数据的 CASR 仓库，`R` 为私有归档。公开代码和轻量表格不足以重建原始观测。数据、权重、训练日志及视频没有提交到 Git。

## 仅在 CPU 上重算

下列命令只读已有实验，每次在新的临时目录中输出。复算覆盖旧 RGB、S3 和 FR3 三个设备分组。只读取已批准的训练和验证轨迹及归档的开发场景。

```bash
set -euo pipefail
export X=/home/sia/Workspace/IROS2027/tacloop
cd "$X"
export R="$X/runs/vt_baselines_20261228_173154"
export PATH="/home/sia/miniforge3/envs/lfpilot/bin:$PATH"
export CASR_EVIDENCE_REPO="$X" CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$X/scripts:$X:$X/runs/fm_boundary_20261225/checks_av/deps"
Q=$(mktemp -d "$R/analysis/recheck.XXXXXXXX")
for platform in fr3 uni; do
  python scripts/report_vt_baselines_inputs.py --platform "$platform" \
    --runs "$X/runs" --batch "$R" --out "$Q/${platform}_inputs.csv"
done
python scripts/eval_fr3_vt.py "$R"/fr3/models/*/*_s*
python scripts/audit_univtac_vt.py --sim "$R/uni/sim" --out "$Q/sensors" --verify-only
python scripts/index_vt_videos.py --sim "$R/uni/sim" --videos "$R/uni/videos" --out "$Q/index"
for file in video_files.csv uni_evidence.csv uni_packets.csv; do
  cmp "$Q/index/$file" "$X/docs/results/vt_baselines_20261228_173154/$file"
done
python scripts/report_vt_baselines.py --runs "$X/runs" --batch "$R" --out "$Q/paper"
python scripts/verify_vt_delivery.py --batch "$R" --paper "$Q/paper" --out "$Q/release.json"
for file in table{1,2}.{md,csv,tex}; do
  cmp "$Q/paper/$file" "$X/docs/results/vt_baselines_20261228_173154/$file"
done
python scripts/check_forward.py
pytest -q tests/
```

要从原图重新封装视频，可在独立输出目录使用 `python scripts/audit_univtac_vt.py --sim "$R/uni/sim" --out "$Q/videos"`。重算时既不加载 Isaac，也不向推理 worker 发送请求。LaTeX 片段需要 `\usepackage{booktabs}`，用 `\input{table1.tex}`、`\input{table2.tex}` 引入，均为跨栏表。

### 两条计分路径

- `report_vt_baselines.py` 直接核对历史及新增模型的训练与模型清单、原始轨迹与姿态。FR3 从真实示范重建窗口和专家目标。两层配对区间以完整轨迹和训练种子为重采样单位。UniVTAC 独立重建姿态条件、首次到达、控制连续性和跟踪误差。
- `verify_vt_delivery.py` 逐个读取新增 safetensors 内的实际统计缓冲区和参数，核对 Git tar 与进程退出码，独立按全部原始预测的向量内积累计平方误差，用历史 `report_univtac.py` 的坐标变换与成功条件复核原始状态，并按物理索引重新计算两张表。脚本要求正好 26 个训练键、208,000 次更新和 10 个场景占用记录。
- [输入契约和冻结判据](PROTOCOL.md) 给出了两种平台的关节、夹爪、时间步、相机和双指处理。历史源只使用已发布的正常观测结果。

## 私有证据路径

| 数据 | 相对位置 |
|---|---|
| FR3 原始数据 | `$X/../{lt,long}_lerobot_v21` 与 `$X/../tac-loop/work/d1/cache_all` |
| 历史 FR3 | `$X/runs/fr3_subtasks_20261217/models/{dit02,space01,time01}` |
| UniVTAC 原始数据 | `$X/runs/univtac_20261223/data/isaac51/grasp_classify` |
| 历史 RGB | `$X/runs/univtac_20261223/{rgbnative01,output/rgb01}` |
| 历史 S3 | `$X/runs/uni_20261225_083247/b/s3/sim` 和 `$X/runs/uni_20261225_095514/eval/{parallel,query}/01/sim` |
| 训练缓存 | `$R/{fr3,uni}/cache`，各自包含构造清单和原始文件校验记录 |
| 新模型 | `$R/{fr3,uni}/models/<task>/{act,diffusion}_s<seed>/` |
| 每模型原始证据 | `manifest.json`、`config.json`、`preflight.json`、`order.npy`、`losses.npy`、`progress.jsonl`、`model.safetensors`、`trained.json`、`val.npz`、`eval_val.json`、`completed.json` |
| 每场证据 | `$R/uni/sim/<scene>_<arm>_tactile/` 下的 `claimed.json`、`reset.json`、`rgb.zip`、`requests/`、`trajectory.npz`、`controller.npz`、`controller.json`、`result.json` |
| 代码与命令 | `$R/sources/<sha256>.tar`、`$R/logs/*.{cmd,log,pid,rc}` 和 `$R/control` |
| H200 | `/data/wyx/casr_20261221/vt_baselines_20261228_173154`，离线训练、模型端，GPU 按 UUID 锁定 |
| L20 | `/home/ubuntu/casr_20261222/vt_baselines_20261228_173154`，独占 IsaacLab 和渲染进程 |

## 实际执行版本

| 阶段 | Git 修订 | 源码包 SHA-256 |
|---|---|---|
| 首次零更新预检 | `b7cd6bd4d9be6a141c92bf052988f151f288effb` | `68f2d64b07477fb43911de7684eeb63e21436407234bb06084f576d97f2037ce` |
| UniVTAC 训练 | `c8bbe690c7b702c4d67f1e4be7942e2e1dd17fbb` | `cde6589374443d4c9fb68f438ceae5ca76f6c93de23a889e5887fa8ea6fcfab5` |
| FR3 训练 | `5fc4f3a15517d4ed52881a40f1cc865513829cbf` | `4ec91823e01d8f76cae48ef8f5dc8ac07f96c69124a762c0f99ce53c28050cda` |
| UniVTAC 双端部署 | `bcca7c28b4160ccc0cf01420548e0065822dbd4b` | `b204e9a5e508e248cd4643af0155e1bb31250983d5c7e17cf2b22a061263eaf3` |

每份源码包使用 `git archive --format=tar <revision> scripts tacloop`。包内版本可用 `git get-tar-commit-id < archive.tar` 取回。训练及闭环不同阶段共用同一组正式模型定义。远端在独立目录展开，核验 tar 和每个源文件。训练使用既有离线 `pi01/env` 和 `pi01/lerobot-src`，PyTorch 2.7.1+cu126、torchvision 0.22.1+cu126、diffusers 0.33.1。预训练 ResNet-18 SHA-256 为 `f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec`。

## 已执行的采集与训练入口

以下是来源说明，已经使用的目录与场景不可再次占用。CPU 缓存按下列参数生成。

```bash
python scripts/fr3_vt_data.py --root "$X/runs/fr3_subtasks_20261217" \
  --source "$X/.." --archive "$X/../tac-loop/work/d1/cache_all" \
  --out "$R/fr3/cache" --workers 10
python scripts/univtac_vt_data.py --root "$X/runs/univtac_20261223" --out "$R/uni/cache"
```

- [单卡入口](../../../scripts/run_vt_slot.sh) 的参数依次为批次、Git 修订、包哈希、GPU 编号、任务、策略、训练种子与阶段。先执行 `check`，在实际首批上反向检查但不调用优化器，再执行 `train`。训练进程退出前用落盘终步权重验证，DP 固定使用终步 EMA。每个键的实际参数由 `$R/logs/*.cmd` 保存。只读复算不运行这些命令。
- [双端入口](../../../scripts/univtac_vt_peer.sh) 使用 `check` 在验证示范的第 0、1、8 个时刻验证控制端和训练端预测一致性。随后通过 `scripts/casr_stdio.py` 在两条认证 SSH 连接之间转发数字包。H200 的角色为 `model`，L20 为 `sim`。五个场景的两种策略交替先后，目录在首次 reset 前独占创建。全过程无额外试跑。模型端和仿真端分别存留子进程日志、原始命令、返回码与 GPU 标识。
- 首次 DP 零更新自检保留为失败记录。diffusers 的 `add_noise` 把调度器未持久化的 `alphas_cumprod` 移到 CUDA。此时直接使用训练对象推理与恢复对象之间有 0.000290632 的最大绝对差。预检改用与原生 EMA 同时机建立的部署调度器。相同权重与噪声下该差异可由调度器设备状态复现，重载前后误差归零。没有放宽容差，未更换扩散算法或执行额外优化步。

## 完成交付的核验记录

- [批次验收](release.json) 中的 `fits` 对应 26 个模型，含终步权重、初始化和采样顺序哈希、真实训练耗时、参数量及 GPU UUID。校验时分别核对预检和训练的命令及退出码。26 次训练实计 208,000 次优化更新，训练计时合计 9.24 卡时，不含准备与验证。预检不执行更新。正式预检回执位于 `$R/{fr3,uni}/preflight/<task>/<git>/<policy>_s<seed>.json`。
- `$R/manifest.json` 绑定训练清单、传感器记录、预检、报告、测试和资源释放回执。训练目录内的 `order.npy` 是实际抽样次序，`losses.npy` 是各步损失，`progress.jsonl` 是周期日志，`val.npz` 存储验证预测。终步 `model.safetensors` 哈希与 `completed.json` 一致。
- 归档 `$R/analysis/full01` 与 `full02` 的完整重算结果逐字节相同。[计分清单](audit.json)包含全部生成文件和计分脚本的哈希。独立复算还分别保存于 `$R/analysis/review_fr3/all.json` 和 `$R/analysis/review_c/`。后者先核对了 35 场，再在正式归档中增加首指范围统计列，任务评分和表格保持一致。
- `$R/analysis/tables.pdf` 为两张英文表的双栏文章排版预览。`$R/analysis/UniVTAC-videos.zip` 收录所有 35 个视频和逐场索引。视频内的目标距离从米换算到毫米，仅在渲染时显示。以 `$R/uni/videos` 为准，`$R/control/rejected_meter_overlay` 仅保留初版单位标注错误的审计记录。
- [测试记录](tests.json)中列出的修订覆盖本轮最终执行代码，其后仅追加数据清单和文档。退出时检查全部 26 个训练键及 H200、L20 GPU 锁和 Isaac 锁，回执位于 `$R/control/{h200,l20}_release_utc.log`。
