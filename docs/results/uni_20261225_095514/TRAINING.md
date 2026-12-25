# S3 训练与终步验证

UniVTAC clean51 / grasp_classify，seed 0。历史 Vision、Parallel、CASR Query 共用 65 个验证窗和每窗 4 个固定高斯起点。两份新权重的身份、训练日志、实际触觉通路和验证导出均通过独立核验。

**相较 Vision，两种触觉策略的末 500 步训练损失更低，验证误差更高。** Query 的整块七关节 RMSE 比 Parallel 低 0.720 mrad，首指 RMSE 高 7.246 µm。Vision 的这两项误差均最低。只有 2 条验证轨迹、1 个训练种子，无法据此判断真实闭环的选向或任务成功，也未按误差挑选中间权重。

| 模式 | 训练秒 | 末 500 步损失 | 关节首步 | 关节前 8 步 | 关节整块 | 首指首步 | 首指前 8 步 | 首指整块 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Vision（历史） | 104.89 | 0.006033 | 7.527 | 8.460 | 9.468 | 12.582 | 12.466 | 12.442 |
| Parallel | 117.15 | 0.005885 | 8.777 | 9.627 | 10.570 | 18.190 | 19.759 | 20.797 |
| CASR Query | 118.39 | 0.005889 | 7.566 | 8.618 | 9.850 | 25.272 | 26.883 | 28.043 |

[训练与验证明细](training.csv)中关节单位为 mrad，首指为 µm。按窗口、起点、所选步和相应通道平均平方误差，再开根号。前 8 步合并第 1–8 步，整块合并 16 步。首指按单侧位置乘 0.04 m 还原。训练秒从构造模型起算，含终步导出，缓存检查、传输和额外路由复核另计。

![三组每 500 步的训练损失与同期差值](training_curves.png)

[每 500 步的记录](training_progress.csv)来自各自的 `progress.jsonl`，与原始 stdout 逐行比对。右图为每种触觉策略的同期损失除以 Vision 同期损失后减 1。左图的三条曲线大部分重合。两组新训练只使用第 8,000 步参数。

![终步逐预测步的七关节和首指验证误差](validation_curves.png)

[逐预测步误差](validation_by_step.csv)分别计算 16 个未来时刻的 RMSE。浅蓝色为每个动作块计划执行的第 1–8 步。在 16 个预测步中，Query 有 16 步关节误差低于 Parallel，16 步首指误差高于 Parallel。监督目标是示范的未来实测关节与首指位置，未在此计算物理跟踪误差。

## 输入、训练与核验

- 按既有划分从 18 个原始 HDF5 文件独立还原 580 个当前状态及其未来 16 步标签，并核对 19 份特征缓存。训练集含 16 条示范和 515 个窗口，其中 plain 11 条 353 窗、rough 5 条 162 窗。按原始窗口采样，未作类别重平衡。
- 输入在标准化前选原始列 0–7，保留七关节及当前首指单侧位置。首指只除以 0.04 m 一次。训练集拟合的 `cm/cs/ym/ys` 与历史 Vision 逐元素一致，三组验证导出的标准化输入和起点噪声一致。
- 两项训练分别重置 seed 0，调用原 `build_readout(mode, 8, device)`。两组的 102 个初始参数张量分别逐一匹配历史清单，模型各含 23,137,289 个参数。沿用冻结编码器、四层 FM-DiT 和第一层后的读出。未用 Vision 终步权重初始化。
- batch 128，BF16 自动混合精度，fused AdamW，峰值学习率 0.0002，预热 250 步、余弦衰减至峰值的 5%，权重衰减 0.01，梯度范数上限 1。窗口、训练噪声、流时间使用生成器 1000、2000、3000。三组 1,024,000 个采样索引的顺序摘要均为 `9bea9bed4bcd1526bf3c736377a5d40ebf546b751edf6ca5285201d0ec781acf`。
- [独立 CPU 回放](validation_replay.csv)使用验证轨迹 83 的 t=0、8、16 和第 0 份噪声，核对原始观测、首指单位、标签、标准化、10 个中点区间、20 次速度调用、完整输出及前 8 步动作映射。记录实际查询调制与直连残差。Vision 两路均关，Parallel 仅直连，Query 仅调制查询。九个验证块均通过原容差 `rtol=.01, atol=.005`，与训练批量导出相比最大偏差为 0.1463 mrad 和 0.2402 µm。这些回放独立于开发初态的 480 个预测块，在线原图重编码与每次请求由闭环侧另验。
- 将 Parallel 和 Query 的实际权重目录交叉交给加载器，分别传入预期权重摘要或交叉目录的真实摘要，4 次均在训练身份校验处拒收。仅做 CPU 软件校验，未执行错配模型。
- [核验明细](training_checks.json)保留样本、统计、噪声、验证误差、进程和文件摘要。训练作业的实际命令与本地、训练端回执见对应批次 `orchestrator/jobs/train_<job_id>/01/`，包含训练进程 `train/meta/train.log`、进程退出和原始传输清单。

## 权重与复算

| 模式 | 作业 | policy.pt SHA-256 |
|---|---|---|
| Vision（历史） | `b_s3` | `51e4f60d40f0317d18b12b5e289c6a5e363b892f255c63e7eec1744d70142ea7` |
| Parallel | `s3_parallel` | `17a5e36e290d78d9c4a15714d11ee276fc91446d02b18841e535f0df97dee3fa` |
| CASR Query | `s3_query` | `e5a90794f1846434aecaac532c4c7c3193f92d477803fefa75a174112a6897e2` |

本轮训练提交 `ad138fb28c6d6324abeab7033d8de4337576a9fe`，历史训练提交 `eeff3582de02394719c878aa3460431dfb739905`。权重分别位于 `runs/uni_20261225_095514/train/<mode>/01/train/` 与 `runs/uni_20261225_083247/b/s3/train/`。缓存清单 SHA-256 为 `9673cbbbafabc269c9bbc09970ce4e2b022d7e5b54ee551c13653206f07c99fc`。

在包含冻结入口和复算脚本的仓库根执行以下 CPU 命令。输出目录须为新路径，示例在训练产物下的临时目录中重建全部结果。

```bash
export CASR_EVIDENCE_REPO=/home/sia/Workspace/IROS2027/tacloop
RUN="$CASR_EVIDENCE_REPO/runs/uni_20261225_095514"
export PATH="/home/sia/miniforge3/envs/lfpilot/bin:$PATH"
export PYTHONPATH="$PWD/scripts:$PWD:$RUN/orchestrator/deps:$CASR_EVIDENCE_REPO/runs/fm_boundary_20261225/checks_av/deps"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TMPDIR="$(mktemp -d "$RUN/train/tmp/replay.XXXXXXXX")"
export MPLCONFIGDIR="$TMPDIR/mpl"
python scripts/s3_train_report.py --run "$RUN" --out "$TMPDIR/analysis"
```

单组核验可用 `python scripts/s3_train_verify.py --run "$RUN" --mode query`，其余模式为 `parallel` 和 `vision`。复算只读已经回传的训练证据和原数据。
