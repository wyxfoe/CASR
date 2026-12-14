# CASR — Contact-conditioned Action-guided Spatiotemporal Retrieval

用物理接触反馈，在**动作生成过程中**重新选择历史视频里的时空证据，用于接触密集的精细操作。

研究问题：*How can physical contact feedback guide the selection of task-relevant
spatiotemporal visual evidence for fine-grained action generation?*

投稿方向：Machine Intelligence Research (MIR)，特刊 *Multimodal Learning, Temporal
Modeling, and Foundation Models for Video Understanding*。

## 1. 一句话现状

四个机制对照（A/C 为主）各训 1500 步。R² 看着有 0.73–0.78，但**两者都比"保持不动"
差 20 倍以上**，所以这批数字只能用来比较臂之间的相对关系，不能当作"策略有效"的证据。
详见 [docs/HANDOFF.md](docs/HANDOFF.md) 与 [docs/AUDIT_FINDINGS.md](docs/AUDIT_FINDINGS.md)。

## 2. 两个假设

- **H1 接触条件动作查询**：触觉调制动作侧查询，改善从视频记忆取到的证据 → 改善动作。
  现状：有小而一致的正向信号（C 比 A 关节 RMSE 低约 12%），**未证实**。
- **H2 逐轮重查询**：用更新后的隐状态重读视频，进一步提升。
  现状：当前预算下**明确为负**（B/D 显著差于 A/C），待推理期交换实验区分是训练期还是推理期造成。

## 3. 架构

```mermaid
flowchart TB
    V["双视角视频 32 帧"] --> J["冻结 V-JEPA 2 ViT-L"]
    J --> P["可训练 Linear + cam/time/space 嵌入"]
    P --> M["视频记忆 512×512"]
    T["双指触觉 32 帧"] --> E["连续 Temporal AE（冻结）"]
    E --> Z["触觉 token 16×512"]
    A["带噪动作"] --> H["in_proj + slot_emb → H"]
    H --> C1["C_h = Attn(H, Z, Z)"]
    Z --> C1
    C1 --> Q["Q = LN(H + C_h)"]
    Q --> C2["C_v = Attn(Q, M, M)"]
    M --> C2
    C2 --> U["H ← H + C_v"]
    U --> B["3 个共享 DiT block（循环 4 轮）"]
    B --> H
    U --> O["速度场 → flow matching"]
    O --> ACT["16 步动作块"]
```

`fusion` 决定触觉走哪条路：`vision`（完全不进）、`parallel`（只作残差）、
`query`（进查询）、`hybrid`（两者）。`read_mode` 决定查询是否每轮更新：
`fixed`（始终用 H0）、`refresh`（用更新后的 H）、`reuse`（只读一次）。
在 eval 且无 dropout 时 `fixed` 与 `reuse` 数值等价（已验证差 0.0）。

模块与文件：`tacloop/video_memory.py`、`tactile_tokenizer.py`、`casr.py`、
`looped_dit.py`、`policy.py`、`normalization.py`、`data.py`、`splits.py`。
详见 [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)。

## 4. 推荐配置

K=4（3 个共享 block，等效 12 层），nfe=10（每次采样 20 次网络调用），
dim=512，heads=8，16 动作槽，连续触觉 AE，冻结 V-JEPA 2，训练期 z-score 归一化
（统计量只来自训练集，随 checkpoint 保存）。

## 5. 数据

真实数据：218 条单任务轨迹（滴管抓取插入），30 Hz，LeRobot v2.1 → npz 缓存，
按 episode 划分 174/22/22。字段与语义见 [docs/DATASETS.md](docs/DATASETS.md)。

外部 Benchmark：TacMind（precision/04、dynamic/00 已下载并核实 schema）、
OpenViTac（`Real_world/Xense/*` 只有 parquet 无视频；`Real_world/GelSight_mini/*`
有视频+动作）。状态见 [docs/DATASETS.md](docs/DATASETS.md)。

## 6. 关键结果（务必连起来读）

| 臂 | fusion/read | Flow MSE | R²@1 | R²@16 | 关节 RMSE@1 | hold RMSE@1 |
|---|---|---|---:|---:|---:|---:|
| A | vision/fixed | 0.521 | 0.735 | 0.711 | 0.121 | 0.0047 |
| B | vision/refresh | 0.855 | 0.361 | 0.377 | — | — |
| C | query/fixed | 0.510 | 0.778 | 0.746 | 0.106 | 0.0047 |
| D | query/refresh | 0.994 | 0.106 | 0.166 | — | — |

128 窗口评估（A/B/C/D），32 窗口逐维导出（A/C）。hold 的误差恰等于要产生的位移。

## 7. 已验证 / 未验证

已验证：单条 forward 路径与 slot_emb 梯度；样本独立性；checkpoint roundtrip；
fixed≡reuse；四臂同划分同 seed 同参数；训练实际覆盖 27 条轨迹 / 11,907 窗口。
未验证：策略能否超过 hold（当前不能）；触觉是否改善预测；H1/H2 的最终判定；
TacMind 上的任何训练结果。

## 8. 最小可执行命令

```bash
conda activate tacloop            # torch 2.7.0+cu128
python scripts/check_forward.py   # 7/7
python -m pytest -q tests/        # 指标与适配层测试

# 训练一个臂
python scripts/train_policy.py --cache '<glob>' --tok runs/tactile_ae_v3.pt \
  --n_loops 4 --fusion query --read_mode fixed --steps 1500 --bs 8 --seed 0 --name mech_C

# 确定性评估
python scripts/eval_policy.py --ckpt runs/mech_C/policy.pt --cache '<glob>' --split val --windows 128

# 逐维导出
python scripts/audit_metrics.py --ckpt runs/mech_C/policy.pt --cache '<glob>' --windows 32 --json dim.json
```

完整环境见 [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md)。

## 9. 当前最重要的三个问题

1. 为什么 R² 0.73 却打不过 hold？是整段位置偏移、轨迹抖动、时间趋势没学到，
   还是采样噪声过大？
2. H2 的负结果来自训练（refresh 难优化）还是推理（查询漂移）？
3. 现有数据能否体现触觉的作用，还是必须换到 TacMind 这类触觉有判别信息的任务？

## 10. 下一步

- **P0** 误差分解 + 采样方差 + hold/hold-state/Ridge 基线（同一 128 窗口）。
- **P0** 覆盖公平性：至少 1 个完整 epoch（10,493 步）。
- **P1** 读模式交换与触觉/视频干预实验（脚本已就绪）。
- **P1** 若"整段偏移"占主导，做 relative action 分支并先过拟合小样本。
- **P2** TacMind 适配器与 smoke training。

## 11. 文档索引

[AGENTS.md](AGENTS.md)（工作规范）· [docs/HANDOFF.md](docs/HANDOFF.md)（交接）·
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) · [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md) ·
[docs/RESEARCH_ROADMAP.md](docs/RESEARCH_ROADMAP.md) · [docs/DATASETS.md](docs/DATASETS.md) ·
[docs/AUDIT_FINDINGS.md](docs/AUDIT_FINDINGS.md) · [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md) ·
[docs/BENCHMARK_AUDIT.md](docs/BENCHMARK_AUDIT.md) · [docs/BENCHMARK_PLAN.md](docs/BENCHMARK_PLAN.md)

## 12. 版本

代码 `17d186b`（`main` == `origin/main`）。本 README 与之一致；若代码前进，
请同步更新本节与 [docs/HANDOFF.md](docs/HANDOFF.md)。
