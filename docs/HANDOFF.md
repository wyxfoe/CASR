# CASR 研究交接（给下一位 Agent）

## 1. 我们在做什么

CASR：让机器人在**接触之后**，用触觉反馈去**重新选择**历史视频中的时空证据，
并把这些证据用于精细动作生成。目标期刊 Machine Intelligence Research (MIR)，
特刊 *Multimodal Learning, Temporal Modeling, and Foundation Models for Video
Understanding*。

两个待验证的假设：

- **H1 接触条件动作查询**：触觉调制动作侧查询，使策略从视频记忆里取到更有用的证据。
- **H2 逐轮重查询**：用更新后的动作隐状态重新读视频，能进一步提升。

## 2. 当前真实架构

视频（2 相机 × 32 帧）→ 冻结 V-JEPA 2 ViT-L → 可训练 Linear + cam/time/space 嵌入
→ 视频记忆 M（512 token × 512 维）。
触觉（2 指 × 32 帧，灰度）→ 连续 Temporal AE → 触觉 token Z（16 × 512）。
带噪动作 → in_proj + slot_emb → H。
CASR 内部：`C_h = Attn(H, Z, Z)`；`Q = LN(H + C_h)`；`C_v = Attn(Q, M, M)`；
`H ← H + C_v` → 3 个共享 DiT block → 重复 4 轮 → 速度场 → flow matching 采样 16 步动作。

`fusion ∈ {vision, parallel, query, hybrid}` 控制触觉走哪条路；
`read_mode ∈ {fixed, refresh, reuse}` 控制每轮查询是否更新。
细节见 `docs/ARCHITECTURE.md`。

## 3. 已经完成、可信的结果

四个 checkpoint（`mech_A..D`），1500 步，bs=8，seed=0，同一划分 174/22/22，
参数量完全相同（17,499,657 可训练）。

| 臂 | fusion/read | Flow MSE | R²@1 | R²@8 | R²@16 |
|---|---|---|---:|---:|---:|
| A | vision/fixed | 0.521 | 0.735 | 0.740 | 0.711 |
| B | vision/refresh | 0.855 | 0.361 | 0.421 | 0.377 |
| C | query/fixed | 0.510 | 0.778 | 0.779 | 0.746 |
| D | query/refresh | 0.994 | 0.106 | 0.175 | 0.166 |

模态敏感度（128 窗口，t+1/t+8/t+16 平均）：A 触觉 0.000、C 触觉 ~0.099；
视频敏感度 A 0.050、D 0.027。A/B 的 0 是结构决定的（`vision` 移除全部触觉通路）。

**这三个数字必须一起看，单独看任何一个都会误判**：
1. R² 排序 C > A ≫ B > D；
2. 但两者都**远不如 hold**（见下）；
3. 训练只覆盖了 27 条轨迹。

## 4. 最关键的发现：模型还不如"保持不动"

32 窗口逐维导出，原始动作单位：

| 臂 | horizon | 关节 RMSE | hold RMSE | 倍数 |
|---|---|---:|---:|---:|
| A | t+1 | 0.121 | 0.0047 | **25.7×** |
| A | t+8 | 0.125 | 0.033 | 3.8× |
| A | t+16 | 0.133 | 0.058 | 2.3× |
| C | t+1 | 0.106 | 0.0047 | **22.5×** |
| C | t+8 | 0.108 | 0.033 | 3.3× |
| C | t+16 | 0.120 | 0.058 | 2.1× |

hold 的误差恰好等于需要产生的位移（`hold_rmse == motion_rms`）。R² 的分母是
**绝对姿态的跨窗口方差**（~0.3），窗口内位移只有 0.005–0.06，所以复现平均姿态
就能拿 0.73，完全不需要预测运动。**绝对动作 R² 不能当"策略有效"的证据。**

## 5. 训练覆盖（已精确重放）

174 条训练轨迹、83,311 窗口、10,493 batch/epoch。1500 步 = 14.3% 个 epoch，
实际访问 **27 条轨迹、11,907 个窗口**（≤ 1500×8=12,000），顺序哈希
`38d7788f26eae7be`。四个 arm 用同一 seed，顺序完全一致。

## 6. 哪些结果不能用

- **不要用 action R² 作为性能证据**（见上）。
- `delta_r2`（−1638…）与 `adjacent_diff_nmse`（360…）分母趋零，保留原值但不可解释。
- 32 窗口的逐维结果只是 smoke；128 窗口才是诊断协议；完整验证集未跑。
- 单训练种子，不能宣称统计显著性。
- 注意力变化 ≠ 控制收益。

## 7. 工程现状

- 本地 `~/Workspace/IROS2027/tacloop`，HEAD `17d186b`（已推送）。
- H20 `ubuntu@172.18.0.46`，代码在 `/Workspace_mount/tacloop/code2`（文件拷贝，非 git
  检出），数据缓存 `/Workspace_mount/tacloop/cache_all`（218 个 npz），
  checkpoint 在 `code2/runs/mech_{A,B,C,D}/policy.pt`，每个带 `manifest.json`。
- V-JEPA 权重 `/Workspace_mount/tacloop/jepa`，用 `TACLOOP_JEPA_DIR` 指定。
- 已知坑：`pkill -f` 会杀掉自己的 shell，用 `ps -eo pid,comm,args | awk` 定位再 kill；
  H20 直连 huggingface.co 不通，需 `HF_ENDPOINT=https://hf-mirror.com`；
  `nohup ... &` 会让 paramiko 的 `exec_command` 读超时，用 `setsid ... & disown`。

## 8. 可以直接复用的东西

| 物件 | 位置 | 用途 |
|---|---|---|
| 四个 checkpoint | `code2/runs/mech_{A..D}/policy.pt` | 不要再训练即可做诊断 |
| 配置与划分 | 同目录 `manifest.json` | 含 config hash、划分 sha256、参数量、seed、采样计划 |
| 128 窗口评估 | `runs/mech_*/eval_val.json` | 已有 flow MSE / R² / 敏感度 |
| 逐维导出 | `runs/mech_*/metrics_dim.json`、`/tmp/dim_A.json`、`/tmp/dim_C.json` | 关节/夹爪分解 |
| 数据缓存 | `/Workspace_mount/tacloop/cache_all/*.npz` | 218 条，勿删 |
| TacMind | `/Workspace_mount/tacloop/bench/TacMind-Bench` | precision/04、dynamic/00 已下载并验证 schema |

## 9. 当前后台任务

交接时请先确认：

```bash
ssh ubuntu@172.18.0.46
pgrep -af 'eval_baselines|run_read_mode_swap|audit_metrics'
tail -5 /tmp/round.log
```

已排队的一轮（`/Workspace_mount/tacloop/run_round.sh`）：先 `eval_baselines.py`
（hold + Ridge 基线），再 `run_read_mode_swap.sh`（A↔refresh、B↔fixed、C↔refresh、
D↔fixed 的推理期交换）。输出 `/tmp/baselines_val.json` 与
`runs/mech_*/eval_{fixed,refresh}.json`。**若未产出文件，说明未完成，不要当成已完成。**

## 10. 下一步（按优先级）

1. **P0 基础动作生成能力**：先让模型超过 hold，再谈机制。当前证据指向"整段绝对
   位置偏移 + 训练不足"，需要用 11.1 的误差分解与采样方差诊断确认。
2. **P0 覆盖公平性**：1500 步只看 27 条轨迹。下一轮至少一个完整 epoch
   （10,493 步），四个 arm 相同曝光量。
3. **P1 H2**：读模式交换结果出来后，若 refresh 在"训练期即 refresh"的 checkpoint
   上换成 fixed 也不变好，说明 H2 的失败是训练期造成的，不是推理期造成的。
4. **P1 Relative Action**：只有当误差分解显示"整段偏移"占主导时才做；先做固定小样本
   过拟合测试（能否把 8 条轨迹拟合到 hold 以下），再决定是否改学习目标。
5. **P2 TacMind 接入**：schema 已核实（见 `docs/DATASETS.md`），适配器尚未完成。

## 11. 绝对不要再犯的历史错误

1. 子类重写 `forward` 而丢掉 `slot_emb`（`BatchedFlowTransformer`）——现在只有一条构造路径。
2. 零初始化门（`out_proj`、`casr.out`、AdaLN `ada`）会让梯度测试得出"参数没被用"的
   假结论；测梯度前必须先把这些门打开。
3. 用 `episode_splits()` 的名字和 `split_indices()` 的下标混用。
4. 用 `np.isin` 做 episode bootstrap，会丢掉重复抽样次数。
5. 用 action R² 判断模型好坏。
6. 把 smoke（32 窗口）当作正式结果。
7. 修改指标分母或裁剪负值来"改善"结果。

## 12. 第一条命令

```bash
cd ~/Workspace/IROS2027/tacloop && git log --oneline -3 && \
python scripts/check_forward.py && python -m pytest -q tests/
```

预期：`7/7 checks passed`，测试全绿。任何一项失败，先修再继续。

---

## 13. 给下一位 Agent 的启动指令

把下面整段复制到新会话即可开始：

```
你是 CASR 项目的接续 Agent。仓库 ~/Workspace/IROS2027/tacloop，
远端 H20：ubuntu@172.18.0.46（代码 /Workspace_mount/tacloop/code2）。

先按顺序读：README.md → docs/HANDOFF.md → AGENTS.md → docs/ARCHITECTURE.md
→ docs/AUDIT_FINDINGS.md → docs/EXPERIMENTS.md。读完再动手，不要凭维度或名字猜语义。

当前状态一句话：四个机制对照 checkpoint（A/C 是主要对照）已训完 1500 步，
R² 看似 0.73–0.78，但两者都比"保持不动"差 20 倍以上，所以这批数字不能当性能证据；
H1（触觉调制查询）只有很小的正向信号，H2（逐轮重查询）在当前预算下明确为负。

接手后按此顺序：
1. 跑 `git log --oneline -3`、`python scripts/check_forward.py`、`python -m pytest -q tests/`，
   确认本地干净、7/7 通过、测试全绿；与 origin/main 的 HEAD 对齐。
2. 登录 H20，确认后台任务：`pgrep -af 'eval_baselines|run_read_mode_swap|audit_metrics'`，
   读 `/tmp/round.log`、`/tmp/baselines_val.json`、`runs/mech_*/eval_{fixed,refresh}.json`。
   文件不存在就是没跑完，不要当成已完成。
3. 补齐 P0：hold / hold-state / state-only Ridge（完整训练集与匹配曝光量两种）
   在同一 128 窗口上的误差分解与 episode 级 paired bootstrap。

硬性约束：不新增网络模块、不恢复 VQ、不做 K 扫描、不改指标分母、不改数据划分、
不覆盖已有 checkpoint；单种子结果不得称显著；注意力变化不等于控制收益。
任何结论必须写成"假设 → 对照 → 实测 → 解释 → 局限 → 下一步"。

每完成一项就更新 docs/EXPERIMENTS.md 和 HANDOFF.md 的对应条目。
```

## 14. 本轮结束时的实际状态（留给下一位核对）

- 本地 HEAD `17d186b`，`main` 与 `origin/main` 同步。
- H20 的 `code2/` 是文件拷贝，**不是 git 检出**，没有 COMMIT 标记文件；
  判断版本请用 `md5sum` 对照本地文件，或重新同步整目录。
- 已下载：TacMind precision/04（10 tar）、dynamic/00（10 tar），
  OpenViTac `Real_world/Xense/*`（只有 parquet，无视频）、`Simulation/Xense/insert_USB`、
  `Real_world/GelSight_mini/{insert_USB,gear_assembly}`、`tactile-bench/tb_bottle_stand_up`（96 GB，已停）。
- 未完成：TacMind `recog/03`（HF 429 限流中断）、OpenViTac GelSight 视频校验、
  干预实验（脚本已就绪，未运行）、action 误差分解与采样方差诊断、relative action 分支。
