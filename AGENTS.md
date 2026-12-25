# AGENTS.md — 本仓库的 Agent 工作规范

## 长任务交接

按用户 2026-12-25 的要求，连续工作每满 10 小时，启用一个新上下文的 Agent 接续。
交接只传目标与边界、最新分支和修订、已核验产物、运行中的任务及日志、异常和下一步。
不要复制整段对话。新 Agent 先核对实际运行状态，不因交接而重复启动训练或评估。
不支持直接切换主会话时，将后续工作交给独立上下文的子 Agent，原会话负责整合、核验与交付。

## 开始任务前必读（按顺序）

1. `README.md` — 项目是什么、当前状态
2. `docs/HANDOFF.md` — 上一轮做到哪里、什么可信、下一步
3. `docs/AUDIT_FINDINGS.md` — 已经踩过的坑，不要重复
4. `docs/ARCHITECTURE.md` — 真实前向链路
5. `docs/EXPERIMENTS.md` — 实验台账

读完再动手。不要根据名字或维度猜语义。

## 研究边界

核心问题：接触反馈如何帮助正在生成的动作重新选择历史视频证据。
按 2026-12-25 交接，当前以 OpenViTac、TacMind-Bench、UniVTAC 的原生完整任务成功率、
官方环境泛化和代表性策略对照为主。此前 H1 与 H2、双布局和离线研究只保留为辅助证据。
不新增人为干预。负责人审查开发结果前不启动正式评估，不动用正式留出集。
真机仅做离线部署准备，实际运动须另行明确授权。
本轮不新增网络模块、不做 K 扫描、不做自适应深度、不做强化学习。
2026-12-17 用户单独授权在仿真比较现有连续 AE 与 VQ-VAE。只复用已有量化器，
固定 64 码，不更改真机触觉表示或默认策略。

## 改代码前的硬性要求

- **先确认真实 forward 调用链**。本仓库出过大事故：`BatchedFlowTransformer`
  继承并重写了 `forward`，丢掉了 `slot_emb`，而训练构造的正是子类。现在只有一条
  构造路径（`build_policy`），不要引入第二条。
- **零初始化门会骗人**。`out_proj`、`casr.out`、AdaLN 的 `ada[-1]` 都是零初始化；
  测梯度或做结构性对比前先把它们置为非零，否则会得出"参数没被使用"的假结论。
- **不要用 `split_indices()` 的名字当 episode 名**。名字用 `episode_splits()`，
  下标用 `split_indices()`。
- 模型修改后必须通过：`python scripts/check_forward.py`（7 项）与 `pytest -q tests/`。

## 数据与泄漏

- 划分唯一来源是 `tacloop/splits.py:split_names`，按 episode 划分，174/22/22。
- 任何归一化统计只能来自训练集，并随 checkpoint 保存。
- 外部数据集不得与真实数据混合训练，除非有单独实验说明。

## checkpoint 与实验规范

- 每次训练写 `runs/<name>/manifest.json`：config hash、划分 sha256、参数量、
  seed、采样计划、git 版本。
- **禁止覆盖**已有 checkpoint 或结果目录；不同配置不能落进同名目录。
- 实验命名：`<阶段>_<fusion>_<read_mode>`，例如 `mech_C`。
- 结果文件：`eval_val.json`、`metrics_dim.json`，外加日志。

## 随机数

- 训练：`--seed` 同时播种 torch/numpy/python；采样器的生成器种子是
  `(seed+epoch)`，与模型 RNG 独立，因此四臂顺序可比。
- 评估：窗口、sampler noise、flow noise、flow tau 都由
  `window_seed(seed, window, stream)` 决定，与 batch size 无关（已有确定性检查）。

## 证据标准

- 不因为 loss 好看就下结论；不看 attention 可视化宣称机制有效；
  单种子不称显著；离线误差不称闭环提升；未跑完的不能说成已完成。
- 一切结论写成：假设 → 对照 → 实测 → 解释 → 局限 → 下一步。
- **负向结果必须保留并写进 `docs/EXPERIMENTS.md`**，不得为了维护原假设而略去。

## 远端同步

- H20 `ubuntu@172.18.0.46`，代码在 `/Workspace_mount/tacloop/code2`，是**文件拷贝**，
  不是 git 检出。同步方式：本地提交推送后按文件传输；判断版本用 `md5sum` 对照。
- 远端需 `TACLOOP_JEPA_DIR=/Workspace_mount/tacloop/jepa`；
  下载走 `HF_ENDPOINT=https://hf-mirror.com`。
- 后台启动用 `setsid ... & disown`（`nohup &` 会让 paramiko 读超时）。
- 结束进程用 `ps -eo pid,comm,args | awk '$2 ~ /^python/ && /pattern/ {print $1}' | xargs -r kill`，
  不要用 `pkill -f`（会杀掉自己的 shell）。

## 文档维护

以下情况必须更新文档：新增/修改实验、改变架构、改变默认配置、发现新的坑。
更新位置：`docs/EXPERIMENTS.md`（台账）、`docs/AUDIT_FINDINGS.md`（坑）、
`docs/HANDOFF.md`（交接结论）、`README.md`（若影响入口信息）。

这些规范是本轮的研究约定，可以随研究推进修订，但修订要写明原因。
