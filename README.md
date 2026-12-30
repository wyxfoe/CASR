# CASR — Contact-conditioned Action-guided Spatiotemporal Retrieval

## 2026-12-31 · Recog 07 视觉时间上下文

[Table 3 研究结果](docs/results/table3_direct_temporal_20261231_043228/README.md) · [LaTeX](docs/results/table3_direct_temporal_20261231_043228/table3.tex) · [公开数据 CPU 复算](docs/results/table3_direct_temporal_20261231_043228/REPRODUCE.md)

补齐直接触觉融合的 Short 与 Current，合并 36 个终点模型、720 场开发闭环。Short 下 CASR 完成 36/60，Direct 完成 25/60，Vision 完成 38/60。CASR 与 Direct 的 Short 相对 Long 成功率交互差为 +11.7 个百分点，95% 配对场景区间 [−13.3, +35.0]。

## 2026-12-29 · CASR Adaptive 开发结果

[中文研究报告](docs/results/adaptive_20261229_013742/README.md) · [六页 PDF](docs/results/adaptive_20261229_013742/report_zh.pdf) · [实际前向](docs/results/adaptive_20261229_013742/FORWARD.md) · [逐任务结果](docs/results/adaptive_20261229_013742/RESULTS.md) · [复算方法](docs/results/adaptive_20261229_013742/REPRODUCE.md)

在 Recog 07 新开发场景，触觉修正历史查询的 Full 完成 14/45，等参数额外残差 DPX 完成 12/45，按场景配对差为 +4.4 个百分点，95% 区间为 [−6.7, +15.6]。直接反馈 D 完成 18/45，纯视觉 V 完成 28/45。没有观察到 Full 稳定领先。90 个训练及 660 场原生闭环已完成。独立研究分支通过 `architecture="adaptive_v1"` 进入新模型，原有策略仍按旧配置构造。

## 2026-12-29 · Hybrid 双通路只读诊断

[中文研究报告](docs/results/hybrid_audit_20261228_230819/README.md) · [源码追踪](docs/results/hybrid_audit_20261228_230819/TRACE.md) · [复算与检查](docs/results/hybrid_audit_20261228_230819/REPRODUCE.md)

FR3 Draw、Dispense 和 TacMind Recog 07 的 Hybrid 在训练终点，直连回传到同一触觉读出的梯度分别为查询通路的 6.02、5.07、7.11 倍。共享投影整体接近正交，局部参数存在方向分歧。现有证据不能证明这些差异造成了任务性能变化。所有原始模型和成绩保持不变。

## 2026-12-28 · 论文 Section 4.2 补充基线

[中文报告](docs/results/vt_baselines_20261228_173154/README.md) · [FR3 Table 1](docs/results/vt_baselines_20261228_173154/table1.md) · [UniVTAC Table 2](docs/results/vt_baselines_20261228_173154/table2.md) · [输入与时间对齐](docs/results/vt_baselines_20261228_173154/PROTOCOL.md) · [复算与归档](docs/results/vt_baselines_20261228_173154/REPRODUCE.md)

24 个 FR3 模型、2 个 UniVTAC 模型、10 场正常闭环已完成。FR3 的 CASR 相对 Parallel 在 Draw 和 Dispense 上关节误差较低。UniVTAC 的 CASR 与 Parallel 均为 3/5，ACT-Tactile 与 DP-Tactile 均为 5/5。开发集比较按设备分组，保留历史纯视觉对照。

## 2026-12-26 · TacMind Recog 07 实验封板

[中文报告](docs/results/recog07_s3_r4_l16_freeze_20261227/README.md) · [逐场结果](docs/results/recog07_s3_r4_l16_freeze_20261227/per_episode.csv) · [视频与归档](docs/results/recog07_s3_r4_l16_freeze_20261227/REPRODUCE.md) · [测试](docs/results/recog07_s3_r4_l16_freeze_20261227/tests.json)

6 个 S3 模型、30 场官方开发闭环均已完成。R4 → L16 的成功数分别为 Vision 2/5 → 3/5、Parallel 2/5 → 1/5、Query 1/5 → 1/5。长窗效果方向不一致，Query 未在完整成功率上超过 Parallel。仅限 seed 0 和 5 个场景。队列已关闭，不自动扩展。

## 2026-12-25 · 接触后历史画面能补回什么

[中文研究报告](docs/results/timeline64_20261225_111130/README.md) · [同刻双视角帧带](docs/results/timeline64_20261225_111130/figures/recog_gain.png) · [复算](docs/results/timeline64_20261225_111130/REPRODUCE.md)

Recog 07 示范中，长窗在 14/80 条训练轨迹补回一个备选盖的位置，验证首事件为 0/10。FR3 Dispense 可评训练 120 条、验证 20 条均无新增。四档同卡实测，R4 与 L16 的 H200 本地 Worker P95 为 89.63 和 89.81 ms。建议保留 R4，只将 L16 列为待审候选。没有验证压缩后的信息保留或闭环收益，没有改动默认模型。

在仓库根目录执行 `python scripts/timeline_window_release.py verify --bundle docs/results/timeline64_20261225_111130` 可使用公开数据在 CPU 复算。

## 2026-12-25 · UniVTAC 当前本体输入下的触觉融合

[三策略研究报告](docs/results/uni_20261225_095514/README.md) · [逐场结果](docs/results/uni_20261225_095514/episodes.csv) · [8801、8803 对比录像索引](docs/results/uni_20261225_095514/video_index.md) · [CPU 复算](docs/results/uni_20261225_095514/REPRODUCE.md)

S3 仅保留当前七关节与首指位置。Vision 复用历史 2/5，Parallel、CASR Query 各 3/5。两种触觉策略都在首块纠正了 8801 的方向，保留两场 plain 的成功，另外两场 rough 仍然选错。15 场全部连续。Query 与 Parallel 逐场持平，未显示检索的额外闭环优势。

新增 2 次训练、10 场开发闭环和 480 个固定初态离线预测块。仅一个训练种子。已完成核验并停止，未扩大正式评估。

## 2026-12-25 · UniVTAC 四策略恢复与六任务失败定位

[综合研究报告](docs/results/uni_20261225_083247/README.md) · [8801 与完整录像索引](docs/results/uni_20261225_083247/video_index.md) · [只读复算](docs/results/uni_20261225_083247/REPRODUCE.md)

首指差分按原规则处理后，四种 FM 的第二次规划均达标（20/20）。官方完整成功为 Vision 4/5、Parallel 4/5、Query 3/5、Hybrid 3/5。仅用当前本体的 Vision 全程连续 5/5，却始终去绿色目标，成功 2/5。
这批单种子结果支持区分动作连续性与分类能力，未显示稳定的检索优势。

新增两次训练、25 次开发闭环。另只读复核 OpenViTac 与 TacMind 既有 196 条常规记录。原始证据在 `runs/uni_20261225_083247/`。未改变旧模型默认行为，未并入历史主表。

## 2026-12-25 · FM 第九条指令诊断

[中文结论](docs/results/fm_boundary/README.md) · [逐轴和噪声证据](docs/results/fm_boundary/TRACE.md) · [复算入口](docs/results/fm_boundary/REPRODUCE.md)

UniVTAC Vision 原权重、同五个开发场景，原版无损采集 0/5，首指差分单变量诊断 4/5。
第二次规划同刻改写中位数从 532.24 降至 5.29 mrad，8801 后续复发。诊断不并入主实验，
不改变默认模型或其他平台的部署。新增证据在 `runs/fm_boundary_20261225/`。

## 2026-12-25 · 三基准开发闭环

[结果与录像索引](docs/results/casr_development/README.md) ·
[中文结论](docs/results/casr_development/research_summary_zh.md) ·
[D06 评估建议](docs/results/casr_development/d06_recommendation.md) ·
[复核命令](docs/results/casr_development/command_index.md) ·
[FR3 准备](docs/FR3_DEVELOPMENT.md)

OpenViTac、TacMind-Bench 和 UniVTAC 七项任务已核验 **226 次常规闭环**。
另有 Recog 07 官方环境预设 240 次。默认环境下 Query 3/5、Parallel 0/5、Vision 2/5、
视觉 Diffusion Policy 3/5。换用官方预设后，Query 14/60、Parallel 12/60、Vision 21/60。
同五个开发场景重复，单训练种子。现有结果不支持检索普遍优于直接融合或纯视觉。
正式留出集继续封存。FR3 只做离线部署核验，未启动真机。

本地结果在 `runs/casr_main_experiments/reports/`，TacMind 视频在
`runs/isaac_visual_diagnosis/`。[台账](docs/EXPERIMENTS.md)与[交接](docs/HANDOFF.md)
按时间倒序列出。历史的短程接管和离线验证不纳入完整成功率。

研究接触反馈能否改变动作生成时对历史视频证据的选择，并改善机器人精细操作。
投稿方向为 Machine Intelligence Research (MIR) 的视频理解特刊。
此前 FR3 指定的五项工作均已完成。见[交付清单](docs/HANDOFF.md)和[实验台账](docs/EXPERIMENTS.md)。

## 历史辅助研究 · 触觉是否需要进入视频查询

2026-12-21 已完成多任务触觉表示、双布局检索、成组训练消融和真机四段验证。
建议保留**连续触觉 AE + 普通四层 FM-DiT**，在第一层条件块后读视频。
保留 Parallel 作为直接触觉基线，用 Query 检验检索是否足以工作，用 Hybrid 检验
查询在直接触觉之外的增益。循环为对照。保留现有真机编码器，仿真可用三任务共享 AE。

[中文四页简报](docs/results/casr_studies/brief_zh.pdf) ·
[三任务比较](docs/results/casr_studies/data/policies.csv) ·
[双布局迁移](docs/results/casr_studies/data/transfer.csv) ·
[真机四段](docs/results/casr_studies/data/fr3.csv) ·
[全套汇总与图表](docs/CASR_STUDIES.md)

|同一个策略负责的任务数|连续 AE|VQ-VAE|VQ 减 AE 的 95% 配对区间|
|---|---:|---:|---:|
|1|5.857|6.220|[0.162, 0.574]|
|2|5.756|6.182|[0.166, 0.696]|
|3|5.607|6.086|[0.287, 0.670]|

上表用三任务共享触觉编码器和 Query，按任务等权平均七关节 RMSE，单位 mrad。
目标为未来 16 帧实测状态。三任务下 VQ 误差高 8.5%，主要来自重量分拣。
从 1 到 3 个任务，二者差距的变化区间跨零。未证实任务数量本身放大了量化误差。
取 VQ 编码器量化前向量，重训相同策略，均值为 5.551，与连续 AE 的差距区间跨零。

用实际专家指令的双布局分拣中，第一层后 Query 在连续 AE、VQ、VQ 量化前分别
命中 72、19、71 对。连续 AE 的 Query 只换触觉或只换视频均降到 0 对，但 Hybrid
只换查询触觉仍为 72 对。换直接触觉降到 0 对。独立验证几何仅 3 组。
真机四个子任务均独立训练，尚未观察到 Query 比纯视觉或循环重读比固定读法稳定更好。
结论限于离线验证，测试集没有用于模型选择或评分。

![触觉表示及配对区间](docs/results/casr_studies/multitask.png)

论文材料可直接查看[英文实验段落](docs/CASR_MANUSCRIPT.md)
和 [LaTeX 表格与方法](docs/CASR_RESULTS.tex)。

### 早期双布局分拣验证 · SIM-10/11

在 3 个未见几何的 12 个场景上，保持前缀、噪声和其他输入不变，分别换重量触觉与
2.25 秒前的盘位视频。起点配对训练、输入投影位置下，Vision、Query、Parallel、
Hybrid 的方向正确率为 50.00%、81.25%、100%、100%。Query 三个训练种子为
95.83%、50.00%、97.92%。两条直接触觉模型均正确翻转全部 72 对。
Hybrid 的触觉查询置换作用很小。首段关节误差的相对优势随读取位置反转。

**建议**　保留直接触觉的 Parallel 作为主基线，Query 作为检索机制对照。
在早期的直接触觉对照中，第一层条件块后读取的并联模型首段 RMSE 最低，约 .893 mrad。
论文可报告跨模态方向选择和路径干预，不能据此宣称查询普遍优于并联、
精确定位目标盘或完整闭环成功。

成组训练前，四个直接触觉配置的配对命中均为 0/72。成组后均为 72/72。
该处理同时改变了部分训练样本的流时间、噪声共享与交互损失。详见
[结果图](docs/results/casr_crossed/handoff.png)和[逐臂数据](docs/results/casr_crossed/results.csv)。

### 发布集上的对照

OpenViTac 三个任务各用 80 条示范训练、10 条独立轨迹验证。普通 FM-DiT 只用本体历史
就能在三项任务上超过保持和匀速外推的 16 步关节预测。该结果使用未来实测状态做目标。
拉抽屉的本体版单次闭环没有夹住把手，在 25 秒仿真时间后超时。

[三任务、三个训练种子的对照](docs/EXPERIMENTS.md#sim-07)已完成。四层 FM-DiT
保留直接触觉输入，再用触觉调制视频查询，Weight、Hardness、Pull Drawer 的关节
RMSE 降幅分别为 −0.63%、+0.41%、+0.24%。三个任务的方向均随训练种子改变。
[独立交换两条触觉通路](docs/EXPERIMENTS.md#sim-08)发现，预测主要依赖直接触觉。
目前保留 Parallel 作为基线，循环仅作骨干消融。

[局部闭环](docs/EXPERIMENTS.md#sim-09)中，两组从专家手里接过已提起物块后都出现滑落。
双布局任务单独记录了专家实际指令，新模型只做离线验证。
详见[架构](docs/ARCHITECTURE.md)、[运行前设计](docs/RESEARCH_ROADMAP.md)、
[检索对照图](docs/figures/casr_retrieval.png)和[复现指南](docs/REPRODUCIBILITY.md)。

[三任务的逐步关节与夹爪误差](docs/figures/openvitac_inputs.png) ·
[48 步连续生成](docs/figures/openvitac_rollout.png) ·
[拉抽屉各阶段](docs/figures/openvitac_drawer.png)

## 此前的 FR3 研究判断

**假设**　H1 是触觉调制动作侧查询能改善预测。H2 是在一次速度场计算的共享循环中，
使用更新后的动作隐状态逐轮重查视频，能带来额外收益。

**对照**　四个原始 checkpoint 各训练 1,500 步，seed=0，K=4。以同一 22 条验证轨迹、
128 个窗口、每窗 8 个配对高斯起点计算原始关节 RMSE。先对每次生成的平方误差取平均，
再开根号。单帧和两帧 Ridge 都只接触原四臂见过的 27 条轨迹、11,907 个决策点。

**实测**

| 方法 | t+1 | t+8 | t+16 | 16 步整段 |
|---|---:|---:|---:|---:|
| 保持当前指令 | .00340 | .02417 | .04718 | .02912 |
| 保持当前实测状态 | .03057 | .04823 | .06853 | .05113 |
| 单帧状态 Ridge | .02737 | .04543 | .06557 | .04826 |
| 两帧状态 Ridge | .01088 | .02185 | .03698 | .02475 |
| A · vision/fixed | .11990 | .12350 | .12738 | .12462 |
| B · vision/refresh | .18142 | .18313 | .18663 | .18529 |
| C · query/fixed | .10604 | .11257 | .11606 | .11241 |
| D · query/refresh | .20929 | .21078 | .21269 | .21461 |

**解释**　C 在 t+1 的关节误差比 A 低 11.56%，仍是保持指令的 **31.17 倍**。
C 的整段关节 MSE 中，偏移占 66.55%，随采样起点变化的部分占 41.00%，两项重叠。
用未来真值事后消除偏移，剩余整段 RMSE 仍是保持指令的 2.23 倍。
绝对动作 R² 主要衡量跨窗口姿态差异，不能据此认定学到了运动。

- **H1 未获证实。** A 的触觉替换逐位无效。C 的输出随触觉变化，但替换成其他窗口的
  触觉后，误差差值区间跨零。训练均值触觉模板反而使 C 的整段八通道 MSE 降低 4.50%。
- **H2 在当前预算下为负。** A/C 改用 refresh 推理明显变差，B/D 改回 fixed 仅小幅恢复。
  推理方式影响误差，权重间的差距也依然存在。交换实验不足以认定优化困难或查询漂移。

**局限**　八个采样起点共享一个训练种子。策略只直接获得当前实测本体和视频、触觉历史。
保持指令额外获得 `action[t]`，两帧 Ridge 额外获得 `state[t−8]`。单帧线性探针仍优于策略。
仅数值基线扩展到了完整验证集，未使用测试集。离线误差与注意力变化都不能证明闭环收益。

**下一步**　先解决训练内拟合问题。FIT-01 用原始绝对动作目标在固定 8 条轨迹上训练 12 个 epoch，
终步全 4,291 个训练窗口、起点 0 的 t+1 关节 RMSE 为 .07649，对应指令 hold 为 .00330。
8 条轨迹都未通过。暂缓相对目标与逐轮重查询的创新主张。见[研究路线](docs/RESEARCH_ROADMAP.md)。

![策略与基线、交叉读模式及误差构成](docs/figures/casr_diagnostics.png)

[查看实测状态时间关系与完整验证集两帧探针](docs/figures/state_history.png)

## 当前主干的前向路径

```mermaid
flowchart TB
    V["两视角历史视频 · 各 4 帧"] --> J["冻结 V-JEPA 2 与空间池化"]
    J --> M["相机、时间、空间位置编码 · 64 × 512"]
    T["双指 32 帧触觉"] --> E["冻结时序 AE · 16 × 512"]
    G["标准高斯起点 · 16 × 8"] --> X["当前带噪动作"]
    X --> P["投影到 16 × 512"]
    P --> H["第一层条件块"]
    S["时间、本体历史及可选任务标识"] --> H
    H --> R["动作查询触觉 T"]
    E --> R
    H --> Q["视频查询"]
    R -->|Query 或 Hybrid| Q
    Q --> A["读取视频记忆"]
    M --> A
    R -->|Parallel 或 Hybrid| B["读出残差"]
    A --> B
    H --> U["剩余三层条件块"]
    B --> U
    S --> U
    U --> F["速度场与中点积分"]
    F -->|下一次速度计算| X
    F -->|完成 10 步| Y["逆标准化的 16 步预测"]
```

普通主干每次速度计算都从当前动作重新投影，没有独立初始提案或上一段动作热启动。
真机子任务和双布局预测绝对指令，发布集仿真预测实测状态。图中触觉的两条箭头
是研究变量。Vision 两条都关闭。下图保留最初的整轨循环对照。

## 早期整轨循环架构

```mermaid
flowchart TB
    V["双视角视频 32 帧"] --> J["冻结 V-JEPA 2 ViT-L"]
    J --> P["投影与相机、时间、空间嵌入"]
    P --> M["视频记忆 M · 512 × 512"]
    T["双指触觉 32 帧"] --> E["冻结连续 Temporal AE"]
    E --> Z["触觉 Z · 16 × 512"]
    A["带噪动作与槽位嵌入"] --> H["初始隐状态 H0"]
    H --> Q["查询来源 · fixed 取 H0，refresh 取当前 H"]
    Q --> R["CASR · query 融合用触觉调制查询"]
    Z --> R
    M --> R
    H --> U["当前 H 加入读取结果"]
    R --> U
    S["当前本体与流时间"] --> B["3 个共享 DiT 块"]
    U --> B
    B --> F["更新后的 H"]
    F -->|下一轮| Q
    F -->|下一轮| U
    F -->|第 4 轮结束| O["归一化与输出投影得到速度场"]
    O --> I["中点积分与逆归一化"]
    I --> ACT["16 步绝对动作"]
```

`vision` 关闭触觉到输出的所有通路。`query` 只让触觉参与视频查询。
`parallel` 和 `hybrid` 为其他可选融合方式。`fixed` 和 `reuse` 在本配置的评估模式数值等价。
每次采样做 10 个中点积分步，共调用速度网络 20 次。每次调用有 4 轮共享循环。
真实构造、冻结缓存和参数口径见[架构说明](docs/ARCHITECTURE.md)。

## 数据与复现

主数据为 218 条 FR3 多阶段长任务轨迹，标称 30 Hz。按 episode 固定划分 174/22/22。
目标为 `action[t+1:t+17]`，含 7 个关节目标和 1 个夹爪开度指令。外部数据独立管理。
[字段与外部数据](docs/DATASETS.md) · [复现指南](docs/REPRODUCIBILITY.md)

```bash
cd ~/Workspace/IROS2027/tacloop
python scripts/check_forward.py
python -m pytest -q tests/
```

已有诊断产物时，可在本地从逐窗预测重算全套采样统计，无需载入 GPU 权重。
下列输出路径必须未被占用。

```bash
python scripts/summarize_sampling.py --root runs/diag_20261215 --runs runs \
  --json runs/diag_20261215/recomputed_summary.json
```

接手时 Git 基线为 `ab3a810`。H20 的 `code2/` 是独立文件拷贝。
权重、逐窗数组和运行报告留在 Git 忽略的 `runs/` 下。仅克隆仓库无法重算这些实验。

[Agent 规范](AGENTS.md) · [审计与历史问题](docs/AUDIT_FINDINGS.md) ·
[外部数据审计](docs/BENCHMARK_AUDIT.md) · [外部实验计划](docs/BENCHMARK_PLAN.md)
