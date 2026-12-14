# 实验台账

状态：Completed / Running / Failed / Invalidated / Blocked / Planned。
凡标 Invalidated 的结果不得再引用。

## 阶段一：触觉编码器

| ID | 目的 | 结果 | 状态 |
|---|---|---|---|
| TAC-01 | VQ-VAE 离散触觉 | 码本塌缩到 1/64，`pred_diff≈0`，R²≈0 | Invalidated（训练病理，不是能力上限） |
| TAC-02 | 连续 AE（旧窗口均值残差） | rec/base 0.47，diff R² +0.202 | Invalidated（预处理错误：按手指轴而非时间轴去均值） |
| TAC-03 | 连续 AE（全局 rest 模板） | rec 0.0963 / base 1.323 = 0.073，diff R² +0.079 | Completed，作为当前冻结编码器 |

## 阶段二：策略与机制

| ID | 目的 | 配置 | 结果 | 状态 |
|---|---|---|---|---|
| POL-01 | 历史 K 对照 | K=1/2/4 | 全部作废：`slot_emb` 未进计算图 | Invalidated |
| POL-02 | 修 slot_emb 后的对照 | 同上 | 被 codex 审计推翻（子类覆盖 forward） | Invalidated |
| POL-03 | A/B/C/D 机制筛查 | K=4，1500 步，bs=8，seed=0，174/22/22 | 见下表 | Completed（相对比较有效，绝对值不可用） |

A/B/C/D（128 val 窗口，确定性评估）：

| 臂 | fusion/read | Flow MSE | R²@1 | R²@8 | R²@16 | 触觉敏感度 | 视频敏感度 |
|---|---|---|---:|---:|---:|---:|---:|
| A | vision/fixed | 0.521 | 0.735 | 0.740 | 0.711 | 0.000 | 0.050 |
| B | vision/refresh | 0.855 | 0.361 | 0.421 | 0.377 | 0.000 | 0.041 |
| C | query/fixed | 0.510 | 0.778 | 0.779 | 0.746 | 0.099 | 0.049 |
| D | query/refresh | 0.994 | 0.106 | 0.175 | 0.166 | 0.087 | 0.027 |

逐维导出（32 窗口）：A 关节 RMSE@1 0.121、C 0.106，hold 0.0047。
**两者都比 hold 差 20 倍以上**，见 `AUDIT_FINDINGS.md` 第 6 节。

## 阶段三：审计（本轮）

| ID | 目的 | 结果 | 状态 |
|---|---|---|---|
| AUD-01 | 指标定义与测试 | `tests/test_metrics.py` 4/4 通过；两处分母病理确认 | Completed |
| AUD-02 | 训练覆盖重放 | 27 条轨迹、11,907 窗口（≤12,000），哈希 `38d7788f26eae7be` | Completed |
| AUD-03 | 参数梯度参与度 | vision 788,993 空闲（触觉支路），其余 0–1 | Completed |
| AUD-04 | 四臂划分一致性 | 划分 sha256 与 used_episodes 完全一致 | Completed |
| AUD-05 | fixed≡reuse | 差 0.0 | Completed |
| AUD-06 | 逐维导出 A/C | 见上 | Completed |
| AUD-07 | Bootstrap 修复 | `np.isin` 丢失重复抽样 → 已改为计数加权 | Completed（结果待重跑） |
| AUD-08 | Hold / Ridge 基线 | 脚本就绪，运行中 | Running |
| AUD-09 | 读模式交换 | 脚本就绪，排队 | Planned |
| AUD-10 | 触觉干预 | `scripts/eval_interventions.py` 就绪，未运行 | Planned |
| AUD-11 | 视频干预 | 同上 | Planned |
| AUD-12 | 采样方差（8 种子） | 未实现 | Planned |
| AUD-13 | 误差分解 | 未实现 | Planned |

## 阶段四：外部 Benchmark

| ID | 目的 | 结果 | 状态 |
|---|---|---|---|
| BEN-01 | TacMind precision/04 | 10 tar，HDF5 schema 已验证 | Completed（数据层） |
| BEN-02 | TacMind dynamic/00 | 同上，174 步/条 | Completed（数据层） |
| BEN-03 | TacMind recog/03 | HF 429 限流中断，0 tar | Blocked |
| BEN-04 | OpenViTac Xense 真实数据 | 有 action[7]，**无视频** | Completed（判定不可用于视频检索） |
| BEN-05 | OpenViTac GelSight 真实数据 | 有视频+动作，已下载 | Completed（数据层） |
| BEN-06 | 适配器与 smoke training | 未完成 | Planned |
