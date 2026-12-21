# CASR 多任务与检索实验索引

本批只使用训练及验证数据。建议从[四页中文简报](results/casr_studies/brief_zh.pdf)、
[论文英文段落](CASR_MANUSCRIPT.md)或 [LaTeX 表格](CASR_RESULTS.tex)开始。
训练与验证命令见[复现指南](REPRODUCIBILITY.md)，假设和新增探索性对照见
[研究计划](CASR_SUBTASK_PLAN.md)。

## 结论适用范围

**假设**　任务增加后，共用的离散触觉码可能优于连续表示。触觉参与查询也可能
在已有直接输入的情况下进一步改善动作。

**对照**　同一冻结触觉编码器下让动作模型负责一个、两个或三个任务，再在真实专家
指令的双布局任务上检查方向选择。用单独的 Hybrid 和 Parallel 隔离额外的查询通路。
真机四段沿用原连续编码器。

**实测**　三任务共享 Query 使用仿真 AE 为 5.607 mrad，使用 VQ 为 6.086 mrad。
只换双布局的查询触觉，纯 Query 从 72/72 降到 0/72，Hybrid 仍为 72/72。
Hybrid 只换直接触觉降至 0/72。真机重读与固定读取在四段的配对区间均跨零。

**解释**　优先采用共享连续 AE。触觉经查询可以完成方向选择，直接通路打开后
没有观察到稳定的额外检索收益。用 Query 证明能力，用 Hybrid 对照 Parallel 判断增量。

**局限**　公开三项任务固定，总 batch 随任务数增加。双布局只有三个独立验证几何。
分段边界基于完整示范。所有区间均为描述性结果，未对多重比较作校正。

**下一步**　以当前配置为候选，正式测试和闭环前固定模型遴选与评价规则。
不以注意力变化、离线命中或实际示范的夹爪开度推断操作成功。

## 论文插图

|图|PNG|矢量 PDF|含义|
|---|---|---|---|
|任务数|[预览](results/casr_studies/multitask.png)|[下载](results/casr_studies/multitask.pdf)|表征差距及整轨配对区间|
|表示迁移|[预览](results/casr_studies/transfer.png)|[下载](results/casr_studies/transfer.pdf)|保留或去掉硬量化，以及视频键值干预|
|训练消融|[预览](results/casr_studies/training.png)|[下载](results/casr_studies/training.pdf)|零时刻、共享噪声、交互损失及读法交换|
|查询增量|[预览](results/casr_studies/paths.png)|[下载](results/casr_studies/paths.pdf)|查询和直接触觉通路的独立置换|
|真机子任务|[预览](results/casr_studies/fr3.png)|[下载](results/casr_studies/fr3.pdf)|同机配对的查询与重读效应|

## 表格与口径

|表格|数据和对照|单位及汇总|
|---|---|---|
|[编码器](results/casr_studies/data/encoders.csv)|12 对冻结编码器。共享与单任务分别为 3 对和 9 对|归一化像素和相邻帧差分 MSE、有效码数、占比|
|[多任务](results/casr_studies/data/policies.csv) · [逐种子](results/casr_studies/data/policy_seeds.csv) · [区间](results/casr_studies/data/policies.json)|87 个主实验模型和 6 个探索性模型。每个模型在所含每个任务上独立计分|每任务关节 RMSE 为 mrad，夹爪开度为全开比例。macro 在任务间等权|
|[双布局](results/casr_studies/data/transfer.csv) · [检索干预](results/casr_studies/data/transfer.json)|48 个跨域迁移模型、18 个探索性码心重拟合模型、12 个复用模型|首段 16 步七关节 RMSE 和成对方向命中数。all_mrad 覆盖每条 33 个决策点|
|[通路](results/casr_studies/data/paths.json)|15 个额外拟合，复用已有并联模型|公开任务比较 RMSE 差值，双布局的 excess 为 MSE 增量，单位 mrad²|
|[训练开关](results/casr_studies/data/training.csv) · [干预](results/casr_studies/data/training.json) · [完整统计](results/casr_studies/data/training_full.json)|186 个模型中 27 个复用，159 个新增。与表征迁移分开|三位开关依次为零时刻、组内共享高斯起点、交互损失。图中的 Full 为三项全开|
|[帧边界](results/casr_studies/data/boundaries.csv) · [5090](results/casr_studies/data/fr3.csv) · [H20](results/casr_studies/data/fr3_loop.csv)|每条轨迹每任务一行，含被排除片段及原因。72 个常规与 36 个同机循环对照|CSV 为 mrad。原始关节 RMSE、干预区间和模型摘要分别见 [5090](results/casr_studies/data/fr3.json) 与 [H20](results/casr_studies/data/fr3_loop.json)|

模型名中 1、2、3 表示单个策略负责的任务数，三组都冻结三任务共享编码器。
independent 逐任务拟合表示和策略。specialist 使用各任务的表示和同一策略。
ae 是连续输出，vq 为最近码心，post 为连续 AE 后加码本，pre 为 VQ 取整前，
reference 是冻结的原 FR3 AE。local 表示用双布局训练触觉向量重新拟合码本。
policy_seeds 的 policy 前缀中，0、1、2 对应拉抽屉、硬度分拣和重量分拣，seed 列
单独标记配对训练种子。paths 中的 query 和 direct 表示只交换对应通路的供体。

每个窗口配对四次噪声，先平均生成误差平方，不对动作先求均值。95% 区间按完整轨迹
或几何与训练种子交叉重采样 2,000 次。每个方向配对固定重量、几何、训练种子和采样
起点，只交换布局，预测分别更接近本布局的专家序列才算命中。
真机 gain_pct 为误差下降比例，正值有利。多任务 gap 为 VQ 减 AE，正值有利于 AE。

[汇总文件 SHA-256](results/casr_studies/data/sha256.json) 供无模型机器重绘和核验。
权重、训练数据、传感器帧和逐窗口预测均不入库。
