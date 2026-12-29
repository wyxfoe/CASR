# 架构（以真实代码为准）

## 2026-12-29 · Adaptive 开发批次

[单次速度评估](results/adaptive_20261229_013742/FORWARD.md) · [十种模式与参数](results/adaptive_20261229_013742/MODEL.md) · [训练及部署入口](results/adaptive_20261229_013742/REPRODUCE.md)

`build_policy` 只有在显式传入 `architecture="adaptive_v1"` 时才构造本批模型。冻结的视频与触觉编码器在一次规划中各自生成所需表示。普通四层 FM-DiT 的第一个块输出 16 个动作隐状态，随后加入一次感知增量。余下三块和速度头输出 16×8 的速度。显式中点法 10 步，共 20 次速度评估。每次速度评估按当前候选动作重新计算查询和门。动作位置、积分流时间与实际控制步是三个不同维度。

两路视觉输入共用冻结的 V-JEPA 2 权重。每个相机最新帧重复 4 次编码，经过时空池化后两路合计 32 个当前 token。历史只取早于当前的 16 个位置，帧龄为 31、29、…、1，合计 64 个历史 token。两次编码在输入图像上分开。双指 32 帧触觉含当前，连续 Temporal AE 产生 16 个时序 token，直接反馈还能读取时间卷积前的当帧双指特征。S3 本体用当前状态，Recog 07 为 9 维，UniVTAC 与 FR3 为 8 维。

当前视觉读出 C 直接进入动作更新，同时参与触觉与历史查询。V 使用当前和历史视觉。D 加入触觉直接反馈。NF 仅用触觉修正历史查询。Full 同时开启两条独立触觉读出。DPX 保留相同参数，把第二份读出直接加在受历史门和可用掩码控制的分支内。每个样本在不存在过去帧时屏蔽整个历史项，因此 NF 的首个动作块没有触觉通路。预抓持后的 UniVTAC 也遵守此掩码。

旧配置、旧 Query 和本批 NF 的输入定义有差异。旧模型仍按原配置加载。对要求逐字节源码相同的封存复算，使用对应旧修订与当时的证据目录。

**OpenViTac 独立路径**　见 `scripts/train_openvitac.py`、`openvitac_fm.py`、
`openvitac_features.py`、`openvitac_readout.py`。普通骨干直接调用相邻
`tac-loop/latent-A2A` 的四层 FlowTransformer。第一组使用 32 维标准化本体历史。
第二组在本体后拼接双视角、双指的共 16 个训练集主成分，视觉对照将触觉位置置零。
第三组回到 32 维本体，读出直接使用双相机各 2 个时间槽、每槽 4×4 空间的 64 个视频
token 和两指共 16 个触觉 token。普通骨干的 CASR 残差挂在输入投影后，每次前向后移除
钩子。循环组经现有 `build_policy` 获取原生速度网络，直接接收标准化的仿真条件，
不调用 FR3 的偏航角转换。[SIM-06](EXPERIMENTS.md#sim-06) 复用现有 `CASR` 的并联分支。
在固定同一次前向的动作隐状态、视频时，`parallel` 的触觉只经门控残差进入读出。
`hybrid` 保留该残差并允许触觉进入视频查询。两者已在三个任务上各完成三个训练种子。
后续积分步的动作输入可能受前一步影响，单次前向的独立性不能外推到整条采样轨迹。

### 普通 FM-DiT 的初始动作与查询位置

`scripts/openvitac_fm.py` 使用直线流匹配。ε 是 16×8 个独立标准高斯数，τ 在 [0,1]
均匀抽取。训练用 xτ = (1−τ)ε + τx₁，速度目标为 x₁−ε。SIM-01 至 SIM-09 的 x₁
为标准化未来 16 帧实测状态。使用 10 步中点积分，每次规划调用速度网络 20 次。
离线四次抽样分别使用种子 0–3，同一窗口跨臂配对。物理回合从种子 0 建立随机流，
每次重规划连续抽取新噪声。没有前一动作热启动。

SIM-07 的初始动作隐状态 H = input_proj(xτ)，形状为 16×512，每次调用都重新计算。
第一次读取时 H 只由噪声和投影决定。用归一化 H 对触觉 token 做交叉注意力得到 T。
Parallel 查询为 LN(LN(H))，Hybrid 为 LN(LN(H) + T)。两者均将视频读出与门控 T
相加，经过同一前馈层和输出投影后加回 H。随后四层 AdaLN 块使用时间与 32 维本体条件。
本体含当前 8 维状态与相对 1、4、8 帧前的差。普通骨干没有独立初始动作提议或可学习
槽位向量。Looped 对照使用 `in_proj(xτ) + slot_emb`，fixed 在同一次速度调用内固定查询来源。
该差别决定了在第一个条件块后读取时，可在首次查询前引入状态与时间而不增加参数。

### 双布局任务的动作表示

`scripts/train_casr_crossed.py` 沿用上述四层骨干、CASR、32 维本体和 16×8 高斯起点。
`input` 对当前动作直接投影，`block1` 先让第一层读取本体和时间条件。两者每次速度
调用都只查一次视频，均为 23,149,577 个参数。Vision 关闭所有触觉，Query 只保留
通过视频键权重传递触觉的路径。输入时机不改变生成步数、模型规模或时间方向。

新增训练条件 `factorial` 中，每批 128 个样本含 64 个交接时刻和 64 个后续窗口。
交接样本中 32 个按几何各取四种组合，在 τ=0 共用组内噪声。另 96 个样本照常取均匀 τ。
训练目标为原速度均方误差加上配对样本七关节交互分量的均方。配对仅改变训练过程。
验证同几何同窗口共用噪声，初始动作不含目标盘、质量、当前指令或未来动作。
每次速度调用的初始隐状态由当前动作重新生成。各训练方案的积分器完全相同。

### 多任务仿真与真机子任务

SIM-13 的默认配对对照和 FR3-01 的普通策略都在第一个时间及本体条件块后读一次
视频。共享策略把 32 维历史和三维任务指示拼成 35 维。每个公开任务都用其训练
统计量标准化，再在同一更新中各取 48 个窗口。四个真机片段各自训练，只有 32 维
本体历史。两条路径都保留 64 个相机、时刻与空间位置可区分的视频 token，
以及双指各 8 个触觉 token。十步中点积分的每次速度调用都重新投影当前动作。
Looped 仅作对照，K=4。fixed 每轮均用 H₀ 重新计算，refresh 每轮使用更新的隐状态。
reuse 才实际缓存首轮读出，在评估时与 fixed 数值等价。
三任务主干参数量 23,151,113，32 维条件版本 23,149,577，32 维循环对照 18,042,889。

触觉表示的实验只切换现有 CNN 和时序 AE 的输出。编码器接收两指 32 帧灰度，
在空间上降至 28×16，逐帧提取 64 维特征，再按 4 帧一步编码至每指 8 个向量。
AE 没有 KL 损失。VQ-VAE 使用 64 个 EMA 码向量，承诺项系数 0.25。
两者从同一预热状态和优化器出发，使用相同的像素和一阶时间差分损失。
每个输出保留 64 维内容，加上分开存放的时间和手指编码，扩展至 512 维。
策略接收离散选择后的向量，不接收整数编号，也不量化动作或视频。

|表示|训练编码器|送入动作侧的内容|
|---|---|---|
|AE|仿真连续|未取整的隐向量|
|post|同一 AE|按仿真训练隐向量离线拟合的最近码心|
|pre|仿真 VQ-VAE|该编码器在最近邻搜索前的向量|
|VQ|同一 VQ-VAE|EMA 码心|
|reference|原 FR3 连续 AE|只替换训练集校准参数|

双布局迁移沿用该任务的训练集触觉校准。探索性 `local_ae` 与 `local_vq` 各以
双布局训练集向量重新拟合码心，CNN 和时序卷积保持不变。所有表示对照都重新
训练相同的动作策略。仅通路干预保留同一动作权重。

## 早期 FR3 整轨路径

追踪路径：`scripts/train_policy.py` → `tacloop/policy.py` → `tacloop/looped_dit.py`
→ `tacloop/casr.py` → `tacloop/video_memory.py` / `tactile_tokenizer.py`。

## 1. 数据样本

`tacloop/data.py` 的 `EpisodeDataset.sample` 返回下列字段。

| 字段 | shape | 说明 |
|---|---|---|
| `tactile` | (2, 32, 224, 128) float | 双指灰度历史，/255 |
| `proprio` | (15,) | state[8] + pose[6] + grip[1] |
| `action` | (16, 8) | `action[t+1 : t+17]`，绝对关节目标 |
| `action_now` | (8,) | `action[t]`，hold 基线用 |

`camera_window` 返回 (2, 32, 3, 256, 256) 的双视角历史。

## 2. 预处理与归一化

`tacloop/normalization.py`：`proprio_features` 把 pose[3]（偏航角，±π 跳变）换成
sin/cos，15 → 16 维；随后按训练集均值/方差做 z-score（std 下限 1e-3）。
动作同样做 z-score，采样结束后一次性逆归一化回原始单位。
统计量存在 checkpoint 的 `norm` 字段，缺失时报错。`fit_normalization` 按 174 条训练轨迹的
原始帧计算，`--episodes-train 8` 只限制策略训练批次，不会缩小统计集。
策略不接收 `action_now`，也没有直接输入历史关节状态。

## 3. 触觉编码器（冻结）

`FrozenTactileTokenizer`（`scripts/train_policy.py`）：
触觉先做 8× 空间均值池化到 28×16，减去训练集参考模板 `rest` 并除以 `scale`，
每帧经 2D 卷积网络编码，再由 `vq.encoder` 的两层 Conv1d 和 ReLU 压到每指 8 个 token。
连续 AE 模式（`no_vq=True`）跳过码本量化。零填充并加手指、时间位置编码后得到 (16, 512)。
`rest` 是训练帧均值，含接触帧。

## 4. 视频记忆

`tacloop/video_memory.py`：
`encode_pooled(cams)` 冻结、`no_grad`，V-JEPA 2 ViT-L 输出 16 时间槽 × 256 空间 token，
空间池化到 4×4 → 每相机 256 token，两相机 512 token，维度 1024。
`project(tok)` 可训练：Linear(1024→512) + 相机/时间/空间三组嵌入，输出 (B, 512, 512)。

默认由 `encode_conditioning` 在线编码。FIT-01 使用可选 `--frozen-batch-cache 600`。
同一进程按有序的整批 `(episode, t)` 键复用冻结触觉 token 和投影前的 V-JEPA 池化特征。
不改编码精度、样本顺序和批次形状。命中后每次仍调用 `video.project`，投影与三组嵌入
继续接收梯度。该选项默认关闭，缓存占设备显存，不写入 checkpoint。推理诊断独立逐窗编码。

## 5. CASR（`tacloop/casr.py`）

```text
hn = LN(H)
C_h = Attn(q_act(hn), k_tac(LN(Z)), v_tac(LN(Z)))
Q   = LN(hn + C_h)          # fusion ∈ {query, hybrid}
C_v = Attn(q_vid(Q), k_vid(LN(M)), v_vid(LN(M)))
y   = C_v + gate * C_h      # fusion ∈ {parallel, hybrid}
y   = y + FFN(LN(y))
out = Linear(y)                     # out 零初始化
```

`fusion`：
- `vision` 计算 C_h 后丢弃，Q = LN(hn)，触觉对动作的影响严格为 0（已验证）。
- `parallel` 在本次读取时取 Q = LN(hn)，仅在输出端加残差。后续 refresh 仍可间接受到影响。
- `query`：触觉进查询，无残差。
- `hybrid`：两者都有。

四臂策略本体各 17,499,657 个可训练参数，视频头另有 542,208 个，
manifest 记录的可训练总数各为 18,041,865。`vision` 臂中触觉投影 788,993 个参数拿不到梯度，
这是为了让参数量对齐而刻意保留的。

## 6. Looped DiT（`tacloop/looped_dit.py`）

```text
h0 = in_proj(x_tau) + slot_emb[:16]
h  = h0
t_emb = time_mlp(τ) + cond_proj(state)
for k in range(K):
    qh = h0 if read_mode == "fixed" else h
    c  = casr(qh, Z, M)
    h  = h + c
    for blk in shared_blocks: h = blk(h, t_emb, k)
v  = out_proj(LN(h))        # out_proj 零初始化
```

`read_mode`：
- `fixed`：每轮都用 H0 构造查询（不 detach），因此读到的证据不变。
- `refresh`：用上一轮更新后的 H，证据逐轮变化。
- `reuse`：只在第一轮真读，之后复用；eval 且无 dropout 时与 `fixed` 数值等价（差 0.0）。

三层时间概念必须区分：观测历史（32 帧）、Transformer 循环 K（权重共享的重复次数）、
flow ODE 步数（`nfe`，中点法每步 2 次网络调用，nfe=10 → 20 次）。
K=4 时 fixed 和 refresh 生成一次动作块共做 4×20=80 次读取。fixed 的 H0 只在单次速度场
计算内固定，每次 ODE 调用都会重新计算。reuse 每次速度场计算只读一次，共 20 次。

## 7. 推理

`VisuoTactileFlowPolicy.sample`：从标准高斯噪声出发，中点积分 nfe 步，
最后一次性 `raw_action` 逆归一化。评估脚本传入由窗口身份派生的固定 `latent`，
因此不同 checkpoint 在同一窗口上使用完全相同的噪声。

注意：`policy.forward` 在 eval 分支用的是零初始化起点，没有任何评估路径使用它；
`scripts/check_roundtrip.py` 用 `shape=x_tau`（含 GT），只用于确定性检查，不可当作预测结果。

## 8. 训练

损失是标准化动作空间上的 flow matching MSE：`x_τ=(1-τ)x0+τx1`，目标 `x1-x0`。
K 与 nfe 独立。本轮 K=4，3 个块共享使用 4 轮。代码在乘积不等于 12 时使用
`max(1, 12 // n_loops)`，对不能整除 12 的循环数不保证等效深度为 12。

## 9. 尚未实现（Proposed，不属于当前架构）

- relative action prediction（若以 `A[t]` 作锚点，须先核实推理时能否得到当前指令）。
- 触觉 tokenizer 的力/滑移监督。
- 自适应循环深度。
- 多任务 / 跨传感器训练。
