# 架构（以真实代码为准）

追踪路径：`scripts/train_policy.py` → `tacloop/policy.py` → `tacloop/looped_dit.py`
→ `tacloop/casr.py` → `tacloop/video_memory.py` / `tactile_tokenizer.py`。

## 1. 数据样本

`EpisodeDataset.sample`（`tacloop/data.py:142`）返回：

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
统计量存在 checkpoint 的 `norm` 字段；旧格式 checkpoint 会显式报错而不是静默加载。

## 3. 触觉编码器（冻结）

`FrozenTactileTokenizer`（`scripts/train_policy.py`）：
触觉先做 8× 空间均值池化到 28×16，减去训练集参考模板 `rest` 并除以 `scale`，
经 Conv1d encoder 压到每指 8 个 token，零填充 + 手指/时间位置编码 → (16, 512)。
连续 AE 模式（`no_vq=True`）只用 `vq.encoder` 做一次线性投影，不做量化。

## 4. 视频记忆

`tacloop/video_memory.py`：
`encode_pooled(cams)` 冻结、`no_grad`，V-JEPA 2 ViT-L 输出 16 时间槽 × 256 空间 token，
空间池化到 4×4 → 每相机 256 token，两相机 512 token，维度 1024。
`project(tok)` 可训练：Linear(1024→512) + 相机/时间/空间三组嵌入，输出 (B, 512, 512)。

## 5. CASR（`tacloop/casr.py`）

```text
hn = LN(H)
C_h = Attn(q_act(hn), k_tac(LN(Z)), v_tac(LN(Z)))
Q   = LN(hn + C_h)          # fusion ∈ {query, hybrid}
C_v = Attn(q_vid(Q), k_vid(LN(M)), v_vid(LN(M)))
y   = C_v + gate * C_h      # fusion ∈ {parallel, hybrid}
y   = y + FFN(y); out = Linear(y)   # out 零初始化
```

`fusion`：
- `vision`：不算 C_h 进入输出，Q = LN(hn) → 触觉对动作的影响严格为 0（已验证）。
- `parallel`：Q = LN(hn)，只在输出端加残差 → 不改变视频注意力图（已验证）。
- `query`：触觉进查询，无残差。
- `hybrid`：两者都有。

四条臂参数量完全相同（17,499,657）；`vision` 臂中触觉投影 788,993 个参数拿不到梯度，
这是为了让参数量对齐而刻意保留的。

## 6. Looped DiT（`tacloop/looped_dit.py`）

```text
h  = in_proj(x_tau) + slot_emb[:16]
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
K=4 时一次动作块生成共 4×20=80 次读取同一份观测。

## 7. 推理

`VisuoTactileFlowPolicy.sample`：从标准高斯噪声出发，中点积分 nfe 步，
最后一次性 `raw_action` 逆归一化。评估脚本传入由窗口身份派生的固定 `latent`，
因此不同 checkpoint 在同一窗口上使用完全相同的噪声。

注意：`policy.forward` 在 eval 分支用的是零初始化起点，没有任何评估路径使用它；
`scripts/check_roundtrip.py` 用 `shape=x_tau`（含 GT），只用于确定性检查，不可当作预测结果。

## 8. 训练

损失是标准化动作空间上的 flow matching MSE：`x_τ=(1-τ)x0+τx1`，目标 `x1-x0`。
K 与 nfe 独立；`num_blocks*n_loops` 不等于 12 时会自动调整 block 数，保证等效深度 12。

## 9. 尚未实现（Proposed，不属于当前架构）

- relative action prediction（`ΔA[t+h] = A[t+h] - A[t]`，统一参考状态）。
- 触觉 tokenizer 的力/滑移监督。
- 自适应循环深度。
- 多任务 / 跨传感器训练。
