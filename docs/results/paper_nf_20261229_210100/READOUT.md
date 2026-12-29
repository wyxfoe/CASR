# NF 的实际计算与记录口径

[模型工厂与观测字段](../../../scripts/adaptive_policy.py#L46-L123) · [四层骨干的注入位置](../../../scripts/train_casr_crossed.py#L43-L63) · [读出实装](../../../tacloop/adaptive_readout.py#L81-L176) · [原版张量定义](../adaptive_20261229_013742/MODEL.md) · [噪声与前向图](../adaptive_20261229_013742/FORWARD.md)

## 共享部分

四个内部方法使用 S3 当前本体。Recog 07 为 9 维，UniVTAC 为 8 维。每个请求以任务、场景、控制步和原有噪声编号确定一个 $16\times8$ 的标准高斯样本。十步中点法在流时间 $\tau=0,0.05,\ldots,0.95$ 调用速度场二十次。每次调用都在第一个 DiT 条件块之后做一次读出并保留外侧动作残差。一次规划内固定感知记忆，动作查询随槽位和流时间更新。未加入跨请求隐状态。

| 输入 | 实际来源和形状 |
|---|---|
| 当前视觉 $M_0$ | 最新双视角分别重复四帧，冻结 V-JEPA 2 提取。每相机两个时间槽求均值，形成 $2\times1\times4\times4=32$ 个 token。 |
| 严格过去 $M_-$ | $t-31,t-29,\ldots,t-1$，每相机八个时间槽按四槽一组求均值，$2\times2\times4\times4=64$ 个 token。历史不足用首帧填充，另记录原始有效长度。 |
| 触觉 $Z$ | 从 $t-31$ 到 $t$ 的双指输入，经冻结连续 Temporal AE 生成每指八个时间 token。直接通路还读取时间卷积前的双指当前特征 $E_L,E_R$。 |
| 动作 $H$ | $16\times512$。Recog 07 每次执行前 4 步、20 Hz。UniVTAC 每次执行前 8 步、60 Hz。 |

$t$ 是物理控制时刻，$h$ 是动作块内位置，$\tau$ 是流时间。Recog 07 的 31 步历史约 1.55 秒，UniVTAC 约 0.52 秒。当前双视角与历史独立编码。模型看不到物体真值、目标槽位或环境得分。

## 查询和融合

用帽号表示相应输入经其 LayerNorm。各注意力各有 Q/K/V 线性层，8 头、每头 64 维，注意力在记忆维做 softmax，缩放 $1/8$。各头拼接后直接输出。

$$
\begin{aligned}
 C &= \mathrm{Attn}_{cur}(\widehat H,\widehat M_0), &
 X &= \mathrm{LN}_x(H+C),\\
 F &= \mathrm{Attn}_{f}(X,\widehat Z)+W_e[E_L,E_R]+b_e, &
 U &= \mathrm{Attn}_{q}(X,\widehat Z),\\
 R(S)&=\mathrm{Attn}_{hist}(\mathrm{LN}_q(S),\widehat M_-),&
 b&=\mathbf 1[\ell_{past}>0].
\end{aligned}
$$

| 模式 | 历史查询归一化前的输入 $S$ | 融合量 $Y$ | Recog 07 活跃策略参数 |
|---|---|---|---:|
| V | $X$ | $C+b\,g_h R(X)$ | 23,203,977 |
| D | $X$ | $C+g_f F+b\,g_h R(X)$ | 24,190,218 |
| NF | $X+g_q U$ | $C+b\,g_h R(X+g_q U)$ | 24,124,170 |
| Full | $X+g_q U$ | $C+g_f F+b\,g_h R(X+g_q U)$ | 25,109,387 |

$$
 H'=H+\mathrm{Linear}_{out}\!\left(Y+\mathrm{FFN}\big(\mathrm{LN}_{out}(Y)\big)\right).
$$

每个动态门输出每个动作位置的一个 sigmoid 标量。历史门看归一化动作及当前视觉 token 的均值。查询门和直接门另看两指各自的时间均值。Full 使用两个参数独立的触觉读出。NF 没有直接反馈分支，也不读取瞬时特征。$b=0$ 时实现先消除无效历史，再屏蔽整项历史残差。因而不能用首个请求的跨模型动作差解释触觉通路的作用。

参数来自 [模型清单](tables/checkpoint_manifest.csv)，只含参与策略计算的可训练参数，不包含冻结感知骨干。旧 Query、当前 NF、去历史输入的 NH 和外部 DP 各有独立身份。DPX 把查询修正移到读取之后，仍属于内部 FM 系列。

## 外部执行口径

- [Recog 07 ACT-Tactile](../../../scripts/paper_nf/A/README.md) 沿用四路原图、本体、原训练统计、零潜变量、绝对专家指令 $A[t]$、16 步预测与前 4 步执行。原环境为 100 Hz 物理、20 Hz 控制，最长 552 步。记录层与策略输入分离。旧 s0 的观测缺口单列。
- [UniVTAC 既有 VT](../vt_baselines_20261228_173154/README.md) 使用双视角、两个独立指尖图像流及 8 维当前本体。ACT 取单时刻，DP 取相邻两帧。训练目标为下一步实测状态。ACT 输出索引 0 及 DP 输出索引 1 均对应 $q[t+1]$，分别执行 $[0,8)$ 与 $[1,9)$。DP 沿用 DDIM 20 步。
- [外部九份权重和协议](external/checkpoint_manifest.csv) 中包含四个 RGB 参考。它们与五个 VT 模型分组，不能当作视触觉模型。独立核对训练窗口、权重、归一化和部署版本的摘要见 [复核表](audit/weights.csv)。

## 诊断证据的上限

六个已执行请求的输入、噪声、原始动作和门均匹配后，才用真实投影后的 Q/K/V 旁路复算。图按相机、时间槽和 $4\times4$ 空间格显示。V-JEPA 2 特征已有上下文混合，单格高权重无法定位到单个像素或某一原始帧。注意力随动作槽变化反映条件读出的变化。本轮没有单独隔离动作引导对成功率的作用。[逐请求说明](attention/summary/README.md) · [逐头汇总](attention/heads/issued_by_head.csv)
