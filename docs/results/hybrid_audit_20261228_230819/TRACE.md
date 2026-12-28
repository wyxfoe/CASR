# 实现审查与可核验的调用链

基线 `03df6ed`。下文省略脚本目录 `scripts/`，TacMind 训练行号指 `git show 1bb3ada:scripts/train_tacmind.py`。外部 DiT 行号从 `tac-loop/latent-A2A/roboverse_learn/il/` 起算。未执行任何历史干预函数。

## 一次速度计算的真实路径

1. **构造与注入**　`openvitac_readout.py:47–75` → `openvitac_fm.py:100–106` → 外部 `utils/models/flow_net.py:112–179`。普通模型有四个独立条件块，没有额外的可学习槽嵌入。冻结编码器已从策略容器移除。相机特征 64×1024 经过可训练投影，再加相机、时间和 4×4 空间地址，展平顺序为相机、时间、行、列。见 `tacloop/video_memory.py:62–83`。
2. **插入位置**　`train_casr_crossed.py:43–61` 的 `bind` 每次挂临时 forward hook，返回 H + CASR(H,Z,M)，用 finally 移除。全部主任务和双布局四臂用 `block1`，H 已经经过时间、本体条件和第一层动作自注意力，后面还有三层。早期 `input` 与 `openvitac_readout.py:78–101` 把残差加在动作投影后，第一次查询没有显式时间或本体。注入位置改变首次读出可见的信息。两处都只读一次。单次 Parallel 的视频查询对当前 Z 独立，后续积分输入可以间接携带先前触觉。
3. **骨干细节**　外部 `flow_net.py:9–50,64–109,145–179` 和 `policies/dp/models/diffusion/positional_embedding.py:7–19,37–76`。时间正弦嵌入经两层线性及 Mish，与本体投影相加，先后经过两次 SiLU，再产出两组残差门、尺度和位移。块内非仿射 LN 的 ε 为 1e−6。动作自注意力按 64 维头给 Q/K 做 LN 和 RoPE，频率表按总宽 512 构造，再分给八头。MLP 用 tanh 近似 GELU。末端为 LN 和八维输出投影。AdaLN 子块内先置零，外层 `self.apply` 又做 Xavier 初始化。普通 DiT 的末投影和 AdaLN 权重在构造后均非零。独立的 `casr.out` 权重与偏置初始为零，外层起初保持恒等。验收不改门或权重。
4. **循环对照**　`openvitac_readout.py:52–63` 经 `build_policy` 创建 Query-only 循环网络。见 `tacloop/looped_dit.py:80–100,115–149`。H₀ 含槽嵌入，K=4，三块共享。fixed 每轮从 H₀ 重算，refresh 读取当前 H，reuse 才缓存。H₀ 保留计算图，记录用副本可 detach。fixed 和 refresh 的每次规划各读 80 次。普通主任务均为 20 次。

## 四臂路由与梯度

`tacloop/casr.py:29–75,77–102,104–142`。令 h=LNₕ(H)，z=LN_z(Z)，m=LN_m(M)。各 LN 是独立且有仿射参数的 512 维 LayerNorm，ε 为 1e−5。先计算 T=Attn(q_act(h),k_tac(z),v_tac(z))。设 D 表示 dropout，g 表示 tac_gate。

|臂|进入 norm_q 的张量 U|进入 norm_out 的张量 Y|不参与损失的参数量|
|---|---|---|---:|
|Vision|h|V|788,993|
|Parallel|h|V + g D(T)|0|
|Query|h + D(T)|V|1|
|Hybrid|h + D(T)|V + g D(T)|0|

- V=Attn(q_vid(LN_q(U)), k_vid(m), v_vid(m))。所有线性 Q/K/V 带偏置。两次均按 8×64 分头，softmax(QKᵀ/8) 只沿键轴。每头的 16 个动作槽分别读 16 个触觉或 64 个视频 token，再拼接各头。无额外单头输出投影，无 CASR 内 RoPE 或逐头 Q/K 归一化。原生调用无 mask、无因果限制。可选布尔 mask 中 True 表示可用。Vision 也计算 T，随后丢弃。Hybrid 用同一个 T，两个 D 调用分开，实配概率均为 0。SDPA 内也没有随机丢弃。
- 证据 E=out(Y + D(FF(LN_out(Y))))，FF 为 512→1024→512 和精确 GELU。直连在 FF 之前，外层残差仅加一次 H+E。触觉没有直接改写视频 K/V。g 是全局共享、无 sigmoid 或裁剪的单元素参数，初值 1，仅乘直连。融合名是普通属性，严格载入还必须核对配置和实际路由。
- `casr.py:94–102,137–141` 对另算的诊断注意力用 no_grad，对返回的门和查询范数做 detach。用于动作的 SDPA、T、V、g、视频投影和隐状态均保留反传。冻结触觉和视频特征的输入梯度用于检查局部依赖，不回传到原编码器。没有修改输入、遮挡、置换或截断梯度。
- D 恒等时，Hybrid 满足 ∂L/∂T=∂L/∂U + g ∂L/∂Y，∂L/∂g=Σ(T ⊙ ∂L/∂Y)。在原生图上核对两式，并将两项分别反传到同一 Z，核对其和。门值或局部梯度大小不能说明路径对任务成功的贡献。
- `train_fr3_subtasks.py:220–245`、旧 `train_tacmind.py:178–201`、`train_casr_crossed.py:294–319` 都用 fused AdamW 单组全部参数，weight_decay=0.01，峰值学习率 2e−4，前 250 步预热，余弦至 1e−5，裁剪梯度范数 1，置梯度为 None。PyTorch 2.7.0 的 `torch/optim/adamw.py:21–50`、`adam.py:147–156,227–248,840–858` 仅将 grad 非 None 的参数送入更新。已连接的零梯度和没有梯度须区分。前者仍可衰减，后者跳过。这里未构造优化器或执行更新。


## 输入、目标和不同实验

- **FR3 dit02**　`fr3_subtasks.py:25–28,140–143,217–255`，`train_fr3_subtasks.py:49–97,111–130,181–199,239–257`。段内 t=31+8k，历史和 16 个目标都必须在同段。每个相机取 t−30、−20、−10、0。条件为当前 8 维实测量加相对 1、4、8 帧前的差，共 32 维。目标是绝对指令 t+1 至 t+16，当前指令只作参考。调用 `build_model` → `build_readout` 和普通 `bind`。每模型 23,149,577 个参数。离线部署脚本 `fr3_replay_only.py:23–24,80–97,112–124` 只列 Vision、Parallel、Query，不能据此推断 dit02 没训练 Hybrid。
- **TacMind 旧版**　`tacloop/datasets/tacmind.py:84–93,103–109`，`tacmind_features.py:34–50,82–107,172–199`，旧 `train_tacmind.py:33–44,60–95,107–135,162–175,190–212`。20 Hz，帧索引在 0 左填充，视频偏移 −6、−4、−2、0。本体为七关节与两指位置，按相同滞后构成 36 维。目标为 t 至 t+15，前七轴经 scale 与 offset 还原，夹爪保持连续原值。训练硬编码 full，在 64 个槽上直接投影。每模型 23,151,625 个参数，多出的 2,048 个参数来自本体投影。当前 `train_tacmind.py:107–112,167–202` 新增可选视图和专用 AE。部署 `tacmind_worker.py:22–54,69–99` 兼容早期 full，在线只选 seed 0。验收直接走原生 project 和 bind，没有调用任何 donor、替换、遮挡或训练入口。
- **双指**　两者都用 t−31 至 t，连续 AE，每指 8 个 token，64 维内容与时间、手指位置占分离通道，输出 16×512。见 `train_policy.py:47–96`。TacMind 的参考模板和尺度由该任务训练帧校准。FR3 用原 AE 存档。V-JEPA 池化与触觉特征按半精度保存，离线读入转 float。
- **SIM‑14 双布局与 M02**　`train_sim_paths.py:30–36,54–62`，`train_codes_crossed.py:99–109`，`eval_casr_challenge.py:38–43,60–107`。Vision 和 Hybrid 分别来自 paths/crossed 下 vision 和 ae，Parallel 与 Query 复用 crossed/ae 的 block1 权重。M02 在 g100–g111 上复用这些冻结模型。原 Vision 训练使用原始触觉库，M02 对四臂均提供同种子的仿真 AE，Vision 的 T 仍不接输出。另有 `casr_memory.py:26–60,75–103` 的内容重训对照，不能混用其权重。本次仅取该目录保存的原始输入。
- **交接约定**　`collect_casr_crossed.py:22–24`、`openvitac_transfer.py:26`、`casr_crossed_data.py:45–101`。视频物理时刻 228、232、236、240，交接为 510，末帧提前 2.25 s。每布局取可见的预接触视频，两质量共享。同质量两布局首窗的本体和触觉由原建库程序统一，后续窗口按各自轨迹。每场景 33 个决策，60 Hz 指令 +1 至 +16，夹爪除以 0.04。原验证三几何和 M02 十二几何有别。未调用历史交换流程。
- **SIM‑14 公开三任务**　`train_sim_paths.py:26–27,64–72`、`train_sim_codes.py:72–82,123–126,210–239`。共享模型用 32 维本体加三维任务标识，预测未来实测状态。每任务每批 48 窗，普通 FM。该模型的动态检查由特征与梯度探针完成，未计入独立手写前向的 84 份权重。

## 损失、梯度与采样

- `openvitac_fm.py:75–79,115–141`。训练窗的本体与展平的全部目标分开按通道拟合，标准差下限 1e−5。ε 是高斯，τ 为每窗标量，xτ=(1−τ)ε+τx₁。原生损失是 v−(x₁−ε) 在所有样本、16 槽和 8 通道的均方。主任务各 8,000 步，未加显式分支奖励、门稀疏项或交互误差。
- `train_casr_crossed.py:169–210,280–319`。双布局原模型 2,500 步。128 个样本含 64 个交接起点，前 32 个按 8 个四元组共享组内噪声且 τ=0，另 96 个用均匀 τ。对前 32 个的七关节速度误差另加 mean(((e₀₀−e₀₁−e₁₀+e₁₁)/4)²)。验收只在 g100 的一组真实交接输入上按原函数核对该项，没有构造训练批次。
- `openvitac_fm.py:131–141` 的 inference_mode 中点法从独立高斯 x 起步，Δ 取相邻 linspace 时点之差。计算 h=x+Δv(x,t)/2，再算 x←x+Δv(h,t+Δ/2)。终点一次性逆标准化。每次速度都重新投影当前动作，没有把真实目标、上次动作块或固定首轮隐状态当采样起点。训练损失的 xτ 则含真实标签。
- `eval_policy.py:52–55,99–109`、`train_fr3_subtasks.py:83–85`、旧 `train_tacmind.py:33–35,93`。FR3 键含 ep 字符串和时刻，TacMind 多任务名并用整数轨迹号。sample 的 draw 0–3 与独立 flow 流分开。双布局历史 eval_noise 使用设备本地生成器，CPU 种子相同不能担保得到同一 CUDA 噪声，CPU 组不计算该项。下方单列原生 GPU 复核。

## 主审复核

### 从构造到部署

- [模型工厂](../../../scripts/openvitac_readout.py#L47)用配置选择融合方式。[策略绑定](../../../scripts/train_casr_crossed.py#L43)在 `query=None` 时直接调用真实 `casr(h,z,mem)`。历史 [path_readout](../../../scripts/eval_openvitac_retrieval.py#L78) 仅在显式提供另一路触觉时安装 `norm_q` 前置钩子。本次运行没有走这个分支。旧的 [M02 加载器](../../../scripts/eval_casr_challenge.py#L38) 与 [只读复核](../../../scripts/diagnostics/hybrid_audit/verify_m02.py)按模式定位原权重。
- [TacMind Worker](../../../scripts/tacmind_worker.py#L69)按任务和策略校验 plan，载入 36 维模型，读取任务自己的 rest、scale 和归一化。状态为 9×9，双视角为 4×2×256×256×3，触觉为 32×2×28×16。[readout](../../../scripts/train_tacmind.py#L107)在普通骨干绑定 block1。在线随机键使用场景号和控制步，离线使用轨迹号和标注帧。本次只静态检查部署代码，未发起在线推理或复现环境动力学。
- [数值还原](../../../scripts/diagnostics/hybrid_audit/run_probe.py#L29)先校验清单、源码、训练归一化、权重和模式，检查 dtype、有穷性和 strict load，再取得原生读出。35 维共享模型把本体标准化后才补任务标识。每个模型的参数量、种子、配置、原训练设备、策略路径及哈希见[权重清单](data/policies.csv)。使用同一种子内的原生 AE。共享三任务的 Vision 按原 `none` 输入构造，触觉计算没有进入损失。
- [特征探针](../../../scripts/diagnostics/hybrid_audit/features/probe.py#L40)逐次捕获两个真实 SDPA，确认 Q/K/V 的存储来源和 8×64 的头排列。只有注意力权重由实际 Q/K 独立重算。先逐头、逐动作位计算熵，取指数后再平均。见[特征字典](data/b_fields.csv)和[主任务检查](data/b_checks.json)。各角色的原始统计与主报告等权轨迹汇总可能因窗口数不同而有细微差别。

### 梯度分解的独立性

1. [梯度探针](../../../scripts/diagnostics/hybrid_audit/gradients/probe.py#L92)捕获 `norm_q` 和 `norm_out` 的输入。每个窗口独立，先对各窗口损失之和求中间张量梯度，保留样本轴。直接从原图读取 $T$ 的总梯度，检验与两条向量之和一致。没有把两个训练完成的不同模型的梯度相减。
2. 对任意单个仿射映射，令输入 $X$ 的每行代表一个槽，追加常数 1 得 $\bar X$。若两路输出伴随量为 $A,B$，权重和偏置梯度的内积等于 $\langle A^\top\bar X,B^\top\bar X\rangle_F=\langle AB^\top,\bar X\bar X^\top\rangle_F$。逐样本用此恒等式计算投影参数内积，避免将不同窗口的向量提前相加。见 [Gram 计算](../../../scripts/diagnostics/hybrid_audit/gradients/probe.py#L262)。
3. [另一路直接求导](../../../scripts/diagnostics/hybrid_audit/batch_vjp.py#L16)对选定训练窗或验证窗的**平均损失**求实际参数张量梯度，逐项与同一张图上两条通路的向量和比较。`norm_z` 另列，未拼入三投影。单窗方向和批方向的分母不同。仅在两向量长度均非零时计算夹角。
4. [损失分项](../../../scripts/diagnostics/hybrid_audit/gradients/probe.py#L197)按关节 7/8、夹爪 1/8 复原 FM 均方损失。每个输出位置单独求导后，16 个梯度的平均应还原全块梯度。逐窗最大相对残差分别为 $2.64\times10^{-8}$（读出加法）、$2.04\times10^{-4}$（投影加法）、$2.60\times10^{-4}$（分项组合）、$3.65\times10^{-6}$（位置平均）。预设检查界限为读出 $2\times10^{-6}$、其余 $5\times10^{-4}$。[汇总](data/checks.json) · [独立检查](data/crosscheck.json)
5. 两个探针分别按 192 和 80 分批。使用同一批数据时，主任务小样本 FM 损失一致。正式网格交集上，分批数值差最大 $1.23\times10^{-5}$，逐项通过 `rtol=2e-4, atol=8e-6`。四臂未启用通路的梯度范数为零，对应两路夹角无定义。[按模型核验](data/checkpoints.csv) · [CPU 独立核验](data/a_models.csv) · [梯度探针记录](data/c_checks.json)

### 复现的边界

- `A_code` 的累计检查包含独立手写计算和原始样本。原生损失路径、物理预测误差、单次速度的局部导数三者分开记录。CPU 比较了 72 个 FR3 / TacMind 模型的 2,304 个动作块，各 8 窗 × 4 噪声。GPU 在原批大小下对这 72 个模型各比较 draw 0 的前 16 块，1,152/1,152 块均与归档逐值一致。详见 [CPU 回放](data/a_replay.csv)、[GPU 逐组合记录](data/checkpoints.csv)。
- 原始 RTX 5090 的 SIM‑14 双布局每模型 12 起点、共享模型每任务每模型 16 个参考块误差为零。M02 在同设备恢复原观测打包和冻结编码，12 个模型 × 48 个正常决策的 draw 0 均与归档相同。[回放](data/m02_native.csv) · [传感器比对](data/m02_sensors.json)
- 上述核验没有调用仿真、复跑历史置换、更新参数或断开用于动作的计算图。无法凭终点权重对训练早期或历史闭环中的每一个输入逐步作证。[复算说明](REPRODUCE.md)列出方法限制及未达逐值一致的中间尝试。

## 门的权重衰减能解释多少

从 `tac_gate=1` 和原优化器计划可直接计算衰减项的乘积，不执行任何优化步骤。每步学习率为 $\eta_i$，单看衰减得到 $\prod_i(1-0.01\eta_i)$。按 250 步预热与余弦计划，8,000 步为 0.991648，2,500 步为 0.997391。即使 8,000 步始终用峰值学习率，该项仍为 0.984127。主任务 Hybrid 的九个实际门值为 0.90385–0.95294，全部低于该下界。门的下降不能仅由权重衰减解释。这是对优化器代数的核对，无法从末值恢复梯度的具体时间序列。梯度为 None 的未用门不会执行该衰减。

```python
from math import cos, pi, prod

for steps in (8000, 2500):
    def rate(step):
        frac = max(0, (step - 250) / (steps - 250))
        return 2e-4 * min(1, step / 250) * (0.05 + 0.95 * (1 + cos(pi * frac)) / 2)

    print(steps, prod(1 - 0.01 * rate(i) for i in range(1, steps + 1)))
```
