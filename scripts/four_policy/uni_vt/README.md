# UniVTAC Texture Sorting 的 ACT-VT 和 DP-VT

本目录仅适用于 `grasp_classify`。训练和在线加载白名单为 `act_s1`、`act_s2`、`diffusion_s1`、`diffusion_s2`。种子 0 只读复用已归档的两份四图像模型和十个终局。所有 GPU 调用、锁、租约、传输与环境执行由主控管理。下列入口都不派发下一项。

## 原始输入与执行

- 使用旧 VT 缓存的 `images.npy`、`frames.npz`、`manifest.json`。其摘要绑定 16 条训练、2 条验证、515 和 65 个窗口，统计仅用 755 对训练帧。原生缓存中的 `data.order_sha256` 描述历史 s0。新种子的实际顺序见顶层 `order_sha256` 和 `order.npy`。
- `train_univtac_vt.batch` 生成原生损失输入。`vt_baselines.models.build` 内的 ACT 对两路 RGB 使用共享 ResNet-18，左右指各有独立副本。DP 用同一个编码器处理每路图像，由有序相机和历史特征构造 U-Net 条件。
- 每个决策输入头部、腕部、左指和右指的 RGB 原图。沿用 `univtac_vt_data.resize` 和 `observation`，按 INTER_AREA 缩至 256²，保留原通道。状态为七轴弧度和第一指米数，进入模型时第一指除以 0.04。
- ACT 观测 `t`，标签从 `q[t+1]` 开始。DP 观测 `max(t-1,0), t`，首帧重复，首窗屏蔽槽 0 的过去动作。其他窗口从 `q[t]` 开始。输出用 `vt_baselines.models.block` 得到全部 16 槽。ACT 取零潜变量。DP 原生 100 步扩散，20 步 DDIM，关闭裁剪。每次请求只调用一次，噪声键沿用 `0/grasp_classify/{scene}/{t}/rgb_dev` 的 SHA256 前四字节小端整数，独立于训练种子。
- 原生 `check_reply` 将第一指换回米并取 ACT 的 `[0,8)` 或 DP 的 `[1,9)`。下游直接使用返回的前缀。首帧与重规划按 60 Hz 的实际控制步编号，物理频率为 120 Hz。

## 已有证据的 CPU 核对

`SRC` 为源码根，`UNI` 为旧批次 `vt_baselines_20261228_173154/uni`，`OUT` 为私有空闲输出父目录。以下路径用绝对路径传入。原始回执与论文包校验均不需要 LeRobot、Isaac 或任何策略前向。

```bash
export PYTHONPATH="$SRC/scripts:$SRC" CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
"$PY" -m four_policy.uni_vt.audit --uni "$UNI" --results "$SRC/docs/results" --out "$OUT/s0"
"$PY" -m pytest -q -p no:cacheprovider --basetemp="$OUT/unit" "$SRC/tests/four_policy/uni_vt"
```

`audit` 对照封存的训练回执、归一化张量、模型通路和历史验证日志。按原记录依次核对每张无损图、每次模型输入和噪声、实发前缀、物理控制器及官方终局。外部台账中的十个 VT 回合已包含于总表。产物为 `summary.json`、`episodes.csv`、`requests.csv` 和哈希清单 `READY`。

## 主控的单模型入口

H200 上优先使用主控单键脚本。以下展示其内部调用形式。主控指定 `CASR_GIT_REVISION`、`CASR_ARCHIVE`、单个已租赁 GPU 和已核实的离线 `TORCH_HOME`。训练解释器与 LeRobot 源码沿用原生 `pi01` 环境。`RUN` 是本批次根，`CACHE` 是对应主机上的旧 VT 缓存根。以下 GPU 命令使用独立于 CPU 复算的进程环境。

```bash
export PYTHONPATH="$SRC/scripts:$SRC:$LEROBOT" OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
"$PY" -u -m four_policy.uni_vt.train --root "$RUN" --cache "$CACHE" \
    --method "$METHOD" --seed "$SEED" --phase "$PHASE"
```

| PHASE | 行为 |
|---|---|
| check | 对实际首批做零更新的梯度、逆变换、调度器及重载检查。重建初始化和采样序列，再核对回执。 |
| train | 从未占用的键开始。已有预检则绑定并复核，缺失则先预检。仅在重建网络与训练随机流后进入 8,000 次更新。 |
| resume | 恢复同一执行快照的最新完整检查点。损坏或缺失时拒绝自动从头启动。 |
| validate | 仅对已有 trained.json 的终步权重运行原生验证。 |

使用原生 BF16、AdamW、批量 128、梯度范数上限 10。DP 的部署 EMA 在训练前建立，每次更新后按原公式插值。采样器为独立的 CUDA Generator，种子为 `1000 + seed`，每步一次有放回抽取。每 2,000 步发布不可变的 `resume/step_*.pt`，保存模型、优化器、适用的调度器与 EMA、Python、NumPy、PyTorch CPU 和 CUDA 随机状态、采样器、序列游标和已完成的损失。首个完整断点之前发生中断须交由主控核查。原始日志在 `resume/attempt_*.jsonl`，终步汇总在 `progress.jsonl`。

## L20 的单模型无闭环核对

将 `$RUN/train/grasp_classify/${METHOD}_s${SEED}/` 根下的整套终步文件复制到 `FOLDER`，保留所有文件名。`resume/` 只供训练恢复。预检入口需要训练环境的 PyTorch、diffusers、LeRobot 源码和同一缓存。部署快照可与训练快照不同，核对实际训练入口及共享源码哈希。

```bash
"$PY" -u -m four_policy.uni_vt.worker --folder "$FOLDER" --cache "$CACHE" \
    --method "$METHOD" --seed "$SEED" --out "$REPORT"
```

固定读取验证示范 83 的 t=0、1、8，分别检查首帧、相邻帧及第一次重规划。加载新训练权重并与 H200 的 `val.npz` 对齐，原容差 `atol=1e-5, rtol=1e-4` 作用于各输出元素。保存输入、参考输出和本次输出哈希，以及全 16 槽和执行 8 槽的最大差。关节以 mrad 报告，首指以米报告。超限保留失败回执并退出非零，由主控处理。没有预试跑。

C 的工作进程用下列接口。每个会话串行处理请求，训练种子和场景由主控与 C 绑定。环境只把本体和图像放入策略输入。

```python
from four_policy.uni_vt.worker import load, predict
from univtac_vt_protocol import key, check_reply

policy = load(folder, method, seed, cache, device="cuda:0")
case = f"{scene}_{method}_tactile"
request = dict(key=key(case, t), raw=raw, images=images)
reply = predict(policy, scene, t, raw, images)
full, prefix, touch = check_reply(request, reply, case, t, policy.weight)
```

`raw` 为 float32[N,8]，`images` 为 uint8[N,4,256,256,3]，ACT 的 N 为 1，DP 为 2。场景限定 8800–8804，控制步为 0、8、…、296。`policy.report` 可直接归档。

## 跨阶段 CPU 核对

`preflight` 仅需每个模型的配置、清单、预检和顺序文件。默认核对全部四键。对照相同种子的跨方法顺序一致性和不同种子的独立性。完成后可逐模型对照先前摘要和部署预检报告。可重复提供 `--report`，接收独立报告或 C 的 `worker.json`。不提供报告时只验证训练及其验证归档。

```bash
"$PY" -m four_policy.uni_vt.reconcile --root "$RUN" --cache "$CACHE" \
    --stage preflight --out "$OUT/preflight.json"
"$PY" -m four_policy.uni_vt.reconcile --root "$RUN" --cache "$CACHE" \
    --stage complete --jobs "${METHOD}_s${SEED}" --previous "$OUT/preflight.json" \
    --s0 "$UNI" --report "$REPORT" --out "$OUT/${METHOD}_s${SEED}.json"
```

`--phase check` 发布单键的零更新证据。训练初始化写入四个固定文件后即可运行 CPU 的 `--stage preflight`。有训练期间保存的摘要时，`--previous` 应直接使用该摘要。事后从终步副本重新生成的摘要只能证明当前文件内部一致。传入 `--s0` 时还会对照同方法 s0 的窗口编号、未来标签、训练标签、噪声键、起始槽与掩码，按归档预测复算原 `eval_val.json` 的八槽误差。整组核验不会对任何模型执行前向。

## 四份终步归档的本地汇总

`RUN` 为本地批次根，`UNI` 与上文相同，`OUT` 为私有输出父目录。以下命令使用 CPU 解释器。已有 `audit` 的输出及训练期间的预检摘要可直接传入。输出文件和新建的审计目录须未占用。

```bash
export PYTHONPATH="$SRC/scripts:$SRC" CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
"$PY" -m four_policy.uni_vt.summary --root "$RUN" --uni "$UNI" \
    --s0-audit "$OUT/s0" --previous "$OUT/preflight.json" \
    --control "$RUN/control" --require-workers --out "$OUT/summary.json"
```

- 汇总仅扫描四个训练键在 `rollout/grasp_classify/<method>_s<seed>/8800…8804/worker.json` 下的回执。核对封存的权重、训练配置、实际环境版本、归一化统计量、验证输入和执行前缀。可选参数 `--control` 额外核对冻结计划、验收摘要和训练日志。
- 旧 45 条请求包含四路编码器实际接收的逐像素查找表。仅采纳真实出现的像素值，检查跨帧和视角的一致性，覆盖每个 RGB 通道的 256 个取值。用这三张表独立重建第 83 号示范 t=0、1、8 的编码器输入，并与新回执的字节摘要核对。
- `--require-workers` 要求每个训练键至少有一份部署预检。省略时报告用 `pending_workers` 列出缺件。已发现的回执如有冲突，两种模式均拒绝通过。同一常驻 worker 的重复回执按场景逐份验证，按不同报告内容汇总。文件数不代表前向次数或有效闭环数。
- `worker.devices` 记录回执中的实际推理设备。若主控使用远端推理桥，应按该字段归属模型预检，仿真机型号不能代替推理设备。CPU 汇总核对输出哈希及归档误差，逐元素容差判定来自实际 worker。
