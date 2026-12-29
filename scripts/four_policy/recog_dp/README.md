# Recog 07 DP-VT

内部键为 `recog07/diffusion_s{0,1,2}`，原生任务名为 `recog/07`。每个种子的 T1、T2 使用同一份终步 EMA。主控独占设备、任务账本、源代码快照、同步和执行。下列单键入口均不派发作业。

## 冻结协议

| 项目 | 来源和本任务约定 |
|---|---|
| 划分 | 复用 `recog07_freeze_train_data` 的固定清单和 `cache_v1/recog/07/complete.json` 的窗口协议。80 条训练、10 条验证，分别 20,933、2,318 个窗口。只在这 90 条示范中解析文件。 |
| 输入 | 每次输入时刻 `[max(0,t-1),t]`。本体为原生 `joint_pos` 七轴与两指共 9 维。两路 RGB 取 `agentview`、`wristview` 各 448×448，左右指取 `gsmini_left`、`gsmini_right` 各 240×320。 |
| 图像和融合 | 相比原生 Recog 双 RGB，加入两路 GSmini。按 UniVTAC DP-VT 四路方案以 RGB24 解码，OpenCV INTER_AREA 直缩到 256×256，除以 255 后用 ImageNet 均值与标准差。共享随机初始化的 ResNet-18，按 front、wrist、left、right 顺序拼入各帧 U-Net 条件。无裁剪，无预训练策略权重。 |
| 归一化 | 本体、动作统计只用原始训练集全部 22,133 帧，按原生 Recog 先用 float64 计算总体均值、标准差，再转 float32，标准差下限 1e-6。 |
| 动作 | 七轴绝对关节目标按原生仿射映射到 rad，夹爪保留原连续指令。第 0 槽为 A[t−1]，首帧重复 A[0] 并屏蔽该槽。第 1 至 15 槽为 A[t] 至 A[t+14]。每次输出完整 16×8，只由控制桥截取一次 `[1,5)`。控制 20 Hz、物理 100 Hz，最多 552 控制步。 |
| 原生目标 | LeRobot DiffusionPolicy 的 epsilon MSE，100 个扩散训练步。推理用 DDIM 20 步，`clip_sample=False`。每次请求一次采样。 |
| 随机流 | Python、NumPy、PyTorch 使用训练种子。独立 CUDA Generator 用 `1000 + seed`，每步有放回抽取 128 项。在线噪声为 `0/recog/07/{scene}/{t}/rgb_dev` 的 SHA256 前四字节小端整数。旧 s0 记录可复核请求键，不包含初始噪声张量。 |

## 主控的缓存和训练入口

在 H200 项目根设置 `BASE`，其下已有 `pi01/env`、`pi01/lerobot-src`、`hdf5`、`cache_v1` 和 `policy`。主控传入批次根 `RUN`、已核实的 40 位 `CASR_GIT_REVISION`、执行归档摘要 `CASR_ARCHIVE`、`SEED` 和已分配的单设备可见性。原离线环境使用 PyTorch 2.7.1、diffusers 0.33.1、NumPy 1.26.4、OpenCV 4.11.0、PyAV 17.0.0 及 HDF5 解码依赖。

```bash
SRC="$RUN/src/$CASR_GIT_REVISION"
PY="$BASE/pi01/env/bin/python"
export PYTHONPATH="$SRC/scripts:$SRC:$BASE/pi01/lerobot-src" OMP_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
CUDA_VISIBLE_DEVICES='' "$PY" -u -m four_policy.recog_dp.prepare \
    --root "$BASE" --cache "$RUN/cache/recog07" --workers 2
```

CPU 缓存一次供三个种子复用。每条示范一个带校验的分片。新缓存只保留所需的四路像素、数值与验证探针，约 17.1 GiB。旧 `vision_s0/val.npz` 仅用于核对窗口编号和标签。缓存完整标志为 `cache/recog07/complete.json`。重复运行会校验现有分片并补齐未发布分片，完整后无需在每次训练前重跑。

```bash
"$PY" -u -m four_policy.recog_dp.train --cache "$RUN/cache/recog07" \
    --out "$RUN/train" --seed "$SEED" --revision "$CASR_GIT_REVISION"
```

同进程先对真实首批做零更新反向检查，核验传感器梯度、时序、逆变换、原生执行前缀和重载。恢复随机状态，重建模型，核对初始化和采样顺序，再进入 8,000 次更新。交付的训练快照不依赖下述离线核查脚本。

- 沿用 `train_rgb_baseline.py` 的 fused AdamW，峰值学习率 1e-4，betas 为 0.95 和 0.999，eps 为 1e-8，权重衰减 1e-6，梯度范数上限 10。BF16 自动混合精度。顺序为优化器、500 步预热后余弦调度器、EMA，衰减为 `min(.9999, 1-step**(-.75))`。
- 调度器创建时的学习率为 0。第一次 AdamW 调用更新内部状态并计为第 1 步。日志记录调度后的学习率，因此首条是 2e-7，第 500 步是 1e-4，第 8,000 步是 0。第 1 步校验全部参数的优化器计数与调度器步数、学习率。第 1、10、50 步及每 250 步保留进度。
- 常规完整断点仅在 2,000、4,000、6,000、8,000 步发布。SIGTERM 或 SIGINT 在更新边界额外保存，未到终步时以 75 退出。每次写入和恢复都检查计数。两个槽交替更新，校验完成才切换 `recovery/latest.json`。单槽约 4.4 GB。
- 主控核实中断后，以原快照和同一键追加 `--resume`。若只有初始化回执且尚无完整断点，按同一初始化和顺序从第 0 步开始。已有 `trained.json` 则只完成收尾。已完成和重复启动的键会拒绝执行。
- 终步从 EMA 文件严格重载。验证集按原生顺序每批至多 64 个窗口，使用该批首个编号和时刻确定噪声。比较 `predicted[:,1:5]` 与对应四步目标。另对验证示范 1201007 的 t=0、4 独立做单请求对照。全部通过后发布 `completed.json`。

## 无闭环部署核对

主控在 L20 指向同步的同版 `pi01/env` 和 `pi01/lerobot-src`。部署源码根为 `SRC`，同一版本的模型、预处理和 worker 文件由哈希约束。单独预检只需种子目录中的 `completed.json`、`manifest.json`、`config.json`、`model.safetensors`、`worker_check.json` 和 `probe.npz`。使用主控已核验的权重 `SHA256` 和本次独立的新回执路径 `REPORT`。

```bash
FOLDER="$RUN/train/recog07/diffusion_s$SEED"
PYTHONPATH="$SRC/scripts:$SRC:$BASE/pi01/lerobot-src" \
    "$BASE/pi01/env/bin/python" -u -m four_policy.recog_dp.deploy_check \
    --folder "$FOLDER" --seed "$SEED" --sha256 "$SHA256" --out "$REPORT"
```

两次请求分别取帧 `[0,0]` 和 `[3,4]`。以初始 U-Net 样本核对噪声，要求 20 次去噪、归一化输入哈希一致，完整动作逐元素满足 `atol=2e-5, rtol=1e-5`。回执保留两组完整预测、带符号差值、完整块和执行段的逐轴最大绝对误差。5 mrad 与 0.05 的物理量阈值仅作附加记录。超限保留误差并以非零状态退出。该验证示范的前五帧双指图像相同且静止，双指变化和梯度依据训练首批记录核对。

C 的 worker 需要 `completed.json` 和其中 `sha256` 列出的全部 14 个文件。无需 `recovery/` 或缓存。传入 float32 的两行原始本体与按原生名称组织的 uint8 RGB 图像字典，首帧也传满两帧。

```python
from four_policy.recog_dp.worker import load_model, predict, sample_seed

model = load_model(folder, device, seed=seed, expected_sha256=weight_sha256)
evidence = {}
full = predict(model, state, images, sample_seed(scene, t), evidence=evidence)
```

## 本地只读独立核查

`X` 为本地批次根，`PY` 为本地解释器。在源码根运行。核查入口仅依赖 NumPy 和 safetensors，按终步前采集的三个 `initialized.json` 指纹绑定本轮证据。每种子仅同步训练目录顶层文件。C 的回执默认在 `rollout/recog07/diffusion_s$SEED/$SCENE/worker.json`。存在同目录 `completed.json` 时同时验证场景绑定。

```bash
export PYTHONPATH="$PWD/scripts:$PWD" CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
"$PY" -m four_policy.recog_dp.audit --root "$X"
"$PY" -m four_policy.recog_dp.audit_worker --root "$X" --seed "$SEED" --deploy-check "$REPORT"
"$PY" -m four_policy.recog_dp.audit_worker --root "$X" --all-scenes
```

第一条可加 `--seed`。第二条也可只给 `--seed` 自动查已同步的 C 回执，或显式传入 `--worker "$FILE"`。最后一条要求三个种子各有 20 个场景绑定。复用已加载策略时多个场景可以共享同一预检回执。核查分别报告文件数和独立回执摘要数。输出均为标准输出 JSON。

训练核查对照初始及终步清单、权重全部张量、训练统计、顺序、损失、进度和调度曲线，从原始验证数组重新计算七轴和夹爪的平方误差和、分母与 RMSE。每种子分母分别为 64,904 和 9,272。部署核查从保存的两组预测重新计算差值和判据。整个过程不构造策略，不推理，不读取恢复状态。优化器每个参数的实际计数和 EMA 递推由训练端在边界检查或执行，终步文件本身无法独立重放该历史。
