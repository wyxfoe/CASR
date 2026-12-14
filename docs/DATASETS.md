# 数据集

## 1. 真实数据（主数据）

来源：`/home/sia/Workspace/IROS2027/lt_lerobot_v21`（20 条）+ `long_lerobot_v21`（198 条），
原始 HDF5 在 `lt/` 与 `long/`。全部是**同一条任务**（抓取滴管并插入），30 Hz。

转换脚本：`/home/sia/Workspace/IROS2027/tac-loop/work/d1/cache_lerobot.py`
（LeRobot parquet → `np.savez`，非压缩，便于 memmap）。

缓存：`/Workspace_mount/tacloop/cache_all/ep*.npz`，218 条。

| 字段 | shape | dtype | 说明 |
|---|---|---|---|
| `cams` | (n, 2, 256, 256, 3) | uint8 | 双视角 |
| `tactile` | (n, 2, 224, 128) | uint8 | 双指灰度 |
| `state` | (n, 8) | float32 | 关节相关状态，范围约 [-2.7, 2.7] |
| `pose` | (n, 6) | float32 | pose[3] 为偏航角，弧度，±π 跳变 |
| `grip` | (n,) | float32 | **0–9000**，标度远大于其它通道 |
| `action` | (n, 8) | float32 | 绝对关节目标，a[7]∈[0,1] 为夹爪 |
| `wrench` | (n, ·) | float32 | 诊断用，不作为输入 |
| `timestamp`, `valid` | (n,) | | 时间戳与有效性 |

**动作语义**：绝对目标关节位置（不是增量、不是测量值），`action[t]` 是执行后进入
下一帧的指令。当前管线取 `action[t+1 : t+17]` 为 16 步块，`action_now = action[t]`。
`state` 与 `action` 同坐标系、同单位，但**是否完全同义尚未逐通道核实**——
这是本轮遗留项，核实前不要构建 "Hold-state" 基线。

**触觉语义**：marker 式光学传感器，静态花纹的空间标准差约为时间标准差的 6 倍。
训练集参考模板 `rest` 是**全部训练帧的均值**（包含接触状态），不是无接触标定。

## 2. 划分

`tacloop/splits.py:split_names`，按 episode 划分，seed 0，174 / 22 / 22。
四个 checkpoint 的 manifest 记录了相同的划分 sha256：
train `7bbcc5a799…`、val `b7cf7c0f7c…`、test `f126e4e2df…`。
**test 从未用于任何调参或报告。**

## 3. 归一化

`tacloop/normalization.py`：训练集逐通道均值/方差，proprio 15→16（偏航角换 sin/cos），
std 下限 1e-3，随 checkpoint 保存。旧 checkpoint 缺该字段会显式报错。

## 4. TacMind（外部）

HF：`JiaxinShi/TacMind-Bench`。已下载 `releases/gsmini/hdf5/precision/04` 与
`dynamic/00`，各 10 个 `episodes-NNN-MMM.tar`，每个 tar 含 10 条 HDF5。

单条 HDF5 结构（两任务一致）：

```
data/demo_i/actions              (T, 8) float32   absolute joint target + gripper
data/demo_i/obs/joint_pos        (T, 9) float32   7 arm + 2 fingers
data/demo_i/obs/agentview/encoded + /index   JPEG 流（需按 index 切帧）
data/demo_i/obs/wristview/encoded + /index
data/demo_i/obs/gsmini_left|right/encoded
data/demo_i/obs/gsmini_*_marker_motion   (T, 2, 99, 2)
data/demo_i/obs/gsmini_*_force_w, gsmini_contact_time
```

官方契约（`benchmark/contracts.py`，已直接读源码核对）：
动作是绝对关节目标、夹爪连续 [-1,1]（-1 闭合）；`joint_pos` 是**动作前的**观测，
所以正确 `action_offset` 是 0，不是我们的 t+1；`arm_scale`/`arm_offset` 每次采集不同，
必须从契约读，不能硬编码。

差异：采样 20 Hz（我们 30 Hz）、夹爪标度 [0,1] vs [-1,1]、proprio 9 维 vs 我们的 15 维。

`recog/03` 因 HF 429 限流未下载完成。

## 5. OpenViTac（外部）

已下载并核实：

| 目录 | parquet | mp4 | 结论 |
|---|---:|---:|---|
| `Real_world/Xense/insert_USB` | 300 | 0 | 有 `action[7]`，**无任何图像列**，不可用于视频检索 |
| `Simulation/Xense/insert_USB` | 100 | 600 | 有视频，但 `dataset_metadata.json` 中 `"action": null` |
| `Real_world/GelSight_mini/insert_USB` | 299 | 1196 | 视频 + 动作都有，可用 |
| `Real_world/GelSight_mini/gear_assembly` | 200 | 800 | 同上 |

`tactile-bench/tb_bottle_stand_up` 下载到 96 GB 后停止（单条 HDF5 约 1 GB）。

## 6. 泄漏与风险

- 触觉参考模板含接触状态，不是无接触标定，涉及"无接触"条件的实验必须标注这一点。
- TacMind 的 task/phase 标注、力信息是**诊断字段**，不得作为策略输入。
- 不同数据集不得混合训练；语义不同的通道不得靠"维度相同"合并。
- 现有 218 条是同任务相似轨迹，存在本体捷径：state 线性预测动作 R² 曾测得 0.988@t+1。

## 7. 检查命令

```bash
python scripts/inspect_dataset.py --cache '<glob>'      # 基本字段与统计
python - <<'PY'
import numpy as np, glob
f = sorted(glob.glob('<cache>/*.npz'))[0]
with np.load(f) as z:
    print({k: (z[k].shape, z[k].dtype) for k in z.files})
PY
```
