# 数据集

## TacMind 开发集

采用[官方 GSmini 发布版](https://huggingface.co/datasets/JiaxinShi/TacMind-Bench/tree/2178cf87f8992b7b659631078dbc22e6c4b95e54/releases/gsmini/hdf5)，
按任务使用 `split_names(seed=0)`，每项 80/10/10 条。校验清单保留各分区的名称和哈希。
总帧数只读取元数据，测试分区没有参与标定、特征或调参。

| 任务 | 训练帧 | 验证帧 | 测试帧 | 官方步数上限 |
|---|---:|---:|---:|---:|
| Precision 04 静态插座 | 14,408 | 1,769 | 1,812 | 293 |
| Dynamic 00 移动插座 | 14,430 | 1,694 | 1,708 | 422 |
| Recog 03 触觉选盖 | 25,866 | 3,246 | 3,444 | 696 |
| Recog 07 开放选盖 | 22,133 | 2,468 | 2,514 | 552 |

上述分片为无损 H.264。控制目标必须先按每条记录的 `arm_scale` 和 `arm_offset` 还原到弧度。
`joint_pos` 为七个关节加双指位置，输出八维，末维是连续夹爪命令。两指读数不可当作命令。


## OpenViTac 短时仿真独立实验

数据来自 [FVL-Lab/OpenViTac 的仿真 GelSight mini](https://huggingface.co/datasets/FVL-Lab/OpenViTac/tree/bf745956dbbf249dc37cf422063d40e13fb57421/Simulation/GelSight_mini)。
Pull Drawer、Hardness Classify 和 Weight Classify 各 100 条，依次为
24,454、14,062、14,146 帧，60 Hz，平均 4.08、2.34、2.36 秒。下载校验通过 300 个
Parquet、15 个元数据文件和 1,200 段视频。下载脚本校验 Git 文件对象或 LFS SHA-256。
原始记录没有动作列，见[官方数据说明](https://huggingface.co/datasets/FVL-Lab/OpenViTac/blob/main/Simulation/GelSight_mini/pull_drawer/README.md)。
参考[官方转换代码](https://github.com/FVL-Repo/OpenViTac/blob/1bf4d29a91eb52406919f4f6cd1e54e4e379e441/examples/training/openpi_runtime/examples/UniVTAC/convert_sim_to_lerobot.py#L770-L789)，
取下一实测状态作为绝对目标。保留发布版的归一化开度，采用完整未来窗口，不复制末帧目标。
数据按任务独立，沿用 `split_names`。测试分区仅做文件和字段完整性检查，不提取特征或打分。
原项目的连续 AE 权重用于特征提取，训练集参考图和尺度按仿真任务重新计算，未混入真实轨迹。

SIM-13/14 继续用原划分和视频特征。重新解码两指灰度，缩至 28×16，重建
相同的训练集参考图和尺度。拉抽屉、硬度、重量各用 80 条训练轨迹、10 条验证轨迹，
覆盖 18,257 / 9,967 / 10,029 个训练窗口和 2,306 / 1,240 / 1,247 个验证窗口。
每个决策点只使用到当前帧为止的触觉，历史不足时重复重置帧。三任务共享策略
可见三维任务指示，不提供轻重、软硬、盘位或接触标签。每个任务使用各自训练
数据的本体、目标归一化和触觉校准。共享编码器只看三个仿真训练集的触觉。
原 FR3 模型只用于单独冻结的迁移对照。

## 单独生成的双布局分拣示范

SIM-10 以相同版本的 OpenViTac Weight 和 GSmini 为基础。每个几何包括重块和轻块、
原色盘位和交换盘位，备用块在同一侧。初始物块 x、y 在 .38、0 附近分别变化 ±6 mm，
两盘 x 在 .45 附近变化 ±8 mm，横向半间距为 73–87 mm。重块目标黄盘，轻块目标蓝盘。
30 组由原始 `split_names(seed=0)` 分成 24 组训练、3 组验证、3 组测试，
测试场景保留。每个交叉组合都是一次从重置开始的真实物理仿真。

| 数组 | 每条形状 | 用途 |
|---|---|---|
| `video` | 4×2×256×256×3 | 预抓时刻双视角，物理步 228、232、236、240 |
| `touch` | 80×2×28×16 | 两指灰度，含交接时刻及此前 31 帧和后续 48 帧 |
| `state` | 80×8 | 七个实测关节与单指平均位置 |
| `target` | 80×8 | 从 `obs.raw.action` 按仿真机器人关节名顺序读取、两指取均值的专家指令 |
| `object_xyz`、`ee`、`goal` | 80×3、80×3、3 | 仅供仿真检查与评分 |

物理频率 120 Hz，记录 60 Hz。交接时刻是第 510 物理步，数组下标 31。
每条 33 个窗口，首个预测指令对应第 512 步。后续窗口动态更新本体和触觉，
视频保持接触前快照。夹爪从米除以 .04 转为开度比例，关节为弧度。
视频和触觉由冻结编码器提取，触觉模板、尺度及状态和指令标准化均只拟合训练历史。
训练和验证保留相同的组内配对规则。两重量共用同布局首个通过可见性检查的完整视频，
同重量在交接时共用布局 0 的本体和触觉。控制交换的索引、质量、目标坐标不进入模型。
这种控制用于隔离布局和重量的影响，无法将配对观测当作四段独立的自然视频。

## FR3-01 四个操作片段

直接使用原有整条示范划分，先划分再切段。训练及验证轨迹分别为 174 及 22 条，
测试轨迹不参与。分段由 `scripts/fr3_subtasks.py` 对末端位置和夹爪开度做九帧
中值平滑后识别。事件阈值只适用于原工作台。以开盖后最后一次释放再延长 12 帧、
瓶内最后一次低位后的撤出、滴管在支架释放再延长 12 帧作为三条边界。
最后一段需检测到纱布抓取和盒内释放。缺少结束证据时排除对应后缀。
例如 ep075 缺最后一次盒内释放的证据，无法据此判定操作失败。

|片段|训练段|验证段|训练窗口|验证窗口|
|---|---:|---:|---:|---:|
|拧盖并放下|170|22|32,255|4,057|
|取滴管至瓶内|167|22|22,489|2,890|
|滴液并归还|167|22|13,201|1,735|
|抓放纱布|164|21|11,137|1,321|

帧边界采用左闭右开区间。决策点保持原始 31 + 8k 网格，要求 t−31 到 t+16
全部位于本段。边界仅用于挑选离线训练和验证窗口，不输入网络。相机用 t−30、
t−20、t−10 和 t 两视角，触觉使用两指过去 32 帧。目标保留 t+1 到 t+16 的绝对
关节指令和夹爪开度。吸液量、是否滴出或操作成功没有独立的传感器真值。

## 1. 真实数据（FR3）

来源：`/home/sia/Workspace/IROS2027/lt_lerobot_v21`（20 条）+ `long_lerobot_v21`（198 条），
原始 HDF5 在 `lt/` 与 `long/`。两批 `meta/tasks.jsonl` 是同一条多阶段任务，
包含开瓶、滴管取液并滴到纱布、归还滴管和转移纱布。LeRobot `timestamp` 使用标称 30 Hz，
精确采集时间需回到 Parquet 的 `source_timestamp`。

转换脚本：`/home/sia/Workspace/IROS2027/tac-loop/work/d1/cache_lerobot.py`
（LeRobot parquet → 每轨迹 NPZ）。本机成员为 ZIP_DEFLATED，H20 为 ZIP_STORED。
218 个文件的成员长度及 CRC 在两端一致。两种 NPZ 均不能依赖 `np.load` 直接映射成员。
数值基线仅读取小型数组，图像使用重叠窗口顺序读取。

缓存：`/Workspace_mount/tacloop/cache_all/ep*.npz`，218 条。

| 字段 | shape | dtype | 说明 |
|---|---|---|---|
| `cams` | (n, 2, 256, 256, 3) | uint8 | 双视角 |
| `tactile` | (n, 2, 224, 128) | uint8 | 双指灰度 |
| `state` | (n, 8) | float32 | 7 个跟随臂实测关节量 + 实测夹爪开度 |
| `pose` | (n, 6) | float32 | pose[3] 为偏航角，弧度，±π 跳变 |
| `grip` | (n,) | float32 | **0–9000**，标度远大于其它通道 |
| `action` | (n, 8) | float32 | 绝对关节目标，a[7]∈[0,1] 为夹爪 |
| `wrench` | (n, ·) | float32 | 诊断用，不作为输入 |
| `timestamp`, `valid` | (n,) | | 时间戳与有效性 |

**动作语义**　当前管线取 `action[t+1 : t+17]` 为 16 步块，`action_now = action[t]`。
`state[t]` 是跟随臂 7 个实测关节量和实测夹爪开度，`action[t]` 是同帧主手关节目标和夹爪开度指令。
两批 LeRobot 的 `meta/info.json` 都依次标注 joint_1…joint_7、gripper_open_fraction。
开度 0 闭合、1 张开。2026-12-15 在训练集 9,262 + 74,049 个决策点核实，
`state[:,7]` 与 `clip(1-grip/10000,0,1)` 最大绝对差 2.98e-8，同帧 8 通道实测与指令
相关系数在两批数据均大于 0.98，且逐通道 RMSE 均非零。源字段见两批数据的 README 与缓存脚本。
hold-state 直接重复 `state[t,:8]`，hold 重复 `action[t]`，两者有不同的信息条件。
原策略只接收本体、触觉和视频观测，没有直接接收当前目标指令。
训练集 174 条中有 164 条的实测关节与 7 或 8 帧前的指令 RMSE 最低，见台账 AUD-15。
这项对齐诊断包含跟随动态和采集时序，尚不足以推断时间戳错误。标签仍使用 t+1。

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

数据源为 `JiaxinShi/TacMind-Bench`。已下载 `releases/gsmini/hdf5/precision/04` 与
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

`recog/03` 因 HF 429 限流未下载完成。仓库内已有 `tacloop/datasets/tacmind.py` 读取层，
接受 `tacmind.recording.v2` 的分块 H.264 流。`encoded` 字段名本身不能确定编码格式，
接入前应检查本地文件的 `format`、索引和真实解码帧。读取层单测不代表策略训练已打通。

## 5. OpenViTac（外部）

已下载并核实：

| 目录 | parquet | mp4 | 结论 |
|---|---:|---:|---|
| `Real_world/Xense/insert_USB` | 300 | 0 | 有 `action[7]`，**无任何图像列**，不可用于视频检索 |
| `Simulation/Xense/insert_USB` | 100 | 600 | 有视频，但 `dataset_metadata.json` 中 `"action": null` |
| `Real_world/GelSight_mini/insert_USB` | 299 | 1196 | 视频和动作存在，仍需解码与对齐核验 |
| `Real_world/GelSight_mini/gear_assembly` | 200 | 800 | 同上 |

`tactile-bench/tb_bottle_stand_up` 下载到 96 GB 后停止（单条 HDF5 约 1 GB）。

## 6. 泄漏与风险

- 触觉参考模板含接触状态，不是无接触标定，涉及"无接触"条件的实验必须标注这一点。
- TacMind 的 task/phase 标注、力信息是**诊断字段**，不得作为策略输入。
- 不同数据集不得混合训练；语义不同的通道不得靠"维度相同"合并。
- 旧 20k 本体探针 R²@1 为 0.988，使用 16 维输入，仍落后于指令 hold。单帧与两帧实测状态
  的结论不同，后者在 t+8、t+16 关节上超过了 hold。见台账 AUD-08 和 AUD-15。

## 7. 检查命令

```bash
# 外部数据传单个已解出的 HDF5 或 Parquet 文件路径
python scripts/inspect_dataset.py schema "$EPISODE_FILE"

# 主数据的本地 NPZ
python - <<'PY'
import numpy as np, glob
f = sorted(glob.glob('../tac-loop/work/d1/cache_all/ep*.npz'))[0]
with np.load(f, allow_pickle=False) as z:
    for k in ('action', 'state', 'pose', 'grip', 'timestamp'):
        a = z[k]
        print(k, a.shape, a.dtype)
PY
```
