# A · 证据来源与复算

[主结论](README.md) · [详细时序](TRACE.md) · [作业和哈希](data/jobs.csv) · [文件索引](index.json)

## 来源和不变项

批次 `uni_20261225_083247`。公共起点 `75e20949d7dc9fdecad3d206710c6cf383507f36`。三项 A 作业均由主控从集成提交 `8fe2f8d8359d016cd6be61db0428f32fd19ba21c` 部署，归档 SHA-256 为 `9664c1bf4a8469f296e8fba851475d5f6cb26ecb953f637f7e7d562f6f59fc5f`。以下每组均为一次五场景开发评估。作业表分别保存实际运行版本、主控校验时版本、输入回执、仿真回执、传输和校验清单的哈希。后续分析提交不替代实际部署版本。

| 策略 | 原 policy.pt SHA-256 | 指令数 | 规划包 | 评估网络调用 |
|---|---|---|---|---|
| Parallel | `3c1921004648fcc567474b0240e692dd7ec6530e3dc2ae3fb51a6b0003d54a3d` | 698 | 89 | 1,780 |
| Query | `83689bb8500fb675cbe0524cdbc1713286a0826df55ae079eefa4a1a298d57f4` | 697 | 89 | 1,780 |
| Hybrid | `654bf88fc605d74a50f314265b5311e1e099094b6741684f0614e944e5922243` | 703 | 89 | 1,780 |

历史来源均在 `runs/univtac_20261223/output`。原版四策略用 `control02`，其中首次批次 `control01` 的 6 条回执由原归档复用，四策略各有 8800，Parallel 和 Query 另有 8801。完整来源见 `episodes.csv` 的 `source_batch`。这 6 条只计一次。同期 Vision 原版和 S1 分别为 `fm_native01`、`fm_single01`，Vision 权重 SHA-256 为 `5382814f248568ff069d16586eb78ca80edec5e0bbb2c8c999d1a89474961d0d`。原版 `control02` 的条件只从实测 q 重投影，缺无损在线输入。两组后续 Vision 和三组新增 S1 均检查了无损请求。历史 Vision 沿用原记录，无本批新增的在线通路钩子。

- UniVTAC 官方 grasp_classify、clean51、Isaac Sim 5.1。官方 pre_move 后起算，物理 120 Hz，每两帧一条绝对 qpos 命令，force=False。预测 16 步，从索引 0 执行前 8 步，最多 300 步，保留原生终止。视频呈现所记录的 60 Hz 仿真时钟。
- 模型沿用原 `build_readout` 严格加载单个权重，各 23,149,577 参数。验证工厂规格、迭代终点回执、权重和关联文件哈希、训练顺序、投影宽度 32 和训练统计。先按原顺序拼当前 8 列和 lag 1、4、8，首指尺度 0.04 m。仅物理差分规则改动零基 15、23、31 中越阈值的项。四帧视频、32 帧双指输入、原任务 / 场景 / 时刻噪声、十区间中点法均保留。
- 目录键为配置目录加 `scene_mode`。请求包还携带完整作业摘要、策略下标、场景和 t。模拟端和模型端由主控复用 FD 3/4，日志走 stdout、stderr。策略仅接收原 state、rgb、touch。控制器、压入量与几何只作取证。每个包先落盘，逐回合保存独立关联回执，完整目录拒绝重用。
- 官方成功在垫局部坐标系计算，按局部 Z 加 15 mm 后，要求同一状态 |x|<20 mm、|y|<20 mm、|z|<10 mm、两 Z 轴余弦 >0.965。无额外释放条件。复核每个状态与官方 success 序列一致，未改评分。表中 `axis_mm` 是相对初态沿另一垫到目标垫方向的水平投影。

## 原验证窗口与实际前向

每项在原验证记录 83 的 t=0、8、16 以原版条件核对 HDF5、历史左填充、视频和双指顺序、标签 q[t+1]、条件、噪声、反归一化和下发前缀。基准为各自 `val.npz` 的 native 第 0 次采样，沿用原输出空间 atol=0.005、rtol=0.01。下表为每窗 16 步相对基准的最大绝对偏差，机械臂 mrad / 首指 µm。三个策略九个在线窗口的误差对与各自 `control02` 预检记录完全一致。每个误差对相同仅表示该汇总量一致。

| H200 实时编码 | t=0 | t=8 | t=16 |
|---|---|---|---|
| Parallel | 0.22650 / 0.36657 | 0.15636 / 0.26345 | 0.15333 / 0.05960 |
| Query | 0.50932 / 0.24796 | 0.13196 / 0.22531 | 0.13642 / 0.29504 |
| Hybrid | 0.23733 / 0.31054 | 0.15146 / 0.22709 | 0.14828 / 0.26822 |

本地早期只读校验用缓存特征和原权重，对同九窗有钩子、无钩子的物理输出逐项比较，最大差为 0。相对原验证记录的最大误差是 0.12041 mrad、0.22113 µm。CPU 缓存特征与 H200 在线编码分列见[验证表](data/validation.csv)。后续分析只读取封存数据。

对每次实际速度场调用，检查同一条件进入投影、首块输出进入 CASR、查询归一化前张量及残差分支的实际调用，再核对网络返回。若两条触觉路径均激活，要求共享同一触觉读出。查询加和重构误差为 0。下表为每个请求先在 20 次调用上平均 L2 范数，再在 89 个请求间取中位数，括号为请求均值的最小与最大值。直接分支量由实际 residual 调用取到的张量乘训练后的 gate 计算。[通路记录](data/routes.csv)同时给出 CASR 输出范数。钩子确认了运行通路，无法衡量去掉某通路对成败的影响。

| 模式 | 查询增量 | 直接分支 | gate |
|---|---|---|---|
| Parallel | 0 | 40.307 (37.665–41.637) | 0.984728 |
| Query | 47.636 (37.176–58.979) | 0 | 1.000000 |
| Hybrid | 38.848 (36.163–47.864) | 38.175 (35.537–47.034) | 0.982673 |

按全部 89 个请求各自汇总延迟。仿真端计时从准备输入至收到完整响应，含通信与证据写盘。模型端计时包括编码、条件处理、前向和记录钩子。每回合汇总见 `episodes.csv`，按回合中位数的分布见 `summary.csv`。下表的墙钟只加总原 `result.json` 的 elapsed_s，未计启动、预检、传输和调度。仿真时钟不能用于推断真机吞吐量。

| 模式 | 仿真端 p50 / p95 ms | 模型端 p50 / p95 ms | 五回合累计 s |
|---|---|---|---|
| Parallel | 179.43 / 191.58 | 92.24 / 96.69 | 238.76 |
| Query | 179.44 / 187.94 | 92.77 / 98.22 | 232.78 |
| Hybrid | 178.70 / 187.50 | 92.31 / 97.46 | 269.12 |

## 本地路径与复算命令

以下路径以原项目的本地镜像为例。命令从包含本目录和脚本的工作树根目录执行。所有复算输出写到本批 A 的全新子目录，原始回执只读。仅离线读取，不需要再次运行策略或仿真。

```bash
set -eu
P=/home/sia/Workspace/IROS2027/tacloop
U="$P/runs/univtac_20261223"
B=uni_20261225_083247
R="$P/runs/$B"
A="$R/a"
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=4 MKL_NUM_THREADS=2
export TMPDIR="$A" PYTHONDONTWRITEBYTECODE=1
export PATH="/home/sia/miniforge3/envs/lfpilot/bin:$PATH"
export PYTHONPATH="$PWD/scripts:$PWD:$P/runs/fm_boundary_20261225/checks_av/deps"
export MPLCONFIGDIR="$A/mpl" XDG_CACHE_HOME="$A/cache"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
D=$(mktemp -d "$A/recheck.XXXXXXXX")
W="$D/$B/a"
mkdir -p "$W"
for folder in history parallel query hybrid
do
    ln -s "$A/$folder" "$W/$folder"
done
python -m pytest -q -p no:cacheprovider tests/test_campaign_shared.py tests/test_fm_boundary.py tests/test_uni_eval_*.py
python -u scripts/uni_eval_compare.py --original "$U" --root "$W" --out "$W/analysis"
python -u scripts/uni_eval_gates.py --original "$U" --root "$W" --out "$W/gates"
python -u scripts/uni_eval_ranges.py --original "$U" --root "$W" --out "$W/ranges"
python -u scripts/uni_eval_plot.py --original "$U" --root "$W" --out "$W/figures"
python -u scripts/uni_eval_sync.py --original "$U" --root "$W" --out "$W/sync"
python -u scripts/uni_eval_publish.py --root "$W" --out "$D/report"
```

当前 A 树上述相关测试 40 项通过。已在全新目录执行这一段命令，14 张 CSV 表、5 张图及 index.json 逐字节一致，6 个重建视频哈希一致。三项作业记录的 19 个执行文件也与本树对应文件逐一相符。主控负责集成树全套检查。复算使用相同代码、历史目录、已校验回执和按批次名定位的作业 JSON。只复算表图时可略过视频生成并将 `$A/sync` 只读链接到 `$W/sync`。换用不同的编码库或字体时，视频和图的字节哈希可能变化，应同时复核时钟、帧数和数值表。

### 已执行入口的记录

以下为已有作业的命令形式，供定位证据。完整运行已计分，无需再次执行。每一对进程均由主控协调，配置根为 `$A/{parallel,query,hybrid}`，各自保留 `job.json`、`eval_transfer.json`、`inputs/`、`sim/`、`verified/`。实际参数见 `inputs/inputs.json` 的 argv、`sim/command.txt` 及 `verified/manifest.json` 的 argv。下列 CHECKPOINT_FOLDER 仅用于 B，A 不传此参数。

```text
python -u scripts/uni_eval_worker.py --root ORIGINAL_UNIDEV01 --job JOB_JSON --out NEW_INPUT_FOLDER --archive TAR_SHA [--candidate CHECKPOINT_FOLDER]
python -u scripts/uni_eval_sim.py --job JOB_JSON --out SIM_FOLDER --headless --device cuda:0 --kit_args ...
python scripts/uni_eval_verify.py --original "$U" --root "$A/$mode" --worker-exit "$R/orchestrator/jobs/a_$mode/01/model/meta/exit_code" --worker-log "$R/orchestrator/jobs/a_$mode/01/model/meta/model.log"
python -u scripts/uni_eval_history.py --original "$U" --out "$A/history"
```

主控执行的校验在写出 `verified/` 前检查部署提交的 Git 对象、官方任务文件、控制时钟、双端回执、权重及归一化、无损输入、目标、末态和媒体，已有输出拒绝覆盖。B 的 S2、S3 在模型端延迟加载 `uni_state_load.load_candidate`，只走公共选列和原生标准化，模型端严格加载，校验端检查候选文件、投影和统计。各自独立的 job 摘要避免同名 Vision 混入 S1。B 评估结果不计入此处。

### 数据与媒体

- `$A/history/` 包含三组历史校验，`$A/{analysis,gates,ranges,figures,sync}/manifest.json` 和各 `verified/manifest.json` 的哈希见 [index.json](index.json)。[作业表](data/jobs.csv)关联实际运行、权重及校验回执。
- `analysis/` 包含完整 `timeline_8801.csv`、九组汇总、45 条回合、40 组同编号比较和各回合事件。各组的 `reset.csv` 有预抓持后九轴及物体、末端、双垫初始位姿。`signed.csv` 保留全部重规划逐轴分解。`boundaries.csv`、`steps.csv` 中的历史 z 是原始 32 维投影。模型实际输入以 `inputs/*.npz` 和 `requests.csv` 为准，前三次规划另存积分中间量。
- `gates/` 保留联合和逐项判据的状态区间。区间含两端，单个数字表示单状态。空白表示未观察到或无此字段。`ranges/cells.csv` 保留全部原值、处理后值和有符号越界量。正数高于上界，负数低于下界，列从 0 起，关节从 1 起。
- [媒体索引](data/media.csv)的 path 以本批 `a/` 为根。15 个新增视频为 960×642、60 fps，含头部、腕部和双指视图。另有 5 个四策略 S1 同屏视频 1280×820、60 fps，均按状态 0 到各场景最晚终态呈现，提前结束后改用结束信息。8801 另存 15 fps 慢放，使用相同的 301 帧。合计 21 个 H.264、3,382 帧，全部通过解码及帧数检查。原始视频保留在运行目录，Git 仅含索引。
- [8800](../../../../runs/uni_20261225_083247/a/sync/s1_8800.mp4) · [8801](../../../../runs/uni_20261225_083247/a/sync/s1_8801.mp4) · [8801 慢放](../../../../runs/uni_20261225_083247/a/sync/s1_8801_quarter.mp4) · [8802](../../../../runs/uni_20261225_083247/a/sync/s1_8802.mp4) · [8803](../../../../runs/uni_20261225_083247/a/sync/s1_8803.mp4) · [8804](../../../../runs/uni_20261225_083247/a/sync/s1_8804.mp4)。相对链接适用于原始 runs 同目录的本地检出。在隔离工作树可按上方 A 的绝对路径访问。
