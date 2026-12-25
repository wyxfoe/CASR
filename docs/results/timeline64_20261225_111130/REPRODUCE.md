# 复算与交接记录

## 只用 Git 中的数据

在本仓库根目录运行。复算器只依赖 Python 3.10 和 NumPy，参考环境为 3.10.22、1.26.4。无需模型、归档权限、网络或 GPU。校验使用临时目录，不写入报告。

```bash
D=docs/results/timeline64_20261225_111130
(cd "$D" && sha256sum -c SHA256SUMS)
CUDA_VISIBLE_DEVICES="" python scripts/timeline_window_release.py verify --bundle "$D"
```

入口先验证所有文件的 SHA-256，再从带分割的轨迹、事件、逐相机区间、原始记录时钟、已封存的独立审查表重建采样配置和主表。重建预选分数须与 [selection.json](selection.json) 完全相符，确认比较须重现 [confirmation.json](confirmation.json)。它还从逐请求延迟、轮次、输入键、噪声和内存账本生成完整与配对分位数，核对 640、320 两个分母。它不会从标签反推原图或替代原始设备审计。原始像素和私有回执的复核需要下面的授权归档。

## 版本与分工

研究分支 `research/casr-tacmind-pilot`。本轮运行键 `timeline64_20261225_111130`。主控与三组从 `d762fa1402af68149d91988470d711337334e54f` 分别在隔离 worktree 工作。角色分支提交用 `git cherry-pick -x` 留痕，最终只推研究分支。未动默认模型、训练、控制或评估文件。数据与输出目录相对于授权证据仓库 `X`。

| 角色与路径 | 角色末次提交 | 交接与检查 |
|---|---|---|
| A · `recog/` | `6dc67d5f7dae2ab47761590078e86c8458821b2b` | 53 项回执，403 个受索引缓存文件，21 项测试 |
| B · `fr3/` | `174545dda7893c8114926f44731d57416a1dbd08` | 629 项回执，31,184 个相机 JPEG 的原图和策略尺寸复验，15 项测试 |
| C · `perf/` | `320422016c0ccc69508c04c7393d8df47aafda61` | 16 项公开回执，155 个回传文件，17 份进程结果，20 项测试 |
| 主控 · `integration/` | `5bc75868c345821da97782a88ea63da16529c55f` | 27 项专项测试，冻结和复算、交叉核验、资源认领、合并与交付 |

[回执 SHA 与核验统计](checks.json) · [基准与配置来源](protocol.json) · [设备环境和权重指纹](perf_env.json) · [部署及逐进程 SHA](timing_receipts.json) · [输入包](input_manifest.csv)

- 起点核对 `AGENTS.md`、主文档、历史证据、现有进程、设备和分割。三组有独立临时目录、只读指令副本和专属脚本前缀。主控先冻结配置、样本、时钟、口径和任务键。A 与 C 通过同盘读锁串行大批读取，B 只看 Dispense 合法段。主控按每阶段原子发布的 READY 校验哈希后接收，最终复验三份总回执。
- `integration/instructions.md` 为指令原文只读副本，摘要在协议内。`recog/REPRODUCE.md`、`fr3/REPRODUCE.md`、`perf/public/REPRODUCE.md` 在本地，含归档环境与各阶段命令。`integration/logs/` 保存资源检查、传输、计时和测试日志。`integration/src_deploy/` 保存实际部署的 268 个源码指纹及源码包。大图归档、权重、设备标识、PID、绝对主机路径均未公开。
- 主表计分代码 `9be6d9ea16c4d059c3d3439905b2a9ec5c0e1adf`。先从训练划分执行 `train`，再单独执行一次 `freeze`，不覆盖冻结文件。主确认已完成，所有重算都只运行 `report`。原生 R4 首条验证三窗在正式计时外只用于路径和归档容差核对，未用验证动作误差挑候选。
- 独立解码复核覆盖 Recog 初抽 15 条、FR3 初抽 21 条中共 216 张源图，另有 5 条 FR3 争议补核。20 个计时键的双视角稠密 RGB、双指和状态均与从原始源重新构造的数组逐值相同。历史开发 20 场的原始轨迹与派生包按各自指纹和共有数组核对。624 个有效时间索引组合吻合，16 个缺失项来自同一例未满足双侧持续条件的记录。FR3 六种配置共 89,616 组时间索引逐组核对。

## 本地原始证据复算

本节只用于已经持有本批归档的工作区。`CASR_EVIDENCE_REPO` 指向有历史 `runs` 的检出，当前目录为本轮已合并源码的仓库根。需要原项目 `lfpilot` 依赖、HDF5 过滤插件、中文字体、归档指向的 FR3 原始记录和三份未改动的工作树。CPU 单线程，运行前确认同盘没有其他批量读任务。以下命令新建临时目录，点对点校验数据和图片。最后的 PNG 逐字节比较依赖原渲染库和字体版本。记录的独立标注从已锁定的答案文件恢复，程序不能生成新的独立判断。

```bash
set -euo pipefail
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
X="${CASR_EVIDENCE_REPO:?set CASR_EVIDENCE_REPO to the evidence checkout}"
R="$X/runs/timeline64_20261225_111130"
DOC=docs/results/timeline64_20261225_111130
export PYTHONPATH="$PWD/scripts:$PWD:$X/runs/fm_boundary_20261225/checks_av/deps"
export HDF5_PLUGIN_PATH="$X/runs/bench_dev_20261221/deps/hdf5plugin/plugins"
B=$(mktemp -d "$R/integration/tmp/rebuild.XXXXXXXX")
echo "$B"
export TMPDIR="$B" MPLCONFIGDIR="$B/mpl"
python scripts/timeline_window_protocol.py --run "$R" --evidence "$X"
python scripts/timeline_window_clock.py --run "$R" --evidence "$X" --out "$B/clock"
for group in recog fr3 fr3_extra; do
    task=${group%_extra}
    opt=()
    if [[ "$group" == fr3_extra ]]; then
        opt=(--extra "$DOC/independent/extra_requested.json")
    fi
    folder="$B/independent/$group"
    python scripts/timeline_window_blind.py --run "$R" --task "$task" --out "$folder" "${opt[@]}"
    cp "$DOC/independent/$group/answers.json" "$folder/answers.json"
    python scripts/timeline_window_blind.py --run "$R" --task "$task" --out "$folder" \
        --answers "$folder/answers.json" --labels "$R/$task/visibility.csv" --review "$folder/review.csv"
done
python scripts/timeline_window_review.py --independent "$B/independent" --out "$B/adjudication.csv"
python scripts/timeline_window_crosscheck.py --run "$R" --evidence "$X" --clocks "$B/clock" \
    --independent "$B/independent" --out "$B/crosscheck.json"
python scripts/timeline_window_score.py report --run "$R" --freeze "$DOC/selection.json" \
    --adjudication "$B/adjudication.csv" --out "$B/full"
python scripts/timeline_window_diagnostics.py --run "$R" --coverage "$B/full" --out "$B/diagnosis"
python scripts/timeline_window_perf.py --run "$R" --evidence "$X" --out "$B/perf"
python scripts/timeline_window_figures.py --run "$R" --coverage "$B/full" --perf "$B/perf" \
    --fr3-example ep054 --additional --out "$B/figures"
cmp "$B/adjudication.csv" "$DOC/adjudication.csv"
cmp "$B/full/confirmation.json" "$DOC/confirmation.json"
cmp "$B/full/windows.csv" "$DOC/windows.csv"
cmp "$B/full/coverage_summary.csv" "$DOC/coverage_summary.csv"
cmp "$B/perf/perf_summary.csv" "$DOC/perf_summary.csv"
diff -qr "$B/diagnosis" "$DOC/diagnosis"
cmp "$B/crosscheck.json" "$R/integration/artifacts/crosscheck.json"
for image in "$B"/figures/*.png; do cmp "$image" "$DOC/figures/${image##*/}"; done
echo VERIFIED
```

### 关键入口

| 入口 | 职责 |
|---|---|
| [timeline_window_protocol.py](../../../scripts/timeline_window_protocol.py)、[timeline_window_clock.py](../../../scripts/timeline_window_clock.py) | 归档哈希和样本白名单，原始时钟独立重建 |
| [timeline_recog_collect.py](../../../scripts/timeline_recog_collect.py)、[timeline_recog_evidence.py](../../../scripts/timeline_recog_evidence.py)、[timeline_recog_verify.py](../../../scripts/timeline_recog_verify.py) | 训练、验证和常规开发原始输入，力时钟和视觉证据 |
| [timeline_fr3_sensors.py](../../../scripts/timeline_fr3_sensors.py)、[timeline_fr3_events.py](../../../scripts/timeline_fr3_events.py)、[timeline_fr3_verify.py](../../../scripts/timeline_fr3_verify.py) | 分段时钟、形变与工作区、段内记录和表格复验 |
| [timeline_window_score.py](../../../scripts/timeline_window_score.py)、[timeline_window_diagnostics.py](../../../scripts/timeline_window_diagnostics.py) | 逐轨同刻投票、配对差值、重复事件与后续请求 |
| [bench_visual64_model.py](../../../scripts/bench_visual64_model.py)、[bench_visual64_run.py](../../../scripts/bench_visual64_run.py) | 显式开启的时空压缩、真实 Query 前向与两个独立计时范围 |
| [timeline_window_runner.py](../../../scripts/timeline_window_runner.py)、[timeline_window_perf.py](../../../scripts/timeline_window_perf.py) | 单一锁与 NVML 采样，逐物理输入和逐轮验收 |
| [timeline_window_release.py](../../../scripts/timeline_window_release.py) | 打包、压缩可见性区间、重建公开结果、拒收不完整或篡改数据 |

## 原作业记录

以下是已执行参数的脱敏记录，用来追溯，**不要向旧目录再派发**。A、B、C 分别从自己的工作树运行，`A、F、P` 是 `$R/recog、$R/fr3、$R/perf`。`PY` 为对应环境解释器。先有手工冻结的协议、允许清单、条件和影像标签。下列阶段入口不能替代审查者的标注。

```bash
# A 组
"$PY" -u scripts/timeline_recog_collect.py --run "$R" --out "$A" --workers 2
"$PY" scripts/timeline_recog_clock.py --run "$R" --out "$A"
"$PY" scripts/timeline_recog_blind.py --run "$R" --out "$A"
"$PY" -u scripts/timeline_recog_evidence.py --run "$R" --out "$A"
"$PY" -u scripts/timeline_recog_supplement.py --run "$R" --out "$A"
"$PY" -u scripts/timeline_recog_verify.py --run "$R" --out "$A" --dest "$A/checks"
"$PY" -u scripts/timeline_recog_audit.py --run "$R" --out "$A"
"$PY" scripts/timeline_recog_seal.py --run "$R" --out "$A" --test-log "$A/logs/test_03.log"

# B 组，按阶段读取冻结标注
"$PY" -m scripts.timeline_fr3_sensors --out "$F" --pilot
"$PY" -m scripts.timeline_fr3_sensors --out "$F"
"$PY" -m scripts.timeline_fr3_events --out "$F"
"$PY" -u -m scripts.timeline_fr3_review --out "$F"
"$PY" -m scripts.timeline_fr3_timing --out "$F"
"$PY" -m scripts.timeline_fr3_roles --out "$F"
"$PY" -u -m scripts.timeline_fr3_local --out "$F"
"$PY" -m scripts.timeline_fr3_labels --out "$F"
"$PY" -u -m scripts.timeline_fr3_pixels --out "$F"
"$PY" -m scripts.timeline_fr3_summary --out "$F"
"$PY" -m scripts.timeline_fr3_verify --out "$F" --seal

# C 组，归档根 B0 为 runs/bench_dev_20261221
"$PY" scripts/bench_visual64_pack.py --root "$B0" --run "$R" --out "$P/pack"
"$PY" scripts/bench_visual64_summary.py --pack "$P/pack" --raw "$P/remote" --out "$P/verified"

# 主控，训练示范的候选只冻结一次
O="$R/integration"
python scripts/timeline_window_score.py train --run "$R" --out "$O/artifacts/selection_four.csv"
python scripts/timeline_window_score.py freeze --run "$R" --out "$O/selection.json"
python scripts/timeline_window_score.py report --run "$R" --freeze "$O/selection.json" \
    --domains recog --out "$O/artifacts/confirmation"
```

### 设备、命令和锁

核对本机、H20、L20、H200 的现有负载后，未找到可用且授权的 4090。采用 H200 一卡整套，禁止混卡。打包提交 `2089851ebe8a81332091cf768f19bde2bfeff147`，部署提交 `d287429d77c37c2c54c67bb9ab739163e0a6b76f`。`H` 是现有 H200 环境根，`D` 是该根下的本轮专属目录，`GPU_UUID` 和主机名只保留在私有回执。通过 `git archive` 建立固定源码副本，主控对来源文件及固定输入包逐项校验。机器离线，没有更新环境。

```bash
# 唯一一次设备租约。下方子命令由控制器逐一生成
cd "$D/src"
"$PY" scripts/timeline_window_runner.py execute --root "$H" --uuid "$GPU_UUID" \
    --run-id timeline64_20261225_111130 --ticket lease01 \
    --revision d287429d77c37c2c54c67bb9ab739163e0a6b76f
"$H/worker/bin/python" scripts/bench_visual64_run.py check --root "$H" --pack "$D/pack" --out "$D/check"
"$H/worker/bin/python" scripts/bench_visual64_run.py measure --root "$H" --pack "$D/pack" \
    --out "$D/$config/r$round/a1" --config "$config" --round "$round" --attempt 1 --checks "$D/check"
```

主控使用 `campaign_locks` 的主机与物理 UUID 文件、排他非阻塞锁和单次原子回执。锁由子进程继承，批前确认空闲。输入在计时前读入主机内存，计时期间不传输归档。主控首个校验和后续 16 个独立进程全部退出 0。四轮起始顺序为 R4、L4、L16、D32，按该次序循环左移。每个任务键只有 `attempt=1`。计时批次约在 2026-12-25 11:25:30–11:29:31 UTC，驱动 560.35.05，PyTorch 2.7.0+cu126，设备端原 Worker 线程和 SDPA、TF32、精度见 [perf_env.json](perf_env.json)。锁已释放、结束后显存占用 1 MiB、GPU 利用率 0%。无新增训练或仿真。

### 异常和验收

- A 初次证据提取误写 `last_tick`，改回 `last_touch_tick`。早期审计误将派生包哈希当原始轨迹哈希，按两种归档分别核对并检查每场共有的 20 个数组。[逐场来源](recog/nominal_sources.csv)保留差异。
- B 首次校准的临时变量被数组遮蔽。保留首次输出与其余四个片段的补充日志，重放五个试读样本一致。重叠片段冲突经原帧复核。历史 DEFLATE 缓存不能按帧独立解码，仅核对目录 CRC 和段内数值，未全量重建或复哈希视觉特征。
- C 首次打包误用不存在的元数据属性，正式测量前已改用 HDF5 原生属性，原目录 `pack_init_failed` 保留。输入包 SHA-256 为 `3b8e4196aaa099f25188b9c83714fffc1018d13a72905b647ef60f7bbc1cbca4`。原 Worker 的 `checkpoint / validate_plan / load` 完整执行。
- 主控首次原图交叉检查未定位 HDF5 过滤插件，显式设置项目插件路径后通过。首次补充绘图沿用只找主事件的索引，未生成第二次探查示例，改由事件键和明确的 `secondary` 标志取图。原四张主图逐字节保持一致。全部七张图从源记录复算后再次核对通过。
- 最终专项 83 项、前向 7/7、全库 398 项均通过。[运行日志摘录](TESTS.md)含退出码和版本。覆盖同刻允许、左填充、跨段和未来帧拒绝、重复任务与错误 SHA、样本漂移、缺批次、异进程、分组轴、恒等路径、补充事件不得改写主票。基线到代码交付点只新增 41 个独立脚本和 10 个测试文件。未改变原生模型入口。

```bash
export CUDA_VISIBLE_DEVICES="" PYTEST_ADDOPTS="-p no:cacheprovider"
python -m pytest -q tests/test_timeline_*.py tests/test_bench_visual64_*.py
python scripts/check_forward.py
python -m pytest -q tests/
git diff --check d762fa1402af68149d91988470d711337334e54f HEAD
```

本地原始路径统一在 `runs/timeline64_20261225_111130/`。公开重算不触碰 `runs`。复算器的 `export` 和 `seal` 只用于主控生成新包，已有目录和校验清单拒绝覆盖。本轮已停止，不续跑任一 GPU 任务。
