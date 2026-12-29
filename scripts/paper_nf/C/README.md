# Recog 07 自然接触、历史位置和后续动作

本分析只读 Adaptive 终局。按实际发出指令的请求对齐，所有计数均为开发集描述。原表、无明确选择的 NF 增量和压缩录像复查分开保存。复算无需模型、联网或仿真。

## NF 的时间重叠

以横纹盖的位置为线索。当前两路都未检出且实际选入的过去帧至少一路检出，计为一次「历史独有」。下表每格的三个数依次为请求数、去重回合数、场景数。选择前严格排除发出选择指令的当次请求。无明确选择的轨迹单列。

| 请求范围 | T1 覆盖 | T1 历史独有 | T2 覆盖 | T2 历史独有 |
|---|---:|---:|---:|---:|
| 首次明确选择前 | 582 / 13 / 5 | 14 / 2 / 1 | 1282 / 35 / 15 | 78 / 10 / 6 |
| 其中首次触觉可读起 | 418 / 12 / 5 | 10 / 2 / 1 | 839 / 35 / 15 | 58 / 10 / 6 |
| 其中首触起始双帧仍在窗 | 78 / 12 / 5 | 3 / 1 / 1 | 181 / 35 / 15 | 15 / 5 / 4 |
| 其中任一匹配接触起始双帧仍在窗 | 174 / 12 / 5 | 6 / 2 / 1 | 354 / 35 / 15 | 34 / 10 / 6 |
| 无明确选择，全程 | 276 / 2 / 1 | 0 / 0 / 0 | 1380 / 10 / 8 | 35 / 3 / 3 |
| 含回访的全部转向 | 17 / 11 / 5 | 0 / 0 / 0 | 60 / 26 / 12 | 0 / 0 / 0 |
| 首次明确选择当次 | 13 / 13 / 5 | 0 / 0 / 0 | 35 / 35 / 15 | 0 / 0 / 0 |

- T2 选择前有 115 次当前不可见、过去可判的请求，其中历史补回 78 次。另有 25 次当前或历史不可判。78 次来自 11 段连续请求，5 段覆盖首个可读请求，6 段在转向后 4 或 8 步开始。T1 的 14 次都在 9003。相邻请求不能当作独立重复。
- T2 无明确选择的 35 次来自 9106 种子 2、9110 种子 0、9113 种子 0，分别有 14、14、7 次。其中 31 次在首个可读请求及之后，18 次仍有匹配的起始双帧。9112 种子 1 未确认首触。T1 有一场在首触前已发出选择，首次可读发生在原标注范围之外。
- T2 的 60 次转向有 54 次当前可见、6 次不可判。34 次转向横纹盖时均当前可见。T1 的 17 次转向均当前可见。T2 有 18 次转向在先前历史独有证据之后，分属 12 回合、5 场景。T1 对应为 1 次、1 回合、1 场景。先前支持位置的帧和与之重合的起始双帧都已移出。全部 NF 转向中，对应放弃事件的末次载荷也早于当前 32 帧窗口，不能据此外推其他接触或整条触觉流。
- 选择时 T2 有 34 次当前可见、1 次不可判，T1 为 12 次、1 次。两个队列均无当前双视角缺失且历史可判的合格选择请求。表中的零为观测到的命中数，条件恢复率为 N/A。先前有历史独有位置的 10 场和 2 场在选择时都已移出原视觉证据。各有一场仍保留先前与之同窗的触觉起始双帧，分别为 9104 种子 1 的 50–51 帧和 9003 种子 0 的 221–222 帧。请求 64 和 236 都选错交叉纹盖，均有历史位置判读不确定。
- 同一触觉信号按场内接触事件编号及同一对匹配起始帧追踪。首触、任意可读接触、与先前历史独有位置同窗的接触、转向前放弃的接触是不同条件。保留这两帧只说明输入可用。若两帧移出，仍可能有后续帧、其他接触或先前动作造成的状态变化。

## 指定案例与反例

9106 种子 1 在请求 52 的过去 16 帧为 21、23、…、51。固定相机在其中 21 至 31 的六个奇数帧可见横纹盖，33 不确定。31 是源图像，首次入窗为请求 32，历史独有从请求 36 开始。NF 首触在 2.44 秒，49–50 帧匹配右指，52 可读。NF 与 Full 在 72、V 在 76 发出撤离块，此时当前和历史均未检出位置。84 重新可见。120 发出转向块时 NF、V 两路可见，Full 固定视角可见，三组首次错触均已出窗。NF、V 在请求 152 发出首次选择，分别对应指令 152、154，均在状态 244 成功。Full 转向光滑盖并在 328 发出首次选择，D、DPX 在 64 就选了交叉纹盖，三者均超时。换到种子 0，NF、V、Full 中仅 V 成功，种子 2 仅 Full 成功。

代表请求在局部诊断前按终局记录固定。失败例按 T2 场景、训练种子升序，从原有明确选择且首个可读请求有历史独有位置的 NF 失败回合取首例，得到 9104 种子 1。其请求 64 已没有 31，仍有不确定的 33，指令 66 选错。该筛选不因无选择增量而改变。双向配对按同一顺序分别取与 D、V 严格匹配的首个胜、负。9100 种子 1 胜 D，9102 种子 0 胜 V，9100 种子 2 同时负于 D 和 V。后者共用一条 NF 记录。配对满足物理复位和首请求噪声一致，首包 RGB 不同。

这些记录支持描述位置可用性和随后发生的动作。注意力变化、读出或输出关联、完整操作收益需要各自的证据。无有效过去时 NF 屏蔽整个历史项，独立训练模型的首块动作差异不能归因于触觉。Full−NH 无法识别 NF 的历史增益，热图或局部梯度也不能单独验证任务收益。

## 输入、口径与字段

- `inputs/` 由终局控制回执、原生请求和评分生成。600 场的 66,913 次请求均逐项核对身份、步长、实际执行前缀、触觉与视觉索引、历史长度、权重和文件摘要。原位置标注在 510 场从初始请求至首选当次，共 21,358 次。原表不覆盖首选之后或无明确选择的请求。
- `increment/` 只对 NF 12 场无选择回合补 1,656 次请求。验证原生回执、请求、轨迹和两路原图摘要，调用原 `geometry`、`classify_frame`、`binocular`。沿用按实测物体顺序定位横纹盖、原图与缩放图双尺度一致判据。当前两路都未检出时再判所选历史。保存 1,850 个场内帧的双视角判读和判定理由。原评分器遇无选择会提前返回，本入口单独遍历真实请求，未设虚拟选择事件。其余模式沿用终局标注。
- `inputs/video_review.csv` 是独立压缩录像复查。复用已有 9106 记录，另单路解码 17 场相关片段。9106 压缩记录缺少历史不确定帧列表，无法确认时保留未知。无选择组 1,656 次判读与无损增量有 10 处分类差异，38 次转向完全一致。原有四次不确定转向中 9103 种子 2 请求 304 在录像判为可见。所有主表采用原标注或无损增量。
- `history/history_events.csv` 按回合，`history_requests.csv.gz` 按发出动作的请求。键为终局 `key` 和零基控制步 `t`。物理载荷 tick 为 100 Hz，控制 20 Hz，指令 t 的请求是 `4*(t//4)`。实际发出 1–4 步。触觉起始双帧需与同侧载荷匹配并满足确认时钟。V 仅有传感记录，`policy_read` 为空。NH 即使长度掩码为真也使用重复当前帧。历史索引含填充，`past_distinct` 只计严格过去。当前双视角各重复 4 次，触觉使用含当前在内的 32 帧，左端补当前段首帧。
- `current_agent/current_wrist` 取 1、0、−1，依次为可见、未检出、不确定。空值为未标注。`position` 分为 `current/history_only/neither/unknown`，另列 `no_past` 和 `unannotated`。当前可见时未另判过去增量，不能把空列表理解为过去不可见。位置与纹理分别记录。纹理名称来自环境对象身份，未判定像素中的纹理或物理材质。自然策略回合无配套专家下一目标。`next_event` 为随后的首个已记录行为标记，`issued_here` 指对应指令由本次请求发出，不用其推断意图。
- `history_turns.csv` 和 `history_choices.csv` 逐次记录 652 次转向和 510 次首选。错触后确认放弃、下一接触为另一盖时，沿用连续三条已发目标距该盖不超过 60 mm 且实测距离缩短的原转向判据，允许回访。首选取最早闭夹牵引或载荷提起对应指令。空事件不适用。`earlier_pair_frames` 与 `matched_pair_frames` 为「事件编号@起点-确认」列表。`same_pair_in_window` 在有先前重合时追踪二者交集，空值表示无先前可比双帧。`rejected_pair_in_window` 对转向用其来源事件，对选择用发令时已确认的最后一次放弃。`prior_frame` 是先前补回位置的最晚源帧。
- `history_coverage.csv` 给出重叠条件的分母、命中请求、回合和场景，不跨行相加。`history_scenes.csv` 拆至场景和模式。`history_windows.csv` 合并连续命中，按 `source`、`phase` 分辨增量与选择前证据。`history_video_check.csv` 只做压缩录像核对。`history_sources.csv` 列输入摘要。`case_selection.csv`、`case_9106.csv`、`representative_requests.csv` 分列配对、关键帧和六次局部诊断请求。图源和数据映射在 `figures/figure_index.csv`。

## 复算

从仓库根目录执行。D 为终局目录，B 指向含 `inputs/`、`increment/`、`history/`、`figures/` 和各自校验标记的交付根目录，O 为新的空复算根目录。公开表复算只用 Python 标准库，出图用 Matplotlib 和 DejaVu Sans。

```bash
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD/scripts:$PWD${PYTHONPATH:+:$PYTHONPATH}"
D=docs/results/adaptive_20261229_013742
python -m scripts.paper_nf.C.report --source "$D" --inputs "$B/inputs" --increment "$B/increment" --out "$O/history"
MPLCONFIGDIR="$O/mpl" python -m scripts.paper_nf.C.figures --tables "$O/history" --out "$O/figures"
diff -r "$B/history" "$O/history"
diff -r "$B/figures" "$O/figures"
python -m pytest -q -p no:cacheprovider tests/paper_nf/C
python tests/paper_nf/C/check_bundle.py --root "$B"
```

仅在有授权本地档案时才需从原件提取。R 指原 Adaptive 运行目录，P 下按 `NF_s{seed}/{scene}/READY` 和同级 `rawscene/` 组织。四列 TSV 为训练种子、场景、归档相对索引和 SHA256。可在未提供 TSV 时省略 `--manifest`，逐文件核验照常执行。需要已有的 NumPy、SciPy、OpenCV、PyAV 和仓库依赖。命令不会启动推理或仿真。

```bash
python -m scripts.paper_nf.C.extract --source "$D" --run "$R" --out "$O/inputs"
python -m scripts.paper_nf.C.increment --source "$D" --raw-root "$P" --manifest "$M" --out "$O/increment"
diff -r "$B/inputs" "$O/inputs"
diff -r "$B/increment" "$O/increment"
```

各输出目录要求未占用。使用同一版本依赖时复算可逐字节比较。跨版本压缩、字体和绘图后端会影响文件摘要，应另比解压后表格、图源和布局。

## 可选补录全部无选择回合和选择后转向

上文描述原交付。不传 `--supplement` 时保留原报告和图。补录计划由封存的回合及接触表确定，按发出动作的规划请求计数。下表为覆盖目标，实际位置判读以补录后的表为准。

| 来源 `source` | 范围 | 回合 | 请求 | 转向 |
|---|---|---:|---:|---:|
| `original` | 原明确选择至首选当次 | 510 | 21,358 | 424 |
| `increment` | 原 NF 无明确选择 | 12 | 1,656 | 38 |
| `non_nf_no_choice` | 其余策略无明确选择 | 78 | 10,764 | 169 |
| `post_choice_turn` | 首选之后仅取已记录转向当次 | 18 | 21 | 21 |
| `unannotated` | 其余选择后请求 | — | 33,114 | 0 |

最后一组转向的 18 场已有首选前记录，回合数不跨行相加。完整标注范围包括 33,799 个请求及 652 次转向。90 个无选择回合的 12,420 个请求均与首选前的 20,848 个请求分列。NH 的历史投影重复当前帧，V 的传感器读数与策略触觉输入分开。选择后仅能追踪已标注时刻曾出现的线索，未标注时段是否出现线索未知。连续命中窗口不会跨越缺口。

主控按清单验证归档 SHA256 并逐场解压。PLAN 为新 TSV 文件，PARTS 为只含本次各键输出目录的根目录，KEY 为清单中的终局键。RAW 直接含 `completed.json`、`requests.json`、`trace.json`、`trajectory.npz` 和 `raw/{agentview,wristview}.rgb`。单场接口为 `scripts.paper_nf.C.supplement.annotate_one(source, rawscene_dir, key, out)`，路径可传字符串或 Path。返回写好 READY 的新目录。几何配准使用固定相机首帧，逐请求仅判当前两路和需要核对的实选过去帧。对照原生回执验证文件 SHA256，校验整场实际请求和执行前缀。归档摘要字段为终局索引记录，单场函数不读取压缩包。

```bash
python -m scripts.paper_nf.C.supplement plan --source "$D" > "$PLAN"
python -m scripts.paper_nf.C.supplement one --source "$D" --rawscene-dir "$RAW" --key "$KEY" --out "$PARTS/$KEY"
```

96 个键写好后合并到新目录 S。合并核对单场摘要、原请求审计、双尺度判读和补录时点。S 只含 `audit.csv`、`views.csv.gz`、`visibility.csv.gz` 及校验文件。重建表格和图只用 D、B 下的 inputs 与 increment、S，不依赖单场目录或原图。O 为新的输出根目录。

```bash
python -m scripts.paper_nf.C.supplement merge --source "$D" --inputs "$B/inputs" --parts "$PARTS" --out "$S"
python -m scripts.paper_nf.C.report --source "$D" --inputs "$B/inputs" --increment "$B/increment" --supplement "$S" --out "$O/history"
MPLCONFIGDIR="$O/mpl" python -m scripts.paper_nf.C.figures --tables "$O/history" --out "$O/figures"
python tests/paper_nf/C/check_bundle.py --base "$B" --supplement "$S" --root "$O"
```

扩充版 `history_scope.csv` 按来源及阶段汇总全体覆盖，按策略和队列拆分见 `history_coverage.csv`，其中 `turn_after_choice` 单列。逐请求、转向、首选表中 `t` 和 `time_s` 是发出时刻，`visible_past`、`visible_past_s`、`displacement_mm` 以竖线分隔并逐项对应源帧号、源图时刻（秒）、该帧至发出请求时横纹盖中心的三维位移模长（毫米）。未检出历史独有位置时三列留空。位置在历史中可见不保证其后未移动。
