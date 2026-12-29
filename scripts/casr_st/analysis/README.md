# Cap Retrieval 第 4.4、4.5 节离线分析

方案见同目录 analysis_plan.md。冻结提交为 afebb1a833b68acdd5fc66e3679f8d2d0c888c27，
基准为 c9a37c55810116ac5284dec0be8b436d319578cc。入口只消费已完成的原生记录、
封存的数值表和控制端提供的自然回放与计时文件。没有训练、模型加载、仿真或调度入口。

## 使用已发布的数字复算

从包含本目录及旧版 docs/results 的仓库根运行。使用 lfpilot 环境，核验时
Python 3.10.22、NumPy 1.26.4、Matplotlib 3.10.9、PyTorch 2.7.0。
输入是发布包，复现目录和单独出图目录必须尚不存在。输出目录下生成 READY 与 SHA256SUMS。
同版本和字体环境下可以直接逐字节比较。其余环境应按数值表核对，图形后端可能产生字节差异。

~~~bash
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate lfpilot
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
export PYTHONPATH="$PWD/scripts:$PWD"
export TMPDIR="$D/tmp" MPLCONFIGDIR="$D/mpl"
mkdir -p "$TMPDIR" "$MPLCONFIGDIR"
module=scripts.casr_st.analysis
(cd "$PUBLIC" && sha256sum --quiet --check READY && sha256sum --quiet --check SHA256SUMS)
python -B -m "$module" --inputs "$PUBLIC/inputs" --out "$D/reproduction"
diff -qr "$PUBLIC" "$D/reproduction"
python -B -m "$module.figures" --plot-data "$PUBLIC/figures/plot_data" --out "$D/redraw"
for f in "$PUBLIC"/figures/fig[45]*; do cmp "$f" "$D/redraw/$(basename "$f")"; done
~~~

D 指本轮分析输出根，PUBLIC 指要核验的分析发布目录。使用新版本代码后
analysis_index.json 中的源码摘要会改变。比较旧封存件时须使用对应的代码版本。
inputs 下按 native、same、attention、timing 分开保存已校验的逐项数字，
旧历史表和事件定义由仓库中已锁定摘要的两个结果目录提供。

## 私有记录采集与生成

R 指各次运行的共同上级目录。N 是本轮根，D 是唯一分析输出目录。
每次重算时 TAG 改为未使用的名称。下列命令只读已同步到本地的记录。
先建立事件与历史清单，再接入主控实测。若已有封存输入，可直接复用。

~~~bash
N="$R/st44_45_20261230_022604"
D="$N/D"
OLD="$R/adaptive_20261229_013742"
PAPER="$R/paper_nf_20261229_210100"
module=scripts.casr_st.analysis
TAG=release
python -B -m "$module.history" --out "$D/history-$TAG"
python -B -m "$module.native" --adaptive-run "$OLD" --new-run "$N" --out "$D/native-$TAG"
python -B -m "$module.attention" --history "$D/history-$TAG" --paper-run "$PAPER" \
    --adaptive-run "$OLD" --index "$ATTENTION_INDEX" --out "$D/attention-$TAG"
python -B -m "$module.timing" --source "$D/native-$TAG" --index "$TIMING_INDEX" --out "$D/timing-$TAG"
python -B -m "$module" --native "$D/native-$TAG" --same "$N/M/same01" \
    --attention "$D/attention-$TAG/inputs" --timing "$D/timing-$TAG/inputs" \
    --out "$D/public-$TAG" --complete
~~~

- 新部署回执若与 control 分置，给 native 追加 --deploy-root 指向包含
  deploy_recog07_变体_s种子.json 的快照目录。默认按 control、train、rollout、media
  四棵原生树取证。只接收完整评分。主控保有训练、清单、回放和时钟的生产权限。
- 预览时可省去两个 --index 参数及 --complete。每组尚无完整终局时不画该消融。
  预览基线对照有明确标题与图注。--complete 要求新五组 300 场、完整可判的 NF
  回放、所有适用的独占本地测量。V、D 自然回放按可得程度列出。Current 缺席时
  仍可完成主分析。exceptions.csv 逐键列出缺项，缺项没有得分。
- 此轮 --same 读取主控 same01，SHA256SUMS 的 SHA-256 为
  28fe691824dfdf41d4a53713186a86ecf171931bc9cca8e8322598ef93a19827。
  独立私有复算可运行下面两行。公开复现仅需要双视角逐帧标签和摘要。

~~~bash
python -B -m "$module.pixels" --history "$D/history-$TAG" --raw-root "$N/M/pixels" \
    --adaptive-run "$OLD" --out "$D/pixels-$TAG"
diff -qr "$N/M/same01" "$D/pixels-$TAG"
~~~

## Current 封存后只读接入

在 native 命令上追加下面一组参数，沿用相同键去重。须使用经主控核准的摘要，
不对活动目录自行认定封存。未封存时省略整组参数，两个 Current 行标为 pending_table3。
同样的封存输入多次运行得到相同结果。不会修改、追加或派发任何 Table 3 行。

~~~bash
--current-run "$T3" --current-release "$T3_RELEASE" --current-sha256 "$T3_APPROVED_MANIFEST_SHA256"
~~~

该路径校验 Table 3 的 SHA256SUMS、evidence.json、models.csv、per_episode.csv、
video_index.csv 及原训练和部署回执。必须覆盖 6 个模型和 120 个终局，核对配对噪声、
初态、终局与同时具备轨迹及原评分的提起证据。逐场 stage 为 table3_terminal_lift。
只报告实际导出的两项终局指标。若本地另有完整原生归档，使用以下另一组参数，
对所有原始阶段重建后比对已封存的逐场表。

~~~bash
--current-run "$T3" --current-csv "$T3_RELEASE/per_episode.csv" --current-sha256 "$T3_APPROVED_CSV_SHA256"
~~~

## 控制端交换格式

- ATTENTION_INDEX 为 CSV。列为 mode,seed,scene,t,executed,checkpoint_sha256,
  receipt_sha256,input_verified,noise_verified,action_verified,gates_verified,qkv_verified,path,sha256。
  path 是相对索引目录的 NPZ 路径。五个核验标志均须通过，摘要、实发前缀、原门值、
  原归档和申请键还会在本地交叉核对。按 replay_requests.csv 的 natural_replay 键去重。
  旧例六条沿用逐项 Q/K/V 复算，不应在索引中重复提交。history 为 softmax 后的
  [20,8,16,64]，gates 为 [20,16,3]，可选 touch 为 [20,8,16,16]。
  可仅保存实发位置，此时动作维度由 16 改为 executed。未启用的门保持原值 −1。
- TIMING_INDEX 为 mode,path,sha256,exclusive。指向 adaptive_timing 逐次 JSON 或
  JSON.GZ，exclusive 为 1 或 true。固定 Cap Retrieval 验证片段 1201007，
  步 0、4、52 依次校验，稳态采用最后一步。按实际窗口取 Long 或 Short 的 replay.npz。
  输入边界为打包完成的 CPU 观测到 CPU 动作、门及噪声。batch 1，seed 0，独占 H200，
  FP32 high，关闭策略自动混合精度。总计时为同步墙钟。分项分别列墙钟与 CUDA events。
  检索无独立计时。设备、软件栈、输入边界、传感器与噪声的组合摘要保留为 cohort。
  已核验的历史 V、D 使用原 100 次测量，收到对应新测量时使用主控指定文件。
  跨机往返和工作端时间按原始请求池化。仿真等待不支持真机时限结论。

## 表与图

- per_episode.csv 每个模型、训练种子和场景一行。per_seed.csv 的 all 与逐种子不能相加。
  原生阶段从实际执行指令和状态重建。stage_metrics.csv 的 basis 区分回合、接触和中位数。
  空值表示不可用或无分母，unknown 与 ineligible 单列。成功和提对分别计数，超时仍进分母。
- paired_effects.csv 给出两臂原始交叉计数、配对差和四臂交互。paired_keys.csv.gz 是逐键值。
  paired_lifts.csv 把成功差按双方提起状态分成四格，贡献都使用全部共同键作分母。
  all 是主分析，strict 按原始 reset 和 initial 的关节、物体和碗位姿筛选。
  缺键时 delta_pp 使用有共同键的场景等权，pooled_delta_pp 为逐键池化值。
- history_phases.csv 的 den 扣除完全未标注的尾段，请求总数另列。固定 109 次中，
  history_coverage.csv 为 Long 后缀曲线，same_input_coverage.csv 为同输入的实测两窗，
  same_input_pairs.csv 为状态交叉表。Short 与最近 8 帧的分歧列在 short_vs_last8.csv。
  转向的补回分母为空，conditional_pct 留空。77 次转向可含回访。
- attention_by_event.csv 对每个事件先按回合再按场景平均，*_n 为实际可用数量。
  attention_matched_events.csv 给出同场景同种子同阶段的自然观察差异。
  same_position_class 仅表示粗粒度标注一致，不能推出输入相同。
  图中 4×4 格按相机及时间槽各自归一化。发布包不含原始画面、传感图、投影或权重。
- figures 内含两张双栏矢量 PDF、编辑文字 SVG、300 dpi PNG、英文图注与八份面板数值。
  效率三线表使用 booktabs。所有图表通过发布目录的总校验清单核对。
