# Fig. 6 核验与恢复说明

本轮证据来自冻结的 Cap Retrieval 记录。工具只在独立目录生成结果，未修改原 E 入口、默认模型、策略管线或实验注册表。未开放的 H20 冷档和 H200 执行环境没有替代数据源。

## 只复现公开统计预览

从仓库根运行，所有代码入口均使用模块路径。以下命令需要 Python 和 NumPy。新的 SVG 仅含文字和几何元素。

```sh
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
D=docs/results/fig6_20261230_031417
python3 -B -m scripts.fig6.verify.preview --data "$D/data" --out preview.svg
cmp preview.svg "$D/source_only.svg"
(cd "$D" && sha256sum -c SHA256SUMS)
```

## 授权包的画面与数值

两份包都能从实际保存的数值重新生成全套图。每份包根目录先校验 `00_index/READY`，再按 `00_index/SHA256SUMS` 校验载荷。变更配置前请保留原版。锁定环境的普通重画只执行以下命令。

```sh
CUDA_VISIBLE_DEVICES='' python3 07_rebuild/redraw.py
```

- 逐轨迹浏览页、主例和对照例、图册与补图在 `05_figures/`。轻量版从本地均值、底图、标注和绘图源码生成缺省的重复导出件。源包保留三份原封四路归档与所有可得高分辨率和模型分辨率素材。旧归档内部原始收据带有历史机器路径，只能留在授权存储。
- 代表帧、视角、裁剪和权重的对应见 `00_index/panels.csv`。完整包的 `03_attention/README.md` 解释未聚合 Q/K/V、读出、valid、gates、tau、逐头长表和矩阵。完整的 E 两键保留原始 projections 文件，原采集脚本在封存前作动作与噪声的字节级比对。源包的 raw 数组从同一请求的原包补入这两个字段，未作新前向。
- 24 个前缀缓存的 K/V 在原生调用间逐位相同，每个记忆只保存一份。各头 Q、拼头输出只有动作位置 0–3。没有重建缺失的 4–15，也没有把这些键计作完整复现。全部 39 个原始计划的门值均按实际存在的字段保存。Vision 省略触觉和查询门。
- 时间 TV 比较同一条记录内的两个时刻，独立于预定的模型间 TV。图中历史 64 个键按外部先于腕部、早槽先于晚槽、行优先排列。当前图 32 个键另行归一化。若早槽质量 ≤ 10⁻¹²，对应条件指标留空。
- 独立复算还要求 OpenCV 4.11 和 Poppler 命令行工具。完整包内可执行 `00_index/checks/README.md` 的独立流程，无需源码仓库。该复算查验现有输入与原始投影，不包含模型加载。

## 从受控材料核验

所有 CPU 步骤在非 L20 主机执行，先设置上文环境变量。令 `ROOT` 为完整包解压根，`OUT` 为未使用的私有目录。不能把新目录放在待核验的组内。

```sh
python3 -B -m scripts.fig6.verify.bundle check "$ROOT"
python3 -B -m scripts.fig6.verify.audit --root "$ROOT" --out "$OUT/analysis"
python3 -B -m scripts.fig6.verify.artwork --root "$ROOT" --out "$OUT/artwork.json"
diff -qr "$ROOT/06_data/independent/analysis" "$OUT/analysis"
cmp "$ROOT/06_data/independent/artwork.json" "$OUT/artwork.json"
```

`scripts.fig6.verify.sources` 另需原发布目录和 PyTorch 2.7。只以 CPU 生成器核对既有 draw 0 的字节。令 `RUNS` 为受控的原运行父目录，`UPSTREAM` 为该部署所用骨干源码根。此项可在新目录重建 sources 报告。

```sh
python -B -m scripts.fig6.verify.sources --reference "$D/reference" --results docs/results \
  --runs "$RUNS" --upstream "$UPSTREAM" --out "$OUT/sources"
```

当原生图像齐备时，按原始像素摘要逐张检查相机与左右指。仅有历史输入缓存时必须与相应请求的字段摘要一致。后续窗口中的已存历史行仅允许按原时间索引取回 t 及以前的帧，不引入未来观测。V 的原始请求在网络省略触觉前保留了双指字段的摘要。找不到同一源回合的原图时，摘要本身不能恢复该数组。

## 回放缺口

[原始观测准备](../../../scripts/fig6/inputs/README.md) 和 [逐键恢复入口](../../../scripts/fig6/replay/README.md) 给出受控位置和参数约定。先读取完整包内 `06_data/replay_status/jobs.csv`，区分等待文件、等待自身复现、等待原卡与完整复用。公开 `data/resume.csv` 只是摘要，不能直接启动作业。

10 个缺失整档合计 2,416,728,876 字节。只能从已授权的非 L20 存储恢复原始文件并按回执校验。若有新材料，应使用空白工作副本重建对应输入、台账与缺口。不得覆盖交付件或重复已完成的键。两个完整的 NF_s1 读出对应的交叉键必须核实原 probe6 租约身份。其余模型对需同一张独占 H200、同环境、batch 1、原策略先验证，再读取相同公共字段与噪声。绝不执行任何离线预测。H200 分支只经过 CPU 侧的接口与拒绝条件测试，本次没有验证实卡执行。

## 数值和版面验收

第二套 NumPy 实现将各投影重排为调用、动作位置、头、64 维特征，用 einsum 和 logaddexp 在 FP64 下复算。核对阈值为逐元素 `abs(error) <= 5e-5 + 5e-5 * abs(actual)`。同时检验有效掩码、归一化行和、查询门、残差、输出及逐头 CSV。TV 以归一化分布的重叠量独立复算，层级均值通过分组累加重算。完整数值覆盖 5,184 个表格单元、324 个二维矩阵、780 个门时点和 8,670 行汇总。主配对未通过的格子、时刻或缺项保持空值。

人工核查 T_353、T_285 和 T_359 的未叠加原始资料、双视角、接触时刻及图页。检查了 178 mm 通栏、字体嵌入、矢量文字、透明度、离散网格、图片方向和色条。独立审查者还复核了 3 个整档中的 5,404 帧、2,080 个对象投影、873 个可见掩膜和全部读出。图 (c) 在无配对时标记原策略来源并保留零分母。

测试分别在含 PyTorch 的归档环境和含 ReportLab 的绘图环境运行。两者均隐藏 CUDA。可按下列组合复验。第一组环境下将 `CASR_FIG6_INPUTS` 指向完整源包可打开实物测试。

```sh
export PYTHONPATH="$PWD/scripts:$PWD"
CASR_FIG6_INPUTS="$ROOT" python -B -m pytest -q -p no:cacheprovider \
  tests/fig6/inputs tests/fig6/replay tests/paper_nf/E/test_attention.py tests/adaptive/test_nf_clocks.py
python3 -B -m pytest -q -p no:cacheprovider tests/fig6/render tests/fig6/verify
```

两次重绘分别在新目录解压，隔离用户站点包、工作区和主目录。使用 CPython 3.10.12、NumPy 1.26.4、Pillow 9.0.1、ReportLab 3.6.8 和包内 Lato 字体。两套结果中各有 601 张 PNG、54 份 PDF、272 个 SVG 和 340 张 CSV 完全相同，另含清单和说明。仅 PNG 的逐通道复核覆盖每套 962,427,562 个像素。详细数值见 [roundtrip.json](audit/roundtrip.json)。
