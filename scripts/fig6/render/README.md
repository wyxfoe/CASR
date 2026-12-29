# 图 6 的纯 CPU 重绘

在解压后的包根目录执行。以新目录 `redrawn/` 为默认输出，不改写交付件和原始证据。

```sh
python3 07_rebuild/redraw.py
```

脚本进入时即隐藏 CUDA，固定单线程数值库。仅使用本目录的 Python 源码、`data/`、`config.json` 与 `fonts/`。
无需模型、GPU、网络、仿真或相机渲染。离线环境应事先备好依赖。若需配置独立 Python 环境，可在有包源或本地 wheel 的环境执行以下命令。

```sh
python3 -m venv .fig6
.fig6/bin/python -m pip install -r 07_rebuild/requirements.txt
.fig6/bin/python 07_rebuild/redraw.py --output proof01
```

参考环境为 CPython 3.10.12、NumPy 1.26.4、Pillow 9.0.1、ReportLab 3.6.8、FreeType 2.11.1，Linux x86-64。
精确版本见 `requirements.txt`。可在其他兼容环境重绘，栅格化、字距、压缩库的差别可能改变文件字节。
Lato Regular 与 Bold 随附 SIL Open Font License。PDF 嵌入字体子集。SVG 内嵌所有图像，
保留可编辑文字，编辑时先在系统中安装 `fonts/` 的这两份字体以保留字距。

## 只改一个配置文件

编辑 `07_rebuild/config.json`，或以 `--config my_figure.json` 指定副本。已有输出时另加 `--output proof02`。
默认参数完整复现冻结协议。改动后的版本应另存并注明与主图的差异。

| 字段 | 取值与含义 |
|---|---|
| main_track | 主例默认为 T_353，预设对照为 T_285 |
| scenes、tracks | 例如 [9106] 与 ["T_353","T_359"]，空列表保留全部。仅筛选输出页，图 (c)、全套色标与原始汇总仍使用原 13 条轨迹。若筛选未包括主例，使用所选首条作为编辑预览 |
| early_reference、late_reference | 早槽可选 25、27、29、31，晚槽可选 41、43、45、47，必须同时位于该槽的三个窗口。改显示帧不会改变原始输入或第 27 帧冻结的目标分析 |
| crop_xyxy | 左上、右下像素边缘坐标，模型坐标系 0–256，方形区域边长至少 32，原始像素边缘取最近整数。默认原幅，局部放大图另用盲标质心定位。整槽质量仍按完整 16 格计算 |
| heat_opacity | 0 到 1，所有图共用，默认 0.65 |
| limits_percent | weights 与 difference 默认为 null，按 DESIGN.md 的全局规则计算。显式上限分别用百分数和百分点，不允许裁掉任何已显示值 |
| raw_palette、difference_palette | 从低到高的十六进制颜色，原始权重色标为平方根，差值为对称线性 |
| source_colors | 原轨迹来源配色，Vision 用圆点，CASR 用方点 |
| annotations、font_scale | 是否标注已确认的瓶盖，字号比例默认为 1 |
| panel_order | a、b、c 的任意排列 |
| formats、dpi | svg、pdf、png 的非空子集，默认全选，PNG 为 600 dpi。独立叠层 PNG 采用底图实际像素，整页透明标注层使用最高 300 dpi |

## 数据与可追溯性

- `data/index.json` 记录冻结轨迹、每个图像的来源与分辨率、原始权重路径和 SHA-256、配对状态与盲标 ROI。所有路径相对。完整源包中的 01、02、03 路径仅作来源索引。重绘只依赖本地 `data/`。READY 核对索引，索引核对每个输入字节。
- `data/T_*/tNNN.npz` 的 `V_main_hist` 或 `NF_main_hist` 为 [2,2,4,4]，轴顺序是相机、时间槽、行、列。相机为外部、腕部，时间槽为早、晚。当前 `*_main_cur` 为 [2,4,4]，NF 触觉 `NF_main_q` 为 [2,8]，左指在前。无读出时无该字段。所有矩阵为原始概率，未乘门。
- `main` 等权平均 20 次评估、8 个头、动作位置 0–3。`tau0` 仅用第一个实测 τ=0 调用，`all16` 使用 20 次评估的全部 16 个位置。只保留前四位置的部分缓存不生成 all16。完整逐头与未聚合投影在完整源包 03_attention 内，按实际留存范围提供。
- `gates` 是原策略真实回执，维度为 [20,16,3]，依次为直接、查询、历史门。−1 为不存在的门。Vision 没有查询门。只对有原始门或合格交叉读出的 CASR 作图。流时间按真实调用记录绘制，缺失记录单列固定中点法时间表，图以虚线标示，CSV 中 `tau_logged` 留空。该时间表以 FP32 计算并与每条有实测 τ 的缓存逐位核对。
- `04_layers/T_*/base` 为独立无字底图，`maps` 为可编辑格、透明热图和无标注叠加，`annotations` 分离箭头、ROI、网格、折点与文本。矩阵和原图可通过 `06_data/fig6/panel_index.csv` 对照。所有 SVG 的图片均为内嵌 PNG，可替换。
- `05_figures/index.html` 用浏览器离线打开。`fig/spatiotemporal_retrieval.pdf` 是通栏主图，`figure.tex` 保留原标签，`include.tex` 是替换文件路径的单行代码。`atlas.pdf` 按冻结顺序收录轨迹，`supplement` 单列双相机及门曲线。
- `06_data/fig6/requests.csv` 是 39 条控制时刻，`changes.csv` 是每条轨迹 52−48 和 56−48。E 为外部早期槽，agent_late 为外部晚期槽，wrist_early、wrist_late 为腕部两槽。target、distractor 为对应格占全部历史的份额，带 cond 的列使用外部早期槽分母。tv64 与 tv_early 分别是两模型完整 64 维和早槽条件分布的总变差距离。近零分母 ≤1e−12 或粗格归属不可靠则对应条件量留空。
- 所有 CSV 保留概率或原始差值。作图时乘 100，绝对份额单位为 %，有方向的差异为百分点。NF_minus_V 永远按 CASR 减 Vision。跨时刻先求各模型自身变化，再作差。头、动作、格子和流调用均不作为独立重复。
- `source_only.csv` 仅描述每条轨迹原策略自身的变化。来源可见时，`requests.csv` 与 `changes.csv` 也保留各单模型的真实数值。配对字段只允许两份完整且输入、噪声、种子与原预测均通过核对的键进入。缺失为留空或 N/A，绝不补零。
- `summary.csv` 中 population=paired 和 source_only 分开。value 先在场景和训练种子的组合内平均各来源，再于场景内平均种子，最后等权平均场景。trajectory_mean 是轨迹直接等权平均。positive、zero、negative 均逐轨迹计数，n_tracks、n_groups、n_scenes 给出有效分母。各指标独立判断缺失。
- `motion.csv` 记录窗口、7 关节姿态变化和当前图像差异，原始手指变化量单位为米。图像平均绝对差按 0–255 统计，不能解释为物理位移。若有相机几何，另列腕部位移和角度。`roi.csv` 为第 27 帧的可见位置及粗格，所有像素按图像左上边缘为原点，所有下标从零起。视觉特征已有上下文混合，粗格权重不能解释为像素定位精度。
- `06_data/fig6/manifest.json` 列出每个重绘文件的 SHA-256，`READY` 核对 manifest 本身。独立复核使用新的输出目录。
