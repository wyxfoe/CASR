# CASR Fig. 6 · Cap Retrieval

**封存状态为部分完成。** 原始事件核验通过 13/13 条轨迹。两模型在同一份输入上可配对 0/39 份请求，合格全量键 2/78。没有数据支持同输入下 Vision 与 CASR 的差异，也不能判定两模型相同。

[中文解读](FINDINGS.md) · [English report](REPORT_EN.md) · [核验和重绘](REPRODUCE.md) · [按键缺口](data/unresolved.csv) · [CPU 复核结果](audit/numerics.json)

![13 条原策略各自从 t=48 到 52 的变化及早期槽内时间 TV](source_only.svg)

这张统计预览不含私有图像。左侧是每条原策略自身在两个时刻的外部早槽注意力，右侧 TV 比较这条记录两个时刻的槽内分布。它们都不能替代同输入、同时刻、同种子的模型配对。

## 固定范围

| 项目 | 证据与结论 |
|---|---|
| 证据基线 | [c9a37c5](https://github.com/wyxfoe/CASR/commit/c9a37c55810116ac5284dec0be8b436d319578cc)，部署 [5dd196e](https://github.com/wyxfoe/CASR/commit/5dd196eb02bfe2a350563ba02daa27f597ebdcae) |
| 样本 | [13 条源轨迹](reference/trajectories.csv)，[39 个原请求](reference/requests.csv)，[78 个规划键](reference/replay_jobs.csv)，[6 份模型索引](reference/weights.csv) |
| 原始记录 | [时钟和哈希](audit/clocks.csv) 全部通过。3 份完整四路原档，4 条另有稀疏原生相机帧。[覆盖表](data/coverage.csv) 单列原生帧和真实模型输入 |
| 输入 | 原策略 33/39，双策略所需模态 21/39。6 条 Vision 轨迹的 18 个双指窗口均缺，6 个 t=56 当前双视角也缺 |
| 模型 | [6/6 历史文件摘要与训练、部署回执](audit/models.csv) 一致。本轮权重实物重算 0/6。触觉编码器、视觉骨干与四组归一化张量已核对 |
| 全量复用 | 仅 T_353、T_285 在 t=52 的 NF_s1，共 2 键、40 次历史速度场评估。另有 24 键仅保留位置 0–3，共 480 次留存调用，单列预览 |
| 缺口 | [76 个未完成键](data/unresolved.csv) 包括 37 个原策略键及 39 个交叉键。[52 个输入已备键](data/resume.csv) 中 31 个待原策略前向、19 个须先复现原策略，2 个须核实既有缓存的原 H200。另 24 个键缺输入 |
| 调度 | H20 冷档与 H200 执行节点在本会话不可访问，只读元数据请求也被沙箱拒绝。没有取得租约。新增前向、失败前向、重试、训练、闭环、相机渲染和 L20 接触均为 0。[执行记录](audit/run.json) 与 [逐键台账](data/calls.csv) |
| 版面 | 主例 T_353，对照 T_285。图 (c) 以原策略变化作带缺口标识的预览。跨模型差值和色条不生成。通栏 178 mm，最小字号 7.2 pt，PNG 为 600 dpi |
| 验收 | 两份独立解压包禁用 CUDA，各重绘 1,277 份文件，完整输出逐字节一致。[验收记录](audit/roundtrip.json) |

## 数据入口

- [主估计逐请求](data/requests.csv)、[逐轨迹变化](data/changes.csv)、[层级汇总](data/hierarchy.csv)。保留预先固定的 E、空间 TV 和有向差值的空分母。表格为概率或概率差，百分比和百分点需乘 100。
- [原策略描述](data/source_only.csv)、[同轨迹时间变化及敏感性](data/within_source.csv)。`temporal_tv64` 与 `temporal_tv_within_early` 只比较同一策略不同时刻。跨模型列 `tv64`、`tv_early` 保持缺失。
- [读出复算](data/readouts.csv)、[源码与回执核对](audit/sources.json)、[绘图核对](audit/artwork.json)、[逐页尺寸](layout.csv)、[冻结配置](config.json)、[色标](scales.json)。
- [英文图注](caption_en.txt)、[LaTeX 整图](figure.tex)、[单行替换](include.tex)。沿用 `fig:spatial_retrieval`。带图的 PDF、SVG、HTML 与原始大数组只在授权私有包内。图注保留未形成配对的声明。

## 私有包

| 文件 | 字节 | 解压后文件数 |
|---|---:|---:|
| `CASR_Fig6_Edit_20261230_031417.zip` | 150,644,238 | 1,585 |
| `CASR_Fig6_Source_20261230_031417.zip` | 1,819,799,343 | 5,694 |

包内打开 `00_index/index.html`。进入解压根目录即可离线重绘。依赖为 Python 3.10、NumPy 1.26.4、Pillow 9.0.1、ReportLab 3.6.8，字体及许可证随包提供。

```sh
CUDA_VISIBLE_DEVICES='' python3 07_rebuild/redraw.py
```

默认输出到新目录 `redrawn/`。仅用公开统计表也能重绘上方无图像预览，命令见[复核说明](REPRODUCE.md)。
