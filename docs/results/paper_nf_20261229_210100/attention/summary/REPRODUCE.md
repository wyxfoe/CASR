# 六次 NF 诊断的来源和复算

脚本和测试在 `scripts/paper_nf/E/`、`tests/paper_nf/E/`。独立本地分支 `research/casr-nf-evidence-20261229_210100-E`，提交 `b2dcea942bdeb58c7a8a465e033974830e411aa0`，父提交 `ae61eb877813e4ac85a1f6383f8962d1ec564b39`。未推送。

## 身份与数值链

只读 `adaptive_20261229_013742` 的 `control/live_final` 和公开终局。快照时间为北京时间 2026-12-29 20:34:20。冻结请求表的 SHA256 为 `27493b462f2a8814f9e01e2b7a661c9c246d3916342604a1d554469e326e8dc6`。两个归档键分别为 T_353 和 T_285。封包比对压缩包、成员、原生判定、训练签收、终局逐场表、图像时钟、实发前缀长度和规划记录。原始 Worker 没有存储逐头注意力，只保存目标、噪声、门和用于校验输入的指纹。

主控已经使用原部署修订 `5dd196eb02bfe2a350563ba02daa27f597ebdcae`、原 8,000 步权重 `b44c67a053882a665c23639682d429a6171524740367b97fac6d0e923e6c3c5d`、NVIDIA H200 和 PyTorch 2.7.0+cu126。沿用 FP32 high、视觉 BF16 autocast 及冻结特征 FP16 舍入，走原 Worker 初始化、handshake 和 plan，逐条 batch 1。只挂无返回值的观察钩子，不改变执行。共 6 次，均已结束。私有 `probe/COMMAND.md` 是执行记录，复算只读原来的投影，无需再次调用模型。

四项输入为图像、双指、本体和历史长度，24 个指纹全同。噪声及反归一化动作各 768 个 FP32 标量、门共 5,760 个 FP32 标量逐字节相同。门中有 1,920 个 gf = −1 缺项哨兵和各 1,920 个 gq、gh。10 步显式中点积分共调用 20 次。保存网络实收 τ，按原生网格核对。请求 t、流时间 τ、动作位置 i 分列。Recog 07 生成 t 至 t+15，实发 i = 0–3。

实际投影后的 Q/K/V 按 8 头、每头 64 维拆分。CPU 以 FP64 计算 `W = softmax(QKᵀ / 8)`，在每头的记忆轴归一化。原 SDPA 无逐 token 掩码和 dropout。逐元素比较 `WV` 与真实 SDPA 的拼头结果，按 `abs(error) <= 5e-5 + 5e-5 * abs(actual)` 判定。360 次调用，2,949,120 个读出元素全部通过，最大绝对误差 3.9230143e-6，最大误差与对应容差之比 0.02701 以下。CPU 还按 FP32 原值逐项核对 `X + gq U` 与 `Y = C + masked(gh R)`。历史有效性由 length > 0 决定，按样本施加于历史残差。独立双精度 einsum 检查全部 1,720,320 个逐头权重，最大差 6.67e-16 以下。详见 `crosscheck.json`。

## CPU 复算

从仓库根目录执行。使用已有环境及已授权的输入目录。CASR_RUNS 指向历史运行的上级，P 指向本批私有根，NEW 指向独立空目录。公共绘图只需要 TABLES 指向完整的脱敏表目录，保留 manifest.json 与 READY。输入目录只读，各输出子目录必须不存在。

```bash
set -eu
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD/scripts:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export MPLBACKEND=Agg MPLCONFIGDIR="$NEW/mpl" TMPDIR="$NEW"
python -m scripts.paper_nf.E.figures --tables "$TABLES" --out "$NEW/public_figures"
python -m pytest -q -p no:cacheprovider --basetemp="$NEW/test_tmp" tests/paper_nf/E tests/adaptive/test_nf_clocks.py tests/adaptive/test_first_packet.py
```

私有输入复核使用同一环境。只读 `M/requests` 下带 READY 的原始场景和 `M/projections` 的完整私有回传，不调用 GPU。没有逐头复核要求时可省略 `--heads-out` 和 `check` 一行。

```bash
RID=adaptive_20261229_013742
for scene in 9106 9104; do
  python -m scripts.paper_nf.E.prepare --public "docs/results/$RID" \
    --live "$CASR_RUNS/$RID/control/live_final" \
    --selection "$P/C/requests/representative_requests.csv" \
    --raw "$P/M/requests/NF_s1/$scene/rawscene" --out "$NEW/packets/$scene"
done
python -m scripts.paper_nf.E.tables --packets "$NEW/packets" --projections "$P/M/projections" \
  --out "$NEW/tables" --heads-out "$NEW/heads"
python -m scripts.paper_nf.E.check --tables "$NEW/tables" --heads "$NEW/heads" --projections "$P/M/projections"
python -m scripts.paper_nf.E.figures --tables "$NEW/tables" --out "$NEW/figures"
diff -rq "$P/E/probe/packets" "$NEW/packets"
diff -rq "$P/E/tables" "$NEW/tables"
diff -rq "$P/E/figures" "$NEW/figures"
```

在本机同一环境的新目录复算，两场输入包、全部表格和三图的 PDF、SVG、PNG 与初版交付逐字节一致。不同 Matplotlib 或字体版本可能改变文件字节。所有图均依赖 CSV，可以独立重画。

## 数据字典

- `attention.csv.gz` 有 1,920 行。每行按请求、流调用、动作位置索引。current、touch、history 分别有 32、16、64 个列，均为 8 个头的算术均值，各自求和为 1。gq、gh 为门原值，issued 表示该位置进入控制前缀。
- `tokens.csv` 共 672 行。按键、请求、记忆、token 联结。视觉依次按相机、时间槽和行优先 4×4 格排列。历史输入按顺序分成两组各 8 个位置，索引仅表示池化分组。触觉先左后右，每指 8 槽。两层 Conv1d 的核与步幅为 3/1、4/4，第 j 槽在 32 行原输入上的结构感受野为 [4j−1, 4j+4]，裁至 [0,31]。
- `summary.csv` 的 issued 前缀为前 4 个位置，all 为全部 16 个。对应动作对数分别为 6 和 120。head_tv 先逐头计算总变差，mean_tv 先平均头再计算。每对分布的总变差为一半的 L1 距离，固定流调用比较位置，最后等权平均。未将权重乘以查询门或历史门。
- `checks.csv` 逐请求、流调用、记忆列出真实读出校验。原始归档、部署、权重、输入和输出指纹见 `sources.csv`。表格数值用比例，图中注意力用百分数，门始终为 0–1。图中平方根色标只变换颜色。所有索引从 0 开始。
