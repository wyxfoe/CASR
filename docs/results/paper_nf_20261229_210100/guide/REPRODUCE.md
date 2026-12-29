# D 交接与复算

本地分支 `research/casr-nf-evidence-20261229_210100-D`，提交 `a3fff4beb3e20bd21178f1911f6c666fe277da16`，直接基于 `ae61eb877813e4ac85a1f6383f8962d1ec564b39`。Git 仅含 `scripts/paper_nf/D/` 与 `tests/paper_nf/D/`。主控集成时可引用 `timing/` 的计时表、证据索引及说明。`fr3/` 含私有原图和可视化，请保留在本地。`VERIFY.json` 保存独立复核数字和交接摘要。

## 运行条件

在仓库根目录的 Bash 中运行。变量 `LFPILOT` 指向已有环境根，`RUNS` 指向已授权的 runs 根，`FR3_CACHE` 指向含 `ep195.npz` 的 cache_all 目录，`FR3_SOURCE` 指向 long 的 LeRobot v2.1 目录。`HANDOFF` 指向当前 D 交接目录。`DEST` 指向另一个尚不存在的私有目录。下列命令按顺序执行，默认只读终局输入，拒绝复用已有产物目录。

本机核验版本为 Python 3.10.22、NumPy 1.26.4、PyArrow 25.0.1、Matplotlib 3.10.9、Pillow 12.3.0、pytest 9.1.1。图中文字使用 DejaVu Sans。字体与库版本改变时图件字节可能改变。独立检查 PDF 用到 Poppler 的 `pdfimages`、`pdftotext`、`pdffonts`。

```bash
set -eu
umask 077
mkdir "$DEST"
mkdir "$DEST/cache" "$DEST/tmp"
export PATH="$LFPILOT/bin:$PATH"
export PYTHONPATH="$PWD/scripts:$PWD:$RUNS/fm_boundary_20261225/checks_av/deps"
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 ARROW_IO_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg TMPDIR="$DEST/tmp"
export MPLCONFIGDIR="$DEST/cache" XDG_CACHE_HOME="$DEST/cache"
```

## 公开主表与测试

```bash
python -m paper_nf.D.efficiency --results docs/results --out "$DEST/public"
sha256sum "$DEST/public/efficiency.csv"
python -m pytest -q -p no:cacheprovider --basetemp "$DEST/tmp/tests" \
  tests/paper_nf/D tests/adaptive/test_{audit_latency,timing_core,timing_report,wall_time}.py
```

公开输入足以复算主表及来源清单。公开路径下 `timing_checks.json` 的 `private_inputs` 为 `not_checked`。40 项测试通过，其中本轮新增 14 项，其余覆盖原计时核验、计时核心、计时报告和墙钟分解。主表 SHA-256 为 `25ff4108e96ea15bf3eab17b98948df3aee7d8f708d42b5f10389726e6b895fb`。

## 原回执与 FR3 图件

```bash
python -m paper_nf.D.efficiency --results docs/results --runs "$RUNS" --out "$DEST/timing"
python -m paper_nf.D.fr3 --archive "$RUNS/fr3_subtasks_20261217" \
  --cache "$FR3_CACHE" --source "$FR3_SOURCE" --out "$DEST/fr3"
python -m paper_nf.D.figure --source "$HANDOFF/fr3" --out "$DEST/redraw"
for item in efficiency.csv timing_sources.csv; do
  cmp "$DEST/public/$item" "$DEST/timing/$item"
done
for item in timing fr3; do
  diff -qr "$HANDOFF/$item" "$DEST/$item"
done
for item in fr3_ep195.{svg,pdf,png}; do
  cmp "$DEST/redraw/$item" "$DEST/fr3/$item"
done
for item in timing fr3 guide; do
  (cd "$HANDOFF/$item" && sha256sum --check READY && sha256sum --check SHA256SUMS)
done
```

已在干净工作树、空输出与空缓存目录复算。私有计时、原始提图与交接目录逐字节一致。只用已抽取图像与两张清单再次制图，三种图件均逐字节一致。SVG 嵌入的 48 个 JPEG 按 ID 逐一解码后与原图字节相同。PDF 通过文字提取核对 12 个帧号、时间与标签，检查 48 张栅格尺寸与嵌入字体。PNG 确认为 2200×2150，300 dpi。

私有复核逐项检查 Recog 07 全 600 场的 `requests.json` 与 `plans.npz` 可用时钟一致，UniVTAC 60 场读取签收轨迹中的时钟，按组复算在线时延。另取 T2 NF 全 45 场 `plans.npz` 的 `roundtrip_ms` 和 `latency_ms`，按请求合并，用标准库 `statistics.median` 和 `statistics.quantiles(x, n=100, method="inclusive")[94]` 计算 P50 和 P95，超窗严判 `x > 200`。结果见 `VERIFY.json`。

无新增计时、推理、训练或仿真。NF 离线数据仍为 `user_completed_pending_import`。Recog 07 NF 的用户计时范围未知，不以其他协议或模式填补。
