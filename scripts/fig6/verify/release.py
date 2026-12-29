"""Assemble the reviewed source and compact editions without publishing private assets."""
from __future__ import annotations

import argparse
from html import escape
import os
from pathlib import Path
import re
import shutil

from .bundle import DRAWN, regular
from .common import (DEPLOY, SNAPSHOT, TIMES, by_key, check, cpu_only, digest, load,
                     output_csv, output_json, reference, rows)

RUN_ID = "20261230_031417"
DOCS = Path(__file__).resolve().parents[3] / "docs/results" / ("fig6_" + RUN_ID)
TITLE = "图 6　首次接触非目标瓶盖前后的视觉检索"
TRACE = "06_data/independent/analysis"


def cp(src, dst):
    check(src.is_file() and not src.is_symlink() and not dst.exists(), "invalid source or duplicate " + dst.name)
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dst)


def link(label, path):
    return f'<a href="{escape(path, quote=True)}">{escape(label)}</a>'


def build_edit(source, root):
    """Keep every editable artwork file. Regenerate alternate high-DPI exports on demand."""
    root.mkdir(mode=0o700, parents=True, exist_ok=False)
    for stem in ("04_layers", "07_rebuild", "00_index/reference", "06_data/independent"):
        shutil.copytree(source / stem, root / stem)
    for stem in ("05_figures", "06_data/fig6"):
        for rel, item in regular(source / stem).items():
            if stem == "05_figures":
                if rel == "index.html" or (not rel.startswith("fig/") and item.suffix in (".png", ".pdf")):
                    continue
            elif rel in ("manifest.json", "READY", "panel_index.csv"):
                continue
            cp(item, root / stem / rel)
    # Retain every full-source link in the sealed provenance index. Human-facing links are local.
    index = load(root / "07_rebuild/data/index.json")
    lookup = {im["source"]: "07_rebuild/data/" + im["path"]
              for frames in index["images"].values() for im in frames.values()}
    panels = []
    for row in rows(source / "06_data/fig6/panel_index.csv"):
        k, t = row["archive_key"], row["request_t"]
        if row["source"] and row["panel"] != "c":
            row["source"] = lookup[row["source"]]
        row["mean_arrays"] = ""
        if row["weights"]:
            row["weights"] = "07_rebuild/data/" + index["requests"][k][t]["file"]
            bank = "cur" if row["slot"] == "current" else "hist"
            modes = ("NF", "V") if row["mode"] == "diff" else (row["mode"],)
            row["mean_arrays"] = "|".join(f"{m}_main_{bank}" for m in modes)
        for col in ("source", "weights", "config", "matrix", "base", "heat", "overlay"):
            check(not row[col] or (root / row[col]).is_file(), "nonlocal compact panel " + col)
        panels.append(row)
    output_csv(root / "06_data/fig6/panel_index.csv", panels)
    original = (source / "05_figures/index.html").read_text(encoding="utf-8")
    gallery = root / "05_figures"
    filtered = re.sub(r'<a href="([^"]+)">[^<]+</a>',
                      lambda m: m[0] if (gallery / m[1]).is_file() else "", original)
    filtered = filtered.replace("图 6　接触前后的视觉检索", "图 6　接触前后的视觉检索 · 编辑版")
    (gallery / "index.html").write_text(filtered, encoding="utf-8")
    data = root / "06_data/fig6"
    subset = dict(edition="edit", data=digest(root / "07_rebuild/data/index.json"),
                  files={stem + "/" + rel: digest(path) for stem in DRAWN
                         for rel, path in regular(root / stem).items()})
    output_json(data / "manifest.json", subset)
    (data / "READY").write_text(digest(data / "manifest.json") + "\n", encoding="utf-8")


def call_records(root, folder):
    """Zero new calls in this frozen release. History is kept apart from this run."""
    jobs = list(rows(root / "06_data/replay_status/jobs.csv"))
    check(len(jobs) == 78 and {j["job_id"] for j in jobs if j["status"] == "complete"} ==
          {"T_353_t52_NF_s1", "T_285_t52_NF_s1"}, "review counts changed, issue a fresh report")
    log = []
    for j in jobs:
        fields = ("job_id", "archive_key", "scene", "train_seed", "source_mode", "request_t", "replay_mode",
                  "role", "source_job_id", "status", "input_ready", "missing_input", "original_probe6_card_required",
                  "available_positions", "full_reuse", "prefix_preview_only", "source_response_exact")
        check(j["full_reuse"] == str(j["status"] == "complete"), "unreviewed new invocation")
        log.append(dict({k: j[k] for k in fields}, reused_velocity_calls=20 if j["full_reuse"] == "True" else 0,
                        prefix_calls_for_preview=20 if j["prefix_preview_only"] == "True" else 0,
                        new_worker_attempts=0, new_plan_calls=0, new_velocity_calls=0,
                        failed_plan_calls=0, retries=0, executed_predictions=0))
    output_csv(folder / "calls.csv", log)
    output_csv(folder / "unresolved.csv", [r for r in log if r["status"] != "complete"])
    output_csv(folder / "resume.csv", [r for r in log if r["status"].startswith("awaiting_")])
    output_json(folder / "run.json", dict(
        run_id=RUN_ID, evidence=SNAPSHOT, deployment=DEPLOY, planned=78,
        cached_complete=2, cached_velocity_evaluations=40, prefix_previews=24, missing=76, pairs=0,
        worker_starts=0, GPU_leases=0, new_velocity_evaluations=0, new_plans=0, retries=0, training=0,
        new_closed_loops=0, new_camera_renders=0, simulations=0, l20_connections=0, l20_queries=0,
        l20_reservations=0, l20_gpu_seconds=0, offline="non-L20 CPU, CUDA hidden",
        remote_access="H20 archive and H200 host inaccessible. Read-only check denied by workspace sandbox.",
        evidence_scope="Counts cover this task only. No other jobs or leases were changed."))


def guide(edit):
    edition = "轻量编辑包" if edit else "完整源包"
    specifics = (
        "本包保留全部独立图层、主图三种格式、逐轨迹与补图 SVG、数值和重绘所需的本地输入。"
        "其余 PDF、PNG 和合订图册通过同一命令重新生成。索引中的 weights 指向本地均值文件，"
        "mean_arrays 标明字段。07_rebuild/data/index.json 的 source 和原始权重路径仅为完整包来源记录，"
        "本包不含整档与未聚合张量。"
        if edit else
        "完整指本次可取得的全部原始和衍生材料。01_originals 保存完整原档、逐轨迹回执与全部可得原生帧。"
        "T_285、T_330、T_353 的 original.tar.zst 按字节保留，其中原 results.json 含历史主机路径。"
        "目录版 results.relative.json 已去除这些路径。整档仅供授权人员核验，不得公开。"
        "02_inputs 保存模型输入、原噪声、预测、门、几何、盲标及校准。03_attention 保存完整与前缀记录，"
        "维度及出处见其中的 README.md。没有交叉预测，没有可用的差值图层或差值色条。"
    )
    return f"""# {TITLE}

{edition} · {RUN_ID} · 仅限已获授权的研究与编辑使用。包含私有图像，请勿公开上传。

从包根目录打开 [离线入口](00_index/index.html) 或 [逐轨迹浏览页](05_figures/index.html)。
主图在 05_figures/fig/spatiotemporal_retrieval.pdf，源稿见同名 SVG。主例 T_353，对照 T_285。
双栏宽 178 mm，标签为 fig:spatial_retrieval。将 fig 目录随稿件保存，插图命令与完整图注见 05_figures/include.tex 和 figure.tex。

## 查阅边界

13/13 条已核验源轨迹，合格同输入配对 0/39，完整回放键 2/78。另有 24 个仅保留前四位置的原策略预览。
所有 N/A 与表格空值代表没有合格读出。没有将不同回合拼成配对。请在正文引用前保留缺口声明。
跨模型变化、差值、TV 与后续持续性均不可判。原策略时间 TV 单列在 within_source.csv。
[中文结论](00_index/FINDINGS.md) 与 [English report](00_index/REPORT_EN.md) 解释其口径。

{specifics}

## 用 CPU 一键重画

在非 L20 主机解压，进入含 07_rebuild 的目录，用 Python 3.10 执行。脚本自动隐藏 CUDA、限制线程并使用本地字体。

```sh
CUDA_VISIBLE_DEVICES='' python3 07_rebuild/redraw.py
```

默认输出为新的 redrawn/。重画第二版时加 `--output proof02`，以免覆盖现有文件。
需要 NumPy、Pillow 和 ReportLab，版本见 [依赖锁定](07_rebuild/requirements.txt)。
只编辑 [config.json](07_rebuild/config.json) 即可切换轨迹、场景、代表帧、色标、透明度、裁剪、字号、标注、顺序、格式。
[详细说明](07_rebuild/README.md) 列出可选值。SVG 文字可编辑，字体见 07_rebuild/fonts。

## 追溯

- [面板索引](00_index/panels.csv) 按源键列出照片、视角、实际帧号、数组、矩阵、叠图和配置。路径相对包根目录。图 (c) 引用所有轨迹。门曲线另列于 [门索引](00_index/gate_index.csv)。
- [计划和调用](00_index/calls.csv)、[缺失键](00_index/unresolved.csv) 和 [满足输入要求的候选键](00_index/resume.csv) 按唯一 job_id 关联。候选键仍受原模型复现、设备和租约约束。
- [模型摘要](00_index/models.csv)、[源时钟](00_index/clocks.csv)、[素材覆盖](00_index/coverage.csv) 和 reference/ 四份冻结清单区分原请求与可用回放。模型权重仅保留相对定位和摘要。
- 04_layers 含无字底图、RGBA 热图、无字叠加、可编辑格子、箭头、标签、放大图和刻度。主图与补图共用 0–49.5% 的平方根色标，透明度 0.65。所有历史矩阵先在 64 维上归一化。
- 06_data/fig6 有逐请求、变化、汇总、运动、门与矩阵。原数值用 0–1 概率或其差，图中百分比与百分点乘 100。流时间 τ 独立于控制帧号，实测缺失时保留空列。字段、条件分母和轴见重绘说明。
- 06_data/independent 中的 sources、analysis 和 artwork.json 分别是回执复核、第二套数值实现和成图复核。各组 READY 只表示组内内容和缺口已封存。
- [文件清单](00_index/manifest.csv) 记录所有载荷的字节数与 SHA-256。包根执行 `sha256sum -c 00_index/READY` 和 `sha256sum -c 00_index/SHA256SUMS` 可依次核对清单及文件。压缩包本身的摘要在其相邻的 .zip.sha256。
"""


def home(root, edit):
    idx = root / "00_index"
    doc = "轻量编辑包" if edit else "完整源包"
    pages = [("逐轨迹浏览", "../05_figures/index.html"), ("主图 PDF", "../05_figures/fig/spatiotemporal_retrieval.pdf"),
             ("可编辑 SVG", "../05_figures/fig/spatiotemporal_retrieval.svg"),
             ("600 dpi PNG", "../05_figures/fig/spatiotemporal_retrieval.png"),
             ("图层索引", "panels.csv"), ("门索引", "gate_index.csv"), ("中文解读", "FINDINGS.md"),
             ("English report", "REPORT_EN.md"), ("重绘说明", "../07_rebuild/README.md"),
             ("配置", "../07_rebuild/config.json"), ("插图代码", "../05_figures/figure.tex")]
    if not edit:
        pages[1:1] = [("全图册", "../05_figures/atlas.pdf"), ("全部视角", "../05_figures/supplement/grids.pdf"),
                      ("门值曲线", "../05_figures/supplement/gates.pdf")]
    stats = [("调用台账", "calls.csv"), ("缺失 76 键", "unresolved.csv"), ("输入已备 52 键", "resume.csv"),
             ("轨迹与材料", "coverage.csv"), ("模型哈希", "models.csv"), ("逐格数据", "../06_data/fig6/cells.csv"),
             ("逐请求", "../06_data/fig6/requests.csv"), ("汇总", "../06_data/fig6/summary.csv"),
             ("原策略时间 TV", "../" + TRACE + "/within_source.csv"), ("读出复核", "../" + TRACE + "/readouts.csv"),
             ("文件清单", "manifest.csv"), ("SHA-256", "SHA256SUMS")]
    if not edit:
        stats.extend([("缺失原档及帧", "input_gaps.csv"), ("四路帧索引", "frames.csv"),
                      ("逐头数据字典", "../03_attention/README.md")])
    lines = []
    source = by_key(rows(root / "06_data/fig6/source_only.csv"), "archive_key")
    for rec in rows(idx / "coverage.csv"):
        k, mode = rec["archive_key"], rec["source_mode"]
        item = source[k,]
        cols = [link(k, f"../05_figures/tracks/{k}.svg"), f'{rec["scene"]} · s{rec["train_seed"]}',
                "CASR" if mode == "NF" else "Vision"]
        for t in TIMES:
            value = item["E" + str(t)]
            cols.append(link(f"{100*float(value):.2f}%", f"../05_figures/supplement/grids/{k}/t{t:03}_{mode}.svg")
                        if value else "N/A")
        cols += [f'{100*float(item["E52_minus_E48"]):+.2f}', link("图层", f"../04_layers/{k}/base/")]
        if not edit:
            cols += [link("记录", f"../01_originals/{k}/"), link("输入", f"../02_inputs/{k}/")]
        lines.append("<tr>" + "".join(f"<td>{c}</td>" for c in cols) + "</tr>")
    stats.append(("绘图帧索引", "drawing_frames.csv"))
    if not edit:
        stats.extend([("独立复算方法", "checks/README.md"), ("归档说明", "input_notes.md"), ("恢复方法", "recovery.md")])

    def nav(items):
        return " ".join(link(label, file) for label, file in items)
    html = f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>CASR · {TITLE}</title><style>
body{{font:16px/1.64 system-ui,sans-serif;max-width:1100px;margin:auto;padding:32px 4vw 60px;color:#152e42}}
h1{{font-size:clamp(23px,3.2vw,34px);margin:.24em 0}} h2{{font-size:21px;margin:24px 0 8px}} b{{color:#9e4014}}
a{{color:#006675;text-underline-offset:4px}}nav{{display:flex;flex-wrap:wrap;gap:6px 24px;border-block:1px solid #cedbe4;padding:12px 0}}
table{{border-collapse:collapse;width:100%;text-align:left;font-variant-numeric:tabular-nums;white-space:nowrap}}
th,td{{border-bottom:1px solid #d0dce1;padding:6px 10px}}th{{background:#e7f2f2}}
section{{overflow:auto}}img{{width:100%;max-width:890px;display:block;margin:15px auto}}small{{color:#476173}}
pre{{padding:12px 18px;background:#eef4f7;overflow:auto}}</style></head><body>
<small>CASR　/　CAP RETRIEVAL　/　{doc} · {RUN_ID}　仅供授权使用</small>
<h1>{TITLE}</h1><p><b>同输入配对 0/39，跨模型差异不可判。</b> 冻结轨迹 13 条，2 个完整缓存，24 个前四位置预览。
每个点仅表示原策略在自己记录上的变化。空项表示缺少合格读出。</p><nav>{nav(pages)}</nav>
<h2>主例 T_353　场景 9106 · s1</h2>
<img src="../05_figures/fig/spatiotemporal_retrieval.svg" alt="T_353 主图，显示原策略两个时刻和配对缺口">
<h2>外部相机早期槽　原策略自身的注意力占比</h2>
<p>点轨迹打开可编辑单页，点百分比查看两个历史槽和当前相机。对照例固定为 T_285。变化从 48 到 52，以百分点计。</p>
<section><table><thead><tr><th>轨迹</th><th>场景与种子</th><th>来源</th><th>t = 48</th><th>t = 52</th>
<th>t = 56</th><th>ΔE</th><th>底图</th>{'' if edit else '<th>原始</th><th>模型</th>'}</tr></thead><tbody>
{''.join(lines)}</tbody></table></section>
<h2>复核与编辑</h2><nav>{nav(stats)}</nav>
<p>在解压后的包根目录重画，输出到 redrawn/。参数、依赖和字体均在 07_rebuild/。</p>
<pre>CUDA_VISIBLE_DEVICES='' python3 07_rebuild/redraw.py</pre>
<p>图中历史参考帧仅作底图。某一物体可见、被分配权重、对行为有帮助，需要分别验证。严禁据缺项或两条独立轨迹推断策略差异。</p>
</body></html>
"""
    (idx / "index.html").write_text(html, encoding="utf-8")


def prepare(source, root, edit):
    idx = root / "00_index"
    for name in ("FINDINGS.md", "REPORT_EN.md", "source_only.svg"):
        cp(DOCS / name, idx / name)
    for src, name in (("fig6/panel_index.csv", "panels.csv"),
                      ("independent/analysis/coverage.csv", "coverage.csv"),
                      ("independent/sources/source_clocks.csv", "clocks.csv"),
                      ("independent/sources/source_models.csv", "models.csv")):
        cp(root / "06_data" / src, idx / name)
    if not edit:
        cp(Path(__file__).resolve().parents[1] / "inputs/README.md", idx / "input_notes.md")
        cp(Path(__file__).resolve().parents[1] / "replay/README.md", idx / "recovery.md")
        cp(source / "06_data/inputs/frames.csv", idx / "frames.csv")
        cp(source / "06_data/inputs/missing.csv", idx / "input_gaps.csv")
        for name in ("__init__", "common", "observations", "readouts", "contrasts", "audit", "artwork"):
            cp(Path(__file__).with_name(name + ".py"), idx / "checks/verify" / (name + ".py"))
        (idx / "checks/README.md").write_text(
            "# 可选独立复算\n\n在包根执行以下命令。需要 Python 3.10、NumPy 1.26.4、Pillow 9.0.1、"
            "OpenCV 4.11.0 和 Poppler 的 pdfinfo、pdftotext。只读本地材料。普通重画不需要此步骤。\n\n"
            "```sh\nexport CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=00_index/checks\n"
            "export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1\n"
            "python3 -B -m verify.audit --root . --out new_audit\n"
            "python3 -B -m verify.artwork --root . --out new_artwork.json\n```\n",
            encoding="utf-8")
    call_records(source, idx)
    frames = []
    for key, images in load(root / "07_rebuild/data/index.json")["images"].items():
        for tag, im in images.items():
            view, t = tag.split("_")
            frames.append(dict(archive_key=key, view=view, t=int(t), time_s=int(t) / 20,
                               quality=im["quality"], width=im["width"], height=im["height"],
                               file="07_rebuild/data/" + im["path"], sha256=im["sha256"]))
    output_csv(idx / "drawing_frames.csv", frames)
    gate_rows = []
    for r in reference(idx / "reference")[0]:
        k = r["archive_key"]
        for t in TIMES:
            gate_rows.append(dict(archive_key=k, source=r["source_mode"], t=t,
                                  source_gate_array=f"07_rebuild/data/{k}/t{t:03}.npz",
                                  field="gates", tau_source="logged" if t < 56 else "derived",
                                  matrix="06_data/fig6/gates.csv", config="07_rebuild/config.json",
                                  curve=f"05_figures/supplement/gates/{k}.svg" if r["source_mode"] == "NF" else ""))
    output_csv(idx / "gate_index.csv", gate_rows)
    (root / "README.md").write_text(guide(edit), encoding="utf-8")
    home(root, edit)


def main():
    cpu_only()
    os.umask(0o077)
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", type=Path, required=True)
    ap.add_argument("--edit", type=Path, required=True)
    args = ap.parse_args()
    check(args.source.name == "CASR_Fig6_Source_" + RUN_ID and args.edit.name == "CASR_Fig6_Edit_" + RUN_ID,
          "wrong release label")
    build_edit(args.source, args.edit)
    prepare(args.source, args.edit, True)
    prepare(args.source, args.source, False)


if __name__ == "__main__":
    main()
