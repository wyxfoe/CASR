"""Portable captions, figure insertion code and a local gallery for the verified subset."""
from __future__ import annotations

from html import escape
from pathlib import Path
import shutil

if __package__:
    from . import protocol as p, tables
else:
    import protocol as p
    import tables


def captions(tr, stats, obs, cfg):
    main = tr["archive_key"]
    early = cfg["early_reference"]
    row = [r for r in stats["changes"] if r["end_t"] == 52]
    paired = tables.summarize(row, "NF_minus_V_E", paired=True)
    sourced = tables.summarize(row, "source_E", paired=False)
    n, total = paired["n_tracks"], paired["tracks_planned"]
    valid = sum(r["paired"] for r in stats["samples"])
    points = [r for r in stats["samples"] if r["archive_key"] == main]
    has_trace_56 = bool(obs[main, 56]["blocks"])
    markers = ("Where visible, a diamond marks the first cap touched and a circle marks the target. "
               if cfg["annotations"] else "")
    cap = (
        f"Visual retrieval around first contact with a non-target cap. "
        f"(a) A single recorded {p.LABELS[tr['source_mode']]} trajectory "
        f"({main}, scene {tr['scene']}, seed {tr['train_seed']}) at 20 Hz. "
        f"{markers}"
        f"(b) The external camera's early slot pools eight input positions at stride two. "
        f"Frame {early} is a common visual reference as the window moves. "
        f"The 4 × 4 grid shows each cell's share of attention over 64 historical tokens. "
        f"Colour uses a square-root scale. E sums the 16 cells. Maps weight 20 velocity evaluations, "
        f"eight heads and the first four predicted positions equally. Fractions indicate stored positions "
        f"(4/16 or 16/16). N/A marks missing or unverified data. "
    )
    if not has_trace_56:
        cap += "The source gates at t = 56 are available without an attention trace. "
    if n:
        cap += (f"(c) Changes in E from t = 48 to 52 are compared as CASR minus Vision in percentage points "
                f"on {n}/{total} trajectories. The mean weights scenes equally after averaging sources "
                f"within seed and seeds within scene. ")
    else:
        cap += (f"(c) No trajectory has a paired change (0/{total}). "
                "Each point shows the source policy's own change in E from t = 48 to 52. ")
        if not valid:
            cap += "The same-input model contrast remains unavailable. "
    cap += "Attention alone cannot establish a causal effect of touch or a behavioural benefit."
    desc = [
        "# 图 6 的读法",
        "",
        f"主例 {main} 取场景 {tr['scene']}、训练种子 {tr['train_seed']} 的 {p.LABELS[tr['source_mode']]} "
        f"原轨迹，首次触碰非目标瓶盖在 {int(tr['first_touch_tick']) / 100:.2f} 秒。"
        "控制步 48、52、56 分别对应 2.40、2.60、2.80 秒。Vision 沿用源事件时钟，不读取双指信号。",
        "",
        f"早期槽在三个时刻分别采入 17–31、21–35、25–39 的奇数帧，每次八帧。第 {early} 帧仅作显示参考。"
        "E 是外部相机早期 16 格在 64 个历史 token 中的注意力总量，色标按平方根映射。"
        "每幅图等权平均 20 次速度评估、8 个头和前 4 个预测位置，未乘门值。4/16 与 16/16 表示缓存保留的动作位置数。",
        "",
    ]
    if all(point["source_E"] is not None for point in points[:2]):
        a, b = [100 * point["source_E"] for point in points[:2]]
        desc += [f"主例原策略的 E 从 {a:.2f}% 到 {b:.2f}%，变化为 {b-a:+.2f} 个百分点。"
                 + ("按冻结的第 27 帧，两盖落入同一粗格，无法分别比较两盖的权重。"
                    if points[0]["roi_status"] == "same_cell" else ""), ""]
    desc += [
        f"同输入合格配对为 {valid}/{len(stats['samples'])}，其中有完整 52−48 配对变化的轨迹为 {n}/{total}。"
        + ("图 (c) 展示 CASR 的变化减 Vision 的变化。" if n else
           f"图 (c) 另列 {sourced['n_tracks']} 条原策略自身变化，其中 {sourced['positive']} 条增加、"
           f"{sourced['negative']} 条减少、{sourced['zero']} 条持平。不能用不同来源的轨迹相减来估计模型差。"),
        "",
        "N/A 表示缺失或未通过所需核验。保留了相机帧、真实门值或请求回执，不代表已获得注意力投影。"
        "标有 model input 的图来自真实模型输入，其余相机原图按存档提供。双视角当前未检出目标不能解释为物理上完全遮挡。",
        "",
        "图中的位置可见性、注意力分配、对行为的实际作用是不同问题。历史窗口、本体和相机随时间变化，"
        "模型也分别训练。此子集按自然接触和位置可见性筛选，不能支持关于触觉因果效应、定位精度、操作收益或其他场景的推断。",
    ]
    return cap, "\n".join(desc) + "\n"


def render_tex(caption):
    text = caption.replace("_", r"\_").replace("×", r"$\times$").replace("−", r"$-$")
    line = r"\includegraphics[width=\textwidth]{fig/spatiotemporal_retrieval.pdf}"
    return (r"\begin{figure*}[t]" + "\n" + r"\centering" + "\n" + line + "\n"
            + r"\caption{" + text + "}\n" + r"\label{fig:spatial_retrieval}" + "\n"
            + r"\end{figure*}" + "\n"), line


def links(folder, stem):
    result = []
    for ext in ("svg", "pdf", "png"):
        rel = f"{stem}.{ext}"
        if (folder / rel).is_file():
            result.append(f'<a href="{rel}">{ext.upper()}</a>')
    return " ".join(result)


def publish(folder: Path, out: Path, tracks, main, stats, obs, cfg, limits):
    tr = next(t for t in tracks if t["archive_key"] == main)
    cap, desc = captions(tr, stats, obs, cfg)
    (folder / "caption_en.txt").write_text(cap + "\n", encoding="utf-8")
    (folder / "interpretation_zh.md").write_text(desc, encoding="utf-8")
    if "pdf" in cfg["formats"]:
        block, line = render_tex(cap)
        (folder / "figure.tex").write_text(block, encoding="utf-8")
        (folder / "include.tex").write_text(line + "\n", encoding="utf-8")
    shutil.copyfile(Path(__file__).with_name("DESIGN.md"), out / "DESIGN.md")
    samples = stats["samples"]
    valid = sum(r["paired"] for r in samples)
    contrast = ("配对估计见逐条数据" if valid else "尚无同输入的模型差值")
    docs = [
        ("atlas.pdf", "全图册"), ("supplement/grids.pdf", "历史四槽与当前"),
        ("supplement/gates.pdf", "门值曲线"), ("figure.tex", "LaTeX"), ("caption_en.txt", "English caption"),
        ("interpretation_zh.md", "中文解读"), ("../06_data/fig6/requests.csv", "逐请求数值"),
        ("../06_data/fig6/changes.csv", "变化明细"), ("../06_data/fig6/summary.csv", "分组统计"),
        ("../06_data/fig6/panel_index.csv", "素材索引"), ("../06_data/fig6/gates.csv", "逐调用门值"),
        ("../06_data/fig6/cells.csv", "逐格数值"), ("../06_data/fig6/scales.json", "色标规则"),
    ]
    nav = "\n".join(f'<a href="{rel}">{name}</a>' for rel, name in docs if (folder / rel).is_file())
    preview = ""
    stem = "fig/spatiotemporal_retrieval"
    for ext in ("svg", "png"):
        if (folder / f"{stem}.{ext}").is_file():
            preview = f'<img src="{stem}.{ext}" alt="图 6 主例 {main}">'
            break
    body = []
    for tr in tracks:
        k = tr["archive_key"]
        notes = []
        for t in p.TIMES:
            available = []
            for mode in p.estimate_maps(obs[k, t]):
                block = obs[k, t]["blocks"].get(mode)
                suffix = f" {block['n_positions']}/16" if block else ""
                rel = f"supplement/grids/{k}/t{t:03}_{mode}"
                available.append(f'<div>{p.LABELS[mode]}{suffix} {links(folder, rel)}</div>')
            notes.append("<td>" + ("".join(available) if available else '<span class="na">N/A</span>') + "</td>")
        gate = links(folder, f"supplement/gates/{k}")
        role = "主例" if k == main else "对照例" if k == "T_285" else ""
        body.append(
            f'<tr><th scope="row">{k} <em>{role}</em><br>{links(folder, "tracks/" + k)}</th>'
            f'<td>{tr["scene"]} · s{tr["train_seed"]}<br>{p.LABELS[tr["source_mode"]]}</td>'
            + "".join(notes) + f'<td>{gate or "N/A"}</td></tr>')
    html = """<!doctype html>
<html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>CASR · 图 6 可编辑图册</title>
<style>
body{margin:0 auto;padding:28px 4vw 56px;max-width:1100px;color:#152e42;background:#fff;
font:16px/1.6 system-ui,sans-serif}h1{font-size:clamp(24px,3.5vw,36px);line-height:1.3;margin:.25em 0}
h2{font-size:21px;margin:1.6em 0 .5em}a{color:#006470;text-underline-offset:3px;padding-right:.45em}
nav{display:flex;gap:7px 18px;flex-wrap:wrap;border-block:1px solid #bfced7;padding:14px 0}
em{font-style:normal;color:#a64413;font-weight:600}.na{color:#657886}img{display:block;width:100%;
max-width:870px;margin:18px auto 0}section{overflow:auto}table{border-collapse:collapse;width:100%;
font-size:14px}td,th{text-align:left;border-bottom:1px solid #d5dfe5;padding:.7em;white-space:nowrap}
thead{background:#e8f2f2}thead th{font-weight:600}details{margin:1em 0}summary{cursor:pointer;color:#00545d}
</style><body>"""
    html += (
        f'<header><strong>CASR / CAP RETRIEVAL</strong><h1>图 6　接触前后的视觉检索</h1>'
        f'<p><em>{contrast}</em>　合格配对 {valid}/{len(samples)}，图册收录 {len(tracks)} 条源轨迹。'
        '前四位置缓存单列，N/A 表示缺少合格数据。</p></header>'
        f'<nav>{nav}</nav><h2>主例 {main}　{links(folder, stem)}</h2>{preview}'
        f'<details><summary>English caption</summary><p>{escape(cap)}</p></details>'
        '<h2>逐轨迹数据</h2><p>点选格式打开对应文件。三列时刻分别链接到含双相机早晚槽与当前注意力的图页。'
        '4/16 表示只有前四个预测位置的权重，16/16 表示全部位置均可核对。'
        '两者显示相同的前四位置均值。门值独立于注意力缓存，虚线表示原回执未逐次保存流时间。</p>'
        '<section><table><thead><tr><th>轨迹与文件</th><th>场景与来源</th><th>t = 48</th>'
        '<th>t = 52</th><th>t = 56</th><th>CASR 门值</th></tr></thead><tbody>'
        + "\n".join(body) + '</tbody></table></section>'
        '<h2>如何编辑</h2><p>04_layers 按轨迹保存无标注底图、透明热图、轮廓和文字。'
        '07_rebuild 包含独立绘图输入和字体。编辑其中的 config.json 后，在解压目录运行 '
        '<code>python3 07_rebuild/redraw.py</code>。</p></body></html>\n'
    )
    (folder / "index.html").write_text(html, encoding="utf-8")
