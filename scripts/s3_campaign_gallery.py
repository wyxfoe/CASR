"""Audit every S3 movie and assemble a self-contained, offline viewing directory."""
from __future__ import annotations

import argparse
from html import escape
from html.parser import HTMLParser
from pathlib import Path
from shutil import copyfile
from zipfile import ZipFile

from campaign_shared import SCENES
from campaign_shared_plan import read, sha
from casr_movie import verify
from s3_campaign_contract import LABELS, MODES, require
from s3_campaign_media import NAMES, TOP
from s3_campaign_report import keyed
from s3_campaign_score import table

PADS = {"orange": "橙", "green": "绿", "none": "未达"}
FOCUS = (8801, 8803)
EXCERPTS = ("comparison", "first72_quarter_speed")


def origin(source, row):
    """Match raw frame archive, terminal state, outcome and both hash chains."""
    for field in ("scene", "mode", "first_pad", "first_pad_state", "success",
                  "trace_sha256", "result_sha256", "run_id", "job_id", "attempt"):
        require(source[field] == row[field], "unmatched video " + field)
    state = int(row["steps"])
    require(int(source["terminal_state"]) == state and int(source["frames"]) == state+1
            and float(source["fps"]) == 60, "video not on state clock")
    require(sha(Path(source["source"])) == source["source_sha256"], "wrong frame archive")
    return state


def compare_inputs(metadata, scene, sources):
    require((metadata["scene"], metadata["state_hz"]) == (scene, 60), "wrong clip")
    entries = metadata["input_hashes"]
    require(tuple(x["mode"] for x in entries) == tuple(MODES), "wrong panel order")
    for meta in entries:
        r = sources[(meta["mode"], str(scene))]
        require(meta["steps"] == int(r["terminal_state"]) and meta["rgb_zip"] == r["source_sha256"]
                and meta["result"] == r["result_sha256"], "unpaired source")
        hits = [(meta["first_"+side], side) for side in ("orange", "green") if meta["first_"+side] is not None]
        first = min(hits) if hits else ("", "none")
        require((str(first[0]), first[1]) == (r["first_pad_state"], r["first_pad"]), "incorrect first pad")
    return max(e["steps"] for e in entries)


def video(out, path, name, scene, key, description, expected, rate, digest, top):
    dest = out / name
    require(not dest.exists() and sha(path) == digest, "wrong movie " + name)
    copyfile(path, dest)
    info = verify(dest, expected, rate, top)
    require(info["sha256"] == digest, "damaged copy " + name)
    return dict(scene=scene, kind=key, file=name, description=description, fps=rate,
                **{k: info[k] for k in ("decoded", "duration", "width", "height", "codec_name",
                   "pix_fmt", "flat_count", "longest_near_still_s", "sha256")})


class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.media = []
        self.links = []

    def handle_starttag(self, tag, attrs):
        attr = dict(attrs)
        if tag == "video":
            self.media.append(attr["src"])
            if attr.get("poster"):
                self.links.append(attr["poster"])
        if tag == "a":
            self.links.append(attr["href"])


def validate(root, titles):
    page = Links()
    page.feed((root/"index.html").read_text())
    page.close()
    require(len(titles) == 19 and len(page.media) == 19 and sorted(page.media) == sorted(titles),
            "movie index incomplete")
    for target in page.media + page.links:
        path = (root/target).resolve()
        require(path.parent == root.resolve() and path.is_file(), "missing or external file " + target)


HTML = """<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>UniVTAC · S3 闭环录像</title>
<style>
:root{color-scheme:light;--ink:#152d45;--mute:#4e667a;--line:#d4e0e8}
*{box-sizing:border-box}body{margin:0;background:#f2f6f8;color:var(--ink);font:16px/1.65 system-ui,sans-serif}
main{max-width:1260px;margin:auto;padding:36px clamp(14px,4vw,50px) 50px}
header{border-top:4px solid #087e76;padding-top:18px}h1,h2,h3,p{margin:0}
h1{font-size:clamp(25px,4vw,38px);letter-spacing:-.035em;line-height:1.3;margin:7px 0 12px}
h2{margin:28px 0 10px;font-size:21px}h3{font-size:17px}strong{color:#08665c}
p,small{color:var(--mute)}small{font-size:13px;letter-spacing:.06em}
section{display:grid;gap:14px;grid-template-columns:repeat(auto-fit,minmax(min(100%,315px),1fr))}
section.focus{grid-template-columns:repeat(auto-fit,minmax(min(100%,435px),1fr))}
article{overflow:hidden;border:1px solid var(--line);background:white;border-radius:10px}
article div{padding:12px 15px;display:flex;justify-content:space-between;gap:10px;align-items:baseline}
article footer{padding:10px 15px;font-size:14px;color:var(--mute)}
video{display:block;width:100%;background:#17263d;max-height:75vh;object-fit:contain}
a{color:#075f7b;text-underline-offset:3px;font-weight:600;font-size:14px}
aside{border-left:3px solid #087e76;padding:0 15px;color:var(--mute);margin:16px 0}
</style></head>
<body><main><header><small>CASR &nbsp; / &nbsp; UniVTAC &nbsp; / &nbsp; S3 &nbsp; / &nbsp; seed 0</small>
<h1>同一场景，物体先到了哪个垫位？</h1>
<p>按预抓持后的首条指令对齐。Vision 为历史批次，Parallel 和 Query 为本轮新增。场景编号相同，各次复位的关节可能不同。</p>
<aside>对比片从左至右为 Vision、Parallel、CASR Query。原速每秒 60 个控制步，慢放只展示前 72 步。
曲线记录物体沿目标轴的实测位移。正值朝向正确侧。提前结束的策略停在标注的末帧。</aside></header>"""


def render(root, items):
    chunks = [HTML]
    lookup = {(v["scene"], v["kind"]): v for v in items}
    for focus, group in [(True, FOCUS), (False, SCENES)]:
        if not focus:
            chunks.append("<h2>15 条独立原速录像</h2><p>各自保留完整轨迹。首达采用同一状态下的三轴误差与姿态要求。</p>")
        for scene in group:
            keys = EXCERPTS if focus else MODES
            title = "三策略同步" if focus else "单策略"
            goal = "rough · 橙垫" if LABELS[scene] == "rough" else "plain · 绿垫"
            chunks.append(f'<h2>{scene}　{title}　<small>{goal}</small></h2>')
            chunks.append('<section class="focus">' if focus else "<section>")
            for k in keys:
                v = lookup[scene, k]
                name = v["file"]
                title = {"comparison": "完整原速", "first72_quarter_speed": "前 72 步 · 0.25 倍速"}.get(k, NAMES.get(k))
                poster = f' poster="{scene}_state16.jpg"' if focus else ""
                chunks.append(f'<article><div><h3>{title}</h3><a href="{name}">打开 MP4</a></div>'
                              f'<video controls playsinline preload="metadata"{poster} src="{name}"></video>'
                              f'<footer>{escape(v["description"])} · {float(v["duration"]):.2f} 秒</footer></article>')
            chunks.append("</section>")
    chunks.append('<h2>离线核验</h2><p><a href="media_index.csv">下载帧数、时长和 SHA-256 清单</a></p></main></body></html>')
    (root/"index.html").write_text("\n".join(chunks))


def build(analysis, media, out):
    sources = keyed(analysis/"videos.csv", "mode scene", 15)
    episodes = keyed(analysis/"episodes.csv", "mode scene", 15)
    out.mkdir(parents=True, exist_ok=False)
    archive = out.with_suffix(".zip")
    require(not archive.exists(), "choose a new output name")
    items = []
    for s in SCENES:
        for mode in MODES:
            k = mode, str(s)
            src, row = sources[k], episodes[k]
            end = origin(src, row)
            label = PADS[row["first_pad"]]
            hit = label if not row["first_pad_state"] else f'首达{label}垫 {row["first_pad_state"]}'
            outcome = "成功" if int(row["success"]) else "未成功"
            caption = f"{hit} · {outcome} · 终态 {end}"
            items.append(video(out, Path(src["path"]), f"{s}_{mode}.mp4", s, mode, caption,
                               end+1, 60, src["sha256"], 0))
    for s in FOCUS:
        parent = media/str(s)
        metadata = read(parent/"media.json")
        length = compare_inputs(metadata, s, sources)
        copyfile(parent/"state_016.jpg", out/f"{s}_state16.jpg")
        for key, end, fps in zip(EXCERPTS, [length, min(72, length)], [60, 15]):
            items.append(video(out, parent/(key+".mp4"), f"{s}_{key}.mp4", s, key,
                               f"同步状态 0–{end}", end+1, fps, metadata["videos"][key]["sha256"], TOP))
    table(out/"media_index.csv", items)
    render(out, items)
    validate(out, [x["file"] for x in items])
    with ZipFile(archive, "x") as z:
        for path in sorted(out.iterdir()):
            z.write(path, f"{out.name}/{path.name}")
    with ZipFile(archive) as z:
        require(z.testzip() is None and len(z.infolist()) == 23, "invalid gallery archive")
    print("Decoded", len(items), "movies", sum(v["decoded"] for v in items), "frames")
    print(archive.name, sha(archive))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("analysis", "media", "out"):
        parser.add_argument("--"+key, type=Path, required=True)
    build(**vars(parser.parse_args()))
