"""Collect approved, verified MP4s into one movable offline playback folder."""
import argparse
import json
from pathlib import Path
import shutil
import zipfile

from campaign_shared_ledger import records,require
from campaign_shared_plan import sha

LABELS={"fm_native01":"Vision S0 · 同期","fm_single01":"Vision S1","b_s2":"Vision S2",
        "b_s3":"Vision S3","a_query":"Query S1","a_parallel":"Parallel S1","a_hybrid":"Hybrid S1"}


def label(r):
    if r["run"]=="synchronized":
        kind={"seven":"七路总览","S1":"S1 四策略","vision":"Vision 本体对照"}[r["mode"]]
        if r["avg_frame_rate"]=="15/1":
            kind+=" · 前 72 步慢放" if r["mode"]=="seven" else " · 全程慢放"
        return kind
    if r["run"]=="control02":
        return r["mode"].title()+" S0 · 历史"
    return LABELS[r["run"]]


PAGE="""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>CASR ｜ UniVTAC 闭环回放</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#101928;color:#f1f5f9;font:16px/1.6 system-ui,sans-serif}
header,main,footer{max-width:1520px;margin:auto;padding:20px 3vw}
header{display:flex;justify-content:space-between;align-items:center;gap:16px;flex-wrap:wrap}
header b,small{color:#86e4d4;font-size:14px;letter-spacing:.06em}
h1{font-size:25px;margin:5px 0}h2{font-size:19px;margin:6px 0}
nav{display:flex;gap:6px;flex-wrap:wrap}
button{background:#22344f;color:#deebfa;border:1px solid #364a66;border-radius:6px;
 font:inherit;cursor:pointer;padding:6px 11px}button:focus-visible,button:hover{border-color:#74dbcc}
button[aria-pressed=true]{background:#7fe3d3;color:#12313b;border-color:#7fe3d3}
main{display:grid;grid-template-columns:minmax(0,1fr) minmax(280px,24%);gap:25px;padding-top:0}
aside{display:flex;flex-direction:column;gap:5px;max-height:75vh;overflow:auto;padding:0 6px}
aside button{text-align:left;font-size:15px;display:flex;justify-content:space-between;align-items:center;gap:5px}
aside span{font-size:13px}video{display:block;width:100%;height:auto;max-height:66vh;background:#08111b}
section{min-width:0}.meta,footer{color:#bfd0e6;font-size:14px}
section div{margin:10px 0}a{color:#90ede1}#facts{font-variant-numeric:tabular-nums}
@media(max-width:880px){main{grid-template-columns:1fr}aside{max-height:none;padding:0}}
</style>
<header><div><b>CASR　/　UniVTAC　·　开发场景</b><h1>分类任务与动作连续性</h1></div>
<nav aria-label="选择场景" id="seeds"></nav></header>
<main><section><h2 id="title"></h2>
<video id="video" controls preload="metadata" playsinline></video>
<div id="facts" class="meta" aria-live="polite"></div>
<nav id="steps" aria-label="按仿真状态定位"></nav>
<div class="meta">t 是预抓持后的状态编号，每秒 60 个控制步。慢放保留原帧。播放进度只反映仿真时间。</div>
<a id="download">在播放器中打开当前 MP4</a>
</section><aside id="list" aria-label="所有策略及对照"></aside></main>
<footer>单回合按官方判据标注成败。动作连续性独立检查，涉及跨块改写、实跳和跟踪误差。终止后只在同屏视频保留末帧。场景编号相同，预抓持后的物理初态仍有差异。训练种子为 0。</footer>
<script>
const movies=__MOVIES__;
const get=id=>document.getElementById(id),video=get("video");
function button(parent,title,fn,pressed){
 const b=document.createElement("button"); b.textContent=title; b.onclick=fn;
 if(pressed!==undefined)b.setAttribute("aria-pressed",pressed); parent.appendChild(b); return b;
}
function show(r){
 const p="videos/"+r.file;
 video.pause();video.src=p; get("download").href=p;
 get("title").textContent=r.scene+"   /   "+r.label;
 get("facts").textContent=[r.caption,r.width+" × "+r.height,r.count+" 帧",r.rate+" fps"].join("　·　");
 get("steps").replaceChildren();
 [0,8,16,24,32,40,48,72,110,176,205,238,242,r.count-1].filter((t,i,a)=>t<r.count&&a.indexOf(t)==i)
  .forEach(t=>button(get("steps"),"t="+t,()=>{video.pause();video.currentTime=(t+.15)/r.rate}));
 get("seeds").replaceChildren();
 for(const s of [8800,8801,8802,8803,8804]){
  button(get("seeds"),s,()=>show(movies.find(x=>x.scene==s&&x.label==r.label)||movies.find(x=>x.scene==s)),s==r.scene)}
 get("list").replaceChildren();
 movies.filter(x=>x.scene==r.scene).forEach(x=>{
   let b=button(get("list"),x.label,()=>show(x),x==r);
   let status=document.createElement("span");status.textContent=x.outcome;b.appendChild(status)
 })
}
show(movies.find(x=>x.label=="七路总览"))
</script></html>"""


def make(root,out):
    source=root/"artifacts/data/movies.csv"
    rows=records(source)
    require(len(rows)==64 and len({r["sha256"] for r in rows})==len(rows),"incomplete gallery")
    entries=[]
    movies=out/"videos"
    movies.mkdir(exist_ok=False,parents=True)
    for r in rows:
        p=root/r["local_video"]
        require(p.resolve().is_relative_to(root.resolve()) and sha(p)==r["sha256"],"wrong file")
        dest=movies/p.name
        require(not dest.exists(),"file collision")
        # A portable viewing copy must not share mutable inodes with sealed originals.
        shutil.copyfile(p,dest)
        require(sha(dest)==r["sha256"],"corrupt video copy")
        outcome="对比"
        caption="按仿真时间对齐"
        if r["run"]!="synchronized":
            outcome="成功" if r["success"]=="1" else "超时"
            caption="官方"+outcome+"　·　"+("全程连续" if r["strict_all"]=="1" else "连续性未达标")
        entries.append(dict(label=label(r),scene=int(r["scene"]),file=p.name,caption=caption,outcome=outcome,
                            width=r["width"],height=r["height"],count=int(r["decoded"]),
                            rate=int(r["avg_frame_rate"].split("/")[0]),sha256=r["sha256"]))
    entries.sort(key=lambda x:(x["scene"],x["outcome"]!="对比",x["label"]!="七路总览",
                               "历史" in x["label"],x["label"]))
    require(len({(x["scene"],x["label"]) for x in entries})==len(entries),"ambiguous video label")
    (out/"index.html").write_text(PAGE.replace("__MOVIES__",json.dumps(entries,ensure_ascii=False)))
    with (out/"video_index.md").open("x") as f:
        f.write("# UniVTAC 录像索引\n\n[用本地浏览器查看](index.html)\n")
        for seed in (8801,8800,8802,8803,8804):
            f.write(f"\n## {seed}\n\n| 录像 | 结果 | 帧数 | 帧率 |\n|---|---|---:|---:|\n")
            for x in entries:
                if x["scene"]==seed:
                    f.write(f'| [{x["label"]}](videos/{x["file"]}) | {x["caption"]} | {x["count"]} | {x["rate"]} |\n')
    files=sorted([p for p in out.rglob("*") if p.is_file()])
    sums=out/"SHA256SUMS"
    sums.write_text("".join(f"{sha(p)}  {p.relative_to(out)}\n" for p in files))
    archive=out.with_suffix(".zip")
    with zipfile.ZipFile(archive,"x",compression=zipfile.ZIP_STORED) as z:
        for p in [*files,sums]:
            z.write(p,p.relative_to(out))
    with zipfile.ZipFile(archive) as z:
        require(z.testzip() is None and len(z.namelist())==67,"invalid portable archive")
    archive.with_suffix(".zip.sha256").write_text(f"{sha(archive)}  {archive.name}\n")
    print(archive,archive.stat().st_size,sha(archive))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    make(**vars(p.parse_args()))
