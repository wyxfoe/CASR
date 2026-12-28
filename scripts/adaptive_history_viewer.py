"""Private, read-only frame-pair viewer for the native history availability audit.

No exported pixels. Use signed CSV records for the decision times and the actual
history indices. Link only clips already verified by the media and numeric audits.
"""
import argparse
import json
import math
from pathlib import Path

from adaptive_gallery import source
from adaptive_publication import Packet, indexed


def entry(v, episode, video):
    # Only requests strictly before the one responsible for the first selection.
    if v["selection_request"] != "False" or v["history_supplies_position"] != "True":
        return None
    t = int(v["t"])
    selection = int(episode["selection_request_t"])
    past = json.loads(v["past"])
    visible = json.loads(v["visible_past"])
    offsets = json.loads(v["displacement_mm"])
    if not (0 < t < selection <= int(episode["steps"]) and t % 4 == 0
            and episode["mode"] != "NH" and v["current"] == "0" and v["hidden_both"] == "True"
            and visible and visible == sorted(set(visible)) and set(visible) <= set(past)
            and past == sorted({max(0, t-age) for age in range(31, 0, -2)})
            and len(offsets) == len(visible) and all(math.isfinite(x) and x >= 0 for x in offsets)
            and int(video["decoded_frames"]) == int(episode["steps"])+1
            and float(video["fps"]) == 20 and video["video_sha256"] == episode["video_sha256"]):
        raise ValueError("visibility, frame index or video identity mismatch")
    return dict(queue=v["queue"], scene=int(v["scene"]), seed=int(v["seed"]), mode=v["mode"],
                step=t, selection=selection, visible=visible, mm=offsets,
                read={"True": True, "False": False, "": None}[v["at_or_after_read"]],
                ok=episode["success"] == "True")


def snapshot(packet, run, out):
    if run.name != packet.meta["run"]:
        raise ValueError("wrong campaign root")
    videos = indexed(packet.rows("media_videos"), "queue mode seed scene")
    rows = []
    prior = 0
    for v in packet.rows("visibility"):
        key = tuple(v[k] for k in ("queue", "mode", "seed", "scene"))
        prior += v["selection_request"] == "False"
        row = entry(v, packet.e[key], videos[key])
        if row:
            url = source(run, videos[key], out)
            if not url:
                raise ValueError(f"missing verified clip {key}")
            rows.append(dict(row, src=url))
    rows.sort(key=lambda x: (x["scene"], x["mode"], x["seed"], x["step"]))
    ids = {(r["scene"],r["mode"],r["seed"],r["step"]) for r in rows}
    if len(rows) != len(ids) or len(rows) != sum(int(r.get("history_positive") or 0)
                                                for r in packet.e.values()):
        raise ValueError("lost or duplicate request")
    return dict(rows=rows, total=prior, draft=packet.draft)


PAGE = r"""<!doctype html>
<html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; media-src 'self' file:">
<title>Recog 07 · 历史画面核对</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f2f6f6;color:#163041;font:16px/1.6 system-ui,sans-serif}
main{width:min(96%,1550px);margin:22px auto}h1{font-size:clamp(20px,2.2vw,31px);margin:0}
h2{font-size:17px;margin:0}a{color:#006760}small,b{color:#006760;font-weight:650}
header,.row,nav,.title{display:flex;align-items:center;justify-content:space-between;gap:10px;flex-wrap:wrap}
p{margin:6px 0 16px}nav,.row{justify-content:start}select,button{background:white;color:#163041;
border:1px solid #afc1c6;border-radius:6px;padding:7px 11px;font:inherit;max-width:100%}
button{cursor:pointer}button:disabled{opacity:.45;cursor:default}
.pair{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:14px;margin:12px 0}
article{background:white;border:1px solid #cbdbdc;border-radius:8px;overflow:hidden}
.title{padding:12px 15px;min-height:66px}video{display:block;width:100%;aspect-ratio:1.78;object-fit:contain;background:#09131d}
footer{font-size:14px;color:#415866;margin-top:12px;border-top:1px solid #ccdcdd;padding-top:12px}
#error{color:#922b15}#case{max-width:100%;min-width:0}.row{margin-top:10px}
@media(max-width:820px){.pair{grid-template-columns:1fr}main{width:94%}select{font-size:14px}}
</style>
<main>
<header><div><small>CASR　/　RECOG 07　/　20 Hz</small><h1>历史画面还能看到目标吗？</h1></div>
<a href="gallery.html">全部录像</a></header>
<p id="summary"></p>
<nav><label>场景 <select id="scene"></select></label><label>模式 <select id="mode"></select></label>
<label>触觉 <select id="touch"><option value="">全部</option><option value="true">已进入策略输入</option>
<option value="false">尚未读入</option><option value="null">不适用或未知</option></select></label></nav>
<div class="row"><button id="prev">上一条</button><select id="case" aria-label="规划请求"></select>
<button id="next">下一条</button><span id="count"></span></div>
<section id="samples">
<div class="pair">
<article><div class="title"><h2>历史帧 · 至少一个视角可见</h2><select id="past" aria-label="可见历史帧"></select></div>
<video id="left" muted playsinline preload="auto" aria-label="过去画面"></video></article>
<article><div class="title"><h2>当前帧 · 两个视角均未检出</h2><b id="tick"></b></div>
<video id="right" muted playsinline preload="auto" aria-label="当前画面"></video></article>
</div>
<div id="error" role="alert"></div>
<div class="row"><b id="elapsed"></b><span id="info"></span><a id="link" target="_blank" rel="noopener">从头查看完整执行</a></div>
</section>
<footer>仅列首次明确选择所用请求之前，当前两路均缺少目标位置证据、实际输入历史中仍可见的时刻。
默认显示最近可见的历史帧，可切换为更早输入。每个面板是该时刻的整幅录像，含触觉与结果叠字。
策略读取原始传感数据。位置可见性按原图和模型输入分辨率核验，无法据此确认纹理可辨或策略调用了过去信息。
运动会改变可见性。同一执行可贡献多条记录，不可视为独立样本。位移为事后实测。</footer>
</main>
<script type="application/json" id="records">__RECORDS__</script>
<script>
const el = id=>document.getElementById(id), data=JSON.parse(el('records').textContent);
const all=data.rows, label=(i)=>'帧 '+i+' · '+(i/20).toFixed(2)+' s';
const option=(title,val)=>new Option(title,val);
function choices(k){
 const values=Array.from(new Set(all.map(r=>r[k]))).sort();
 el(k).replaceChildren(option('全部',''),...values.map(x=>option(x,x)));
}
el('summary').textContent=(data.draft?'开发快照　':'')+'选择前已核验 '+data.total+' 次规划，其中 '+all.length+' 次同时满足当前缺失与历史可见。';
let group=[];
function seek(id,src,t){
 const video=el(id);
 const jump=()=>{video.pause(); video.currentTime=(t+.15)/20};
 video.onerror=()=>{el('error').textContent='媒体不可用，请检查本地录像和浏览器 H.264 支持。'};
 video.onloadedmetadata=jump;
 if(video.getAttribute('src')!==src){video.src=src;}
 else if(video.readyState>=1){jump()}
}
function selectPast(){
 const r=group[el('case').selectedIndex],i=el('past').selectedIndex, then=r.visible[i];
 seek('left',r.src,then);
 el('elapsed').textContent='相隔 '+(50*(r.step-then))+' ms　目标位置变化 '+r.mm[i].toFixed(3)+' mm';
}
function show(){
 const i=el('case').selectedIndex,r=group[i];
 el('prev').disabled=i<=0;el('next').disabled=i<0||i+1>=group.length;
 el('count').textContent=group.length?(i+1)+' / '+group.length:'无符合条件的请求';
 el('samples').hidden=!r; el('error').textContent='';
 if(!r)return;
 el('tick').textContent=label(r.step);
 el('info').textContent='首次明确选择所用观测 '+label(r.selection)+'　官方结果 '+(r.ok?'成功':'未完成');
 el('link').href=r.src;
 el('past').replaceChildren(...r.visible.map(x=>option(label(x),x)));
 el('past').selectedIndex=r.visible.length-1;
 seek('right',r.src,r.step);selectPast();
}
function filter(){
 group=all.filter(r=>['scene','mode'].every(k=>!el(k).value||String(r[k])===el(k).value)
  &&(!el('touch').value||String(r.read)===el('touch').value));
 el('case').replaceChildren(...group.map((r,i)=>option(r.queue+' · '+r.scene+' · '+r.mode+' · 种子 '+r.seed+' · t='+r.step,i)));
 show();
}
choices('mode');choices('scene');
for(const k of ['mode','scene','touch'])el(k).onchange=filter;
el('case').onchange=show; el('past').onchange=selectPast;
el('next').onclick=()=>{el('case').selectedIndex++;show()};
el('prev').onclick=()=>{el('case').selectedIndex--;show()};
filter();
</script></html>"""


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    args.add_argument("--data", type=Path, required=True)
    args.add_argument("--run", type=Path, required=True)
    args.add_argument("--out", type=Path, required=True)
    args.add_argument("--preview", action="store_true")
    a = args.parse_args()
    doc = snapshot(Packet(a.data, a.preview), a.run.resolve(), a.out.resolve())
    with a.out.open("x", encoding="utf-8") as out:
        payload = json.dumps(doc, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        out.write(PAGE.replace("__RECORDS__", payload.replace("<", r"\u003c")))
