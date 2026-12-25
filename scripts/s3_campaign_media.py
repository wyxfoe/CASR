"""Synchronize original head, wrist and fingertip images on the clean51 state clock.

No environment is started. Each camera is read once per state. A panel stops on its
own terminal state. The slow clip is the first 72 controls rendered at 15 fps.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np
from PIL import Image, ImageDraw

from campaign_shared_media import txt
from campaign_shared_plan import read, sha, write
from casr_movie import Movie, verify
from report_univtac import observation
from s3_campaign_contract import MODES, OLD_RUN, require
from s3_campaign_score import score

NAMES = {"vision": "Vision", "parallel": "Parallel", "query": "CASR Query"}
COLORS = {"vision":"#B7C9DF", "parallel":"#72DEC8", "query":"#CBA4FF"}
BG, INK, FOG, DIM = "#101B2D", "#F5F8FB", "#BBCCE1", "#526988"
GREEN, ORANGE, BAD = "#72D6A3", "#FFBE77", "#FFA297"
W, HEIGHT, TOP = 480, 936, 76


def source(evidence, run, mode, scene):
    home = evidence/"runs"/OLD_RUN/"b/s3" if mode=="vision" else run/"eval"/mode/"01"
    folder = home/"sim"/f"{scene}_{mode}"
    receipt = read(folder/"result.json")
    require(receipt["scene"]==scene and receipt["policy"]==mode and receipt["goal"]=="orange"
            and receipt["choice"]=="rough" and scene in (8801,8803), "not a focus episode")
    for f in ("rgb.zip","trajectory.npz"):
        require(sha(folder/f)==receipt["files"][f], "bad recording "+f)
    with np.load(folder/"trajectory.npz") as z:
        m, projection = score(z, "orange")
    require(receipt["steps"]==m["steps"] and int(receipt["success"])==m["success"],
            "terminal state mismatch")
    return dict(mode=mode, folder=folder, n=m["steps"], success=m["success"], project=projection,
                correct=m["first_goal"], wrong=m["first_other"], digest=sha(folder/"result.json"),
                frames=receipt["files"]["rgb.zip"])


def label(d, x, y, s):
    d.rounded_rectangle([x,y,x+65,y+26],radius=3,fill=BG)
    txt(d,x+32,y+12,s,15,INK,True,"mm")


def first_pad(a, k):
    past = [(t, side) for t,side in ((a["wrong"],"绿"),(a["correct"],"橙"))
            if t is not None and t<=k]
    return min(past) if past else (None, None)


def panel(a, stream, k, end, limit):
    mode, n = a["mode"], a["n"]
    image = Image.new("RGB",(W,HEIGHT),"#17263D")
    d = ImageDraw.Draw(image)
    txt(d,14,24,NAMES[mode],23,COLORS[mode],True)
    txt(d,191,25,"历史复用" if mode=="vision" else "本轮新增",15,FOG)
    status = "运行中" if k<n else ("成功" if a["success"] else "超时")
    status_color = FOG if k<n else GREEN if a["success"] else BAD
    txt(d,W-13,24,f"{status}  t={k}",18,status_color,True,"rm")
    for view,top,caption in (("head",49,"外部"),("wrist",319,"腕部")):
        image.paste(Image.fromarray(observation(stream,k,view)),(0,top))
        label(d,8,top+8,caption)
    for side,x,caption in (("left",0,"左触觉"),("right",240,"右触觉")):
        pad=observation(stream,k,side+"_tactile")
        image.paste(Image.fromarray(cv2.resize(pad,(240,180),interpolation=cv2.INTER_AREA)),(x,589))
        label(d,x+8,597,caption)
    trajectory=a["project"]
    txt(d,13,790,f"沿目标轴   {trajectory[k]:+.1f} mm",18,INK,True)
    arrival,pad = first_pad(a,k)
    if arrival is None:
        txt(d,W-13,790,"未到垫",17,FOG,False,"rm")
    else:
        txt(d,W-13,790,f"首达{pad}垫  t={arrival}",18,ORANGE if pad=="橙" else GREEN,True,"rm")
    for i,t0 in enumerate((8,16)):
        v = f"{trajectory[t0]:+.2f} mm" if k>=t0 else "…"
        txt(d,14+152*i,819,f"t={t0}    {v}",15,FOG,k==t0)
    txt(d,W-13,819,"终帧保留" if k==n else "实测位移",15,FOG,False,"rm")
    x = lambda j: 39 + round(423*j/end)
    y = lambda v: 876-round(37*v/limit)
    d.line((39,876,462,876),fill=DIM,width=1)
    txt(d,10,845,"橙",15,ORANGE)
    txt(d,10,906,"绿",15,GREEN)
    for j in (8,16):
        d.line((x(j),837,x(j),915),fill=DIM,width=1)
    if k:
        d.line([(x(j),y(v)) for j,v in enumerate(trajectory[:k+1])],fill=COLORS[mode],width=3)
    for j in (8,16,arrival,k):
        if j is None or j>k:
            continue
        r=5 if j in (arrival,k) else 3
        color=(ORANGE if pad=="橙" else GREEN) if j==arrival else INK
        d.ellipse((x(j)-r,y(trajectory[j])-r,x(j)+r,y(trajectory[j])+r),fill=color)
    d.line((W-1,0,W-1,HEIGHT),fill=BG,width=3)
    return image


def render(evidence, run, out, scene):
    out.mkdir(parents=True, exist_ok=False)
    group = [source(evidence,run,m,scene) for m in MODES]
    n=max(a["n"] for a in group)
    limit=max(100.,float(np.ceil(max(abs(a["project"]).max() for a in group)/10)*10))
    info = dict(scene=scene, state_hz=60, max_abs_mm=limit, input_hashes=[
        dict(mode=a["mode"],rgb_zip=a["frames"],result=a["digest"],steps=a["n"],
             first_orange=a["correct"],first_green=a["wrong"]) for a in group], videos={})
    for hz, last, stem in ((60,n,"comparison"),(15,min(n,72),"first72_quarter_speed")):
        path=out/(stem+".mp4")
        with ExitStack() as stack:
            streams=[stack.enter_context(ZipFile(a["folder"]/"rgb.zip")) for a in group]
            movie=stack.enter_context(Movie(path,fps=hz,crf=15,threads=4))
            previews={0,8,16,32,48,last//2,last}
            frozen={}
            for a in group:
                previews.update((a["correct"],a["wrong"],a["n"]))
            for t in range(last+1):
                view=Image.new("RGB",(W*3,HEIGHT+TOP),BG)
                d=ImageDraw.Draw(view)
                txt(d,15,22,f"UniVTAC    /    S3    /    {scene}",23,INK,True)
                txt(d,370,22,"粗糙物体    ·    正确目标为橙垫",20,ORANGE,True)
                speed="正常速度" if hz==60 else "0.25 倍速"
                txt(d,3*W-16,22,f"{speed}        状态 {t:03d}       {t/60:.3f} s",19,INK,True,"rm")
                txt(d,15,56,"预抓持结束后按仿真时钟同步。初始位姿有差异。正值朝橙垫，负值朝绿垫。首达要求同一帧满足完整位姿。",16,FOG)
                txt(d,3*W-16,56,f"纵轴 ±{int(limit)} mm     横轴 0–{last} 步",16,FOG,False,"rm")
                for i,(a,z) in enumerate(zip(group,streams)):
                    if i not in frozen:
                        tile=panel(a,z,t,last,limit)
                        if t==a["n"]:
                            frozen[i]=tile
                    else:
                        tile=frozen[i]
                    view.paste(tile,(W*i,TOP))
                movie.frame(np.asarray(view))
                if t in previews and hz==60:
                    view.save(out/f"state_{t:03d}.jpg",quality=95)
        info["videos"][stem]=verify(path,last+1,hz,TOP)
    write(out/"media.json",info)
    print(scene,{k:x["decoded"] for k,x in info["videos"].items()})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("evidence","run","out"):
        p.add_argument("--"+key,type=Path,required=True)
    args=p.parse_args()
    for scene in (8801,8803):
        render(args.evidence,args.run,args.out/str(scene),scene)
