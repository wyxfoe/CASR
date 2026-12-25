"""Render a synchronized overview of scene 8801 from seven distinct recordings.

No policy or simulator imports at runtime beyond the existing offline report reader.
All distances use the fixed pad at pre-move. Videos show measured states 0..T.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import csv
from functools import lru_cache
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from campaign_shared_ledger import records
from casr_movie import Movie, read, require, sha, verify, write
from report_univtac import local_pose, observation, predicate

# All labels correspond to independent recordings, no historical cohort pooling.
SHOW = ("fm_single01","a_parallel","a_query","a_hybrid","fm_native01","b_s2","b_s3")
NAMES = ("Vision", "Parallel", "CASR Query", "CASR Hybrid", "Vision", "Vision", "Vision")
BG, PANEL, TEXT, HINT = "#101a2b","#18263c","#f4f7fb","#b9c9dd"
TEAL, GOLD, CORAL, STEEL = "#62dfcb","#ffc47a","#ff9484","#8bbcff"
W,H,TOP = 480,438,80


def trial(row, folder):
    """Read approved, hashed frames only. Command t acts between states t and t+1."""
    n=int(row["steps"])
    result=read(folder/"result.json")
    require(sha(folder/"result.json")==row["receipt"] and int(row["scene"])==result["scene"]==8801
            and int(row["success"])==int(result["success"]) and row["mode"]==result["policy"] and
            n==result["steps"] and row["goal"]==result["goal"]=="orange", "episode mismatch")
    for k in ("trajectory.npz","rgb.zip"):
        require(sha(folder/k)==result["files"][k],"changed source "+k)
    with np.load(folder/"trajectory.npz") as z:
        g,o=z["orange"][0],z["green"][0]
        item=z["item"].astype(float)
        target,meas,commands=[z[k][...,:7].astype(float) for k in ("target","q","predicted")]
    require(len(item)==n+1 and meas.shape==(n+1,7) and target.shape==(n,7),"invalid lengths")
    np.testing.assert_array_equal(target,commands[:,:8].reshape(-1,7)[:n])
    d,cos=local_pose(item,g)
    gate=predicate(d,cos)
    other=predicate(*local_pose(item,o))
    require(not gate[:-1].any() and gate[-1]==result["success"], "wrong termination state")
    direction=(g[:2]-o[:2]).astype(float)
    direction/=np.linalg.norm(direction)
    x=(item[:,:2]-item[0,:2])@direction*1e3
    rw=np.full(n+1,np.nan)
    rw[8:n:8]=abs(commands[1:,0]-commands[:-1,8]).max(1)*1e3
    jumps=np.r_[np.nan,abs(np.diff(target,axis=0)).max(1)*1e3,np.nan]
    error=np.r_[abs(meas[1:]-target).mean(1)*1e3,np.nan]
    warn=(rw>50)|(jumps>50)|(error>5)
    require((str(warn.argmax()) if warn.any() else "")==row["first_alarm"], "inconsistent alarms")
    return dict(run=row["run"],schema=row["schema"],n=n,folder=folder,row=row,
                success=result["success"],d=np.linalg.norm(d,axis=1)*1e3,correct=gate,other=other,
                cos=cos,local=d*1e3,project=x,rw=rw,jump=jumps,error=error,alarm=warn,
                nearest=int(np.argmin(np.linalg.norm(d,axis=1))))


def observations(trials):
    for a in trials:
        for t in range(a["n"]+1):
            yield dict(run=a["run"],state=t,seconds=t/60,signed_towards_mm=a["project"][t],
                       xyz_distance_mm=a["d"][t],local_x_mm=a["local"][t,0],local_y_mm=a["local"][t,1],
                       local_z_mm=a["local"][t,2],cos=a["cos"][t],official_at_state=int(a["correct"][t]),
                       other_pad_pose=int(a["other"][t]),**{k+"_cmd_mrad":a[k][t] if np.isfinite(a[k][t]) else ""
                       for k in ("rw","jump","error")},alarm_command_t=int(a["alarm"][t]) if t<a["n"] else "")


@lru_cache(None)
def font(size,strong):
    f = "Bold" if strong else "Regular"
    return ImageFont.truetype(f"/usr/share/fonts/opentype/noto/NotoSansCJK-{f}.ttc",size,index=2)


def txt(d,x,y,text,size=17,c=TEXT,bold=False,anchor="lm"):
    d.text((x,y),text,fill=c,anchor=anchor,font=font(size,bold))


def panel(a, stream, t, name, limit):
    """Freeze only after termination. Do not expose later data in the sparkline."""
    k=min(t,a["n"])
    im=Image.new("RGB",(W,H),PANEL)
    im.paste(Image.fromarray(observation(stream,k,"head")),(0,46))
    p=ImageDraw.Draw(im)
    txt(p,14,22,name,22,TEXT,True)
    txt(p,210,22,a["schema"],19,STEEL,True)
    ended=t>=a["n"]
    msg="成功" if a["success"] else "超时"
    status=(msg+f"  t={k}") if ended else "运行中"
    color=(TEAL if a["success"] else CORAL) if ended else HINT
    txt(p,W-14,22,status,18,color,True,"rm")
    txt(p,14,339,f'距目标  {a["d"][k]:.1f} mm',17)
    txt(p,207,339,f'沿轴  {a["project"][k]:+.1f}',17,TEAL)
    onset=a["row"]["first_alarm"]
    # The alarm also uses post-step MAE, so reveal it after that control step.
    if onset and int(onset)<k:
        txt(p,465,339,f'首警 {onset}',16,CORAL,True,"rm")
    elif ended:
        strict=bool(int(a["row"]["strict_all"]))
        txt(p,465,339,"全程达标" if strict else "未达标",16,TEAL if strict else GOLD,True,"rm")
    left,w,cy=16,448,392
    base=max(0,k-72)
    def xy(i):
        return left+round((i-base)*w/72),cy-round(a["project"][i]*35/limit)
    p.line((left,cy,left+w,cy),fill="#58697e",width=1)
    for i in range(base,base+73):
        if i%8==0:
            u,_=xy(i) if i<len(a["project"]) else (left+round((i-base)*w/72),0)
            p.line((u,cy-3,u,cy+3),fill=HINT,width=1)
    points=[xy(i) for i in range(base,k+1)]
    if len(points)>1:
        p.line(points,fill=TEAL,width=3)
    for i in range(base,k):
        if a["alarm"][i]:
            u,v=xy(i)
            p.ellipse((u-2,v-2,u+2,v+2),fill=CORAL)
    u,v=points[-1]
    p.ellipse((u-4,v-4,u+4,v+4),fill=TEXT)
    p.rectangle((0,0,W-1,H-1),outline=BG,width=2)
    return im

def legend(limit):
    card=Image.new("RGB",(W,H),BG)
    p=ImageDraw.Draw(card)
    txt(p,22,27,"怎样读这段录像",24,TEXT,True)
    for y,label,value,color in (
        (80,"目标","粗糙物体放至橙色垫位",GOLD),
        (125,"距离","物体至目标位姿的位置差，单位 mm",HINT),
        (170,"沿轴","向正确侧为正，向错误侧为负",TEAL),
        (215,"曲线",f"72 步滑窗，纵轴 ±{limit} mm，刻度 8 步",HINT),
        (260,"红点","指令改写、实跳或跟踪误差越界",CORAL),
        (305,"终帧","提前结束的策略不再更新画面",HINT),
        (350,"上排","相同差分处理，四种融合方式",TEXT),
        (395,"下排","原版、保留臂历史、仅当前状态",TEXT)):
        txt(p,22,y,label,18,color,True)
        txt(p,96,y,value,18,color)
    return card


def render(trials,out):
    require([r["run"] for r in trials]==list(SHOW), "missing recordings")
    limit=int(np.ceil(max(abs(a["project"]).max() for a in trials)/20))*20
    last=max(a["n"] for a in trials)
    legend_tile=legend(limit)
    receipts=[]
    for length, fps, name in ((last,60,"scene8801"), (min(72,last),15,"scene8801_first72_quarter_speed")):
        path=out/(name+".mp4")
        with ExitStack() as stack:
            streams=[stack.enter_context(ZipFile(a["folder"]/"rgb.zip")) for a in trials]
            movie=stack.enter_context(Movie(path,fps=fps,crf=15,threads=3))
            # Cached terminal panels remain fixed when their time indicators stop.
            frozen={}
            for t in range(length+1):
                view=Image.new("RGB",(4*W,2*H+TOP),BG)
                d=ImageDraw.Draw(view)
                txt(d,20,36,"UniVTAC     /     8801     ·     物体分类",29,TEXT,True)
                txt(d,646,38,"同编号开发场景     ·     按物理时间对齐     ·     预抓持后的状态不完全相同",21,HINT)
                speed="正常速度" if fps==60 else "0.25 倍速"
                txt(d,1898,36,f"{speed}       t={t:03d}       {t/60:5.3f} s",25,TEAL,True,"rm")
                for i,(a,z) in enumerate(zip(trials,streams)):
                    if i in frozen:
                        block=frozen[i]
                    else:
                        block=panel(a,z,t,NAMES[i],limit)
                        if t>=a["n"]:
                            frozen[i]=block
                    view.paste(block,(W*(i%4),TOP+H*(i//4)))
                view.paste(legend_tile,(3*W,TOP+H))
                movie.frame(np.asarray(view))
                if fps==60 and t in (0,8,16,24,32,40,48,72,last//2,last):
                    view.save(out/f"state_{t:03d}.jpg",quality=95)
        receipts.append(dict(name=path.name,quality=verify(path,length+1,fps,TOP)))
    return receipts


def cohort(csv_path,root,original):
    trials=[]
    rows=records(csv_path)
    for group in SHOW:
        group_rows=[r for r in rows if r["run"]==group and r["scene"]=="8801"]
        require(len(group_rows)==1,"missing or duplicate recording "+group)
        row=group_rows[0]
        base=original/"output"/group if group.startswith("fm_") else root.joinpath(*group.split("_"))/"sim"
        trials.append(trial(row,base/f'8801_{row["mode"]}'))
    return trials


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("root","original","episodes","out"):
        parser.add_argument("--"+name,type=Path,required=True)
    args=parser.parse_args()
    trials=cohort(args.episodes,args.root,args.original)
    out=args.out
    out.mkdir(exist_ok=False,parents=True)
    data=list(observations(trials))
    with (out/"scene8801.csv").open("x",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(data[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(data)
    video=render(trials,out)
    write(out/"media.json",dict(videos=video,source_sha256=sha(__file__),
        inputs={a["run"]:a["row"]["receipt"] for a in trials},data_sha256=sha(out/"scene8801.csv")))
    print([(item["name"],item["quality"]["decoded"]) for item in video])


if __name__=="__main__":
    main()
