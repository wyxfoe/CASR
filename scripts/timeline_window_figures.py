"""Render evidence from the frozen CPU tables and unmodified simultaneous frames."""
from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.lines import Line2D
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from timeline_window_blind import VIEWS, frames, index, actual
from timeline_window_protocol import CONFIGS, config, rows, require, table
from timeline_window_score import flag, union


DARK = "#202A36"
GREY = "#626C79"
COOL = "#147C7C"
RED = "#C0392B"
LINE = "#D7DDE2"
NAVY = "#305489"
MUTE = "#F1F4F6"
FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-"
FAMILY = FontProperties(fname=FONT+"Regular.ttc").get_name()
mpl.rcParams.update({"font.family":["DejaVu Sans",FAMILY],"axes.spines.top":False,
                     "axes.spines.right":False,"axes.spines.left":False,
                     "axes.spines.bottom":False,"axes.unicode_minus":False,
                     "text.color":DARK,"xtick.color":GREY,"ytick.color":GREY,
                     "xtick.major.size":0,"ytick.major.size":0,"axes.axisbelow":True,
                     "font.size":9, "hatch.color":"white","hatch.linewidth":1.1})


def canvas(title, sub, width=10.6, height=4.55):
    fig = plt.figure(figsize=(width,height), facecolor="white")
    fig.text(.035,.921,title,fontsize=15,weight="bold")
    fig.text(.035,.852,sub,color=GREY,fontsize=9.5)
    return fig


def save(fig, out):
    require(not out.exists(), out)
    fig.savefig(out, dpi=300, metadata={"Software":"CASR timeline"})
    plt.close(fig)


def performance(bench,out):
    items = rows(bench/"latency_raw.csv")
    require(len(items)==640,"incomplete planning series")
    fig = canvas("完整规划延迟与轮间波动",
                 "NVIDIA H200     /     单请求、双相机、64 个视觉 token     /     每档 4 个独立进程 × 40 次稳态请求")
    left = fig.add_axes([.09,.22,.46,.50])
    left.set_title("全部 640 次本地 Worker 计时", loc="left", pad=19, fontweight="bold", fontsize=10.5)
    right = fig.add_axes([.655,.22,.305,.50])
    right.set_title("逐轮中位数", loc="left", pad=19, fontweight="bold", fontsize=10.5)
    colors=(GREY,"#A27A45",COOL,RED)
    for n,(c,ink) in enumerate(zip(CONFIGS,colors)):
        x = [r for r in items if r["config"]==c]
        values = np.array([float(r["worker_ms"]) for r in x])
        rounds = np.array([int(r["round"]) for r in x])
        y = 3-n
        for rnd in (1,2,3,4):
            xs = values[rounds==rnd]
            left.scatter(xs, y+.11*(2.5-rnd)+np.linspace(-.03,.03,len(xs)),
                         color=ink,s=5.5,alpha=.37,linewidth=0)
        p50,p95 = np.percentile(values,[50,95])
        left.plot([p50,p95],[y-.32]*2,color=ink,lw=1.1)
        left.scatter([p50],[y-.32],s=23,color=ink)
        left.scatter([p95],[y-.32],s=25,marker="|",color=ink,linewidths=1.5)
        left.text(108.8,y,f"{p50:5.2f}   /   {p95:5.2f}",ha="right",va="center",fontsize=8.2,color=DARK)
        series = [np.median(values[rounds==r]) for r in (1,2,3,4)]
        right.plot(range(1,5),series,"o-",color=ink,ms=4,lw=1.35,label=c)
    left.set_xlim(83,109.0)
    left.set_xticks([85,90,95,100])
    left.set_yticks(range(4),CONFIGS[::-1],fontsize=10,weight="bold",color=DARK)
    left.set_ylim(-.56,3.54)
    left.grid(axis="x",color=LINE,lw=.55)
    left.text(108.8,3.56,"P50     /     P95",ha="right",fontsize=8,color=GREY)
    left.set_xlabel("本地规划耗时（ms）",labelpad=8)
    right.set_xticks(range(1,5),["第 1 轮","第 2 轮","第 3 轮","第 4 轮"])
    right.set_xlim(.77,4.23)
    right.set_ylim(83.5,102.4)
    right.set_yticks([85,90,95,100])
    right.set_ylabel("ms",labelpad=4,rotation=0)
    right.grid(axis="y",color=LINE,lw=.55)
    right.legend(ncol=4,loc="center",bbox_to_anchor=(.5,.54),borderpad=.1,
                 columnspacing=1.2,handlelength=1.0,fontsize=8,frameon=False)
    fig.text(.035,.037,"点为逐请求计时，下方圆点与短竖线标出中位数与第 95 百分位。未裁剪尾部，另存冷启动与分段记录。",fontsize=8.5,color=GREY)
    save(fig,out/"latency_distribution.png")


def tradeoff(bench, cover, out):
    data = rows(cover/"coverage_summary.csv")
    perf = {r["config"]:r for r in rows(bench/"perf_summary.csv")}
    subset = {(r["task"],r["split"],r["config"]):r for r in data}
    fig=canvas("同样输出 64 个视觉 token，输入覆盖与计算成本仍有差异",
               "左侧按轨迹计数，每条只取首个合格事件。右侧使用 Recog 07 固定输入和已有 36 维 Query，在 H200 上实测。",height=4.85)
    left=fig.add_axes([.075,.25,.39,.48])
    right=fig.add_axes([.565,.25,.395,.48])
    x = np.arange(4)
    # Grouped bars with white hatching distinguish sampling evidence from current cue sufficiency.
    groups = [("recog","train","Recog 训练"),("recog","val","Recog 验证"),
              ("fr3","train","FR3 训练"),("fr3","val","FR3 验证")]
    left.set_title("当前双视角均缺失时，历史补回的事件数",loc="left",fontweight="bold",fontsize=10.5,pad=16)
    maxima=[]
    for j,(task,split,name) in enumerate(groups):
        vals = [int(subset[task,split,c]["new"]) for c in CONFIGS]
        maxima.extend(vals)
        den = {int(subset[task,split,c]["assessable"]) for c in CONFIGS}
        require(len(den)==1,"panel changes denominator")
        bars=left.bar(x+(j-1.5)*.193,vals,width=.18,color=[COOL,NAVY,"#707070","#B8BFC7"][j],
                      edgecolor="white",linewidth=0,hatch="//" if j%2 else None,label=f"{name}  n={den.pop()}")
        left.bar_label(bars,fontsize=8, padding=2)
    left.set_ylim(0,max(maxima+[1])*1.25)
    left.yaxis.set_major_locator(mpl.ticker.MaxNLocator(nbins=5,integer=True))
    left.set_xticks(x,CONFIGS,weight="bold",color=DARK)
    left.legend(loc="upper center",bbox_to_anchor=(.5,-.12),ncol=2,frameon=False,fontsize=8)
    left.grid(axis="y",color=LINE,lw=.55)
    right.set_title("完整 Worker 与视觉主干（ms）",loc="left",fontweight="bold",fontsize=10.5,pad=16)
    for j,(m,lab,col) in enumerate((("encoder_p50_ms","编码 P50","#C8C8C8"),
                                    ("worker_p50_ms","完整 P50","#707070"),
                                    ("worker_p95_ms","完整 P95",RED))):
        v = [float(perf[c][m]) for c in CONFIGS]
        bars=right.bar(x+(j-1)*.235,v,width=.217,color=col,edgecolor="white",
                       linewidth=0,hatch="//" if j==2 else None,label=lab)
        right.bar_label(bars,fmt="%.1f",fontsize=7.0,padding=(7 if j==2 else 2))
    right.set_ylim(0,122)
    right.set_xticks(x,CONFIGS,weight="bold",color=DARK)
    right.grid(axis="y",color=LINE,lw=.55)
    right.legend(loc="upper center",bbox_to_anchor=(.5,-.12),ncol=3,frameon=False,fontsize=8)
    fig.text(.035,.028,"历史可见只表示原始图像存在证据。时空池化能否保留该线索、策略能否利用它，均需另行验证。",fontsize=8.5,color=GREY)
    save(fig,out/"evidence_cost.png")


def txt(d,at,word,size=25,color=DARK,align="lm",bold=False):
    font=ImageFont.truetype(FONT+("Bold" if bold else "Regular")+".ttc",size,index=2)
    d.text(at,word,font=font,fill=color,anchor=align)


def policy_clip(run, domain, e):
    source=next(r for r in index(run,domain,secondary=e["primary"]=="0") if r["event_id"]==e["event_id"])
    raw=frames(run,domain,source,list(range(-31,1)),tactile=True)
    return {view:[actual(i,domain) if view in VIEWS[domain] else i for i in images]
            for view,images in raw.items()}


def cue_states(run,task,ep,event,cue,t):
    presence=defaultdict(list)
    import csv
    with (run/task/"visibility.csv").open() as f:
        for r in csv.DictReader(f):
            if r["episode"]!=ep or r["cue"]!=cue or not t-31<=int(r["frame"])<=t:
                continue
            if task=="recog" and r["event_id"]!=event:
                continue
            presence[int(r["frame"])].append(flag(r["visible"]))
    require(all(len(presence[i])>=2 for i in range(t-31,t+1)),"missing frame annotation")
    return [union(presence[i]) for i in range(t-31,t+1)]


def plot_touch(run,task,e,t,width,height):
    import csv
    p=run/task/("tactile.csv" if task=="recog" else "frames.csv")
    with p.open() as f:
        records=[r for r in csv.DictReader(f) if r["episode"]==e["episode"] and t-31<=int(r["frame"])<=t]
    require(len(records)==32,"unaligned tactile curve")
    times=np.array([float(r["source_s" if task=="recog" else "source_timestamp"]) for r in records])
    ms=(times-times[-1])*1000
    fields=("left_mae","right_mae") if task=="recog" else ("left_rms","right_rms")
    values=[[float(r[k]) for r in records] for k in fields]
    if task=="recog":
        onset=int(e["first_touch_tick"])*10-t*50
        confirmed=(int(e["touch_confirm_frame"])-t)*50
        what="持续力起点"
    else:
        onset=1000*(float(e["onset_s"])-times[-1])
        confirmed=1000*(float(e["confirm_s"])-times[-1])
        what="形变代理起点"
    fig=plt.figure(figsize=(width/200,height/200),dpi=200,facecolor="white")
    ax=fig.add_axes([.064,.29,.915,.58])
    for k,ink,lab in zip(values,(NAVY,COOL),("左指","右指")):
        ax.plot(ms,k,"o-",lw=1.5,ms=2.5,color=ink,label=lab)
    for x,ink,lab,style in ((onset,RED,what,"--"), (confirmed,GREY,"变化确认",":")):
        ax.axvline(x,color=ink,ls=style,linewidth=1.4,label=f"{lab}  {x:+.0f} ms")
    ax.set_ylim(bottom=0,top=max(np.max(values)*1.18,1.5))
    ax.set_xlim(ms[0],0)
    ax.yaxis.set_major_locator(mpl.ticker.MaxNLocator(nbins=3,integer=True))
    ax.set_xlabel("距本次请求或离线决策点的时间（ms）",labelpad=3)
    ax.grid(axis="y",lw=.5,color=LINE)
    ax.legend(loc="lower left",bbox_to_anchor=(0,1),ncol=4,borderaxespad=0,frameon=False,fontsize=8.6)
    fig.canvas.draw()
    im=Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[:,:,:3]).copy()
    plt.close(fig)
    return im


def timeline(run,cover,task,ep,heading,detail,filename,out,*,event=None):
    e=next(s for s in rows(run/task/"events.csv") if s["episode"]==ep
           and (s["event_id"]==event if event else s["primary"]=="1"))
    t=int(e["t"])
    source="all_events_windows.csv" if event else "windows.csv"
    group={r["config"]:r for r in rows(cover/source) if r["event_id"]==e["event_id"]
           and r["episode"]==ep and r["task"]==task and r["level"]=="primary"}
    require(all(int(w["t"])==t for w in group.values()),"different request")
    require(all(group[c]["common"]=="1" for c in CONFIGS),"unknown timing example")
    cue=e["cue"] if task=="fr3" else ("position_s0" if "position_s0" in e["primary_cues"] else e["primary_cues"].split("|")[0])
    cue_title={"position_s0":"左远盖","position_s1":"左近盖","position_s2":"右盖",
               "gauze_position":"纱布","stand_position":"支架"}[cue]
    frameset=policy_clip(run,task,e)
    states=cue_states(run,task,ep,e["event_id"],cue,t)
    cell=66
    x0=250
    width=x0+cell*32+60
    paper=Image.new("RGB",(width,1470),"white")
    d=ImageDraw.Draw(paper)
    txt(d,(45,46),heading,40,bold=True)
    txt(d,(width-56,44),f"{ep}   /   t = {t}",26,GREY,"rm")
    txt(d,(45,101),detail,28)
    txt(d,(45,159),f"{cue_title}位置",25,bold=True)
    for u, status in enumerate(states):
        x=x0+u*cell
        ink={1:COOL,0:"#B8C0CB",-1:"#D4A044"}[status]
        d.rectangle((x,135,x+cell-3,179),fill=ink)
        txt(d,(x+cell//2,157),str(t-31+u),22,"white" if status else DARK,"mm",True)
    for j,c in enumerate(CONFIGS):
        row=group[c]
        ix=[int(s) for s in row["indices"].split()]
        yy=193+j*154
        txt(d,(45,yy+25),c,32,bold=True)
        txt(d,(45,yy+67),f"{len(ix)} 帧 / 视角",23,GREY)
        txt(d,(45,yy+103),f"{float(row['span_ms']):.0f} ms",23,GREY)
        d.rectangle((x0,yy,x0+32*cell-3,yy+135),fill=MUTE)
        for b in range(32):
            if b%4==0:
                d.line((x0+b*cell,yy,x0+b*cell,yy+134),fill=LINE,width=2)
        for a,i in enumerate(ix):
            u=i-t+31
            require(0<=u<=31,"example range")
            xx=x0+cell*u
            for k,v in enumerate(VIEWS[task]):
                im=frameset[v][u].resize((cell-2,cell-2),Image.Resampling.LANCZOS)
                paper.paste(im,(xx,yy+k*cell))
            d.rectangle((xx,yy+131,xx+cell-2,yy+137),fill=NAVY if a<len(ix)//2 else RED)
    views="外部 / 腕部" if task=="recog" else "正面 / 高位"
    txt(d,(45,844),f"每档上 / 下为{views}，浅灰空位未采样。上方帧号色带",24,GREY)
    x=855
    for label,ink,size in [("可定位",COOL,196),("不可见","#B8C0CB",196),("不确定","#D4A044",196),
                           ("前半组底线",NAVY,260),("后半组底线",RED,265)]:
        d.rectangle((x,832,x+29,858),fill=ink)
        txt(d,(x+42,844),label,23)
        x+=size
    txt(d,(45,927),"原输入细节",29,bold=True)
    txt(d,(45,970),"原开发录像" if e["split"]=="dev" else "同一条示范",22,GREY)
    txt(d,(45,1008),"相机 256 × 256",22,GREY)
    txt(d,(45,1045),"下为同帧双指",22,GREY)
    txt(d,(45,1082),"原始触觉缩图",22,GREY)
    for j,delta in enumerate((-30,-6,0)):
        xx=x0+365*j
        txt(d,(xx+173,910),f"帧 {t+delta}     t{delta:+}",24,align="mm",bold=True)
        for k,v in enumerate(VIEWS[task]):
            paper.paste(frameset[v][31+delta].resize((170,170),Image.Resampling.LANCZOS),(xx+174*k,943))
        for k,v in enumerate(list(frameset)[2:]):
            im=frameset[v][31+delta].copy()
            im.thumbnail((162,120),Image.Resampling.LANCZOS)
            paper.paste(im,(xx+174*k+(170-im.width)//2,1121))
    txt(d,(1390,918),"两指触觉变化",28,bold=True)
    txt(d,(1390,961),"相对起始参考的灰度平均绝对差" if task=="recog" else "去中位数的 8 帧差分 RMS",22,GREY)
    plot=plot_touch(run,task,e,t,1080,390)
    paper.paste(plot,(1312,993))
    txt(d,(45,1317),"四档共用同一决策时刻，编号为原始帧号。",24,bold=True)
    txt(d,(45,1362),"接触条件来自时间轴，颜色仅标记采样与图像线索。",24,GREY)
    txt(d,(45,1420),"时序分组不能证明编码后特征保留，也不能说明策略实际读取了哪些历史画面。",23,GREY)
    dest=out/(filename+".png")
    require(not dest.exists(),dest)
    paper.save(dest,optimize=True,dpi=(300,300))
    return dict(task=task,episode=ep,event_id=e["event_id"],frame=t,figure=dest.name,cue=cue,
                status="".join("?" if i<0 else str(i) for i in states))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("run","coverage","perf","out"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--fr3-example")
    p.add_argument("--additional",action="store_true",help="Show repeated probes separately from primary votes")
    p.add_argument("--recog-only",action="store_true")
    a=p.parse_args()
    out=a.out
    out.mkdir(parents=True,exist_ok=False)
    performance(a.perf,out)
    entries=[timeline(a.run,a.coverage,"recog","recog/07/1203001",
        "Recog 07    /    历史补回一个被遮挡的备选位置",
        "接触的是左近盖。此时两路均看不到左远盖，右盖仍可见。四帧长窗跳过了当前之前的 9 帧。","recog_gain",out)]
    if not a.recog_only:
        tradeoff(a.perf,a.coverage,out)
        if a.fr3_example:
            s=next(s for s in rows(a.coverage/"windows.csv") if s["task"]=="fr3"
                   and s["episode"]==a.fr3_example and s["config"]=="L4")
            detail = ("当前至少一路已能定位目标，核查其他采样是否只增加了重复信息。" if s["outcome"]=="current"
                      else "两路当前观测都未给出可靠位置。按同一时钟索引四档历史，双侧形变仅为变化代理。")
            entries.append(timeline(a.run,a.coverage,"fr3",a.fr3_example,
                       "FR3 Dispense    /    持续抓持中的局部变化",detail,"fr3_timeline",out))
    if a.additional:
        entries.append(timeline(a.run,a.coverage,"recog","recog/07/1201009",
            "Recog 07    /    验证示范的第二次探查",
            "先碰右盖，再碰左近盖。尚未探查的左远盖在当前两路中均不可定位。此事件不进入首事件统计。",
            "recog_repeat",out,event="recog/07/1201009/e02"))
        entries.append(timeline(a.run,a.coverage,"recog","recog/07/parallel/9000",
            "Recog 07    /    Parallel 已有开发录像",
            "同一请求的历史索引复算。原策略只收到 R4，其他三行展示可采画面。第二次探查仅作补充。",
            "recog_dev",out,event="recog/07/parallel/9000/e02"))
        entries.append(timeline(a.run,a.coverage,"fr3","ep195",
            "FR3 Dispense    /    高位相机已能定位纱布",
            "正面难以判断时，高位相机仍保留位置。四档输入在当前帧就已具备这条线索。",
            "fr3_current",out))
    table(out/"examples.csv",entries)


if __name__=="__main__":
    main()
