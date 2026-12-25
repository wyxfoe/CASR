"""Paper-scale cohort matrix and time-aligned local pad errors. No extrapolation after termination."""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.font_manager import FontProperties
import numpy as np

from campaign_shared import SCENES
from campaign_shared_ledger import records, require
from campaign_shared_media import SHOW, cohort
from campaign_shared_plan import write, sha

INK="#172b44"
MUTED="#536478"
REF="#3d78c2"
PURPLE="#5b0dad"
BLUE="#23769e"
GREEN="#047969"
ORANGE="#bf5c12"
STYLE=dict(font=FontProperties(fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"))
BOLD=dict(font=FontProperties(fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"))
plt.rcParams.update({"font.family":"sans-serif","font.sans-serif":["DejaVu Sans","Arial","Helvetica"],
                     "text.usetex":False,"axes.edgecolor":INK,"axes.labelcolor":INK,"text.color":INK,
                     "xtick.color":MUTED,"ytick.color":MUTED,"axes.grid":False,"pdf.fonttype":42})
COHORT=(
    ("control02","vision","S0    Vision"),
    ("control02","parallel","S0    Parallel"),
    ("control02","query","S0    Query"),
    ("control02","hybrid","S0    Hybrid"),
    ("fm_native01","vision","S0    Vision"),
    ("fm_single01","vision","S1    Vision"),
    ("a_parallel","parallel","S1    Parallel"),
    ("a_query","query","S1    Query"),
    ("a_hybrid","hybrid","S1    Hybrid"),
    ("b_s2","vision","S2    Arm History"),
    ("b_s3","vision","S3    Current State"))
CHECKS=(("success","官方成功",GREEN,"o"),("strict_second","第二次达标",BLUE,"s"),
        ("strict_all","全程达标",PURPLE,"D"))


def finish(fig,base):
    for ext in (".pdf",".png"):
        require(not base.with_suffix(ext).exists(),"figure conflict")
        fig.savefig(base.with_suffix(ext),dpi=300,facecolor="white",metadata={"Creator":"CASR"})
    plt.close(fig)


def matrix(rows,base):
    require(len(rows)==len(COHORT)*5,"incomplete cohort")
    fig,ax=plt.subplots(figsize=(12.6,8.15))
    ax.set_position([0,0,1,1])
    ax.set_xlim(0,12.6)
    ax.set_ylim(8.15,0)
    ax.axis("off")
    def text(x,y,label,sz=11,bold=False,color=INK,ha="left"):
        ax.text(x,y,label,**(BOLD if bold else STYLE),fontsize=sz,color=color,ha=ha,va="center")
    text(.35,.37,"UniVTAC    /    每个场景的任务结果与动作连续性",17,True)
    text(.35,.82,"同一列为相同开发编号。每个符号代表一次独立判定，空心表示该项未通过。",10.7,color=MUTED)
    for i,(_,label,color,shape) in enumerate(CHECKS):
        x=8.03+i*1.44
        ax.scatter(x,.69,s=63,c=color,marker=shape)
        text(x+.16,.69,label,10.7,True,color)
    for x,title in ((.37,"记录组"),(1.67,"策略与条件")):
        text(x,1.35,title,10.3,True,MUTED)
    for i,scene in enumerate(SCENES):
        text(4.20+i*1.00,1.35,str(scene),10.8,True,INK,"center")
    for i,(_,s,c,_) in enumerate(CHECKS):
        text(9.44+i*1.14,1.35,s,10.5,True,c,"center")
    ax.plot([.33,12.27],[1.62]*2,color=INK,lw=1.15)
    groups={0:"历史原版",4:"同期原版",5:"差分处理",9:"重新训练"}
    for i,(run,mode,label) in enumerate(COHORT):
        y=1.91+i*.48
        rr=[r for r in rows if r["run"]==run and r["mode"]==mode]
        require([int(r["scene"]) for r in rr]==list(SCENES),"scene alignment")
        if i in groups:
            text(.37,y,groups[i],10.5,True,MUTED)
            if i:
                ax.plot([.33,12.27],[y-.24]*2,color="#c4d1df",lw=.95)
        if i in (5,6,7,8):
            ax.add_patch(Rectangle((.33,y-.24),11.94,.48,color="#f1f6fa",zorder=-1))
        text(1.67,y,label,11.3,mode=="query",PURPLE if mode=="query" else INK)
        for j,(metric,_,color,shape) in enumerate(CHECKS):
            bits=np.array([int(r[metric]) for r in rr])
            for ix,b in enumerate(bits):
                ax.scatter(4.20+ix+(j-1)*.204,y,s=58 if j!=2 else 45,marker=shape,
                           facecolors=color if b else "none",edgecolors=color if b else "#a8b6c4",lw=1.1)
            text(9.44+1.14*j,y,f"{bits.sum()} / 5",11.4,True,color if bits.any() else MUTED,"center")
    for x in (3.65,8.775):
        ax.plot([x,x],[1.15,6.98],color="#d5dfe9",lw=.7)
    ax.plot([.33,12.27],[6.98]*2,color=INK,lw=1.15)
    text(.37,7.34,"第二次   同刻改写 ≤ 20、实际跳变 ≤ 25、第二块跟踪 MAE ≤ 1 mrad。全程另需 MAE ≤ 1.1 mrad，且全程无越界警报。",10.4,color=MUTED)
    text(.37,7.77,"两次 S0 Vision 采集独立列示。S1 Vision 复用上轮结果。训练种子 0，预抓持后的真实状态不完全相同。",10.4,color=MUTED)
    finish(fig,base)


def aligned(trials,base):
    """Local-coordinate deviations on the actual first 72 states, up to early completion."""
    require(tuple(a["run"] for a in trials)==SHOW,"wrong rows")
    fig,axes=plt.subplots(2,2,figsize=(12.6,8.4))
    fig.subplots_adjust(left=.077,right=.978,bottom=.15,top=.805,wspace=.18,hspace=.66)
    fig.text(.035,.945,"场景 8801    /    物体在何时进入目标范围",**BOLD,fontsize=17)
    fig.text(.035,.898,"图中只显示前 1.2 秒。竖线标出 t = 8、16、24、48。实心圆为官方成功终点，空心方块标出首次动作警报。",**STYLE,fontsize=11,color=MUTED)
    sets=(((0,1,2,3),("Vision","Parallel","Query","Hybrid"),"S1  四种策略"),
          ((4,0,5,6),("S0","S1","S2","S3"),"Vision  四种本体条件"))
    for row,(ids,labels,title) in enumerate(sets):
        colors=(MUTED,GREEN,PURPLE,ORANGE) if row==0 else (MUTED,BLUE,GREEN,PURPLE)
        for col,ax in enumerate(axes[row]):
            limit=(20,10)[col]
            ax.set_xlim(0,72)
            ax.set_xticks(np.arange(0,73,8))
            ax.tick_params(direction="out",length=4,width=.8,labelsize=9)
            ax.axhspan(0,limit,color="#d8f3ef",alpha=.75,zorder=0)
            ax.axhline(limit,color=REF,linestyle="--",lw=1.1)
            for x in [8,16,24,48]:
                ax.axvline(x,color="#adbac7",lw=.8,ls=":",zorder=0)
            for loc,s in ax.spines.items():
                s.set_visible(True)
                s.set_linewidth(.94)
            ax.set_ylabel(("横向最大绝对误差  (mm)","轴向绝对误差  (mm)")[col],**BOLD,fontsize=11.5)
            if row:
                ax.set_xlabel("状态步  t",**STYLE,fontsize=11)
            maximum=0
            for i,(idx,color,label) in enumerate(zip(ids,colors,labels)):
                r=trials[idx]
                d=abs(r["local"][:73])
                v=(d[:,:2].max(1),d[:,2])[col]
                maximum=max(maximum,float(max(v)))
                t=np.arange(len(v))
                ax.plot(t,v,lw=1.9,color=color,label=label,zorder=3+i,ls=("-","--","-","-.")[i])
                alarm=r["row"]["first_alarm"]
                if alarm and int(alarm)<len(v):
                    j=int(alarm)
                    ax.scatter(j,v[j],facecolor="white",edgecolor=color,marker="s",s=52,lw=1.6,zorder=11)
                if r["success"] and r["n"]<=72:
                    ax.scatter(t[-1],v[-1],marker="o",color=color,edgecolor="white",lw=.8,s=60,zorder=10)
            ax.set_ylim(0,np.ceil((maximum*1.08)/10)*10)
        a=axes[row,0].get_position()
        fig.text(.037,a.y1+.027,title,**BOLD,fontsize=12.4)
        handles=[Line2D([],[],lw=2.2,color=c,label=l,ls=ls) for c,l,ls in
                 zip(colors,labels,("-","--","-","-."))]
        fig.legend(handles=handles,loc="lower right",bbox_to_anchor=(.98,a.y1+.012),ncol=4,
                   frameon=False,fontsize=10.7,handlelength=3.2,columnspacing=2.3)
    fig.text(.036,.03,"浅绿色为单项允许区间。完整成功要求同一状态的两轴横向误差均小于 20 mm，轴向误差小于 10 mm，且姿态余弦大于 0.965。",**STYLE,fontsize=10.2,color=MUTED)
    finish(fig,base)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("root","original","episodes","out"):
        p.add_argument("--"+k,type=Path,required=True)
    args=p.parse_args()
    args.out.mkdir(exist_ok=False,parents=True)
    matrix(records(args.episodes),args.out/"acceptance")
    aligned(cohort(args.episodes,args.root,args.original),args.out/"alignment")
    write(args.out/"figures.json",dict(script=sha(__file__),episodes=sha(args.episodes),
          images={path.name:sha(path) for path in sorted(args.out.iterdir())}))
