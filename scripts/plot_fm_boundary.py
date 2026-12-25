"""Aligned first three plans and physical execution, one page per trace. All axes are control indices."""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np

# Line / breakpoint style. Includes an independent dotted measured series.
COLORS=("#5B0DAD","#128796","#D15A21")
INK="#192F46"
SLATE="#5C6E82"
TITLES={"grasp_classify":"UniVTAC  /  Grasp Classify","weight_classification":"OpenViTac  /  Weight",
        "hardness_classification":"OpenViTac  /  Hardness","precision/04":"TacMind  /  Precision 04",
        "dynamic/00":"TacMind  /  Dynamic 00","recog/03":"TacMind  /  Recog 03","recog/07":"TacMind  /  Recog 07"}
MODES=dict(vision="Vision FM",parallel="Parallel FM",query="CASR Query",hybrid="Hybrid FM",
           act="ACT",diffusion="DP",pi05="π0.5",act_tactile="ACT Tactile")
GROUPS=dict(nominal="Archive",diagnostic_repeat="Instrumentation repeat",
            fm_native01="Lossless original",fm_single01="Single-factor diagnostic")
mpl.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"pdf.fonttype":42,"ps.fonttype":42,
        "axes.linewidth":.9,"axes.labelcolor":INK,"axes.edgecolor":"#64798E",
        "text.color":INK,"xtick.color":SLATE,"ytick.color":SLATE,"xtick.direction":"out",
        "ytick.direction":"out","axes.grid":False,"figure.facecolor":"white"})


def get_rows(path):
    with path.open() as f:
        yield from csv.DictReader(f)


def group(rows):
    return tuple(rows[k] for k in ("task","group","policy","scene"))


def series(rows,key):
    return np.array([float(r[key]) for r in rows])


def ingest(path):
    data={}
    for r in get_rows(path/"episodes.csv"):
        if r["policy"]=="expert":
            continue
        data[group(r)]=(r,[],defaultdict(list))
    for v in get_rows(path/"steps.csv"):
        if group(v) in data and int(v["t"])<32:
            data[group(v)][1].append(v)
    for v in get_rows(path/"plans.csv"):
        data[group(v)][2][int(v["plan_t"])].append(v)
    return data


def draw(ax,steps,plans,j,base,finger=False):
    sent=series(steps,"finger_target_um" if finger else f"sent_J{j}_rad")
    post=series(steps,"finger_post_um" if finger else f"post_J{j}_rad")
    scale=1 if finger else 1000
    horizon=max(int(u[-1]["target_t"]) for u in plans.values())
    t=series(steps,"t")
    subset=t<=horizon
    # Issued targets and post states are compared by action index t. q[t+1] follows that command.
    ax.plot(t[subset],(sent[subset]-base)*scale,lw=1.05,linestyle=":",color="#4D596E",zorder=3)
    for i,(request,r) in enumerate(sorted(plans.items())):
        if i:
            ax.axvline(request,c=COLORS[i],ls=(0,(3,3)),lw=1.1,alpha=.68,zorder=0)
        xx=series(r,"target_t")
        val=(series(r,"finger_um" if finger else f"joint{j}_rad")-base)*scale
        ax.plot(xx,val,color=COLORS[i],lw=2.2,alpha=.90,solid_capstyle="round",zorder=2)
        ax.scatter(xx[0],val[0],marker="s",s=32,color=COLORS[i],zorder=5,edgecolor="white",linewidths=.5)
    ax.scatter(t[subset],(sent[subset]-base)*scale,s=28,facecolors="none",edgecolors=INK,zorder=6,lw=.85)
    ax.plot(t[subset],(post[subset]-base)*scale,color=INK,lw=.9,marker="x",ms=4.5,zorder=7,mew=1.05)
    ax.set_xlim(-.5,horizon+.6)
    ax.set_xticks(sorted(set(range(0,horizon+1,4 if horizon>=23 else 2))|{horizon}))
    ax.margins(y=.14)
    ax.tick_params(direction="out",length=4,width=.8)
    ax.set_ylabel("Finger 1  (µm)" if finger else f"Joint {j}  (mrad)",fontsize=11,weight="bold")


def page(row,steps,plans):
    b=int(row["prefix"])
    assert sorted(plans)==[0,b,2*b]
    can=bool(row["second_rewrite_worst_joint"])
    axis=int(row["second_rewrite_worst_joint"]) if can else int(np.argmax(
         [abs(float(steps[b][f"sent_J{i}_rad"])-float(steps[b-1][f"sent_J{i}_rad"])) for i in range(1,8)]))+1
    f,axes=plt.subplots(2,1,figsize=(10.6,6.65),sharex=True)
    f.subplots_adjust(left=.113,right=.964,top=.782,bottom=.155,hspace=.20)
    draw(axes[0],steps,plans,axis,float(steps[0][f"pre_J{axis}_rad"]))
    draw(axes[1],steps,plans,axis,float(steps[0]["finger_pre_um"]),True)
    axes[1].set_xlabel("Command index  t     ·     zero-based",labelpad=6,weight="bold",fontsize=11)
    name=TITLES[row["task"]]
    title=f"{name}     ·     {MODES[row['policy']]}     ·     {row['scene']}"
    f.text(.055,.94,title,weight="bold",size=15)
    f.text(.961,.944,GROUPS.get(row["group"],row["group"]),ha="right",fontsize=10,weight="bold",color=SLATE)
    m=f"{float(row['second_rewrite_mrad']):.2f} mrad" if can else "unavailable (prefix only)"
    desc=f"t = {b}     |     Rewrite  {m}     ·     Sent jump  {float(row['second_cmd_jump_mrad']):.2f} mrad     ·     Block 2 MAE  {float(row['second_block_mae_mrad']):.2f} mrad"
    f.text(.055,.89,desc,color=SLATE,size=10.8)
    handles=[Line2D([],[],c=c,lw=2.5,label=f"Plan {i+1}   t={i*b}") for i,c in enumerate(COLORS)]
    handles.extend((Line2D([],[],c=INK,ls=":",marker="o",mfc="none",lw=1,label="Sent [t]"),
             Line2D([],[],c=INK,marker="x",lw=1,label="Measured [t+1]")))
    f.legend(handles=handles,ncol=5,frameon=False,loc="upper center",bbox_to_anchor=(.525,.866),
             borderaxespad=0,handlelength=2.4,columnspacing=2.1,fontsize=10)
    note=f"From t = {3*b}, sent values use later plans." if max(int(u[-1]["target_t"]) for u in plans.values())>=3*b else ""
    f.text(.054,.023,"Relative to reset.  Largest first-rewrite axis (jump if prefix only).  Squares mark plan starts.  "
           +note,color=SLATE,size=8.8)
    return f


def atlas(root,runs,out):
    out.mkdir(exist_ok=False,parents=True)
    with PdfPages(out/"first_three_plans.pdf",metadata={"CreationDate":None}) as pdf, (out/"pages.csv").open("x") as fh:
        w=csv.writer(fh,lineterminator="\n")
        w.writerow(("page","task","group","policy","scene","png"))
        page_no=0
        for run in runs:
            data=ingest(root/run)
            for k,(r,s,p) in sorted(data.items(),key=lambda item:(item[0][0]!="grasp_classify",item[0])):
                fig=page(r,s,p)
                page_no+=1
                pdf.savefig(fig,dpi=300)
                png=""
                if r["task"]=="grasp_classify":
                    png=f"{r['group']}_{r['scene']}_{r['policy']}.png"
                    fig.savefig(out/png,dpi=300)
                w.writerow((page_no,*k,png))
                plt.close(fig)
                if page_no%30==0:
                    print(page_no,flush=True)
    print(page_no,"pages")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--runs",nargs="+",default=["observed"])
    a=p.parse_args()
    atlas(a.root,a.runs,a.out)
