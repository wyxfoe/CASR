"""Camera-ready model schematic and quantitative views built from the verified CSVs."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np


NAVY = "#142D43"
SLATE = "#425F70"
BLUE, ICE = "#256CAC", "#EAF3FC"
TEAL, MINT = "#007E70", "#E1F5EF"
CLAY, PEACH = "#AD441C", "#FCEFE6"
GRAY = "#E5EEF1"
TEXT = "#183748"
plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42, "ps.fonttype": 42,
                     "text.color": TEXT, "axes.labelcolor": TEXT, "xtick.color": TEXT,
                     "ytick.color": TEXT, "hatch.color": "white", "hatch.linewidth": 1.2,
                     "svg.hashsalt": "casr-adaptive-frozen"})


def save(fig, out, name):
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        meta = {"CreationDate": None, "ModDate": None} if ext == "pdf" else {}
        fig.savefig(out / (name + "." + ext), dpi=300, facecolor="white", metadata=meta)
    plt.close(fig)


def diagram(out):
    """Follow AdaptiveReadout.forward. Display one of twenty evaluations."""
    fig = plt.figure(figsize=(15.5, 9.95))
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 16), ylim=(10.25, 0))
    ax.axis("off")
    def label(x, y, s, color=TEXT, size=12, weight="normal", ha="center"):
        ax.text(x, y, s, color=color, ha=ha, va="center", fontsize=size, weight=weight)
    def block(x, y, w, h, face, edge=None, line=1, radius=.12):
        ax.add_patch(FancyBboxPatch((x,y), w,h, boxstyle=f"round,pad=0,rounding_size={radius}",
                                    facecolor=face,edgecolor=edge or "none",linewidth=line))
    def arrow(points, color=SLATE, lw=1.7):
        xs,ys=zip(*points[:-1])
        if len(xs) > 1:
            ax.plot(xs,ys,color=color,linewidth=lw,solid_capstyle="round",solid_joinstyle="round")
        ax.add_patch(FancyArrowPatch(points[-2],points[-1],arrowstyle="-|>",mutation_scale=14,
                                     color=color, linewidth=lw, shrinkA=0,shrinkB=1.5))
    def card(x, w, color, face, name, first, second):
        block(x,1.18,w,1.5,face)
        label(x+.21,1.50,name,color,13,"bold","left")
        label(x+.21,1.98,first,TEXT,11.4,ha="left")
        label(x+.21,2.36,second,TEXT,11.4,ha="left")
    label(.48,.42,"Adaptive visual–tactile retrieval",NAVY,22,"bold","left")
    label(.48,.89,"Full model   /   Frozen encoders run once per action plan. The three gates update at every velocity evaluation.",SLATE,12,ha="left")
    card(.48,3.48,NAVY,"#EDF1F3","Action state  H","Noisy chunk  ·  S3 state  ·  τ","DiT block 1  ·  16 × 512")
    card(4.17,3.5,BLUE,ICE,"Current vision  M₀","Latest RGB pair × 4 repeats","2 cameras  ·  32 tokens")
    card(7.88,3.65,TEAL,MINT,"Touch  Z, E","32 frames  ·  both fingertips","16 temporal tokens + 2 × 64")
    card(11.74,3.78,BLUE,ICE,"Past vision  M−","Ages 31, 29, …, 3, 1 frames","2 cameras  ·  2 slots  ·  64 tokens")
    label(.48,3.05,"ONE VELOCITY EVALUATION",SLATE,10,"bold","left")
    ax.plot([3.64,15.5],[3.05]*2,color="#CDDBE0",lw=1)
    block(.48,3.45,3.54,2.76,"#F3F7FA",GRAY)
    label(.73,3.83,"01   Read current vision",BLUE,12.1,"bold","left")
    label(2.25,4.54,r"$C=\mathrm{Attn}_{cur}(\widehat{H},\widehat{M}_0)$",TEXT,15)
    label(2.25,5.18,r"$X=\mathrm{LN}(H+C)$",TEXT,15)
    label(2.25,5.82,"One query per action slot",SLATE,10.5)
    block(4.68,3.45,5.65,1.83,MINT)
    label(4.96,3.82,"02   Direct tactile feedback",TEAL,12.2,"bold","left")
    label(7.505,4.39,r"$F=\mathrm{Attn}_{f}(X,\widehat{Z})+W_e[E_L;E_R]$",TEXT,15)
    label(7.505,4.96,"Temporal readout plus instantaneous contact features",SLATE,10.1)
    block(4.68,5.72,5.65,1.82,MINT)
    label(4.96,6.09,"03   Tactile query correction",TEAL,12.2,"bold","left")
    label(7.505,6.64,r"$U=\mathrm{Attn}_{q}(X,\widehat{Z})$",TEXT,15)
    label(7.505,7.17,r"$Q=\mathrm{LN}(X+g_q\,U)$",TEXT,15)
    block(11.02,5.72,4.50,1.82,ICE)
    label(11.28,6.09,"04   Retrieve past vision",BLUE,12.2,"bold","left")
    label(13.27,6.68,r"$R=\mathrm{Attn}_{hist}(Q,\widehat{M}_{-})$",TEXT,15)
    label(13.27,7.18,"No valid past  →  no historical term",SLATE,10.2)
    arrow([(4.02,4.4),(4.68,4.4)])
    arrow([(4.34,4.4),(4.34,6.65),(4.68,6.65)])
    label(4.34,4.16,"X",SLATE,11,"bold")
    arrow([(10.33,6.65),(11.02,6.65)],TEAL)
    label(10.675,6.39,"Q",TEAL,11,"bold")
    arrow([(13.27,2.68),(13.27,5.72)],BLUE)
    label(13.52,4.43,"Past keys and values",BLUE,11,ha="left")
    label(13.52,4.84,"Frozen V-JEPA 2",SLATE,10.5,ha="left")
    block(.48,6.55,3.54,1.66,PEACH)
    label(.73,6.88,"Per-slot sigmoid gates",CLAY,12,"bold","left")
    label(.73,7.35,r"$g_f, g_q$    action, RGB, touch",TEXT,11.2,ha="left")
    label(.73,7.82,r"$g_h$          action and RGB",TEXT,11.2,ha="left")
    label(11.36,5.12,r"$g_f\,F$",TEAL,14)
    block(4.68,7.98,10.84,1.46,NAVY)
    label(5.00,8.36,r"$Y=C+g_f\,F+\mathbf{1}_{past}\,g_h\,R$","white",15.5,ha="left")
    label(5.00,8.99,r"$H' = H + W_{out}\!\left[Y+\mathrm{FFN}(\mathrm{LN}(Y))\right]$","white",15.5,ha="left")
    label(15.16,8.36,"DiT blocks 2–4   →   velocity","#ACDDD7",11.7,"bold","right")
    label(15.16,8.99,"10 midpoint steps  ·  20 evaluations","#D1E1E8",10.7,ha="right")
    arrow([(13.27,7.54),(13.27,7.98)],BLUE)
    arrow([(10.33,4.4),(10.68,4.4),(10.68,5.5),(15.71,5.5),(15.71,8.70),(15.52,8.70)],TEAL)
    label(.48,8.66,"Hats denote LayerNorm.",SLATE,10.8,ha="left")
    label(.48,9.10,"Memory supplies keys and values.",SLATE,10.8,ha="left")
    label(.48,9.91,"Matched control   /   DPX sends U directly into the residual and reads history with LN(X). Both models use the same trainable projections.",SLATE,11.3,ha="left")
    save(fig, out, "model")


def read_csv(folder, name):
    with (folder/(name+".csv")).open(newline="") as f:
        return list(csv.DictReader(f))


def fmt(x, digits=1):
    return f"{float(x):.{digits}f}" if x not in ("", None) else "N/A"


def fr3_figure(folder, out):
    """Grouped bars. All per-mode values use pooled SSE and their own counts."""
    modes = ("V", "D", "IS", "Full")
    names = ("Vision", "Direct", "Independent static", "Full")
    tasks = ("cap","draw","dispense","gauze")
    rows = { (r["task"],r["mode"]):r for r in read_csv(folder,"fr3_summary") if r["seed"]=="all" }
    if len(rows)!=16 or any(int(r["seeds"])!=3 for r in rows.values()):
        raise ValueError("FR3 plots require the entire three-seed grid")
    fig, axes = plt.subplots(2,1,figsize=(12.1,7.25))
    fig.subplots_adjust(top=.856,left=.08,right=.985,bottom=.112,hspace=.34)
    fig.text(.033,.96,"FR3  /  Prediction from real demonstrations",fontsize=17,weight="bold",color=NAVY,va="top")
    fig.text(.033,.907,"All 16 future expert commands   ·   Three training seeds   ·   Lower error is better",fontsize=11,color=SLATE)
    colors = ("#BBCBD3","#5A8199","#168579", "#AC471F")
    x = np.arange(4)*1.23
    w = .96 / len(modes)
    for ax, metric, unit, decimals, factor in zip(axes, ("joint_rmse_mrad","gripper_rmse"),
        ("Arm RMSE (mrad)","Gripper RMSE (pp of opening)"), (2,2), (1,100)):
        maximum = max(float(r[metric])*factor for r in rows.values())
        for i, (mode, name, color) in enumerate(zip(modes,names,colors)):
            vals = [float(rows[t,mode][metric])*factor for t in tasks]
            off = (i-len(modes)/2 + .5)*w
            bars = ax.bar(x+off, vals, width=w, color=color, hatch="//" if mode=="Full" else "",
                          edgecolor="white", linewidth=.8, zorder=2, label=name)
            for bar, value in zip(bars, vals):
                ax.text(bar.get_x()+bar.get_width()/2,value+.012*maximum,fmt(value,decimals),
                        ha="center",va="bottom",fontsize=9,weight="bold" if mode=="Full" else "normal")
        ax.set_xlim(x[0]-.57,x[-1]+.57)
        ax.set_ylim(0,maximum*1.185)
        ax.set_xticks(x,[s.title() for s in tasks],fontsize=11)
        ax.set_ylabel(unit,fontsize=10.7)
        ax.set_axisbelow(True)
        ax.grid(axis="y",color="#E3EAED",linestyle="--",linewidth=.7)
        for k, spine in ax.spines.items():
            spine.set_visible(k in ("bottom","left"))
            spine.set_linewidth(.9)
            spine.set_color("#456070")
    axes[0].legend(bbox_to_anchor=(1,.997),loc="upper right",ncol=2,fontsize=9.5,
                   facecolor="white",edgecolor=GRAY,framealpha=1)
    fig.text(.033,.029,"Squared errors are pooled before taking the root. Gripper units are percentage points of commanded opening. No robot trial was run.",fontsize=10,color=SLATE)
    save(fig,out,"fr3")


def paired_figure(folder,out):
    rows = [r for r in read_csv(folder,"paired") if (r["queue"],r["metric"],r["subset"],r["seed"])
            == ("T2","success","all","all")]
    if len(rows) != 11 or any(int(r["pairs"])!=45 or not r["ci95_low_pp"] for r in rows):
        raise ValueError("do not plot partial T2 intervals")
    fig,ax = plt.subplots(figsize=(12.3,6.35))
    fig.subplots_adjust(left=.215,right=.716,bottom=.166,top=.815)
    fig.text(.032,.92,"Recog 07   /   Paired task success on new development scenes",fontsize=17,weight="bold",color=NAVY)
    fig.text(.032,.86,"15 scene clusters    ×    3 paired training seeds    ·    95% scene bootstrap intervals    ·    Full − DPX is the primary comparison",fontsize=11,color=SLATE)
    limit = max(abs(float(r[k])) for k in ("ci95_low_pp","ci95_high_pp") for r in rows)
    limit = max(10,10*np.ceil((limit+1)/10))
    ax.set(xlim=(-limit,limit), ylim=(-.52,len(rows)-.45))
    ax.axvline(0,color=SLATE,linewidth=1)
    ax.set_axisbelow(True)
    ax.grid(axis="x",linestyle="--",color=GRAY)
    ax.set_yticks([])
    trans=ax.get_yaxis_transform()
    labels = {"(Full-IS)-(SD-SS)":"Interaction"}
    for i,r in enumerate(rows):
        y=len(rows)-i-1
        prim = r["contrast"]=="Full-DPX"
        color=CLAY if prim else NAVY
        if prim:
            ax.axhspan(y-.49,y+.49,color=PEACH,zorder=-1)
        d,l,h = [float(r[k]) for k in ("delta_pp","ci95_low_pp","ci95_high_pp")]
        ax.plot([l,h],[y,y],lw=2.6,solid_capstyle="round",color=CLAY if prim else TEAL)
        ax.scatter([d],[y],marker="D" if prim else "o",s=54,color=color,zorder=3,edgecolor="white",lw=.7)
        label=labels.get(r["contrast"],r["contrast"].replace("-"," − "))
        ax.text(-.024,y,label,transform=trans,ha="right",va="center",fontsize=11.8,color=color,weight="bold" if prim else "normal")
        ax.text(1.035,y,f"{d:+5.1f}   [{l:+5.1f}, {h:+5.1f}]",transform=trans,va="center",ha="left",
                fontfamily="DejaVu Sans Mono",color=color,fontsize=10.7,weight="bold" if prim else "normal")
    ax.set_xlabel("Difference in official success (percentage points)",fontsize=11)
    for s in ax.spines.values():
        s.set_visible(False)
    fig.text(.032,.038,"Interaction = (Full − IS) − (SD − SS). Other contrasts are descriptive. Training seeds on one scene do not create independent layouts.",color=SLATE,fontsize=10.1)
    save(fig,out,"paired")


def scene_figure(folder, out):
    """No scene selection. Print every primary-pair outcome as a W/T/L comparison."""
    src = [r for r in read_csv(folder, "episodes") if r["queue"]=="T2" and r["mode"] in ("Full","DPX")]
    if len(src)!=90 or {r["success"] for r in src} - {"True","False"}:
        raise ValueError("missing binary primary outcomes")
    verdict = {(r["mode"],int(r["seed"]),int(r["scene"])):r["success"]=="True" for r in src}
    scenes=list(range(9100,9115))
    fig=plt.figure(figsize=(12.3,4.24))
    ax=fig.add_axes([.102,.267,.875,.46],xlim=(0,15),ylim=(0,3))
    fig.text(.032,.91,"Full and DPX   /   All paired outcomes",fontsize=17,weight="bold",color=NAVY)
    fig.text(.032,.818,"Each cell reports the two official outcomes in the order Full / DPX.    1 = success    ·    0 = failure",fontsize=11,color=SLATE)
    tint={(1,0):TEAL,(0,1):CLAY,(1,1):"#DCEAF3",(0,0):"#EEF2F4"}
    for i,s in enumerate(scenes):
        for j in range(3):
            a,b=(int(verdict[m,j,s]) for m in ("Full","DPX"))
            y=2-j
            ax.add_patch(FancyBboxPatch((i+.033,y+.046),.934,.908,boxstyle="round,pad=0,rounding_size=.06",
                                       facecolor=tint[a,b],linewidth=0))
            ax.text(i+.5,y+.51,f"{a} / {b}",ha="center",va="center",fontsize=11.1,
                    weight="bold" if a!=b else "normal",color="white" if a!=b else TEXT)
    ax.set_yticks([2.5,1.5,.5],["Seed 0","Seed 1","Seed 2"],fontsize=11)
    ax.set_xticks(np.arange(15)+.5,scenes,fontsize=10)
    ax.tick_params(length=0, pad=6)
    for s in ax.spines.values():
        s.set_visible(False)
    for i,(key,title) in enumerate(zip(tint,("Full only","DPX only","Both succeed","Both fail"))):
        x=.16+.192*i
        fig.add_artist(plt.Rectangle((x,.083),.018,.048,transform=fig.transFigure,color=tint[key]))
        fig.text(x+.027,.106,title,va="center",fontsize=10.7)
    save(fig,out,"outcomes")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--audit",type=Path, help="verified CSV directory")
    parser.add_argument("--fr3-only",action="store_true")
    args=parser.parse_args()
    diagram(args.out)
    if args.audit:
        fr3_figure(args.audit,args.out)
        if not args.fr3_only:
            paired_figure(args.audit,args.out)
            scene_figure(args.audit,args.out)
