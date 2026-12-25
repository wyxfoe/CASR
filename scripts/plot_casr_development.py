"""Publication figures from normal development episodes. No synthesis or score pooling."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from casr_movie import read, write, require, sha
from analyze_tacmind_control import recog

ROOT=Path("runs/casr_main_experiments")
DIAG=Path("runs/isaac_visual_diagnosis")
MODES=("vision","parallel","query","hybrid","act_tactile","pi05","act","diffusion")
NAMES=("FM-DiT Vision","FM-DiT Parallel","CASR Query","CASR Hybrid","ACT Tactile","π0.5","ACT","Diffusion Policy")
IDENTITY={"cap_horizontal":"#5B0DAD","cap_crosshatch":"#007F83","cap_smooth":"#BB531C"}
INK="#172942"
GREY="#506278"
LIGHT="#D3DAE5"
plt.rcParams.update({"font.family":"sans-serif","font.sans-serif":["DejaVu Sans"],
                     "text.usetex":False,"pdf.fonttype":42,"axes.unicode_minus":False,
                     "text.color":INK,"axes.labelcolor":INK,"xtick.color":GREY,"ytick.color":GREY,
                     "hatch.color":"white","hatch.linewidth":1.3})


def save(fig,folder,name):
    for ext in ("png","pdf"):
        p=folder/f"{name}.{ext}"
        with p.open("xb") as sink:
            fig.savefig(sink,dpi=300,format=ext,facecolor="white",
                        metadata={"CreationDate":None,"ModDate":None} if ext=="pdf" else None)
    plt.close(fig)


def traces(scene):
    fp=ROOT/"tacmind_recog_eight/recog_diagnostics.json"
    ref=read(fp)
    events={e["sample"]["policy"]:e for e in ref["evidence"]
            if e["sample"]["scene_seed"]==scene and e["sample"]["task"]=="recog/07"}
    require(set(events)==set(MODES),"missing policy")
    for m in MODES:
        doc=events[m]
        e=doc["sample"]
        require(e["identical_reset_and_contract"],"unmatched nominal reset")
        d=DIAG/"recog_07"/f"seed_{scene}"/m
        meta=read(d/"metrics.json")
        src=Path(meta["source"])
        trace=read(src/"trace.json")
        require(sha(src/"trace.json")==e["trace"] and sha(d/"trajectory.npz")==meta["trajectory_sha256"]
                and all(sha(src/k)==v for k,v in trace["files"].items()),"changed recording")
        with np.load(d/"trajectory.npz") as z:
            derived,details=recog(z,trace,read(src/"goals.json"))
            require(all(e[k]==v for k,v in derived.items()) and list(map(list,details["contacts"]))==doc["detail"]["contacts"],
                    "changed events")
            zpos=z["objects"][:,:,2].astype(float)
            heights={k:1000*(zpos[:,i]-zpos[0,i]) for i,k in enumerate(trace["object_names"])}
        require(set(heights)==set(IDENTITY),"changed tasks")
        yield m,e,details,heights


def timeline(folder,scene):
    fig,axes=plt.subplots(8,1,figsize=(11.6,9.0),sharex=True,sharey=True)
    fig.subplots_adjust(left=.19,right=.845,bottom=.136,top=.84,hspace=.18)
    fig.text(.037,.951,"Cap motion and fingertip contact",fontsize=18,weight="bold")
    fig.text(.037,.915,f"TacMind Recog 07    /    Scene {scene}    /    Training seed 0    /    One nominal rollout per policy",
             fontsize=11,color=GREY)
    legend=[Line2D([],[],color=c,lw=3) for c in IDENTITY.values()]
    legend += [Line2D([],[],color=INK,lw=6),Line2D([],[],color=INK,marker="D",ms=6,ls=""),
               Line2D([],[],color=INK,ls="--",lw=1.4)]
    fig.legend(legend,["Horizontal (target)","Crosshatched","Smooth","Gel contact","First lift","First release at goal"],
               loc="center left",bbox_to_anchor=(.028,.876),ncol=6,frameon=False,fontsize=9.4,
               handlelength=1.8,columnspacing=1.6)
    records=[]
    for i,(m,e,detail,heights) in enumerate(traces(scene)):
        ax=axes[i]
        times=np.arange(len(heights["cap_horizontal"]))/20
        require(times[-1]==e["seconds"] and max(map(np.max,heights.values()))<155
                and min(map(np.min,heights.values()))>-15,"axis range")
        ax.axvspan(e["seconds"],27.6,color="#EFF3F8",zorder=-2)
        ax.axvline(e["seconds"],lw=.8,color="#A4B2C3",zorder=-1)
        ax.axhline(0,color="#9BAAC0",lw=.8)
        for name,c in IDENTITY.items():
            y=heights[name]
            ax.plot(times,y,color=c,lw=1.65,zorder=4 if name=="cap_horizontal" else 3)
        for a,b,k in detail["contacts"]:
            ax.plot([a/100,b/100],[-33,-33],color=IDENTITY[k],lw=5,solid_capstyle="butt",clip_on=True)
        if e["first_selection_s"] is not None:
            t=e["first_selection_s"]
            ax.plot(t,heights[e["selected"]][round(20*t)],marker="D",ms=6,markerfacecolor=INK,
                    markeredgecolor="white",mew=.65,zorder=10)
        if e["first_correct_release_s"] is not None:
            ax.axvline(e["first_correct_release_s"],lw=1.2,color=INK,ls="--")
        ax.set_xlim(0,27.6)
        ax.set_ylim(-55,158)
        ax.set_yticks([0,100])
        ax.set_xticks([0,3,6,9,12,15,18,21,24,27])
        ax.tick_params(axis="both",direction="out",length=2.5,width=.6,labelsize=8.5)
        for sp in ax.spines.values():
            sp.set_visible(True)
            sp.set_color("#C0CDDB")
            sp.set_linewidth(.7)
        ax.grid(False)
        ax.text(-.056,.64,NAMES[i],transform=ax.transAxes,ha="right",va="center",size=10.2,
                weight="bold" if m=="query" else "normal")
        val=e["first_selection_s"]
        label=f"Lift at {val:.2f} s" if val is not None else "No lift"
        ax.text(-.056,.24,label,transform=ax.transAxes,ha="right",va="center",size=8.8,color=GREY)
        ax.text(1.018,.64,"Success" if e["success"] else "Timeout",size=10.4,weight="bold",va="center",
                transform=ax.transAxes,color="#006954" if e["success"] else GREY)
        ax.text(1.018,.24,f"{times[-1]:.2f} s",size=9,va="center",transform=ax.transAxes,color=GREY)
        records.append(dict(policy=m,source=e["trace"],seconds=e["seconds"],success=e["success"],
                            first_lift_s=val,lifted=e["selected"],first_release_at_goal_s=e["first_correct_release_s"],
                            contacts_at_100hz=detail["contacts"],heights_mm_at_20hz=heights))
    axes[-1].set_xlabel("Simulation time (s)",fontsize=11.4,weight="bold")
    fig.text(.037,.045,"Lines show change in cap height (mm). Contact bars show sustained gel load. Shading starts at termination.",
             size=9.7,color=GREY)
    fig.text(.037,.022,"Measured simulator states only. No RGB recording for this scene. Contact before a lift does not establish causation.",
             size=9.7,color=GREY)
    name=f"recog07_scene{scene}"
    save(fig,folder,name)
    write(folder/(name+".json"),dict(scene=scene,records=records))
    print("Validated",scene,len(records),"raw recordings")


def nominal(folder,source):
    with source.open() as f:
        data=list(csv.DictReader(f))
    tasks=("weight_classification","hardness_classification","precision/04","dynamic/00","recog/03","recog/07","grasp_classify")
    labels=("Weight","Hardness","Precision 04","Dynamic 00","Recog 03","Recog 07","Grasp classify")
    items={(r["task"],r["policy"]):r for r in data}
    require(len(items)==len(data) and set(x[0] for x in items)==set(tasks),"incomplete scorecard")
    fig,ax=plt.subplots(figsize=(11.6,6))
    fig.subplots_adjust(left=.183,right=.984,top=.75,bottom=.18)
    ax.set_xlim(-.5,len(tasks)-.5)
    ax.set_ylim(7.5,-.5)
    ax.axis("off")
    fig.text(.035,.929,"Full-task successes in nominal development scenes",fontsize=17,weight="bold")
    fig.text(.035,.875,"Successes / attempted rollouts    ·    Training seed 0    ·    Original environment criteria",
             color=GREY,fontsize=11)
    for name,left,right in (("OpenViTac",0,1),("TacMind-Bench",2,5),("UniVTAC",6,6)):
        ax.text(.5*(left+right),-1.56,name,ha="center",va="center",weight="bold",fontsize=11)
        ax.plot([left-.44,right+.44],[-1.29]*2,color=LIGHT,clip_on=False,lw=1.3)
    for j,name in enumerate(labels):
        ax.text(j,-.91,name,ha="center",va="center",fontsize=10.5)
    for i,(mode,label) in enumerate(zip(MODES,NAMES)):
        ax.text(-.61,i,label,ha="right",va="center",weight="bold" if mode=="query" else "normal",
                fontsize=11.6,color="#5B0DAD" if mode=="query" else INK)
        for j,task in enumerate(tasks):
            obs=items.get((task,mode))
            if obs:
                k,n=int(obs["successes"]),int(obs["n"])
                require(0<=k<=n and float(obs["rate"])==k/n and obs["train_seed"]=="0","bad score")
                rate=k/n
                text=f"{k}/{n}"
                color=plt.get_cmap("Blues")(.065+.84*rate)
            else:
                rate=0
                text="—"
                color="#F6F6F6"
            ax.add_patch(plt.Rectangle((j-.49,i-.476),.98,.952,fc=color,ec="white",lw=1))
            ax.text(j,i,text,fontsize=12.6,color="white" if rate>=.6 else INK,ha="center",va="center",
                    weight="bold" if mode=="query" else "normal")
    fig.text(.035,.102,"Darker blue indicates a higher observed success fraction. A dash indicates that the policy was not evaluated.",
             fontsize=10,color=GREY)
    fig.text(.035,.062,"OpenViTac repeats two configurations. UniVTAC begins after a scripted grasp. Counts must be read within each task.",
             fontsize=10,color=GREY)
    save(fig,folder,"nominal_success")


def robustness(folder,source):
    g=read(source)
    require(g["presets"]==12 and not g["missing"],"full catalog required")
    groups={(x["name"],x["mode"]):x for x in g["groups"]}
    seq=("nominal","lighting","camera","scale")
    counts=[5,20,30,10]
    fig,ax=plt.subplots(figsize=(10.8,5.6))
    fig.subplots_adjust(bottom=.23,left=.092,right=.978,top=.746)
    fig.text(.032,.914,"Recog 07 under official environment presets",fontsize=17,weight="bold")
    colors=["#D3D3D3","#8798A6","#9B2745","#455870"]
    for i,m in enumerate(MODES[:4]):
        scores=[groups[k,m] for k in seq]
        require([r["n"] for r in scores]==counts and all(r["scenes"]==5 for r in scores),"wrong grouping")
        y=[r["rate"]*100 for r in scores]
        bars=ax.bar(np.arange(4)+(i-1.5)*.195,y,width=.195,edgecolor="white",lw=.75,fc=colors[i],
                    hatch="//" if m=="query" else "",label=NAMES[i])
        for bar,r in zip(bars,scores):
            ax.text(bar.get_x()+bar.get_width()/2,r["rate"]*100+2.7,
                    f'{r["successes"]}/{r["n"]}',ha="center",va="bottom",size=9.6,
                    color=colors[i] if i==2 else INK,weight="bold" if i==2 else "normal")
    ax.set_xticks(range(4),["Nominal","Lighting (4)","Camera (6)","Scale (2)"])
    ax.set_ylabel("Full-task success (%)",size=11)
    ax.set_ylim(0,105)
    ax.set_xlim(-.5,3.5)
    ax.tick_params(direction="out",length=3.5,width=.7)
    for sp in ax.spines.values():
        sp.set_color("#7A7A7A")
        sp.set_linewidth(.8)
    ax.yaxis.grid(True,color="#E4E9ED",ls="--",lw=.7)
    ax.set_axisbelow(True)
    fig.legend(*ax.get_legend_handles_labels(),loc="center left",bbox_to_anchor=(.025,.82),
               frameon=True,facecolor="white",edgecolor=LIGHT,ncol=4,borderpad=.6)
    fig.text(.035,.102,"Each official preset reuses the same five scene seeds and the nominal checkpoints.",
             fontsize=10,color=GREY)
    fig.text(.035,.06,"Parentheses give the number of presets. Repeated scenes are paired observations, so counts are dependent.",
             fontsize=10,color=GREY)
    save(fig,folder,"recog07_generalization")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--figures",nargs="+",choices=["contact","nominal","generalization"],required=True)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    if "contact" in a.figures:
        timeline(a.out,9004)
    if "nominal" in a.figures:
        nominal(a.out,ROOT/"reports/main_results.csv")
    if "generalization" in a.figures:
        robustness(a.out,ROOT/"tacmind_generalization/results.json")


if __name__=="__main__":
    main()
