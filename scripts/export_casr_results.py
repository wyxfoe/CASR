"""Publication figure and lossless validation summaries for the crossed experiment."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from action_diagnostics import save_json
from openvitac_fm import sha
from report_casr_crossed import summarize

ORDER = ("vision","parallel","hybrid","query")
NAMES = ("Vision","Parallel","Hybrid","Query")


def pilot_stats(base):
    """Exercise figure layout on the training subset without using validation data."""
    arms = {}
    for mode in ORDER:
        folder = base / ("fit8_routes" if mode in ("vision","query") else "fit8_factorial")
        rec = json.loads((folder/f"input_{mode}_s0"/"eval_train8.json").read_text())
        if rec["split"] != "train8":
            raise ValueError("unexpected split")
        arms["input_"+mode] = rec
    loc = json.loads((base/"fit8_routes/localization/summary.json").read_text())
    if not loc["pilot"]:
        raise ValueError("unexpected localization")
    return arms,loc["trials"]["query"]


def figure(arms,probe,out,pilot):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    style = {"font.family":"serif","font.serif":["STIXGeneral","DejaVu Serif"],
             "axes.spines.right":False,"axes.spines.top":False,"axes.axisbelow":True,
             "axes.edgecolor":"#333333","axes.linewidth":.85,"font.size":11,
             "axes.titlesize":13,"axes.titlepad":13,"hatch.color":"white",
             "hatch.linewidth":1.2,"pdf.fonttype":42}
    colors = ["#728994","#21776F","#BD4935"]
    ink = "#1e3540"
    rows = [arms["input_"+k]["first"] for k in ORDER]
    acc = np.array([[100*r["native"][k] for r in rows] for k in ("correct","both_layouts")])
    swaps = np.array([[r[k]["rmse_mrad"] for r in rows[1:]] for k in ("native","query","residual")])
    kv = [probe["effects"][k]["rmse_mrad"] for k in ("native","key","value","both")]
    m = max(1.,max(kv),swaps.max())
    with plt.rc_context(style):
        fig, axes = plt.subplots(1,3,figsize=(13,4.65),gridspec_kw={"width_ratios":[1.14,1.20,1.]})
        fig.subplots_adjust(left=.062,bottom=.24,right=.99,top=.81,wspace=.29)
        titles = ["(a)  Handoff direction","(b)  Tactile path substitution","(c)  Query model, reversed layout"]
        for i,(ax,title) in enumerate(zip(axes,titles)):
            ax.set_title(title,loc="left")
            ax.set_ylabel("Accuracy (%)" if i==0 else "Joint RMSE (mrad)")
            ax.grid(axis="y",color="#e3e7e8",ls="--",lw=.8)
            ax.tick_params(axis="x",length=0,pad=7)
            if i==0:
                ax.set_ylim(0,136)
                ax.set_yticks([0,25,50,75,100])
            else:
                ax.set_ylim(0,1.36*m)
                ax.yaxis.set_major_locator(MaxNLocator(5))
        def bars(ax,x,v,w,color,label,hatch="",pct=False):
            ax.bar(x,v,w,color=color,label=label,hatch=hatch,edgecolor="white",linewidth=.7)
            for pos,val in zip(x,v):
                ax.annotate(format(val,".0f" if pct else ".1f"),(pos,val),xytext=(0,3),
                            textcoords="offset points",ha="center",color=ink,fontsize=9)
        for j,title in enumerate(("Single layout","Both layouts")):
            bars(axes[0],np.arange(4)+(j-.5)*.36,acc[j],.36,colors[j],title,"//" if j else "",True)
        axes[0].set_xticks(np.arange(4),NAMES)
        for j,title in enumerate(("Native","Query swap","Direct swap")):
            bars(axes[1],np.arange(3)+(j-1)*.278,swaps[j],.278,colors[j],title,"//" if j else "")
        axes[1].set_xticks(np.arange(3),NAMES[1:])
        for i in (0,1):
            axes[i].legend(loc="upper center",ncol=i+2,frameon=False,fontsize=9.6,
                           columnspacing=.9,handlelength=1.3,handletextpad=.35)
        for j,v in enumerate(kv):
            bars(axes[2],[j],[v],.66,[colors[0],colors[1],colors[2],ink][j],None,"//" if j else "")
        axes[2].set_xticks(np.arange(4),["Native","Keys","Values","Both"])
        title = ("Training-only check   /   8 training geometries, 1 seed" if pilot else
                 "Validation   /   3 held-out geometries, 3 training seeds, 4 Gaussian draws")
        fig.text(.062,.94,title,color=ink,size=13,fontweight="bold")
        fig.text(.062,.088,"All panels use paired training and the input readout. The paired score requires two correct directions for the same mass and noise draw.",size=10.4)
        fig.text(.062,.043,"Errors cover the first 16 commanded targets after lift. Keys and values are exchanged between physically reversed layouts with touch held fixed.",size=10.4)
        for ext in ("pdf","png"):
            with (out/f"handoff.{ext}").open("xb") as f:
                fig.savefig(f,format=ext,dpi=300,facecolor="white")
        plt.close(fig)


def export(base,out):
    s = {}
    for name in ("fm","factorial"):
        s[name] = summarize(base/name,name,name=="factorial")
        save_json(out/(name+".json"),s[name])
    for key in ("features","split_sha256","data_sha256","train","groups","video"):
        def field(n):
            return json.loads((base/n/"cache/complete.json").read_text())[key]
        if field("fm") != field("factorial"):
            raise ValueError(f"unmatched condition {key}")
    folder = base/"factorial/localization"
    loc = json.loads((folder/"summary.json").read_text())
    if loc["pilot"] or loc["split"]!="val" or len(loc["files"])!=9:
        raise ValueError("unexpected localization split")
    for k,v in loc["files"].items():
        run = "input_"+Path(k).stem
        if sha(folder/k)!=v["sha256"] or s["factorial"]["checkpoints"][run]!=v["weights"]:
            raise ValueError("inconsistent localization results")
    save_json(out/"localization.json",loc)
    with (out/"results.csv").open("x",newline="") as f:
        w = csv.writer(f,lineterminator="\n")
        w.writerow(("training","readout","intervention","joint_rmse_mrad","direction_accuracy",
                    "both_layouts","all_four_conditions","excess_mse_mrad2","seed0_rmse",
                    "seed1_rmse","seed2_rmse"))
        for name,report in s.items():
            for arm,rec in report["arms"].items():
                for k,row in rec["first"].items():
                    w.writerow((name,arm,k,row["rmse_mrad"],row["correct"],row["both_layouts"],
                                row["all_four"],row["excess"]["mean"],*row["by_seed_rmse"]))
                init = rec["first"]["native"]
                print(name,arm,"mrad %.3f, correct %.1f%%, both %.1f%%" % (init["rmse_mrad"],
                      100*init["correct"],100*init["both_layouts"]),flush=True)
    return s["factorial"]["arms"],loc["trials"]["query"]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--pilot",action="store_true")
    a = p.parse_args()
    a.out.mkdir(exist_ok=False,parents=True)
    arms,loc = pilot_stats(a.base) if a.pilot else export(a.base,a.out)
    figure(arms,loc,a.out,a.pilot)
    print("Saved",a.out,flush=True)


if __name__ == "__main__":
    main()
