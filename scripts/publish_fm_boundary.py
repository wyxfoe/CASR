"""Build the small result index from sealed local files. No rollout, model or dataset mutation."""
from __future__ import annotations
import argparse
from pathlib import Path
import shutil

import numpy as np

from fm_boundary_audit import U, TASK, checksum, validate, js, table, save_json
from plot_fm_boundary import plt, Line2D, COLORS, INK, SLATE
from report_univtac import local_pose, predicate
from summarize_fm_boundary import read_csv
from univtac_data import SEEDS

RUNS=("fm_native01","fm_single01")


def keyed(root,run):
    return {r["scene"]:r for r in read_csv(root/(run+"_verified")/"decisions.csv")}


def pairs(root):
    a,b=RUNS
    m,n=keyed(root,a),keyed(root,b)
    init={r["scene"]:r for r in read_csv(root/(b+"_verified")/"comparison.csv") if r["reference"]==a}
    for s in SEEDS:
        row=init[s].copy()
        common=min(m[s]["steps"],n[s]["steps"])
        row["matched_commands"]=common
        for t in range(0,common,8):
            with np.load(root/a/f"{s}_{t}.npz") as x,np.load(root/b/f"{s}_{t}.npz") as y:
                np.testing.assert_array_equal(x["eps"],y["eps"])
        for label,r in (("base",m[s]),("single",n[s])):
            raw=Path(r["source"])
            validate(checksum(raw)==r["hash"],"wrong rollout")
            with np.load(raw) as tr:
                err=tr["q"][1:common+1,:7].astype(float)-tr["target"][:common,:7]
                nearest=r["nearest_step"]
                other="orange" if r["goal"]=="green" else "green"
                errpos,cos=local_pose(tr["item"],tr[other][0])
                first=np.flatnonzero(predicate(errpos,cos))
                goalpos,_=local_pose(tr["item"],tr[r["goal"]][0])
                z=goalpos[nearest]*1e3
                row.update({f"{label}_matched_mae_mrad":abs(err).mean()*1e3,
                            f"{label}_other_pad_first":int(first[0]) if first.size else None,
                            f"{label}_nearest_goal_dx_mm":z[0],f"{label}_nearest_goal_dy_mm":z[1],
                            f"{label}_nearest_goal_dz_mm":z[2]})
            fields=("success","steps","stage","goal","strict_second","strict_all","first_block_mae_mrad",
                    "second_rewrite_mrad","second_rewrite_worst_joint","second_cmd_jump_mrad","second_block_mae_mrad",
                    "all_mae_mrad","max_rewrite_mrad","max_rewrite_axis","max_rewrite_t","first_rewrite_gt50_t",
                    "worst_joint_mae_axis","worst_joint_mae_mrad","n_bilateral","first_no_pressure_boundary",
                    "min_goal_mm","nearest_step","end_xy_max_mm","end_abs_z_mm","end_cos")
            row.update({f"{label}_"+k:r[k] for k in fields})
        yield row


def figure(paired,out):
    fig=plt.figure(figsize=(12.4,8.0))
    grid=fig.add_gridspec(2,2,left=.085,right=.966,bottom=.115,top=.835,wspace=.23,hspace=.57)
    fig.text(.054,.945,"UniVTAC    /    Vision FM",fontsize=18,weight="bold")
    fig.text(.054,.902,"Grasp Classify     ·     Scene 8801     ·     Joint 7 relative to reset     ·     Separate vertical scales",fontsize=11,color=SLATE)
    for i,run in enumerate(RUNS):
        ax=fig.add_subplot(grid[0,i])
        with np.load(U/"output"/run/"8801_vision/trajectory.npz") as f:
            base=float(f["q"][0,6])
            plans=(f["predicted"][:3,:,6].astype(float)-base)*1e3
            target=(f["target"][:32,6].astype(float)-base)*1e3
            actual=(f["q"][1:33,6].astype(float)-base)*1e3
        for step in (8,16,24):
            ax.axvline(step,c="#9CAABA",lw=1,ls="--",zorder=0)
        for j,v in enumerate(plans):
            ax.plot(8*j+np.arange(16),v,color=COLORS[j],lw=2.4)
        ax.plot(target,ls=":",color=SLATE,lw=1,marker="o",mfc="none",mec=INK,ms=5)
        ax.plot(actual,ls="-",color=INK,lw=1,marker="x",ms=4)
        ax.set(xlim=(-.55,31.55),xticks=[0,4,8,12,16,20,24,28,31],xlabel="Command index t")
        ax.set_ylabel("Joint 7 (mrad)",weight="bold")
        ax.set_title(("A    Original","B    Finger-lag diagnostic")[i],loc="left",weight="bold",pad=10)
        ax.margins(y=.12)
    legends=[Line2D([],[],lw=2.6,color=c,label=f"Plan {i+1}") for i,c in enumerate(COLORS)]
    legends.extend([Line2D([],[],c=INK,mfc="none",ls=":",marker="o",label="Sent [t]"),
                    Line2D([],[],c=INK,marker="x",lw=1,label="Measured [t+1]")])
    fig.legend(handles=legends,loc="center right",bbox_to_anchor=(.98,.953),frameon=False,ncol=5,
               handlelength=1.7,columnspacing=1.12,borderaxespad=0,fontsize=9.5)
    axis_info=(("second_rewrite_mrad","C    Rewrite at t = 8","Max. joint gap (mrad)",20.),
               ("matched_mae_mrad","D    Tracking over the shared duration","Tracking MAE (mrad)",None))
    for k,(metric,title,label,bound) in enumerate(axis_info):
        ax=fig.add_subplot(grid[1,k])
        x=np.arange(5)
        v=np.array([[r[a+"_"+metric] for r in paired] for a in ("base","single")])
        for i in x:
            ax.plot([i-.08,i+.08],v[:,i],c="#B4BFCD",lw=1.6,zorder=1)
        for x0,vec,c,marker in ((x-.08,v[0],COLORS[0],"o"),(x+.08,v[1],COLORS[1],"s")):
            ax.scatter(x0,vec,s=55,color=c,marker=marker,zorder=2,edgecolor="white",lw=.7)
        if bound:
            ax.axhline(bound,ls="--",c="#3D78C2",lw=1.15)
            ax.text(4.41,bound*1.17,"20",color="#3D78C2",fontsize=9,ha="right")
        ax.set_yscale("log")
        ax.set_xticks(x,[str(r["scene"]) if k==0 else f'{r["scene"]} ({r["matched_commands"]})' for r in paired])
        ax.tick_params(axis="x",labelsize=9)
        ax.set_xlim(-.52,4.52)
        ax.set_ylim(v.min()*.65,v.max()*1.65)
        ax.set_xlabel("Development scene" if k==0 else "Development scene (matched commands)")
        ax.set_ylabel(label,weight="bold")
        ax.set_title(title,loc="left",weight="bold",pad=9)
    fig.text(.085,.034,"In C and D, circles show original runs and squares show the diagnostic. "
             "Same scene IDs can have different reset states.",fontsize=9.4,color=SLATE)
    fig.savefig(out,dpi=300)
    plt.close(fig)


def publish(root,out):
    out.mkdir(exist_ok=False,parents=True)
    pair=list(pairs(root))
    table(out/"vision_pairs.csv",pair)
    figure(pair,out/"comparison.png")
    for folder,files in (("review",("per_episode","fm_channels","cross","gaps")),
                        ("training_reference",("normalization",)),
                        ("observed",("reproduction",)),
                        ("reference_checks",("reference_checks",)),("projection",("conditioning",)),
                        ("late",("recurrence",))):
        for f in files:
            shutil.copyfile(root/folder/(f+".csv"),out/(f+".csv"))
    for name in ("signed_early","finger_sources"):
        table(out/(name+".csv"),[r for r in read_csv(root/"review"/(name+".csv"))
                                 if r.get("task",TASK)==TASK and r["t"]==8])
    for mode in ("jpeg","exact"):
        for name in ("replays","draws","integration","noise"):
            shutil.copyfile(root/(mode+"_metrics")/(name+".csv"),out/(mode+"_"+name+".csv"))
    table(out/"delayed.csv",js(root/"delayed/complete.json")["rows"])
    for k in RUNS:
        shutil.copyfile(root/(k+"_verified")/"decisions.csv",out/(k+".csv"))
        shutil.copyfile(root/(k+"_verified")/"reset.csv",out/(k+"_reset.csv"))
    shutil.copyfile(root/"evidence/evidence.json",out/"evidence.json")
    shutil.copyfile(root/"decision.md",out/"decision.md")
    save_json(out/"index.json",dict(root=str(root),script=checksum(__file__),
        receipts={path:checksum(root/path) for path in ("review/manifest.json","aligned/pages.csv",
            "aligned/first_three_plans.pdf","evidence/evidence.csv","evidence/evidence.json","projection/manifest.json")},
        files={p.name:checksum(p) for p in sorted(out.iterdir()) if p.is_file()}))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    publish(a.root,a.out)
