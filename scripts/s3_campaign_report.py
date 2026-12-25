"""Match the independent audit with the three delegated exports and plot physical directions.

The left pair of axes are signed joint commands, in physical pad coordinates. The right
pair are object displacements with a positive sign toward the correct pad, not J7 labels.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import shutil

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.font_manager import FontProperties
import numpy as np

from campaign_shared import SCENES
from campaign_shared_ledger import records
from campaign_shared_plan import read,sha,write
from s3_campaign_contract import LABELS, MODES, require
from s3_campaign_ledger import classify
from s3_campaign_score import table
from s3_eval_plot import NAME, STYLE

INK, DIM = "#142C45", "#4B6175"
REG = FontProperties(fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
BOLD = FontProperties(fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc")


def keyed(path, fields, expected):
    data=records(path)
    pairs={tuple(x[k] for k in fields.split()): x for x in data}
    require(len(data)==len(pairs)==expected, "missing or duplicate key in "+path.name)
    return pairs


def check_scores(master, analysis):
    b = keyed(analysis/"episodes.csv","mode scene",15)
    for k,u in keyed(master/"scores.csv","mode scene",15).items():
        v=b[k]
        for field in ("steps","success","first_pad","first_correct","first_goal","first_other",
                      "strict_second","strict_all","joint","max_rewrite_t","max_jump_t",
                      "max_step_mae_t","trace_sha256","weights_sha256","result_sha256"):
            require(u[field]==v[field],f"episode disagreement {k} {field}")
        for field in ("rewrite8","jump8","block2_mae","first16_mae","all_mae","axis8","axis16",
                      "delta2","max_rewrite","max_jump","max_step_mae"):
            require(abs(float(u[field])-float(v[field])) < 1e-6,f"metric disagreement {k} {field}")
    primary = keyed(master/"primary.csv","mode",3)
    for mode, row in keyed(analysis/"summary.csv","mode",3).items():
        for f,g in (("balanced_first","balanced_first_correct"),("balanced_success","balanced_success"),
                    ("rtt_p50_ms","worker_ms_p50"),("rtt_p95_ms","worker_ms_p95"),
                    ("compute_p50_ms","compute_ms_p50"),("compute_p95_ms","compute_ms_p95")):
            require(abs(float(row[f])-float(primary[mode][g])) < 1e-6, "bad summary "+f)
        for field in ("success","rough_success","plain_success","first_correct","joint",
                      "strict_second","strict_all","orange","green"):
            require(primary[mode][field] == row[field], "count disagreement "+field)
    return b


def check_probes(master, probes):
    first=keyed(probes/"initial_actions.csv","mode scene",15)
    samples=keyed(probes/"noise_draws.csv","mode scene draw",480)
    for k,r in keyed(master/"directions.csv","mode scene draw",480).items():
        p=samples[k]
        if k[-1]=="0":
            require(first[k[:2]]==p,"draw 0 must be reused")
        for label,column in (("j8","dj7_mrad_8"),("j16","dj7_mrad_16")):
            require(abs(float(r[label])-float(p[column]))<1e-6, "different J7 definitions")
        for label,column in (("side","direction_8"),("tail","direction_16"),("correct","target_match_8"),
                             ("eps_sha256","eps_sha256")):
            require(r[label]==p[column],f"different probe field {column}")
    summaries = keyed(probes/"noise_summary.csv","mode scene",15)
    for k,r in summaries.items():
        draw = [samples[(*k,str(i))] for i in range(32)]
        for label in ("orange","green","undetermined"):
            require(int(r[label+"_count"])==sum(x["direction_8"]==label for x in draw),
                    "direction counts")
        q=np.percentile([float(x["dj7_mrad_8"]) for x in draw],[25,50,75])
        np.testing.assert_allclose(q,[float(r[f+"_mrad"]) for f in ("q1","median","q3")],atol=1e-9,rtol=0)
    return first


def pair_rows(episodes, actions):
    result=[]
    for s in map(str,SCENES):
        for m in MODES:
            a, r=actions[(m,s)],episodes[(m,s)]
            require(r["mode"]==m and r["goal"]==a["goal"] and r["weights_sha256"]==a["weights_sha256"],
                    "lineage mismatch")
            offline, online = float(a["dj7_mrad_8"]),float(r["online_plan_j7_8_mrad"])
            if m=="vision":
                require(abs(offline-online)<1e-5,"reference should be identical")
            result.append(dict(mode=m,scene=s,choice=r["choice"],goal=r["goal"],offline_j7_mrad=offline,
                               online_j7_mrad=online,offline=classify(offline),online=classify(online),
                               axis8=float(r["axis8"]),axis16=float(r["axis16"]),delta2=float(r["delta2"]),
                               first_pad=r["first_pad"],first_pad_state=r["first_pad_state"],
                               official=int(r["success"]),strict=int(r["strict_all"]),
                               joint=int(r["joint"]),steps=r["steps"]))
    return result


def figure(rows,out):
    fig=plt.figure(figsize=(14.6,8.4),facecolor="white")
    def label(x,y,s,size=11,c=INK,b=False,ha="left"):
        fig.text(x,y,s,fontproperties=BOLD if b else REG,fontsize=size,ha=ha,va="center",color=c)
    label(.026,.957,"从第一块指令到物体实测位移",20,b=True)
    label(.973,.954,"UniVTAC   /   S3   /   seed 0",11,DIM,ha="right")
    label(.026,.910,"左侧两图为 J7 指令相对初态的变化。右侧两图为物体从初态起沿目标轴的位移。两组图的正号含义不同。",11,DIM)
    settings=[("offline_j7_mrad","共用初态 · 预测第 8 步","负向橙垫，正向绿垫  /  mrad",40),
              ("online_j7_mrad","各自复位 · 预测第 8 步","负向橙垫，正向绿垫  /  mrad",40),
              ("axis8","实际执行 · 状态 8","正值朝正确侧  /  mm",24),
              ("axis16","实际执行 · 状态 16","正值朝正确侧  /  mm",78)]
    bottom,h=.105,.69
    for j in range(5):
        s=SCENES[j]
        cy=bottom+h*(1-(j+.5)/5)
        label(.025,cy+.014,str(s),12,INK,True)
        label(.025,cy-.018,"橙垫" if LABELS[s]=="rough" else "绿垫",10,
              "#B65312" if LABELS[s]=="rough" else "#00795D",True)
        for i,m in enumerate(MODES):
            label(.076,cy+(1-i)*h/15,NAME[m],10,STYLE[m][0],True)
    for i,(field,head,unit,lim) in enumerate(settings):
        left=.145 + .211*i
        label(left+.097,.861,head,12.2,INK,True,"center")
        label(left+.097,.825,unit,9.6,DIM,False,"center")
        ax=fig.add_axes([left,bottom,.195,h])
        lim=max(lim,max(abs(float(x[field])) for x in rows)*1.48)
        ax.set(xlim=(-lim,lim),ylim=(14.5,-.5),yticks=[])
        for g in (0,2,4):
            ax.axhspan(3*g-.5,3*g+2.5,facecolor="#F3F7FA",zorder=-3)
        if i<2:
            ax.axvspan(-1,1,facecolor="#DCE3EC",zorder=-1)
        ax.axvline(0,c="#A4B3C0",lw=.8)
        ticks=(20,20,10,40)[i]
        ax.set_xticks([-ticks,0,ticks])
        ax.tick_params(axis="x",labelsize=8,length=2,colors=DIM)
        for side,spine in ax.spines.items():
            spine.set_visible(side=="bottom")
            spine.set_color("#AAC0D4")
        for j,r in enumerate(rows):
            v=float(r[field])
            color,_,symbol=STYLE[r["mode"]]
            ax.plot([0,v],[j,j],color=color,lw=1.4)
            ax.plot(v,j,marker=symbol,mfc=color,mec="white",mew=.6,ms=6.8)
            dx,align=(6,"left") if v>=0 else (-6,"right")
            ax.annotate(f"{v:+.2f}",(v,j),xytext=(dx,0),textcoords="offset points",
                        ha=align,va="center",color=color,fontsize=8.4)
    label(.026,.033,"灰带为 ±1 mrad 的未定区间，仅限指令。固定初态用历史 Vision 的原始噪声。各自复位来自独立闭环。状态 16 含第二次规划的实际执行。",10,DIM)
    fig.savefig(out,dpi=220,facecolor="white")
    plt.close(fig)


def build(master,training,analysis,probes,out):
    scores=check_scores(master,analysis)
    first=check_probes(master,probes)
    reference=keyed(training/"training.csv","mode",3)
    for (mode,s),r in scores.items():
        require(reference[(mode,)]["weights_sha256"]==r["weights_sha256"], "wrong weights "+s)
    data=pair_rows(scores,first)
    out.mkdir(parents=True,exist_ok=False)
    for source in (master/"ledger.csv",master/"processes.csv",training/"training.csv",
                   analysis/"episodes.csv",analysis/"summary.csv",analysis/"classes.csv",
                   analysis/"reset.csv",analysis/"projection.png",probes/"initial_actions.csv",
                   probes/"noise_summary.csv",probes/"noise_draws.csv",probes/"noise_comparisons.csv",
                   probes/"noise_classes.csv",probes/"demo_summary.csv",probes/"vision_replay.csv"):
        shutil.copyfile(source,out/source.name)
    table(out/"paired_directions.csv",data)
    figure(data,out/"paired_directions.png")
    checks=read(master/"checks.json")
    checks["master_files"]=checks.pop("files")
    checks["files"]={p.name:sha(p) for p in sorted(out.iterdir())}
    checks["cross_checked"]=dict(episodes=15,model_summaries=3,offline_keys=480,
                                 draw_zero_rows=15,noise_quantile_rows=15)
    write(out/"checks.json",checks)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for flag in ("master","training","analysis","probes","out"):
        p.add_argument("--"+flag,required=True,type=Path)
    build(**vars(p.parse_args()))
