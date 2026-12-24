"""Join only verifiable native development runs. Diagnostic repeats never enter the primary score."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import subprocess

import numpy as np

from report_openvitac_native import online
from report_tacmind_trials import task_report
from tacmind_rollout import MODES, SEEDS, checksum, read, require

TM=Path("runs/bench_dev_20261221")
OV=Path("runs/openvitac_20261215/native01")
UV=Path("runs/univtac_20261223")
ROOT=Path("runs/casr_main_experiments")
D=Path("runs/isaac_visual_diagnosis")
P=Path("docs/results/tacmind_pilot")
ARMS=(*MODES,"act_tactile","pi05","act","diffusion")
SUITES=("d05","act_development","pi05_development","recog_fm","recog_act","recog_pi",
        "recog_rgb_act","recog_rgb_diffusion")


def dump(path,obj):
    with path.open("x") as f:
        json.dump(obj,f,indent=2,allow_nan=False,ensure_ascii=False)
        f.write("\n")


def table(path,rows):
    require(rows,"empty output")
    fields=list(dict.fromkeys(k for x in rows for k in x))
    with path.open("x",newline="") as f:
        w=csv.DictWriter(f,fieldnames=fields,lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def readcsv(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def distribution(values):
    v=np.asarray(values,float)
    require(v.ndim==1 and len(v)>0 and np.isfinite(v).all() and v.min()>0,"invalid timing samples")
    return [float(x) for x in np.percentile(v,[50,95,100])]


def efficiency(task,mode,m,device,elapsed,ms,hz,prefix,native_steps):
    p50,p95,tail=distribution(ms)
    require(elapsed>0,"no time")
    return dict(task=task,policy=mode,device=device,recorded_parameters=m["params"],
                param_scope="policy before frozen input encoders" if mode in MODES else "training manifest",
                train_batch=m["batch"],train_steps=m["steps"],replans=len(ms),
                nominal_control_hz=hz,execute_steps=prefix,scheduled_replan_hz=hz/prefix,
                replan_window_ms=1000*prefix/hz,roundtrip_p50_ms=p50,roundtrip_p95_ms=p95,
                roundtrip_max_ms=tail,roundtrips_over_window=sum(float(x)>1000*prefix/hz for x in ms),
                elapsed_s=elapsed,wall_replans_hz=len(ms)/elapsed,wall_control_hz=native_steps/elapsed,
                checkpoint=m["checkpoint"])


def clip_report(path,e):
    # A clipped-row recording cannot provide unclipped samples or object states.
    if not e["clipping"]["clipped_steps"]:
        return dict(gripper_clip_count=0)
    with np.load(path/f'seed{e["seed"]:05d}_clipped_actions.npz') as z:
        g=z["raw_targets"][:,7]
        mask=np.flatnonzero(abs(g)>1)
        require(len(mask)==e["clipping"]["gripper_steps"],"incorrect clipping definition")
        if not len(mask):
            return dict(gripper_clip_count=0)
        first=int(mask[0])
        peak=int(np.argmax(abs(g)))
        severe=np.flatnonzero(abs(g)>1.1)
        def event(i):
            step=int(z["steps"][i])
            return dict(step=step,start_s=(step-1)/20,raw=float(g[i]),pred=z["raw_targets"][i].tolist(),
                        applied=z["applied_targets"][i].tolist())
        return dict(gripper_clip_count=len(mask),first_clip_s=event(first)["start_s"],
                    first_over_1_1_s=event(int(severe[0]))["start_s"] if len(severe) else None,
                    peak_gripper_s=event(peak)["start_s"],peak_gripper_raw=float(g[peak]),
                    clipped_events=dict(first=event(first),peak=event(peak),file=str(path/f'seed{e["seed"]:05d}_clipped_actions.npz')))


def sensor_evidence(task,mode,seed):
    path=D/task.replace("/","_")/f"seed_{seed}"/mode
    return str(path/"overview.mp4") if (path/"overview.mp4").is_file() else None


def timelog(base):
    # Logs live beside the experiment. Hash non-secret control receipts without embedding hostnames.
    files=sorted(base.glob("transport_*.json"))
    publ={}
    for path in files:
        rec=read(path)
        require(rec["wait_ms"]==1000 and rec["task"]=="hardness_classification","unknown IPC protocol")
        for name,h in rec["published"].items():
            require(name not in publ and checksum(base/name)==h,"bad supervisor receipt")
            publ[name]=str(path)
    return publ


class Results:
    def __init__(self,artifact):
        self.models={}
        self.artifact=artifact
        for m in read(artifact)["models"]:
            if m["seed"]==0:
                key=m["task"],m["mode"]
                require(key not in self.models,"ambiguous weight")
                self.models[key]=m
        self.raw=[]
        self.times=[]
        self.clips=[]
        self.sources=[]
        self.diag={}
        self.repeats=[]
        for cohort in ("tacmind_insertion","tacmind_recog_eight"):
            path=ROOT/cohort/("insertion_diagnostics.json" if "insertion" in cohort else "recog_diagnostics.json")
            for e in read(path)["evidence"]:
                s=e["sample"]
                t,m,i=s["task"],s["policy"],s["scene_seed"]
                key=t,m,i
                require(key not in self.diag,"duplicate episode diagnostic")
                self.diag[key]=s
                folder=D/t.replace("/","_")/f"seed_{i}"/m
                meta=read(folder/"metrics.json")
                require(checksum(folder/"trajectory.npz")==meta["trajectory_sha256"] and
                        checksum(Path(meta["source"])/"trace.json")==s["trace"]==meta["trace_sha256"],"changed trace")
                if t.startswith("recog/") or (m=="pi05" and not t.startswith("recog/")):
                    continue
                self.repeats.append(dict(**s,record_type="expert" if m=="expert" else "diagnostic_repeat"))

    def plan(self,t,m,hashcode,source,report,device,elapsed,times,hz,prefix,steps):
        model=self.models[t,m]
        require(hashcode==model["checkpoint"],"deployed weight differs from trained model")
        self.times.append(efficiency(t,m,model,device,elapsed,times,hz,prefix,steps))
        self.sources.append(dict(task=t,policy=m,checkpoint_info=model,source_dir=str(source),
                                 receipt=str(report),receipt_sha256=checksum(report)))

    def tacmind(self):
        for label in SUITES:
            report=P/(label+".json")
            for t,r in read(report)["tasks"].items():
                modes=tuple(r["trials"])
                reference={"act_tactile":"act01","pi05":"pi01dev","act":"rgb01","diffusion":"rgb01"}.get(modes[0])
                fresh=task_report(TM,r["source"],t,modes=modes,reference=reference)
                require(fresh==r,"stale episode summary")
                for m,model in fresh["trials"].items():
                    folder=TM/"l20"/r["source"]/t/m
                    cross=m in ("act","diffusion","pi05")
                    worker="L20 + H200 via SSH" if cross else "L20"
                    self.plan(t,m,model["checkpoint_sha256"],folder,folder/"results.json",worker,
                              model["totals"]["elapsed_seconds"],read(folder/"worker_ms.json"),
                              20,4,model["totals"]["steps"])
                    for e in model["episodes"]:
                        s=e["seed"]
                        a=self.diag.get((t,m,s))
                        # Historical d05/act records and new diagnostic runs are separate samples.
                        traced=a is not None and a["run"]==r["source"]
                        if t.startswith("recog/") or m=="pi05":
                            require(traced and a["steps"]==e["steps"] and a["success"]==e["success"],"stale diagnostic")
                        c=clip_report(folder,e)
                        if "clipped_events" in c:
                            self.clips.append(dict(task=t,policy=m,scene_seed=s,**c.pop("clipped_events")))
                        item=dict(benchmark="TacMind",task=t,policy=m,train_seed=0,scene_seed=s,
                                  success=e["success"],termination=e["reason"],steps=e["steps"],sim_s=e["simulation_seconds"],
                                  failure_stage=a["failure_stage"] if traced else "unresolved_legacy",
                                  evidence="trajectory" if traced else "official outcome and clipped commands only",
                                  source=str(folder/"results.json"),video=sensor_evidence(t,m,s) if traced else None,
                                  separate_repeat=a["video"] if a is not None and not traced else None,**c)
                        if traced:
                            item.update({k:a.get(k) for k in ("first_divergence_s","min_goal_mm","held_to_end",
                                   "mesh_near_s","physical_pair_contact","effective_gel_contact","first_contact_s",
                                   "first_loss_all_s","early_slip_proxy","slip_proxy_s","target_gel_contact",
                                   "contact_events","distinct_caps_touched","contact_to_selection_s","grasp","correct_choice",
                                   "wrong_choice","stable_correct_placement","identical_reset_and_contract")})
                        self.raw.append(item)

    def openvitac(self):
        for sub,code in (("weight","o01"),("hardness","o02")):
            task=sub+"_classification"
            path=ROOT/("openvitac_"+sub)/"seven"/"physical_results.csv"
            lookup={(r["policy"],int(r["seed"])):r for r in readcsv(path)}
            require(len(lookup)==28,"expected 28 nominal trials")
            for group,kind in (("stage01","fm"),("ovpi01","pi"),("rgbnative01","rgb")):
                report=P/f"{code}_{kind}_online.json"
                r=online(OV,task,group,"control01",kind=="pi")
                require(r==read(report),"unverified control report")
                folder=OV/"control01"/task/group
                transport=timelog(folder)
                for mode,rows in r["episodes"].items():
                    wall=total=0
                    times=[]
                    for row in rows:
                        seed=row["seed"]
                        k=lookup[mode,seed]
                        key=f"{seed}_{mode}"
                        src=folder/(key+".json")
                        raw=folder/"physical"/key
                        proof=read(raw.with_suffix(".json"))
                        require(k["success"]==str(row["success"]) and k["score_reproduced"]=="True"
                                and int(k["issue_ticks"])==row["measured_difference_ticks"]==0 and
                                k["result"]==checksum(src) and k["checkpoint"]==row["weights"] and
                                checksum(raw.with_suffix(".npz"))==proof["trace_sha256"] and
                                checksum(raw.with_suffix(".zip"))==proof["frames_sha256"]
                                and checksum(raw.with_suffix(".json"))==row["physical_sha256"],"physical status mismatch")
                        with np.load(folder/(key+".npz")) as a:
                            times.extend(a["ms"].tolist())
                            start=int(mode=="diffusion")
                            gr=a["blocks"][:,start:start+8,7].reshape(-1)[:row["controls"]]
                            bad=np.flatnonzero((gr<0)|(gr>.039/.04))
                            peak=int(np.argmax(abs(gr-np.clip(gr,0.,.039/.04)))) if len(bad) else None
                            require(len(bad)==int(k["clipped_finger_commands"]),"gripper outliers")
                        wall+=row["elapsed_seconds"]
                        total+=row["controls"]
                        ipc=None
                        if sub=="hardness":
                            if kind=="fm":
                                ipc=1000 if seed in (7801,7807) or (seed==7804 and mode=="vision") else 20
                            else:
                                require(src.name in transport,"missing Hardness IPC receipt")
                                ipc=1000
                        video=ROOT/"videos"/("openvitac_"+sub)/f"seed_{seed}"/(key+".mp4")
                        require(video.is_file(),"missing full trial video")
                        item=dict(benchmark="OpenViTac",task=task,policy=mode,train_seed=0,scene_seed=seed,
                                  success=row["success"],termination="success" if row["success"] else
                                  "timeout" if row["truncated"] else "tick_limit",steps=row["controls"],
                                  sim_s=float(k["simulation_s"]),failure_stage=k["failure_stage"],evidence="trajectory",
                                  source=str(src),video=str(video),gripper_clip_count=len(bad),
                                  first_clip_s=float(bad[0]/60) if len(bad) else None,
                                  peak_gripper_s=peak/60 if peak is not None else None,
                                  peak_gripper_raw=float(gr[peak]) if peak is not None else None,
                                  ipc_wait_ms=ipc,transport_receipt=transport.get(src.name))
                        item.update({z:k[z] for z in ("grasp","lift","retention","correct_classification","correct_placement",
                                    "loss_of_both_pads_s","first_grasp_s","drop_proxy","first_correct_placement_s","retract_shortfall_mm")})
                        self.raw.append(item)
                    self.plan(task,mode,rows[0]["weights"],folder,folder/"complete.json",
                              "RTX 5090 + H200 via SSH" if kind!="fm" else "RTX 5090",wall,times,60,8,total)

    def univtac(self,filename):
        packet=read(filename)
        folder=UV/"output"/packet["run"]
        proof=read(folder/"complete.json")
        plan=read(folder/"plan.json")
        require(packet["plan"]==proof["plan"]==checksum(folder/"plan.json"),"different UniVTAC cohort")
        require(all(seed in plan["seeds"] for seed in range(8800,8805)) and len(plan["seeds"])==5,
                "unexpected scenes")
        for mode,weight in plan["weights"].items():
            wall=total=0
            times=[]
            for seed in plan["seeds"]:
                key=f"{seed}_{mode}"
                f=folder/key
                r=read(f/"result.json")
                info=packet["episodes"][key]
                require(proof["results"][key]==r and r["checkpoint"]==weight and r["success"]==info["success"]
                        and all(checksum(f/k)==v for k,v in r["files"].items()),"unverified episode")
                with np.load(f/"trajectory.npz") as a:
                    times.extend(a["worker_ms"].tolist())
                wall+=r["elapsed_s"]
                total+=r["steps"]
                self.raw.append(dict(benchmark="UniVTAC",task=plan["task"],policy=mode,train_seed=0,
                    scene_seed=seed,success=r["success"],termination=r["reason"],steps=r["steps"],
                    sim_s=r["steps"]/60,failure_stage=info["stage"],evidence="trajectory",
                    source=str(f/"result.json"),video=info["video"],initial_class=r["choice"],
                    min_goal_mm=info["min_goal_mm"],gripper_outside_observed_range=info["finger_outside"]))
            self.plan(plan["task"],mode,weight,folder,folder/"complete.json","L20 + H200 via SSH",wall,times,60,8,total)

    def publish(self,out):
        totals=defaultdict(list)
        for row in self.raw:
            totals[row["benchmark"],row["task"],row["policy"]].append(row)
        results=[]
        for (bench,task,mode),rr in totals.items():
            seeds=[x["scene_seed"] for x in rr]
            if bench=="OpenViTac":
                expected=[7800,7804,7801,7807]
            elif bench=="UniVTAC":
                expected=list(range(8800,8805))
            else:
                expected=list(SEEDS)
            require(seeds==expected,"missing or duplicate trials")
            k=sum(r["success"] for r in rr)
            m=self.models[task,mode]
            results.append(dict(benchmark=bench,task=task,policy=mode,train_seed=0,successes=k,n=len(rr),
                                rate=k/len(rr),success_scenes=" ".join(str(x["scene_seed"]) for x in rr if x["success"]),
                                checkpoint_sha256=m["checkpoint"],scope="nominal development"))
        require(len(self.times)==len(results)==len(self.sources) and len(self.raw)==196+
                5*sum(x["benchmark"]=="UniVTAC" for x in results),"missing policy")
        summary=dict(nominal=results,diagnostic_count=len(self.repeats),
                     scored_episodes=len(self.raw),by_task=dict(Counter(x["task"] for x in self.raw)),
                     note="Gripper thresholds and units differ across benchmarks. Null is unavailable, not false. "
                     "The D05 and initial ACT Tactile insertion archives contain clipped actions only. "
                     "A separate repeat video is not evidence of a historical pose. "
                     "Wall rates include simulator time. Roundtrip is observed replan time including model transport.")
        out.mkdir(parents=True,exist_ok=True)
        for key,rows in (("main_results",results),("failure_analysis",self.raw),("deployment_efficiency",self.times),
                         ("diagnostic_repeats",self.repeats)):
            table(out/(key+".csv"),rows)
        dump(out/"main_results.json",summary)
        dump(out/"failure_analysis.json",dict(episodes=self.raw,repeats=self.repeats,clipping=self.clips))
        dump(out/"deployment_efficiency.json",self.times)
        dump(out/"provenance.json",dict(compiler_sha256=checksum(__file__),artifact_audit=str(self.artifact),
             inventory_sha256=checksum(self.artifact),revision=subprocess.check_output(["git","rev-parse","HEAD"],
             text=True).strip(),sources=self.sources))
        print("VERIFIED",summary["by_task"],"diagnostic_only",len(self.repeats))
        print("Peak clipped gripper",max(self.clips,key=lambda x:abs(x["peak"]["raw"]))["peak"])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--inventory",type=Path,default=ROOT/"reports/artifacts_primary.json")
    p.add_argument("--univtac",type=Path,nargs="+",default=[])
    a=p.parse_args()
    tracker=Results(a.inventory)
    tracker.tacmind()
    tracker.openvitac()
    for file in a.univtac:
        tracker.univtac(file)
    tracker.publish(a.out)


if __name__=="__main__":
    main()
