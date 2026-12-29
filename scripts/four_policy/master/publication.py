"""Second pass from terminal hashes and per-trajectory errors. No simulator/model imports."""
import argparse
import json
from pathlib import Path

import numpy as np
from .plan import ALL, ALLOWED, TRAIN, SCENES, U, T, sim_key, train_key, require, table, read, sha

METHODS = ("ACT-VT", "DP-VT", "Vision", "CASR")
FR3 = dict(cap=4057, draw=2890, dispense=1735, gauze=1321)


def ident(r, scene=True):
    k = r["task"], r["method"], int(r["train_seed"])
    return (*k, int(r["scene_id"])) if scene else k


def unique(path, keys, scene=True):
    src = read(path)
    mapping = {ident(r, scene): r for r in src}
    require(len(src) == len(mapping) and set(mapping) == set(keys), "duplicate or missing "+str(path))
    return mapping


def ledger(sealed, master, out, run=None):
    keys = set(k[:3] for k in ALL)
    weights = unique(sealed/"checkpoint_manifest.csv", keys, False)
    old = unique(sealed/"coverage_before.csv", ALL)
    now = unique(master/"native_check.csv", ALL)
    rows, jobs = [], []
    for k, m in sorted(weights.items()):
        tag = "supplement" if k in TRAIN else "prior"
        require(m["status"] == "verified_"+tag and (m["steps"],m["batch"]) == ("8000","128")
                and len(m["checkpoint_sha256"]) == 64, f"terminal model {k}")
        jobs.append(dict(kind="train",task=k[0],method=k[1],train_seed=k[2],scene_id="",queue="",
                         source=tag, book=train_key(k) if k in TRAIN else m["registered"],
                         status=m["status"],steps=8000,success="",reason="terminal model",
                         checkpoint_sha256=m["checkpoint_sha256"],receipt_sha256=m["completed_sha256"],
                         native_sha256="",trajectory_sha256="",revision=m["revision"]))
    for k,r in sorted(now.items()):
        o,m = old[k],weights[k[:3]]
        new = k in ALLOWED
        require(r["queue"] == ALL[k] == o["queue"] and r["book"] == o["book"]
                and r["checkpoint_sha256"] == m["checkpoint_sha256"] and r["success"] in ("0","1")
                and o["source"] == ("supplement" if new else "prior"), f"bad identity {k}")
        if not new:
            require(all(o[a] == r[a] for a in ("success","checkpoint_sha256","receipt_sha256")),
                    f"legacy drift {k}")
        else:
            require(o["status"] == "pending" and r["book"] == sim_key(k), f"new key {k}")
            if run is not None:
                c = run/"control"
                final = json.loads((c/"finals"/(r["book"]+".json")).read_text())
                collected = json.loads((c/"collected"/(r["book"]+".json")).read_text())
                require(final["official_valid"] and final["ok"] and final["archive_complete"]
                        and not final["gaps"] and final["consumed"] and
                        (final["checkpoint_sha256"],final["completed_sha256"],int(final["success"])) ==
                        (r["checkpoint_sha256"],m["completed_sha256"],int(r["success"]))
                        and sha(c/"permits"/(r["book"]+".json")) == final["job_sha256"] and
                        len(collected["receipt_sha256"]) == 64, f"unconfirmed evidence {k}")
        status = "valid_success" if r["success"] == "1" else (
            "valid_timeout" if r["reason"] in {"timeout","policy time limit","time_limit","Timeout"}
            or int(r["steps"]) == (300 if k[0]==U else 552) else "valid_failure")
        rows.append(dict(o,status=status,**{a:r[a] for a in ("checkpoint_sha256","receipt_sha256","success")}))
        jobs.append(dict(kind="rollout",task=k[0],method=k[1],train_seed=k[2],scene_id=k[3],queue=r["queue"],
                         source=o["source"],book=r["book"],status=status,steps=r["steps"],success=r["success"],
                         reason=r["reason"],checkpoint_sha256=r["checkpoint_sha256"],
                         receipt_sha256=r["receipt_sha256"],native_sha256=r["native_sha256"],
                         trajectory_sha256=r["trajectory_sha256"],revision=m["revision"]))
    if run:
        books = {sim_key(k)+".json" for k in ALLOWED}
        for name in ("permits","collected","finals"):
            require({p.name for p in (run/"control"/name).glob("*.json")} == books, name)
    table(out/"coverage_after.csv", rows)
    table(out/"job_ledger.csv", jobs)
    table(out/"protocol_diff.csv", protocol(weights))


def protocol(weights):
    for task in (U,T):
        u = task==U
        for method in METHODS:
            dp = method=="DP-VT"
            start = int(dp)
            key = (task, method)
            yield dict(task=task,method=method,train_seeds="0|1|2",
                       provenance="|".join(weights[(*key,s)]["status"] for s in range(3)),
                       optimizer_steps=8000,batch_size=128,train_windows=515 if u else 20933,
                       val_windows=65 if u else 2318,state_dim=8 if u else 9,control_hz=60 if u else 20,
                       physics_hz=120 if u else 100,timeout_steps=300 if u else 552,
                       first_raw_slot=(("q[t]" if dp else "q[t+1]") if u else ("A[t-1]" if dp else "A[t]")),
                       first_command="q[t+1]" if u else "A[t]",start=start,stop=start+(8 if u else 4),
                       image_input={"ACT-VT":"two cameras and both fingers","DP-VT":"two cameras and both fingers",
                                    "Vision":"current RGB and visual history","CASR":"current RGB and history queried with tactile history"}[method],
                       solver="DDIM 20" if dp else ("zero latent" if method=="ACT-VT" else "10 midpoint steps"))


def close(x, y):
    require(abs(float(x)-float(y)) < 1e-7, f"recalculation mismatch {x} and {y}")


def trajectory_check(results, tables):
    """Sufficient statistics only. One answer across matching trajectory keys of each seed."""
    vt=read(results/"vt_baselines_20261228_173154/fr3_trajectory.csv")
    baseline=read(results/"adaptive_20261229_013742/data/fr3_demo.csv")
    rows={a["method"]:a for a in read(tables/"fr3_offline.csv")}
    require(set(rows) == set(METHODS) and rows["CASR"]["status"] == "user_completed_pending_import",
            "unprovided or unexpected FR3 inference")
    output=[]
    for task,windows in FR3.items():
        n=21 if task=="gauze" else 22
        reference=None
        for method,source_name,draws in (("ACT-VT","ACT-Tactile",1),("DP-VT","DP-Tactile",4),("Vision","V",4)):
            if method=="Vision":
                data=[r for r in baseline if r["task"]==task and r["mode"]==source_name]
                g="gripper"
            else:
                data=[r for r in vt if r["task"]==task and r["method"]==source_name
                      and (r["cohort"],r["slots"],r["device_panel"]) == ("vt","Native","H200")]
                g="grip"
            keys={(int(r["seed"]),int(r["episode"].removeprefix("ep"))):int(r["windows"]) for r in data}
            if reference is None:
                reference=keys
            require(keys==reference and len(keys)==len(data)==n*3 and
                    all(int(r["draws"])==draws and
                        int(r["joint_n"])==7*int(r[g+"_n"])==int(r["windows"])*draws*16*7 for r in data)
                    and all(sum(v for (s,_),v in keys.items() if s==seed)==windows for seed in range(3)),
                    f"FR3 sample mismatch {method} {task}")
            a,b,c,d=[sum(float(r[k]) for r in data) for k in ("joint_sse_rad2","joint_n",g+"_sse",g+"_n")]
            close(rows[method][task+"_joint_rmse_mrad"],1000*np.sqrt(a/b))
            close(rows[method][task+"_gripper_rmse"],np.sqrt(c/d))
            output.append(dict(method=method,task=task,episodes_per_seed=n,windows_per_seed=windows,
                               draws=draws,joint_sse_rad2=a,joint_n=int(b),gripper_sse=c,gripper_n=int(d)))
    return output


def verify(results, native, tables, out):
    src=unique(native/"native_check.csv",ALL)
    audit=unique(tables/"sim_per_episode.csv",ALL)
    for k,r in src.items():
        require(all(audit[k][f]==r[f] for f in ("success","queue","steps","checkpoint_sha256",
                "trajectory_sha256","receipt_sha256","book","correct_lift","choice","reset_sha256")),
                f"different result for episode {k}")
    main={r["method"]:r for r in read(tables/"sim_main.csv")}
    pairs={(r["queue"],r["control"]):r for r in read(tables/"sim_paired.csv")}
    stage={(r["queue"],r["method"],r["metric"]):r for r in read(tables/"sim_stages.csv")}
    seeds={(r["queue"],r["method"],int(r["train_seed"])):r for r in read(tables/"sim_per_seed.csv")}
    require((len(main),len(pairs),len(stage),len(seeds))==(4,9,24,36),"aggregate shapes")
    for q,scenes in SCENES.items():
        t=U if q=="U1" else T
        outcomes={}
        for m in METHODS:
            u=[[src[t,m,s,i] for s in range(3)] for i in scenes]
            status=np.array([[int(v["success"]) for v in scene] for scene in u])
            outcomes[m]=status
            close(main[m][q+"_valid"],status.size)
            close(main[m][q+"_successes"],status.sum())
            close(main[m][q+"_percent"],status.mean()*100)
            for s in range(3):
                close(seeds[q,m,s]["successes"],status[:,s].sum())
                close(seeds[q,m,s]["valid"],len(scenes))
            def metric(name,num,den):
                e=stage[q,m,name]
                close(e["numerator"],num)
                close(e["denominator"],den)
            if t==U:
                for c in ("rough","plain"):
                    mask=np.array([[v["choice"]==c for v in g] for g in u])
                    metric("success_given_"+c,status[mask].sum(),mask.sum())
            else:
                mask=np.array([[v["correct_lift"]=="1" for v in g] for g in u])
                metric("correct_lift",mask.sum(),status.size)
                metric("success_given_correct_lift",status[mask].sum(),mask.sum())
        for m in METHODS[:-1]:
            p=pairs[q,m]
            diff=outcomes["CASR"]-outcomes[m]
            for i,label in enumerate(("losses","ties","wins")):
                close(p[label],np.count_nonzero(diff==i-1))
            for s in range(3):
                close(p[f"s{s}_success_delta"],diff[:,s].sum())
            close(p["delta_pp"],diff.mean()*100)
            draw=np.random.default_rng(20261230).choice(len(scenes),(10000,len(scenes)))
            lo,hi=np.percentile(diff[draw].mean(axis=(1,2))*100,[2.5,97.5])
            close(p["ci95_low_pp"],lo)
            close(p["ci95_high_pp"],hi)
    table(out/"fr3_total_sse.csv", trajectory_check(results,tables))
    print("Matched 300 native episodes, 36 seed estimates, 24 stage ratios, 9 paired intervals and 12 FR3 cells.")


if __name__ == "__main__":
    ap=argparse.ArgumentParser()
    for a in ("sealed","master","out"):
        ap.add_argument(a,type=Path)
    for a in ("run","tables"):
        ap.add_argument("--"+a,type=Path)
    args=ap.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    ledger(args.sealed,args.master,args.out,args.run)
    if args.tables:
        verify(args.sealed.parent,args.master,args.tables,args.out)
