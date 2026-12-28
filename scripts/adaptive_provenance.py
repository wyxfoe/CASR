"""Export traceable, public-safe training and deployment inventories.

Inputs are the controller's sealed receipts, durable local copies of small
control files and the manifests of the private caches. No raw pixels or secrets.
"""
from __future__ import annotations
import argparse
from collections import Counter
import csv
from pathlib import Path
import re
import shlex

from adaptive_accounting import resources
from adaptive_plan import TM, UNI, TASKS, TRAIN, emit, encoded, read, require, sha, tabulate


def safe(text):
    require(not re.search(r"(?i)(?:\d{1,3}\.){3}\d{1,3}(?!\.)|gpu-[a-f0-9]{8}|/home/|/data/|/workspace_mount/|password|sshpass|token=|ghp_",text),
            "unsafe command inventory")
    return text


def inputs(run):
    out,clocks=[],[]
    for t in TASKS:
        meta=run/"cache"/t/"complete.json"
        cache=read(meta)
        ntrain,nval=TRAIN[t]
        require((cache["ntrain"],cache["nval"])==(ntrain,65 if nval is None else nval),
                "protocol count "+t)
        counts=Counter(x["split"] for x in cache["shards"])
        require(set(counts)=={"train","val"} and len(set(x["file"] for x in cache["shards"]))==len(cache["shards"]),
                "unknown or repeated split")
        for split in counts:
            require(sum(x["n"] for x in cache["shards"] if x["split"]==split)==cache["n"+split],
                    "window inventory")
        out.append(dict(task=t, train_demos=counts["train"], val_demos=counts["val"],
                        train_windows=cache["ntrain"], val_windows=cache["nval"],
                        nominal_hz=20 if t==TM else 60 if t==UNI else 30,
                        condition_dim=9 if t==TM else 8,
                        label_origin="A[t]" if t==TM else "q[t+1]" if t==UNI else "A[t+1]",
                        sensor_sha256=cache["sensor_sha256"],split_sha256=cache["split_sha256"],
                        index_sha256=sha(meta),cache_plan_sha256=cache["plan_sha256"],
                        replay_sha256=cache["replay_sha256"] if t in (TM,UNI) else None))
    for key in ("audit", "audit_cap"):
        for t,task in read(run / f"control/agents/F/{key}.json")["tasks"].items():
            for phase in ("train","val"):
                row=task[phase]
                require(row["quantiles"]==[0,0.5,0.95,1],"clock quantiles")
                for offset in (1,31):
                    seconds=row[f"age{offset}_seconds"]
                    clocks.append(dict(task=t, split=phase, age=offset, min_s=seconds[0], p50_s=seconds[1],
                                       p95_s=seconds[2], max_s=seconds[3]))
    require(len(clocks)==16,"clock coverage")
    return out,clocks


def manifests(run):
    c=run/"control"
    raw=run/"evidence/hosts/h200/control"
    signed=read(c/"frozen.json")
    require(all(sha(c/k)==h for k,h in signed.items()),"changed experiment registry")
    files=read(c/"persistent_workspace.json")
    require(all(sha(raw/p)==h for p,h in files["control"].items()),"unverified private evidence copy")
    with (c/"train_plan.csv").open() as f:
        rows=list(csv.DictReader(f))
    proofs=[]
    pre=[]
    models=[]
    for t,modes in TASKS.items():
        record=read(raw / f"preflight_{t}.json")
        require(set(modes)==set(record["modes"]),"missing pathway preflight")
        for m in modes:
            d=record["modes"][m]
            pre.append(dict(task=t,mode=m,initial_mse=d["initial_mse"],init_sha256=d["init_sha"],
                       total=d["n_total"],trainable=d["n_trainable"],routes=" ".join(d["routes"]),
                       connected_after_isolated_test=d["stage2"]["connected"],
                       active_after_isolated_test=d["stage2"]["n_active"],
                       matched=record["matched"],source_sha256=sha(raw/f"preflight_{t}.json")))
    for r in rows:
        t,m,s=r["task"],r["mode"],int(r["train_seed"])
        tag=f"{t}_{m}_s{s}"
        path=run/"train"/t/f"{m}_s{s}"
        d=read(path/"completed.json")
        weight=d["sha256"]["model.pt"]
        proof=read(c/f"persistent/{tag}.json")
        meta=run/"cache"/t/"complete.json"
        require(d["config_hash"]==r["config_hash"] and d["cache_sha256"]==sha(meta)
                and d["split_sha256"]==read(meta)["split_sha256"]
                and (d["task"],d["mode"],d["seed"])==(t,m,s) and d["steps"]==d["optimizer_steps"]==8000,
                "unreconciled model")
        require(proof["receipt"]==sha(path/"completed.json")
                and proof["model"]==weight and proof["resume"]==d["sha256"]["resume.pt"],
                "unverified checkpoint")
        for name,h in d["sha256"].items():
            if not name.endswith(".pt"):
                require(sha(path/name)==h,"model evidence digest "+name)
        final=d["activity"]["8000"]
        models.append(dict(task=t,mode=m,seed=s,git=d["git"],config_hash=r["config_hash"],
                           updates=8000,batch=128,params=d["params"],trainable=d["trainable"],
                           connected_numel=final["connected"],active_tensor_numel=final["n_active"],
                           adapter_seconds=d["seconds"],storage_prefix=path.relative_to(run).as_posix(),
                           checkpoint_sha256=weight,optimizer_sha256=proof["resume"],receipt_sha256=proof["receipt"],
                           prediction_sha256=sha(path/"predictions.npz"),order_sha256=sha(path/"order.npy"),
                           noise_digest=d["streams"]["noise"],tau_digest=d["streams"]["tau"],
                           order_digest=d["streams"]["order"],split_sha256=d["split_sha256"],
                           cache_sha256=d["cache_sha256"],stats_cm=d["stats_sha256"]["cm"],
                           stats_cs=d["stats_sha256"]["cs"],stats_ym=d["stats_sha256"]["ym"],
                           stats_ys=d["stats_sha256"]["ys"]))
        if t in (TM,UNI):
            a=c/f"deploy_{tag}.json"
            d=read(a)
            require(d["checkpoint_sha256"]==weight and d["valid"] and
                    sha(a)==read(c/"persistent"/a.name)["sha256"],"invalid link to worker")
            require([i["t"] for i in d["rows"]]==([0,4,52] if t==TM else [0,8,16]),"incomplete replay")
            for i in d["rows"]:
                require(i["valid"] and i["exact_singleton"],"invalid deployment parity")
                proofs.append(dict(task=t,mode=m,seed=s,checkpoint_sha256=weight,
                    deployment_git=d["revision"],receipt_sha256=sha(a),episode=i["episode"],t=i["t"],
                    batch_max_arm_mrad=i["arm_max_mrad"],batch_max_gripper=i["grip_max"],
                    gripper_unit="action" if t==TM else "finger_fraction_of_0.04m",exact_singleton=i["exact_singleton"]))
    require((len(models),len(proofs),len(pre))==(90,126,30),"incomplete manifests")
    for t in TASKS:
        for s in range(3):
            group=[r for r in models if (r["task"],r["seed"])==(t,s)]
            for k in ("order_sha256","noise_digest","tau_digest","order_digest","split_sha256",
                      "cache_sha256","stats_cm","stats_cs","stats_ym","stats_ys"):
                require(len({str(r[k]) for r in group})==1,"unmatched "+k)
    return models,proofs,pre


def command_table(run):
    table=[]
    for key,job in resources(run/"control").items():
        row=dict(job=key, equipment=job["host"].upper(),revision=job["revision"],
                 package_sha256=job["package"],command=safe(shlex.join(job["args"])))
        table.append(row)
    return table


def export(run,out):
    cache,clocks=inputs(run)
    models,deploy,pre=manifests(run)
    tables=dict(data_splits=cache,fr3_clocks=clocks, models=models, deployment_replay=deploy,
                pathway_check=pre,commands=command_table(run))
    out.mkdir(parents=True,exist_ok=False)
    for stem,rows in tables.items():
        emit(out/(stem+".csv"),tabulate(rows))
    c=run/"control"
    for file in ("protocol.json","train_plan.csv","rollout_plan.csv","scenes.json","frozen.json"):
        source=c/file
        emit(out/file,source.read_bytes())
    emit(out/"sources.json",encoded({p.stem:dict(revision=p.read_text().strip(),
         package_sha256=sha(c/"packages"/p.read_text().strip()/"source.sha256"))
         for p in sorted((c/"inputs").glob("*.sha"))}))
    print({k:len(rows) for k,rows in tables.items()})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    opt=p.parse_args()
    export(opt.run.resolve(),opt.out.resolve())
