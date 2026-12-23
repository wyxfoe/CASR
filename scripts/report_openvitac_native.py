"""Recompute development RMSE and count only complete, traceable native episodes."""
from __future__ import annotations

import argparse
from pathlib import Path
import json

import numpy as np

from action_diagnostics import save_json
from collect_openvitac_native import TASKS,protocol
from eval_openvitac_native import RGB,get_plan,schedule
from openvitac_fm import digest,scores
from openvitac_policy import sim_targets
from tacmind_rollout import MODES,checksum,read,require
from train_openvitac_native import EXEC,SEEDS,STEPS,native_windows,policy_spec,verify


def validate_rows(root,task):
    plan,book,names = verify(root,task)
    ids,targets = [],[]
    for key in plan["split"]["val"]:
        with np.load(root/task/(key+".npz")) as f:
            c,y = native_windows(f["state"],f["target"])
            targets.append(y)
            ids.extend((plan["seeds"][key],t) for t in range(len(c)))
    return np.asarray(ids),np.concatenate(targets),book


def measure(path,root,task,arm,seed,ids,target,book):
    folder = path/task/f"{arm}_s{seed}"
    m,done = [read(folder/file) for file in ("manifest.json","completed.json")]
    files = done["sha256"]
    pi = arm=="pi05"
    if pi:
        from train_openvitac_pi import PROMPTS
        cfg = m["config"]
        require(m["data"]=={k:v["sha256"] for k,v in book.items()}
                and m["split"]==digest(protocol(task)) and cfg["seed"]==seed and cfg["task"]==task
                and cfg["steps"]==STEPS and cfg["prompt"]==PROMPTS[task] and cfg["prefix"]==EXEC
                and not m["smoke"] and cfg["horizon"]==16 and cfg["batch"]==32
                and cfg["action_offset"]==0 and cfg["draws"]==4 and cfg["model"]=="pi05"
                and digest(cfg)==m["config_sha256"],"incorrect pi0.5 protocol")
        weight = "checkpoints/pi05/run/8000/model.safetensors"
        require((folder/"weights.sha256").read_text().strip()==files[weight],"remote weights changed")
    else:
        expected = policy_spec(root/"cache",task,arm,seed)
        require(all(m[k]==v for k,v in expected.items()) and m["params"]==23149577
                and m["origin"]==checksum(root/task/"complete.json") and m["val"]==len(ids)
                and m["sensor"]==checksum(root/"cache"/task/"sensor.npz"),"incorrect FM protocol")
        log = [json.loads(l) for l in (folder/"progress.jsonl").read_text().splitlines()]
        require([v["step"] for v in log]==list(range(500,STEPS+1,500))
                and np.isfinite([v["loss"] for v in log]).all(),"incomplete fit")
        weight = "policy.pt"
    for name,h in files.items():
        if not pi or name!=weight:
            require(checksum(folder/name)==h,f"invalid artifact {name}")
    rec = read(folder/"eval_val.json")
    with np.load(folder/"val.npz") as z:
        np.testing.assert_array_equal(z["ids"],ids)
        np.testing.assert_array_equal(z["target"],target)
        require(z["native"].shape==(4,*target.shape),"invalid draws")
        values = {}
        for case in (("native",) if pi else ("native","hold_state","ridge")):
            report = scores(z[case],target)
            np.testing.assert_allclose(rec[case]["per_dim"],report["per_dim"],atol=1e-10,rtol=1e-9)
            values[case] = np.array([report["joint"]["chunk"]*1000,report["gripper"]["chunk"]*40])
    evidence = dict(git=m["git"],plan=files["manifest.json"],predictions=files["val.npz"],
                    weights=files[weight],train=m["train"],seconds=done["seconds"])
    return values,evidence,done.get("order")


def offline(root,task,base,pi,seeds):
    ids,target,book = validate_rows(root,task)
    results,ledger,controls,orders = {},{},{},{}
    for arm in (("pi05",) if pi else MODES):
        rows = []
        for seed in seeds:
            key = f"{arm}_s{seed}"
            v,ledger[key],order = measure(root/base,root,task,arm,seed,ids,target,book)
            if not pi:
                require(order and order==orders.setdefault(seed,order),"different train draws")
                for k in ("hold_state","ridge"):
                    np.testing.assert_array_equal(controls.setdefault(k,v[k]),v[k])
            rows.append(v["native"])
        results[arm] = dict(rmse=np.sqrt(np.mean(np.square(rows),axis=0)).tolist(),
                            by_seed=np.asarray(rows).tolist())
        print(arm,results[arm]["rmse"],flush=True)
    for k,value in controls.items():
        results[k] = dict(rmse=value.tolist())
    return dict(task=task,models=results,unit=["arm mrad","mean finger position mm"],models_sha256=ledger,
                origins=len(ids),seed_count=len(seeds),validation_episodes=2,
                collection=checksum(root/task/"complete.json"),scope="Unpadded development command windows only")


def trace(path,row):
    require(row["sha256"]==checksum(path),"changed trace")
    n = row["ticks"]
    require(n>0 and n<=row["max_ticks"] and (row["success"] or row["truncated"] or n==row["max_ticks"]),
            "premature exit")
    count = (n+1)//2
    calls = (count+EXEC-1)//EXEC
    with np.load(path) as z:
        for k,shape in dict(ee=(n+1,3),observed=(n+1,8),requested=(count,8),actual=(n,8),
                            ms=(calls,),blocks=(calls,16,8)).items():
            require(z[k].shape==shape and np.isfinite(z[k]).all(),"incomplete control sequence")
        require(row["replans"]==calls and row["controls"]==count and (z["ms"]>0).all(),"wrong call count")
        start = int(row["mode"]=="diffusion")
        x = z["blocks"][:,start:start+EXEC].reshape(-1,8)[:count]
        np.testing.assert_array_equal(sim_targets(x),z["requested"])
        gap = abs(z["actual"]-z["requested"].repeat(2,axis=0)[:n])
        return dict(raw_gripper_clips=int(((x[:,7]<0)|(x[:,7]>.039/.04)).sum()),
                    measured_difference_ticks=int((gap.max(1)>1e-5).sum()),
                    first_query_ms=float(z["ms"][0]),median_call_ms=float(np.median(z["ms"])))


def online(root,task,group,run,pi):
    folder = root/run/task/group
    rows = read(folder/"complete.json")
    plan = read(folder/"manifest.json")
    rgb = group.startswith("rgbnative")
    arms = ("pi05",) if pi else RGB if rgb else MODES
    cases = schedule(task,pi,group)
    weights = []
    for m in arms:
        d = root/group/task/(m+"_s0")
        f = read(d/"completed.json")["sha256"]
        if pi:
            h = (d/"weights.sha256").read_text().strip()
            require(h==f["checkpoints/pi05/run/8000/model.safetensors"],"bad pi0.5 checksum")
        elif rgb:
            require(all(checksum(d/k)==v for k,v in f.items()),"bad RGB checkpoint")
            meta=read(d/"manifest.json")
            require(meta["split_sha256"]==digest(protocol(task)) and meta["policy"]==m
                    and meta["config"]["prefix_start"]==int(m=="diffusion")
                    and meta["seed"]==0 and meta["config"]["steps"]==STEPS,"wrong RGB model")
            h=f["model.safetensors"]
        else:
            h = checksum(d/"policy.pt")
            require(h==f["policy.pt"],"bad FM checksum")
        weights.append(np.frombuffer(bytes.fromhex(h),dtype="u1"))
    reply = dict(weights=np.stack(weights),task=TASKS.index(task),execution=EXEC,preflight=np.zeros(len(arms)))
    expected=get_plan(task,pi,reply,group)
    # The first five policies were deployed before adding the RGB-only packet.
    if not rgb and plan["source"]=="854864ae8c827f95aac37325b661197a0ea093aec4a909288b47f9a42794dcc9":
        expected["source"]=plan["source"]
    require(plan==expected and len(rows)==len(cases),"wrong or incomplete protocol")
    result = {m:[] for m in arms}
    for s,m in cases:
        name = f"{s}_{m}"
        row = rows[name]
        require(row==read(folder/(name+".json")) and row["weights"]==plan["weights"][m]
                and (row["task"],row["seed"],row["mode"])==(task,s,m),"incorrect trial")
        result[m].append(dict(**row,**trace(folder/(name+".npz"),row)))
    count = {m:dict(n=len(v),successes=sum(r["success"] for r in v),
                    inference_calls=sum(r["replans"] for r in v),
                    ticks=sum(r["ticks"] for r in v)) for m,v in result.items()}
    print(task,count,flush=True)
    return dict(protocol=plan,summary=count,episodes=result,scope="Development only, limited scene diversity")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--group",required=True)
    p.add_argument("--task",choices=TASKS,required=True)
    p.add_argument("--online")
    p.add_argument("--pi",action="store_true")
    p.add_argument("--first",action="store_true")
    a = p.parse_args()
    if a.online:
        value = online(a.root,a.task,a.group,a.online,a.pi)
    else:
        value = offline(a.root,a.task,a.group,a.pi,SEEDS[:1] if a.first else SEEDS)
    save_json(a.out,value)


if __name__=="__main__":
    main()
