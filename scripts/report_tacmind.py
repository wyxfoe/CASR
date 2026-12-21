"""Verify immutable development outputs and aggregate paired, episode-level contrasts."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from action_diagnostics import save_json
from openvitac_commands import TASKS as REPLAY_TASKS, requested
from openvitac_fm import ROOT, digest
from tacmind_features import check_catalog,TASKS,MODES,VIEWS
from tacmind_rollout import checksum,read,require
from train_tacmind import cases,versions


def locate(root,task,mode,seed,view):
    if view!="full":
        trial = root/"policy/matched01"/view
    elif mode=="loop":
        trial = root/"policy/loop01"
    else:
        trial = root/"policy"/(("caps" if task.startswith("recog") else "pilot")+("01" if seed==0 else "12"))
    return trial/task/f"{mode}_s{seed}"


def pooled(errors,counts):
    """Sum window-wise squared errors; do not make a short episode as heavy as a long one."""
    return np.sqrt(errors.sum(-1)/counts.sum(-1))


class Paired:
    def __init__(self,counts,draws=10000):
        self.counts = np.asarray(counts,dtype="d")
        n = len(counts)
        rng = np.random.default_rng(1222)
        self.weights = rng.multinomial(n,np.ones(n)/n,size=draws)
        self.denom = self.weights@self.counts

    def summary(self,errors):
        return dict(rmse=float(pooled(errors.mean(0),self.counts)),
                    seeds=pooled(errors,self.counts).tolist())

    def difference(self,a,b):
        """Fixed training runs; paired resampling of whole trajectories, shared across all arms."""
        def resample(x):
            return np.sqrt((self.weights@x.mean(0))/self.denom)
        est = self.summary(a)["rmse"]-self.summary(b)["rmse"]
        ci = np.percentile(resample(a)-resample(b),[2.5,97.5])
        return dict(delta=est,interval=ci.tolist(),
                    by_seed=(pooled(a,self.counts)-pooled(b,self.counts)).tolist())


def episode_sum(pred,target,starts):
    p = pred if pred.ndim==4 else pred[None]
    require(p.shape[1:]==target.shape and p.shape[0] in (1,4),"bad dimensions")
    err = (p.astype("d")-target[None])**2
    by_step = err.mean(axis=(0,2))
    require(np.isfinite(by_step).all(),"non-finite prediction")
    values = np.stack((by_step[:,:7].mean(axis=1)*1e6,by_step[:,7]))
    return np.add.reduceat(values,starts,axis=1)


def catalogue(root,task):
    table = check_catalog(root,task)
    rows = {r["seed"]:r["frames"]-15 for r in read(root/"hdf5"/task/"collection.json")["episodes"]}
    train,val = [{int(n.split("/")[-1]):rows[int(n.split("/")[-1])] for n in table["split"][key]}
                 for key in ("train","val")]
    ids = np.asarray([(seed,t) for seed,count in val.items() for t in range(count)])
    return table,train,val,ids


def report_task(root,task,matched,looped,ledger):
    table,train,val,ids = catalogue(root,task)
    sizes = np.asarray(list(val.values()))
    starts = np.cumsum(sizes)-sizes
    sampler = Paired(sizes)
    cache = root/"cache_v1"/task/"complete.json"
    cache_sha = checksum(cache)
    meta = read(cache)
    require(meta["split_sha256"]==table["split_sha256"] and meta["action_offset"]==0 and
            meta["names"]==table["split"]["train"]+table["split"]["val"],"stale split")
    hashes = versions()
    ref = {}
    orders,draws = {},{}
    store = {}
    modes = (*MODES,"loop") if looped else MODES
    history = None
    for mode in modes:
        for view in VIEWS if matched and mode!="loop" else ("full",):
            for seed in range(3):
                path = locate(root,task,mode,seed,view)
                complete = read(path/"completed.json")
                sums = complete["sha256"]
                require(set(sums)=={"eval_val.json","manifest.json","metrics_dim.json","policy.pt",
                                    "progress.jsonl","val.npz"},"missing result")
                for key,h in sums.items():
                    require(checksum(path/key)==h,f"checksum failed {path/key}")
                plan = read(path/"manifest.json")
                cfg = plan["config"]
                expected = dict(hashes)
                if "train_view" not in cfg:
                    expected["scripts/train_tacmind.py"]="1a2e316117801e68c7f9907039ba5298e951360a809406b669755c10d6118a07"
                elif plan["git"][:7] in ("781f86f","50092b5"):
                    expected["scripts/train_tacmind.py"]="d7365059eb4503e2234d64cb8551de6146b4460fc9d6a34a1b6bea4e944fd8cf"
                require(plan["source_sha256"]==expected and cfg["seed"]==plan["seed"]==seed
                        and cfg["task"]==task and cfg["mode"]==mode and cfg.get("train_view","full")==view
                        and plan["cache_sha256"]==cache_sha and plan["split_sha256"]==table["split_sha256"]
                        and plan["config_sha256"]==digest(cfg) and cfg["steps"]==8000 and cfg["batch"]==128
                        and cfg["horizon"]==16 and cfg["execution"]==4 and cfg["midpoint"]==10
                        and cfg["history"]==32 and cfg["draws"]==4 and cfg["action_offset"]==0
                        and cfg["site"]==("loop_fixed" if mode=="loop" else "block1")
                        and plan["train"]==sum(train.values()) and plan["val"]==len(ids),"unexpected protocol")
                if view!="full":
                    history = history or cfg["history_sha256"]
                    require(history==cfg["history_sha256"] and len(history)==2,"altered history inputs")
                order = complete["order_sha256"]
                require(order==orders.setdefault(seed,order),"training order mismatch")
                require(plan["inference"]==draws.setdefault(seed,plan["inference"]),"sampling mismatch")
                log = [json.loads(s) for s in (path/"progress.jsonl").read_text().splitlines()]
                require([v["step"] for v in log]==list(range(500,8001,500))
                        and np.isfinite([v["loss"] for v in log]).all(),"invalid training trace")
                metrics = read(path/"eval_val.json")
                with np.load(path/"val.npz") as f:
                    np.testing.assert_array_equal(f["ids"],ids)
                    for name in ("donors","target","ridge","hold_state"):
                        data = f[name]
                        np.testing.assert_array_equal(data,ref.setdefault(name,data))
                    require(all(k in train and 0<=t<train[k] for k,t in ref["donors"]),
                            "non-training donor")
                    expected_cases = cases(mode) if view=="full" else [view]
                    require(set(metrics)=={"hold_state","ridge",*expected_cases}
                            and set(f.files)==set(metrics)|{"ids","donors","target"},"missing arm")
                    for k in metrics:
                        pred = f[k]
                        control = k in ("hold_state","ridge")
                        if not control:
                            require(pred.shape==(4,len(ids),16,8),"wrong sample count")
                        err = episode_sum(pred,ref["target"],starts)
                        i = pooled(err,sizes)
                        np.testing.assert_allclose(i,[metrics[k]["joint"]["chunk"]*1000,
                                                       metrics[k]["gripper"]["chunk"]],rtol=1e-8,atol=1e-10)
                        if control and (mode!="vision" or view!="full"):
                            continue
                        name = k if control else mode+"/"+(k if view=="full" else "trained_"+view)
                        store.setdefault(name,[]).append(err)
                ledger[str(path.relative_to(root))] = dict(revision=plan["git"],params=plan["params"],
                    seconds=complete["seconds"],completed_sha256=checksum(path/"completed.json"),
                    weights_sha256=sums["policy.pt"],outputs_sha256=sums["val.npz"])
                print("verified",path,flush=True)
    require(len(set(orders.values()))==3 and all(len(v)==3 for v in store.values()),"incomplete pairing")
    contrasts = [("query/native","vision/native"),("hybrid/native","parallel/native"),
                 ("query/native","parallel/native"),("hybrid/native","query/native")]
    if looped:
        contrasts += [("loop/native","query/native")]
    for mode in modes:
        for change in (k for k in store if k.startswith(mode+"/") and k!=mode+"/native"):
            contrasts.append((change,mode+"/native"))
        if matched and mode!="loop":
            contrasts.append((mode+"/trained_single",mode+"/trained_repeat"))
    result = dict(validation_windows=len(ids),train_windows=sum(train.values()),episodes=len(val),
                  order_sha256=orders,split_sha256=table["split_sha256"],cache_sha256=cache_sha,
                  temporal_sha256=history)
    for j,units in enumerate(("joint_mrad","gripper")):
        values = {k:np.asarray(v)[:,j] for k,v in store.items()}
        result[units]={k:sampler.summary(x) for k,x in values.items()}
        result[units+"_delta"]={a+" - "+b:sampler.difference(values[a],values[b]) for a,b in contrasts}
    return result


def replay(root):
    summary = {}
    for task in REPLAY_TASKS:
        runs = []
        for seed in (7100,7101,7102):
            path = root/("d03_resumed" if task=="pull_drawer" and seed!=7100 else "d03_v1")/f"{task}_{seed}"
            lock = read(path.parent/"manifest.json")
            require(lock["source"]==checksum(ROOT/"scripts/openvitac_commands.py")
                    and lock["simulation"]=="1bf4d29a91eb52406919f4f6cd1e54e4e379e441"
                    and seed in lock["seeds"] and task in lock["tasks"],"wrong replay protocol")
            info = read(path/"pair.json")
            by_kind = {r["kind"]:r for r in info["rollouts"]}
            require(info["task"]==task and info["seed"]==seed and len(info["rollouts"])==4
                    and set(by_kind)=={"expert","command120","command60","state60"},"incomplete D03")
            with np.load(path/"expert.npz") as f:
                ref = dict(f)
            rows = {}
            for name,row in by_kind.items():
                require(row==read(path/(name+".json")) and row["seed"]==seed,"shifted rollout")
                src = path/(name+".npz")
                with np.load(src) as f:
                    n = min(len(f["ee"]),len(ref["ee"]))
                    require(len(f["ee"])==row["steps"] and row["steps"]>0,"step mismatch")
                    np.testing.assert_array_equal(f["initial"],ref["initial"])
                    error = (f["ee"][:n].astype("d")-ref["ee"][:n])**2
                    mm = float(1000*np.sqrt(error.sum(1).mean()))
                    if name!="expert":
                        np.testing.assert_array_equal(f["requested"],requested(name,ref["state"],ref["actual"]))
                        np.testing.assert_allclose(mm,row["ee_rmse_mm"])
                rows[name]=dict(success=row["success"],ee_rmse_mm=mm,steps=row["steps"],sha256=checksum(src))
            runs.append(dict(seed=seed,rows=rows))
        summary[task]=dict(runs=runs,metrics={k:dict(successes=sum(r["rows"][k]["success"] for r in runs),
                           ee_mm=float(np.mean([r["rows"][k]["ee_rmse_mm"] for r in runs])))
                           for k in by_kind})
    return summary


def check_deployment(root):
    folder = root/"l20/deploy01"
    stats = read(folder/"metrics.json")
    require(checksum(folder/"metrics.json")==read(folder/"complete.json")["sha256"] and stats["passed"]
            and len(stats["rows"])==8,"preflight incomplete")
    for r in stats["rows"]:
        trial = locate(root,r["task"],r["mode"],0,"full")
        require(read(trial/"completed.json")["sha256"]["policy.pt"]==r["checkpoint"]
                and len(r["milliseconds"])==30 and r["ticks"]==[0,31,63],"wrong timing data")
        np.testing.assert_allclose(np.percentile(r["milliseconds"],[50,95]),[r["p50_ms"],r["p95_ms"]])
    return stats


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--matched",action="store_true")
    p.add_argument("--loop",action="store_true")
    p.add_argument("--out",type=Path,required=True)
    args = p.parse_args()
    ledger = {}
    tasks = {t:report_task(args.root,t,args.matched,args.loop,ledger) for t in TASKS}
    result = dict(tasks=tasks,trained_models=len(ledger),matched=args.matched,loop=args.loop,
                  protocol="Development only. RMSE pooled over windows, all 16 commands, 4 draws and 3 fitted seeds.",
                  uncertainty="Paired 95% percentile interval over 10,000 episode bootstrap draws, seed 1222. "
                              "Training seeds are fixed. No multiplicity adjustment.",
                  source=checksum(__file__))
    expected = 48+144*args.matched+12*args.loop
    require(len(ledger)==expected,"missing policies")
    commands = replay(args.root)
    efficiency = check_deployment(args.root)
    args.out.mkdir(parents=True,exist_ok=False)
    for name,data in (("validation",result),("provenance",ledger),("replays",commands),("deployment",efficiency)):
        save_json(args.out/(name+".json"),data)
    print("VERIFIED",len(ledger),"models and 9 paired replays")


if __name__=="__main__":
    main()
