"""Verify M04 and ACT outputs on a shared episode bootstrap, no test episodes."""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from action_diagnostics import save_json
from openvitac_fm import ROOT,digest
from report_tacmind import Paired,catalogue,episode_sum,locate,pooled
from tacmind_features import TASKS
from tacmind_rollout import checksum,read,require
from train_tacmind import cases,versions
from train_tacmind_act import RELEASE,RESNET

CELLS = ("template_d0","template_d1","window_d0","window_d1")
ARMS = ("query","parallel","hybrid")


def contrast(sampler,terms):
    """Linear combination of RMSE estimates, with common replicate weights for all terms."""
    est = 0.
    draws = np.zeros(len(sampler.weights))
    seeds = np.zeros(3)
    for coeff,values in terms:
        v = np.asarray(values)
        require(v.shape==(3,len(sampler.counts)),"unpaired estimates")
        estimate = sampler.summary(v)
        est += coeff*estimate["rmse"]
        seeds += coeff*np.array(estimate["seeds"])
        draws += coeff*np.sqrt((sampler.weights@v.mean(0))/sampler.denom)
    return dict(delta=est,interval=np.percentile(draws,[2.5,97.5]).tolist(),by_seed=seeds.tolist())


def effects(sampler,cells):
    """Order T0,T1,W0,W1. Report marginal effects and a difference in differences."""
    weights = dict(template_minus_window=(.5,.5,-.5,-.5),difference_loss_on_minus_off=(-.5,.5,-.5,.5),
                   interaction=(-1.,1.,1.,-1.))
    return {k:contrast(sampler,[(factor*weight,x) for factor,c in zip(coeff,CELLS)
                                for weight,x in cells[c]]) for k,coeff in weights.items()}


def encoder(path,task,cell,seed,split,cache,orders,ledger):
    ref,d = cell.split("_d")
    folder = path/f"encoder_s{seed}"
    spec = read(folder/"manifest.json")
    done = read(folder/"completed.json")
    plan_sha = spec.pop("config_sha256")
    require(spec["task"]==task and spec["reference"]==ref and spec["delta"]==int(d)
            and spec["seed"]==seed and spec["steps"]==3000 and spec["batch"]==24
            and spec["split_sha256"]==split and spec["cache"]==cache
            and spec["params"]==1252417 and spec["codepath"]=="continuous only"
            and plan_sha==digest(spec),"unexpected encoder protocol")
    require(all(checksum(ROOT/k)==v for k,v in spec["sources"].items()),"different AE sources")
    require(done["manifest"]==checksum(folder/"manifest.json") and
            done["weights"]==checksum(folder/"encoder.pt"),"modified tactile encoder")
    order = spec["order"],spec["pixels"]
    require(order==orders.setdefault(seed,order),"unmatched training inputs")
    tag = dict(fitted_on=task,seed=seed,reference=ref,delta=int(d),**done)
    ledger[f"{cell}/{task}/encoder_s{seed}"] = tag
    return tag


def predictions(folder,task,mode,seed,base,split,cache,order,signatures,tag,ledger):
    manifest = read(folder/"manifest.json")
    done = read(folder/"completed.json")
    files = done["sha256"]
    raw = mode=="act_tactile"
    model = "model.safetensors" if raw else "policy.pt"
    expected = {"val.npz","manifest.json","eval_val.json","metrics_dim.json","progress.jsonl",model}
    if raw:
        expected.add("normalization.npz")
    require(set(files)==expected and all(checksum(folder/k)==h for k,h in files.items()),
            f"invalid artifact in {folder}")
    log = [json.loads(line) for line in (folder/"progress.jsonl").read_text().splitlines()]
    require(log[-1]["step"]==8000 and np.isfinite([row["loss"] for row in log]).all(),"unfinished job")
    m = manifest
    cfg = m["config"]
    require(cfg["seed"]==m["seed"]==seed and cfg["steps"]==8000 and cfg["action_offset"]==0
            and m["split_sha256"]==split and digest(cfg)==m["config_sha256"]
            and done["order_sha256"]==order,"unmatched training protocol")
    if raw:
        require(m["adapter"]==RELEASE and m["imagenet"]==RESNET and m["params"]==95561545 and
                m["source"]==checksum(ROOT/"scripts/train_tacmind_act.py") and m["task"]==task
                and cfg["policy_type"]==mode and cfg["batch_size"]==128 and cfg["chunk_size"]==16,
                "ACT mismatch")
    else:
        require(cfg["task"]==task and cfg["mode"]==mode and cfg["tactile_ae"]==tag and
                m["source_sha256"]==signatures and m["cache_sha256"]==cache
                and cfg["train_view"]=="full" and cfg["horizon"]==16 and cfg["batch"]==128
                and cfg["site"]=="block1" and m["params"]==23151625,"M04 mismatch")
    ledger[str(folder.relative_to(base))] = dict(weights=files[model],outputs=files["val.npz"],
                 revision=m["git"],plan=files["manifest.json"],seconds=done["seconds"])
    return read(folder/"eval_val.json")

def report(root,task,ledger):
    table,train,val,ids = catalogue(root,task)
    sizes = np.asarray(list(val.values()))
    starts = sizes.cumsum()-sizes
    sampler = Paired(sizes)
    cache = checksum(root/"cache_v1"/task/"complete.json")
    split = table["split_sha256"]
    signatures = versions()
    store = defaultdict(list)
    orders = {}
    for seed in range(3):
        original = locate(root,task,"vision",seed,"full")
        order = read(original/"completed.json")["order_sha256"]
        with np.load(original/"val.npz") as src:
            np.testing.assert_array_equal(ids,src["ids"])
            target = src["target"]
            donor = src["donors"]
        for mode in ("vision",*ARMS):
            folder = locate(root,task,mode,seed,"full")
            with np.load(folder/"val.npz") as z:
                np.testing.assert_array_equal(target,z["target"])
                np.testing.assert_array_equal(ids,z["ids"])
                store["fm/"+mode].append(episode_sum(z["native"],target,starts))
        for cell in (*CELLS,"act01"):
            base = root/"policy"/cell if cell=="act01" else root/"policy/sensor01"/cell
            path = base/task
            is_act = cell=="act01"
            label = None if is_act else encoder(path,task,cell,seed,split,cache,orders,ledger)
            for mode in (("act_tactile",) if is_act else ARMS):
                folder = path/f"{mode}_s{seed}"
                metrics = predictions(folder,task,mode,seed,root,split,cache,order,signatures,label,ledger)
                with np.load(folder/"val.npz") as f:
                    np.testing.assert_array_equal(ids,f["ids"])
                    np.testing.assert_array_equal(target,f["target"])
                    if not is_act:
                        np.testing.assert_array_equal(donor,f["donors"])
                    for key in (("native",) if is_act else cases(mode)):
                        pred = f[key]
                        require(pred.shape==target.shape if is_act else pred.shape==(4,*target.shape),
                                "wrong sample count")
                        sse = episode_sum(pred,target,starts)
                        np.testing.assert_allclose(pooled(sse,sizes),
                            [metrics[key]["joint"]["chunk"]*1000,metrics[key]["gripper"]["chunk"]],
                            rtol=1e-8,atol=1e-10)
                        if key in ("native","touch","query_only","direct_only"):
                            k = "act_tactile" if is_act else f"{cell}/{mode}/{key}"
                            store[k].append(sse)
        print("verified",task,seed,flush=True)
    result = dict(windows=len(ids),episodes=len(sizes),split_sha256=split)
    for index,key in enumerate(("joint_mrad","gripper")):
        v = {k:np.asarray(x)[:,index] for k,x in store.items()}
        native = lambda c,m:v[f"{c}/{m}/native"]
        cells = {c:{} for c in CELLS}
        for c in CELLS:
            for m in ARMS:
                cells[c][m] = sampler.summary(native(c,m))
                cells[c][m]["touch_cost"] = sampler.difference(v[f"{c}/{m}/touch"],native(c,m))
                if m=="hybrid":
                    for case in ("query_only","direct_only"):
                        cells[c][m][case] = sampler.difference(v[f"{c}/{m}/{case}"],native(c,m))
            cells[c]["query_minus_parallel"] = sampler.difference(native(c,"query"),native(c,"parallel"))
        terms = {m:effects(sampler,{c:[(1,native(c,m))] for c in CELLS}) for m in ARMS}
        terms["query_minus_parallel"] = effects(sampler,
                            {c:[(1,native(c,"query")),(-1,native(c,"parallel"))] for c in CELLS})
        terms["query_touch_cost"] = effects(sampler,
                            {c:[(1,v[f"{c}/query/touch"]),(-1,native(c,"query"))] for c in CELLS})
        result[key] = dict(cells=cells,effects=terms,act_tactile=sampler.summary(v["act_tactile"]),
            fm_minus_act={m:sampler.difference(v["fm/"+m],v["act_tactile"]) for m in ("vision",*ARMS)})
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a = p.parse_args()
    ledger = {}
    tasks = {task:report(a.root,task,ledger) for task in TASKS}
    require(len(ledger)==204,"missing checksums")
    a.out.mkdir(parents=True,exist_ok=False)
    save_json(a.out/"provenance.json",ledger)
    save_json(a.out/"comparisons.json",dict(tasks=tasks,n_runs=dict(ae=48,policy=144,act_tactile=12),
          inference="Native zero-latent ACT and mean loss over four stochastic FM draws",
          resampling="10000 paired validation episode draws, 3 fixed train seeds, pooled MSE then root",
          effects="Arithmetic averages of cell RMSEs. Interaction is (T1-T0)-(W1-W0).",
          uncertainty="Exploratory paired percentile intervals. No multiple comparison correction."))
    print("VERIFIED",len(ledger),flush=True)


if __name__=="__main__":
    main()
