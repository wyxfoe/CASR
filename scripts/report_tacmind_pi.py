"""Pair native pi0.5 checkpoints to immutable FM and ACT development predictions."""
from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from action_diagnostics import save_json
from openvitac_fm import ROOT,digest,scores
from report_tacmind import Paired,catalogue,episode_sum,locate
from tacmind_features import TASKS,MODES
from tacmind_rollout import checksum,read,require
from train_tacmind_pi import BASE,TOKENIZER,UPSTREAM

CKPT = "checkpoints/tacmind/run/8000/"
WEIGHTS = CKPT+"model.safetensors"
STATS = CKPT+"assets/tacmind/norm_stats.json"


def pi_record(path,task,seed,split,nt,nv):
    m = read(path/"manifest.json")
    cfg = m["config"]
    done = read(path/"completed.json")
    expected = dict(seed=seed,task=task,steps=8000,batch=32,warmup=800,peak_lr=5e-5,
                    horizon=16,action_offset=0,executed=4,joint_action_mode="relative",draws=4,
                    model=dict(pi05=True,discrete_state_input=True),gripper="absolute",
                    sampler="native Euler 10",pretrained_sha256=BASE,tokenizer=TOKENIZER)
    require(all(cfg.get(k)==v for k,v in expected.items()) and cfg["prompt"].strip()
            and digest(cfg)==m["config_sha256"] and m["upstream"]==UPSTREAM
            and m["source"]==checksum(ROOT/"scripts/train_tacmind_pi.py") and not m["smoke"]
            and m["seed"]==seed and m["params"]==3616757520 and m["split_sha256"]==split
            and (m["train"],m["val"],m["unique_train"],m["unique_val"])==(nt,nv,80,10),
            f"unexpected pi0.5 setup at {path}")
    files = done["sha256"]
    require(set(files)=={"manifest.json","metrics_dim.json","eval_val.json","val.npz",WEIGHTS,STATS}
            and 0<done["train_seconds"]<=done["seconds"],"missing checkpoint evidence")
    # Large weights stay on the isolated worker. Compare a second digest made after training.
    verified = (path/"weights.sha256").read_text().strip()
    require(verified==files[WEIGHTS] and len(verified)==64 and verified!=BASE,"invalid checkpoint")
    for name,h in files.items():
        if name!=WEIGHTS:
            require(checksum(path/name)==h,f"modified {path/name}")
    return dict(weights=verified,training_seconds=done["train_seconds"],peak_mib=done["peak_mib"],
                git=m["git"],manifest=files["manifest.json"],predictions=files["val.npz"],
                normalization=files[STATS],instruction=cfg["prompt"])


def report(root,task,ledger):
    table,train,val,ids = catalogue(root,task)
    sizes = np.array(list(val.values()))
    starts = sizes.cumsum()-sizes
    split = table["split_sha256"]
    sampler = Paired(sizes)
    errors = defaultdict(list)
    fixed = None
    for seed in range(3):
        name = "pi12dev" if seed and task.startswith("recog/") else "pi01dev"
        path = root/"policy"/name/task/f"pi05_s{seed}"
        entry = pi_record(path,task,seed,split,sum(train.values()),len(ids))
        pair = entry["instruction"],entry["normalization"]
        fixed = fixed or pair
        require(fixed==pair,"training-only stats or instruction changed")
        ledger[str(path.relative_to(root))] = entry
        paths = {mode:locate(root,task,mode,seed,"full") for mode in (*MODES,"loop")}
        paths["act_tactile"] = root/"policy/act01"/task/f"act_tactile_s{seed}"
        paths["pi05"] = path
        with np.load(paths["vision"]/"val.npz") as z:
            target = z["target"]
            for key in ("ridge","hold_state"):
                errors[key].append(episode_sum(z[key],target,starts))
        for mode,folder in paths.items():
            files = read(folder/"completed.json")["sha256"]
            require(checksum(folder/"val.npz")==files["val.npz"],"changed predictions")
            with np.load(folder/"val.npz") as z:
                np.testing.assert_array_equal(z["ids"],ids)
                np.testing.assert_array_equal(z["target"],target)
                pred = z["native"]
                expected = target.shape if mode=="act_tactile" else (4,*target.shape)
                require(pred.shape==expected,"wrong number of draws")
                if mode=="pi05":
                    actual = scores(pred,target)["per_dim"]
                    for key in ("eval_val.json","metrics_dim.json"):
                        observed = read(folder/key)["native"]
                        np.testing.assert_allclose(actual,observed["per_dim"] if key.startswith("eval") else observed,
                                                   atol=1e-11,rtol=1e-9)
                errors[mode].append(episode_sum(pred,target,starts))
        print("verified",task,seed,flush=True)
    result = dict(train=sum(train.values()),windows=len(ids),episodes=len(val),split_sha256=split)
    for i,unit in enumerate(("joint_mrad","gripper")):
        v = {k:np.asarray(values)[:,i] for k,values in errors.items()}
        result[unit] = dict(models={k:sampler.summary(x) for k,x in v.items()},
            minus_pi05={k:sampler.difference(x,v["pi05"]) for k,x in v.items() if k!="pi05"})
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--tasks",choices=TASKS,nargs="+",default=TASKS)
    a = p.parse_args()
    ledger = {}
    tasks = {task:report(a.root,task,ledger) for task in a.tasks}
    require(len(ledger)==3*len(a.tasks)==len({x["weights"] for x in ledger.values()}),"missing fits")
    if a.out.exists():
        raise FileExistsError(a.out)
    save_json(a.out,dict(tasks=tasks,provenance=ledger,
        scope="Development only, 80 train and 10 validation episodes. No online success claims.",
        budget="8000 updates. pi0.5 batch 32, FM and ACT Tactile 128. No compute matching.",
        inputs="pi0.5 sees two current RGB views, state and text. No touch. FM has temporal context.",
        sampling="Four noise draws for FM and pi0.5. ACT Tactile uses zero latent.",
        resampling="10000 paired episode resamples. Training seeds fixed. Exploratory 95% intervals."))
    print("VERIFIED",len(ledger))


if __name__=="__main__":
    main()
