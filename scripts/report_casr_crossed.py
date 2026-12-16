"""Aggregate pre-registered handoff and retrieval effects over geometry groups."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from action_diagnostics import save_json
from casr_crossed_data import STEPS, read_features
from openvitac_fm import scores, sha
from train_casr_crossed import CASES, SITES, MODES, CONTROLS, SEEDS, first_score, direction, trial_plan


def crossed_interval(m, seed=142):
    """Descriptive only. Geometry and training seed are the resampling units."""
    rng = np.random.default_rng(seed)
    si = rng.integers(m.shape[0],size=(2000,m.shape[0],1))
    gi = rng.integers(m.shape[1],size=(2000,1,m.shape[1]))
    boot = m[si,gi].mean((1,2))
    return dict(mean=float(m.mean()),by_seed=m.mean(1).tolist(),by_geometry=m.mean(0).tolist(),
                crossed_ci95=np.quantile(boot,[.025,.975]).tolist())


def verified_run(base, spec, bank, site, mode, seed, objective):
    path = base/f"{site}_{mode}_s{seed}"
    manifest = json.loads((path/"manifest.json").read_text())
    expected = trial_plan(spec,base/"cache",site,mode,seed,False,objective)
    if any(manifest[key] != val for key,val in expected.items()):
        raise ValueError(f"unmatched protocol at {path}")
    done = json.loads((path/"completed.json").read_text())
    for k in ("manifest.json","policy.pt","eval_val.json","metrics_dim.json","val.npz"):
        if sha(path/k) != done["sha256"][k]:
            raise ValueError(f"corrupted {path}/{k}")
    with np.load(path/"val.npz",allow_pickle=False) as result:
        data = dict(result)
    test = bank["target"][spec["ntrain"]:]
    np.testing.assert_array_equal(data["future"],test)
    np.testing.assert_array_equal(data["target"],test[::STEPS])
    np.testing.assert_array_equal(data["native"],data["all_pred"][:,::STEPS])
    if mode in ("parallel","vision"):
        np.testing.assert_array_equal(data["native"],data["query"])
    if mode in ("query","vision"):
        np.testing.assert_array_equal(data["native"],data["residual"])
        np.testing.assert_array_equal(data["query"],data["touch"])
    report = json.loads((path/"eval_val.json").read_text())
    for case in CASES:
        rec = first_score(data[case],data["target"])
        for k,v in rec.items():
            np.testing.assert_allclose(report["first"][case][k],v)
    return data, manifest, done["sha256"]["policy.pt"]


def combine(runs, target):
    # Input samples have axes seed, draw, geometry*4, horizon, joint.
    opp = target[np.arange(len(target)) ^ 2]
    mse, outputs = {}, {}
    for k in CASES:
        p = np.stack([r[k] for r in runs]).astype("d")
        if not np.isfinite(p).all():
            raise ValueError("invalid generation")
        per_trial = np.square(p[...,:7]-target[...,:7]).mean((-2,-1))*1e6
        mse[k] = per_trial.reshape(len(runs),p.shape[1],-1,4).mean((1,3))
        pred = direction(p,target,opp).reshape(len(runs),p.shape[1],-1,2,2)
        hit = pred>0
        outputs[k] = dict(rmse_mrad=float(np.sqrt(mse[k].mean())),
                          by_seed_rmse=np.sqrt(mse[k].mean(1)).tolist(),
                          correct=float(hit.mean()), correct_by_seed=hit.mean((1,2,3,4)).tolist(),
                          correct_by_geometry=hit.mean((0,1,3,4)).tolist(),
                          both_layouts=float(hit.all(3).mean()), all_four=float(hit.all((3,4)).mean()),
                          projection=float(pred.mean()), excess=crossed_interval(mse[k]-mse["native"]))
    return outputs,mse["native"]


def summarize(base,objective,controls=False):
    spec,bank = read_features(base/"cache",False)
    groups = spec["split"]["val"]
    target = bank["target"][spec["ntrain"]:]
    first = target[::STEPS]
    ref = first[np.arange(len(first))^2]
    midpoint = scores((first+ref)/2,first)["joint"]["chunk"]*1e3
    runs,mean_err,params,devices,hashes = {},{},{},{},{}
    for site in SITES:
        for mode in MODES + (CONTROLS if controls and site=="input" else ()):
            name = f"{site}_{mode}"
            rows = []
            for seed in SEEDS:
                data,m,ck = verified_run(base,spec,bank,site,mode,seed,objective)
                rows.append(data)
                params.setdefault(name,[]).append(m["params"])
                devices.setdefault(seed,set()).add(m["device"])
                hashes[f"{name}_s{seed}"] = ck
            metrics,mean_err[name] = combine(rows,first)
            allscore = scores(np.concatenate([r["all_pred"] for r in rows]),target)
            runs[name] = dict(first=metrics,all_joint_mrad=allscore["joint"]["chunk"]*1000,
                              all_grip_fraction=allscore["gripper"]["chunk"])
    if len(set(sum(params.values(),[]))) != 1 or any(len(v)!=1 for v in devices.values()):
        raise ValueError("unpaired architecture or training device")
    contrast = {}
    for site in SITES:
        contrast[site+"_parallel_minus_hybrid"] = crossed_interval(
            mean_err[site+"_parallel"] - mean_err[site+"_hybrid"])
    for mode in MODES:
        contrast[mode+"_input_minus_block1"] = crossed_interval(
            mean_err["input_"+mode] - mean_err["block1_"+mode])
    if controls:
        for mode in ("vision","parallel"):
            contrast["input_"+mode+"_minus_query"] = crossed_interval(
                mean_err["input_"+mode] - mean_err["input_query"])
    return dict(objective=objective,groups=groups,params=params["input_parallel"][0],
                devices={k:sorted(v) for k,v in devices.items()},seeds=SEEDS,checkpoints=hashes,
                first_reference="paired expert midpoint, uses future commands for scale only",
                first_reference_mrad=midpoint,arms=runs,contrasts_mrad2=contrast,
                effects="swap minus native, mrad^2. The 3 geometries are the independent validation units.",
                interpretation="Descriptive paired uncertainty. Repeated noise draws are not new scenes.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base",type=Path,required=True)
    parser.add_argument("--objective",default="fm")
    parser.add_argument("--controls",action="store_true",help="include vision and query controls at input")
    a = parser.parse_args()
    summary = summarize(a.base,a.objective,a.controls)
    save_json(a.base/"summary.json",summary)
    for key,arm in summary["arms"].items():
        first = arm["first"]
        print(key, "first mrad",round(first["native"]["rmse_mrad"],3),
              "correct",round(first["native"]["correct"],3),
              "both",round(first["native"]["both_layouts"],3),
              "interventions", {k:round(first[k]["excess"]["mean"],2) for k in CASES[1:]})
