"""Audit the M03 handoff traces and estimate paired displacement at the geometry level."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from casr_crossed_data import visible
from collect_casr_challenge import GROUPS,protocol
from openvitac_policy import sim_targets
from openvitac_transfer import EXEC,REPLANS,result_metrics
from tacmind_rollout import checksum,read,require
from takeover_casr import ARMS,MODES,swap_inputs
from action_diagnostics import save_json

MEASURES = ("first_prefix_mm","signed_object_y_mm","distance_reduction_mm","min_height_mm")


def trial(folder,expert,group,layout,mass,arm):
    d = folder/group/f"l{layout}_m{mass}_{arm}"
    r = read(d/"result.json")
    verify_id = (r["group"],r["layout"],r["mass"],r["arm"])
    require(verify_id==(group,layout,mass,arm) and r["learned_setpoints"]==48
            and checksum(d/"trace.npz")==r["sha256"],"wrong rollout")
    require(r["model"]==("query" if arm.startswith("query_") else arm),"wrong policy")
    shapes = dict(objects=(97,3),states=(97,8),ee=(97,3),targets=(48,8),chunks=(6,16,8),
                  video=(4,2,256,256,3),memory=(4,2,256,256,3),
                  tactile=(6,32,2,28,16),inputs=(6,32,2,28,16),goal=(3,))
    with np.load(d/"trace.npz") as f:
        x = dict(f)
    require(set(x)==set(shapes) and all(x[k].shape==s and np.isfinite(x[k]).all()
             for k,s in shapes.items()),"missing frames, outputs or setpoints")
    rgb,touch = swap_inputs(expert,group,layout,mass,arm,x["video"])
    np.testing.assert_array_equal(x["memory"],rgb)
    expected = x["tactile"].copy()
    if touch is not None:
        expected[0] = touch
    np.testing.assert_array_equal(x["inputs"],expected)
    np.testing.assert_array_equal(x["targets"],sim_targets(x["chunks"][:,:EXEC].reshape(-1,8)))
    seen = visible(x["video"],layout)
    rendered = visible(x["memory"],layout ^ int(arm=="query_other_layout"))
    sign = 1 if mass!=layout else -1
    xyz = x["objects"]
    require(np.sign(x["goal"][1]-xyz[0,1])==sign,"mismatched direction")
    checks = result_metrics(xyz,x["ee"],x["goal"])
    checks["min_height_mm"] = 1000*xyz[:,2].min()
    checks["first_prefix_mm"] = 1000*sign*(xyz[2*EXEC,1]-xyz[0,1])
    for k,v in checks.items():
        np.testing.assert_allclose(v,r[k],atol=1e-6,rtol=1e-6)
    return dict(group=group,layout=layout,mass=mass,arm=arm,seconds=r["seconds"],
                **{k:float(checks[k]) for k in MEASURES},trace_sha256=r["sha256"],
                observation_visible=seen,memory_visible=rendered,
                retained=bool(checks["min_height_mm"]>=20))


def paired(x,y):
    """One sample per geometry. Reuse mass and layout in each paired contrast."""
    require(x.shape==y.shape and x.ndim==3 and x.shape[1:]==(2,2),"unpaired factorial")
    by = (x-y).mean((1,2))
    draws = np.random.default_rng(1222).choice(by,size=(10000,len(by)))
    return dict(mean=float(by.mean()),interval=np.percentile(draws.mean(1),[2.5,97.5]).tolist(),
                by_geometry=by.tolist())


def paired_counts(values):
    x = np.asarray(values)
    require(x.ndim==3 and x.shape[1:]==(2,2),"expected geometry x layout x mass")
    return dict(episodes=int(x.sum()),both_layouts=int(x.all(axis=1).sum()),
                all_four=int(x.all(axis=(1,2)).sum()))


def aggregate(rows,groups):
    arrays,summary = {},{}
    for arm in ARMS:
        selected = [r for r in rows if r["arm"]==arm]
        require([(r["group"],r["layout"],r["mass"]) for r in selected]==
                [(g,l,m) for g in groups for l in range(2) for m in range(2)],"incomplete cohort")
        x = arrays[arm] = {k:np.asarray([r[k] for r in selected]).reshape(-1,2,2)
                           for k in (*MEASURES,"retained","memory_visible","observation_visible")}
        advance = x["signed_object_y_mm"]
        summary[arm] = dict(n=len(selected),mean={k:float(x[k].mean()) for k in MEASURES},
              visible=int(x["observation_visible"].sum()),usable_memory=int(x["memory_visible"].sum()),
              retained=int(x["retained"].sum()),min_height_mm=float(x["min_height_mm"].min()),
              direction=paired_counts(advance>0),first_direction=paired_counts(x["first_prefix_mm"]>0),
              carry_10mm=paired_counts((advance>10)&x["retained"]),nearer=paired_counts(x["distance_reduction_mm"]>0))
    contrasts = {"query minus "+other:{k:paired(arrays["query"][k],arrays[other][k]) for k in MEASURES}
                 for other in ARMS if other!="query"}
    return dict(groups=list(groups),independent_geometries=len(groups),episodes=len(rows),
                pairs_per_arm=2*len(groups),summary=summary,contrasts=contrasts)

def report(cohort,preview):
    folder,expert = cohort/"takeover",cohort/"expert"
    manifest = read(folder/"manifest.json")
    offline = read(cohort/"offline01/complete.json")
    plan = read(cohort/"offline01/plan.json")
    source = Path(__file__).parent
    require(manifest["challenge"]==protocol() and manifest["arms"]==list(ARMS)
            and manifest["weights"]=={m:offline["models"][m+"_s0"] for m in MODES}
            and manifest["donor_sha256"]==checksum(expert/"complete.json")
            and manifest["seed"]==manifest["draw"]==0 and manifest["prefix"]==510
            and manifest["execute"]==EXEC==8 and manifest["replans"]==REPLANS==6,
            "changed checkpoint, protocol or donor files")
    require(all(checksum(source/name)==h for name,h in manifest["source"].items()),
            "takeover source mismatch")
    require(offline["plan"]==checksum(cohort/"offline01/plan.json")
            and all(checksum(expert/k)==v for k,v in plan["data"].items())
            and len(plan["data"])==len(GROUPS)*4,"changed source demonstration")
    if preview:
        groups = [g for g in GROUPS if len(list((folder/g).glob("*/result.json")))==4*len(ARMS)]
        require(bool(groups),"no complete geometry")
    else:
        groups = list(GROUPS)
        stamp = read(folder/"complete.json")
        require(stamp["manifest"]==checksum(folder/"manifest.json")
                and len(stamp["reports"])==len(groups)*4*len(ARMS)
                and stamp["reports"]=={str(p.relative_to(folder)):checksum(p)
                                        for p in folder.glob("g*/*/result.json")},"unverified report set")
    rows = [trial(folder,expert,g,l,m,a) for g in groups
            for l in (0,1) for m in (0,1) for a in ARMS]
    result = aggregate(rows,groups)
    result.update(traces=rows,manifest=manifest,preview=preview,
                  protocol="Single training seed and draw. 0.8 s after scripted lift. No release score.",
                  resampling="10000 paired geometry bootstrap draws, fixed weights and noise",
                  exclusions="All executed episodes retained. Both visibility checks are reported.")
    if not preview:
        result["source_sha256"] = checksum(folder/"complete.json")
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cohort",type=Path,required=True)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--preview",action="store_true")
    g.add_argument("--out",type=Path)
    args = p.parse_args()
    result = report(args.cohort,args.preview)
    for arm,v in result["summary"].items():
        print(arm,v["n"],v["usable_memory"],v["direction"],v["mean"]["signed_object_y_mm"])
    if not args.preview:
        save_json(args.out,result)


if __name__=="__main__":
    main()
