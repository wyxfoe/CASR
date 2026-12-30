"""Create the finite signed development grid. No scheduler or device access."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import io
import json
from pathlib import Path


BASE = "eddabf03b99f8eba69bd7be12748fd06ea456a00"
TM = "recog07"
UNI = "univtac_grasp_classify"
FR3 = ("cap","draw","dispense","gauze")
MODES = ("V","D","SS","SD","IS","Full","NF","NH","DPX","POS")
TASKS = {TM: MODES, UNI: ("V","D","Full","NF"), **{t: ("V","D","IS","Full") for t in FR3}}
TRAIN = {TM: (20933,2318), UNI: (515,None), "cap": (32255,4057), "draw": (22489,2890),
         "dispense": (13201,1735), "gauze": (11137,1321)}
SEEDS = (0,1,2)
ARCH = "adaptive_v1"


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


def encoded(d):
    return (json.dumps(d,ensure_ascii=False,sort_keys=True,allow_nan=False,indent=2)+"\n").encode()


def digest(d):
    return hashlib.sha256(encoded(d)).hexdigest()


def emit(path, b):
    if path.exists():
        if path.read_bytes() != b:
            raise FileExistsError(path)
        return
    with path.open("xb") as f:
        f.write(b)


def read(p):
    return json.loads(Path(p).read_text())


def require(ok, why):
    if not ok:
        raise ValueError(why)


def protocol(run, scenes, brief):
    return dict(run_id=run, start_revision=BASE, prompt_sha256=brief, scene_digest=digest(scenes),
                scope="development only, no test or robot", architecture=ARCH,
                formula="C + gf*F + valid*gh*R; independent sigmoid gates; one additive delta on block 1",
                ablations=dict(V="no touch", D="direct only", SS="shared static", SD="shared dynamic",
                    IS="independent static", Full="independent dynamic", NF="no F or E",
                    NH="independent frame repeated, no earlier visual data, same valid mask",
                    DPX="R0 + gq*U instead of modulating Q", POS="fixed sinusoidal action index in gates"),
                past_offsets=list(range(-31,0,2)), present_offsets=[0]*4,
                left_pad="first within segment; no valid past contributes exactly zero",
                touch_offsets=list(range(-31,1)), current_pool="FP32 preprojection mean",
                modalities="frozen V-JEPA2 and continuous AE, two fingers left then right",
                train_windows=TRAIN, task_modes=TASKS, seeds=SEEDS, steps=8000, batch=128,
                checkpoint="last", optimizer="fused AdamW", lr=.0002, weight_decay=.01,
                clip=1, warmup=250, cosine_floor=.05, precision="FP32 high, BF16 autocast during training",
                model_init="named matching to Full template, CPU seed s, verify tensors by SHA256",
                randomness=dict(train="CUDA seed s+1000/2000/3000 index/eps/tau",
                                val="draws 0..3 native window_seed",rollout="draw 0 keyed per scene at t"),
                horizon=16, midpoint_steps=10, probes=[0,250,1000,4000,8000],
                probe_windows="four equally spaced training trajectories at 1/4 and 3/4, positive history",
                probe_taus=[.1,.5,.9], probe_noise="native draw 0 per training window",
                native=dict(recog07="9D state, label t..t+15, 20 Hz, execute 4, max 552",
                            univtac="8D, q[t+1:t+17], scale 0.04 m, 60 Hz, execute 8, max 300",
                            fr3="8D, A[t+1:t+17], segmented dit02"),
                hardware="one job/UUID, H200 training and inference; verified RTX native simulation only",
                failure_rule="retain all official outcomes, restore only incomplete attempts after review",
                primary="T2 Full - DPX official success", secondary=["Full-D","Full-V","Full-IS","SD-SS",
                    "Full-SD","IS-SS","Full-NH","Full-NF","Full-POS","(Full-IS)-(SD-SS)"],
                inference_gate="native preflight, max Recog arm .005 rad and gripper .05, no relaxation",
                eligibility="Full and D s0 checked on a shared first scene; F1 validate seed zero quartets",
                limit_train=90, limit_rollouts=660,
                strict="equal recorded physical reset, joints, object and goal poses, align quaternion signs",
                descriptive="retain all, report strict subset separately; paired by training seed within scene",
                duplicate="same nominal XY within 0.1 mm, retain and flag, do not replace",
                uncertainty="paired scene cluster percentile interval 95%, 10000 resamples seed 20261229",
                t2_namespace="nominal generator, 9100..9114 in fixed order", t2_slot_counts=scenes["t2_target_slots"])


def make_plans(p, scenes):
    sig = digest(p)
    train, rollouts = [], []
    for seed in SEEDS:
        for task, modes in TASKS.items():
            for mode in modes:
                key = dict(run_id=p["run_id"],task=task,mode=mode,train_seed=seed)
                train.append(dict(**key,scene_id="",config_hash=digest([sig,key]),
                                  queue="T1" if task==TM else "U1" if task==UNI else "F1",
                                  steps=8000,batch=128,attempt=1))
    by = {(k["task"],k["mode"],k["train_seed"]): k for k in train}
    require(len(by)==len(train)==90, "training grid")
    for task, ids, order in ((TM,[r["scene"] for r in scenes["scenes"]],
                              ("Full","D","DPX","V","SS","SD","IS","NF","NH","POS")),
                             (UNI,[8801,8800,8802,8803,8804],("Full","D","V","NF"))):
        require(set(order)==set(TASKS[task]), "incomplete modes")
        # A cyclic Latin order per scene. Phased release preserves the two counted pilot keys.
        for i,scene in enumerate(ids):
            for j in range(3):
                s = (i+j)%3
                k = (i + s * (len(order)//3)) % len(order)
                for mode in order[k:]+order[:k]:
                    target = by[task,mode,s]
                    row = {f:target[f] for f in ("run_id","task","mode","train_seed","attempt")}
                    row.update(scene_id=scene,queue="U1" if task==UNI else ("T1" if i<5 else "T2"),
                               config_hash=digest([target["config_hash"],scene]),
                               order=len(rollouts),train_hash=target["config_hash"])
                    rollouts.append(row)
    counts = Counter(r["queue"] for r in rollouts)
    require(counts==dict(T1=150,T2=450,U1=60), "invalid native counts")
    require(len({(r["task"],r["mode"],r["train_seed"],r["scene_id"]) for r in rollouts}) == 660,
            "duplicate rollout")
    return train,rollouts


def tabulate(rows):
    f = io.StringIO()
    w = csv.DictWriter(f,fieldnames=rows[0],lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return f.getvalue().encode()


def freeze(run):
    c = Path(run)/"control"
    scenes = read(c/"scenes.json")
    require([r["scene"] for r in scenes["scenes"]]==list(range(9000,9005))+list(range(9100,9115))
            and not any(r["duplicate_of"] for r in scenes["scenes"]) and scenes["nominal"]
            and scenes["indexed_demonstrations"]==100 and scenes["environment_resets"]==0,
            "verify the exact development registry first")
    p = protocol(Path(run).name,scenes,sha(c/"brief.md"))
    train, rollout = make_plans(p,scenes)
    emit(c/"protocol.json",encoded(p))
    for kind, rows in (("train_plan", train),("rollout_plan",rollout)):
        emit(c/(kind+".csv"),tabulate(rows))
    signature = {k:sha(c/k) for k in ("protocol.json","scenes.json","train_plan.csv","rollout_plan.csv")}
    emit(c/"frozen.json",encoded(signature))
    print(digest(signature), len(train),len(rollout))


def authorize(run, task, mode, seed, scene=None):
    c = Path(run)/"control"
    if c.parent.name.startswith("table3_direct_temporal_") or mode in ("D_SHORT","D_CUR"):
        from scripts.casr_direct_temporal.protocol import check
        check(c, task, mode, seed, scene)
    elif c.parent.name.startswith("st44_45_"):
        from scripts.casr_st.protocol import check
        check(c, task, mode, seed, scene)
    stamp = read(c/"frozen.json")
    require(all(sha(c/k)==v for k,v in stamp.items()) and read(c/"protocol.json")["run_id"]==Path(run).name,
            "changed signed plan")
    file = "train_plan.csv" if scene is None else "rollout_plan.csv"
    with (c/file).open() as f:
        matches = [r for r in csv.DictReader(f) if
                   (r["task"],r["mode"],int(r["train_seed"]),r["scene_id"]) ==
                   (task,mode,seed,"" if scene is None else str(scene))]
    require(len(matches)==1,"unassigned key")
    return matches[0]


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--run",type=Path,required=True)
    freeze(parser.parse_args().run)

