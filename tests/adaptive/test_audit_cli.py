"""End-to-end audit of a synthetic signed grid and one numeric U1 rollout."""
import csv
import hashlib
import json
import math

import numpy as np
import pytest

from adaptive_audit.__main__ import main
from adaptive_audit.capacity import tensor_sizes
from adaptive_audit.core import (MODES, OBJECTS, PLAN_FILES, PROBES, SCENES, SECONDARY, TM, UNI,
                                 array_sha, digest, read_plan, sha)
from adaptive_audit.rollouts import noise_sample

PIN = "a"*64


def save(p, obj):
    p.parent.mkdir(exist_ok=True, parents=True)
    p.write_text(json.dumps(obj, indent=2, sort_keys=True)+"\n")


def write_csv(path, rows):
    with path.open("w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def freeze(run):
    control = run/"control"
    base = [[0, 0], [.04, 0], [.08, 0], [.12, 0]]
    scenes = []
    for i, scene in enumerate([*SCENES["T1"], *SCENES["T2"]]):
        slots = [1, 0, 2] if scene < 9108 else [0, 1, 2]
        poses = {name: dict(position=[base[k][0], .001*i, 0.])
                 for name, k in zip(OBJECTS, slots+[3])}
        scenes.append(dict(scene=scene, group="T1" if scene < 9100 else "T2", poses=poses, slots=slots,
                           target_slot=slots[1], duplicate_of=[], permutation="".join(map(str, slots))))
    registry = dict(scenes=scenes, task=TM, object_order=OBJECTS, nominal=True, t2_target_slots=[8, 7, 0],
                    duplicate_linf_m=.0001, base_xy_m=base)
    protocol = dict(run_id=run.name, task_modes=MODES, steps=8000, batch=128, horizon=16, seeds=[0, 1, 2],
                    scope="development only, no test or robot", probes=PROBES, probe_taus=[.1, .5, .9],
                    optimizer="fused AdamW", architecture="adaptive_v1", lr=.0002, weight_decay=.01, warmup=250,
                    cosine_floor=.05, clip=1, secondary=list(SECONDARY), train_windows={UNI: [515, None]},
                    checkpoint="last", midpoint_steps=10, present_offsets=[0]*4, past_offsets=list(range(-31, 0, 2)),
                    touch_offsets=list(range(-31, 1)), primary="T2 Full - DPX official success",
                    strict="equal recorded physical reset, joints, object and goal poses, align quaternion signs",
                    limit_train=90, limit_rollouts=660, t2_slot_counts=[8, 7, 0],
                    uncertainty="paired scene cluster percentile interval 95%, 10000 resamples seed 20261229",
                    scene_digest=digest(registry))
    save(control/"protocol.json", protocol)
    save(control/"scenes.json", registry)
    jobs = []
    for task, modes in MODES.items():
        for seed in range(3):
            for mode in modes:
                key = dict(task=task, run_id=run.name, mode=mode, train_seed=seed)
                jobs.append(dict(**key, steps=8000, batch=128, attempt=1, scene_id="",
                                 config_hash=digest([digest(protocol), key]),
                                 queue={UNI: "U1", TM: "T1"}.get(task, "F1")))
    write_csv(control/"train_plan.csv", jobs)
    rollout = []
    for queue, scenes in SCENES.items():
        task = UNI if queue == "U1" else TM
        modes = ["Full", "D"]+[m for m in MODES[task] if m not in ("Full", "D")]
        for scene in ([8801, 8800, 8802, 8803, 8804] if queue == "U1" else scenes):
            for seed in range(3):
                for mode in modes:
                    key = dict(task=task, run_id=run.name, mode=mode, train_seed=seed)
                    parent = digest([digest(protocol), key])
                    rollout.append(dict(**key, scene_id=scene, queue=queue, attempt=1, order=len(rollout),
                                        train_hash=parent, config_hash=digest([parent, scene])))
    write_csv(control/"rollout_plan.csv", rollout)
    save(control/"frozen.json", {f: sha(control/f) for f in PLAN_FILES})
    return read_plan(run)


def training(run, plan):
    f = run/"train"/UNI/"Full_s0"
    row = plan.train[UNI, "Full", 0]
    sizes = tensor_sizes(UNI, "Full")
    total = sum(sizes.values())
    init = {k: hashlib.sha256(bytes(4*n)).hexdigest() if k.startswith("casr.") else PIN
            for k, n in sizes.items()}
    doc = dict(task=UNI, mode="Full", seed=0, config_hash=row["config_hash"], git="rev", cache_sha256=PIN,
               params=total, trainable=total, train=515, val=2, init_sha256=digest(init), split_sha256=PIN,
               stats_sha256=dict.fromkeys(("cm", "cs", "ym", "ys"), PIN), steps=8000)
    save(f/"manifest.json", dict(**doc, run_id=run.name, batch=128, plan_key=row, source_sha256={"x": PIN},
         protocol_sha256=plan.hashes["protocol.json"], architecture="adaptive_v1", draws=4, horizon=16,
         midpoint=10, cond_dim=8, site="block1", observation="native", probe_steps=PROBES, probe_tau=[.1, .5, .9],
         optimizer="AdamW, fused, wd=.01, lr=2e-4, warmup=250, cosine floor .05, clip=1",
         precision="BF16 autocast train, FP32 high validation", device="fixture H200", torch="fixture", cuda="none",
         rng=[1000, 2000, 3000], init_tensors=init, probes=[], sensor_sha256=PIN))
    save(f/"eval_val.json", dict(windows=2, action_elements=4*2*16*8, draws=4, joint_rmse_mrad=0., gripper_rmse=0.))
    np.savez(f/"predictions.npz", ids=np.array([[83, 0], [13, 0]], dtype=np.int64),
             pred=np.zeros((4, 2, 16, 8), "f"), target=np.zeros((2, 16, 8), "f"))
    with (f/"train.jsonl").open("w") as out:
        for k in (1, *range(250, 8001, 250)):
            lr = .0002*min(k/250, 1)*(.525+.475*math.cos(math.pi*max(0, k-250)/7750))
            print(json.dumps(dict(step=k, lr=lr, grad=1., loss=.1, seconds=k, peak_bytes=2)), file=out)
    hashes = {p.name: sha(p) for p in f.iterdir()}
    hashes.update(dict.fromkeys(["model.pt", "resume.pt", "order.npy", *(f"probes/step{i}.json" for i in PROBES)], PIN))
    activity = {str(i): dict(n_active=total, connected=total, no_signal=[]) for i in (1, 2, 3, 250, 1000, 4000, 8000)}
    save(f/"completed.json", dict(**doc, seconds=8000., optimizer_steps=8000, windows=8000*128, states=len(sizes),
         streams=dict.fromkeys(["order", "noise", "tau"], PIN), activity=activity, sha256=hashes))


def episode(run):
    f = run/"rollout"/UNI/"Full_s0"/"8801"
    key = dict(task=UNI, mode="Full", seed=0, scene=8801, checkpoint_sha256=PIN, revision="rev")
    n = 16
    times = np.arange(n+1)
    pos = np.zeros((n+1, 7), "f")
    pos[:, 3] = 1.
    item, green = pos.copy(), pos.copy()
    item[:-1, 0] = .04
    item[-1, 2] = .015
    green[:, 1] = .1
    q = np.zeros((n+1, 9), "f")
    clock = np.column_stack((times, times))
    z = dict(q=q, item=item, ee=pos, orange=pos, green=green, physical=2*times, native_step=times,
             camera_frame=clock, camera_timestamp=clock/60, render_physical=2*times,
             success=times == n, wall_ns=times)
    save(f/"reset.json", dict(scene=8801, choice="rough", **{k: v[0].tolist() for k, v in z.items()}))
    ticks = np.array([0, 8])
    touch = np.maximum(0, ticks[:, None]+np.arange(-31, 1))
    hashes = np.asarray([[array_sha(q[t, :8]), PIN, PIN, array_sha(t)] for t in ticks], "S64")
    z.update(time=times/60, state=q[ticks, :8], t=ticks, predicted=np.zeros((2, 16, 8), "f"),
             target=np.zeros((16, 8), "f"), gates=np.full((2, 20, 16, 3), .5, "f"),
             noise=np.stack([noise_sample(UNI, 8801, t) for t in ticks]), compute_ms=np.ones(2),
             worker_ms=np.full(2, 3.), pack_ms=np.ones(2), client_ms=np.full(2, 2.), length=ticks,
             touch_idx=touch, rgb_idx=np.c_[touch[:, ::2], ticks], input_sha256=hashes)
    np.savez(f/"trajectory.npz", **z)
    outcome = dict(success=True, reason="success", steps=n)
    official = dict(**key, **outcome, physical=32, wall_ns=16)
    save(f/"official.json", official)
    tags = dict(choice="rough", goal="orange", replans=2)
    hashes = {p.name: sha(p) for p in f.iterdir()}
    hashes.update(dict.fromkeys(("rgb.zip", "worker.json", "claimed.json"), PIN))
    save(f/"result.json", dict(task="grasp_classify", policy="Full", train_seed=0, scene=8801, checkpoint=PIN,
         clock_hz=60, physical_hz=120, force=False, max_steps=300, prefix_start=0, files=hashes,
         contact_initialization="official pre_move", **tags, **outcome))
    hashes["result.json"] = sha(f/"result.json")
    save(f/"completed.json", dict(**official, **tags, hashes=hashes))
    score = run/"media"/UNI/"Full_s0"/"8801"/"score.json"
    rounding = 1000*abs(float(np.float32(.015))-.015)
    save(score, dict(**official, **tags, stage="success", first_pad="orange", first_pad_state=16,
         first_correct=True, wrong_then_success=False, final_goal_mm=rounding, min_goal_mm=rounding,
         strict_second=True, strict_all=True, joint=True, rewrite8_mrad=0., jump8_mrad=0., block2_mae_mrad=0.,
         all_mae_mrad=0., finger_mae_mm=0., max_rewrite_mrad=0., max_jump_mrad=0., peak_step_mae_mrad=0.,
         first_alarm_t=None, png_frames_per_stream=17, compute_ms_p50=1., compute_ms_p95=1.,
         compute_ms_over_window=0, worker_ms_p50=3., worker_ms_p95=3., worker_ms_over_window=0,
         trajectory_sha256=hashes["trajectory.npz"], completed_sha256=sha(f/"completed.json")))
    return score


def test_signed_partial_cli_and_tampering(tmp_path):
    run = tmp_path/"fixture"
    plan = freeze(run)
    training(run, plan)
    score = episode(run)

    def audit(name, *flags):
        return main(["--run", str(run), "--out", str(tmp_path/name), *flags])

    assert audit("a") == 0
    first = tmp_path/"a"/"audit.json"
    report = json.loads(first.read_bytes())
    for k, n in (("train", 90), ("rollout", 660)):
        assert report["counts"][k]["valid"] == 1 and report["counts"][k]["unfinished"] == n-1
    assert audit("b", "--require-complete", "--compare", str(tmp_path/"a")) == 2
    report["primary"][0]["delta_pp"] = 100
    save(first, report)
    assert audit("c", "--compare", str(tmp_path/"a")) == 1
    assert json.loads((tmp_path/"c"/"audit.json").read_bytes())["changed_tables"] == ["audit.json"]
    save(score, dict(json.loads(score.read_bytes()), first_correct=False))
    assert audit("d") == 1
    bad = json.loads((tmp_path/"d"/"audit.json").read_bytes())
    assert bad["counts"]["rollout"]["native_success"] == 1 and bad["counts"]["rollout"]["valid"] == 0
    score.rename(score.with_suffix(".pending"))
    assert audit("e") == 0
    missing = json.loads((tmp_path/"e"/"audit.json").read_bytes())
    assert missing["outputs"]["unscored_episodes.csv"]["rows"] == 1
    assert missing["counts"]["rollout"]["partial"] == 1
    with pytest.raises(ValueError, match="new directory"):
        audit("e")
    with pytest.raises(ValueError, match="source artifacts"):
        audit(str(run/"media"/"attempt"))
    with (run/"control"/"train_plan.csv").open("a") as f:
        f.write("\n")
    with pytest.raises(ValueError, match="frozen plan"):
        audit("f")
