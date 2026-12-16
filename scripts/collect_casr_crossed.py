"""Paired OpenViTac Weight episodes for a causal, pre-carry decision.

The two plate locations vary independently of object mass. The unselected
object always sits on the same side. The commands are the expert's actual
joint setpoints. Neither mass nor goal coordinates enter the policy input.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import runpy
import subprocess
import time

import numpy as np

from openvitac_transfer import ROOT, PREFIX, change_layout, observe, block_pose

VIDEO_TICKS = (228, 232, 236, 240)
HISTORY = 32
TRANSFER = 48
GROUPS = 30


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save_json(path, obj):
    with path.open("x") as f:
        json.dump(obj, f, indent=2, allow_nan=False)


def design():
    split = runpy.run_path(str(ROOT / "tacloop/splits.py"))["split_names"]
    groups = [f"g{i:02d}" for i in range(GROUPS)]
    return dict(zip(("train", "val", "test"), split(groups, seed=0)))


def geometry(group):
    rng = np.random.default_rng(73200 + int(group[1:]))
    return dict(x=float(rng.uniform(.374, .386)), y=float(rng.uniform(-.006, .006)),
                goal_x=float(rng.uniform(.442, .458)), spacing=float(rng.uniform(.073, .087)))


def paired_task(base, group, layout):
    geo = geometry(group)
    task = change_layout(base, bool(layout))
    plates = {"blue_plate", "yellow_plate"}
    actors = tuple(replace(a, pos=(geo["goal_x"], float(np.sign(a.pos[1])) * geo["spacing"],
                                     a.pos[2])) if a.id in plates else a for a in task.actors)

    def randomize(task, seed):
        # The official generator selects heavy for seed 0 and light for seed 1.
        spec = base.setup(seed=seed)
        if seed not in (0, 1) or spec.metadata["weight_label"] != ("heavy", "light")[seed]:
            raise ValueError("unexpected assignment")
        positions = {}
        for path, pose in spec.actor_poses.items():
            pos = ((geo["x"], geo["y"], .004) if path == spec.contact_object
                   else (.30, .25, .004))
            positions[path] = replace(pose, position=pos)
        return replace(spec, actor_poses=positions)
    return replace(task, actors=actors, randomizer=randomize)


def canonical(raw, order):
    q = np.asarray(raw, dtype="f")[order]
    if q.shape != (9,) or not np.isfinite(q).all():
        raise ValueError("invalid articulation")
    return np.append(q[:7], q[7:].mean()).astype("f")


def collect(env, task, seed, layout):
    start = time.monotonic()
    env.reset(seed=seed)
    expert = task.expert(task)
    names = tuple(env.scene.arm.joint_names)
    order = [names.index(joint) for joint in task.embodiment.arm.arm_joints]
    order += [names.index(joint) for joint in task.embodiment.gripper.joints]
    if sorted(order) != list(range(9)):
        raise ValueError("inconsistent joint mapping")
    video, rest, q, u, touch, obj, ee, ticks = [], [], [], [], [], [], [], []
    for tick in range(1, PREFIX + 2 * TRANSFER + 1):
        act = expert.step(env.scene)
        if act is None or (tick <= PREFIX and expert.steps.index >= 4):
            raise ValueError("carry phase misplaced")
        if tick == PREFIX and expert.steps.index != 3 or tick > PREFIX and expert.steps.index != 4:
            raise ValueError("unexpected expert boundary")
        obs = env.step(act).obs
        if tick in VIDEO_TICKS:
            _, rgb, pads = observe(obs)
            video.append(rgb)
            rest.append(pads)
        if tick >= PREFIX - 2 * (HISTORY - 1) and tick % 2 == 0:
            state, _, pads = observe(obs)
            if not np.allclose(canonical(obs.joint_pos, order), state, atol=1e-6):
                raise ValueError("state and joint names disagree")
            target = canonical(obs.raw.action, order)
            pos, source = block_pose(env, obs)
            if source != "tactile_object":
                raise ValueError("missing physical object pose")
            q.append(state)
            u.append(target)
            touch.append(pads)
            obj.append(pos)
            ee.append(obs.ee_pos)
            ticks.append(tick)
    plate = env.randomization.metadata["target_plate"]
    goal = np.asarray(env.scene.object_pose(plate)[0])
    sign = 1 if layout != seed else -1
    if sign != np.sign(goal[1]) or len(video) != 4 or len(q) != HISTORY + TRANSFER:
        raise ValueError("invalid scene geometry or sensor frame count")
    i = HISTORY - 1
    qc = dict(seconds=round(time.monotonic()-start, 2),
              height_mm=round(float(obj[i][2])*1000, 2),
              final_height_mm=round(float(obj[-1][2])*1000, 2),
              signed_carry_mm=round(sign*float(obj[-1][1]-obj[i][1])*1000, 2),
              grip_mm=round(float(q[i][7])*1000, 3),
              grip_target_mm=round(float(u[i][7])*1000, 3))
    arrays = dict(video=video, rest=rest, video_ticks=VIDEO_TICKS, state=q, target=u, touch=touch,
                  object_xyz=obj, ee=ee, ticks=ticks, goal=goal, layout=layout, mass=seed,
                  joint_names=names, order=order)
    return arrays, qc


def validate_pair(directory):
    """A pilot must establish that the reference decision actually changes."""
    for mass in (0, 1):
        pair = []
        for layout in (0, 1):
            with np.load(directory/f"l{layout}_m{mass}.npz", allow_pickle=False) as a:
                pair.append(dict(a))
        a, b = pair
        assert a["goal"][1] * b["goal"][1] < 0
        i = HISTORY-1
        diff = np.abs(a["state"][:i+1]-b["state"][:i+1]).max()
        rgb = np.abs(a["video"][:,0].astype(float)-b["video"][:,0]).mean()
        delta = np.sqrt(np.square(a["target"][i+1:i+17,:7]-b["target"][i+1:i+17,:7]).mean())
        print("PAIR", directory.name, mass, "prefix max", float(diff),
              "head mean pixel delta", round(rgb, 3), "target RMS mrad", float(delta)*1000,
              flush=True)
        if not (delta > .001 and rgb > .1):
            raise ValueError("layout did not change evidence and first action")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--groups", type=int, default=27, help="count in training then validation order")
    args = p.parse_args()
    splits = design()
    used = splits["train"] + splits["val"]
    if not 1 <= args.groups <= len(used):
        p.error("request training or validation scenes only")
    out = args.out.resolve()
    out.mkdir(exist_ok=True, parents=True)
    sources = [Path(__file__), ROOT/"scripts/openvitac_transfer.py", ROOT/"tacloop/splits.py"]
    plan = dict(splits=splits, geometry={g:geometry(g) for g in used},
                prefix=PREFIX, history=HISTORY, transfer=TRANSFER, video_ticks=list(VIDEO_TICKS),
                source={s.name:sha(s) for s in sources}, fps=60, seeds=["heavy","light"],
                target="canonical 7 joint and mean jaw commands, rad and m",
                git=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),
                openvitac=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip())
    manifest = out/"manifest.json"
    if manifest.exists():
        previous = json.loads(manifest.read_text())
        # The original launcher pinned the parent repository HEAD. Committing
        # the working tree need not invalidate the unchanged collection code.
        # Permit only the recorded v1 launcher and this resume-only revision.
        legacy = "201133e2b425a0dde8aa2719ac2713885e6936d8ea3ad99f2afbb630e427b2aa"
        comparable = dict(plan, git=previous["git"], source=dict(plan["source"]))
        name = Path(__file__).name
        if previous["source"][name] == legacy:
            original = subprocess.check_output(
                ["git","show","b7b3510:scripts/collect_casr_crossed.py"], cwd=ROOT)
            if hashlib.sha256(original).hexdigest() != legacy:
                raise ValueError("legacy source unavailable")
            def protocol(code):
                return code.split(b"def main():")[0]
            if protocol(original) != protocol(Path(__file__).read_bytes()):
                raise ValueError("collection protocol changed")
            comparable["source"][name] = legacy
        if comparable != previous:
            raise ValueError("new plan requires a new directory")
        immutable = out/f"resume_{plan['git'][:12]}_{plan['source'][name][:12]}.json"
        if previous != plan and not immutable.exists():
            save_json(immutable, plan)
    else:
        save_json(manifest, plan)
    import openvitac_sim as sim
    from openvitac_cli.runner import resolve_task
    base = resolve_task("weight_classification", sensor="gsmini")
    sim.require_tactile_worker(base.actors, tactile_worker=True)
    records = {}
    with sim.launch(dt=1/120) as cfg:
        for group in used[:args.groups]:
            directory = out/group
            directory.mkdir(exist_ok=True)
            for layout in (0, 1):
                task = paired_task(base, group, layout)
                with sim.Env(task, cfg, evaluate_success=False) as env:
                    for seed in (0, 1):
                        path = directory/f"l{layout}_m{seed}.npz"
                        meta = path.with_suffix(".json")
                        if meta.exists():
                            rec = json.loads(meta.read_text())
                            if sha(path) != rec["sha256"]:
                                raise ValueError("inconsistent saved episode")
                        else:
                            print("START", group, layout, seed, flush=True)
                            arrays, rec = collect(env, task, seed, layout)
                            with path.open("xb") as f:
                                np.savez_compressed(f, **arrays)
                            rec.update(sha256=sha(path))
                            save_json(meta, rec)
                            print("DONE", group, layout, seed, rec, flush=True)
                        records[str(path.relative_to(out))] = rec
                        if min(rec["height_mm"], rec["final_height_mm"]) < 20 or rec["signed_carry_mm"] < 10:
                            raise ValueError("expert failed to carry, inspect preserved trace")
            validate_pair(directory)
        # Kit may terminate the interpreter as the launcher context closes.
        stamp = out/f"complete_{args.groups:02d}.json"
        if not stamp.exists():
            save_json(stamp, records)
        print("FINISHED", len(records), "episodes", flush=True)


if __name__ == "__main__":
    main()
