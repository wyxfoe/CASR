"""The only allowed new VT keys and the controller's single outstanding command."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import time

import numpy as np

from adaptive_tac_scenes import NATIVE_TASK, T1, T2, TASK as RECOG
from recog07_freeze_rollout_io import publish, sync_dir
from tacmind_rollout import checksum, read, require
from univtac_data import SEEDS as U1, TASK as UNI
from univtac_vt_protocol import CASES, indices, seed_for

SCRIPTS = Path(__file__).resolve().parents[2]
NATIVE = {UNI: UNI, RECOG: NATIVE_TASK}
GROUPS = {"U1": (UNI, U1), "T1": (RECOG, T1), "T2": (RECOG, T2)}


def key(task, method, seed, scene):
    require(type(seed) is int and type(scene) is int, "integer training and environment seeds required")
    require((task == UNI and method in ("act", "diffusion") and seed in (1, 2) and scene in U1)
            or (task == RECOG and method == "diffusion" and seed in (0, 1, 2) and scene in T1 + T2),
            "outside four-policy VT additions")
    group = "U1" if task == UNI else "T1" if scene in T1 else "T2"
    return dict(task=task, method=method, mode=method, seed=seed, scene=scene, group=group,
                train_seed=seed, scene_seed=scene, scene_id=scene)


def noise_seed(task, scene, t):
    # The leading zero names the native draw stream. Never substitute a training seed.
    value = f"0/{NATIVE[task]}/{scene}/{t}/rgb_dev".encode()
    return int.from_bytes(hashlib.sha256(value).digest()[:4], "little")


def noise_replay(sim):
    """Audit only the ten historical UniVTAC VT request archives. No model or RGB baseline."""
    counts = dict(act=0, diffusion=0)
    for case, (scene, method) in CASES.items():
        path = sim / case
        result = read(path / "result.json")
        index = read(path / "requests.json")
        require(result["train_seed"] == 0 and result["scene"] == scene and result["task"] == UNI
                and result["policy"] == method + "_tactile" and result["replans"] == len(index)
                and result["files"]["requests.json"] == checksum(path / "requests.json")
                and 0 < result["steps"] <= 300, "invalid s0 evidence")
        ticks = range(0, result["steps"], 8)
        require(set(index) == {f"{t:04d}.npz" for t in ticks}, "incomplete request clock")
        for t in ticks:
            p = path / "requests" / f"{t:04d}.npz"
            require(checksum(p) == index[p.name], "s0 request digest mismatch")
            with np.load(p, allow_pickle=False) as z:
                require(z["key"].tolist() == [int(method == "diffusion"), scene, t]
                        and len(z["raw"]) == len(indices(method, t))
                        and int(z["rng"]) == seed_for(scene, t) == noise_seed(UNI, scene, t),
                        "s0 stream mismatch")
            counts[method] += 1
    return dict(verified=counts, native_tasks=NATIVE, recog07_source="train_rgb_baseline.sample_seed",
                recog07_9000=[noise_seed(RECOG, 9000, t) for t in (0, 4)])


def model_dir(root, ids):
    return root / "train" / ids["task"] / f'{ids["method"]}_s{ids["seed"]}'


def output(root, task, revision, job):
    ids = key(job["task"], job["method"], job["seed"], job["scene"])
    weight = job["checkpoint_sha256"]
    require(ids["task"] == task and re.fullmatch("[0-9a-f]{64}", weight)
            and re.fullmatch("[0-9a-f]{40}", revision), "wrong task or deployment identity")
    ids.update(checkpoint_sha256=weight, revision=revision)
    require(job.get("queue", ids["group"]) == ids["group"], "wrong queue")
    for k in ("completed_sha256", "manifest_sha256"):
        if k in job:
            require(re.fullmatch("[0-9a-f]{64}", job[k]), "invalid " + k)
            ids[k] = job[k]
    for name, value in ids.items():
        require(name not in job or (type(job[name]) is type(value) and job[name] == value),
                "conflicting field " + name)
    path = root / "rollout" / task / model_dir(root, ids).name / str(ids["scene"])
    require(path.is_absolute() and path == Path(job["out"]) and path.resolve() == path
            and not os.path.lexists(path), "occupied, linked or mismatched episode")
    return path, ids


def queue(directory, root, task, revision, execute):
    """Controller owns dispatch, reconciliation and ack. Errors retain the original active file."""
    directory.mkdir(parents=True, exist_ok=True)
    ready, active, done, stop = (directory / name for name in ("ready.json", "active.json", "done.json", "STOP"))
    require(directory.resolve() == directory and not os.path.lexists(active), "linked queue or stale claim")
    seen, weights = set(), {}
    print("SIM_READY", task, directory, flush=True)
    while not stop.exists():
        if os.path.lexists(done) or not ready.exists():
            time.sleep(.1)
            continue
        require(ready.is_file() and not ready.is_symlink() and not os.path.lexists(active), "invalid claim")
        ready.rename(active)
        sync_dir(directory)
        path, ids = None, {}
        try:
            path, ids = output(root, task, revision, read(active))
            ids["job_sha256"] = checksum(active)
            model = (ids["method"], ids["seed"])
            token = (*model, ids["scene"])
            require(token not in seen and weights.setdefault(model, ids["checkpoint_sha256"])
                    == ids["checkpoint_sha256"], "duplicate scene or changed checkpoint")
            seen.add(token)
            receipt = execute(path, ids)
            require(receipt["archive_complete"] is True and receipt["official_valid"] is True
                    and type(receipt["success"]) is bool and all(receipt[k] == v for k, v in ids.items()),
                    "incomplete or mismatched episode")
            publish(done, dict(receipt, ok=True, out=str(path)))
        except BaseException as exc:
            for name in ("completed.json", "failed.json", "terminal.json"):
                if path and (path / name).is_file():
                    ids = read(path / name)
                    break
            publish(done, dict(ids, ok=False, out=str(path) if path else None,
                               error=f"{type(exc).__name__}: {exc}"))
            raise
        active.unlink()
        sync_dir(directory)
    print("SIM_STOP", task, len(seen), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="CPU-only replay of historical s0 noise seeds")
    parser.add_argument("--s0-sim", required=True, type=Path)
    print(json.dumps(noise_replay(parser.parse_args().s0_sim), sort_keys=True))
