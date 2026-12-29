"""Frozen identity of the native Recog 07 ACT-Tactile models and development keys."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re

import numpy as np

from adaptive_tac_scenes import NATIVE_TASK, SCENES, T1, TASK
from recog07_freeze_rollout_io import SHAPES, VAL, check_catalog
from recog07_freeze_rollout_static import UPSTREAM, official_source
from tacmind_rollout import PREFIX, checksum, read, require

MODE = "act_tactile"
SEEDS = (0, 1, 2)
TICKS = (0, 31, 63)
SCRIPTS = Path(__file__).resolve().parents[2]
SPLIT = "384229da40904e6cd08b8b94a522a74c64c9c613fd8f99d36467085d8b7483ae"
# Pin original training receipts, not a digest supplied by a dispatcher.
COMPLETED = (
    "d4ff0803095a26d5349a4067aade4fd2d01bab08c65f78a8d383b5d491f2f232",
    "e253f56ec7925fe6380171ae32fe068bf333d8c2d3893b4b1f12b04a29601aa5",
    "0b782d6bb7a83880e0966d338d467e08264f0862a9f754cfcbcc0834e22226ba",
)
ADAPTER = "c0cb39981b40e18d50c9bf3c6639470ba420e8fd6e93ab2ef472956f2683dac1"
PREDICT = "5b8fc0aa519962ab36b80a255e806af487752bfed699c2e1eafa70cb4be7f743"


def key(seed, scene):
    require(type(seed) is int and seed in SEEDS and type(scene) is int and scene in SCENES,
            "not an authorized Recog 07 ACT key")
    require(seed != 0 or scene not in T1, "T1 seed 0 has an official terminal verdict")
    return dict(task=TASK, mode=MODE, seed=seed, scene=scene, group="T1" if scene in T1 else "T2")


def folder(root, seed):
    require(type(seed) is int and seed in SEEDS, "invalid training seed")
    return root / "policy/act01" / NATIVE_TASK / f"{MODE}_s{seed}"


def model_record(root, seed):
    base = folder(root, seed)
    require(checksum(base / "completed.json") == COMPLETED[seed], "different training receipt")
    done = read(base / "completed.json")
    for name in ("model.safetensors", "manifest.json", "normalization.npz", "val.npz"):
        require(checksum(base / name) == done["sha256"][name], f"changed ACT file {name}")
    spec = read(base / "manifest.json")
    cfg = spec["config"]
    require(spec["task"] == NATIVE_TASK and spec["split_sha256"] == SPLIT and spec["adapter"] == UPSTREAM
            and spec["seed"] == cfg["seed"] == seed and cfg["policy_type"] == MODE
            and spec["config_sha256"] == hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()
            and (spec["train"], spec["val"], spec["params"]) == (20933, 2318, 95561545)
            and (cfg["steps"], cfg["batch_size"], cfg["chunk_size"]) == (8000, 128, 16)
            and cfg["action_space"] == "joint" and cfg["action_offset"] == 0
            and cfg["n_action_steps"] == PREFIX and cfg["temporal_ensemble_coeff"] is None,
            "changed training, split, adapter or control contract")
    with np.load(base / "normalization.npz", allow_pickle=False) as stats:
        for name, size in (("state", 9), ("action", 8)):
            for suffix in ("_mean", "_std"):
                a = stats[name + suffix]
                require(a.shape == (size,) and a.dtype == np.float32 and np.isfinite(a).all(),
                        "invalid normalization")
            require((stats[name + "_std"] >= np.float32(.01)).all(), "wrong training scale")
    return dict(seed=seed, checkpoint_sha256=done["sha256"]["model.safetensors"],
                completed_sha256=COMPLETED[seed], normalization_sha256=done["sha256"]["normalization.npz"],
                manifest_sha256=done["sha256"]["manifest.json"], val_sha256=done["sha256"]["val.npz"],
                config_hash=spec["config_sha256"], training_revision=spec["git"], split_sha256=SPLIT)


def inputs(root, revision):
    require(re.fullmatch("[0-9a-f]{40}", revision), "provide full deployment Git SHA")
    base = root / "TacMind"
    source = official_source(root)
    paths = sorted((base / "policy/act_tactile").rglob("*.py")) + [base / "policy/adapters/act_tactile.py"]
    digest = hashlib.sha256("".join(f"{p.relative_to(base)} {checksum(p)}\n" for p in paths).encode())
    require(digest.hexdigest() == ADAPTER and checksum(SCRIPTS / "tacmind_act_worker.py") == PREDICT,
            "unexpected native ACT adapter or prediction code")
    item = check_catalog(root)[-1]
    require(item["seed"] == VAL and checksum(root / "hdf5" / NATIVE_TASK / item["file"]) == item["sha256"],
            "wrong first validation recording")
    code = {k: checksum(SCRIPTS / k) for k in ("paper_nf/A/contract.py", "paper_nf/A/worker.py",
                                               "tacmind_act_worker.py", "tacmind_rollout.py")}
    return dict(task=TASK, mode=MODE, revision=revision, upstream=source, adapter_sha256=ADAPTER,
                code_sha256=code, validation_seed=VAL, validation_sha256=item["sha256"],
                models=[model_record(root, s) for s in SEEDS])


def validate_preflight(data, expected):
    require(data["passed"] is True and data["resets"] == 0 and data["inputs"] == expected,
            "preflight identity mismatch")
    require([(r["seed"], r["t"]) for r in data["checks"]] == [(s, t) for s in SEEDS for t in TICKS],
            "expected three native checks per checkpoint")
    for r in data["checks"]:
        require(0 <= r["arm_max_rad"] < .003 and 0 <= r["gripper_max"] < .01,
                "native ACT replay outside original tolerance")


def output(job, records):
    ids = key(job["seed"], job["scene"])
    seed, scene = ids["seed"], ids["scene"]
    for k, v in dict(**ids, train_seed=seed, scene_seed=scene, scene_id=scene).items():
        require(k not in job or (type(job[k]) is type(v) and job[k] == v), "conflicting job field " + k)
    require(job["checkpoint_sha256"] == records[seed]["checkpoint_sha256"], "wrong checkpoint")
    path = Path(job["out"])
    require(path.is_absolute() and path.resolve() == path and not os.path.lexists(path)
            and path.parts[-4:] == ("rollout", TASK, f"{MODE}_s{seed}", str(scene)),
            "occupied, linked or mismatched output")
    return path


def check_packet(packet):
    require(set(packet) == {"state", *SHAPES}, "unexpected policy input")
    state = packet["state"]
    require(state.dtype == np.float32 and state.shape == (9,) and np.isfinite(state).all(), "bad joints")
    for k, shape in SHAPES.items():
        require(packet[k].dtype == np.uint8 and packet[k].shape == shape, "wrong raw image " + k)
