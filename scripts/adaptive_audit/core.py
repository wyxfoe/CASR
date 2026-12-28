"""Only open assigned development keys. Never follow paths supplied by receipts."""
from __future__ import annotations

import csv
from dataclasses import dataclass
import hashlib
import io
import json
import math
from pathlib import Path
import re

import numpy as np

TM = "recog07"
UNI = "univtac_grasp_classify"
FR3 = ("cap", "draw", "dispense", "gauze")
MODES = {TM: "V D SS SD IS Full NF NH DPX POS".split(), UNI: "V D Full NF".split(),
         **{t: "V D IS Full".split() for t in FR3}}
SEEDS = (0, 1, 2)
SCENES = {"T1": range(9000, 9005), "T2": range(9100, 9115), "U1": range(8800, 8805)}
PROBES = [0, 250, 1000, 4000, 8000]
OBJECTS = ["cap_smooth", "cap_horizontal", "cap_crosshatch", "bowl"]
SECONDARY = ("Full-D", "Full-V", "Full-IS", "SD-SS", "Full-SD", "IS-SS",
             "Full-NH", "Full-NF", "Full-POS", "(Full-IS)-(SD-SS)")
PLAN_FILES = ("protocol.json", "train_plan.csv", "rollout_plan.csv", "scenes.json")


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def unique(pairs):
    result = dict(pairs)
    check(len(pairs) == len(result), "duplicate JSON member")
    return result


def finite(s):
    x = float(s)
    check(math.isfinite(x), "nonfinite JSON number")
    return x


def parse(data):
    return json.loads(data, object_pairs_hook=unique, parse_float=finite, parse_constant=finite)


def digest(obj):
    data = json.dumps(obj, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n"
    return hashlib.sha256(data.encode()).hexdigest()


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


def array_sha(x):
    return hashlib.sha256(memoryview(np.ascontiguousarray(x)).cast("B")).hexdigest()


def is_hash(h):
    return isinstance(h, str) and bool(re.fullmatch("[a-f0-9]{64}", h))


def matches(row, expected, where):
    for k, v in expected.items():
        if isinstance(v, np.generic):
            v = v.item()
        if isinstance(v, float):
            ok = type(row.get(k)) in (int, float) and math.isclose(
                row[k], v, rel_tol=1e-7, abs_tol=1e-10)
        else:
            ok = k in row and type(row[k]) is type(v) and row[k] == v
        check(ok, f"{where} differs at {k}")


def local(path):
    check(path.resolve() == path, f"indirect evidence path at {path.name}")
    return path


@dataclass
class Plan:
    protocol: dict
    hashes: dict
    scenes: dict
    train: dict
    rollout: dict


def coordinates(record):
    return np.asarray([record["poses"][name]["position"][:2] for name in OBJECTS], float)


def read_plan(run: Path):
    control = run / "control"
    blobs = {k: local(control / k).read_bytes() for k in PLAN_FILES}
    hashes = {k: hashlib.sha256(data).hexdigest() for k, data in blobs.items()}
    if (control / "frozen.json").exists():
        check(parse(local(control / "frozen.json").read_bytes()) == hashes, "frozen plan hash mismatch")
    p, reg = (parse(blobs[k]) for k in ("protocol.json", "scenes.json"))
    if (control / "brief.md").exists():
        check(sha(local(control / "brief.md")) == p["prompt_sha256"], "changed brief")
    matches(p, dict(run_id=run.name, scope="development only, no test or robot", task_modes=MODES,
                    steps=8000, batch=128, checkpoint="last", seeds=list(SEEDS), horizon=16,
                    architecture="adaptive_v1", optimizer="fused AdamW", lr=.0002, weight_decay=.01,
                    clip=1, warmup=250, cosine_floor=.05, secondary=list(SECONDARY),
                    strict="equal recorded physical reset, joints, object and goal poses, align quaternion signs",
                    midpoint_steps=10, probes=PROBES, probe_taus=[.1, .5, .9],
                    present_offsets=[0]*4, past_offsets=list(range(-31, 0, 2)),
                    touch_offsets=list(range(-31, 1)), primary="T2 Full - DPX official success",
                    limit_train=90, limit_rollouts=660, t2_slot_counts=[8, 7, 0],
                    uncertainty="paired scene cluster percentile interval 95%, 10000 resamples seed 20261229",
                    scene_digest=digest(reg)), "protocol")
    matches(reg, dict(task=TM, object_order=OBJECTS, nominal=True, t2_target_slots=[8, 7, 0],
                      duplicate_linf_m=.0001), "scene registry")
    ids = [*SCENES["T1"], *SCENES["T2"]]
    check([s["scene"] for s in reg["scenes"]] == ids, "changed development scenes or order")
    scenes = {}
    slots = [0]*3
    for r in reg["scenes"]:
        i = r["scene"]
        xy = coordinates(r)
        base = np.asarray(reg["base_xy_m"])
        distances = np.abs(xy[:3, None] - (xy[3] - base[3]) - base[None, :3]).max(-1)
        mapping = distances.argmin(1).tolist()
        check(sorted(mapping) == [0, 1, 2] and distances.min(1).max() <= 1e-4, "bad scene layout")
        duplicate = [j for j, prior in scenes.items() if abs(xy-coordinates(prior)).max() <= 1e-4]
        matches(r, dict(group="T1" if i < 9100 else "T2", slots=mapping, target_slot=mapping[1],
                        permutation="".join(map(str, mapping)), duplicate_of=duplicate), "layout")
        if i >= 9100:
            slots[mapping[1]] += 1
        scenes[i] = r
    check(slots == p["t2_slot_counts"], "T2 target slot coverage")
    train, rollout = {}, {}
    for kind, index in (("train", train), ("rollout", rollout)):
        rows = csv.DictReader(io.StringIO(blobs[kind + "_plan.csv"].decode()))
        check(len(rows.fieldnames) == len(set(rows.fieldnames)), "duplicate plan column")
        for j, row in enumerate(rows):
            task, mode, seed = row["task"], row["mode"], int(row["train_seed"])
            key = (task, mode, seed)
            check(mode in MODES[task] and seed in SEEDS, "unplanned mode or seed")
            matches(row, dict(run_id=p["run_id"], attempt="1", train_seed=str(seed)), "plan key")
            if kind == "train":
                identity = dict(run_id=p["run_id"], task=task, mode=mode, train_seed=seed)
                matches(row, dict(config_hash=digest([digest(p), identity]), steps="8000", batch="128",
                                  queue={TM: "T1", UNI: "U1"}.get(task, "F1"), scene_id=""), "train plan")
            else:
                scene = int(row["scene_id"])
                queue = row["queue"]
                check(scene in SCENES[queue] and task == (UNI if queue == "U1" else TM),
                      "unassigned scene")
                ref = train[key]["config_hash"]
                matches(row, dict(train_hash=ref, config_hash=digest([ref, scene]),
                                  order=str(j), scene_id=str(scene)), "rollout plan")
                key += (scene,)
            check(key not in index, "duplicate logical key")
            index[key] = row
    check(len(train) == 90 and len(rollout) == 660, "incomplete development grid")
    for task, first in ((TM, 9000), (UNI, 8801)):
        check([k[1:] for k in rollout if k[0] == task][:2] == [("Full", 0, first), ("D", 0, first)],
              "changed engineering pair or release order")
    return Plan(p, hashes, scenes, train, rollout)


class Evidence:
    """Separate synchronized bytes, remote digest declarations and missing light files."""

    def __init__(self, folder):
        self.folder = local(folder)
        self.checked = {}
        self.declared = {}

    def seal(self, field):
        receipt = self.json("completed.json")
        manifest = receipt[field]
        check(isinstance(manifest, dict) and manifest and
              all(is_hash(v) and not Path(k).is_absolute() and ".." not in Path(k).parts
                  for k, v in manifest.items()), "invalid receipt manifest")
        self.declared = manifest
        return receipt

    def path(self, key):
        path = local(self.folder / key)
        if not path.is_file():
            raise FileNotFoundError(key)
        return path

    def record(self, key, h):
        if self.declared and key != "score.json":
            check(self.declared.get(key) == h, f"receipt checksum mismatch {key}")
        self.checked[key] = h

    def blob(self, key):
        data = self.path(key).read_bytes()
        self.record(key, hashlib.sha256(data).hexdigest())
        return data

    def json(self, key):
        return parse(self.blob(key))

    def arrays(self, key):
        with np.load(io.BytesIO(self.blob(key)), allow_pickle=False) as a:
            check(len(a.files) == len(set(a.files)), f"duplicate array in {key}")
            return {k: a[k] for k in a.files}

    def optional_hash(self, key):
        if (self.folder / key).is_file():
            self.record(key, sha(self.path(key)))
            return True
        return False
