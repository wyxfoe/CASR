"""Read immutable, controller-accepted Recog 07 receipts and nothing outside them."""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
import math
from pathlib import Path
import re

import numpy as np

PROJECT = "recog07_s3_r4_l16_freeze_20261227"
TASK = "recog/07"
METRICS = "94de7963e12e2d9edfa1be4f9a1db9a82d7420f9be254fb3d78f689196b41604"
PROTOCOL = "58b250a1ab4778c707122a945c651cce4033e5ba13c6e11aa0892889ef59cc7a"
MODES = ("vision", "parallel", "query")
OFFSETS = {"R4": (-6, -4, -2, 0), "L16": tuple(range(-30, 1, 2))}
SCENES = tuple(range(9000, 9005))
IDENTITY = ("window", "mode", "train_seed", "scene_seed", "grant_id", "git", "policy_sha256")
SHAPES = {"agentview": (448, 448, 3), "wristview": (448, 448, 3),
          "gsmini_left": (240, 320, 3), "gsmini_right": (240, 320, 3)}
NATIVE = {"reset_entered.json", "reset.json", "trace.json", "goals.json", "results.json",
          "frames.json", "requests.json", "trajectory.npz", *(f"raw/{k}.rgb" for k in SHAPES)}


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def filehash(path):
    h = sha256()
    with path.open("rb") as f:
        for data in iter(lambda: f.read(2**20), b""):
            h.update(data)
    return h.hexdigest()


def bytehash(x):
    return sha256(np.ascontiguousarray(x).view(np.uint8)).hexdigest()


def unique(items):
    data = dict(items)
    require(len(items) == len(data), "duplicate JSON member")
    return data


def reject_number(value):
    raise ValueError(f"nonfinite JSON number {value}")


def parse(data):
    def finite(raw):
        x = float(raw)
        return x if math.isfinite(x) else reject_number(raw)
    return json.loads(data, object_pairs_hook=unique, parse_float=finite, parse_constant=reject_number)


def verified(path, digest):
    require(path.resolve() == path and path.is_file(), f"missing or linked {path.name}")
    data = path.read_bytes()
    require(sha256(data).hexdigest() == digest, f"checksum {path.name}")
    return parse(data)


def hexadecimal(value, n=64):
    return isinstance(value, str) and bool(re.fullmatch("[0-9a-f]{%d}" % n, value))


def same_identity(row, parent, fields=IDENTITY):
    for k in fields:
        require(k in row and type(row[k]) is type(parent[k]) and row[k] == parent[k],
                f"identity differs: {k}")


@dataclass(frozen=True)
class Key:
    window: str
    mode: str
    scene: int | None = None

    def __post_init__(self):
        require(self.window in OFFSETS and self.mode in MODES and
                (self.scene is None or type(self.scene) is int and self.scene in SCENES),
                "outside Recog 07 freeze")

    @property
    def model(self):
        return Key(self.window, self.mode)

    @property
    def directory(self):
        base = Path(self.window) / self.mode / "s0"
        if self.scene is None:
            return Path("train") / base
        return Path("rollout") / base / f"scene_{self.scene}"

    @property
    def identifier(self):
        return f"{self.window}-{self.mode}-s0" + ("" if self.scene is None else f"-{self.scene}")

    def fields(self):
        return dict(window=self.window, mode=self.mode, train_seed=0, scene_seed=self.scene)


MODELS = tuple(Key(w, m) for w in OFFSETS for m in MODES)
EPISODES = tuple(Key(k.window, k.mode, s) for k in MODELS for s in SCENES)


def validate_index(data):
    require(data["project"] == PROJECT and data["protocol_sha256"] == PROTOCOL
            and data["metrics_sha256"] == METRICS, "stale acceptance record")
    index, grants = {}, set()
    for kind, keys in (("train", MODELS), ("rollout", EPISODES)):
        require(isinstance(data[kind], list) and len(data[kind]) <= len(keys), "over budget")
        for r in data[kind]:
            key = Key(r["window"], r["mode"], r["scene_seed"])
            same_identity(r, key.fields(), IDENTITY[:4])
            require(key in keys and key not in index, "wrong stage or duplicate key")
            require(hexadecimal(r["grant_id"], 32) and r["grant_id"] not in grants
                    and hexadecimal(r["git"], 40) and hexadecimal(r["receipt_sha256"])
                    and type(r["consumed"]) is bool, "invalid or duplicate grant")
            require(r["receipt"] in [str(key.directory / p) for p in ("completed.json", "failed.json")],
                    "out-of-scope receipt")
            completed = r["receipt"].endswith("/completed.json")
            require(not completed or r["consumed"], "completed without start")
            require(hexadecimal(r["policy_sha256"]) or
                    (not completed and key.scene is None and r["policy_sha256"] is None),
                    "invalid policy hash")
            if key.scene is not None:
                fit = index.get(key.model)
                require(fit and fit["receipt"].endswith("/completed.json")
                        and fit["policy_sha256"] == r["policy_sha256"], "wrong training weights")
            grants.add(r["grant_id"])
            index[key] = r
    return index


def read_index(run):
    """Validate controller files before accessing any accepted result."""
    c = run / "control"
    require(run == run.resolve() and run.name == PROJECT and c.resolve() == c, "wrong run root")
    protocol = verified(c / "protocol.json", PROTOCOL)
    metrics = verified(c / "metrics.json", METRICS)
    require(protocol["project"] == metrics["project"] == PROJECT and
            protocol["task"] == metrics["task"] == TASK and protocol["metrics_sha256"] == METRICS,
            "wrong task or metrics")
    for name in ("train_plan.csv", "rollout_plan.csv"):
        p = c / name
        require(p.resolve() == p and filehash(p) == protocol["plan_sha256"][name], f"changed {name}")
    p = c / "accepted.json"
    require(p.resolve() == p and p.is_file(), "need controller acceptance")
    raw = p.read_bytes()
    return validate_index(parse(raw)), sha256(raw).hexdigest()


def receipt(run, row):
    """Authenticate metadata first. Verify each payload before opening it for analysis."""
    folder = run / row["receipt"]
    info = verified(folder, row["receipt_sha256"])
    same_identity(info, row)
    failed = folder.name == "failed.json"
    require(not failed or "error" in info, "missing failure reason")
    if row["scene_seed"] is None:
        if not failed:
            require(info["sha256"]["policy.pt"] == row["policy_sha256"], "training hash mismatch")
    else:
        require(info["schema_version"] == 1 and info["task"] == TASK and
                info["consumed"] is row["consumed"], "scene receipt schema or consumption")
        require(type(info["official_valid"]) is bool and type(info["archive_complete"]) is bool,
                "recording flags")
        require((info["official_valid"] and info["consumed"] and type(info["success"]) is bool)
                or (not info["official_valid"] and info["success"] is None),
                "unknown official verdict was imputed")
        require(failed or info["official_valid"] and info["archive_complete"], "false completion")
        require(failed or NATIVE <= set(info["sha256"]), "missing required archive members")
    for rel, digest in info["sha256"].items():
        p = Path(rel)
        require(rel and str(p) == rel and not p.is_absolute() and ".." not in p.parts
                and rel not in (".", "completed.json", "failed.json") and hexadecimal(digest),
                f"bad payload path or digest {rel}")
    return info


def inventory(run, row, info):
    """Return the file index after matching the recursive, receipt-bound file set."""
    path = run / row["receipt"]
    base = path.parent
    actual = {}
    for f in base.rglob("*"):
        require(not f.is_symlink() and f.resolve().is_relative_to(base), f"link in {base.name}")
        if f.is_dir() or f == path:
            continue
        require(f.is_file(), "non-regular file")
        actual[str(f.relative_to(base))] = f
    require(set(actual) == set(info["sha256"]), f"unlisted or missing files in {base.name}")
    entries = []
    for rel, p in sorted({path.name: path, **actual}.items()):
        digest = row["receipt_sha256"] if p == path else info["sha256"][rel]
        require(filehash(p) == digest, f"payload checksum {rel}")
        entries.append(dict(path=str(p.relative_to(run)), bytes=p.stat().st_size, sha256=digest))
    return entries


def official(info, report):
    """Use the native verdict even if the accepted recording is missing images."""
    require(info["official_valid"], "not an official outcome")
    scene = info["scene_seed"]
    require(report["score_type"] == "nominal" and report["seeds"] == [scene]
            and report["status"] == "completed" and report["score_complete"] is True
            and report["episodes_requested"] == report["episodes_completed"] == len(report["episodes"]) == 1
            and report["max_steps"] == 552 and report["control_hz"] == 20
            and report["replan_every_steps"] == 4, "not one complete nominal outcome")
    episode = report["episodes"][0]
    require(episode["seed"] == scene and episode["status"] == "completed"
            and episode["perturbation"]["enabled"] is False
            and episode["success"] is info["success"]
            and episode["goal_status"]["success"] is episode["success"]
            and report["successes"] == int(episode["success"])
            and type(episode["steps"]) is int and 1 <= episode["steps"] <= 552
            and episode["steps"] == info["steps"], "native verdict disagreement")
    require(episode["success"] or episode["terminated"] or episode["truncated"]
            or episode["steps"] == 552, "unexplained early stop")
    return episode
