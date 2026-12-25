"""Fail-closed, single-campaign budget. No function here starts training or Isaac.

The controller alone issues a UUID while holding the ledger lock. Its immutable
per-key claim survives lost messages. Re-publishing an unspent ticket never makes
a new claim. The executor verifies the transmitted digest and links a per-key
start marker exactly once. Never infer a free slot from a missing result.
"""
from __future__ import annotations

import argparse
import csv
from contextlib import contextmanager
from datetime import datetime, timezone, timedelta
import fcntl
from hashlib import sha256
import io
import json
import os
from pathlib import Path
import re
import socket
import tempfile
import time
import uuid

from recog07_freeze_common import MODES, PROJECT, SCENES, TASK, WINDOWS, require

FIXED = ("protocol.json", "metrics.json", "train_plan.csv", "rollout_plan.csv", "versions.json")
KEY = ("window", "mode", "train_seed", "scene_seed")
IDENTITY = (*KEY, "grant_id", "git")
BASE = "163c80260877063f48ffc61901ee8823ab165c4a"


def now():
    return datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds")


def read(p):
    return json.loads(Path(p).read_bytes())


def sha(path):
    h = sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(2**20), b""):
            h.update(chunk)
    return h.hexdigest()


def valid_hash(x, n=64):
    return isinstance(x, str) and re.fullmatch("[0-9a-f]{%d}" % n, x) is not None


def atomic(path, data, *, replace=False):
    """Durable link-if-absent. Only derivative indexes can be replaced."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not isinstance(data, bytes):
        data = (json.dumps(data, ensure_ascii=False, sort_keys=True, indent=2,
                           allow_nan=False) + "\n").encode()
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        try:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
            if replace:
                os.replace(tmp, path)
            else:
                os.link(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)
    descriptor = os.open(path.parent, os.O_DIRECTORY | os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


@contextmanager
def lock(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        yield


def key(window, mode, scene=None, seed=0):
    require(window in WINDOWS and mode in MODES and type(seed) is int and seed == 0
            and (scene is None or (type(scene) is int and scene in SCENES)), "outside freeze")
    return f"{window}-{mode}-s0" + ("" if scene is None else f"-{scene}")


def ticket_key(g):
    return key(g["window"], g["mode"], g["scene_seed"], g["train_seed"])


def result_dir(run, window, mode, scene=None):
    key(window, mode, scene)
    stage = "train" if scene is None else "rollout"
    p = Path(run) / stage / window / mode / "s0"
    return p if scene is None else p / f"scene_{scene}"


def expected(scene):
    return [dict(window=w, mode=m, train_seed=0, scene_seed=s)
            for w in WINDOWS for m in MODES for s in (SCENES if scene else [None])]


def plans(rows, scene):
    keys = [ticket_key(r) for r in rows]
    require(len(keys) == len(set(keys)) and rows == expected(scene), "changed plan or duplicate key")
    out = io.StringIO()
    fields = (*KEY, "task", "steps", "batch", "observations")
    writer = csv.DictWriter(out, fields, lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow(dict(**row, task=TASK, steps=8000, batch=128, observations="native"))
    return out.getvalue().encode()


def verify_fixed(c):
    for i, name in enumerate(("train_plan.csv", "rollout_plan.csv")):
        require((c / name).read_bytes() == plans(expected(i), i), "wrong budget")
    return {name: sha(c / name) for name in FIXED}


def check_grant(g, run, window, mode, scene, policy_sha256):
    run = Path(run).resolve()
    k = key(window, mode, scene)
    require(run.name == PROJECT and g["project"] == PROJECT and g["task"] == TASK
            and ticket_key(g) == k and g["root"] == str(run)
            and g["host"] == socket.gethostname(), "grant target")
    require(valid_hash(g["grant_id"], 32) and valid_hash(g["git"], 40)
            and g["git"] == os.environ["CASR_GIT_REVISION"]
            and g["gpu"] == os.environ["CASR_GPU_UUID"], "grant environment")
    require(g["issued"] - 120 <= time.time() <= g["expires"]
            and 0 < g["expires"] - g["issued"] <= 7200, "expired grant")
    require(g["policy_sha256"] == policy_sha256 and
            (policy_sha256 is None if scene is None else valid_hash(policy_sha256)),
            "unexpected policy")
    c = run / "control"
    require(g["fixed"] == verify_fixed(c), "control configuration changed")
    require(not (c / "closed.json").exists(), "queue closed")
    return k


def authorize(grant, run, window, mode, *, scene=None, policy_sha256=None):
    g = read(grant)
    c = Path(run) / "control"
    require(Path(grant).resolve() == (c / "grants" / (g["grant_id"] + ".json")).resolve()
            and sha(grant) == os.environ["CASR_GRANT_SHA256"], "unbound ticket")
    k = check_grant(g, run, window, mode, scene, policy_sha256)
    require(not (c / "starts" / (k + ".json")).exists(), "budget already spent")
    return g


def consume(grant, run, window, mode, *, scene=None, policy_sha256=None):
    k = key(window, mode, scene)
    c = Path(run) / "control"
    with lock(c / "keys" / (k + ".lock")):
        g = authorize(grant, run, window, mode, scene=scene, policy_sha256=policy_sha256)
        atomic(c / "starts" / (k + ".json"),
               dict(**g, grant_sha256=sha(grant), started=now(), pid=os.getpid()))
        return g


def check_entry(p, g, start):
    """Status alone never authenticates a receipt. Bind the full identity and start."""
    info = read(p)
    require(all(info[x] == g[x] for x in IDENTITY) and ticket_key(info) == ticket_key(g)
            and all(start[k] == v for k, v in g.items()), "wrong or stale receipt")
    if p.name == "completed.json":
        require(valid_hash(info["policy_sha256"]), "missing policy digest")
    if g["scene_seed"] is not None:
        require(info["policy_sha256"] == g["policy_sha256"] and info["consumed"] is True,
                "receipt for different weights or unspent scene")
    elif p.name == "completed.json":
        require(info["sha256"]["policy.pt"] == info["policy_sha256"]
                and {"policy.pt", "val.npz", "eval_val.json", "manifest.json",
                     "metrics_dim.json", "progress.jsonl"} <= set(info["sha256"]), "incomplete policy")
    files = {x.relative_to(p.parent).as_posix(): x for x in p.parent.rglob("*") if x.is_file() and x != p}
    require(set(files) == set(info["sha256"]), "incomplete receipt file coverage")
    for name, f in files.items():
        require(not f.is_symlink() and p.parent.resolve() in f.resolve().parents
                and sha(f) == info["sha256"][name], f"artifact mismatch {name}")
    return info

def claim(run, window, mode, *, scene=None, revision, root, host, gpu):
    """One local controller. The immutable claim is itself the only authority."""
    k = key(window, mode, scene)
    c = Path(run) / "control"
    m = key(window, mode)
    require(Path(run).name == PROJECT and Path(root).is_absolute() and Path(root).name == PROJECT
            and host and valid_hash(revision, 40) and gpu.startswith("GPU-"), "bad target")
    with lock(c / "ledger.lock"):
        require(not (c / "closed.json").exists(), "queue closed")
        fingerprints = verify_fixed(c)
        pre = read(c / "preflight.json")
        require(pre["passed"] is True and pre["fixed"] == fingerprints
                and pre["git"] == revision, "unverified preflight or different revision")
        dst = c / "claims" / (k + ".json")
        require(not dst.exists(), "duplicate claim")
        existing = [read(p) for p in sorted((c / "claims").glob("*.json"))]
        require(len(existing) == len(set(ticket_key(g) for g in existing)), "ledger corruption")
        require(k not in {ticket_key(g) for g in existing}, "duplicate key")
        scenes = [g for g in existing if g["scene_seed"] is not None]
        require(len(scenes) < 30 if scene is not None else len(existing)-len(scenes) < 6,
                "hard budget reached")
        policy = None
        if scene is not None:
            fit = read(c / "receipts" / (m + ".json"))
            passed = read(c / "deployment" / (m + ".json"))
            policy = fit["policy_sha256"]
            require(valid_hash(policy) and fit["receipt"].endswith("/completed.json")
                    and passed["passed"] is True and passed["git"] == revision
                    and passed["policy_sha256"] == policy
                    and (passed["window"], passed["mode"]) == (window, mode), "unverified policy")
            if scenes:
                for prev in scenes:
                    require((c / "receipts" / (ticket_key(prev) + ".json")).is_file(),
                            "another scene outstanding")
                first = read(c / "first_archive.json")
                require(first["verified"] is True and first["grant_id"] in
                        {g["grant_id"] for g in scenes}, "first archive not verified")
        issue = int(time.time())
        grant = dict(project=PROJECT, task=TASK, git=revision, grant_id=uuid.uuid4().hex,
                     root=str(root), host=host, gpu=gpu, window=window, mode=mode, train_seed=0,
                     scene_seed=scene, policy_sha256=policy, issued=issue, expires=issue + 7200,
                     fixed=fingerprints, preflight_sha256=sha(c / "preflight.json"))
        atomic(dst, grant)
        return dst


def accept(run, window, mode, scene=None):
    """Register a verified local mirror. Hash before acquiring the short ledger lock."""
    k = key(window, mode, scene)
    c = run / "control"
    gpath = c / "claims" / (k + ".json")
    g = read(gpath)
    start = read(c / "starts" / (k + ".json"))
    require(sha(gpath) == start["grant_sha256"] and g["fixed"] == verify_fixed(c),
            "wrong start or protocol")
    d = result_dir(run, window, mode, scene)
    receipts = [d / n for n in ("completed.json", "failed.json") if (d / n).is_file()]
    require(len(receipts) == 1, "need one terminal receipt")
    p, = receipts
    entry = check_entry(p, g, start)
    row = {x: entry[x] for x in (*IDENTITY, "policy_sha256")}
    row.update(receipt=str(p.relative_to(run)), receipt_sha256=sha(p), consumed=True)
    with lock(c / "ledger.lock"):
        dest = c / "receipts" / (k + ".json")
        if dest.exists():
            require(read(dest) == row, "receipt changed")
        else:
            atomic(dest, row)
        all_rows = [read(p) for p in sorted((c / "receipts").glob("*.json"))]
        index = dict(project=PROJECT, protocol_sha256=g["fixed"]["protocol.json"],
                     metrics_sha256=g["fixed"]["metrics.json"], train=[], rollout=[])
        for r in all_rows:
            index["train" if r["scene_seed"] is None else "rollout"].append(r)
        atomic(c / "accepted.json", index, replace=True)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("op", choices=("plans", "claim", "accept"))
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--window", choices=WINDOWS)
    parser.add_argument("--mode", choices=MODES)
    parser.add_argument("--scene", type=int, choices=SCENES)
    for field in ("revision", "host", "gpu", "root"):
        parser.add_argument("--" + field)
    a = parser.parse_args()
    run = a.run.resolve()
    require(run.name == PROJECT, "unexpected budget root")
    if a.op == "plans":
        for i, name in enumerate(("train_plan.csv", "rollout_plan.csv")):
            atomic(run / "control" / name, plans(expected(i), i))
    elif a.op == "claim":
        p = claim(run, a.window, a.mode, scene=a.scene, revision=a.revision,
                  host=a.host, gpu=a.gpu, root=a.root)
        print(p, read(p)["grant_id"], sha(p))
    else:
        print(json.dumps(accept(run, a.window, a.mode, a.scene)))


if __name__ == "__main__":
    main()
