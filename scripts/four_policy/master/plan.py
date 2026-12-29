"""Sealed supplement to the evidence ledger. No model imports or simulator calls."""
import argparse
import csv
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

REV = "c9a37c55810116ac5284dec0be8b436d319578cc"
SOURCE = "paper_nf_20261229_210100"
METHODS = {"ACT-Tactile": "ACT-VT", "DP-Tactile": "DP-VT", "V": "Vision", "NF": "CASR"}
CODE = {"ACT-VT": "act", "DP-VT": "diffusion"}
TASK = {"univtac_grasp_classify": "grasp_classify", "recog07": "recog07"}
SCENES = {"U1": range(8800, 8805), "T1": range(9000, 9005), "T2": range(9100, 9115)}
T = "recog07"
U = "grasp_classify"
PHYSICS = {
    U: dict(train=16, val=2, windows=[515, 65], state=8, hz=[60, 120], max_steps=300,
            labels={"act": "q[t+1]", "diffusion": "q[t]"}, execute={"act": [0, 8], "diffusion": [1, 9]},
            image_order=["head", "wrist", "left", "right"], first_finger_m=0.04, native=U),
    T: dict(train=80, val=10, windows=[20933, 2318], state=9, hz=[20, 100], max_steps=552,
            labels={"diffusion": "A[t-1]"}, execute={"diffusion": [1, 5]},
            image_order=["agentview", "wristview", "gsmini_left", "gsmini_right"], native="recog/07"),
}
TRAIN = { (T, "DP-VT", s) for s in range(3) } | {
    (U, m, s) for m in CODE for s in [1, 2] }
ALL = {(U if q == "U1" else T, m, s, c): q for q, scenes in SCENES.items()
       for m in METHODS.values() for s in range(3) for c in scenes}
ALLOWED = {k: q for k, q in ALL.items() if k[:3] in TRAIN}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def read(path):
    with path.open(newline="", encoding="utf8") as f:
        return list(csv.DictReader(f))


def table(path, rows):
    rows = list(rows)
    with path.open("x", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def key(row, method="mode", episode=True):
    k = TASK[row["task"]], METHODS[row[method]], int(row["seed"])
    return k + (int(row["scene"]),) if episode else k


def index(rows, method="mode", episode=True):
    out = {}
    for row in rows:
        if row[method] in METHODS and row["task"] in TASK:
            k = key(row, method, episode)
            require(k not in out, f"multiple records for {k}")
            out[k] = row
    return out


def train_key(k):
    return f"{k[0]}_{CODE[k[1]]}_s{k[2]}"


def sim_key(k):
    return f"{ALLOWED[k]}_{'dp' if k[1]=='DP-VT' else 'act'}_s{k[2]}_{k[3]}"


def training(k):
    t, m, s = k
    return dict(key=train_key(k), task=t, method=CODE[m], policy=m, seed=s,
                sampler_seed=1000+s, terminal="ema" if m == "DP-VT" else "last",
                folder=f"train/{t}/{CODE[m]}_s{s}")


def rollout(k):
    t, m, s, c = k
    return dict(key=sim_key(k), train=train_key(k), queue=ALLOWED[k], task=t, method=CODE[m],
                policy=m, seed=s, scene=c, out=f"rollout/{t}/{CODE[m]}_s{s}/{c}")


def spec():
    return dict(execution="native", fr3="files_and_statistics_only", model_updates=8000,
                effective_batch=128, horizon=16, update_ceiling=56000, dp_steps=[100, 20],
                clip_sample=False, noise="SHA256('0/{native}/{scene}/{t}/rgb_dev')[:4] little",
                tasks=PHYSICS, bootstrap_seed=20261230, bootstrap_clusters="scene", bootstrap_replicates=10000,
                seeds=[0, 1, 2], train=[training(k) for k in sorted(TRAIN)],
                rollout=[rollout(k) for k in sorted(ALLOWED)])


def verify_plan(path, expected):
    require(sha(path) == expected, "plan digest changed")
    plan = json.loads(path.read_text())
    require(plan["protocol"] == spec() and plan["base"] == REV, "unapproved key/protocol")
    return plan


def history(p):
    weights = index(read(p/"checkpoint_manifest.csv"), episode=False)
    episodes = read(p/"per_episode.csv")
    require(len(episodes) == 730, "prior evidence revision")
    episodes = index(episodes)
    ledger = index(read(p/"job_ledger.csv"), "policy")
    require(ledger.keys() == ALL.keys(), "incorrect base matrix")
    require(episodes.keys() == ALL.keys() - ALLOWED.keys(), "unresolved receipt conflicts")
    require(weights.keys() == {k[:3] for k in episodes}, "inconsistent checkpoint list")
    require(len(set(row["book"] for row in ledger.values())) == 300, "ambiguous historical IDs")
    for k, r in ledger.items():
        require(r["queue"] == ALL[k] and int(r["final"]) == int(k in episodes), f"terminal {k}")
        if k in ALLOWED:
            require(r["status"] == "missing_weight" and r["book"] == sim_key(k), f"claimed {k}")
            continue
        e = episodes[k]
        w = weights[k[:3]]
        for column in ("book", "queue", "status", "reason", "steps", "receipt_sha256", "success",
                       "trajectory_sha256", "checkpoint_sha256", "score_sha256"):
            require(e[column] == r[column], f"mismatch {column} {k}")
        require(e["status"] in {"valid_success", "valid_timeout", "valid_failure"}
                and (e["status"] == "valid_success") == bool(int(e["success"])), f"status {k}")
        require(e["checkpoint_sha256"] == w["checkpoint_sha256"] and w["steps"] == "8000"
                and w["batch"] == "128" and len(e["receipt_sha256"]) == 64, f"weight or receipt {k}")
    return weights, episodes, ledger


def coverage(ledger, completed):
    for k, r in sorted(ledger.items()):
        row = completed.get(k)
        yield dict(task=k[0], method=k[1], train_seed=k[2], scene_id=k[3], queue=ALL[k],
                   book=r["book"], source="prior" if k not in ALLOWED else "supplement",
                   status=row["status"] if row else "pending",
                   success=row["success"] if row else "N/A",
                   checkpoint_sha256=row["checkpoint_sha256"] if row else "N/A",
                   receipt_sha256=row["receipt_sha256"] if row else "N/A")


def freeze(p, receipt, out, run_id, brief_digest):
    require(re.fullmatch("four_policy_[0-9]{8}_[0-9]{6}", run_id), "invalid run ID")
    weights, episodes, ledger = history(p)
    files = {}
    for line in receipt.read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        require(name not in files and re.fullmatch("[a-f0-9]{64}", digest), "bad checkpoint readback")
        files[name] = digest
    manifest = []
    for k, w in sorted(weights.items()):
        file = w["source"].removeprefix("bench_dev_20261221/")
        if k[1] in CODE:
            file += "/model.safetensors"
        require(files[file] == w["checkpoint_sha256"], f"file drift {k}")
        manifest.append(dict(task=k[0], method=k[1], train_seed=k[2], status="verified_prior",
                             registered=w["source"], revision=w["git"], steps=w["steps"], batch=w["batch"],
                             checkpoint_sha256=files[file], config_sha256=w["config_hash"],
                             manifest_sha256=files[str(Path(file).with_name("manifest.json"))],
                             completed_sha256=files[str(Path(file).with_name("completed.json"))],
                             split_sha256=w["split_sha256"], normalization=w["norm"], version=w["version"],
                             label=w["label"], identity=w["verified"]))
    require(len(files) == len(manifest)*3, "unexpected readback size")
    inventory = []
    for k in sorted({k[:3] for k in ALL}):
        existing = sum(x[:3] == k for x in episodes)
        n = sum(x[:3] == k for x in ALL)
        inventory.append(dict(task=k[0], method=k[1], train_seed=k[2],
                              status="reused" if k in weights else "authorized_missing",
                              checkpoint_sha256=weights[k]["checkpoint_sha256"] if k in weights else "N/A",
                              target=n, finals=existing, active=0, recoverable=0, queued=0,
                              missing=n-existing, conflicts=0))
    out.mkdir(parents=True, exist_ok=True)
    table(out/"coverage_before.csv", coverage(ledger, episodes))
    table(out/"checkpoints_before.csv", manifest)
    table(out/"inventory.csv", inventory)
    plan = dict(run_id=run_id, base=REV, brief_sha256=brief_digest, parent_plan=None,
                previous_scheduler="not_found", active_at_scan=0, prior_valid=len(episodes),
                prior_weights=len(weights), duplicate_external_receipts_included_once=15,
                inputs={f.name: sha(f) for f in (p/"checkpoint_manifest.csv", p/"job_ledger.csv", p/"per_episode.csv",
                        out/"coverage_before.csv", out/"checkpoints_before.csv", out/"inventory.csv")},
                protocol=spec())
    path = out/"frozen_plan.json"
    with path.open("x") as f:
        json.dump(plan, f, indent=2, sort_keys=True)
        f.write("\n")
    with (out/"frozen_plan.sha256").open("x") as f:
        f.write(sha(path) + "  frozen_plan.json\n")
    verify_plan(path, sha(path))
    print(sha(path), len(weights), Counter(ALL[k] for k in episodes), Counter(ALLOWED.values()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prior_tables", type=Path)
    parser.add_argument("readback", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("run_id")
    parser.add_argument("brief_sha256")
    args = parser.parse_args()
    freeze(args.prior_tables, args.readback, args.out, args.run_id, args.brief_sha256)
