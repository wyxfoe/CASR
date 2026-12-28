"""Create a read-only ledger of original model files, numeric inputs and native probe outputs."""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from archive import OV, checksum, load, require, save, sha, table


def tensor_sha(x):
    return hashlib.sha256(np.ascontiguousarray(x)).hexdigest()


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def inventory(repo, root, summary, dest):
    model_rows = read(summary/"checkpoints.csv")
    sets = read(summary/"samples.csv")
    models, samples, receipt, jobs = {}, [], {}, []
    uses = defaultdict(list)
    for cohort in sets:
        task, group = cohort["task"], cohort["group"]
        d = root/"shared"/task
        meta = load(d/"ready.json")
        checksum(d/"ready.json", cohort["metadata_sha"])
        for k, digest in meta["files"].items():
            if k == "features.npz" and cohort["archive"] == "remote":
                continue
            checksum(d/k, digest)
        m = load(d/"models.json")
        checksum(d/"native.npz", m["native_sha"])
        with np.load(d/"inputs.npz") as a:
            norm = {k: a[k].tolist() for k in ("cm", "cs", "ym", "ys")}
            arrays = {k: tensor_sha(a[k]) for k in a}
        receipt[task] = dict(ntrain=meta["ntrain"], nval=meta["nval"], source=meta["files"],
                             phase=meta.get("contact_sha256"), arrays=arrays, train_norm=norm,
                             native=m["native_sha"], action_offset=meta["action_offset"])
        for r in read(d/"windows.csv"):
            if int(r["gradient"]):
                samples.append({"task": task, **r, "layout": r.get("layout", ""), "mass": r.get("mass", "")})
        for row in (e for e in model_rows if e["task"] == task):
            identity = row["sha256"]
            tag = row["mode"]+"_s"+row["seed"]
            folder = repo/Path(row["checkpoint"]).parent
            active = m["models"][tag]
            bound = active["completed"]["sha256"]
            if task == "m02":
                pred = repo/OV/"challenge_1222b"/"offline01"/(tag+".npz")
                pred_hash = load(pred.parent/"complete.json")["arrays"][tag]
            else:
                pred = folder/("val.npz" if group != "shared_sim" else task+".npz")
                pred_hash = bound[pred.name]
            checksum(pred, pred_hash)
            if identity not in models:
                checksum(folder/"policy.pt", identity)
                checksum(folder/"manifest.json", row["manifest"])
                require(load(folder/"manifest.json") == active["manifest"], "changed source manifest")
                done = checksum(folder/"completed.json", active["completed_sha256"])
                progress = folder/"progress.jsonl"
                log_digest = sha(progress)
                if "progress.jsonl" in bound:
                    require(log_digest == bound["progress.jsonl"], "training log drift")
                logs = [json.loads(line) for line in progress.read_text().splitlines()]
                require(logs[-1]["step"] == int(row["last_step"]), "training step")
                files = sorted(p.name for p in folder.iterdir() if p.suffix in (".pt", ".pth", ".ckpt"))
                models[identity] = dict(checkpoint=row["checkpoint"], sha256=identity, fusion=row["mode"],
                    seed=row["seed"], step=row["last_step"], train_git=row["train_git"],
                    train_device=row["original"], cond_dim=row["cond_dim"], params=row["params"],
                    gate=row["raw_gate"], gate_active=row["learned_gate"], manifest=row["manifest"],
                    config=row["config"], split=row["train_split"], completed=done, progress=log_digest,
                    log_pinned=int("progress.jsonl" in bound), fields="|".join(sorted(set().union(*logs))),
                    checkpoints="|".join(files))
            require(models[identity]["checkpoint"] == row["checkpoint"], "weight path mismatch")
            uses[identity].append(task)
            job = dict(task=task, model=tag, weight=identity, pred=str(pred.relative_to(repo)), pred_sha=pred_hash)
            for role, area in [("features", "B_features"), ("gradients", "C_gradients")]:
                file = root/area/group/task/(tag+".json")
                probe = load(file)
                require(probe["sha256"] == row[role] and probe["weights"] == identity, "changed job output")
                job[role+"_receipt"] = sha(file)
                job[role+"_batch"] = probe["batch"]
                job[role+"_peak_bytes"] = probe["vram_max_bytes"]
                if role == "features":
                    job.update(replay_batch=probe["midpoint"]["batch"], replay_blocks=probe["midpoint"]["ref"])
            jobs.append(job)
    require(len(models) == 96 and len(jobs) == 132 and len(samples) == 3248, "incomplete matrix")
    table(dest/"policies.csv", [dict(**v, tasks="|".join(uses[k])) for k, v in models.items()])
    table(dest/"runs.csv", jobs)
    table(dest/"gradient_windows.csv", samples)
    save(dest/"inputs.json", receipt)
    print("Verified", len(models), "policies,", len(jobs), "task-specific native archives,",
          len(samples), "matched gradient windows")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for item in ("repo", "out", "summary", "dest"):
        parser.add_argument("--"+item, type=Path, required=True)
    args = parser.parse_args()
    inventory(args.repo, args.out, args.summary, args.dest)
