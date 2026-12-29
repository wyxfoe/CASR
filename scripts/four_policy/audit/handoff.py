"""Bind a private storage observation to the frozen validation and training registries."""

import argparse
import json
import os
from pathlib import Path

from .common import ADAPT, NA, PAPER, ROOT, SEEDS, VT, expect, index, read, require, sha, write
from .fr3 import DRAWS, GRID, KEYS, LABEL, PENDING, SPLIT, aggregate, match
from .storage import fingerprint

FILES = {"act": "model.safetensors", "diffusion": "model.safetensors", "V": "model.pt"}
FIELDS = ("weight", "config_file", "manifest", "completed", "normalization", "predictions",
          "log", "preflight", "order_file", "config", "split", "order_digest")
PROTOCOL = {
    "act": ("current RGB and fingers at t", "zero latent", "LeRobot buffers in model.safetensors"),
    "diffusion": ("RGB and fingers at t-1,t", "final EMA | DDIM20 | four fixed draws",
                  "LeRobot buffers in model.safetensors"),
    "V": ("current and strict past RGB | ages 31,29,...,1", "10 midpoint steps | four fixed draws",
          "model.pt norm[cm,cs,ym,ys]"),
}


def private_evidence(path, registry, seeds):
    with path.open(encoding="utf-8") as src:
        records = index((json.loads(line) for line in src), lambda r: (r["task"], r["method"], r["seed"]))
    require(records.keys() == KEYS, "expected one storage observation per registered FR3 seed")
    public, private = [], {}
    for key in sorted(KEYS):
        task, method, seed = key
        r = records[key]
        vis = method == "V"
        folder = Path(r["directory"])
        prefix = f"{ADAPT}/train" if vis else f"{VT}/fr3/models"
        require(folder.is_absolute() and ".." not in folder.parts
                and folder.as_posix().endswith(f"/{prefix}/{task}/{method}_s{seed}"), "foreign archive")
        expect(r, weight=FILES[method], config="manifest.json" if vis else "config.json")
        paths = {"weight": r["weight"], "config_file": r["config"], "manifest": "manifest.json",
                 "completed": "completed.json", "log": "train.jsonl" if vis else "progress.jsonl",
                 "predictions": "predictions.npz" if vis else "val.npz", "order_file": "order.npy"}
        if not vis:
            paths["preflight"] = "preflight.json"
        values = {name: r["sha256"].get(file, NA) for name, file in paths.items()}
        values.update(normalization=r.get("normalization_sha256", NA), config=r.get("config_sha256", NA),
                      split=r.get("split_sha256", NA), order_digest=r.get("order_digest", NA))
        clean = not (r["errors"] or r["missing"])
        if clean:
            expect(r, git=registry[key]["git"], train=GRID[task][2], val=GRID[task][3])
            stats, saved = seeds[key], r["metrics"]
            expect(saved, draws=DRAWS[method], windows=GRID[task][3])
            for name in ("joint_rmse_mrad", "gripper_rmse"):
                match(saved[name], stats[name], name)
            if not vis:
                for name in ("joint_sse_rad2", "gripper_sse"):
                    match(saved[name], stats[name], name)
                expect(saved, joint_count=stats["joint_n"], gripper_count=stats["gripper_n"])
        # Generate a fixed schema, never copy a free-form remote field into the public file.
        public.append(dict(task=task, method=PAPER[method], train_seed=str(seed),
                           file_checks="pass" if clean else "missing" if r["missing"] else "conflict",
                           **{p: sha(values[p]) if values.get(p, NA) != NA else NA for p in FIELDS}))
        private[key] = dict(weight_path=str(folder / r["weight"]), config_path=str(folder / r["config"]),
                            manifest_path=str(folder / "manifest.json"), receipt_path=str(folder / "completed.json"),
                            validation_path=str(folder / "eval_val.json"), model_log=str(folder / paths["log"]),
                            storage_issues="|".join(r["missing"] + r["errors"]) or "none")
    return public, private


def storage_index(evidence):
    methods = {label: method for method, label in PAPER.items() if method in DRAWS}
    for row in evidence:
        require(set(row) == {"task", "method", "train_seed", "file_checks", *FIELDS}
                and row["method"] in methods and row["file_checks"] in {"pass", "missing", "conflict"}
                and row["train_seed"] in {"0", "1", "2"}, "unexpected public storage fields")
        for col in FIELDS:
            if row[col] != NA:
                sha(row[col])
    observed = index(evidence, lambda r: (r["task"], methods[r["method"]], int(r["train_seed"])))
    require(observed.keys() == KEYS, "incomplete FR3 storage evidence")
    return observed


def handoff(registry, evidence):
    observed = storage_index(evidence)
    rows = {}
    for method, label in PAPER.items():
        for task in GRID:
            if method == "NF":
                rows[task, method, None] = dict(method=label, subtask=task.title(), train_seed=NA,
                    registered="unknown", weight_exists=NA, hash_matches=NA, storage_status=PENDING,
                    checkpoint_sha256=NA, observed_sha256=NA, config_sha256=NA, config_file_sha256=NA,
                    normalization_sha256=NA, model_version="adaptive_v1/NF", git=NA, input_order=NA,
                    observation=NA, normalization=NA, action=NA, sampling=NA, validation_status=PENDING,
                    missing="user evidence and permission to share", dependencies=NA)
                continue
            for seed in SEEDS:
                key = task, method, seed
                m, check = registry[key], observed[key]
                v = method == "V"
                expected = dict(weight=m["sha256"], config=m["config"], completed=m["completed"],
                                predictions=m["predictions"], order_digest=m["order"], split=SPLIT)
                ref = m["stored"]
                if v:
                    expected.update(config_file=check["manifest"], order_file=ref["order_sha256"],
                                    normalization=fingerprint({k: ref["stats_"+k] for k in ("cm","cs","ym","ys")}))
                else:
                    expected.update(manifest=ref["manifest_sha256"], log=ref["log_sha256"],
                                    preflight=ref["preflight_sha256"])
                missing = [p for p in FIELDS if check[p] == NA and not (v and p == "preflight")]
                conflict = [k for k, val in expected.items() if check[k] not in {NA, val}]
                present = check["weight"] != NA
                status = ("conflict" if conflict or check["file_checks"] == "conflict" else
                          "historical_only" if not present else
                          "incomplete" if missing or check["file_checks"] != "pass" else "verified")
                obs, sampler, norm = PROTOCOL[method]
                sensors = "cam_front|cam_high" + ("" if v else "|tactile_left|tactile_right")
                state = "q[t-1:t+1]" if method == "diffusion" else "q[t]"
                rows[key] = dict(method=label, subtask=task.title(), train_seed=seed, registered=1,
                                 weight_exists=int(present), hash_matches=int(check["weight"] == m["sha256"]) if present else NA,
                                 storage_status=status, checkpoint_sha256=m["sha256"], observed_sha256=check["weight"],
                                 config_sha256=m["config"], config_file_sha256=check["config_file"],
                                 normalization_sha256=check["normalization"], model_version=m["version"] + "/" + method,
                                 git=m["git"], input_order=f"{sensors}|{state} (7 rad + opening fraction)",
                                 observation=obs, normalization=norm, action=LABEL + " | 7 rad + opening fraction",
                                 sampling=sampler, validation_status="verified_archived_sse",
                                 missing="|".join(missing + ["mismatch_" + p for p in conflict]) or
                                         ("none" if status == "verified" else "storage_check"),
                                 dependencies="frozen V-JEPA 2 not checked separately" if v else "native LeRobot VT")
    for task in GRID:
        norms = {r["normalization_sha256"] for k, r in rows.items()
                 if k[0] == task and k[1] in ("act", "diffusion") and r["storage_status"] == "verified"}
        require(len(norms) <= 1, f"VT normalization disagreement {task}")
    return rows


def export_public(out, registry, evidence):
    rows = handoff(registry, evidence)
    write(out / "fr3_handoff_public.csv", rows.values())
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--storage", type=Path, help="private JSONL produced by storage.py")
    source.add_argument("--storage-index", type=Path, help="public fr3_storage.csv")
    parser.add_argument("--private-out", type=Path, help="new private CSV file, outside the public directory")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    require(not args.private_out or (args.storage and not args.private_out.resolve().is_relative_to(args.out.resolve())),
            "private file requires raw evidence and a location outside public output")
    registry, seeds, _ = aggregate(args.results)
    if args.storage:
        evidence, paths = private_evidence(args.storage, registry, seeds)
    else:
        evidence = read(args.storage_index)
    rows = handoff(registry, evidence)
    args.out.mkdir(parents=True)
    write(args.out / "fr3_storage.csv", evidence)
    write(args.out / "fr3_handoff_public.csv", rows.values())
    if args.private_out:
        previous = os.umask(0o077)
        try:
            absent = {k: NA for k in next(iter(paths.values()))}
            write(args.private_out, ({**row, **paths.get(k, absent)} for k, row in rows.items()))
        finally:
            os.umask(previous)
    good = sum(r["storage_status"] == "verified" for r in rows.values())
    print(f"Verified {good}/{len(KEYS)}. CASR {PENDING} on {len(GRID)} subtasks.")
    if good != len(KEYS):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
