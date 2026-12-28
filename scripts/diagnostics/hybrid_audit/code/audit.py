"""Independent CPU acceptance of real CASR development checkpoints.

Run from the worktree with its scripts and root on PYTHONPATH, e.g.
python scripts/diagnostics/hybrid_audit/code/audit.py --name main_01
Names are unique directories under the registered A_code directory.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
    raise RuntimeError('CPU audit requires CUDA_VISIBLE_DEVICES=""')

import numpy as np
import torch

if __package__:
    from . import native, records
else:
    import native
    import records


def save(path, data):
    with path.open("x", encoding="utf8") as out:
        json.dump(data, out, ensure_ascii=False, allow_nan=False, indent=2)
        out.write("\n")


def table(path, rows):
    with path.open("x", newline="", encoding="utf8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def flat_row(row):
    f, runs = row["field"], row["samples"]
    g, metrics = f["grads"], f["errors"]
    out = {k: row[k] for k in ("task", "arm", "seed", "strict_keys", "params", "last_step",
                              "gate", "dropout", "source_bundle", "config_sha256")}
    out.update(policy_sha256=row["asset_sha256"]["policy.pt"], passed=True,
               unused_numel=g["unused_numel"], gate_grad=g["gate_grad"], gate_expected=g["gate_expected"],
               query_z_l2=g["query_z_l2"], direct_z_l2=g["direct_z_l2"], z_vjp_rel=g["z_vjp_rel"],
               **{f"grad_{key}_l2": g["norms"][key] for key in ("z", "video", "c", "xt", "tau", "h")},
               **metrics, draws=len(runs), windows=len(row["evidence"]["ids"]),
               solver_calls_per_draw=runs[0]["calls"], shared_grid=len(row["grid"]),
               joint_max_mrad=None, grip_max=None, joint_rmse_mrad=None)
    if "joint_max_mrad" in runs[0]:
        out.update(joint_max_mrad=max(max(s["joint_max_mrad"]) for s in runs),
                   grip_max=max(max(s["grip_max"]) for s in runs),
                   joint_rmse_mrad=float(np.sqrt(np.mean(np.square([s["joint_rmse_mrad"] for s in runs])))))
    return out


def crosscheck_shared(e, packed):
    """Verify matching independent rows and scales before using master time points."""
    d = records.BATCH / "shared" / e.task.replace("/", "")
    ready = records.read(d / "ready.json")
    for k in ("inputs.npz", "models.json"):
        records.verify(d / k, ready["files"][k])
    ix = e.details["archive_rows"]
    with np.load(d / "inputs.npz", allow_pickle=False) as inputs:
        for name, a in (("ids", e.ids), ("cond", e.cond), ("y", e.target), ("z", packed[-1][0].numpy())):
            np.testing.assert_array_equal(inputs[name][ix], a)
        for key, val in e.norm.items():
            np.testing.assert_array_equal(inputs[key], val)
    require = records.require
    require(ready["tau"] == [0., .25, .5, .75, 1.], "unexpected time grid")
    require(ready["ntrain"] == e.details["train_norm_windows"], "shared train size")
    require(ready["sources"][Path(e.details["cache"]).name] == e.details["cache_sha256"], "shared cache")
    models = records.read(d / "models.json")["models"]
    for seed in range(3):
        for arm in records.ARMS:
            m = models[f"{arm}_s{seed}"]
            path = records.folder(e.task, arm, seed)
            require(records.X / m["root"] == path and m["manifest"] == records.read(path / "manifest.json")
                    and m["completed"] == records.read(path / "completed.json"), "shared checkpoint identity")
    return dict(files={k: ready["files"][k] for k in ("inputs.npz", "models.json")}, tau=ready["tau"])


def check_one(e, arm, seed, shared):
    weights, norm, archived, row = records.checkpoint(e, arm, seed)
    model = native.strict_model(weights, row)
    packed = native.inputs(e, norm)
    row["evidence"] = e.details
    row["field"] = native.field_test(model, weights, e, packed)
    row["grid"] = []
    if shared:
        row["shared"] = crosscheck_shared(e, packed)
        for t in row["shared"]["tau"]:
            grid_packet = (*packed[:4], packed[-1][0], torch.full_like(packed[5], t), packed[-1])
            row["grid"].append(native.field_test(model, weights, e, grid_packet))
    row["samples"] = native.midpoint_test(model, e, packed, norm, archived)
    native.verify_state(model, weights)
    records.require(not torch.cuda.is_initialized(), "unexpected device")
    return row


def validate_matrix(tasks, rows):
    expected = {(t, arm, s) for t in tasks for arm in records.ARMS for s in range(3)}
    actual = {(r["task"], r["arm"], r["seed"]) for r in rows}
    records.require(expected == actual and len(rows) == len(expected), "incomplete matrix")
    records.require(len({r["asset_sha256"]["policy.pt"] for r in rows}) == len(rows), "duplicate weights")
    for task in tasks:
        data = [r for r in rows if r["task"] == task]
        for seed in range(3):
            by_seed = [r for r in data if r["seed"] == seed]
            records.require(len({records.digest(r["evidence"]["input_hashes"]) for r in by_seed}) == 1,
                            "unpaired model observations")
            if task in records.TM_TASKS:
                orders = {r["order_sha256"] for r in by_seed}
                records.require(len(orders) == 1 and None not in orders, "unpaired TacMind training order")
        records.require(len({records.digest(r["evidence"]["norm_hashes"]) for r in data}) == 1,
                        "normalization differs")
        records.require(len({tuple(d["noise_sha256"] for d in r["samples"]) for r in data}) == 1
                        and len({r["field"]["flow_noise_sha256"] for r in data}) == 1,
                        "unpaired sampling or loss noise")


def run(args):
    records.require(re.fullmatch("[A-Za-z0-9_-]+", args.name), "output tag")
    records.require(len(set(args.tasks)) == len(args.tasks), "repeated task")
    records.require(not args.raw_recog03 or (args.tasks == ["recog/03"] and not args.shared
                                           and args.recog03_cache is None),
                    "separate Recog03 raw CPU audit from archived cache runs")
    records.require(Path.cwd() == records.ROOT and torch.get_num_threads() <= 2
                    and not torch.cuda.is_initialized(), "worktree, threads or device")
    reg = records.read(records.OUT / "registration.json")
    records.require(Path(reg["workdir"]) == records.ROOT and reg["device"] == "cpu", "registration")
    out = records.OUT / args.name
    out.mkdir(exist_ok=False)
    rows = []
    start = time.monotonic()
    for task in args.tasks:
        for seed in range(3):
            if seed == 0 or task == "crossed":
                e = records.get_evidence(task, seed, args.recog03_cache, raw_recog03=args.raw_recog03)
            for arm in records.ARMS:
                r = check_one(e, arm, seed, args.shared and task != "crossed")
                rows.append(r)
                flat = flat_row(r)
                print("PASS", task, arm, seed, "gate", round(r["gate"], 6),
                      "v_rel", f'{flat["velocity_rel"]:.3g}', "archive_max_mrad", flat["joint_max_mrad"],
                      flush=True)
    validate_matrix(args.tasks, rows)
    flat = [flat_row(r) for r in rows]
    replay = [dict(task=r["task"], arm=r["arm"], seed=r["seed"], draw=s["draw"],
                   episode=key[0], t=key[1], joint_max_mrad=s["joint_max_mrad"][j],
                   joint_rmse_mrad=s["joint_rmse_mrad"][j], grip_max=s["grip_max"][j])
              for r in rows for s in r["samples"] if "joint_max_mrad" in s
              for j, key in enumerate(r["evidence"]["ids"])]
    grid = [dict(task=r["task"], arm=r["arm"], seed=r["seed"], tau=case["tau"][0],
                 **case["errors"], **{k: case["grads"][k] for k in
                                     ("gate_grad", "gate_expected", "query_z_l2", "direct_z_l2", "z_vjp_rel")})
            for r in rows for case in r["grid"]]
    info = dict(models=len(rows), tasks=args.tasks, passed=True, torch=str(torch.__version__),
                numpy=np.__version__, cpu_threads=torch.get_num_threads(), cuda_initialized=torch.cuda.is_initialized(),
                draws_compared=len(replay), grid_checks=len(grid), runtime_seconds=time.monotonic() - start,
                command=sys.argv, worktree=str(records.ROOT), registration=reg,
                revision=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True,
                                                 cwd=records.ROOT).strip(),
                script_sha256={p.name: records.sha(p) for p in Path(__file__).parent.glob("*.py")},
                acceptance="Exact CPU native vs functional SDPA, explicit softmax tolerance, route and solver checks. "
                           "GPU archive differences are descriptive. No GPU replay for crossed layouts.")
    table(out / "acceptance.csv", flat)
    if replay:
        table(out / "replay.csv", replay)
    if grid:
        table(out / "grid.csv", grid)
    save(out / "acceptance.json", dict(info=info, models=rows))
    save(out / "summary.json", dict(**info, files={p.name: records.sha(p) for p in out.iterdir()}))
    print("COMPLETE", out, len(rows), "models", len(grid), "grid cases", len(replay), "archive pairs")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True)
    parser.add_argument("--tasks", nargs="+", choices=records.MAIN + records.EXTRA, default=records.MAIN)
    parser.add_argument("--shared", action="store_true", help="also verify shared master inputs and tau grid")
    parser.add_argument("--recog03-cache", type=Path, help="verified copy of the first Recog03 val file in shared")
    parser.add_argument("--raw-recog03", action="store_true",
                        help="in-memory CPU encoder on the first Recog03 val demo (no cache writes)")
    run(parser.parse_args())
