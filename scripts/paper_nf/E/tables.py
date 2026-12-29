"""Write anonymous full-resolution NF attention, gate and verification tables on CPU."""
from __future__ import annotations

import argparse
import csv
import gzip
import io
import json
from pathlib import Path

import numpy as np

from scripts.adaptive_plan import require
from .attention import ATOL, RTOL, cases
from .evidence import BRANCHES, SELECTION, TICKS, seal

CAMERAS = ("agentview", "wristview")
FINGERS = ("left", "right")


def tokens(branch, r):
    """Token address and contributing input indices. JEPA features are contextual."""
    if branch == "touch":
        for finger in FINGERS:
            for slot in range(8):
                start = 4 * slot
                # Conv1d kernel 3, padding 1, then kernel/stride 4. Clip out zero padding.
                support = r["touch"][max(0, start - 1):start + 5]
                yield dict(sensor=finger, slot=slot, row="", col="", source_indices=support)
        return
    history = branch == "history"
    for camera in CAMERAS:
        for slot in range(2 if history else 1):
            source = r["history"][8 * slot:8 * slot + 8] if history else [r["t"]] * 4
            for row in range(4):
                for col in range(4):
                    yield dict(sensor=camera, slot=slot, row=row, col=col, source_indices=source)


def pairwise_tv(prob):
    """Mean unordered action-pair TV at fixed call and (when retained) fixed head."""
    i, j = np.triu_indices(prob.shape[-2], k=1)
    return float(.5 * np.abs(prob[..., i, :] - prob[..., j, :]).sum(-1).mean())


def summarize(case, gates, weights):
    averages = {name: w.mean(axis=1) for name, w in weights.items()}
    issued = case["executed"]
    values = dict(case)
    for prefix, stop in (("issued", issued), ("all", 16)):
        touch = averages["touch"][:, :stop].mean((0, 1)).reshape(2, 8)
        hist = averages["history"][:, :stop].mean((0, 1)).reshape(2, 2, 16)
        metrics = dict(gq=gates[:, :stop, 1].mean(dtype=float), gh=gates[:, :stop, 2].mean(dtype=float),
                       left=touch[0].sum(), right=touch[1].sum())
        for i, camera in enumerate(CAMERAS):
            for slot in range(2):
                metrics[f"{camera}_s{slot}"] = hist[i, slot].sum()
        for branch in ("touch", "history"):
            metrics[branch + "_head_tv"] = pairwise_tv(weights[branch][:, :, :stop])
            metrics[branch + "_mean_tv"] = pairwise_tv(averages[branch][:, :stop])
        values.update({prefix + "_" + k: v for k, v in metrics.items()})
    return values


def write_csv(file, rows):
    writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


def export_heads(out, verified_cases):
    """Optional private tables retain every head for independent aggregation."""
    out.mkdir(mode=0o700, parents=True)
    summary = []
    columns = [f"{k}_{i}" for k, n in BRANCHES.items() for i in range(n)]
    with gzip.GzipFile(filename=str(out / "heads.csv.gz"), mode="xb", mtime=0) as gz:
        with io.TextIOWrapper(gz, encoding="utf-8", newline="") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(["key", "request_t", "head", "call", "tau", "action", *columns])
            for meta, r, tau, _, w, _ in verified_cases:
                for h in range(8):
                    mean = w["history"][:, h, :4].mean((0, 1)).reshape(4, 16).sum(-1)
                    touch = w["touch"][:, h, :4].mean((0, 1)).reshape(2, 8)
                    summary.append(dict(key=meta["key"], scene=meta["scene"], request_t=r["t"], head=h,
                                        agentview_s0=mean[0], agentview_s1=mean[1], wristview_s0=mean[2],
                                        wristview_s1=mean[3], left_7=touch[0, 7], right_7=touch[1, 7]))
                    for i in range(20):
                        for j in range(16):
                            weights = np.concatenate([w[k][i, h, j] for k in BRANCHES])
                            writer.writerow([meta["key"], r["t"], h, i, float(tau[i]), j, *weights])
    with (out / "issued_by_head.csv").open("x", encoding="utf-8", newline="") as f:
        write_csv(f, summary)
    seal(out, dict(kind="NF individual heads", selection_sha256=SELECTION))


def export(out, verified_cases):
    out.mkdir(mode=0o700, parents=True)
    rows, addresses, errors, summaries, sources = [], [], [], [], []
    for meta, r, tau, gates, weights, checks in verified_cases:
        t = r["t"]
        key = dict(key=meta["key"], scene=meta["scene"], train_seed=meta["seed"], request_t=t)
        require(r["executed"] == 4 and r["history"] == list(range(t - 31, t, 2))
                and r["touch"] == list(range(t - 31, t + 1)), "unexpected window or prefix")
        for branch in BRANCHES:
            for index, fields in enumerate(tokens(branch, r)):
                addresses.append(dict(key, memory=branch, token=index, **fields))
        sources.append(dict(key, archive_sha256=meta["archive_sha256"],
                            receipt_sha256=meta["receipt_sha256"], checkpoint_sha256=meta["checkpoint_sha256"],
                            revision=meta["revision"], cache_sha256=meta["cache_sha256"],
                            packet_manifest_sha256=meta["packets_sha256"],
                            projection_sha256=meta["files"][f"t{t:03}.npz"],
                            **{k + "_sha256": v for k, v in (r["inputs"] | r["outputs"]).items()}))
        summaries.append(summarize(dict(key, executed=r["executed"]), gates, weights))
        averaged = {k: w.mean(1) for k, w in weights.items()}
        for i in range(20):
            clock = dict(key, call=i, step=i // 2, phase=("start", "midpoint")[i % 2], tau=float(tau[i]))
            for branch, stats in checks.items():
                errors.append(dict(clock, memory=branch, heads=8, scale=.125, atol=ATOL, rtol=RTOL,
                                   **{name: x[i] for name, x in stats.items()}))
            for j in range(16):
                rows.append(dict(clock, action=j, issued=int(j < r["executed"]), history_valid=1,
                                 gq=float(gates[i, j, 1]), gh=float(gates[i, j, 2]),
                                 **{f"{branch}_{k}": v for branch in BRANCHES
                                    for k, v in enumerate(averaged[branch][i, j])}))
    expected = [(s, t) for s in TICKS for t in TICKS[s]]
    require([(r["scene"], r["request_t"]) for r in summaries] == expected, "incomplete six-request export")
    with gzip.GzipFile(filename=str(out / "attention.csv.gz"), mode="xb", mtime=0) as gz:
        with io.TextIOWrapper(gz, encoding="utf-8", newline="") as f:
            write_csv(f, rows)
    for name, data in (("tokens", addresses), ("checks", errors), ("summary", summaries), ("sources", sources)):
        with (out / (name + ".csv")).open("x", encoding="utf-8", newline="") as f:
            write_csv(f, data)
    stats = dict(requests=len(sources), action_rows=len(rows), sdpa_calls=len(errors),
                 max_abs=max(r["max_abs"] for r in errors),
                 max_bound_fraction=max(r["max_bound_fraction"] for r in errors),
                 inputs_exact=len(sources) * 4, noise_exact=len(sources) * 128,
                 actions_exact=len(sources) * 128, gates_exact_including_sentinel=len(sources) * 960,
                 selection_sha256=meta["selection_sha256"], probe_sha256=meta["probe_sha256"])
    seal(out, dict(stats, kind="NF attention tables"))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("packets", "projections", "out"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--heads-out", type=Path, help="optional private per-head exports")
    args = parser.parse_args()
    # Exhaust validation first. A partial/mismatched extraction has no publishable tables.
    records = list(cases(args.packets, args.projections, Path(__file__).with_name("probe.py")))
    export(args.out, records)
    if args.heads_out:
        export_heads(args.heads_out, records)
