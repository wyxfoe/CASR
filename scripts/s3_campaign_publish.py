"""Assemble only lightweight, independently reconciled S3 evidence. Never run a policy."""
from __future__ import annotations

import argparse
from pathlib import Path
import shutil

from campaign_shared_ledger import records
from campaign_shared_plan import read, sha, write
from s3_campaign_contract import require
from s3_campaign_report import keyed
from s3_campaign_score import table


def verify_pair(left, right, count):
    names = sorted(p.name for p in left.glob("*.csv"))
    require(len(names) == count and names == sorted(p.name for p in right.glob("*.csv")), "schema mismatch")
    for name in names:
        if name == "videos.csv":
            fields = "mode scene"
            a, b = (keyed(base/name, fields, 15) for base in (left, right))
            require(a.keys() == b.keys(), "video keys")
            for k in a:
                for row in (a[k], b[k]):
                    require(sha(Path(row.pop("path"))) == row["sha256"], "actual movie changed")
                require(a[k] == b[k], "video mismatch")
        else:
            require(sha(left/name) == sha(right/name), "table mismatch " + name)
    return names


def replace_devices(obj, labels):
    if isinstance(obj, list):
        return [replace_devices(x, labels) for x in obj]
    if isinstance(obj, dict):
        return {k: replace_devices(v, labels) for k, v in obj.items() if k not in {"host", "pid"}}
    if isinstance(obj, str) and obj.startswith("GPU-"):
        return labels[obj]
    return obj


def public_timeline(processes, mapping):
    require(len(processes) == 10 and all(p["exit_code"] == "0" for p in processes),
            "unfinished process")
    devices = {}
    for p in processes:
        device = p["gpu"]
        if p["role"] == "train":
            label = {"train_s3_parallel": "H200-0", "train_s3_query": "H200-1"}[p["job_id"]]
        elif p["role"] == "sim":
            label = "L20-0"
        elif p["role"] == "model":
            label = {"s3_parallel": "H200-0", "s3_query": "H200-1"}[p["job_id"]]
        else:
            require(p["role"] == "probe", "unknown job role")
            label = "H200-2"
        require(label == devices.setdefault(device, label), "device identification changed")
    require(len(devices) == len(set(devices.values())) == 4, "device count mismatch")
    mapping.update(devices)
    return replace_devices(processes, mapping)


def assemble(run, report, training, analysis, probes, figures, gallery, out):
    checks = read(report/"checks.json")
    require(checks["run_id"] == run.name, "run id")
    for name, digest in checks["files"].items():
        require(Path(name).name == name and sha(report/name) == digest, "report binding " + name)
    sources = [(training, run/"train/analysis", 4), (analysis, run/"eval/analysis", 10),
               (probes, run/"probe/tables", 14)]
    validated = [verify_pair(*pair) for pair in sources]
    for file in ("training_curves.png", "validation_curves.png"):
        require(sha(training/file) == sha(run/"train/analysis"/file), "training figure")
    for file in ("initial_actions.png", "noise_distribution.png"):
        require(sha(figures/file) == sha(run/"probe/figures"/file), "noise figure")
    require(sha(analysis/"projection.png") == sha(run/"eval/analysis/projection.png"), "projection figure")
    media = keyed(gallery/"media_index.csv", "scene kind", 19)
    for m in media.values():
        require(Path(m["file"]).name == m["file"] and sha(gallery/m["file"]) == m["sha256"], "media changed")
    for k, row in keyed(analysis/"videos.csv", "scene mode", 15).items():
        require(media[k]["sha256"] == row["sha256"], "different independent movie")
    for k in ("protocol", "plan"):
        require(sha(run/(k+".json")) == checks[k+"_sha256"], "invalid " + k)
    out.mkdir(parents=True, exist_ok=False)
    paths = [report/k for k in checks["files"] if k != "processes.csv"]
    for (directory, _, _), names in zip(sources, validated):
        paths.extend(directory/k for k in names if k not in ("videos.csv", "projection.csv"))
    paths.extend([training/"training_curves.png", training/"validation_curves.png",
                  training/"TRAINING.md", figures/"initial_actions.png", figures/"noise_distribution.png",
                  gallery/"media_index.csv", run/"protocol.json", run/"plan.json"])
    for src in paths:
        dst = out/src.name
        if dst.exists():
            require(sha(src) == sha(dst), "conflicting source " + src.name)
        else:
            shutil.copyfile(src, dst)
    mapping = {}
    table(out/"processes.csv", public_timeline(records(report/"processes.csv"), mapping))
    write(out/"training_checks.json", replace_devices(read(training/"training_checks.json"), mapping))
    write(out/"probe_checks.json", read(probes/"checks.json"))
    checks.update(verified_tables=dict(training=validated[0], closed_loop=validated[1], probes=validated[2]),
                  videos=dict(count=len(media), frames=sum(int(m["decoded"]) for m in media.values())),
                  note="Local master_files refer to the independent ledger folder. Public tables omit host, "
                       "PID and GPU UUID. Movie comparison permits only a different local path.")
    checks["files"] = {p.name: sha(p) for p in sorted(out.iterdir())}
    write(out/"checks.json", checks)
    print("Reconciled", sum(map(len, validated)), "tables and", checks["videos"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("run", "report", "training", "analysis", "probes", "figures", "gallery", "out"):
        parser.add_argument("--"+field, type=Path, required=True)
    assemble(**vars(parser.parse_args()))
