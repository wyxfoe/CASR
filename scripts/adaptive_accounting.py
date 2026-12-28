"""Read active or archived job leases. No dispatch or changes to native artifacts."""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from datetime import datetime
import hashlib
import io
import json
from pathlib import Path
import statistics
import time

from adaptive_dispatch import Node
from adaptive_plan import read, encoded, emit, require, tabulate
from adaptive_workspace import WorkingSet


def resources(c):
    """Get every physical claim exactly once. Never follow workspace links twice."""
    events = [json.loads(line) for line in (c / "ledger.jsonl").read_text().splitlines()]
    submitted = {d["key"] for d in events if d["event"] == "submitted"}
    jobs = {}
    for d in events:
        if d["event"] != "claimed":
            continue
        require(d["key"] not in jobs, "duplicate lease key")
        jobs[d["key"]] = d
    require(submitted <= set(jobs), "untracked leases")
    return jobs


READ_JOBS = r'''
import json, time
from pathlib import Path
def get(d,path):
    f=d/path
    return f.read_text().strip() if f.is_file() else ""
base = Path("control/leases")
rows = {}
for key in keys:
    d = base/key
    rows[key] = {k:get(d,k) for k in ("identity","started","finished","exitcode","heartbeat","usage.csv")}
    rows[key]["now"] = time.time()
print(json.dumps(rows))
'''


def collect(root, jobs, archived):
    result = {}
    if archived:
        for key, claim in jobs.items():
            d = root / "evidence/hosts" / claim["host"] / "control/leases" / key
            result[key] = {name:(d / name).read_text().strip() if (d / name).exists() else ""
                           for name in ("identity","started","finished","exitcode","heartbeat","usage.csv")}
            result[key]["now"] = time.time()
        return result
    use_private = not (root / "control/persistent_workspace.json").exists()
    chunks = defaultdict(list)
    for key, d in jobs.items():
        chunks["scratch" if use_private and d.get("execution_storage") else d["host"]].append(key)
    for host, keys in chunks.items():
        node = WorkingSet(root) if host == "scratch" else Node(root, host)
        rows = node.sh(f"cd {node.r};python3 - <<'GET'\nkeys={keys!r}\n{READ_JOBS}\nGET")
        result.update(json.loads(rows))
    return result


def job_type(key):
    if key.startswith("tr_"):
        return "training"
    if key.startswith("sim"):
        return "native_renderer"
    if key.startswith(("tsvc", "usvc")):
        return "inference_service"
    if key.startswith("profile_"):
        return "steady_timing"
    if "cache" in key or "prep" in key or "reduce" in key:
        return "cache"
    return "validation"


def audit(jobs, records, terminal=False):
    total = defaultdict(float)
    periods = defaultdict(list)
    rows = []
    for key, claim in jobs.items():
        d = records[key]
        if not d["started"]:
            require(not terminal, "job never started " + key)
            continue
        dev = claim["device"]
        require(d["identity"] == " ".join(claim[x] for x in ("revision", "package", "device")),
                "unexpected revision, package or lease " + key)
        is_gpu = dev != "cpu"
        alias = "cpu" if not is_gpu else hashlib.sha256(dev.encode()).hexdigest()[:12]
        start = datetime.fromisoformat(d["started"]).timestamp()
        done = d["exitcode"] != ""
        require(done or not terminal, "unclosed job " + key)
        end = datetime.fromisoformat(d["finished"]).timestamp() if done else d["now"]
        require(end >= start, "reversed job interval")
        role = job_type(key)
        sec = end - start
        if is_gpu:
            periods[alias].append((start, end, key))
            total[role] += sec
        usage = list(csv.reader(io.StringIO(d["usage.csv"]), skipinitialspace=True))
        def summary(col, method):
            sample = [float(r[col]) for r in usage if len(r)>col and r[col].replace(".", "", 1).isdigit()]
            return round(method(sample), 3) if sample else ""
        rows.append(dict(job=key, role=role,
            gpu_class={"h200":"H200", "l20":"L20"}.get(claim["host"],"other") if is_gpu else "CPU",
            device_alias=alias, revision=claim["revision"], package_sha256=claim["package"],
            seconds=round(sec, 2), start_epoch=int(start), end_epoch=int(end) if done else "",
            status="exit" if done else "running", exit_code=d["exitcode"],
            samples=len(usage), mean_util_percent=summary(1,statistics.mean),
            peak_mib=summary(2,max), mean_power_w=summary(3,statistics.mean)))
    for spans in periods.values():
        spans.sort()
        for a,b in zip(spans,spans[1:]):
            # job clocks have 1 s granularity. A finished job may release on that same second.
            require(a[1] <= b[0], f"overlap {a[2]} {b[2]}")
    return sorted(rows, key=lambda r:(r["start_epoch"],r["job"])), dict(
        reserved_gpu_hours=round(sum(total.values()) / 3600, 4),
        by_role={k:round(v/3600,4) for k,v in sorted(total.items())},
        failed=[r["job"] for r in rows if r["exit_code"] not in ("","0")],
        active=[r["job"] for r in rows if r["status"]=="running"],
        devices=len(periods), jobs=len(rows),
        interpretation="Lease duration including setup and waiting, sampled utilization every 15 s. CPU-only leases excluded.")


def tally(root):
    c = root / "control"
    completed = list((root/"train").glob("*/*/completed.json"))
    scores = []
    for tag, planned in (("T",600), ("U",60)):
        receipts = sorted((c / "receipts").glob(tag + "_[0-9][0-9][0-9].json"))
        data = [read(p) for p in receipts]
        require(all(p.stem == f"{tag}_{i:03d}" for i,p in enumerate(receipts)), "receipt gap")
        periods = [b.stat().st_mtime-a.stat().st_mtime for a,b in zip(receipts,receipts[1:])]
        # Count observed switch overhead separately from recent native service rate.
        regular = [p for p in periods[-60:] if 0 < p < 300]
        scores.append(dict(tag=tag, completed=len(data), planned=planned, successes=sum(d["success"] for d in data),
                           archived=len(list((c/"media").glob(tag+"_*.json"))),
                           seconds_per_completion=round(statistics.mean(regular),2) if regular else None,
                           rate_samples=len(regular)))
    return dict(training=len(completed), deployment=len(list(c.glob("deploy_*.json"))),
                updates=sum(read(p)["optimizer_steps"] for p in completed), simulations=scores)


def download(root, jobs):
    """Pull sealed jobs with transport checksums. No checkpoint, cache, or raw sensor mirror."""
    for host in sorted({d["host"] for d in jobs.values()}):
        node = Node(root, host)
        dst = root / "evidence/hosts" / host / "control"
        dst.mkdir(parents=True, exist_ok=True)
        for name in ("leases", "logs", "requests"):
            node.sync(str(dst/name)+"/", f"{node.r}/control/{name}/", down=True)
        node.sync(str(dst)+"/", f"{node.r}/control/", down=True, extra=["--include=*.json","--include=*_plan.csv","--exclude=*"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--terminal", action="store_true")
    p.add_argument("--download", action="store_true")
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    root = a.run.resolve()
    jobs = resources(root / "control")
    if a.download:
        download(root, jobs)
    rows, summary = audit(jobs, collect(root, jobs, a.terminal), terminal=a.terminal)
    report = dict(**tally(root), **summary)
    print(json.dumps(report, indent=1 if a.terminal else None))
    if a.out:
        a.out.mkdir(parents=True,exist_ok=True)
        emit(a.out / "leases.csv", tabulate(rows))
        emit(a.out / "resources.json", encoded(report))


if __name__ == "__main__":
    main()
