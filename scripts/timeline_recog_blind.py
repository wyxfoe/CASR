"""Deliver blind sampling keys without any camera judgement, cue role, or outcome."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess

import numpy as np

from timeline_recog_events import build_events
from timeline_recog_geometry import geometry
from timeline_recog_inputs import (
    BASE, METHOD_SHA, PROTOCOL_SHA, check, check_hash, json_at, plan, read_csv,
    require_cpu, sha, write_csv, write_json,
)


def verified_numeric(root, run, out):
    ready = json_at(out/"READY_blind.json")
    check(ready["method_sha256"] == METHOD_SHA and ready["protocol_sha256"] == PROTOCOL_SHA,
          "method or protocol drift")
    for key, h in ready["files"].items():
        check_hash(out/key, h)
    files = {r["file"]: r["sha256"] for r in read_csv(out/"blind_manifest.csv")}
    for j in plan(root, run):
        tag = j["episode"].replace("/", "_")
        path = out/"numeric"/(tag+".json")
        for file in [path, path.with_suffix(".npz")]:
            check_hash(file, files[str(file.relative_to(out))])
        info = json_at(path)
        check(all(info[k] == v for k, v in j.items()), "episode identity")
        with np.load(path.with_suffix(".npz"), allow_pickle=False) as f:
            z = dict(f)
        fk = geometry(info, z)
        rows, series, approaches = build_events(info, z, fk)
        yield info, z, fk, rows, series, approaches


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    require_cpu()
    root = Path(os.environ["CASR_EVIDENCE_REPO"])
    run, out = args.run.resolve(), args.out.resolve()
    check(out.is_relative_to(run/"recog"), "output")
    mapping, sampling, counts = [], [], {}
    for info, _, _, events, _, _ in verified_numeric(root, run, out):
        counters = counts.setdefault(info["split"], dict(episodes=0, events=0, clips=0, primary_ready=0))
        counters["episodes"] += 1
        for e in events:
            counters["events"] += 1
            mapping.append({k: e[k] for k in ("event_id", "blind_id", "episode", "split",
                                               "event_order", "primary", "first_touch_tick", "t")})
            if not e["blind_id"]:
                continue
            row = {k: e[k] for k in ("blind_id", "split", "primary", "t", "start", "stop")}
            row["eligible_time"] = int(e["adjustable"] == 1 and e["tactile_reliable"] == 1)
            row["cache"] = "blind/"+e["blind_id"]+".npz"
            sampling.append(row)
            counters["clips"] += 1
            counters["primary_ready"] += row["eligible_time"]*row["primary"]
    check(len({r["event_id"] for r in mapping}) == len(mapping), "duplicate event")
    check({r["blind_id"] for r in sampling} == {r["blind_id"] for r in read_csv(out/"blind/index.csv")},
          "missing clip")
    write_csv(out/"event_map.csv", mapping)
    write_csv(out/"blind/sampling.csv", sorted(sampling, key=lambda r: r["blind_id"]))
    write_json(out/"READY_events.json", dict(
        role="A", stage="events", base=BASE, method_sha256=METHOD_SHA, protocol_sha256=PROTOCOL_SHA,
        git=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        denominators=counts, files={k: sha(out/k) for k in ("event_map.csv", "blind/sampling.csv")},
        access="Use only blind/sampling.csv for visual review, event_map.csv for automated linkage. "
               "eligible_time is timing eligibility only. No visual scores or outcome labels.",
        gaps=["No clip IDs assigned when images are missing.", "Visual review pending."]))
    print(counts)


if __name__ == "__main__":
    main()
