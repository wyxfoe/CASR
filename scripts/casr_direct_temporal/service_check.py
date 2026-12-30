"""Bind H200 SELECT/PLAN logs to the renderer's immutable requests and endpoint.

This audit compares log digests directly, with no evaluation or data generation.
All published durations are measured wall times. Simulated time is separate.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
import re
from pathlib import Path
import numpy as np

from .evidence import load, read, require, sha, write


def parse(path):
    entries = []
    for line in path.read_text().splitlines():
        if line.startswith("SELECT "):
            selection = json.loads(line[7:])
            require(set(selection) == {"task", "mode", "seed", "scene", "checkpoint_sha256", "revision",
                                       "ablation_id", "parent_mode", "visual_sampling", "spatial_rule",
                                       "bank_sha256"}, "incomplete service identity")
            entries.append((selection, []))
        elif line.startswith("PLAN "):
            _, tick, latency, waiting, fresh, target = line.split()
            require(entries and int(tick) == 4*len(entries[-1][1]), "out-of-order call")
            require(all(math.isfinite(float(x)) and float(x) >= 0 for x in (latency, waiting))
                    and int(fresh) >= 0 and re.fullmatch(r"[0-9a-f]{64}", target), "invalid service record")
            entries[-1][1].append((int(tick), float(latency), int(fresh), target))
        else:
            require("Traceback" not in line and "Exception" not in line, "service failure")
    return entries


def check_lane(run, path, mode, *, partial=False):
    plan = [r for r in read(run / "control/rollout_plan.csv") if r["mode"] == mode]
    scenes = (*range(9000, 9005), *range(9100, 9115))
    require(mode in ("D_CUR", "D_SHORT") and
            {(int(r["train_seed"]), int(r["scene_id"])) for r in plan}
            == {(s,t) for s in range(3) for t in scenes}, "missing or duplicate service keys")
    logged = parse(path)
    require(len(plan)==60 and (len(logged)==len(plan) or partial and len(logged)<=60), "selection count")
    if not partial:
        lines = path.read_text().splitlines()
        require(sum(line.startswith("SERVICE_READY ") for line in lines) == 1 and
                lines[-1].startswith("EXIT ") and lines[-1].split()[2] == "0", "service lifecycle")
    source = sha(path)
    for (selection, calls), p in zip(logged, plan):
        seed, scene = int(p["train_seed"]), int(p["scene_id"])
        require(selection["mode"] == selection["ablation_id"] == mode and selection["seed"] == seed
                and selection["scene"] == scene and selection["task"] == "recog07"
                and selection["parent_mode"] == "D" and selection["spatial_rule"] == "intact"
                and selection["visual_sampling"] == ("short" if mode == "D_SHORT" else "current"),
                "selection order")
        base = run / "rollout/recog07" / f"{mode}_s{seed}" / str(scene)
        receipt = base / "completed.json"
        if partial and not (run / "control/collected" / f"{mode}_s{seed}_{scene}.json").is_file():
            break
        record = load(receipt)
        require(all(record["cache_sha256" if k=="bank_sha256" else k] == v for k,v in selection.items()),
                "worker and renderer endpoint mismatch")
        require(sha(base/"requests.json") == record["sha256"]["requests.json"], "requests changed")
        requests = load(base / "requests.json")
        require(len(calls)==len(requests)==record["requests"], "lost or duplicate request")
        for i,(call, packet) in enumerate(zip(calls,requests,strict=True)):
            t, elapsed, fresh, digest = call
            require(t == packet["t"] == 4*i and round(packet["latency_ms"],3) == elapsed and
                    digest == packet["prediction_sha256"] and 0<=fresh<=len(packet["wire_rgb_indices"]),
                    "control step, duration or target differs from inference host")
        yield dict(mode=mode, seed=seed, scene=scene, calls=len(calls), source_sha256=source,
                   receipt_sha256=sha(receipt), checkpoint_sha256=selection["checkpoint_sha256"],
                   first_block_sha256=calls[0][-1], last_block_sha256=calls[-1][-1]), requests


def summary(verified):
    groups = defaultdict(list)
    for r, packets in verified:
        for s in (r["seed"],"all"):
            groups[r["mode"],s].extend(packets)
    for (mode, seed), packets in groups.items():
        table = dict(mode=mode,seed=seed,calls=len(packets),executed=sum(r["executed"] for r in packets))
        for field in ("latency_ms","roundtrip_ms","client_ms","pack_ms"):
            data = [r[field] for r in packets]
            require(all(math.isfinite(v) and v >= 0 for v in data), "invalid planning duration")
            for name,q in (("median",.5),("p95",.95)):
                table[field+"_"+name] = round(float(np.quantile(data,q)),6)
        yield table


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("run","short","current","out"):
        cli.add_argument("--"+key, type=Path, required=True)
    args = cli.parse_args()
    reviewed = list(check_lane(args.run,args.short,"D_SHORT")) + list(check_lane(args.run,args.current,"D_CUR"))
    args.out.mkdir(parents=True, exist_ok=False)
    write(args.out/"service_verification.csv", [r for r,_ in reviewed])
    write(args.out/"deployment_latency.csv", list(summary(reviewed)))
    print(len(reviewed), "handshakes and", sum(len(v) for _,v in reviewed), "matched plan checksums")
