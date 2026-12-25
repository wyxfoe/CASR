"""Read-only final acceptance. Reconcile primary logs, C's tables and decoded media.

Only the complete 6+30 campaign can obtain a seal. For interrupted campaigns use
recog07_freeze_reconcile.py and the C tables (which preserve unknowns) directly.
"""
from __future__ import annotations

import argparse
import csv
from itertools import combinations
from pathlib import Path

import numpy as np

from recog07_freeze_common import MODES, PROJECT, SCENES, WINDOWS, require
from recog07_freeze_dispatch import atomic, expected, key, read, result_dir, sha, ticket_key
from recog07_freeze_dispatch_gate import deployment
from recog07_freeze_dispatch_link import verify as check_link
from recog07_freeze_reconcile import full
from recog07_freeze_report_tables import csv_bytes, reset_differences
from recog07_freeze_report_video import verify_video


def check_budget(control):
    names = {ticket_key(s) for scenes in (False, True) for s in expected(scenes)}
    for part in ("claims", "receipts", "starts"):
        require({p.stem for p in (control / part).glob("*.json")} == names, "wrong keys: " + part)
    ledger = read(control / "accepted.json")
    rows = ledger["train"] + ledger["rollout"]
    require(len(ledger["train"]) == 6 and len(ledger["rollout"]) == 30 and
            {ticket_key(r) for r in rows} == names and len({r["grant_id"] for r in rows}) == 36 and
            all(read(control / "receipts" / (ticket_key(r)+".json")) == r for r in rows),
            "inconsistent final ledger")
    require({p.stem for p in (control / "grants").glob("*.json")} == {r["grant_id"] for r in rows},
            "unmatched grant")
    for name in names:
        lease = control / "leases" / name
        log = control / "logs" / (name+".log")
        require((lease / "exitcode").read_text().strip() == "0" and
                ("DONE " + name + " ") in log.read_text(errors="replace"), "lease incomplete: " + name)


def fits(run, records):
    c = run / "control"
    for slot in expected(False):
        name = ticket_key(slot)
        w, m = slot["window"], slot["mode"]
        folder = result_dir(run, w, m)
        fit = records[name]
        report = c / ("deploy_" + ("h200_" if name == "R4-query-s0" else "") + name + ".json")
        dep = deployment(run, w, m, report)
        require(dep == read(c / "deployment" / (name+".json")), "deployment differs")
        errors = [r["validation"] for r in dep["rows"]]
        yield dict(model=name, steps=fit["steps"], samples=fit["total_samples"],
                   optimizer_states=fit["counts"], init_sha256=fit["init"], **fit["stream"],
                   stats_sha256=fit["stats"], policy_sha256=fit["policy_sha256"],
                   resume_sha256=sha(folder / "checkpoint.pt"), receipt_sha256=fit["receipt"],
                   train_log_sha256=sha(c / "logs" / (name+".log")),
                   validation_sha256=dep["validation_sha256"], device=dep["gpu"],
                   deploy_sha256=sha(report), max_arm_mrad=1000*max(r["arm_rad"] for r in errors),
                   prefix_arm_mrad=1000*max(r["prefix_arm_rad"] for r in errors),
                   max_gripper=max(r["gripper"] for r in errors))


def table(path, count):
    with path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    require(len(rows) == count, f"row count: {path.name}")
    return rows


def compare(rows, records):
    seen = set()
    for row in rows:
        name = key(row["window"], row["mode"], int(row["scene_seed"]))
        direct = records[name]
        require(name not in seen and row["train_seed"] == "0" and row["official_valid"] == "1"
                and row["receipt_sha256"] == direct["receipt"]
                and int(row["steps"]) == direct["steps"]
                and int(row["success"]) == int(direct["success"])
                and int(row["continuous"]) == int(direct["continuity"])
                and abs(float(row["arm_mae_mrad"])-direct["arm_mae_mrad"]) < 1e-5,
                "controller vs. score table: " + name)
        seen.add(name)
    require(seen == {ticket_key(s) for s in expected(True)}, "missing slot")


def video(run, scene, names, records):
    multi = len(names) > 1
    stem = f"scene_{scene}" if multi else names[0]
    path = run / "analysis/videos" / (stem + ".mp4")
    meta = read(path.with_suffix(".json"))
    width, height = (1920, 1080) if multi else (1280, 720)
    n = max(records[k]["steps"] for k in names)+1
    require(meta["path"] == str(path.relative_to(run)) and meta["scene_seed"] == scene
            and len(meta["sources"]) == len(names) and meta["decoded_frames"] == n
            and meta["bytes"] == path.stat().st_size and meta["sha256"] == sha(path), "video identity")
    for name, src in zip(names, meta["sources"]):
        rec = records[name]
        require(key(src["window"], src["mode"], src["scene_seed"]) == name
                and src["success"] == rec["success"] and src["receipt_sha256"] == rec["receipt"]
                and src["steps"] == rec["steps"] and not src["caveat"]
                and set(src["indexed_frames"]) == {"agentview", "wristview", "gsmini_left", "gsmini_right"}
                and set(src["indexed_frames"].values()) == {rec["steps"]+1}, "source discrepancy")
    checks = verify_video(path, width, height, n)
    require(all(meta[k] == v for k, v in checks.items()), "repeat decoder discrepancy")
    return dict(scene_seed=scene, key=stem, path=meta["path"], bytes=meta["bytes"],
                sha256=meta["sha256"], **checks)

def initial_diffs(run, scene, names):
    """Cover all 15 within-scene model pairs, including the target bowl."""
    from scipy.spatial.transform import Rotation

    data = {k: read(run / "analysis/episodes" / (k+".json")) for k in names}
    for a, b in combinations(names, 2):
        row = dict(scene_seed=scene, first=a, second=b, **reset_differences(data[a], data[b]))
        for t in ("reset", "initial"):
            aa, bb = (np.asarray(data[k][t]["destination"], float) for k in (a,b))
            diff = Rotation.from_quat(np.roll(aa[3:7], -1)).inv() * Rotation.from_quat(np.roll(bb[3:7], -1))
            row[t+"_bowl_mm"] = 1000*float(np.linalg.norm(aa[:3]-bb[:3]))
            row[t+"_bowl_mrad"] = 1000*float(diff.magnitude())
        yield row


def verify(run, tables, out):
    c = run/"control"
    require(run.name == PROJECT and not out.exists() and out.is_relative_to(c), "fresh control output required")
    check_budget(c)
    result = full(run)
    require(not result["gaps"] and result["models"] == 6 and result["steps"] == 48000
            and result["accepted"] == 36 and result["valid"] == 30, "incomplete campaign")
    rc = result["records"]
    models = list(fits(run, rc))
    require(len({m["policy_sha256"] for m in models}) == 6, "duplicate policies")
    manifest = read(tables / "checks.json")
    require(manifest["accepted_sha256"] == sha(c / "accepted.json")
            and all(sha(tables / f) == h for f,h in manifest["files"].items()),
            "table or source changed")
    compare(table(tables/"per_episode.csv", 30), rc)
    seen = set()
    for r in table(tables/"summary.csv", 6):
        name = key(r["window"], r["mode"])
        d = result["counts"][name]
        require(name not in seen and int(r["success_count"]) == d["success"]
                and int(r["official_valid"]) == d["valid"] == int(r["continuous_den"]) == 5
                and int(r["continuous_num"]) == d["continuous"]
                and abs(float(r["arm_mae_mrad_median"]) - d["median_mae_mrad"]) < 1e-5,
                "group differs: "+name)
        seen.add(name)
    media, initial, evidence = [], [], []
    dep = {m["model"]:m["deploy_sha256"] for m in models}
    for scene in SCENES:
        names = []
        for w in WINDOWS:
            for m in MODES:
                k = key(w,m,scene)
                folder = result_dir(run,w,m,scene)
                issued = read(folder/"reset_entered.json")["worker"]
                require(issued["deploy_sha256"] == dep[key(w,m)] and
                        issued["policy_sha256"] == rc[k]["policy_sha256"] and
                        issued["grant_id"] == rc[k]["grant_id"], "reset vs. deployment")
                linked = check_link(run, scene) if (w,m)==("R4","query") else ""
                evidence.append(dict(key=k, steps=rc[k]["steps"], requests=rc[k]["requests"],
                                     frames_per_stream=rc[k]["frames_per_stream"],
                                     receipt_sha256=rc[k]["receipt"], start_sha256=sha(c/"starts"/(k+".json")),
                                     log_sha256=sha(c/"logs"/(k+".log")), h200_link_sha256=linked))
                names.append(k)
                media.append(video(run, scene, [k], rc))
        media.append(video(run,scene,names,rc))
        initial.extend(initial_diffs(run, scene, names))
    totals = {k:sum(e[k] for e in evidence) for k in ("steps","requests","frames_per_stream")}
    totals["verified_videos"] = len(media)
    totals["video_frames"] = sum(v["decoded_frames"] for v in media)
    totals["video_bytes"] = sum(v["bytes"] for v in media)
    totals["raw_rgb_bytes"] = sum(p.stat().st_size for p in (run / "rollout").glob("*/*/s0/scene_*/raw/*.rgb"))
    require(totals["raw_rgb_bytes"] == totals["frames_per_stream"] * 6*(448**2 + 240*320),
            "incomplete original image archive")
    out.mkdir()
    for filename, rows in (("models", models), ("verified_scenes", evidence),
                           ("videos", media), ("initial_differences", initial)):
        atomic(out/(filename+".csv"), csv_bytes(rows))
    atomic(out/"raw_reconciliation.json", result)
    atomic(out/"acceptance.json", dict(project=PROJECT, totals=totals, models=result["counts"],
                                      ledger_sha256=sha(c/"accepted.json"),
                                      tables_sha256=sha(tables/"checks.json"),
                                      files={p.name:sha(p) for p in sorted(out.iterdir())}))
    print(totals)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("run", "tables", "out"):
        parser.add_argument("--"+arg, type=Path, required=True)
    args = parser.parse_args()
    verify(args.run.resolve(), args.tables.resolve(), args.out.resolve())
