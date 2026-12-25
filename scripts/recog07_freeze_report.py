"""CPU only. Score one explicitly named, controller-accepted Recog 07 scene at a time.

The summary reads only the accepted index and completed analysis products.
No command here issues authorizations, resets an environment or runs a policy.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import tempfile

import cv2
import numpy as np

from recog07_freeze_report_archive import (
    EPISODES, METRICS, MODES, NATIVE, OFFSETS, PROJECT, PROTOCOL, SCENES, SHAPES,
    Key, filehash, inventory, official, parse, read_index, receipt, require, same_identity,
)
from recog07_freeze_report_events import behavior, placement, tcp
from recog07_freeze_report_scale import movement
from recog07_freeze_report_trace import read_trace, sensors, validate_requests


def atomic(path, data):
    """Never replace a previous score or index."""
    path.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        temp = Path(f.name)
        try:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
            os.link(temp, path)
        finally:
            temp.unlink(missing_ok=True)


def encoded(obj):
    return (json.dumps(obj, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False,
                       default=lambda item: item.tolist())+"\n").encode()


def score_path(run, key):
    return run / "analysis" / "episodes" / (key.identifier+".json")


def output_path(run, path):
    allowed = run / "analysis"
    require(path.resolve() == path and path.is_relative_to(allowed)
            and allowed.resolve() == allowed and path != allowed, "output outside analysis")
    require(not path.exists(), "already published")


def _record(info, row, accepted_sha, entries):
    return dict(project=PROJECT, metrics_sha256=METRICS, protocol_sha256=PROTOCOL,
                accepted_sha256=accepted_sha, accepted=row, files=entries, events=[], objects=[],
                diagnostics={}, gaps=list(info["gaps"]), initial=None, reset=None,
                episode=dict(**{k: info[k] for k in
                                ("window", "mode", "train_seed", "scene_seed", "policy_sha256",
                                 "grant_id", "git", "consumed", "steps", "reason", "archive_complete")},
                             receipt=row["receipt"], receipt_sha256=row["receipt_sha256"],
                             official_valid=info["official_valid"], success=info["success"],
                             status="failed" if row["receipt"].endswith("/failed.json") else "completed",
                             trace_verified=False, pixels_verified=False, events_known=False))


def _read(folder, name):
    return parse((folder / name).read_bytes())


def _evaluate(folder, info, out):
    row, gaps, diagnostics = out["episode"], out["gaps"], out["diagnostics"]
    available = set(info["sha256"])
    if not info["official_valid"]:
        gaps.append("no_official_verdict")
        return
    if "results.json" not in available:
        gaps.append("missing_native_report")
        return
    native = _read(folder, "results.json")
    ep = official(info, native)
    row.update(reason=ep["reason"], terminated=ep["terminated"], truncated=ep["truncated"])
    diagnostics["official_verified"] = True
    required = {"reset_entered.json", "reset.json", "trace.json", "goals.json", "trajectory.npz"}
    if not required <= available:
        gaps.extend(f"missing:{name}" for name in sorted(required-available))
        return
    tr, goals, z, checks = read_trace(folder, info, ep)
    if "success_contract" in native:
        require(native["success_contract"] == tr["score"], "inconsistent score contract")
    row.update(trace_verified=True, **movement(z["arm_processed"], z["finger_processed"], z["joints"]))
    diagnostics.update(checks)
    out["initial"], out["reset"] = tr["initial"], tr["reset"]
    requests, touch = {}, None
    if "requests.json" in available:
        requests = validate_requests(_read(folder, "requests.json"), info, z)
        out["requests"] = [dict(t=t, noise_sha256=r["noise_sha256"],
                                rgb_indices=r["rgb_indices"], touch_indices=r["touch_indices"],
                                prediction_sha256=r["prediction_sha256"], latency_ms=r["latency_ms"],
                                tactile_stats=r["tactile_stats"]) for t, r in requests.items()]
        diagnostics["requests"] = len(requests)
    else:
        gaps.append("missing:requests.json")
    required = {"frames.json", *(f"raw/{k}.rgb" for k in SHAPES)}
    if required <= available:
        touch, pixels = sensors(folder, tr, requests)
        diagnostics.update(pixels)
        row["pixels_verified"] = True
    else:
        gaps.extend(f"missing:{name}" for name in sorted(required-available))
    fk = tcp(z)
    diagnostics.update(fk_um=fk["fk_um"], fk_urad=fk["fk_urad"])
    metrics, events, caps = behavior(z, info["mode"], requests=requests, touch=touch, fk=fk)
    row.update(metrics, events_known=True)
    out.update(events=events, objects=caps)
    place, mismatches = placement(z, goals, metrics["target_lift_i"])
    row.update(place)
    diagnostics["official_recheck_disagreements"] = mismatches
    if any(mismatches.values()):
        gaps.append("geometry_or_stability_disagrees_with_native")


def score(run, key, index, accepted_sha):
    """A receipt mismatch is fatal. An acknowledged missing modality is a recorded gap."""
    require(key in EPISODES and key in index, "not accepted by controller")
    row = index[key]
    train = receipt(run, index[key.model])
    require(train["policy_sha256"] == row["policy_sha256"], "different terminal weights")
    info = receipt(run, row)
    entries = inventory(run, row, info)
    out = _record(info, row, accepted_sha, entries)
    out["train_receipt_sha256"] = index[key.model]["receipt_sha256"]
    _evaluate(run / key.directory, info, out)
    out["gaps"] = list(dict.fromkeys(out["gaps"]))
    out["verified"] = bool(info["archive_complete"] and out["episode"]["status"] == "completed"
                           and not out["gaps"] and NATIVE <= set(info["sha256"])
                           and out["episode"]["trace_verified"] and out["episode"]["pixels_verified"]
                           and out["episode"]["events_known"])
    return out


def saved_score(run, key, index):
    require(key in index and key in EPISODES, "unaccepted scene")
    path = score_path(run, key)
    require(path.resolve() == path and path.is_file(), f"missing score {key.identifier}")
    data = parse(path.read_bytes())
    require(data["accepted"] == index[key] and data["project"] == PROJECT
            and data["protocol_sha256"] == PROTOCOL and data["metrics_sha256"] == METRICS
            and data["train_receipt_sha256"] == index[key.model]["receipt_sha256"],
            "stale scene score")
    same_identity(data["episode"], index[key])
    return data


def publish_score(run, key, index, accepted_sha):
    dest = score_path(run, key)
    output_path(run, dest)
    result = score(run, key, index, accepted_sha)
    atomic(dest, encoded(result))
    return dict(path=str(dest.relative_to(run)), sha256=filehash(dest), verified=result["verified"],
                success=result["episode"]["success"], steps=result["episode"]["steps"],
                gaps=result["gaps"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    cmds = parser.add_subparsers(dest="command", required=True)
    single = cmds.add_parser("score", help="verify and score a single accepted archive")
    single.add_argument("--run", type=Path, required=True)
    single.add_argument("--window", choices=tuple(OFFSETS), required=True)
    single.add_argument("--mode", choices=MODES, required=True)
    single.add_argument("--scene", type=int, choices=SCENES, required=True)
    summary = cmds.add_parser("tables", help="assemble the accepted scores and planned placeholders")
    summary.add_argument("--run", type=Path, required=True)
    summary.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == "", 'set CUDA_VISIBLE_DEVICES=""')
    cv2.setNumThreads(1)
    run = args.run.absolute()
    index, accepted_sha = read_index(run)
    if args.command == "tables":
        from recog07_freeze_report_tables import publish
        result = publish(run, args.out.absolute(), index, accepted_sha)
    else:
        result = publish_score(run, Key(args.window, args.mode, args.scene), index, accepted_sha)
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
