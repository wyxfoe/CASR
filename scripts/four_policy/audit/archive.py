"""Read original simulation evidence once, then export path-free CPU inputs for the report."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from . import media, native, source
from .common import (ADAPT, ALL, HISTORY, NA, NEW, NF, PAPER, QUEUE, ROOT, T, U, digest,
                     expect, index, read, require, save_json, write)
from .history import episodes, historical, layouts
from .packets import load
from .receipts import combine, key, public, supplement, weights
from .sim import CONTROLS

DETAILS = ("terminal_recomputed", "stage", "diagnostic", "goal", "target_lift_i", "initial_pose_sha256", "reset_linf_mm",
           "frames", "requests", "prefix_start", "prefix_length", "requests_checked", "noise_requests",
           "noise_sha256", "sensor_evidence", "decoded_frames", "native_video_sha256", "native_decoded_frames",
           "ready_sha256", "summary_sha256", "revision", "manifest_sha256", "completed_sha256", "job_sha256")


def initial_pairs(poses, books):
    """Distinguish same scene IDs from equal measured initial states. No state vectors leave memory."""
    for k in sorted(poses):
        task, method, seed, scene = k
        if method != "NF":
            continue
        q, objects = poses[k]
        for mode in CONTROLS:
            other = task, mode, seed, scene
            if other not in poses:
                continue
            q2, objects2 = poses[other]
            distance = np.linalg.norm(objects[:, :3]-objects2[:, :3], axis=1)*1000
            angles = (native.rotation(objects[:, 3:7]).inv()*native.rotation(objects2[:, 3:7])).magnitude()*1000
            j = 0 if task == U else 1
            yield dict(task=task, queue=QUEUE[scene], method="CASR", control=PAPER[mode],
                       train_seed=seed, scene_id=scene, casr_book=books[k], control_book=books[other],
                       boundary="post_pre_move" if task == U else "post_settle",
                       joint_linf_mrad=float(np.abs(q-q2).max()*1000), target_xyz_mm=float(distance[j]),
                       target_rotation_mrad=float(angles[j]), max_object_xyz_mm=float(distance.max()))


def proof(row, details):
    out = public(row)
    out["native_sha256"] = details.get("native_sha256", NA)
    out.update({name: details.get(name, NA) for name in DETAILS})
    return out


def incomplete(path, k, book, geometry):
    """Preserve a valid native terminal even if the producer reported an archive failure."""
    found = []
    for name in ("failed.json", "terminal.json"):
        if (path/name).is_file():
            item = load(path/name)
            if item.get("official_valid") is True:
                found.append((name, item))
    if not found:
        return None
    name, first = found[0]
    identity = source.ids(k, first)
    end = native.outcome(k[0], first)
    for _, item in found:
        expect(item, **identity, **end)
    data = dict(**identity, **end, archive_ok=0, official_valid=True, receipt_sha256=digest(path/name),
                terminal_recomputed=0, sensor_evidence="incomplete")
    return proof(supplement(data, book, geometry), data), None


def new_record(run, k, book, geometry, deep):
    path = run/"rollout"/source.relative(k)
    receipt = path/"completed.json"
    if not receipt.is_file():
        return incomplete(path, k, book, geometry)
    require(not (path/"failed.json").exists(), "conflicting completion and failure stamps")
    record = load(receipt)
    identity = source.ids(k, record)
    expect(record, consumed=True, official_valid=True, archive_complete=True, gaps=[])
    source.bind_training(run, k, identity)
    raw, pose = source.verify_trajectory(path, k, identity["checkpoint_sha256"], record["sha256"],
                                         record, identity, geometry.get(k[3]), run, book, deep)
    raw.update(identity, terminal_recomputed=1, official_valid=True, receipt_sha256=digest(receipt))
    raw.update(media.verify(run, path, book, identity, raw))
    row = supplement(raw, book, geometry)
    return proof(row, raw), pose


def decoded_prior(prior, rows):
    """The actual MP4 is still rehashed. Only the expensive decode can be reused."""
    verified = index(rows, key)
    require(verified.keys() == HISTORY, "expected 220 historical movie rows")
    counts = {}
    for k, r in prior.items():
        n = str(r["steps"]+1) if r["video"] != NA else NA
        expect(verified[k], book=r["source_id"], video_sha256=r["video_sha256"], decoded_frames=n,
               receipt_sha256=r["receipt_sha256"], trajectory_sha256=r["trajectory_sha256"])
        counts[k] = int(n) if n != NA else NA
    return counts


def collect(runs, run=None, *, root=ROOT, deep=True, decode_history=False, prior_movies=None):
    geometry = layouts(root/ADAPT/"data")
    frozen = episodes(root/NF/"tables/per_episode.csv")
    ledger = episodes(root/NF/"tables/job_ledger.csv", "policy")
    books = {k: row["book"] for k, row in ledger.items()}
    priors = index(historical(root), key)
    counts = decoded_prior(priors, prior_movies) if prior_movies is not None else {}
    pending = set()
    if run is not None:
        # Take a fixed key snapshot. A later atomic arrival belongs to the next pass.
        pending = {k for k in NEW if any((run/"rollout"/source.relative(k)/f).is_file()
                                       for f in ("completed.json", "terminal.json", "failed.json"))}
    checks, poses, gaps = [], {}, []
    for k in sorted(HISTORY | pending):
        try:
            if k in priors:
                row = priors[k]
                raw, pose = source.prior(runs, k, row, geometry.get(k[3]), frozen[k])
                raw["terminal_recomputed"] = 1
                if counts:
                    raw["decoded_frames"] = counts[k]
                if decode_history and row["video"] != NA:
                    raw["decoded_frames"] = media.decode(runs/row["video"], raw["frames"], 60 if k[0] == U else 20)
                verified = proof(row, raw)
            else:
                result = new_record(run, k, books[k], geometry, deep)
                if result is None:
                    gaps.append(dict(book=books[k], issue="no_valid_official_terminal"))
                    continue
                verified, pose = result
                if not verified["terminal_recomputed"] or verified["archive_ok"] != 1:
                    gaps.append(dict(book=books[k], issue="valid_terminal_incomplete_archive"))
            checks.append(verified)
            if pose is not None:
                poses[k] = pose
        except Exception as exc:
            raise ValueError(f"{books[k]} failed verification: {exc}") from exc
    new = [r for r in checks if key(r) in NEW]
    combined = combine(root, new)
    require(index(combined, key).keys() == index(checks, key).keys(), "receipt coverage mismatch")
    pairs = list(initial_pairs(poses, books))
    summary = dict(prior=len(priors), supplement=len(new), episodes=len(checks), missing=len(ALL)-len(checks),
                   successes=sum(r["success"] for r in checks), weights=len(weights(combined)),
                   terminals_recomputed=sum(r["terminal_recomputed"] for r in checks),
                   actual_reset_pairs=len(pairs), gaps=len(gaps),
                   sensor_evidence=dict(Counter(r["sensor_evidence"] for r in checks)),
                   decoded_movies=sum(r["decoded_frames"] != NA for r in checks),
                   native_movies=sum(r["native_decoded_frames"] != NA for r in checks),
                   noise_requests=sum(r["noise_requests"] for r in checks if r["noise_requests"] != NA))
    return checks, new, pairs, gaps, summary


def export(out, checks, new, pairs, gaps, summary):
    out.mkdir(parents=True)
    write(out/"native_checks.csv", checks)
    write(out/"new_episodes.csv", new, list(checks[0]))
    write(out/"sim_reset_pairs.csv", pairs)
    write(out/"archive_gaps.csv", gaps, ["book", "issue"])
    save_json(out/"archive_summary.json", summary)
    files = sorted(out.iterdir())
    with (out/"archive_SHA256SUMS").open("x", encoding="ascii") as dest:
        for path in files:
            dest.write(f"{digest(path)}  {path.name}\n")


def main():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--runs", type=Path, required=True, help="historical runs root")
    p.add_argument("--run", type=Path, help="current run root with rollout, train, media and packed")
    p.add_argument("--results", type=Path, default=ROOT, help="historical docs/results root")
    p.add_argument("--out", type=Path, required=True, help="new directory for sanitized inputs")
    decode = p.add_mutually_exclusive_group()
    decode.add_argument("--decode-history", action="store_true", help="also decode available historical movies")
    decode.add_argument("--prior-movies", type=Path, help="prior-only native_checks.csv from --decode-history")
    p.add_argument("--quick-streams", action="store_true", help="preview only, skip large raw Recog payloads")
    p.add_argument("--require-complete", action="store_true")
    args = p.parse_args()
    require(not args.out.exists(), "choose a fresh output directory")
    require(not (args.quick_streams and args.require_complete), "final audit requires raw streams")
    data = collect(args.runs, args.run, root=args.results, deep=not args.quick_streams,
                   decode_history=args.decode_history, prior_movies=read(args.prior_movies) if args.prior_movies else None)
    export(args.out, *data)
    summary = data[-1]
    print(json.dumps(summary, sort_keys=True))
    if args.require_complete:
        require(summary["terminals_recomputed"] == 300 and summary["weights"] == 24
                and summary["actual_reset_pairs"] == 225 and summary["gaps"] == 0,
                "incomplete terminal or media evidence")


if __name__ == "__main__":
    main()
