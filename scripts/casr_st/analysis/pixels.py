"""Apply the original two-resolution annotator to both windows on the same 109 requests."""
from __future__ import annotations

import argparse
import hashlib
from collections import Counter
from pathlib import Path

import numpy as np

from scripts.paper_nf.C.extract import geometry_for_clip
from scripts.paper_nf.C.frozen import Final, binocular, verify_requests

from .core import (ADAPTIVE, RESULTS, check, digest, fraction, group_by, ident, ints, joined, key,
                   new_output, read_json, request_key, rows, seal, sha, short_indices, unique, verified, verify_sums, write)
from .history import find_raw, outcome

VIEWS = ("agentview", "wristview")
FRAME_FIELDS = ("key", "frame", "agentview", "wristview", "either", "agentview_sha256", "wristview_sha256")
SHAPE = (448, 448, 3)


def source_frames(items):
    needed = {0}
    for r in items:
        t = int(r["t"])
        needed.update([t, *ints(r["indices"]), *short_indices(t)])
    return sorted(needed)


def camera_frames(folder, hashes, count, needed):
    for name in VIEWS:
        path = folder / "raw" / f"{name}.rgb"
        check(not path.is_symlink() and path.stat().st_size == count * int(np.prod(SHAPE))
              and digest(path) == hashes[f"raw/{name}.rgb"], f"invalid lossless {name}")
        data = np.memmap(path, dtype=np.uint8, mode="r", shape=(count, *SHAPE))
        yield name, {i: data[i] for i in needed}


def measure(folder, e, items, native=None, sparse=None):
    """Verify both full camera streams, or exact indexed pixels against the native frame manifest."""
    import cv2
    from timeline_recog_pixels import classify_frame

    cv2.setNumThreads(1)
    native = native or folder
    receipt = verified(native / "completed.json", e["receipt_sha256"])
    hashes = receipt["sha256"]
    check(key(receipt) == key(e) and receipt["official_valid"] and receipt["archive_complete"]
          and receipt["checkpoint_sha256"] == e["checkpoint_sha256"]
          and hashes["trajectory.npz"] == e["trajectory_sha256"], "wrong camera source")
    plans = verified(native / "requests.json", hashes["requests.json"])
    verify_requests(e, plans)
    manifest = verified(native / "frames.json", hashes["frames.json"])
    count = int(e["steps"]) + 1
    needed = source_frames(items)
    if sparse is not None:
        with np.load(sparse, allow_pickle=False) as z:
            mapping = unique(enumerate(z["indices"].tolist()), lambda v: v[1])
            check(set(needed) <= mapping.keys(), "sparse frame set incomplete")
            views = {name: {i: data[mapping[i][0]] for i in needed}
                     for name in VIEWS for data in [z[name]]}
    else:
        views = dict(camera_frames(folder, hashes, count, needed))
    for i in needed:
        check(manifest[i]["t"] == i and 0 <= i < count, "unexpected frame index")
        for camera in VIEWS:
            x = views[camera][i]
            check(x.dtype == np.uint8 and x.shape == SHAPE
                  and hashlib.sha256(x.tobytes()).hexdigest() == manifest[i]["sha256"][camera],
                  f"incorrect source frame {camera}/{i}")
    slot = int(e["target_slot"])
    fk = geometry_for_clip(native, hashes, views["agentview"][0], count - 1, slot)
    for i in needed:
        result = classify_frame(fk, i, {c: views[c][i] for c in VIEWS}, ())
        a, b = (int(result[c][f"position_s{slot}"][0]) for c in VIEWS)
        yield dict(key=items[0]["key"], frame=i, agentview=a, wristview=b, either=binocular(a, b),
                   **{c + "_sha256": manifest[i]["sha256"][c] for c in VIEWS})


def compare(items, frame_rows):
    frames = unique(frame_rows, lambda r: (r["key"], int(r["frame"])))
    requested = {(r["key"], i) for r in items for i in source_frames([r])}
    check(frames.keys() <= requested, "unrequested source frame")
    for k, f in frames.items():
        check(binocular(int(f["agentview"]), int(f["wristview"])) == int(f["either"]), f"bad view {k}")
    output = []
    for r in items:
        t = int(r["t"])
        long, short = ints(r["indices"]), short_indices(t)
        base = dict(**ident(key(r)), key=r["key"], t=t, long_indices=joined(long), short_indices=joined(short))
        full = all((r["key"], i) in frames for i in source_frames([r]))
        if not full:
            output.append(dict(base, status="missing_raw", long=None, short=None, short_visible=None,
                               short_unknown=None))
            continue
        labels = {i: int(frames[r["key"], i]["either"]) for i in source_frames([r])}
        yes = {i for i, value in labels.items() if value == 1}
        unknown = {i for i, value in labels.items() if value == -1}
        check(labels[t] == 0 and sorted(yes.intersection(long)) == ints(r["visible_past"])
              and sorted(unknown.intersection(long)) == ints(r["unknown_past"])
              and outcome(long, yes, unknown) == r["result"], f"Long reannotation changed {request_key(r)}")
        output.append(dict(base, status="verified", long=r["result"], short=outcome(short, yes, unknown),
                           short_visible=joined(sorted(yes.intersection(short))),
                           short_unknown=joined(sorted(unknown.intersection(short)))))
    return output


def summarize(data):
    for sample in ("long", "short"):
        counts = Counter(r[sample] for r in data)
        yield dict(sampling=sample, frames=16, age_s=1.55 if sample == "long" else .8,
                   fixed_n=len(data), measured=len(data)-counts[None], missing_raw=counts[None],
                   **fraction(counts["visible"], len(data)-counts[None]), unknown=counts["unknown"],
                   absent=counts["absent"], full_fixed_pct=None if counts[None] else 100*counts["visible"]/len(data))


def fixed(history):
    items = [r for r in rows(history / "history_by_request.csv") if r["frames"] == "16"]
    check(len(unique(items, request_key)) == 109 and len(group_by(items, key)) == 12, "fixed subset changed")
    return items


def extract(history, roots, out, results=RESULTS, adaptive_run=None):
    verify_sums(history)
    items = fixed(history)
    final = Final(results / ADAPTIVE)
    signed = {}
    for root in roots:
        if (root / "manifest.json").is_file():
            records = unique(read_json(root / "manifest.json"), lambda r: r["key"])
            check(set(records) == {r["key"] for r in items}, "incomplete sparse archive manifest")
            signed[root] = records
    frames, needed = [], []
    for (m, seed, scene), group in sorted(group_by(items, key).items()):
        e, a = final.episodes[scene, seed, m], final.archive[scene, seed, m]
        folder = find_raw(roots, a)
        sparse = next((p for root in roots for p in (root / f"{m}_s{seed}/{scene}.npz", root / f"{a['key']}.npz")
                       if p.is_file()), None)
        needed.append(dict(**ident(key(e)), key=a["key"], archive=a["archive"], archive_sha256=a["archive_sha256"],
                           frames=joined(source_frames(group)), requests=len(group), available=int(bool(folder or sparse))))
        if sparse and sparse.parent in signed:
            meta = signed[sparse.parent][a["key"]]
            check(meta["sha256"] == digest(sparse) and meta["source"] == a["archive_sha256"]
                  and meta["frames"] == len(source_frames(group)), "unexpected sparse archive")
        if folder or sparse:
            check(folder or adaptive_run, "sparse snapshots need the signed native logs")
            native = adaptive_run / a["native"] if adaptive_run else None
            frames.extend(measure(folder, e, group, native, sparse))
    write(out / "frame_manifest.csv", needed)
    write(out / "frame_votes.csv", frames, FRAME_FIELDS)
    data = compare(items, frames)
    write(out / "same_input_requests.csv", data)
    write(out / "same_input_coverage.csv", summarize(data))


def build(history, same, out):
    """Reconstruct both windows from the controller's sealed dual-view votes."""
    verify_sums(same)
    items = fixed(history)
    groups = group_by(items, key)
    manifest = unique(rows(same / "frame_manifest.csv"), key)
    votes = list(rows(same / "frame_votes.csv"))
    check(groups.keys() == manifest.keys() and len(votes) == 757, "incomplete frame inventory")
    for k, frame_rows in groups.items():
        m = manifest[k]
        check(m["key"] == frame_rows[0]["key"] and m["available"] == "1"
              and ints(m["frames"]) == source_frames(frame_rows)
              and int(m["requests"]) == len(frame_rows), "changed source frames")
    check(all(sha(r[view + "_sha256"]) and r[view] in ("-1", "0", "1")
              for r in votes for view in VIEWS), "invalid frame vote")
    data = compare(items, votes)
    check(all(r["status"] == "verified" for r in data), "missing same-input raw")
    write(out / "same_input_requests.csv", data)
    write(out / "same_input_coverage.csv", summarize(data))
    for name in ("same_input_requests.csv", "same_input_coverage.csv"):
        check(digest(out / name) == digest(same / name), f"source vote mismatch {name}")
    eight = unique((r for r in rows(history / "history_by_request.csv") if r["frames"] == "8"), request_key)
    transitions = []
    for label in ("long", "long_last8"):
        for observed in ("visible", "unknown", "absent"):
            for short in ("visible", "unknown", "absent"):
                def first(r):
                    return r["long"] if label == "long" else eight[request_key(r)]["result"]
                subset = [r for r in data if first(r) == observed and r["short"] == short]
                transitions.append(dict(reference=label, result=observed, short=short,
                                        episodes=len({r["key"] for r in subset}),
                                        scenes=len({r["scene"] for r in subset}), **fraction(len(subset), len(data))))
    write(out / "same_input_pairs.csv", transitions)
    write(out / "short_vs_last8.csv",
          (dict(**ident(key(r)), t=r["t"], long_last8=eight[request_key(r)]["result"], short=r["short"],
                short_visible=r["short_visible"], short_unknown=r["short_unknown"])
           for r in data if eight[request_key(r)]["result"] != r["short"]))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--history", type=Path, required=True)
    p.add_argument("--raw-root", type=Path, action="append", default=[])
    p.add_argument("--adaptive-run", type=Path)
    p.add_argument("--results", type=Path, default=RESULTS)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    extract(args.history, args.raw_root, new_output(args.out), args.results, args.adaptive_run)
    seal(args.out)
