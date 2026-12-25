"""Independently audit clocks, event clips, denominators and visibility without sampling candidates."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from io import BytesIO
import json
import os
from pathlib import Path
import subprocess
import sys
import zipfile

import av
import cv2
import h5py
import numpy as np
import scipy

from timeline_recog_inputs import (BASE, BENCH, CAMERAS, CAPS, METHOD_SHA, PADS, PROTOCOL_SHA,
                                    check, check_hash, episode_lock, json_at, plan, read_csv,
                                    require_cpu, sha, write_csv, write_json)
from timeline_recog_pixels import CUES, POSITION
from tacloop.datasets.tacmind import _h264_rows


def independent_contacts(gel):
    """Find all five-tick positive sliding windows. Adjacent windows share four ticks."""
    p = (np.linalg.norm(gel[1:], axis=-1) > 0).reshape(-1, 2, 3)
    found = []
    for j, cap in enumerate(CAPS):
        any_five = np.convolve(p[:, :, j].any(1).astype(int), np.ones(5), "valid") == 5
        both_five = np.convolve(p[:, :, j].all(1).astype(int), np.ones(5), "valid") == 5
        hits = np.flatnonzero(any_five)
        if not len(hits):
            continue
        for run in np.split(hits, np.flatnonzero(np.diff(hits) >= 15)+1):
            a, b = int(run[0]), int(run[-1])
            bilateral = np.flatnonzero(both_five[a:b+1])
            found.append((a+1, b+5, cap, int(bilateral[0])+a+1 if len(bilateral) else None))
    return sorted(found)


def unique(rows, fields):
    items = {tuple(r[k] for k in fields): r for r in rows}
    check(len(items) == len(rows), ("duplicate keys", fields))
    return items


def validate_contacts(z, rows):
    found = independent_contacts(z["gel"])
    actual = [(int(r["first_touch_tick"]), int(r["last_touch_tick"]), r["cap"],
               int(r["bilateral_tick"]) if r["bilateral_tick"] else None) for r in rows]
    check(found == actual, "independent dwell mismatch")
    for r in rows:
        onset = int(r["first_touch_tick"])
        check(int(r["confirm_tick"]) == onset+4, "contact confirmation")
        if r["t"]:
            t, u = int(r["t"]), int(r["touch_frame"])
            v = int(r["touch_confirm_frame"])
            check(v == u+1 and 0 <= t-u < 32 and t % 4 == 0, "tactile dwell")
            boundary = max((onset+8)//5, v)
            check(t-4 < boundary <= t and t == int(r["first_read_t"]), "earliest causal request")
            if r["commit_frame"]:
                deadline = int(r["last_adjustable_t"])
                check(deadline == int(r["commit_frame"])//4*4 and
                      (t <= deadline) == (r["adjustable"] == "1"), "generation deadline")
        if r["image_status"] == "no_tactile_archive":
            check(not r["t"] and r["tactile_reliable"] == "-1", "missing tactile supplied")


def reference_frames(root, run, job, record, cache):
    """Read a short original boundary against the repository decoder on each source type."""
    t = int(record["t"])
    with np.load(cache, allow_pickle=False) as z:
        i = int(np.flatnonzero(z["frame"] == t)[0])
        clip = {k: z[k][i-1:i+1] for k in CAMERAS+PADS}
    path = root/job["source"]
    check(t >= 1 and job["episode"] == record["episode"], "raw spot check")
    with episode_lock(run):
        if job["split"] == "dev":
            from PIL import Image
            with zipfile.ZipFile(path.with_name("rgb.zip")) as f:
                for k in CAMERAS+PADS:
                    ext = "jpg" if k in CAMERAS else "png"
                    for frame in (t-1, t):
                        px = np.asarray(Image.open(BytesIO(f.read(f"{k}/{frame:05d}.{ext}"))).convert("RGB"))
                        np.testing.assert_array_equal(px, clip[k][frame-t+1])
        else:
            check_hash(path, job["sha256"])
            with h5py.File(path, "r") as h:
                for k in CAMERAS+PADS:
                    px = _h264_rows(h["data/demo_0/obs"][k], slice(t-1, t+1))
                    np.testing.assert_array_equal(px, clip[k])
    return 8


def verify_clip(path, z, low, high):
    with np.load(path, allow_pickle=False) as f:
        check(set(f.files) == set(CAMERAS+PADS) | {"frame"}, "unexpected blind content")
        np.testing.assert_array_equal(f["frame"], np.arange(low, high))
        for view in CAMERAS:
            rgb = f[view]
            check(rgb.shape == (high-low, 448, 448, 3) and rgb.dtype == np.uint8, "bad RGB shape")
        for j, side in enumerate(PADS):
            pads = f[side]
            check(pads.shape == (high-low, 240, 320, 3) and pads.dtype == np.uint8, "bad pad shape")
            gray = np.stack([cv2.resize(cv2.cvtColor(x, cv2.COLOR_RGB2GRAY),
                                        (16, 28), interpolation=cv2.INTER_AREA) for x in pads])
            np.testing.assert_array_equal(gray, z["touch"][low:high, j])
    return high-low


def verify_sources(root, run, out, jobs, events, requests):
    ready = {}
    for stage in ("schema", "method", "clock", "train_raw", "blind", "events", "evidence", "paths"):
        file = out/f"READY_{stage}.json"
        receipt = json_at(file)
        for path, digest in receipt["files"].items():
            check_hash(out/path, digest)
        ready[stage] = sha(file)
    manifest = read_csv(out/"blind_manifest.csv")
    unique(manifest, ("file",))
    for i, item in enumerate(manifest):
        check_hash(out/item["file"], item["sha256"])
        if (i+1) % 100 == 0:
            print("checked hashes", i+1, flush=True)
    totals = Counter()
    spot = {}
    tails = defaultdict(list)
    for row in read_csv(out/"blind/tail.csv"):
        tails[row["blind_id"]].append(row)
    for job in jobs:
        name, part, n = job["episode"], job["split"], job["n_frames"]
        file = out/"numeric"/(name.replace("/", "_")+".npz")
        info = json_at(file.with_suffix(".json"))
        check(all(info[k] == v for k, v in job.items()), "job identity")
        with np.load(file, allow_pickle=False) as stream:
            z = dict(stream)
        rows = events[name]
        validate_contacts(z, rows)
        check(sum(int(e["primary"]) for e in rows) == 1, "primary count")
        selected = next((e for e in rows if e["tactile_reliable"] == e["adjustable"] == "1"), rows[0])
        check(selected["primary"] == "1", "primary choice")
        ticks = (z["clock"]-z["clock"][0, -1])*100
        np.testing.assert_allclose(ticks.ravel(), np.arange(-4, ticks.size-4), rtol=0, atol=1e-5)
        grid = list(range(0, n if part == "dev" else n-15, 4))
        check(grid == [int(r["t"]) for r in requests[name]], "incomplete request grid")
        for t, r in zip(grid, requests[name]):
            check(int(r["observation_t"]) == t and int(r["prefix_stop"]) == min(t+4, n)
                  and int(r["history_start"]) == max(t-31, 0) and
                  int(r["touch_pad"])+t-int(r["history_start"])+1 == 32 and
                  abs(float(r["source_s"])-z["clock"][t, -1]) < 1e-7, "history mismatch")
        for e in rows:
            identifier = e["blind_id"]
            if not identifier:
                check(not info["has_rgb"] and e["cue_reliable"] == "-1", "missing visual input")
                continue
            cache = out/"blind"/(identifier+".npz")
            start, stop = int(e["start"]), int(e["stop"])
            totals["clip_frames"] += verify_clip(cache, z, start, stop)
            if part not in spot and e["primary"] == "1" and e["t"]:
                spot[part] = reference_frames(root, run, job, e, cache)
            if identifier in tails:
                appendix = tails.pop(identifier)
                check([int(t["frame"]) for t in appendix] == list(range(stop, int(appendix[-1]["stop"]))),
                      "non-contiguous supplement")
                extended = int(appendix[-1]["stop"])
                totals["tail_frames"] += verify_clip(out/appendix[0]["cache"], z, stop, extended)
                stop = extended
            if e["adjustable"] == "1":
                check(start <= max(0, int(e["t"])-31) and int(e["last_adjustable_t"]) < stop,
                      "insufficient decision history")
            totals["clips"] += 1
        totals["episodes"] += 1
        totals["events"] += len(rows)
        totals["force_subsamples_including_initial_history"] += ticks.size
        totals["pre_action_frames"] += n
        totals["requests_or_projections"] += len(grid)
    check(not tails and sum(spot.values()) == 24, "unverified streams")
    return dict(stage_receipts=ready, manifest_files=len(manifest), source_spot_image_count=spot,
                **totals)


def event_frames(out, events):
    by_id = {r["event_id"]: r for rows in events.values() for r in rows}
    initial = unique(read_csv(out/"initial_visibility.csv"), ("episode", "view", "cue"))
    indices = {e: (int(r["start"]), int(r["stop"])) for e, r in by_id.items()}
    table = {}
    for name in ("visibility.csv", "visibility_extra.csv"):
        with (out/name).open() as f:
            for r in csv.DictReader(f):
                eid, frame, view, cue = r["event_id"], int(r["frame"]), r["view"], r["cue"]
                event = by_id[eid]
                start, stop = indices[eid]
                high = int(event["last_adjustable_t"] or 0)+1
                check(((start <= frame < stop) if name == "visibility.csv" else (stop <= frame < high))
                      and view in CAMERAS and cue in CUES and r["episode"] == event["episode"]
                      and int(r["primary_cue"]) == int(cue in event["primary_cues"].split("|")),
                      "bad frame identity")
                v, raw, small = (int(r[k]) for k in ("visible", "raw_visible", "policy_only"))
                check(v == (raw if raw == small else -1) and v in (-1, 0, 1), "resolution disagreement")
                check(bool(event["blind_id"]) or v == -1, "missing video bias")
                ix = (eid, frame, view, cue)
                check(ix not in table, "duplicate pixel vote")
                table[ix] = v
    bounds = []
    expected = 0
    for eid, e in by_id.items():
        start, stop = indices[eid]
        if e["adjustable"] == "1":
            stop = max(stop, int(e["last_adjustable_t"])+1)
        expected += (stop-start)*len(CUES)*2
        t = int(e["t"]) if e["t"] else None
        for cue in CUES:
            for view in CAMERAS:
                values = [table[eid, f, view, cue] for f in range(start, stop)]
                yes = [i+start for i, v in enumerate(values) if v == 1]
                early = [f for f in yes if f*5 < int(e["first_touch_tick"])]
                past = [f for f in yes if t is not None and f < t]
                bounds.append(dict(split=e["split"], episode=e["episode"], event_id=eid, view=view,
                                   cue=cue, primary_cue=int(cue in e["primary_cues"].split("|")),
                                   seen_frame0=initial[e["episode"], view, cue]["visible"],
                                   clip_start=start, clip_stop=stop,
                                   first_in_clip=min(yes, default=None), last_in_clip=max(yes, default=None),
                                   last_pre_contact=max(early, default=None),
                                   last_before_request=max(past, default=None),
                                   visible_frames=len(yes), absent_frames=values.count(0),
                                   unknown_frames=values.count(-1), t=t,
                                   current=values[t-start] if t is not None else None))
            if t is not None and cue in e["primary_cues"].split("|"):
                votes = [table[eid, t, k, cue] for k in CAMERAS]
                result = 1 if 1 in votes else 0 if votes == [0, 0] else -1
                check(result == json.loads(e["current_joint"])[cue], "binocular disagreement")
    check(expected == len(table), "frame count")
    return bounds, expected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--dest", type=Path, required=True)
    args = parser.parse_args()
    require_cpu()
    root = Path(os.environ["CASR_EVIDENCE_REPO"])
    run, out, dest = args.run.resolve(), args.out.resolve(), args.dest.resolve()
    check(out.is_relative_to(run/"recog") and dest.is_relative_to(run/"recog"), "output")
    check(not (dest/"checks.json").exists(), "duplicate verification")
    os.environ["HDF5_PLUGIN_PATH"] = str(root/BENCH/"deps/hdf5plugin/plugins")
    jobs = plan(root, run)
    inventory = read_csv(out/"inventory.csv")
    unique(inventory, ("episode",))
    check({r["episode"] for r in inventory} == {j["episode"] for j in jobs}, "scope")
    events = defaultdict(list)
    requests = defaultdict(list)
    for r in read_csv(out/"events.csv"):
        events[r["episode"]].append(r)
    for r in read_csv(out/"requests.csv"):
        requests[r["episode"]].append(r)
    check(set(events) == set(requests) == {j["episode"] for j in jobs}, "missing episode")
    report = verify_sources(root, run, out, jobs, events, requests)
    bounds, expected = event_frames(out, events)
    report.update(visibility_rows=expected, unique_cue_view_events=len(bounds),
                  independent_force_replay="matched", histogram_votes="no candidate scoring",
                  git=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                  base=BASE, method_sha256=METHOD_SHA, protocol_sha256=PROTOCOL_SHA,
                  libraries=dict(python=sys.version.split()[0], numpy=np.__version__, scipy=scipy.__version__,
                                 h5py=h5py.__version__, av=av.__version__, opencv=cv2.__version__),
                  passed=True)
    write_csv(dest/"cue_bounds.csv", bounds)
    write_json(dest/"checks.json", report)
    print(report)


if __name__ == "__main__":
    main()
