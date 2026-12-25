"""Complete the later-request tails and retain image changes not assigned to a force event."""
from __future__ import annotations

import argparse
from collections import Counter
from io import BytesIO
import os
from pathlib import Path
import subprocess

import numpy as np

from timeline_recog_blind import verified_numeric
from timeline_recog_collect import policy_pad, spans
from timeline_recog_events import SIDES, first, req
from timeline_recog_evidence import key, view_rows
from timeline_recog_inputs import (
    BASE, CAMERAS, CAPS, METHOD_SHA, PADS, PROTOCOL_SHA, check, check_hash,
    decode_zip, episode_lock, json_at, read_csv, require_cpu, sha,
    write_csv, write_json, write_npz,
)
from timeline_recog_pixels import classify_frame


def tails(root, run, out, info, z, fk, e):
    start, stop = e["stop"], e["last_adjustable_t"]+1
    check(info["split"] == "dev" and info["has_rgb"] and stop <= info["n_frames"], "tail source")
    path = (root/info["source"]).with_name("rgb.zip")
    mask = np.zeros(info["n_frames"], bool)
    mask[start:stop] = True
    arrays = {}
    with episode_lock(run):
        check_hash(path, info["zip_sha256"])
        with path.open("rb") as stream:
            archive = stream.read()
    for k in CAMERAS+PADS:
        arrays[k] = np.stack([x for _, x in decode_zip(archive, k, mask)])
    for side, name in enumerate(PADS):
        np.testing.assert_array_equal(z["touch"][start:stop, side],
                                      np.stack([policy_pad(x) for x in arrays[name]]))
    frames = np.arange(start, stop)
    cache = "blind/tail_"+e["blind_id"]+".npz"
    write_npz(out/cache, frame=frames, **arrays)
    for i, t in enumerate(frames.tolist()):
        scores = classify_frame(fk, t, {k: arrays[k][i] for k in CAMERAS}, [])
        yield (dict(blind_id=e["blind_id"], frame=t, start=start, stop=stop, cache=cache),
               list(view_rows(e, t, scores, round(float(z["clock"][t, -1]), 9))))


def image_runs(info, z, series):
    if series is None:
        return
    limit = info["n_frames"] if info["split"] == "dev" else info["n_frames"]-15
    for j, side in enumerate(SIDES):
        for status, intervals in (
                ("pixel_change", spans(series["changed"][:, j])),
                ("threshold_crossing", spans(series["on"][:, j]))):
            for start, stop in intervals:
                confirm = start+1 if stop-start >= 2 and status == "threshold_crossing" else None
                causal = z["gel"][max(0, start-1):min(start+2, stop), :, j]
                loaded_caps = np.flatnonzero(np.any(causal != 0, axis=(0, 1, 3)))
                yield dict(**key(info), side=side, kind=status, start=start, stop=stop,
                           start_source_s=round(float(z["clock"][start, -1]), 9),
                           confirm_frame=confirm, first_raw_request=req(start, limit),
                           image_pair_request=req(confirm, limit), policy_path=(
                               "offline" if info["split"] != "dev" else
                               "disabled" if info["policy"] == "vision" else "enabled"),
                           peak_mae=float(series["mae"][start:stop, j].max()),
                           loaded_filters_near_image_onset="|".join(CAPS[k] for k in loaded_caps))


def _request_after(value, limit):
    return req(value, limit) if value is not None else None


def paths(info, z, fk, events, series):
    n = info["n_frames"]
    dev = info["split"] == "dev"
    limit = n if dev else n-15
    any_change = first(series["changed"].any(1)) if series else None
    image_pairs = sorted((a, j, b) for j, runs in enumerate(series["runs"] if series else [])
                         for a, b in runs)
    first_pair = image_pairs[0][0] if image_pairs else None
    for i, e in enumerate(events):
        a, b = e["first_touch_tick"], e["last_touch_tick"]
        boundary = (a+4)//5
        j = CAPS.index(e["cap"])
        slot = int(e["slot"][1:]) if e["slot"] else None
        approach = None
        if slot is not None:
            near = np.linalg.norm(fk["raw"]-fk["roots"][:n, slot], axis=-1) <= 60
            segments = [(start, stop) for start, stop in spans(near, 3) if start <= boundary]
            if segments and segments[-1][1] >= boundary-1:
                approach = segments[-1][0]
        changes = [(u, side, v) for u, side, v in image_pairs if u <= (b+4)//5+1 and v > boundary-1]
        image_start = min((u for u, _, _ in changes), default=None)
        gel_by_step = np.any(z["gel"][:, :, :, j] != 0, axis=(1, 2, 3))
        first_force_frame = first(gel_by_step[1:], offset=1)
        change_t = _request_after(image_start+1 if image_start is not None else None, limit)
        t = e["t"]
        receipt = ("projected" if not dev else "disabled" if info["policy"] == "vision" else
                   "input_unknown" if t is None else "matched_prefix")
        yield dict(**key(info), event_id=e["event_id"], primary=e["primary"], cap=e["cap"],
                   slot=e["slot"], same_cap_approach_frame=approach,
                   same_cap_approach_source_t=approach//4*4 if approach is not None else None,
                   first_any_load_for_cap_frame=first_force_frame, first_touch_tick=a, confirm_tick=a+4,
                   onset_request=e["force_proxy_t"], confirm_request=e["force_confirmation_t"],
                   bilateral_tick=e["bilateral_tick"], bilateral_confirm_tick=e["bilateral_confirm_tick"],
                   earliest_episode_any_image_change=any_change, earliest_change_request=req(any_change, limit),
                   earliest_episode_sustained_image_frame=first_pair,
                   earliest_episode_pair_request=req(first_pair+1 if first_pair is not None else None, limit),
                   earliest_overlapping_image_run=image_start, overlapping_pair_request=change_t,
                   matched_image_start=e["touch_frame"], matched_image_confirm=e["touch_confirm_frame"],
                   matched_read_request=t, matched_route=receipt,
                   usable_actual_fusion_t=t if receipt == "matched_prefix" else None,
                   onset_to_image_ms=(e["touch_frame"]*5-a)*10 if t is not None else None,
                   onset_to_matched_request_ms=(t*5-a)*10 if t is not None else None,
                   last_adjustable_t=e["last_adjustable_t"], strict_previous_t=e["strict_previous_t"],
                   first_source_time=round(float(z["clock"][0, -1]), 9),
                   source_touch_s=e["touch_source_s"], source_confirm_s=e["confirm_source_s"],
                   commit_frame=e["commit_frame"], commit_source_t=e["commit_source_t"],
                   teacher_transition=e["teacher_resolution_frame"],
                   directional_departure=e["raw_departure_frame"], issue_request=e["command_request_t"],
                   reason=e["image_status"], n_overlapping_runs=len(changes))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    require_cpu()
    root = Path(os.environ["CASR_EVIDENCE_REPO"])
    run, out = args.run.resolve(), args.out.resolve()
    check(out.is_relative_to(run/"recog"), "output")
    for k, h in json_at(out/"READY_evidence.json")["files"].items():
        check_hash(out/k, h)
    tail_index, tail_vis, channels, runs = [], [], [], []
    for info, z, fk, events, series, _ in verified_numeric(root, run, out):
        runs.extend(image_runs(info, z, series))
        channels.extend(paths(info, z, fk, events, series))
        for event in events:
            if event["adjustable"] == 1 and event["last_adjustable_t"] >= event["stop"]:
                for row, evidence in tails(root, run, out, info, z, fk, event):
                    tail_index.append(row)
                    tail_vis.extend(evidence)
    check(len(channels) == len(read_csv(out/"events.csv")), "event paths")
    package = {"visibility_extra.csv":tail_vis, "blind/tail.csv":tail_index,
               "sensor_paths.csv":channels, "image_runs.csv":runs}
    for path, data in package.items():
        write_csv(out/path, data)
    files = set(package) | {r["cache"] for r in tail_index}
    ready = dict(stage="paths", role="A", base=BASE, protocol_sha256=PROTOCOL_SHA,
                 method_sha256=METHOD_SHA, git=subprocess.check_output(
                     ["git", "rev-parse", "HEAD"], text=True).strip(),
                 denominators=dict(event_paths=len(channels), runs=len(runs),
                                   additional_frames=len(tail_index), additional_labels=len(tail_vis)),
                 files={p:sha(out/p) for p in sorted(files)},
                 gaps=["Extra rows cover only later adjustable requests. No changes to main windows.",
                       "Image runs may precede a sustained force event. Do not equate them."])
    write_json(out/"READY_paths.json", ready)
    print(ready["denominators"])


if __name__ == "__main__":
    main()
