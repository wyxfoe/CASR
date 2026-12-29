"""Export de-identified clock and view evidence from the final local archive only."""
from __future__ import annotations

import argparse
from pathlib import Path

from .frozen import Final, binocular, check, digest, joined, number, seal, verified, verified_archive, write


def geometry_for_clip(native, hashes, rgb0, steps, slot):
    import numpy as np
    from timeline_recog_geometry import geometry

    trace = verified(native / "trace.json", hashes["trace.json"])
    trajectory = native / "trajectory.npz"
    check(digest(trajectory) == hashes["trajectory.npz"], "trajectory changed")
    names = dict(base="robot_base", ee="ee", objects="objects", destination="destination",
                 q="joints", raw="raw_targets", sent="arm_processed")
    with np.load(trajectory, allow_pickle=False) as z:
        data = {k: z[name][:steps] for k, name in names.items()}
    info = dict(n_frames=steps, split="dev", cameras=trace["contract"]["cameras"], has_rgb=True)
    fk = geometry(info, dict(data, agentview_initial=rgb0))
    check(fk["reg_valid"] and fk["by_slot"][slot] == 1, "video registration failed")
    return fk


def video_views(run, archive, hashes, times, slot):
    """Inspect selected native-size tiles once. These are compressed video checks only."""
    import av
    import cv2
    from timeline_recog_pixels import classify_frame

    cv2.setNumThreads(1)
    path = run / archive["video"]
    check(digest(path) == archive["video_sha256"], "video changed")
    frames = {0, *times}
    for t in times:
        frames.update(max(0, t - age) for age in range(31, 0, -2))
    result = {}
    with av.open(str(path)) as container:
        stream, = container.streams.video
        stream.thread_count = 1
        check((stream.width, stream.height, stream.average_rate) == (1280, 720, 20), "unexpected video")
        last = max(frames)
        for i, frame in enumerate(container.decode(stream)):
            check(not frame.is_corrupt and frame.pts * frame.time_base * 20 == i, "video clock or decoding error")
            if i in frames:
                rgb = frame.to_ndarray(format="rgb24")
                images = {"agentview": rgb[128:576, 20:468], "wristview": rgb[128:576, 480:928]}
                if i == 0:
                    fk = geometry_for_clip(run / archive["native"], hashes, images["agentview"],
                                           int(archive["steps"]), slot)
                measurements = classify_frame(fk, i, images, ())
                result[i] = tuple(measurements[name][f"position_s{slot}"][0] for name in images)
            if i >= last:
                break
    check(set(result) == frames, "short video")
    return result


def review_times(e, contacts, annotations):
    """All censored NF requests, plus unresolved turns and choices, with two reference times."""
    if e["mode"] != "NF":
        return {}
    if not e["selection_request_t"]:
        return {t: "no_choice" for t in range(0, int(e["steps"]), 4)}
    turns = {number(c["next_motion_request_t"]) for c in contacts}
    times = {}
    for row in annotations:
        t = int(row["t"])
        if row["current"] == "-1" or (row["current"] == "0" and not row["history_supplies_position"]):
            if t in turns or row["selection_request"] == "True":
                times[t] = "turn" if t in turns else "choice"
    if times:
        for t in (0, number(e["first_read_request_t"])):
            if t is not None:
                times.setdefault(t, "reference")
    return times


def review_video(run, final, k, hashes, requests):
    e, a = final.episodes[k], final.archive[k]
    times = review_times(e, final.contacts[k], final.annotations[k])
    if not times:
        return
    prior = {int(r["request"]): r for r in final.review.get(a["key"], [])}
    if not prior:
        views = video_views(run, a, hashes, times, int(e["target_slot"]))
    for t, reason in sorted(times.items()):
        if prior:
            r = prior[t]
            left, right = int(r["video_agent"]), int(r["video_wrist"])
            seen = r["video_visible_past"]
            unknown = None  # The published 9106 video table does not distinguish absent from uncertain history.
        else:
            left, right = views[t]
            past = sorted({j for j in requests[t // 4]["history_source_indices"] if j < t})
            seen = joined(j for j in past if binocular(*views[j]) == 1)
            unknown = joined(j for j in past if binocular(*views[j]) == -1)
        current = binocular(left, right)
        state = ("current" if current == 1 else "unknown" if current == -1 else "history_only" if seen
                 else "unknown" if unknown is None or unknown else "neither")
        yield dict(key=a["key"], queue=e["queue"], scene=e["scene"], seed=e["seed"], t=t, reason=reason,
                   source="published_9106" if prior else "mp4", video_agent=left, video_wrist=right,
                   video_visible_past=seen, video_unknown_past=unknown, video_position=state)


def extract(source, run, out):
    final = Final(source)
    out.mkdir(parents=True)
    audits, original, video, diagnostics = [], [], [], []
    for k, hashes, requests, views in verified_archive(run, final):
        e, a = final.episodes[k], final.archive[k]
        key = a["key"]
        audits.append(dict(key=key, requests=len(requests), requests_sha256=hashes["requests.json"],
                           frames_annotated=len(views), score_sha256=a["score_sha256"]))
        original.extend(dict(key=key, frame=i, agent=x, wrist=y) for i, (x, y) in sorted(views.items()))
        video.extend(review_video(run, final, k, hashes, requests))
        # Only the six preselected natural requests. No policy, observation, or prediction arrays.
        if k in ((9106, 1, "NF"), (9104, 1, "NF")):
            for t in ([52, 72, 120, 152] if k[0] == 9106 else [52, 64]):
                r = requests[t // 4]
                diagnostics.append(dict(key=key, request_t=t, noise_sha256=r["noise_sha256"],
                                        prediction_sha256=r["prediction_sha256"]))
    write(out / "request_audit.csv", audits)
    write(out / "views.csv.gz", original)
    write(out / "video_review.csv", video)
    write(out / "diagnostic_hashes.csv", diagnostics)
    seal(out)
    print(f"{len(audits)} episodes, {sum(r['requests'] for r in audits)} requests, "
          f"{len(original)} annotated frames, {len(video)} video checks")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "run", "out"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    extract(**vars(parser.parse_args()))
