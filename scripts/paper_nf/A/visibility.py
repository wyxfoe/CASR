"""CPU-only current-view and issued-action evidence for one sealed external ACT run."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np

from adaptive_tac_archive import official
from adaptive_tac_score import stages
from ovtm_audit_signals import tcp
from paper_nf.A.archive import identity, trace
from recog07_freeze_rollout_io import hashes, publish, raw_arrays, sha_array
from tacmind_rollout import CAMERAS, PADS, read, require
from timeline_recog_collect import policy_pad
from timeline_recog_events import SIDES, tactile_series
from timeline_recog_geometry import geometry
from timeline_recog_pixels import binocular, classify_frame

LABELS = {1: "当前可见", 0: "当前不可见", -1: "不可判"}


def accepted(path, media):
    receipt = read(path / "completed.json")
    ids = identity(receipt)
    require(receipt["consumed"] is receipt["official_valid"] is receipt["archive_complete"] is True
            and not receipt["gaps"] and not (path / "failed.json").exists(), "unaccepted ACT receipt")
    ready = read(media / "READY")
    files = hashes(media)
    files.pop("READY")
    require(files == ready, "changed extract")
    summary, score = read(media / "summary.json"), read(media / "score.json")
    digests = hashes(path)
    sha = digests.pop("completed.json")
    require(digests == receipt["sha256"], "changed episode")
    report = read(path / "results.json")
    row = official(report, receipt)
    tr, goals, z, requests, reset = trace(path, receipt, report, row)
    expected = dict(ids, **{k: row[k] for k in ("steps", "reason", "success")})
    require(all(summary[k] == score["episode"][k] == receipt[k] == v for k, v in expected.items())
            and summary["receipt_sha256"] == score["receipt_sha256"] == sha
            and summary["score_sha256"] == ready["score.json"]
            and summary["native_sha256"] == score["native_sha256"] == digests["results.json"]
            and summary["trajectory_sha256"] == digests["trajectory.npz"]
            and summary["sensor_index_sha256"] == digests["frames.json"]
            and summary["official_valid"] is score["official_valid"] is score["checks"]["pixels_verified"] is True
            and summary["requests"] == receipt["requests"] == score["checks"]["verified_input_packets"] == len(requests)
            and summary["frames"] == receipt["frames"] == tr["steps"]+1
            and receipt["geometry"] == score["geometry"] == reset, "mismatched score and episode")
    views = raw_arrays(path, tr["steps"]+1)
    # Only a scoring diagnostic. The worker received the two full-color current pads.
    touch = np.stack([[policy_pad(a) for a in pair] for pair in zip(*(views[k] for k in PADS))])
    replay = stages(z, goals, ids["mode"], requests, touch)
    require(replay["events"] == score["events"]
            and all(score["episode"][k] == v for k, v in replay["episode"].items()
                    if not isinstance(v, float)), "stage clock mismatch")
    pads = tactile_series(dict(touch=touch, gel=z["gel_force_w"], case=z["case_force_w"])) if len(touch) >= 12 else None
    active = pads["on"] if pads and pads["valid"] else None
    for e in score["events"]:
        t = e["read_request_t"]
        e["same_pad_active_at_request"] = None if t is None else int(active[t, SIDES.index(e["touch_side"])])
    return summary, score, tr, z, requests, views, active


def projection(tr, z, views):
    """Use the same measured slot, moving centers and camera projections as adaptive_tac_visibility."""
    n = tr["steps"]
    data = dict(base=z["robot_base"][:n], ee=z["ee"][:n], objects=z["objects"][:n],
                destination=z["destination"][:n], q=z["joints"][:n], raw=z["raw_targets"],
                sent=z["arm_processed"], agentview_initial=views["agentview"][0])
    info = dict(n_frames=n, split="dev", has_rgb=True, cameras=tr["contract"]["cameras"])
    fk = geometry(info, data)
    slot = int(np.flatnonzero(fk["by_slot"] == 1)[0])
    require(slot == tr["layout"]["target_slot"], "settled target slot differs from generator")
    return fk, slot


def measure(fk, slot, views, t, request):
    require(request["rgb_indices"] == request["touch_indices"] == [t]
            and not request.get("history_source_indices"), "not current-only ACT")
    require(all(sha_array(views[k][t]) == request["input_sha256"][k] for k in CAMERAS + PADS),
            "input sensor mismatch")
    images = {k: views[k][t] for k in CAMERAS}
    pixels = classify_frame(fk, t, images, ())
    result = {}
    for k in CAMERAS:
        status, native, policy, reason = pixels[k][f"position_s{slot}"][:4]
        result.update({k: status, k+"_native": native, k+"_policy": policy, k+"_reason": reason})
    either = binocular(*(result[k] for k in CAMERAS))
    return dict(result, current=either, current_label=LABELS[either], hidden_both=int(either == 0))


def align(t, r, metrics, events):
    """One row per actual request, including no choice, post-choice and partial final prefixes."""
    selection, read_t = metrics["selection_request_t"], metrics["first_fusion_read_t"]
    phase = ("no_clear_selection" if selection is None else "before_selection" if t < selection
             else "at_selection" if t == selection else "after_selection")
    reads = [e for e in events if e["read_request_t"] == t]
    turns = [e for e in events if e["next_motion_request_t"] == t]
    end = t + r["executed"]
    for e in turns:
        require(e["rejection"] == 1 and e["reexploration"] in (0, 1)
                and t <= e["next_motion_t"] < end and e["cap"] != e["next_cap"], "invalid turn")
    if t == selection:
        require(t <= metrics["selection_t"] < end, "selection outside issued prefix")
    return dict(t=t, time_s=t*.05, action_start=t, action_end_exclusive=end, executed=r["executed"],
                rgb_indices=f"[{t}]", touch_indices=f"[{t}]", history_source_indices="[]",
                has_history=0, history_supplies_position=None, phase=phase,
                first_touch_tick=metrics["first_touch_tick"], first_read_request_t=read_t,
                first_fusion_read_t=read_t, first_rejection_confirm_i=metrics["first_rejection_confirm_i"],
                at_first_read=int(t == read_t), at_or_after_read=None if read_t is None else int(t >= read_t),
                read_events="|".join(str(e["event"]) for e in reads),
                read_side="|".join(e["touch_side"] for e in reads),
                same_pad_active_at_request="|".join(str(e["same_pad_active_at_request"]) for e in reads),
                selection=metrics["selection"], selection_t=metrics["selection_t"], selection_request_t=selection,
                at_selection=int(t == selection), at_first_turn=int(t == metrics["first_next_motion_request_t"]),
                at_turn=int(bool(turns)), next_motion_request_t=t if turns else None,
                turn_events="|".join(str(e["event"]) for e in turns),
                next_motion_t="|".join(str(e["next_motion_t"]) for e in turns),
                turn_from="|".join(e["cap"] for e in turns), turn_to="|".join(e["next_cap"] for e in turns),
                turn_new="|".join(str(e["reexploration"]) for e in turns),
                prediction_sha256=r["prediction_sha256"])


def actions(z, rows, events):
    fk = tcp(z)
    turns = {e["next_motion_t"]: e for e in events if e["next_motion_t"] is not None}
    for r in rows:
        for i in range(r["t"], r["action_end_exclusive"]):
            turn = turns.get(i, {})
            sent = fk["sent"][i] - fk["actual"][i]
            moved = fk["actual"][i+1] - fk["actual"][i]
            clipped = z["raw_targets"][i] != z["applied_targets"][i]
            yield {**{k: r[k] for k in ("queue", "mode", "seed", "scene", "current", "phase",
                                          "at_first_read", "at_or_after_read")},
                   "request_t": r["t"], "action_t": i, "offset": i-r["t"], "state_after": i+1,
                   "selection_action": int(i == r["selection_t"]), "turn_event": turn.get("event"),
                   "turn_to": turn.get("next_cap"), "turn_new": turn.get("reexploration"),
                   "command_sha256": sha_array(z["controller_command"][i]),
                   "arm_clipped": int(clipped[:7].any()), "gripper_clipped": int(clipped[7]),
                   "sent_opening_mm": float(z["finger_processed"][i].sum())*1000,
                   **{f"sent_d{k}_mm": v for k, v in zip("xyz", sent)},
                   **{f"actual_d{k}_mm": v for k, v in zip("xyz", moved)}}


def counts(rows):
    return dict(requests=len(rows), visible=sum(r["current"] == 1 for r in rows),
                hidden=sum(r["current"] == 0 for r in rows), unknown=sum(r["current"] == -1 for r in rows))


def table(path, rows):
    with path.open("x", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def export(path, score_path, out):
    cv2.setNumThreads(1)
    media = score_path if score_path.is_dir() else score_path.parent
    require(score_path == media or score_path.name == "score.json", "expected extract directory or score.json")
    require(not any(out.resolve().is_relative_to(p.resolve()) for p in (path, media)), "immutable inputs")
    summary, score, tr, z, requests, views, active = accepted(path, media)
    m, events = score["episode"], score["events"]
    fk, slot = projection(tr, z, views)
    ids = dict(queue=m["group"], mode=m["mode"], seed=m["seed"], scene=m["scene"])
    rows = [dict(ids, **align(t, r, m, events), **measure(fk, slot, views, t, r))
            for t, r in sorted(requests.items())]
    for row in rows:
        for j, side in enumerate(SIDES):
            row[side+"_pad_active"] = None if active is None else int(active[row["t"], j])
    issued = list(actions(z, rows, events))
    require([a["action_t"] for a in issued] == list(range(tr["steps"])) and
            sum(r["at_first_read"] for r in rows) == int(m["first_fusion_read_t"] is not None)
            and sum(r["at_selection"] for r in rows) == int(m["selection_t"] is not None)
            and sum(a["turn_event"] is not None for a in issued) ==
            sum(e["next_motion_t"] is not None for e in events), "incomplete action attribution")
    summary.update(queue=m["group"], target_slot=slot, fk_um=fk["fk_um"], registration_valid=fk["reg_valid"],
                   reprojection_mm=fk.get("reproj_max_mm"), cue="horizontal cap position only",
                   history="not_applicable", all_requests=counts(rows), actions=len(issued),
                   **{k: m[k] for k in ("first_touch_tick", "first_read_request_t", "first_fusion_read_t",
                      "selection_t", "selection_request_t", "selection", "selection_timing", "no_clear_selection",
                      "first_next_motion_t", "first_next_motion_request_t", "first_rejection_confirm_i")})
    for key in ("before_selection", "at_selection", "after_selection", "no_clear_selection"):
        summary[key+"_requests"] = counts([r for r in rows if r["phase"] == key])
    for key in ("at_first_read", "at_or_after_read", "at_first_turn", "at_turn"):
        summary[key] = counts([r for r in rows if r[key]])
    summary["before_selection_at_or_after_read"] = counts(
        [r for r in rows if r["phase"] == "before_selection" and r["at_or_after_read"]])
    out.mkdir(parents=True, exist_ok=False)
    table(out / "requests.csv", rows)
    table(out / "actions.csv", issued)
    publish(out / "events.json", events)
    publish(out / "summary.json", summary)
    publish(out / "READY", hashes(out))
    print("ACT_VISIBILITY_OK", ids, summary["all_requests"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("episode", "score", "out"):
        parser.add_argument("--"+flag, type=Path, required=True)
    args = parser.parse_args()
    export(args.episode, args.score, args.out)
