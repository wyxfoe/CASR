"""Admit only the 15 historical native trials and individually sealed new ACT trials."""

import hashlib
import json
import re

import numpy as np

from .common import (SCENES, TAC, VT, check, digest, episode, index, keys_equal,
                     read_csv, read_json, require, valid_digest)
from .native import tac_result, tac_trajectory, uni_trajectory


def previous(runs, vt, prior):
    evidence = index(read_csv(vt / "uni_evidence.csv"), lambda r: r["case"], "VT evidence")
    scenes = index((r for r in read_csv(vt / "uni_scenes.csv") if r["cohort"] == "VT"),
                   lambda r: (r["method"], r["scene"]), "VT scenes")
    audited = {}
    for key, row in prior.items():
        root = runs / row["evidence"]
        weight = row["checkpoint_sha256"]
        if key.task == TAC:
            raw = read_json(root.parent / "results.json", row["score_sha256"])
            end = tac_result(raw, key, weight, list(SCENES["T1"]))
            trace = read_json(root / "trace.json", row["receipt_sha256"])
            check(trace, key, terms=["time_out"], task="recog/07")
            check(row, key, reason="time_out", protocol="devrecog07acta")
            hashes = trace["files"]
            lift = tac_trajectory(root, key, hashes, end, raw["success_contract"])
            record = episode(key, "devrecog07acta", row, end["success"], end["steps"],
                             end["reason"], int(lift is not None))
        else:
            case = root.name
            ref = evidence[case]
            check(ref, key, weights_sha256=weight, result_json_sha256=row["receipt_sha256"])
            check(row, key, protocol=VT, score_sha256=row["receipt_sha256"])
            claim = read_json(root / "claimed.json", ref["claimed_json_sha256"])
            check(claim, key, case=case, checkpoint=weight, no_retry=True)
            result = read_json(root / "result.json", row["receipt_sha256"])
            check(scenes[key.mode, key.scene], key, path=row["evidence"], weights_sha256=weight,
                  result_sha256=row["receipt_sha256"], success=str(int(result["success"])),
                  steps=str(result["steps"]), reason=result["reason"])
            names = ("reset.json", "trajectory.npz", "result.json", "requests.json", "claimed.json")
            hashes = {name: ref[name.replace(".", "_") + "_sha256"] for name in names}
            requests = read_json(root / "requests.json", hashes["requests.json"])
            keys_equal(requests, (f"{t:04d}.npz" for t in range(0, result["steps"], 8)), case)
            for name, sha in requests.items():
                digest(root / "requests" / name, sha)
            uni_trajectory(root, key, hashes, weight, result["success"], result["steps"],
                           result["reason"])
            record = episode(key, VT, row, result["success"], result["steps"], result["reason"])
        check(row, key, success=str(bool(record["success"])), steps=str(record["steps"]),
              trajectory_sha256=hashes["trajectory.npz"], reset_sha256=hashes["reset.json"])
        audited[key] = record
    return audited


def ready_books(external, allowed, strict, baseline=None):
    """Discover only completion markers. An earlier partial index can pin a replay."""
    media = external / "media"
    ready = {p.parent.name for p in media.glob("*/READY")}
    require(ready <= set(allowed), f"unauthorized READY books {sorted(ready - set(allowed))}")
    if strict:
        keys_equal(ready, allowed, "READY books")
    if baseline is not None:
        prior = index(read_csv(baseline, ("book", "ready_sha256")), lambda r: r["book"], "baseline")
        require(set(prior) <= ready, "previously sealed book missing")
        for book, row in prior.items():
            digest(media / book / "READY", row["ready_sha256"])
        if not strict:
            ready = set(prior)
    return {book: digest(media / book / "READY") for book in sorted(ready)}


def check_act_packets(root, hashes, n, credentials):
    frames = read_json(root / "frames.json", hashes["frames.json"])
    requests = read_json(root / "requests.json", hashes["requests.json"])
    digest(root / "plans.npz", hashes["plans.npz"])
    require(len(frames) == n+1 and len(requests) == (n+3)//4, "ACT packet count")
    with np.load(root / "trajectory.npz", allow_pickle=False) as data, \
            np.load(root / "plans.npz", allow_pickle=False) as plans:
        sim, joints, blocks = data["sim_step"], data["joints"], data["predicted_chunks"]
        require(np.array_equal(plans["target"], blocks)
                and np.array_equal(plans["t"], np.arange(0, n, 4)), "ACT plan sequence")
        for t, frame in enumerate(frames):
            check(frame, "frame", t=t, scene_seed=credentials["scene"], sim_step=int(sim[t]),
                  request_t=t//4*4 if t < n else None)
        for i, request in enumerate(requests):
            t = 4*i
            sensors = frames[t]["sha256"]
            keys_equal(sensors, ("agentview", "wristview", "gsmini_left", "gsmini_right"),
                       "sensors")
            require(all(map(valid_digest, sensors.values())), "invalid sensor index")
            state = hashlib.sha256(joints[t].tobytes()).hexdigest()
            check(request, f"ACT t={t}", **credentials, t=t, executed=min(4, n-t),
                  uses_touch=True, rgb_indices=[t], touch_indices=[t],
                  input_sha256=dict(sensors, state=state),
                  prediction_sha256=hashlib.sha256(blocks[i].tobytes()).hexdigest())


def new_act(external, key, seal, model, files, layout, scenes_sha):
    media = external / "media" / key.book
    ready = read_json(media / "READY", seal)
    keys_equal(ready, ("summary.json", "score.json", "video.json", "video.mp4"), key.book)
    require(all(map(valid_digest, ready.values())), "invalid seal")
    summary = read_json(media / "summary.json", ready["summary.json"])
    score = read_json(media / "score.json", ready["score.json"])
    video = read_json(media / "video.json", ready["video.json"])
    digest(media / "video.mp4", ready["video.mp4"])

    root = external / "rollout" / TAC / f"act_tactile_s{key.seed}" / key.scene
    receipt = summary["receipt_sha256"]
    done = read_json(root / "completed.json", receipt)
    hashes = done["sha256"]
    code = done["code_sha256"]
    require({"eval_tacmind.py", "tacmind_act_worker.py", "paper_nf/A/rollout.py"} <= code.keys()
            and all(map(valid_digest, code.values())), "native code receipt")
    require(all(re.fullmatch("[a-f0-9]{40}", done[k]) for k in ("revision", "worker_revision"))
            and valid_digest(done["job_sha256"]) and valid_digest(done["preflight_sha256"]),
            "missing native version or job")
    check(done["upstream"], key, upstream=model["inference_version"])
    raw = read_json(root / "results.json", hashes["results.json"])
    weight = model["checkpoint_sha256"]
    end = tac_result(raw, key, weight, [int(key.scene)])
    n = end["steps"]
    count = (n+3)//4
    identity = dict(key.identity, mode="act_tactile", group=key.queue, checkpoint_sha256=weight,
                    normalization_sha256=model["norm"], config_hash=model["config_hash"],
                    revision=raw["revision"])
    credentials = dict(identity, scene_seed=int(key.scene), train_seed=int(key.seed),
                       split_sha256=model["split_sha256"], training_revision=model["git"],
                       manifest_sha256=files["manifest.json"], val_sha256=files["val.npz"],
                       completed_sha256=model["training_receipt_sha256"])
    common = dict(identity, steps=n, success=end["success"], reason=end["reason"])
    check(summary, key, **common, frames=n+1, requests=count, official_valid=True,
          native_sha256=hashes["results.json"], sensor_index_sha256=hashes["frames.json"],
          score_sha256=ready["score.json"], video_sha256=ready["video.mp4"],
          trajectory_sha256=hashes["trajectory.npz"])
    check(done, key, **credentials, success=end["success"], reason=end["reason"],
          steps=n, frames=n+1, requests=count, consumed=True, archive_complete=True,
          official_valid=True, gaps=[], scenes_sha256=scenes_sha, layout=layout)
    check(done["geometry"], key, matches=True)
    entered = read_json(root / "reset_entered.json", hashes["reset_entered.json"])
    check(entered, key, **credentials, consumed=True)
    reset = read_json(root / "reset.json", hashes["reset.json"])
    check(reset, key, **credentials, layout=layout, scenes_sha256=scenes_sha,
          code_sha256=code, preflight_sha256=done["preflight_sha256"],
          worker_revision=done["worker_revision"], job_sha256=done["job_sha256"])
    for obj in (done, entered, summary, raw, end, reset, score, score["episode"]):
        repeated = any(obj.get(k) for k in ("retry", "rerun", "replay", "offline"))
        require(obj.get("attempt", 1) == 1 and not repeated, "repeated or non-native ACT trial")
    lift = tac_trajectory(root, key, hashes, end, raw["success_contract"])
    check_act_packets(root, hashes, n, credentials)
    check(score, key, official_valid=True, receipt_sha256=receipt,
          native_sha256=hashes["results.json"])
    check(score["checks"], key, frames=n+1, verified_input_packets=count, pixels_verified=True,
          official_recheck_disagreements=dict(geometry=[], released=[], stable=[]))
    check(score["episode"], key, **common, tactile_path=1, correct_lift=int(lift is not None),
          target_lift_i=lift, truncated=end["truncated"], terminated=end["terminated"])
    check(video, key, sha256=ready["video.mp4"], decoded_frames=n+1, pts_checked=True,
          first_state=0, last_state=n, fps=20, codec="h264",
          bytes=(media / "video.mp4").stat().st_size,
          panels=[dict(mode="act_tactile", scene=int(key.scene), seed=int(key.seed),
                       steps=n, receipt_sha256=receipt)])
    digest(media / "READY", seal)
    evidence = dict(summary, reset_sha256=hashes["reset.json"])
    row = episode(key, "new_act", evidence, end["success"], n, end["reason"], int(lift is not None))
    audit = dict(book=key.book, ready_sha256=seal, job_sha256=done["job_sha256"],
                 revision=identity["revision"], worker_revision=done["worker_revision"],
                 code_sha256=hashlib.sha256(json.dumps(code, sort_keys=True).encode()).hexdigest(),
                 native_sha256=hashes["results.json"], video_sha256=ready["video.mp4"],
                 sensor_index_sha256=hashes["frames.json"], requests=count)
    return row, audit
