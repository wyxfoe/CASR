"""Recog 07. Verify numeric execution independently of adaptive_tac_score."""
from __future__ import annotations

import numpy as np

from .core import OBJECTS, array_sha, check, coordinates, is_hash, matches
from .rollouts import GATES, check_array, plan_evidence
from .stages import stages, visibility


def verify(ev, plan, base, done, score):
    from recog07_freeze_report_trace import arrays, trace_checks

    scene, n, mode = base["scene"], base["steps"], base["mode"]
    layout = plan.scenes[scene]
    k = (n+3)//4
    identity = {name: base[name] for name in ("task", "mode", "seed", "scene", "checkpoint_sha256", "revision")}
    matches(done, dict(group=base["queue"], layout=layout, requests=k, frames=n+1, official_valid=True,
                       archive_complete=True, consumed=True, gaps=[], gate_order=list(GATES)), "Recog seal")
    assignment = plan.rollout[base["task"], mode, base["seed"], scene]
    for name, v in done.get("dispatched", {}).items():
        check(str(v) == assignment[name], "dispatched plan mismatch")
    report = ev.json("results.json")
    matches(report, dict(suite="tac_recog", backend="gsmini", task_id=7, model=mode, control_hz=20,
                         replan_hz=5, replan_every_steps=4, max_steps=552, score_type="nominal",
                         scene_reset="fresh_per_seed", seed_start=scene, seeds=[scene], train_seed=base["seed"],
                         episodes_requested=1, episodes_completed=1, score_complete=True, status="completed",
                         checkpoint_sha256=base["checkpoint_sha256"], revision=base["revision"],
                         successes=int(base["success"])), "native Recog report")
    episode, = report["episodes"]
    reason = ("shared task success monitor" if base["success"] else
              "environment termination" if episode["terminated"] else
              "policy time limit" if episode["truncated"] else "552-step evaluation limit")
    matches(episode, dict(seed=scene, steps=n, reason=reason, status="completed",
                          success=base["success"]), "native Recog episode")
    check(reason == base["reason"] and (base["success"] or episode["terminated"] or episode["truncated"]
          or n == 552) and episode["goal_status"]["success"] is base["success"]
          and episode["perturbation"]["enabled"] is False, "Recog early or wrong terminal")
    matches(score, dict(official_valid=True, native_sha256=ev.checked["results.json"]), "Recog score")
    tr, goals = ev.json("trace.json"), ev.json("goals.json")
    matches(tr, dict(**identity, steps=n, goal=episode["goal_status"], score=report["success_contract"],
                     dt=.05, physics_dt=.01, decimation=5, destination="bowl", quaternion="wxyz",
                     object_names=OBJECTS[:3], scene_keys=["cap_smooth", "object", "cap_crosshatch"],
                     pre_reset=bool(episode["terminated"] or episode["truncated"])), "trace")
    check([f.split("/")[-1] for f in tr["filters"]] == OBJECTS[:3] and
          tr["alignment"]["matching_control_and_camera_episodes"] == 80, "contact or camera contract")
    if (ev.folder/"reset.json").exists():
        matches(tr, ev.json("reset.json"), "reset vs trace")
    if (ev.folder/"reset_entered.json").exists():
        matches(ev.json("reset_entered.json"), identity, "reset entry")
    matches(score, dict(initial=tr["initial"], reset=tr["reset"], geometry=done["geometry"]), "score reset")
    ev.optional_hash("trajectory.npz")
    z = arrays(ev.path("trajectory.npz"), n)
    controls = trace_checks(z, tr, goals)
    check(controls["arm_controller_verified"] and
          controls["clipped_steps"] == episode["action_clipping"]["clipped_steps"], "arm or clipping trace")
    poses = {}
    for when in ("reset", "initial"):
        for name in ("joints", "objects", "destination"):
            a = np.asarray(tr[when][name], float)
            check_array(a, z[name][0].shape, name)
            poses[when+"_"+name] = a
    xy = np.vstack([poses["reset_objects"][:, :2], poses["reset_destination"][:2]])
    deviation = float(abs(xy-coordinates(layout)).max())
    check(deviation <= .0001, "wrong measured reset")
    matches(done["geometry"], dict(matches=True, reset_xy_m=xy.tolist(), reset_linf_m=deviation,
                                   target_slot=layout["target_slot"], permutation=layout["permutation"]),
            "measured geometry")
    p = ev.arrays("plans.npz")
    check(np.array_equal(z["predicted_chunks"], p["target"]), "predicted prefix disagreement")
    gates = plan_evidence(base, p["t"], p["gates"], p["noise"], p["latency_ms"], p["roundtrip_ms"])
    packets = ev.json("requests.json")
    check(len(packets) == k, "request count")
    requests = {}
    for i, r in enumerate(packets):
        t = 4*i
        touch = [max(0, j) for j in range(t-31, t+1)]
        past = touch[::2]
        matches(r, dict(**identity, t=t, time_s=.05*t, executed=min(n-t, 4), length=min(t, 31),
                        current_indices=[t]*4, touch_indices=touch, rgb_indices=past+[t],
                        history_source_indices=[t]*4 if mode == "NH" else past, uses_touch=mode != "V",
                        prediction_sha256=array_sha(p["target"][i]), noise_sha256=base["_noise"][i],
                        gates_sha256=array_sha(p["gates"][i]), latency_ms=float(p["latency_ms"][i]),
                        roundtrip_ms=float(p["roundtrip_ms"][i])), "Recog request")
        matches(r["input_sha256"], dict(state=array_sha(z["joints"][t]), length=array_sha(np.int64(min(t, 31)))),
                "Recog request inputs")
        check(all(is_hash(r["input_sha256"][q]) for q in ("rgb", "touch")), "input digest")
        requests[t] = r
    matches(score["first"], dict(counter=tr["first_counter"], input=requests[0]["input_sha256"],
                                 noise_sha256=base["_noise"][0]), "initial packet")
    matches(score["checks"], dict(frames=n+1, decoded_per_stream=n+1, verified_input_packets=k),
            "frame count")
    if (ev.folder/"frames.json").exists():
        frames = ev.json("frames.json")
        check(len(frames) == n+1 and frames[0]["sha256"] == score["first"]["raw"], "frame index")
        for i, f in enumerate(frames):
            matches(f, dict(t=i, scene_seed=scene, sim_step=tr["first_counter"]+i, time_s=i/20,
                            request_t=None if i == n else i//4*4), "native frame clock")
            check(len(f["sha256"]) == 4 and all(is_hash(h) for h in f["sha256"].values()), "camera hashes")
    check(len(score["replans"]) == k-1, "Recog replan count")
    for i, r in enumerate(score["replans"], 1):
        diff = abs(p["target"][i, 0]-p["target"][i-1, 4])
        matches(r, dict(t=i*4, arm_rewrite_mrad=float(diff[:7].max())*1000, gripper_rewrite=float(diff[7])),
                "replan rewrite")
    stats, events = stages(z, goals, requests, score, mode)
    cue, opportunities = visibility(score, requests, z["objects"][:, 1, :3].astype(float),
                                     stats["selection_request_t"], stats["first_fusion_read_t"],
                                     layout["target_slot"])
    movie = score.get("video", {})
    if movie:
        panels = movie["panels"]
        check(any(r["receipt_sha256"] == base["receipt_sha256"] and r["steps"] == n for r in panels)
              and movie["decoded_frames"] == 1+max(r["steps"] for r in panels)
              and movie["fps"] == 20 and movie["pts_checked"] and is_hash(movie["sha256"]),
              "Recog video receipt")
    base.update(**stats, **cue, _poses=poses, frames=n+1, target_slot=layout["target_slot"],
                permutation=layout["permutation"], duplicate_of=layout["duplicate_of"], reset_linf_m=deviation,
                video_frames=movie.get("decoded_frames"), video_sha256=movie.get("sha256"))
    return dict(online_gates=gates, contacts=events, visibility=opportunities)
