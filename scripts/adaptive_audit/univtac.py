"""Clean51 official pose, class, controller and continuity verification from numeric traces."""
from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

from .core import array_sha, check, is_hash, matches
from .rollouts import check_array, plan_evidence

LABELS = {8800: "rough", 8801: "rough", 8802: "plain", 8803: "rough", 8804: "plain"}


def rotation(q):
    check(np.allclose(np.linalg.norm(q, axis=-1), 1., atol=1e-4), "non-unit quaternion")
    return Rotation.from_quat(np.roll(q, -1, axis=-1))


def pose(item, pad):
    """Transform to local pad coordinates. The origin is 15 mm above the pad."""
    frame = rotation(pad[3:7])
    local = frame.inv().apply(item[:, :3].astype(float)-pad[:3]) - [0, 0, .015]
    cosine = rotation(item[:, 3:7]).apply([0, 0, 1]) @ frame.apply([0, 0, 1])
    hit = (np.abs(local) < [.02, .02, .01]).all(1) & (cosine > .965)
    return hit, local


def metrics(z, goal):
    other = "green" if goal == "orange" else "orange"
    correct, local = pose(z["item"], z[goal][0])
    wrong, opposite = pose(z["item"], z[other][0])
    check(not (correct & wrong).any() and np.array_equal(correct, z["success"])
          and not correct[:-1].any(), "official pose sequence")
    hits = np.flatnonzero(correct | wrong)
    first = int(hits[0]) if len(hits) else None
    pad = "none" if first is None else goal if correct[first] else other
    stage = ("success" if correct[-1] else "other_pad_pose_reached" if wrong.any() else
             "above_or_near_target_without_valid_pose" if (abs(local[:, :2]) < .02).all(1).any() else
             "ended_closer_to_other_pad" if np.linalg.norm(local[-1, :2]) > np.linalg.norm(opposite[-1, :2])
             else "outside_target_xy")
    q, u, y = (z[k].astype(float) for k in ("q", "target", "predicted"))
    error = abs(q[1:, :7]-u[:, :7]).mean(1)*1000
    jumps = np.r_[0., abs(np.diff(u[:, :7], axis=0)).max(1)*1000]
    rewrite = np.zeros(len(u))
    rewrite[8::8] = abs(y[1:, 0, :7]-y[:-1, 8, :7]).max(1)*1000
    alarm = np.flatnonzero((jumps > 50) | (rewrite > 50) | (error > 5))
    second = continuous = block = None
    if len(u) >= 16:
        block = float(error[8:16].mean())
        second = bool(jumps[8] <= 25 and rewrite[8] <= 20 and block <= 1)
        continuous = bool(second and not len(alarm) and error.mean() <= 1.1)
    distance = np.linalg.norm(local, axis=1)*1000
    return dict(stage=stage, first_pad=pad, first_pad_state=first, first_correct=pad == goal,
                wrong_then_success=bool(pad == other and correct[-1]),
                final_goal_mm=float(distance[-1]), min_goal_mm=float(distance.min()),
                strict_second=second, strict_all=continuous,
                joint=bool(continuous and correct[-1]) if continuous is not None else None,
                rewrite8_mrad=float(rewrite[8]) if len(u) > 8 else None,
                jump8_mrad=float(jumps[8]) if len(u) > 8 else None, block2_mae_mrad=block,
                all_mae_mrad=float(error.mean()), finger_mae_mm=float(abs(q[1:, 7:]-u[:, 7:]).mean()*1000),
                max_rewrite_mrad=float(rewrite.max()) if len(u) > 8 else None,
                max_jump_mrad=float(jumps.max()) if len(u) > 1 else None,
                peak_step_mae_mrad=float(error.max()), first_alarm_t=int(alarm[0]) if len(alarm) else None)


def verify(ev, plan, base, done, score):
    n, scene, success = (base[k] for k in ("steps", "scene", "success"))
    choice = LABELS[scene]
    goal = "orange" if choice == "rough" else "green"
    k = (n+7)//8
    matches(done, dict(choice=choice, goal=goal, replans=k), "U1 key")
    check((success and done["reason"] == "success") or
          (not success and (done["reason"] == "early_stop" or (done["reason"] == "step_limit" and n == 300))),
          "U1 terminal reason")
    identity = {key: done[key] for key in ("task", "mode", "seed", "scene", "checkpoint_sha256", "revision")}
    matches(ev.json("official.json"), dict(**identity, steps=n, success=success, reason=done["reason"],
                                          physical=done["physical"], wall_ns=done["wall_ns"]), "official.json")
    result = ev.json("result.json")
    matches(result, dict(task="grasp_classify", policy=base["mode"], train_seed=base["seed"], scene=scene,
                         checkpoint=base["checkpoint_sha256"], choice=choice, goal=goal, clock_hz=60,
                         physical_hz=120, force=False, max_steps=300, prefix_start=0, replans=k,
                         success=success, steps=n, reason=done["reason"], contact_initialization="official pre_move"),
            "result.json")
    names = ("claimed.json", "worker.json", "reset.json", "official.json", "trajectory.npz", "rgb.zip")
    check(result["files"] == {name: ev.declared[name] for name in names}, "nested U1 hashes")
    if (ev.folder/"worker.json").is_file():
        matches(ev.json("worker.json"), identity, "worker")
    if (ev.folder/"claimed.json").is_file():
        matches(ev.json("claimed.json"), {k: identity[k] for k in ("task", "mode", "seed", "scene")}, "claim")
    z = ev.arrays("trajectory.npz")
    reset = ev.json("reset.json")
    matches(reset, dict(scene=scene, choice=choice), "U1 reset")
    for name, dims in dict(q=(9,), item=(7,), green=(7,), orange=(7,), ee=(7,), physical=(),
                           native_step=(), camera_frame=(2,), camera_timestamp=(2,), render_physical=(),
                           success=(), wall_ns=()).items():
        check_array(z[name], (n+1, *dims), name)
        check(np.array_equal(z[name][0], reset[name]), "U1 reset mismatch "+name)
    check(z["success"].dtype == np.bool_ and bool(z["success"][-1]) == success and
          z["physical"][-1] == done["physical"] and np.array_equal(z["physical"], z["render_physical"])
          and (np.diff(z["physical"]) == 2).all() and (np.diff(z["native_step"]) == 1).all()
          and np.array_equal(z["time"], np.arange(n+1)/60)
          and all((np.diff(z[name], axis=0) > 0).all() for name in ("camera_frame", "camera_timestamp")),
          "incorrect U1 clock or termination")
    if (ev.folder/"native/metadata.json").is_file():
        metadata = ev.json("native/metadata.json")
        check(set(metadata) == {str(scene)}, "unexpected metadata keys")
        meta = metadata[str(scene)]
        matches(meta, dict(result="success" if success else "failed", cost_physics_step=done["physical"],
                           cost_step=int(z["native_step"][-1])), "U1 native metadata")
    for name, dims in dict(target=(n, 8), predicted=(k, 16, 8), state=(k, 8), q=(n+1, 9)).items():
        check_array(z[name], dims, name, np.float32)
    check(np.array_equal(z["target"], z["predicted"][:, :8].reshape(-1, 8)[:n]), "U1 prefix")
    gates = plan_evidence(base, z["t"], z["gates"], z["noise"], z["compute_ms"], z["worker_ms"])
    for name in ("pack_ms", "client_ms"):
        check_array(z[name], (k,), name)
        check(np.all(z[name] >= 0), "negative U1 request time")
    check(np.allclose(z["worker_ms"], z["pack_ms"]+z["client_ms"], rtol=0, atol=1e-6), "U1 worker latency")
    t = np.arange(0, n, 8)
    touch = np.maximum(0, t[:, None]+np.arange(-31, 1))
    state = z["q"][t, :8].copy()
    state[:, 7] = np.clip(state[:, 7].astype(float)/.04, 0, 1)
    check(np.array_equal(touch, z["touch_idx"]) and np.array_equal(np.c_[touch[:, ::2], t], z["rgb_idx"])
          and np.array_equal(z["length"], np.minimum(t, 31)) and np.array_equal(z["state"], state),
          "U1 observation index or state scaling")
    check(z["input_sha256"].shape == (k, 4), "U1 input digest count")
    for j, hashes in enumerate(z["input_sha256"]):
        h = [x.decode() for x in hashes]
        check(all(map(is_hash, h)) and h[0] == array_sha(state[j])
              and h[-1] == array_sha(np.int64(min(t[j], 31))), "U1 input digest")
    if (ev.folder/"controller.json").is_file():
        matches(ev.json("controller.json"), dict(file=ev.declared["controller.npz"],
                result=ev.declared["result.json"], arm_rad=0., finger_m=0.), "U1 controller")
    base["controller_local"] = (ev.folder/"controller.npz").is_file()
    if base["controller_local"]:
        c = ev.arrays("controller.npz")
        sent = z["target"][:, [0, 1, 2, 3, 4, 5, 6, 7, 7]]
        check(np.array_equal(c["physics"], z["physical"]) and all(np.array_equal(c[name][1:], sent)
              for name in ("receiver", "sim_buffer", "adopted")), "U1 delivered commands differ")
    derived = metrics(z, goal)
    if score is not None:
        matches(score, {k: v for k, v in done.items() if k != "hashes"}, "U1 score identity")
        matches(score, dict(**derived, choice=choice, goal=goal, replans=k, png_frames_per_stream=n+1,
                            trajectory_sha256=ev.checked["trajectory.npz"]), "U1 independent score")
        for name in ("worker_ms", "compute_ms"):
            p50, p95 = np.percentile(z[name], [50, 95])
            matches(score, {name+"_p50": p50, name+"_p95": p95,
                            name+"_over_window": int((z[name] > 8/60*1000).sum())}, "U1 latency")
    score = score or {}
    if score.get("video_frames") is not None:
        check(score["video_frames"] == n+1 and is_hash(score["video_sha256"]), "U1 decoded video")
    if score.get("native_frames") is not None:
        check(score["native_frames"] == n and score["native_playback_fps"] == 10, "U1 native playback")
    base.update(**derived, choice=choice, goal=goal, frames=n+1, native_frames=score.get("native_frames"),
                video_frames=score.get("video_frames"), video_sha256=score.get("video_sha256"),
                _poses=dict(joints=z["q"][0], **{k: z[k][0] for k in ("item", "orange", "green")}))
    return dict(online_gates=gates)
