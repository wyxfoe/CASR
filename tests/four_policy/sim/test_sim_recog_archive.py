"""Static Recog evidence fixture. No benchmark runtime, policy, renderer or environment."""
from copy import deepcopy
import shutil
import subprocess
from types import SimpleNamespace

import numpy as np
import pytest

from adaptive_tac_archive import write_plans
from adaptive_tac_scenes import OBJECTS, compare_reset
from four_policy.sim import contract as c, recog_audit as ra, recog_io as wire
from four_policy.sim.audit import audit
from four_policy.sim.runner import seal
from recog07_freeze_rollout_archive import ACTIONS, STATES
from recog07_freeze_rollout_io import RawWriter, hashes, publish, raw_arrays, sha_array
from recog07_freeze_rollout_observer import Recorder
from tacmind_rollout import read


def success_contract():
    goals = [dict(ref_obj="cap_horizontal", relationship="in", target="bowl",
                  xy_threshold=.018, require_released=True)]
    goals.extend(dict(ref_obj=obj, relationship="not_in", target="bowl", xy_threshold=.018)
                 for obj in ("cap_smooth", "cap_crosshatch"))
    return dict(backend="gsmini", floor_tolerance_m=.003, format="tacmind.task-goals", frame="world",
                goals=goals, max_orientation_drift_rad=.1, max_position_drift_m=.005, pose_window_s=.5,
                stable_steps=1, suite="tac_recog", support_tolerance_m=.001, task_id=7)


def worker_record(seed):
    return dict(noise_seed=seed, input_sha256={k: "a"*64 for k in ("observation.state", *wire.IMAGE_KEYS)},
                feature_var={k: [1., 1.] for k in wire.IMAGE_KEYS})


def probe():
    checks = []
    for t in (0, 4):
        rng = c.noise_seed(c.RECOG, ra.VAL, t)
        x = np.zeros((16, 8), "f")
        checks.append(dict(t=t, indices=[max(0, t-1), t], noise_seed=rng, noise_equal=True, inputs_equal=True,
                           native_close=True, expected=x, actual=x.copy(), evidence=worker_record(rng)))
    return dict(episode=ra.VAL, passed=True, requests=checks)


def static_trace(ep, g, record, n):
    z = {k: np.zeros((n+1, *s), "f") for k, s in STATES.items()}
    z.update({k: np.zeros((n, *s), "f") for k, s in ACTIONS.items()})
    for k in ("robot_base", "ee", "objects", "destination"):
        z[k][..., 3] = 1
    z["objects"][..., :3] = [record["poses"][k]["position"] for k in OBJECTS[:3]]
    z["destination"][:, :3] = record["poses"]["bowl"]["position"]
    z.update(success=np.zeros(n, bool), sim_step=np.arange(n+1)+3, time=np.arange(n+1)*.05)
    chunks = np.arange(2*16*8, dtype="f").reshape(2, 16, 8)/512
    z["predicted_chunks"] = chunks
    z["raw_targets"] = chunks[:, 1:5].reshape(-1, 8)[:n].copy()
    z["applied_targets"] = z["controller_command"] = z["raw_targets"].copy()
    z["arm_processed"] = z["raw_targets"][:, :7]
    z["finger_processed"][:] = (z["raw_targets"][:, 7:]+1)*.02
    np.savez(ep / "trajectory.npz", **z)
    writer = RawWriter(ep)
    for t in range(n+1):
        writer.append(t, t+3, {k: np.full(s, 10*t+j, "u1") for j, (k, s) in enumerate(ra.SHAPES.items())})
    writer.close()
    publish(ep / "frames.json", writer.index(g["scene"], n))
    raw = raw_arrays(ep, n+1)
    plans, requests = [], []
    for i, t in enumerate((0, 4)):
        ix = [max(0, t-1), t]
        rng = c.noise_seed(c.RECOG, g["scene"], t)
        data = dict(state=z["joints"][ix], **{k: x[ix] for k, x in raw.items()})
        clocks = dict(t=t, rng=rng, latency_ms=1., roundtrip_ms=2.)
        plans.append(dict(clocks, target=chunks[i]))
        requests.append(dict(g, **clocks, time_s=t*.05, executed=min(4, n-t), uses_touch=True,
                             rgb_indices=ix, touch_indices=ix, input_sha256=wire.check_inputs(data, t),
                             prediction_sha256=sha_array(chunks[i]), worker=worker_record(rng)))
    publish(ep / "requests.json", requests)
    write_plans(ep, plans)
    return z, raw


def write_journal(ep, g, z):
    frames = read(ep / "frames.json")
    goals = read(ep / "goals.json")
    requests = read(ep / "requests.json")
    observer = Recorder(ep, SimpleNamespace(g=g))
    with (ep / "events.jsonl").open("xb") as stream:
        observer.journal = stream
        observer.event("initialized", 0, metadata=read(ep / "reset.json"))
        for t, frame in enumerate(frames):
            state = {k: z[k][t] for k in STATES if k != "time"}
            if t:
                state.update(arm_processed=z["arm_processed"][t-1], finger_processed=z["finger_processed"][t-1])
            frame.pop("scene_seed")
            frame.pop("request_t")
            observer.event("boundary", t, state=state, frame=frame, pre_reset=t == len(goals))
            if t:
                observer.event("goal", t, goal=goals[t-1])
            if t < len(goals):
                if t % 4 == 0:
                    observer.event("prediction", t, request=dict(requests[t//4], executed=0),
                                   chunk=z["predicted_chunks"][t//4])
                observer.event("command", t, raw_applied_controller=[
                    z[k][t] for k in ("raw_targets", "applied_targets", "controller_command")])


def test_recog_t2_archive_stages_and_last_partial_prefix(tmp_path):
    ep, media = tmp_path / "fixture", tmp_path / "media"
    ep.mkdir()
    n = 5
    g = dict(c.key(c.RECOG, "diffusion", 0, 9100), revision="1"*40, checkpoint_sha256="2"*64,
             job_sha256="3"*64, completed_sha256="4"*64, manifest_sha256="5"*64)
    reg = read(c.SCRIPTS.parent / "docs/results/adaptive_20261229_013742/data/scenes.json")
    record = next(x for x in reg["scenes"] if x["scene"] == g["scene"])
    full = dict(g, layout=record, upstream=reg["source"], scenes_sha256=ra.REGISTRY,
                split_sha256=reg["split_sha256"])
    z, raw = static_trace(ep, g, record, n)
    publish(ep / "worker.json", dict(g, preflight=probe()))
    publish(ep / "reset_entered.json", dict(g, consumed=True))
    pose = {k: z[k][0] for k in ("objects", "destination", "joints", "velocity", "robot_base", "ee")}
    limits = [[-1., 1.]]*7
    joint = dict(arm_joint_names=ra.JOINTS[:7], state_names=ra.JOINTS, observations="pre-action",
                 arm_position_limits=limits, arm_scale=[1.]*7, arm_offset=[0.]*7)
    gripper = dict(joint_names=ra.JOINTS[7:], open=[.04]*2, closed=[0.]*2)
    align = dict(matching_control_and_camera_episodes=80)
    reset = dict(full, first_counter=3, reset=pose, initial=pose, dt=.05, physics_dt=.01,
                 decimation=5, joint_names=ra.JOINTS, object_names=OBJECTS[:3], filters=OBJECTS[:3],
                 quaternion="wxyz", destination="bowl", scene_keys=ra.SCENE_KEYS, shapes=ra.SHAPES,
                 arm_limits=limits, alignment=align, contract=dict(joint_action=joint, gripper_action=gripper),
                 score=success_contract())
    publish(ep / "reset.json", reset)
    goal = dict(success=False)
    publish(ep / "goals.json", [goal]*n)
    publish(ep / "trace.json", dict(reset, pre_reset=True, steps=n, goal=goal))
    row = dict(success=False, steps=n, reason="environment termination", goal_status=goal, terminated=True,
               truncated=False, seed=g["scene"], status="completed", recording_alignment=align,
               perturbation=dict(enabled=False, kinds=[], object_scale=1.), simulation_seconds=n*.05,
               action_clipping=dict(clipped_steps=0, arm_steps=0, gripper_steps=0,
                                    max_arm_excess_rad=0., max_gripper_excess=0.))
    report = dict(episodes=[row], episodes_requested=1, episodes_completed=1, score_complete=True, successes=0,
                  status="completed", control_hz=20, replan_hz=5, suite="tac_recog", task_id=7, backend="gsmini",
                  seeds=[g["scene"]], seed_start=g["scene"], train_seed=g["seed"], scene_reset="fresh_per_seed",
                  checkpoint_sha256=g["checkpoint_sha256"], model=g["method"], revision=g["revision"],
                  replan_every_steps=4, max_steps=552, score_type="nominal", success_contract=reset["score"],
                  catalog_max_steps=552, development_only=True, success_timing="first_satisfied_control_step",
                  video_mode="none", max_simulation_seconds=27.6, completed_episode_success_rate=0., success_rate=0.)
    publish(ep / "results.json", report)
    publish(ep / "terminal.json", dict(g, success=False, steps=n, reason=row["reason"], official_valid=True))
    write_journal(ep, g, z)
    seal(ep, full, row, geometry=compare_reset(record, pose))
    before = hashes(ep)
    summary = audit(ep, out=media)
    assert summary == audit(ep, verify_dir=media)
    assert summary["native_task"] == "recog/07" and summary["noise_seed0"] == c.noise_seed(c.RECOG, 9100, 0)
    assert summary["video_decodable"] and summary["prefix_length"] == 4 and summary["target_lift_i"] is None
    assert hashes(ep) == before and summary["decoded_frames"] == 6 and summary["requests"] == 2
    assert summary["target_slot"] == 1 and not summary["success"] and summary["correct_lift"] == 0
    score = read(media / "score.json")
    assert score["checks"]["official_recheck_disagreements"] == dict(geometry=[], released=[], stable=[])
    assert score["checks"]["verified_events"] == 19 and score["checks"]["terminal_before_reset"]
    assert score["planning"]["prefix_start"] == 1 and score["replans"][0]["t"] == 4
    local = tmp_path / "packed-copy"
    shutil.copytree(ep, local, ignore=shutil.ignore_patterns("raw"))
    packed = tmp_path / "scene.tar.zst"
    subprocess.run(["tar", "-C", str(ep), "--zstd", "-cf", str(packed),
                    *[f"raw/{k}.rgb" for k in sorted(ra.SENSORS)]], check=True)
    packed_seal, media_seal = hashes(local), hashes(media)
    assert audit(local, verify_dir=media, packed=packed) == summary
    assert hashes(local) == packed_seal and hashes(media) == media_seal and not (local / "raw").exists()
    with pytest.raises(ValueError, match="only for a packed Recog copy"):
        audit(ep, packed=packed)
    with pytest.raises(ValueError, match="changed or missing"):
        audit(local)
    # The request at t=4 must consume frame 3. A stale history may look valid but must fail.
    altered = dict(raw, gsmini_left=raw["gsmini_left"].copy())
    altered["gsmini_left"][3] = 0
    with pytest.raises(ValueError, match="history"):
        ra.plans(ep, g, z, altered)
    bad = deepcopy(probe())
    bad["requests"][1]["actual"][1, 0] = .001
    with pytest.raises(ValueError, match="tolerance"):
        ra.preflight(bad)
    with (ep / "events.jsonl").open("ab") as stream:
        stream.write(b"{}\n")
    with pytest.raises(ValueError, match="extra events"):
        ra.journal(ep, read(ep / "trace.json"), z, [goal]*n,
                   {x["t"]: x for x in read(ep / "requests.json")})


def held_states(n):
    z = {key: np.zeros((n+1, *shape), dtype=float) for key, shape in STATES.items()}
    z["objects"][:, :, 3] = 1
    z["destination"][:, 3] = 1
    z["objects"][:, [0, 2], 0] = .12
    return z


@pytest.mark.parametrize("change", ["gap", "decoy", "far", "low", "brief", "none"])
def test_correct_lift_three_loaded_boundaries(change):
    z = held_states(5)
    z["objects"][1:4, 1, 2] = .015
    z["ee"][1:4, [0, 2]] = [.06, .015]
    # A single substep on either side and either sensor suffices at each of three boundaries.
    z["gel_force_w"][0:2, 0, 1, 1, 0] = 1.
    z["case_force_w"][2, 4, 0, 1, 1] = -1.
    z["gel_force_w"][3, 2, 0, 1, 2] = 1.
    if change == "gap":
        z["case_force_w"][2] = 0.
    elif change == "decoy":
        z["case_force_w"][2, :, :, 1] = 0.
        z["case_force_w"][2, 4, 0, 0, 1] = -1.
    elif change == "far":
        z["ee"][2, 0] = .06001
    elif change == "low":
        z["objects"][2, 1, 2] = .01499
    elif change == "brief":
        z["gel_force_w"][3] = 0.
    lifted = change == "none"
    i = 1 if lifted else None
    episode = dict(target_lift_i=i, target_bottom_lift_i=i, correct_lift=int(lifted), placement_den=int(lifted),
                   correct_lift_without_success=int(lifted), placement=0 if lifted else None)
    proof = ra.lift_evidence(z, [dict(success=False)]*5, episode)
    assert proof["confirmed_i"] == (3 if lifted else None)
    if lifted:
        assert [x["boundary"] for x in proof["window"]] == [1, 2, 3]
        assert proof["window"][1]["substeps"]["case_force_w"] == [4]
    else:
        assert not proof["window"]
    with pytest.raises(ValueError, match="denominator"):
        ra.lift_evidence(z, [dict(success=False)]*5, dict(episode, placement_den=int(not lifted)))


def test_recog_release_on_last_substep_and_ten_complete_intervals():
    from recog07_freeze_report_events import placement

    z = held_states(15)
    z["objects"][:, 1, 2] = .003
    z["gel_force_w"][1, 0, 0, 1, 1] = 1.
    z["case_force_w"][4, -1, 1, 1, 1] = 1.
    goals = [dict(target_released=t != 4, success=t == 15) for t in range(1, 16)]
    metrics, bad = placement(z, goals, None)
    assert not any(bad.values()) and metrics["released_i"] == 1 and metrics["stable_i"] == 15
    assert metrics["placement"] is None
    goals[13]["success"] = True
    _, bad = placement(z, goals, None)
    assert bad == dict(geometry=[], released=[], stable=[14])


def test_recog_native_success_contract_cannot_drift():
    goal = dict(target_released=True, distance_error_m=.018, center_below_rim_m=0., stable_duration_s=.5,
                peak_position_drift_m=.005, peak_orientation_drift_rad=.1)
    row = dict(success=True, goal_status=goal, steps=20, simulation_seconds=1., terminated=False, truncated=False,
               perturbation=dict(kinds=[], object_scale=1.))
    report = dict(success_contract=success_contract(), success_timing="first_satisfied_control_step",
                  development_only=True, catalog_max_steps=552, video_mode="none", max_simulation_seconds=27.6,
                  completed_episode_success_rate=1., success_rate=1.)
    ra.native_checks(report, row)
    with pytest.raises(ValueError, match="window"):
        ra.native_checks(report, dict(row, goal_status=dict(goal, stable_duration_s=.45)))
    with pytest.raises(ValueError, match="contract"):
        ra.native_checks(dict(report, success_contract=dict(success_contract(), pose_window_s=.45)), row)
