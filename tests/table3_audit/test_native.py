"""CPU-only tests with small synthetic control traces. No model construction."""
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.table3.audit.common import digest, encoded, index, sha, suffix
from scripts.table3.audit.media import check_video
from scripts.table3.audit.native import SUCCESS, TIMEOUT, episode, score_lift, terminal
from scripts.table3.audit.trace import lift_time, noise_sha, pose_hashes
from scripts.table3.audit.training import training

HASH = "0" * 64
ID = dict(task="recog07", mode="NF_POST", seed=0, scene=9000,
          checkpoint_sha256=HASH, revision="a" * 40)
MODEL = dict(mode="NF_POST", seed=0, checkpoint_sha256=HASH, split_sha256=HASH)


def trace():
    obj = np.zeros((7, 3, 13), np.float32)
    obj[:, :, 3] = 1
    obj[1:, 1, 2] = .02
    z = dict(objects=obj, ee=np.zeros((7, 7), np.float32), time=np.arange(7)*.05,
             gel_force_w=np.zeros((7, 5, 2, 3, 3), np.float32), success=np.zeros(6, bool))
    z["case_force_w"] = np.zeros_like(z["gel_force_w"])
    z["case_force_w"][2:5, 0, 1, 1, 0] = -1.
    return z


def report():
    goals = [dict(relationship="in", ref_obj="cap_horizontal", target="bowl", xy_threshold=.018,
                  require_released=True)]
    for cap in ("cap_smooth", "cap_crosshatch"):
        goals.append(dict(relationship="not_in", ref_obj=cap, target="bowl", xy_threshold=.018))
    contract = dict(format="tacmind.task-goals", suite="tac_recog", task_id=7, backend="gsmini",
                    pose_window_s=.5, stable_steps=1, frame="world", goals=goals,
                    max_position_drift_m=.005, max_orientation_drift_rad=.1,
                    support_tolerance_m=.001, floor_tolerance_m=.003)
    row = dict(seed=9000, status="completed", perturbation=dict(enabled=False), success=False,
               terminated=False, truncated=True, steps=6, goal_status=dict(success=False), reason=TIMEOUT)
    return dict(suite="tac_recog", task_id=7, backend="gsmini", seeds=[9000], seed_start=9000,
                status="completed", episodes_requested=1, episodes_completed=1, score_complete=True,
                successes=0, score_type="nominal", scene_reset="fresh_per_seed", train_seed=0,
                replan_every_steps=4, max_steps=552, model="NF_POST", checkpoint_sha256=HASH,
                episodes=[row], success_contract=contract, revision=ID["revision"])


def test_first_three_consecutive_held_states_and_target_identity():
    z = trace()
    assert lift_time(z, 6) == 2
    z["case_force_w"][3] = 0
    z["gel_force_w"][:, 0, 0, 2] = 10
    assert lift_time(z, 6) is None
    z["gel_force_w"][3, 4, 0, 1, 1] = 1
    assert lift_time(z, 6) == 2
    z["ee"][3, 0] = .1
    assert lift_time(z, 6) is None
    z["ee"][3, 0] = .0
    z["objects"][3, 1, 2] = .014
    assert lift_time(z, 6) is None
    z["objects"][3, 1, 2] = np.nan
    with pytest.raises(ValueError, match="bad trajectory"):
        lift_time(z, 6)


def test_strict_pose_equivalence_and_quaternion_signs():
    state = dict(objects=trace()["objects"][0], destination=np.eye(13)[3], joints=np.zeros(9))
    other = deepcopy(state)
    other["objects"][1, 3:7] *= -1
    other["destination"][3] = -1
    other["destination"][10] = 1
    assert pose_hashes(state) == pose_hashes(other)
    other["objects"][1, 0] = 1e-9
    assert pose_hashes(state) != pose_hashes(other)
    other["joints"][0] = float("inf")
    with pytest.raises(ValueError, match="bad reset"):
        pose_hashes(other)


@pytest.mark.parametrize("bad", [
    {"model": "NF"}, {"seeds": [9100]}, {"score_type": "test"}, {"score_complete": False},
    {"train_seed": 1}, {"checkpoint_sha256": "f" * 64}, {"success_contract": {}},
    {"episodes": []}, {"successes": 1}])
def test_reject_wrong_official_identity_or_contract(bad):
    with pytest.raises(ValueError):
        terminal(dict(report(), **bad), "NF_POST", 0, 9000, HASH)


@pytest.mark.parametrize("bad", [
    {"success": "0"}, {"steps": 553}, {"goal_status": {"success": True}}, {"reason": SUCCESS},
    {"truncated": False}, {"perturbation": {"enabled": True}}, {"steps": True}])
def test_reject_illegal_final_state(bad):
    data = report()
    data["episodes"][0].update(bad)
    with pytest.raises(ValueError):
        terminal(data, "NF_POST", 0, 9000, HASH)


def test_missing_score_recovered_and_unknown_not_zero(tmp_path):
    folder = tmp_path / "rollout" / suffix("NF_POST", 0, 9000)
    folder.mkdir(parents=True)
    (folder / "results.json").write_bytes(encoded(report()))
    no_trace = episode(tmp_path, MODEL, 9000)
    assert no_trace["success"] == 0 and no_trace["correct_lift"] is None
    assert no_trace["video_status"] == "missing" and no_trace["lift_source"] == "unknown"
    np.savez(folder / "trajectory.npz", **trace())
    recovered = episode(tmp_path, MODEL, 9000)
    assert recovered["correct_lift"] == 1 and recovered["target_lift_i"] == 2
    assert recovered["success"] == 0 and recovered["lift_source"] == "trajectory"
    assert recovered["reason"] == "policy time limit"


def test_score_disagrees_with_target_object():
    row = dict(receipt_sha256=HASH, results_sha256=HASH, steps=6, success=0)
    score = dict(official_valid=True, receipt_sha256=HASH, native_sha256=HASH,
                 objects=[dict(cap=k, lift_i=2 if k == "cap_horizontal" else None)
                          for k in ("cap_horizontal", "cap_smooth", "cap_crosshatch")],
                 episode=dict(**ID, steps=6, success=False, correct_lift=1, target_lift_i=2))
    assert score_lift(score, ID, row) == 2
    score["episode"]["correct_lift"] = 0
    with pytest.raises(ValueError, match="correct_lift"):
        score_lift(score, ID, row)


def test_duplicate_and_wrong_mode_rejected(tmp_path):
    with pytest.raises(ValueError, match="duplicate"):
        index([ID, ID], ("mode", "seed", "scene"))
    folder = tmp_path / "train" / suffix("NF_POST", 0)
    folder.mkdir(parents=True)
    model = dict(task="recog07", mode="NF_POST", seed=0, steps=8000, train=20933, val=2318,
                 params=24124170, trainable=24124170, git="a" * 40, config_hash=HASH, cache_sha256=HASH,
                 init_sha256=digest(encoded({"example": HASH})), split_sha256=HASH,
                 stats_sha256={k: HASH for k in ("cm", "cs", "ym", "ys")})
    metadata = dict(model, batch=128, rng=[1000, 2000, 3000], parent_mode="NF", ablation_id="NF_POST",
                    init_tensors={"example": HASH}, sensor_sha256=HASH, protocol_sha256=HASH,
                    source_manifest=HASH)
    (folder / "manifest.json").write_bytes(encoded(metadata))
    receipt = dict(model, optimizer_steps=8000, streams={k: HASH for k in ("noise", "tau", "order")},
                   sha256={"model.pt": HASH, "manifest.json": sha(folder/"manifest.json"), "order.npy": HASH})
    (folder / "completed.json").write_bytes(encoded(receipt))
    assert training(tmp_path, "NF_POST", 0)["weight_evidence"] == "receipt"
    (folder / "model.pt").write_bytes(b"wrong weight hash")
    with pytest.raises(ValueError, match="changed model.pt"):
        training(tmp_path, "NF_POST", 0)
    metadata["ablation_id"] = "NF_SHARED"
    (folder / "manifest.json").write_bytes(encoded(metadata))
    receipt["sha256"]["manifest.json"] = sha(folder / "manifest.json")
    (folder / "completed.json").write_bytes(encoded(receipt))
    with pytest.raises(ValueError, match="ablation_id"):
        training(tmp_path, "NF_POST", 0)


def test_video_probe_cache_bound_to_bytes_and_actual_count(tmp_path, monkeypatch):
    calls = []

    def decode(cmd, **kwargs):
        calls.append(cmd)
        info = dict(codec_name="h264", avg_frame_rate="20/1", width=1280, height=720, nb_read_frames="7")
        return SimpleNamespace(stdout=encoded(dict(streams=[info])), stderr=b"")

    monkeypatch.setattr("subprocess.run", decode)
    path = tmp_path / "video.mp4"
    path.write_bytes(b"one")
    cache = tmp_path / "cache"
    assert check_video(path, 6, cache=cache)["video_status"] == "decoded"
    assert check_video(path, 7, cache=cache)["video_status"] == "mismatch"
    assert len(calls) == 1 and "-count_frames" in calls[0]
    path.write_bytes(b"two")
    assert check_video(path, 6, cache=cache)["video_status"] == "decoded" and len(calls) == 2


def test_noise_matches_original_recog_key():
    assert noise_sha(9114, 4) == "0963cb4ff3c5f25f46cbc36e1336681fe35a675d8f7f4668d694c3244b56871c"
