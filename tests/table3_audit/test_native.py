"""CPU-only tests with small synthetic control traces. No model construction."""
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.table3.audit.common import digest, encoded, index, sha, suffix
from scripts.table3.audit.media import check_video
from scripts.table3.audit.native import SUCCESS, TIMEOUT, episode, score_lift, terminal
from scripts.table3.audit.trace import lift_time, noise_sha, pose_hashes
from scripts.table3.audit.training import check_weight, readout, training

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
    model.update(parent_mode="NF", ablation_id="NF_POST", readout=readout("NF_POST"), sensor_sha256=HASH,
                 protocol_sha256=HASH, source_manifest=HASH, source_sha256={})
    metadata = dict(model, batch=128, rng=[1000, 2000, 3000], run_id=tmp_path.name,
                    architecture="adaptive_v1", init_tensors={"example": HASH})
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


@pytest.mark.parametrize("mode", ["V_CUR", "NF_CUR", "NF_SHARED", "NF_POST"])
def test_planning_provenance_for_new_modes(mode, monkeypatch):
    from scripts.table3.audit import trace as audit_trace

    steps = 6
    identity = dict(ID, mode=mode)
    plans = dict(t=np.array([0, 4]), noise=np.zeros((2, 16, 8), np.float32),
                 target=np.zeros((2, 16, 8), np.float32), gates=np.zeros((2, 20, 16, 3), np.float32))
    z = dict(joints=np.zeros((7, 9), np.float32), predicted_chunks=plans["target"])
    noise = digest(plans["noise"][0].tobytes())
    monkeypatch.setattr(audit_trace, "noise_sha", lambda scene, t: noise)
    inputs = []
    for i, t in enumerate((0, 4)):
        past = [max(0, t - j) for j in range(31, 0, -2)]
        inputs.append(dict(**identity, t=t, executed=min(steps-t, 4), length=t,
                           current_indices=[t]*4, rgb_indices=past+[t], uses_touch=mode != "V_CUR",
                           history_source_indices=[t]*4 if mode.endswith("_CUR") else past,
                           touch_indices=[max(0, t - j) for j in range(31, -1, -1)],
                           noise_sha256=noise, prediction_sha256=digest(plans["target"][i].tobytes()),
                           gates_sha256=digest(plans["gates"][i].tobytes()),
                           input_sha256=dict(state=digest(z["joints"][t].tobytes()), rgb=HASH,
                                             length=digest(np.int64(t).tobytes()))))
    assert audit_trace.verify_plans(inputs, plans, z, identity, steps)["requests"] == 2
    inputs[1]["history_source_indices"] = [1, 3]
    with pytest.raises(ValueError, match="history_source_indices"):
        audit_trace.verify_plans(inputs, plans, z, identity, steps)


def test_partial_sync_preserves_missing_keys_without_fabricating_results(tmp_path):
    from scripts.table3.audit.common import HISTORICAL
    from scripts.table3.audit.native import collect

    old = tmp_path / HISTORICAL
    old.mkdir()
    run = tmp_path / "table3_20000101_000000"
    folder = run / "train" / suffix("NF_POST", 0)
    folder.mkdir(parents=True)
    (folder / "completed.json").write_bytes(b"{}")
    for scene, name in ((9000, "results.json"), (9100, "completed.json")):
        native = run / "rollout" / suffix("NF_POST", 0, scene)
        native.mkdir(parents=True)
        (native / name).write_bytes(b"{}")
    data = collect(old, run)
    assert data["episodes"] == [] and data["models"] == []
    assert [(r["scene"], r["reason"]) for r in data["unavailable"]] == [
        (None, "manifest_not_local"), (9000, "unidentified_checkpoint"), (9100, "results_not_local")]


def test_missing_score_metric_recovered_identity_mismatch_rejected(tmp_path):
    from scripts.table3.audit.common import BENCHMARK

    key = suffix("NF_POST", 0, 9000)
    folder = tmp_path / "rollout" / key
    folder.mkdir(parents=True)
    media = tmp_path / "media" / key
    media.mkdir(parents=True)
    result = folder / "results.json"
    result.write_bytes(encoded(report()))
    np.savez(folder / "trajectory.npz", **trace())
    receipt = dict(**ID, group="T1", train_seed=0, scene_seed=9000, consumed=True, official_valid=True,
                   reason=TIMEOUT, steps=6, success=False, split_sha256=HASH,
                   dispatched=dict(run_id=tmp_path.name, attempt=1, config_hash=HASH),
                   upstream=dict(benchmark_sha256=BENCHMARK, upstream="a" * 40),
                   sha256={"results.json": sha(result), "trajectory.npz": sha(folder / "trajectory.npz")})
    (folder / "completed.json").write_bytes(encoded(receipt))
    partial = dict(receipt_sha256=sha(folder / "completed.json"), native_sha256=sha(result),
                   episode={"target_lift_i": 2})
    (media / "score.json").write_bytes(encoded(partial))
    recovered = episode(tmp_path, MODEL, 9000)
    assert recovered["lift_source"] == "trajectory" and recovered["correct_lift"] == 1
    (media / "score.json").write_bytes(encoded(dict(partial, receipt_sha256=HASH)))
    with pytest.raises(ValueError, match="receipt_sha256"):
        episode(tmp_path, MODEL, 9000)


def test_checkpoint_metadata_is_checked_even_for_matching_shapes(tmp_path):
    import torch

    metadata = dict(task="recog07", mode="NF_SHARED", parent_mode="NF", ablation_id="NF_SHARED",
                    readout=readout("NF_SHARED"), seed=2, config_hash=HASH, git="a"*40,
                    cache_sha256=HASH, sensor_sha256=HASH, architecture="adaptive_v1", source_sha256={},
                    protocol_sha256=HASH, cond_dim=9)
    one = torch.ones(1, device="cpu")
    stats = {"ym": digest(one.numpy().tobytes())}
    m = dict(metadata, params=1, init_tensors={"w": HASH}, stats_sha256=stats)
    test_file = tmp_path / "test-weights.pt"
    ck = dict(metadata, state_dict={"w": one}, step=8000, norm={"ym": one})
    torch.save(ck, test_file)
    check_weight(test_file, m)
    for change, error in (({"readout": readout("NF_POST")}, "readout"),
                          ({"ablation_id": "NF_CUR"}, "ablation_id"),
                          ({"norm": {"ym": one*2}}, "normalization"),
                          ({"state_dict": {"w": one*float("nan")}}, "nonfinite"),
                          ({"state_dict": {"v": one}}, "parameter names")):
        torch.save(dict(ck, **change), test_file)
        with pytest.raises(ValueError, match=error):
            check_weight(test_file, m)
