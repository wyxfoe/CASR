"""CPU-only tests with small synthetic control traces. No model construction."""
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.table3.audit.common import digest, encoded, index, sha, suffix
from scripts.table3.audit.media import check_video
from scripts.table3.audit.native import SUCCESS, TIMEOUT, episode, rollout_binding, score_lift, terminal
from scripts.table3.audit.trace import lift_time, noise_bytes, noise_sha, pose_hashes
from scripts.table3.audit.training import check_weight, deployment, readout, training

HASH = "0" * 64
ID = dict(task="recog07", mode="NF_POST", seed=0, scene=9000,
          checkpoint_sha256=HASH, revision="a" * 40)
MODEL = dict(mode="NF_POST", seed=0, checkpoint_sha256=HASH, split_sha256=HASH, parent_mode="NF",
             git="a"*40, config_hash=HASH, cache_sha256=HASH, protocol_sha256=HASH)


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
                episodes=[row], success_contract=contract, revision=ID["revision"],
                development_only=True, control_hz=20., replan_hz=5.)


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
    trial = dict(mode="NF_POST", scene=9000, seed=0, steps=6, receipt_sha256=HASH)
    expected = dict(sha256=sha(path), decoded_frames=7, width=1280, height=720, panels=[trial])
    assert check_video(path, 6, expected, cache, trial=trial)["video_status"] == "decoded"
    for changed in (dict(panels=[dict(trial, mode="NF_CUR")]), dict(fps=30), dict(last_state=5),
                    dict(pts_checked=False), dict(codec="other"), dict(bytes=4)):
        assert check_video(path, 6, dict(expected, **changed), cache, trial=trial)["video_status"] == "mismatch"


def test_noise_matches_original_recog_key():
    assert noise_sha(9114, 4) == "0963cb4ff3c5f25f46cbc36e1336681fe35a675d8f7f4668d694c3244b56871c"


def test_mixed_deployment_identity_noise_and_units(tmp_path):
    path = tmp_path / "control" / "deploy_recog07_NF_CUR_s0.json"
    path.parent.mkdir()
    cases = [dict(t=t, episode=1201007, valid=True, exact_singleton=True, noise=noise_sha(1201007, t),
                  arm_max_mrad=5., grip_max=.05) for t in (0, 4, 52)]
    errors = dict(arm_max_rad=.005, grip_max=.05)
    mixed = dict(calls=20, fields=["current", "length", "touch"], observer_exact=True, valid=True,
                 length=[0, 4, 31], keys=[[1201007, t] for t in (0, 4, 52)],
                 noise_sha256=digest(b"".join(noise_bytes(1201007, t) for t in (0, 4, 52))),
                 raw_vs_stored=errors, raw_vs_validation=errors, stored_vs_validation=errors)
    proof = dict(task="recog07", mode="NF_CUR", seed=0, revision="b"*40, valid=True, ablation_id="NF_CUR",
                 protocol_sha256=HASH, parent_mode="NF", checkpoint_sha256=HASH, train_revision=MODEL["git"],
                 bank_sha256=HASH, rows=cases, mixed=mixed)
    model = dict(MODEL, mode="NF_CUR")
    path.write_bytes(encoded(proof))
    assert deployment(tmp_path, "NF_CUR", 0, model)["inference_git"] == proof["revision"]
    for error in (dict(fields=["current", "length", "past", "touch"]), dict(observer_exact=False),
                  dict(calls=19), dict(keys=[]), dict(noise_sha256=HASH), dict(length=[0, 0, 0]),
                  dict(raw_vs_stored=dict(errors, arm_max_rad=.00501)),
                  dict(raw_vs_validation=dict(errors, grip_max=.0501))):
        path.write_bytes(encoded(dict(proof, mixed=dict(mixed, **error))))
        with pytest.raises(ValueError):
            deployment(tmp_path, "NF_CUR", 0, model)
    for error in (dict(parent_mode="V"), dict(train_revision="b"*40), dict(ablation_id="NF_SHARED"),
                  dict(rows=[dict(cases[0], arm_max_mrad=5.01), *cases[1:]])):
        path.write_bytes(encoded(dict(proof, **error)))
        with pytest.raises(ValueError):
            deployment(tmp_path, "NF_CUR", 0, model)


@pytest.mark.parametrize("mode", ["V_CUR", "NF_CUR", "NF_SHARED", "NF_POST"])
def test_planning_provenance_for_new_modes(mode, monkeypatch):
    from scripts.table3.audit import trace as audit_trace

    steps = 6
    identity = dict(ID, mode=mode)
    plans = dict(t=np.array([0, 4]), noise=np.zeros((2, 16, 8), np.float32),
                 target=np.zeros((2, 16, 8), np.float32), gates=np.zeros((2, 20, 16, 3), np.float32))
    vision = mode == "V_CUR"
    current = mode.endswith("_CUR")
    plans["gates"][..., 0] = -1
    if vision:
        plans["gates"][..., 1] = -1
    z = dict(joints=np.zeros((7, 9), np.float32), predicted_chunks=plans["target"],
             raw_targets=np.zeros((steps, 8), np.float32))
    noise = digest(plans["noise"][0].tobytes())
    monkeypatch.setattr(audit_trace, "noise_sha", lambda scene, t: noise)
    inputs = []
    for i, t in enumerate((0, 4)):
        past = [max(0, t - j) for j in range(31, 0, -2)]
        touch = [max(0, t - j) for j in range(31, -1, -1)]
        hashes = dict(state=digest(z["joints"][t].tobytes()), rgb=HASH, touch=HASH,
                      length=digest(np.int64(t).tobytes()))
        wire = dict(hashes)
        if current:
            wire["rgb"] = "1"*64
        if vision:
            wire.pop("touch")
        inputs.append(dict(**identity, t=t, executed=min(steps-t, 4), length=t, time_s=t*.05, group="T1",
                           ablation_id=mode, parent_mode="V" if vision else "NF",
                           current_indices=[t]*4, rgb_indices=[t]*17 if current else past+[t],
                           history_source_indices=[t]*4 if current else past, uses_touch=not vision,
                           wire_rgb_indices=[t] if current else past+[t], touch_indices=touch,
                           wire_touch_indices=[] if vision else touch, wire_sha256=wire,
                           noise_key=[0, "recog/07", 9000, t, "sample"],
                           noise_sha256=noise, prediction_sha256=digest(plans["target"][i].tobytes()),
                           gates_sha256=digest(plans["gates"][i].tobytes()), input_sha256=hashes))
    assert audit_trace.verify_plans(inputs, plans, z, identity, steps)["requests"] == 2
    for field in ("history_source_indices", "wire_rgb_indices", "rgb_indices", "wire_touch_indices",
                  "noise_key", "ablation_id", "parent_mode"):
        corrupted = [inputs[0], dict(inputs[1], **{field: [1, 3]})]
        with pytest.raises(ValueError, match=field):
            audit_trace.verify_plans(corrupted, plans, z, identity, steps)
    with pytest.raises(ValueError, match="wrong wire inputs"):
        audit_trace.verify_plans([inputs[0], dict(inputs[1], wire_sha256={})], plans, z, identity, steps)
    plans["gates"][1, 0, 0, 0] = .1
    with pytest.raises(ValueError, match="direct gate"):
        audit_trace.verify_plans(inputs, plans, z, identity, steps)
    plans["gates"][1, 0, 0, 0] = -1
    z["raw_targets"][5, 0] = 1
    with pytest.raises(ValueError, match="executed action prefix"):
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


def route(tmp_path):
    return dict(run_id=tmp_path.name, parent_mode="NF", ablation_id="NF_POST", train_hash=HASH,
                train_revision="a"*40, config_hash=HASH, protocol_sha256=HASH,
                cache_sha256=HASH, split_sha256=HASH)


@pytest.mark.parametrize("field", ["train_hash", "train_revision", "parent_mode", "ablation_id",
                                   "cache_sha256", "protocol_sha256", "split_sha256", "run_id"])
def test_dispatch_and_receipt_must_both_identify_training(tmp_path, field):
    good = route(tmp_path)
    bad = dict(good, **{field: "different"})
    for receipt, dispatch in ((good, bad), (bad, good), (bad, bad)):
        with pytest.raises(ValueError, match=field):
            rollout_binding(dict(receipt, dispatched=dispatch), MODEL, tmp_path)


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
                   reason=TIMEOUT, steps=6, success=False, frames=7, requests=2, gate_order=["gf", "gq", "gh"],
                   **route(tmp_path), renderer_revision="c"*40, code_sha256={"table3/rollout/score.py": HASH},
                   dispatched=dict(route(tmp_path), attempt=1, order=0),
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
