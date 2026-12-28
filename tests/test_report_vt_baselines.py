"""CPU-only metric fixtures, no model calls, datasets or rollout attempts."""
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.report_vt_baselines import paper, table1, table2
from scripts.report_vt_baselines_common import match_orders, moments
from scripts.report_vt_baselines_fr3 import paired, raw_errors, resampling, sse_counts, valid_times
from scripts.report_vt_baselines_uni import CHOICE, GOAL, pad_hit, replay, summary, track, validation


def fixture_trace(start, n=24):
    predicted = np.zeros(((n+7)//8, 16, 8), dtype=float)
    predicted[:, :, 6] = (8*np.arange(len(predicted))[:, None]+np.arange(16)-start)*.002
    commands = predicted[:, start:start+8].reshape(-1, 8)[:n]
    q = np.zeros((n+1, 9))
    q[1:, :8] = commands
    return predicted, commands.copy(), q


@pytest.mark.parametrize("start", [0, 1])
def test_overlap_and_physical_prefix(start):
    p, commands, q = fixture_trace(start)
    # The old unexecuted action and the same physical time after replanning.
    p[0, 8+start, 1] = .019
    out = track(p, commands, q, start)
    assert out["rewrite8"] == pytest.approx(19) and out["strict_all"] == 1
    assert out["jump8"] == pytest.approx(2) and out["all_mae"] == 0
    assert out["plan_j7_8_mrad"] == pytest.approx(14) and out["plan_direction"] == "green"
    with pytest.raises(AssertionError):
        track(p, commands, q, 1-start)
    p[0, 8+start, 1] = .021
    assert track(p, commands, q, start)["strict_second"] == 0


def test_continuity_late_alarm_and_short_record():
    p, u, q = fixture_trace(1)
    p[1, 9, 0] = .051
    out = track(p, u, q, 1)
    assert out["strict_second"] == 1 and out["strict_all"] == 0
    p, u, q = fixture_trace(1, 12)
    assert track(p, u, q, 1)["strict_all"] is None
    p, u, q = fixture_trace(1)
    q[-1, :7] += .0051
    assert track(p, u, q, 1)["strict_all"] == 0


def test_rotated_pad_box_and_upright_pose():
    # Local +Z points down and so does the prism at state 0.
    pad = np.array([.2, .15, .2, 0., 0., 1., 0.])
    item = np.tile(pad, (3, 1))
    item[:, 2] -= .015
    item[1, 0] -= .021
    item[2, 3:] = [1., 0., 0., 0.]
    np.testing.assert_array_equal(pad_hit(item, pad)[0], [True, False, False])


def test_wrong_pad_then_success():
    p, u, q = fixture_trace(1)
    n = len(u)
    a = np.tile(np.array([1., 0., 0., 1., 0., 0., 0.]), (n+1, 1))
    b = a.copy()
    b[:, 0] = -1.
    item = a.copy()
    item[:, 0] = 0.
    item[:, 2] = .015
    item[8, 0], item[-1, 0] = -1., 1.
    z = dict(target=u, predicted=p, q=q, time=np.arange(n+1)/60, physical=np.arange(n+1)*2,
             ee=a, item=item, orange=a, green=b, worker_ms=np.ones(3), success=np.arange(n+1) == n)
    result = replay(z, "orange", 1, "success")
    assert result["first_pad"] == "green" and result["first_pad_state"] == 8
    assert result["first_goal"] == n and result["first_correct"] == 0 and result["wrong_then_success"] == 1
    z["success"][8] = True
    with pytest.raises(AssertionError):
        replay(z, "orange", 1, "success")


def test_macro_first_arrival_is_distinct_from_eventual_success():
    rows = []
    for scene, label in CHOICE.items():
        goal = GOAL[label]
        pad = "green" if scene == 8800 else "none" if scene == 8801 else goal
        rows.append(dict(scene=scene, method="DP-RGB", choice=label, goal=goal,
                         success=int(scene != 8801), first_correct=int(pad == goal), first_pad=pad,
                         strict_all=1, wrong_then_success=int(scene == 8800), all_mae=.3, plan_correct=1))
    result = summary(rows)
    assert result["balanced_first"] == pytest.approx(2/3)
    assert result["balanced_success"] == pytest.approx(5/6)
    assert result["success"] == 4 and result["no_arrival"] == 1
    md, tex = paper(2, table2([result]))
    assert "66.7%" in md and "83.3%" not in md
    assert r"66.7\%" in tex and r"\toprule" in tex and r"\bottomrule" in tex
    with pytest.raises(ValueError):
        summary(rows[:-1] + [rows[0]])


def test_fr3_horizon_and_pooled_squared_errors():
    target = np.zeros((3, 16, 8))
    pred = np.zeros((4, 3, 16, 8))
    pred[..., :7] = np.array([.001, -.001, .003, -.003])[:, None, None, None]
    pred[..., 7] = .3
    sums = sse_counts(raw_errors(pred, target, 4))
    assert sums["joint_mrad"] == pytest.approx(np.sqrt(5))
    assert sums["joint_n"] == 4*3*16*7 and sums["grip_n"] == 4*3*16
    assert sums["grip_rmse"] == pytest.approx(.3)
    with pytest.raises(ValueError):
        raw_errors(pred[:, :, :15], target, 4)
    with pytest.raises(ValueError):
        raw_errors(pred, target, 1)
    np.testing.assert_array_equal(valid_times(9, 72), [47, 55])
    assert valid_times(9, 71).tolist() == [47]


def test_paired_cluster_bootstrap():
    ids = np.array([[1, 31], [1, 39], [2, 31]])
    x = np.array([[1., 4., 9.], [3., 5., 7.], [2., 6., 8.]])
    design = resampling(ids)
    assert design[1].shape == (2000, 2) and design[2].shape == (2000, 3)
    contrast = paired(x, 4*x, design)
    assert contrast["rmse_diff"] == pytest.approx(-np.sqrt(x.mean()))
    assert contrast["gain_pct"] == contrast["gain_lo"] == contrast["gain_hi"] == 50


def test_split_panels_and_complete_rows():
    cells = [dict(device_panel=gpu, task=task, slots="Full", method="CASR", joint_mrad=value)
             for gpu, value in (("H20", 3.), ("RTX 5090", 4.))
             for task in ("cap", "draw", "dispense", "gauze")]
    result = table1(cells)
    assert len(result) == 2 and [r["cap_mrad"] for r in result] == [4., 3.]
    with pytest.raises(ValueError):
        table1(cells[:-1])
    with pytest.raises(ValueError):
        table1(cells + [cells[0]])


def test_normalization_floor_and_training_order():
    normalized = moments(np.zeros((10, 8)), np.ones((10, 8)))
    np.testing.assert_allclose(normalized["observation.state"]["std"], 1e-6)
    models = [dict(task="cap", seed=0, policy=arm, preflight_sha256="x", order_sha256="aligned")
              for arm in ("act", "diffusion")]
    match_orders(models)
    models[1]["order_sha256"] = "different"
    with pytest.raises(ValueError):
        match_orders(models)


def test_uni_dp_epoch_boundary_and_mask(tmp_path):
    import hashlib
    pairs = [("ep", k, np.arange(n*8).reshape(n, 8) / 1000, None) for k, n in [(83, 49), (13, 48)]]
    ids = np.array([(s, t) for _, s, x, _ in pairs for t in range(len(x)-16)])
    target = np.stack([x[t+1:t+17] for _, _, x, _ in pairs for t in range(len(x)-16)])
    starts = np.where(ids[:, 1] == 0)[0]
    previous = np.roll(target[:, 0], 1, axis=0)
    previous[starts] = target[starts, 0]
    labels = np.concatenate([previous[:, None], target[:, :-1]], axis=1)
    pad = np.zeros((65, 16), dtype=bool)
    pad[starts, 0] = True
    seeds = [int.from_bytes(hashlib.sha256(f"0/grasp_classify/{s}/{t}/rgb_dev".encode()).digest()[:4],
                            "little") for s, t in ids]
    data = dict(ids=ids, target=target, predicted=labels, training_target=labels, pad=pad, noise_seed=seeds,
                prefix_start=1, native=labels[:, 1:9])
    np.savez(tmp_path / "val.npz", **data)
    (tmp_path / "eval_val.json").write_text(
        '{"n":65,"prefix":8,"prefix_start":1,"joint_mrad":0,"gripper_rmse":0,"gripper_rmse_m":0}')
    validation(pairs, tmp_path, "diffusion", True)
    pad[33, 0] = False
    np.savez(tmp_path / "val.npz", **data)
    with pytest.raises(AssertionError):
        validation(pairs, tmp_path, "diffusion", True)


@pytest.mark.parametrize("start", [0, 1])
def test_decoder_uses_exact_normalized_touch_per_observed_frame(tmp_path, start):
    import hashlib
    import json
    from scripts.report_vt_baselines_common import sha
    from scripts.report_vt_baselines_uni import verify_requests

    n = 1 + start
    p, _, q = fixture_trace(start, 8)
    q = q.astype("f")
    # No simulator, policy or captured episode. Encode a reference ramp with a known inverse.
    pixels = np.broadcast_to(np.arange(256, dtype=np.uint8)[None, None, None, :, None],
                             (n, 4, 256, 256, 3)).copy()
    mean = np.array([.485, .456, .406], "f")[:, None]
    std = np.array([.229, .224, .225], "f")[:, None]
    normalized = (np.arange(256, dtype="f")[None] / 255 - mean)/(std+1e-8)
    lut = np.broadcast_to(normalized, (n, 4, 3, 256))
    expected = np.broadcast_to(lut[..., None, :], (n, 4, 3, 256, 256)).copy()
    digest = np.frombuffer(hashlib.sha256(expected).digest(), np.uint8)
    key = np.array([start, 8800, 0])
    weight = np.arange(32, dtype=np.uint8)
    rng = int.from_bytes(hashlib.sha256(b"0/grasp_classify/8800/0/rgb_dev").digest()[:4], "little")
    stats = dict(mean=np.zeros(8), std=np.ones(8))
    path = tmp_path / "requests" / "0000.npz"
    path.parent.mkdir()
    np.savez(path, key=key, weight=weight, rng=rng, raw=q[[0]*n, :8], images=pixels,
             normalized_state=q[[0]*n, :8], lut=lut, normalized_touch=expected[:, 2:], normalized_sha=digest,
             features_var=np.ones((n, 4)), block=p[0], compute_ms=1., worker_ms=2.)
    (tmp_path / "requests.json").write_text(json.dumps({path.name: sha(path)}))
    z = dict(q=q, compute_ms=np.array([1.]), worker_ms=np.array([2.]), predicted=p)
    reset = {"q": q[0].tolist()}
    for k in ("item", "green", "orange", "ee"):
        reset[k] = [0.]*7
        z[k] = np.zeros((9, 7))
    (tmp_path / "reset.json").write_text(json.dumps(reset))
    r = dict(steps=8, prefix_start=start, scene=8800, checkpoint=weight.tobytes().hex(), physical_hz=120)
    out = verify_requests(tmp_path, r, z, {"observation.state": stats})
    assert out["plans"] == 1 and out["left_min_feature_variance"] == out["right_min_feature_variance"] == 1


def test_sensor_range_uses_only_supplied_frames():
    from scripts.report_vt_baselines_uni import finger_range
    q = np.full((11, 9), .02)
    # The prior frame belongs to DP only. Terminal state is never a policy input.
    q[7, 7], q[10, 7] = .05, -.01
    before = q.copy()
    act, dp = (finger_range(q, 10, offset) for offset in (0, 1))
    assert (act["obs_finger_count"], act["obs_finger_outside"]) == (2, 0)
    assert (dp["obs_finger_count"], dp["obs_finger_outside"]) == (4, 1)
    assert dp["obs_finger_min"] == .5 and dp["obs_finger_max"] == 1.25
    np.testing.assert_array_equal(q, before)
