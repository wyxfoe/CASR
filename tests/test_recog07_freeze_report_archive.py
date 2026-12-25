"""Synthetic v1 archives. No disk inputs other than files made inside tmp_path."""
from copy import deepcopy
import json
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from recog07_freeze_report_archive import (
    METRICS, PROJECT, PROTOCOL, SHAPES, TASK, Key, bytehash, filehash, inventory,
    official, parse, receipt, validate_index,
)
from recog07_freeze_report_trace import (
    CAPS, JOINTS, noise_hash, preprocess, read_trace, sensors, validate_requests,
)
from ovtm_audit_signals import panda


def write(p, obj):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, default=lambda a: a.tolist(), allow_nan=False))


def identity(k, grant=1):
    return dict(**k.fields(), git="1"*40, policy_sha256="b"*64, grant_id=f"{grant:032x}")


def row(k, grant=1):
    return dict(**identity(k, grant), consumed=True, receipt=str(k.directory / "completed.json"),
                receipt_sha256="a"*64)


def accepted():
    return dict(project=PROJECT, metrics_sha256=METRICS, protocol_sha256=PROTOCOL,
                train=[row(Key("R4", "query"))], rollout=[row(Key("R4", "query", 9000), 2)])


def build_archive(run, key, *, t=5, success=False, missing_images=False, grant=2):
    """Construct all arrays and raw streams, including a partial last prefix."""
    info = dict(**identity(key, grant), task=TASK, schema_version=1, archive_complete=not missing_images,
                consumed=True, official_valid=True, success=success, steps=t,
                reason="done", gaps=["missing images"] if missing_images else [])
    base = run / key.directory
    write(base / "reset_entered.json", identity(key, grant))
    n = t+1
    goals = [dict(success=bool(success and i == t), **({"target_released": True} if success else {}))
             for i in range(1, n)]
    ep = dict(seed=key.scene, status="completed", steps=t, goal_status=goals[-1], success=success,
              reason="done", terminated=not success, truncated=False, perturbation={"enabled": False},
              action_clipping={"clipped_steps": 1})
    report = dict(status="completed", score_complete=True, score_type="nominal",
                  seeds=[key.scene], episodes=[ep], episodes_requested=1, episodes_completed=1,
                  successes=int(success), max_steps=552, replan_every_steps=4, control_hz=20)
    write(base / "results.json", report)
    write(base / "goals.json", goals)
    z = dict(time=np.arange(n)/20., sim_step=np.arange(n)+24, success=np.array([g["success"] for g in goals]))
    for name, shape in dict(joints=(9,), velocity=(9,), robot_base=(13,), objects=(3, 13),
                            ee=(7,), destination=(13,), actual_opening_m=(), gel_force_w=(5, 2, 3, 3),
                            case_force_w=(5, 2, 3, 3), gel_net_w=(5, 2, 3), case_net_w=(5, 2, 3)).items():
        z[name] = np.zeros((n, *shape), "f")
    for name in ("robot_base", "objects", "ee", "destination"):
        z[name][..., 3] = 1
    z["objects"][:, :, 0] = [0., .12, .24]
    z["destination"][:, 0] = .12 if success else .5
    z["joints"][:, :7] = [0., -.569, 0., -2.81, 0., 3.037, .741]
    p, rot = panda(z["joints"], z["robot_base"])
    z["ee"][:, :3] = p+rot.apply([-.00059807, .00027374, .22518199])
    z["ee"][:, 3:] = np.roll(rot.as_quat(), 1, axis=-1)
    z["predicted_chunks"] = np.zeros(((t+3)//4, 16, 8), "f")
    offset = z["joints"][0, :7]
    z["predicted_chunks"][:, :, :7] = offset
    z["predicted_chunks"][0, 1, 7] = 1.2
    raw = z["predicted_chunks"][:, :4].reshape(-1, 8)[:t].copy()
    sent = raw.copy()
    sent[1, 7] = 1
    command = sent.copy()
    command[:, :7] = 0
    z.update(raw_targets=raw, applied_targets=sent, arm_processed=sent[:, :7].copy(),
             finger_processed=np.repeat((sent[:, 7:]+1)*.02, 2, axis=1), controller_command=command)
    np.savez(base / "trajectory.npz", **z)
    np.savez(base / f"seed{key.scene:05d}_clipped_actions.npz", steps=[2], raw_targets=raw[1:2],
             applied_targets=sent[1:2])
    score = dict(floor_tolerance_m=.003, pose_window_s=.5, max_position_drift_m=.005,
                 max_orientation_drift_rad=.1, stable_steps=1,
                 goals=[dict(ref_obj=cap, target="bowl", xy_threshold=.018, require_released=(j == 1),
                             relationship="in" if j == 1 else "not_in") for j, cap in enumerate(CAPS)])
    initial = {k: z[k][0] for k in ("joints", "velocity", "robot_base", "objects", "ee", "destination")}
    limits = [[-4., 4.]] * 7
    arm = dict(arm_joint_names=JOINTS[:7], state_names=JOINTS, observations="pre-action",
               arm_offset=offset, arm_scale=[.5]*7, arm_position_limits=limits)
    tr = dict(**identity(key, grant), task=TASK, dt=.05, physics_dt=.01, decimation=5, quaternion="wxyz",
              object_names=list(CAPS), scene_keys=[CAPS[0], "object", CAPS[2]], destination="bowl",
              filters=[f"/World/{c}" for c in CAPS], joint_names=JOINTS, score=score,
              initial=initial, reset=initial, first_counter=24, arm_limits=limits, shapes=SHAPES,
              contract={"joint_action": arm})
    write(base / "reset.json", tr)
    tr.update(steps=t, goal=goals[-1], pre_reset=not success, terms=[])
    write(base / "trace.json", tr)
    frames, req, rgb, touch = [], [], [], []
    (base / "raw").mkdir()
    for i in range(n):
        frame = {k: np.full(shape, [i, j*50, (i+j)%256], "u1")
                 for j, (k, shape) in enumerate(SHAPES.items())}
        for k, v in frame.items():
            if not missing_images:
                with (base / "raw" / f"{k}.rgb").open("ab") as f:
                    f.write(v.tobytes())
        frames.append(dict(t=i, scene_seed=key.scene, time_s=i/20, sim_step=i+24,
                           request_t=(i//4*4 if i < t else None),
                           sha256={k: bytehash(a) for k, a in frame.items()}))
        a, b = preprocess(frame)
        rgb.append(a)
        touch.append(b)
        if i % 4 == 0 and i < t:
            ri = [max(0, i+k) for k in range(-6 if key.window == "R4" else -30, 1, 2)]
            ti = [max(0, k) for k in range(i-31, i+1)]
            req.append(dict(**key.fields(), policy_sha256=info["policy_sha256"], t=i, time_s=i/20,
                            rgb_indices=ri, touch_indices=ti, prediction_sha256=bytehash(
                                z["predicted_chunks"][i//4]), noise_sha256=noise_hash(key.scene, i),
                            tactile_stats=[dict(mean=0., variance=.1, max_abs=1., nonzero=512,
                                                sha256=d*64) for d in ("a", "b")],
                            executed=min(4, t-i), latency_ms=20.,
                            input_sha256=dict(state=bytehash(z["joints"][i]),
                                              rgb=bytehash(np.stack([rgb[k] for k in ri])),
                                              touch=bytehash(np.stack([touch[k] for k in ti])))))
    write(base / "requests.json", req)
    if not missing_images:
        write(base / "frames.json", frames)
    info["sha256"] = {str(p.relative_to(base)): filehash(p) for p in base.rglob("*") if p.is_file()}
    if missing_images:
        info["error"] = "missing images"
    dest = base / ("failed.json" if missing_images else "completed.json")
    write(dest, info)
    return dict(**identity(key, grant), receipt=str(dest.relative_to(run)), consumed=True,
                receipt_sha256=filehash(dest))


def test_index_whitelist():
    data = accepted()
    assert len(validate_index(data)) == 2
    for field, bad in (("train_seed", False), ("scene_seed", 9005), ("scene_seed", 9000.0),
                       ("receipt", "../other"), ("mode", "hybrid"), ("policy_sha256", "e"*64),
                       ("window", "L16"), ("grant_id", "0"*31+"1"), ("consumed", False)):
        copy = deepcopy(data)
        copy["rollout"][0][field] = bad
        with pytest.raises(ValueError):
            validate_index(copy)
    data["rollout"].append(data["rollout"][0])
    with pytest.raises(ValueError, match="duplicate key"):
        validate_index(data)
    for stale in ("metrics_sha256", "protocol_sha256"):
        data = accepted()
        data[stale] = "f"*64
        with pytest.raises(ValueError, match="stale"):
            validate_index(data)


@pytest.mark.parametrize("data", ['{"a":1,"a":2}', '{"x":1e999}', 'NaN', '-Infinity'])
def test_invalid_json(data):
    with pytest.raises(ValueError):
        parse(data)


@pytest.fixture
def archive(tmp_path):
    key = Key("L16", "parallel", 9004)
    row = build_archive(tmp_path, key)
    folder = tmp_path / key.directory
    info = receipt(tmp_path, row)
    ep = official(info, parse((folder / "results.json").read_bytes()))
    tr, goals, z, diag = read_trace(folder, info, ep)
    return tmp_path, folder, row, info, ep, tr, goals, z, diag


def test_archive_packets_and_clipping(archive):
    root, folder, row, info, ep, tr, goals, z, diag = archive
    assert diag["clipped_steps"] == 1 and ep["success"] is False
    assert len(inventory(root, row, info)) == 14
    packets = parse((folder / "requests.json").read_bytes())
    req = validate_requests(packets, info, z)
    assert req[4]["executed"] == 1
    touch, checks = sensors(folder, tr, req)
    assert touch.shape == (6, 2, 28, 16) and checks["verified_input_packets"] == 2
    assert all(v == 6 for v in checks["unique_frames"].values())
    for field, bad in (("rgb_indices", [5]*16), ("touch_indices", [4]*32), ("executed", 4),
                       ("prediction_sha256", "f"*64), ("noise_sha256", "a"*64)):
        copied = deepcopy(packets)
        copied[1][field] = bad
        with pytest.raises(ValueError):
            validate_requests(copied, info, z)
    req[4]["input_sha256"]["rgb"] = "a"*64
    with pytest.raises(ValueError, match="pixels"):
        sensors(folder, tr, req)


def test_no_path_escape_or_unbound_files(archive):
    root, folder, row, info, *_ = archive
    rogue = folder / "rogue"
    rogue.symlink_to(folder / "trace.json")
    with pytest.raises(ValueError, match="link"):
        inventory(root, row, info)
    rogue.unlink()
    rogue.write_text("changed")
    with pytest.raises(ValueError, match="unlisted"):
        inventory(root, row, info)
    rogue.unlink()
    (folder / "raw/gsmini_right.rgb").write_bytes(b"broken")
    with pytest.raises(ValueError, match="checksum"):
        inventory(root, row, info)
    with pytest.raises(ValueError, match="checksum"):
        receipt(root, dict(row, receipt_sha256="2"*64))


def test_failed_receipt_may_have_valid_success(tmp_path):
    key = Key("R4", "vision", 9001)
    row = build_archive(tmp_path, key, t=11, success=True, missing_images=True)
    info = receipt(tmp_path, row)
    report = parse((tmp_path / key.directory / "results.json").read_bytes())
    assert official(info, report)["success"] is True
    report["episodes"][0]["goal_status"]["success"] = False
    with pytest.raises(ValueError):
        official(info, report)


def add_model(run, key, grant=1):
    rec = row(key, grant)
    path = run / rec["receipt"]
    write(path, dict(**identity(key, grant), sha256={"policy.pt": rec["policy_sha256"]}))
    rec["receipt_sha256"] = filehash(path)
    return rec


@pytest.mark.parametrize("missing", [False, True])
def test_single_score_only_after_acceptance(tmp_path, missing):
    from recog07_freeze_report import publish_score, saved_score

    key = Key("R4", "query", 9000)
    data = accepted()
    data["rollout"] = [build_archive(tmp_path, key, missing_images=missing)]
    data["train"] = [add_model(tmp_path, key.model)]
    ix = validate_index(data)
    with pytest.raises(ValueError, match="not accepted"):
        publish_score(tmp_path, Key("R4", "query", 9001), ix, "a"*64)
    result = publish_score(tmp_path, key, ix, "a"*64)
    assert result["verified"] is (not missing)
    saved = saved_score(tmp_path, key, ix)
    assert saved["episode"]["pixels_verified"] is (not missing)
    assert saved["episode"]["official_valid"] and saved["episode"]["success"] is False
    assert saved["episode"]["selection"] == "none" and saved["episode"]["continuous"]
    assert saved["diagnostics"]["fk_um"] < 10
    with pytest.raises(ValueError, match="published"):
        publish_score(tmp_path, key, ix, "a"*64)
    ix[key]["grant_id"] = "f"*32
    with pytest.raises(ValueError, match="stale"):
        saved_score(tmp_path, key, ix)


def test_dual_pre_position_content():
    from recog07_freeze_report_trace import check_latents

    item = dict(mean=0., variance=.01, max_abs=.5, nonzero=86, sha256="a"*64)
    check_latents([item, item])
    for bad in ([], [item], [item, dict(item, nonzero=0)], [dict(item, variance=0.), item],
                [item, dict(item, mean=float("nan"))]):
        with pytest.raises(ValueError):
            check_latents(bad)
