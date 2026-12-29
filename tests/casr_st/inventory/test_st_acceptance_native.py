"""Small local files exercise the native checks. No simulator, model construction, or remote IO."""
import io
from itertools import product
import json
import shutil
import subprocess
import tarfile

import numpy as np
import pytest

from scripts.casr_st.inventory import archive
from scripts.casr_st.inventory.acceptance import events, extract, fit, media, native, physical, protocol, release
from scripts.casr_st.inventory.acceptance.common import (NEW, RUN, SCENE, SEEDS, TABLE, digest, route, sha,
                                                       suffix, token, train_hash, variant)

H = "a"*64
G = "b"*40


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))


def test_frozen_plan_order_and_key_binding(tmp_path):
    modes = tuple(NEW)
    fits = [dict(run_id=RUN, mode=m, task="recog07", train_seed=s, attempt=1, scene_id="", queue="T1+T2",
                 steps=8000, batch=128, config_hash=train_hash(m, s)) for s, m in product(SEEDS, modes)]
    episodes = []
    for i, scene in enumerate(SCENE):
        for j in range(3):
            s = (i+j) % 3
            for k in range(5):
                m = modes[(i+s+k) % 5]
                h = train_hash(m, s)
                episodes.append(dict(run_id=RUN, mode=m, task="recog07", train_seed=s, attempt=1, scene_id=scene,
                                     queue="T1" if i < 5 else "T2", order=len(episodes), train_hash=h,
                                     config_hash=digest([h, scene])))
    (tmp_path / "train_plan.csv").write_bytes(release.csv_bytes(fits))
    path = tmp_path / "rollout_plan.csv"
    path.write_bytes(release.csv_bytes(episodes))
    assert list(map(len, protocol.plans(tmp_path, {"run_id": RUN}, False))) == [15, 300]
    for k, v in (("config_hash", H), ("train_hash", H), ("scene_id", 9104), ("attempt", 2)):
        path.write_bytes(release.csv_bytes([dict(episodes[0], **{k: v}), *episodes[1:]]))
        with pytest.raises(ValueError):
            protocol.plans(tmp_path, {"run_id": RUN}, False)
    path.write_bytes(release.csv_bytes([dict(episodes[1], order=0), dict(episodes[0], order=1), *episodes[2:]]))
    with pytest.raises(ValueError, match="order"):
        protocol.plans(tmp_path, {"run_id": RUN}, False)


@pytest.mark.parametrize("m", [*NEW, "V_CUR", "NF_CUR", "D", "NF", "V"])
def test_visual_and_touch_protocols(m):
    row = native.sampling(m, 52)
    expected = ([52]*17 if m.endswith("_CUR") else list(range(36, 53)) if m.endswith("_SHORT")
                else [*range(21, 52, 2), 52])
    assert row["rgb_indices"] == expected
    assert row["length"] == 31 and row["current_indices"] == [52]*4
    assert row["touch_indices"] == list(range(21, 53))
    assert native.sampling(m, 0)["rgb_indices"] == [0]*17
    if "_" in m:
        assert row["wire_touch_indices"] == ([] if m.startswith("V") else list(range(21, 53)))
        assert row["wire_rgb_indices"] == ([52] if m.endswith("_CUR") else expected)
    if m in NEW:
        assert native.sampling(m, 0)["valid"] is False and native.sampling(m, 4)["valid"] is True


@pytest.mark.parametrize("m", ("V_SHORT", "D_SPAVG", "NF_SHORT"))
def test_request_clock_predictions_noise_and_omitted_channels(m):
    ident = dict(mode=m, seed=1, scene=9000, checkpoint_sha256=H, **variant(m))
    z = dict(predicted_chunks=np.zeros((2, 16, 8), np.float32), joints=np.zeros((6, 9), np.float32))
    requests = []
    for j, t in enumerate((0, 4)):
        packet = dict(rgb=H, touch=H, state=archive.array_sha(z["joints"][t]), length=archive.array_sha(np.int64(t)))
        wire = dict(packet)
        if m == "V_SHORT":
            del wire["touch"]
        requests.append(dict(**ident, **native.sampling(m, t), train_seed=1, scene_seed=9000,
                             t=t, group="T1", time_s=t*.05, executed=4 if not t else 1, input_sha256=packet,
                             wire_sha256=wire, prediction_sha256=archive.array_sha(z["predicted_chunks"][j]),
                             noise_key=[0, "recog/07", 9000, t, "sample"], noise_sha256=native.noise(9000, t)))
    assert list(native.verify_requests(requests, ident, 5, z)) == [0, 4]
    for field, replacement in (("valid", False), ("executed", 4), ("noise_sha256", H), ("length", 0),
                               ("wire_sha256", {"rgb": H}), ("rgb_indices", [4]*17), ("prediction_sha256", H),
                               ("wire_touch_indices", [1]*32), ("checkpoint_sha256", "c"*64)):
        with pytest.raises(ValueError):
            native.verify_requests([requests[0], dict(requests[1], **{field: replacement})], ident, 5, z)


def test_pose_sign_and_velocity():
    state = dict(joints=[0.]*9, objects=[[0., .1, .1, 1., 0., 0., 0.]+[0.]*6 for _ in range(3)],
                 destination=[0., .1, .1, 1., 0., 0., 0.]+[0.]*6)
    pose = physical.pose_hashes(state)
    state["objects"][1][3] = -1.
    state["destination"][10] = .1
    state["joints"][1] = -0.
    assert physical.pose_hashes(state) == pose
    state["objects"][2][1] += 1e-13
    assert physical.pose_hashes(state)["objects"] != pose["objects"]
    state["objects"][1][3] = .75
    with pytest.raises(ValueError, match="quaternion"):
        physical.pose_hashes(state)


def test_frame_receipt_and_stream_timing():
    records = [dict(scene_seed=9000, t=i, sim_step=100+i, time_s=i/20,
                    request_t=None if i == 4 else 0, sha256=dict.fromkeys(physical.STREAMS, H)) for i in range(5)]
    physical.frame_index(records, {"first_counter": 100}, 9000, 4)
    records[-1]["request_t"] = 4
    with pytest.raises(ValueError):
        physical.frame_index(records, {"first_counter": 100}, 9000, 4)
    frames = [dict(pts=i*5, best_effort_timestamp=i*5, width=1280, height=720) for i in range(5)]
    value = dict(frames=frames, streams=[dict(codec_name="h264", width=1280, height=720,
                                             avg_frame_rate="20/1", time_base="1/100")])
    media.stream_check(value, 5)
    with pytest.raises(ValueError, match="count"):
        media.stream_check(value, 4)
    frames[3].update(pts=10, best_effort_timestamp=10)
    with pytest.raises(ValueError, match="timestamp"):
        media.stream_check(value, 5)


def test_collection_binds_movie_score_archive_and_scene():
    row = dict(**route("D_SPAVG", 1, 9000), steps=552, success=0, correct_lift=1, receipt_sha256=H,
               video_sha256=H, score_sha256=H)
    path = "evidence/recog07/D_SPAVG_s1/9000.tar.zst"
    info = dict(mode="D_SPAVG", seed=1, scene=9000, key="D_SPAVG_s1_9000", success=False, correct_lift=1,
                steps=552, frames=553, score_sha256=H, movie_sha256=H, receipt_sha256=H, archive=path,
                archive_sha256=H, members_verified=16, verified=True, mirrors=2, bytes=100)
    media.collection(info, row, path, 16)
    for k, bad in (("mirrors", 1), ("scene", 9001), ("correct_lift", 0), ("verified", 1), ("frames", 552),
                   ("archive", "../x"), ("archive_sha256", "z"*64), ("movie_sha256", "c"*64),
                   ("members_verified", 15), ("bytes", 0), ("success", 0)):
        with pytest.raises(ValueError):
            media.collection(dict(info, **{k: bad}), row, path, 16)


@pytest.mark.skipif(not shutil.which("zstd"), reason="native archive decoder unavailable")
def test_local_archive_round_trip_and_extra_member(tmp_path):
    path = tmp_path / "proof.tar.zst"
    payload = io.BytesIO()
    with tarfile.open(fileobj=payload, mode="w") as f:
        for key in ("completed.json", "raw/agentview.rgb"):
            info = tarfile.TarInfo("./"+key)
            info.size = 5
            f.addfile(info, io.BytesIO(b"proof"))
    path.write_bytes(subprocess.check_output(["zstd", "-q", "-c", "-T1"], input=payload.getvalue()))
    expected = dict.fromkeys(("completed.json", "raw/agentview.rgb"), sha(b"proof"))
    media.tar_members(path, expected)
    with pytest.raises(ValueError, match="hash"):
        media.tar_members(path, dict(expected, **{"raw/agentview.rgb": H}))
    with pytest.raises(ValueError, match="unexpected"):
        media.tar_members(path, {"completed.json": sha(b"proof")})


def test_native_file_manifest_after_migration(tmp_path):
    receipt = dict(scene=9000, sha256=dict.fromkeys(media.RAW | media.LIGHT, sha(b"record")))
    for k in media.LIGHT:
        (tmp_path / k).write_bytes(b"record")
    assert media.files(tmp_path, receipt) == 0
    (tmp_path / "raw").mkdir()
    (tmp_path / "raw/agentview.rgb").write_bytes(b"bad")
    with pytest.raises(ValueError):
        media.files(tmp_path, receipt)
    del receipt["sha256"]["raw/agentview.rgb"]
    with pytest.raises(ValueError, match="member"):
        media.files(tmp_path, receipt)


def test_scope_and_pending_states(tmp_path):
    root = tmp_path / RUN
    key = ("V_SHORT", 2)
    assert extract.pending_model(root, *key) == "no_training_receipt"
    folder = root / "train" / suffix(*key)
    write(folder / "manifest.json", {})
    assert extract.pending_model(root, *key) == "fit_in_progress"
    write(folder / "completed.json", {})
    assert extract.pending_model(root, *key) == "weight_not_local"
    write(folder / "model.pt", {})
    assert extract.pending_model(root, *key) == "no_deployment_receipt"
    assert extract.pending_episode(root, *key, 9001, {}) == "no_native_terminal"
    extract.verify_scope(root)
    write(root / "control/collected/D_SHORT_s2_9001.json", {})
    with pytest.raises(ValueError, match="unregistered"):
        extract.verify_scope(root)
    assert not extract.available_current(None)
    path = tmp_path / TABLE
    write(path / "control/collected" / (token("V_CUR", 0, 9000)+".json"), {})
    assert not extract.available_current(path)


def test_runs_contact_and_lift_threshold():
    assert events.runs([True, False, True, True, True, False], 3) == [(2, 5)]
    assert events.first3([False, True, True, True], 1) == 1
    assert events.first3([True, True, False, True]) is None
    z = dict(objects=np.zeros((5, 3, 13)), ee=np.zeros((5, 7)))
    z["objects"][..., 3] = 1
    xyz = np.zeros((5, 3, 3))
    xyz[1:, 1, 2] = [14.99, 15, 15, 15]
    load = np.ones((5, 3), bool)
    root, bottom = events.lift_masks(z, load, xyz)
    assert events.first3(root[:, 1]) == events.first3(bottom[:, 1]) == 2
    load[3, 1] = False
    assert events.first3(events.lift_masks(z, load, xyz)[0][:, 1]) is None


def test_preflight_release_and_deployment_tolerance(tmp_path):
    m = "NF_SHORT"
    p = dict(banks={"long": H, "short": "c"*64}, source_manifest=H)
    control = tmp_path / "control"
    pre = dict(task="recog07", protocol_sha256=digest(p), git=G, package=H, banks=p["banks"],
               initial={m+"_s0": H}, modes={m: dict(n_total=12, n_trainable=12, stage2={"n_active": 12},
                                                       routes=["gh", "gq", "u", "z"], init_sha=H)})
    path = control / "preflight_recog07.json"
    write(path, pre)
    manifest = dict(mode=m, seed=0, params=12, parent_mode="NF", init_sha256=H, git=G,
                    protocol_sha256=digest(p), preflight_sha256=sha(path.read_bytes()),
                    checkpoint_sha256=H, cache_sha256=p["banks"]["short"])
    sign = dict(task="recog07", seed=0, engineering_accepted=True, protocol_sha256=digest(p),
                pilots=dict.fromkeys(NEW, H))
    write(control / "expand_recog07.json", sign)
    fit.gates(tmp_path, manifest, H, p)
    with pytest.raises(ValueError):
        fit.gates(tmp_path, manifest, "d"*64, p)
    noises = ("187bffd8681a0ac10f5d22eb7069d459d19d7a4b61eb990e8f900d7873bda907",
              "71f1e70938e4786a9c6c6d555a4612fa9076e251a1d721003d4639e4ea658a86",
              "b63dedc644b86bbf0a2426899e4a94d2e591805558886ac74e64209757caaeca")
    rows = [dict(t=t, valid=True, exact_singleton=True, episode=1201007, noise=h, target=H,
                 arm_max_mrad=.1, grip_max=.01) for t, h in zip((0, 4, 52), noises)]
    mixed = dict(valid=True, observer_exact=True, calls=20, length=[0, 4, 31],
                 fields=["current", "length", "past", "touch"], keys=[[1201007, t] for t in (0, 4, 52)],
                 noise_sha256="2943ec26d5cb52aba82c8975829e095205aa972272c26c75912b8766459818f6")
    for name in ("raw_vs_stored", "raw_vs_validation", "stored_vs_validation"):
        mixed[name] = dict(arm_max_rad=.004, grip_max=.05)
    proof = dict(task="recog07", mode=m, seed=0, valid=True, train_revision=G, revision=G, **variant(m),
                 protocol_sha256=digest(p), bank_sha256=manifest["cache_sha256"], checkpoint_sha256=H,
                 rows=rows, mixed=mixed)
    path = control / "deploy.json"
    write(path, proof)
    assert fit.deployment(path, manifest)["arm_max_mrad"] == .1
    for changes in ({"checkpoint_sha256": "c"*64}, {"visual_sampling": "long"}, {"parent_mode": "D"},
                    {"mixed": dict(mixed, calls=19)}, {"mixed": dict(mixed, fields=mixed["fields"]+["instant"])},
                    {"rows": [dict(rows[0], grip_max=.0501), *rows[1:]]}):
        write(path, dict(proof, **changes))
        with pytest.raises(ValueError):
            fit.deployment(path, manifest)


def test_same_pad_onset_uses_later_frame_and_exact_request():
    force = np.zeros((120, 2, 3), bool)
    force[70:78, 1, 1] = True
    pads = np.zeros((25, 2, 28, 16), np.uint8)
    pads[15:17, 1] = 10
    z = dict(gel_force_w=np.zeros(25), case_force_w=np.zeros(25))
    onsets = events.pad_onsets(pads, z)
    assert onsets == [(15, 1)]
    event = dict(cap="cap_horizontal", first_touch_tick=71, last_tick=78, ambiguous=False, touch_frame=15,
                 touch_side="right", touch_confirm_frame=16, read_request_t=16, image_status="matched")
    assert events.read_time(event, force, 24, onsets) == 16
    with pytest.raises(ValueError):
        events.read_time(dict(event, touch_side="left"), force, 24, onsets)
    with pytest.raises(ValueError):
        events.read_time(dict(event, read_request_t=12), force, 24, onsets)


def test_raw_frame_hash_and_wire_reconstruction(tmp_path):
    (tmp_path / "raw").mkdir()
    frame = dict(sha256={})
    for i, name in enumerate(physical.STREAMS):
        payload = bytes([i]) * (448*448*3 if i < 2 else 240*320*3)
        (tmp_path / "raw" / (name+".rgb")).write_bytes(payload*2)
        frame["sha256"][name] = sha(payload)
    rgb = bytes(256*256*3)+b"\1"*(256*256*3)
    pads = b"\2"*(16*28)+b"\3"*(16*28)
    packet = dict(**native.sampling("V_CUR", 0), input_sha256=dict(rgb=sha(rgb*17), touch=sha(pads*32)),
                  wire_sha256=dict(rgb=sha(rgb)))
    assert physical.pixels(tmp_path, [frame, frame], [packet]).shape == (2, 2, 28, 16)
    packet["wire_sha256"]["rgb"] = sha(rgb*17)
    with pytest.raises(ValueError):
        physical.pixels(tmp_path, [frame, frame], [packet])
    frame["sha256"]["agentview"] = H
    with pytest.raises(ValueError, match="raw frame hash"):
        physical.pixels(tmp_path, [frame, frame], [packet])
