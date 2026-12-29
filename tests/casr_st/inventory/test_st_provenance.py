"""Synthetic evidence adversarial cases, without a checkout of the run data."""

import json
from subprocess import CompletedProcess
from itertools import product

import numpy as np
import pytest

from scripts.casr_st.inventory import archive, snapshots
from scripts.casr_st.inventory.identity import ADAPTIVE, LEGACY, PAPER, SEEDS, SCENES


def survey(**changes):
    raw = dict(host="local", time="2026-12-29T18:28:49+00:00", files=[], matches=[],
               jobs=[], locks=[], roots=[ADAPTIVE], read_errors=[])
    raw.update(changes)
    return json.dumps(raw)


@pytest.mark.parametrize("change", [
    {"matches": ["old/manifest.json"]}, {"matches": ["Vision w Spatial Avg"]},
    {"matches": ["CASR-Short"]}, {"jobs": [[2, 9, "python", ["D_SPAVG_s0"]]]},
    {"jobs": [[2, 9, "python", ["past_stride1"]]]}, {"locks": ["casr_st/NF_short.lock"]},
    {"roots": ["st44_45_archive"]}, {"host": "other"}, {"read_errors": ["not mounted"]},
    {"files": None}, {"roots": []}, {"time": ""}, {"time": "2026-12-29"},
    {"files": [["legacy/recog07/NF_SHORT_s1/model.pt", 3, 1, ""]]},
    {"files": [["legacy/recog07/spatial_mean/model.pt", 3, 1, ""]]},
    {"files": [["legacy/recog07/V-short_s1/resume.pt", 3, 1, ""]]},
    {"files": [["legacy/recog07/dense16/manifest.json", 3, 1, ""]]},
    {"files": [["legacy/../manifest.json", 3, 1, ""]]},
    {"files": [["legacy/manifest.json", 3, 1, "invalid"]]},
    {"files": [["legacy/file", 3, 1, ""]] * 2},
])
def test_unresolved_hit_and_partial_survey_require_review(change):
    with pytest.raises(ValueError):
        snapshots.parse(survey(**change), "local")


def test_scoped_exclusions_preserve_other_tasks():
    hits = ["src/scripts/export_casr_studies.py", "src/scripts/casr_stdio.py",
            "src/docs/CASR_STUDIES.md", f"{ADAPTIVE}/cache/draw/plan.json",
            f"{PAPER}/B/final/manifest.json",
            "univtac_20261223/vcpkg/buildtrees/zstd/.github/workflows/dev-short-tests.yml"]
    _, counts = snapshots.parse(survey(matches=hits), "local")
    assert counts == {"legacy_script_or_document": 3, "other_task_cache": 1,
                      "paper_tables_linking_casr_studies": 1, "third_party_workflow": 1}
    for path in ("st44/scripts/casr_stdio.py", f"{ADAPTIVE}/cache/recog07/plan.json",
                 "other/B/final/manifest.json", "recog07/dev-short-tests.yml"):
        with pytest.raises(ValueError):
            snapshots.parse(survey(matches=[path]), "local")


def test_mirrors_are_not_new_keys_or_substitutes():
    path = f"{ADAPTIVE}/train/recog07/D_s2/model.pt"
    mirror = f"copy/{path}"
    files = {path: (4, "same"), mirror: (4, "same")}
    expected = {path: "same"}
    assert snapshots.compare(files, expected, expected) == 1
    for bad in ((4, "other"), (0, "same"), (4, "")):
        with pytest.raises(ValueError, match="conflicting"):
            snapshots.compare({**files, mirror: bad}, expected, expected)
    with pytest.raises(ValueError, match="unavailable"):
        snapshots.compare({mirror: files[mirror]}, expected, expected)


def test_opaque_recog_asset_and_missing_canonical_file():
    files = {"local": {}, "h200": {}}
    for mode, seed in product(LEGACY, SEEDS):
        model = f"{mode}_s{seed}"
        files["h200"][snapshots.PREFIX + model + "/model.pt"] = (3, "")
        for scene in SCENES:
            files["local"][f"{snapshots.ROLLOUT}{model}/{scene}/completed.json"] = (4, "")
    snapshots.check_directories(files)
    for bad in ("other/train/recog07/s0/model.pt", "other/cache/recog07/complete.json",
                "old/recog07/X/resume.pt", "other/recog/07/alias_s0/model.pt",
                snapshots.ROLLOUT + "V_s1/9999/completed.json", snapshots.PREFIX + "unknown/manifest.json"):
        files["local"][bad] = (4, "")
        with pytest.raises(ValueError):
            snapshots.check_directories(files)
        del files["local"][bad]
    del files["h200"][snapshots.PREFIX + "D_s2/model.pt"]
    with pytest.raises(ValueError, match="partial survey"):
        snapshots.check_directories(files)


def test_request_identity_and_noise_across_parents():
    noises = {}
    for mode in ("V", "D", "NF"):
        ident = dict(mode=mode, seed=1, scene=9104)
        req = []
        for tick in range(0, 34, 4):
            past = [max(tick-i, 0) for i in range(31, 0, -2)]
            req.append(dict(**ident, scene_seed=9104, train_seed=1, t=tick, current_indices=[tick]*4,
                            rgb_indices=past+[tick], history_source_indices=past,
                            touch_indices=[max(tick-i, 0) for i in range(31, -1, -1)],
                            uses_touch=(mode in ("D", "NF")), length=min(tick, 31),
                            executed=min(4, 34-tick), noise_sha256=f"{tick:064x}"))
        archive.verify_requests(req, ident, 34, noises)
        for change in (dict(uses_touch=mode == "V"), dict(executed=4), dict(length=16),
                       dict(rgb_indices=list(range(16, 33))), dict(noise_sha256="b"*64),
                       dict(touch_indices=list(range(32))), dict(scene_seed=9000)):
            with pytest.raises(ValueError):
                archive.verify_requests([*req[:-1], dict(req[-1], **change)], ident, 34, noises)
    assert len(noises) == 9


def test_direct_feedback_and_missing_split_clocks(tmp_path):
    path = tmp_path / "plans.npz"
    gates = np.full((1, 20, 16, 3), 0.2, dtype=np.float32)
    gates[..., 1] = -1
    a = np.zeros((1, 16, 8), np.float32)
    receipt = dict(noise_sha256=archive.array_sha(a[0]), prediction_sha256=archive.array_sha(a[0]),
                   gates_sha256=archive.array_sha(gates[0]), latency_ms=3., roundtrip_ms=5.)
    np.savez(path, noise=a, target=a, gates=gates, t=[0], latency_ms=[3.], roundtrip_ms=[5.])
    assert archive.verify_plans(path, [receipt], "D") is False
    for mode in ("V", "NF"):
        with pytest.raises(ValueError, match="gate path"):
            archive.verify_plans(path, [receipt], mode)
    for changed in (dict(noise_sha256="a"*64), dict(gates_sha256="a"*64), dict(roundtrip_ms=6.),
                    dict(pack_ms=2.)):
        with pytest.raises(ValueError):
            archive.verify_plans(path, [dict(receipt, **changed)], "D")


def test_normalization_requires_matching_float32_bytes_and_native_shapes():
    norm = {name: [0.0] * (9 if name[0] == "c" else 8) for name in ("cm", "cs", "ym", "ys")}
    for bad in (norm, dict(norm, cm=norm["cm"][:-1])):
        with pytest.raises(ValueError, match="normalization"):
            archive.normalizations(dict(norm=bad, stats_sha256=archive.cache_digest(bad)))
    with pytest.raises(ValueError, match="JSON digest"):
        archive.normalizations(dict(norm=norm, stats_sha256="0"*64))


def test_trajectory_prediction_state_length_and_time(tmp_path):
    path = tmp_path / "trajectory.npz"
    chunk = np.ones((16, 8), np.float32)
    state = np.arange(9, dtype=np.float32)
    np.savez(path, joints=[state], predicted_chunks=[chunk])
    digests = dict(state=archive.array_sha(state), length=archive.array_sha(np.int64(0)))
    request = dict(t=0, time_s=0., input_sha256=digests, prediction_sha256=archive.array_sha(chunk))
    archive.verify_inputs(path, [request])
    for change in (dict(time_s=.05), dict(prediction_sha256="a"*64),
                   dict(input_sha256=dict(digests, state="b"*64)),
                   dict(input_sha256=dict(digests, length="c"*64))):
        with pytest.raises(ValueError):
            archive.verify_inputs(path, [dict(request, **change)])


def test_decode_checks_digest_frame_count_and_decode_errors(tmp_path, monkeypatch):
    path = tmp_path / "media/recog07/D_s0/9000/video.mp4"
    path.parent.mkdir(parents=True)
    path.write_bytes(b"fixture")
    rows = {("D", "0", "9000"): dict(book="T_001", steps="552", video_sha256=archive.file_hash(path))}
    stream = dict(codec_name="h264", width=1280, height=720, avg_frame_rate="20/1", nb_read_frames="553")
    error = b""

    def probe(args, *, check, capture_output):
        assert args[0] == "ffprobe" and args[-1] == str(path) and "-count_frames" in args
        assert check and capture_output and args[args.index("-threads") + 1] == "1"
        return CompletedProcess(args, 0, json.dumps(dict(streams=[stream])), error)

    monkeypatch.setattr(archive.subprocess, "run", probe)
    video, = archive.decode_videos(tmp_path, rows)
    assert video["book"] == "T_001" and video["nb_read_frames"] == "553"
    stream["nb_read_frames"] = "552"
    with pytest.raises(ValueError, match="nb_read_frames"):
        list(archive.decode_videos(tmp_path, rows))
    error = b"decode issue"
    with pytest.raises(ValueError, match="decode error"):
        list(archive.decode_videos(tmp_path, rows))
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="SHA-256"):
        list(archive.decode_videos(tmp_path, rows))
