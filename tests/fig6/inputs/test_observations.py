"""Small in-memory fixtures for the Fig. 6 read-only loader. No policy or simulation."""
from __future__ import annotations

from hashlib import sha256
from io import BytesIO
from pathlib import Path
import shutil
import subprocess
import tarfile
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from scripts.adaptive_plan import sha
from scripts.fig6.inputs.__main__ import seal, sealed
from scripts.fig6.inputs.pixels import (Observations, cached_frames, checked_cache, decode, image,
                                       portable_results, read_archive, reply_hashes, wire_hashes)
from scripts.fig6.inputs.records import RAW, SHAPES, TIMES, VIEWS, frame_clocks, unique, verify_clocks
from scripts.fig6.inputs.regions import comparison, grid
from scripts.paper_nf.E.evidence import fingerprint


@pytest.fixture(autouse=True)
def baseline_imports(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3] / "scripts"))


def clocks(t=52, mode="NF"):
    hist = list(range(t-31, t, 2))
    track = dict(archive_key="fixture", source_mode=mode, train_seed="1", scene="1", noise_id="0")
    common = dict(mask="1", length="31", executed="4", current_agent="0", current_wrist="0",
                  position="history_only", visible_past="25|27|29")
    request = dict(track, request_t=str(t), reference_t="27", early_indices="|".join(map(str, hist[:8])),
                   late_indices="|".join(map(str, hist[8:])), **common)
    track["queue"] = "fixed"
    audit = dict(key="fixture", queue="fixed", scene="1", mode=mode, seed="1", t=str(t),
                 history_source_indices="|".join(map(str, hist)), uses_touch=str(int(mode == "NF")), **common)
    record = dict(t=t, time_s=t*.05, mode=mode, seed=1, train_seed=1, scene=1, scene_seed=1,
                  length=31, executed=4, uses_touch=mode == "NF", rgb_indices=[*hist, t],
                  current_indices=[t]*4, history_source_indices=hist, touch_indices=list(range(t-31, t+1)))
    return track, request, audit, record


@pytest.mark.parametrize("t", TIMES)
@pytest.mark.parametrize("mode", ["NF", "V"])
def test_request_identity_and_causality(t, mode):
    track, request, audit, record = clocks(t, mode)
    verify_clocks(track, request, audit, record)
    for patch in (dict(seed=0), dict(uses_touch=not record["uses_touch"]), dict(train_seed=2),
                  dict(scene=2), dict(rgb_indices=[27]*17), dict(touch_indices=list(range(t-30, t+2))),
                  dict(length=30), dict(time_s=t/100), dict(current_indices=[t-1]*4)):
        with pytest.raises(ValueError):
            verify_clocks(track, request, audit, record | patch)
    with pytest.raises(ValueError, match="mask"):
        verify_clocks(track, request | {"mask": "0"}, audit, record)
    with pytest.raises(ValueError, match="visibility"):
        verify_clocks(track, request | {"visible_past": "25|29"}, audit | {"visible_past": "25|29"}, record)


def test_four_authenticated_streams():
    trace = dict(steps=4, first_counter=1, scene=7)
    frames = [dict(scene_seed=7, t=i, time_s=i*.05, sim_step=i+1,
                   request_t=0 if i < 4 else None, sha256=dict.fromkeys(VIEWS, "a"*64)) for i in range(5)]
    frame_clocks(frames, trace)
    with pytest.raises(ValueError, match="length"):
        frame_clocks(frames[:-1], trace)
    del frames[2]["sha256"]["gsmini_left"]
    with pytest.raises(ValueError, match="four-stream"):
        frame_clocks(frames, trace)
    with pytest.raises(ValueError, match="duplicate"):
        unique([frames[0], frames[0]], lambda x: x["t"])


def arrays(mode="NF", t=52):
    r = clocks(t, mode)[3]
    data = dict(state=np.arange(9, dtype=np.float32), length=np.asarray(31, np.int64),
                rgb=np.stack([np.full((2, 256, 256, 3), i, np.uint8) for i in r["rgb_indices"]]),
                touch=np.stack([np.full((2, 28, 16), i, np.uint8) for i in r["touch_indices"]]))
    outputs = dict(noise=np.ones((16, 8), np.float32), target=np.full((16, 8), 2, np.float32),
                   gates=np.full((20, 16, 3), .5, np.float32))
    outputs["gates"][..., :1 if mode == "NF" else 2] = -1
    r.update(input_sha256={k: fingerprint(v) for k, v in data.items()}, noise_sha256=fingerprint(outputs["noise"]),
             prediction_sha256=fingerprint(outputs["target"]), gates_sha256=fingerprint(outputs["gates"]))
    ep = SimpleNamespace(records={t: r}, z={"joints": np.stack([data["state"]]*(t+1))},
                         plans={k: np.stack([v]*(t//4+1)) for k, v in outputs.items()})
    return ep, data


def observations(mode="NF"):
    ep, data = arrays(mode)
    obs = Observations(ep)
    for k in ("rgb", "touch"):
        for i, x in zip(ep.records[52][k+"_indices"], data[k], strict=True):
            obs.put(k, i, x, "fixture")
    return obs


@pytest.mark.parametrize("mode", ["V", "NF"])
def test_same_recording_and_missing_modality(mode):
    obs = observations(mode)
    values, own, both, gaps = obs.assemble(52)
    assert own and both and gaps == {"rgb": [], "touch": []}
    assert "touch" in decode(values, "NF") and "touch" not in decode(values, "V")
    del obs.frames["touch"][51]
    partial, own, both, gaps = obs.assemble(52)
    assert "touch" not in partial and own is (mode == "V") and not both and gaps["touch"] == [51]
    with pytest.raises(ValueError, match="missing tactile"):
        decode(partial, "NF")
    del obs.frames["rgb"][52]
    partial, own, both, gaps = obs.assemble(52)
    assert "rgb" not in partial and not own and not both and gaps["rgb"] == [52]


@pytest.mark.parametrize("field", ["touch", "rgb", "noise", "target", "gates"])
def test_original_bytes_required(field):
    obs = observations()
    block = obs.frames[field][27] if field in obs.frames else obs.episode.plans[field][52//4]
    block.flat[0] += 1
    with pytest.raises(ValueError, match=field):
        obs.assemble(52)


def test_no_conflicting_or_reordered_frames():
    obs = observations()
    with pytest.raises(ValueError, match="conflicting"):
        obs.put("touch", 30, obs.frames["touch"][29], "fixture")
    with pytest.raises(ValueError, match="outside"):
        obs.put("touch", 57, obs.frames["touch"][29], "fixture")
    obs.episode.records[52]["rgb_indices"][-1] = 53
    with pytest.raises(ValueError, match="noncausal"):
        obs.assemble(52)


def test_overlap_only_returns_source_rows_in_window(tmp_path):
    ep, data = arrays(t=76)
    r = ep.records[76]
    row = dict(t=76, history=r["history_source_indices"], touch=r["touch_indices"],
               inputs=wire_hashes(r), outputs=reply_hashes(r), executed=4)
    path = tmp_path / "t076.npz"
    np.savez_compressed(path, **data)
    meta = dict(requests=[row], files={path.name: sha(path)})
    overlap = cached_frames(tmp_path, meta, ep, 76)
    assert set(overlap) == {"rgb", "touch"}
    assert list(overlap["rgb"]) == list(range(45, 56, 2))
    assert list(overlap["touch"]) == list(range(45, 57))
    assert np.all(overlap["touch"][56] == 56)
    data["touch"][1] += 1
    np.savez_compressed(path, **data)
    meta["files"][path.name] = sha(path)
    with pytest.raises(ValueError, match="touch"):
        cached_frames(tmp_path, meta, ep, 76)


def test_other_episode_even_with_matching_scene_is_rejected(tmp_path):
    fields = ("key", "mode", "task", "seed", "scene", "revision", "run", "receipt_sha256",
              "checkpoint_sha256", "archive_sha256", "deploy_sha256", "train_receipt_sha256",
              "cache_sha256", "config_hash", "steps", "trajectory_sha256")
    ep = SimpleNamespace(meta=dict.fromkeys(fields, "same"))
    seal(tmp_path, dict(ep.meta, kind="natural_packets", key="unrelated"))
    with pytest.raises(ValueError, match="inconsistent key"):
        checked_cache(tmp_path, ep)


def test_pixel_order_and_portable_paths(tmp_path):
    rgb = np.arange(90, dtype=np.uint8).reshape(5, 6, 3)
    image(tmp_path / "color.png", rgb)
    image(tmp_path / "gray.png", rgb[..., 1])
    assert np.array_equal(cv2.imread(str(tmp_path / "color.png"))[..., ::-1], rgb)
    assert np.array_equal(cv2.imread(str(tmp_path / "gray.png"), cv2.IMREAD_UNCHANGED), rgb[..., 1])
    assert portable_results({"p": [str(tmp_path / "file"), "relative/value"]}) == {"p": ["file", "relative/value"]}


def test_resume_checks_every_file_and_refuses_aliases(tmp_path):
    record = tmp_path / "file"
    record.write_bytes(b"first")
    seal(tmp_path, {"key": "fixture"})
    assert sealed(tmp_path)["key"] == "fixture"
    record.write_bytes(b"second")
    with pytest.raises(ValueError, match="changed"):
        sealed(tmp_path)
    record.write_bytes(b"first")
    (tmp_path / "alias").symlink_to(record)
    with pytest.raises(ValueError, match="file type"):
        sealed(tmp_path)


def test_reference_assignment_and_exclusions():
    assert grid([64, 191.999]) == [2, 1] and grid([63.999, 192]) == [3, 0]
    assert grid(None) is None and grid([-1, 0]) is None and grid([0, 256]) is None

    def visible(x):
        return dict(visible=True, projected_xy=[x, 110], grid_rc=grid([x, 110]), policy_vote=1)

    agent = {f"t{t:03d}": dict(target=visible(32), distractor=visible(96)) for t in range(17, 40, 2)}
    assert all(x["valid_for_comparison"] for x in comparison(agent).values())
    for patch in (dict(grid_rc=[1, 2]), dict(projected_xy=[160, 110]), dict(policy_vote=None)):
        agent["t017"]["target"] = visible(32) | patch
        windows = comparison(agent)
        assert windows["t048"]["reason"] == "unstable_or_incomplete_window"
        assert windows["t052"]["valid_for_comparison"] and windows["t056"]["valid_for_comparison"]
    agent["t027"]["target"] = visible(96)
    assert comparison(agent)["t052"]["reason"] == "same_cell"
    agent["t027"]["target"]["visible"] = None
    assert comparison(agent)["t052"]["reason"] == "reference_unresolved"


@pytest.mark.skipif(shutil.which("zstd") is None, reason="zstd is required for the source archive pass")
def test_archive_hash_member_set_and_per_frame_authentication(tmp_path):
    payload = BytesIO()
    members, frames, size = {}, {}, 0
    with tarfile.open(fileobj=payload, mode="w") as tar:
        for byte, (name, view) in enumerate(RAW.items(), 1):
            data = bytes([byte])*int(np.prod(SHAPES[view]))
            info = tarfile.TarInfo(name)
            info.size = len(data)
            size += len(data)
            tar.addfile(info, BytesIO(data))
            members[name] = frames[view] = sha256(data).hexdigest()
    path = tmp_path / "single.tar.zst"
    path.write_bytes(subprocess.check_output(["zstd", "-q", "-c", "-T1"], input=payload.getvalue()))
    ep = SimpleNamespace(members=members, frames=[{"t": 0, "sha256": frames}],
                         meta=dict(archive_sha256=sha(path), archive_bytes=path.stat().st_size, source_bytes=size))
    recovered = read_archive(path, ep)
    assert set(recovered) == set(VIEWS)
    for byte, name in enumerate(VIEWS, 1):
        assert recovered[name][0].shape == SHAPES[name] and np.all(recovered[name][0] == byte)
    assert list(tmp_path.iterdir()) == [path]
    ep.members["missing"] = "a"*64
    with pytest.raises(ValueError, match="member set"):
        read_archive(path, ep)
    del ep.members["missing"]
    frames["wristview"] = "b"*64
    with pytest.raises(ValueError, match="frame receipt"):
        read_archive(path, ep)
    ep.meta["archive_sha256"] = "c"*64
    with pytest.raises(ValueError, match="identity"):
        read_archive(path, ep)
