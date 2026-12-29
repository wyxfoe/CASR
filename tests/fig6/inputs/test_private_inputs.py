"""Opt-in cross-check from exported files only, using an independent PNG decoder."""
from __future__ import annotations

import csv
from hashlib import sha256
import json
import os
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image

ROOT = os.environ.get("CASR_FIG6_INPUTS")
pytestmark = pytest.mark.skipif(not ROOT, reason="set CASR_FIG6_INPUTS to the private source root")
VIEWS = {"agent": "agentview", "wrist": "wristview", "left": "gsmini_left", "right": "gsmini_right"}


def load(path):
    return json.loads(path.read_text(encoding="utf8"))


def digest(x):
    return sha256(np.ascontiguousarray(x)).hexdigest()


def file_hash(path):
    h = sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


def png(path):
    with Image.open(path) as im:
        assert im.format == "PNG" and im.mode in ("RGB", "L")
        return np.asarray(im)


def check_manifest(folder):
    assert (folder / "READY").read_text().strip() == file_hash(folder / "manifest.json")
    data = load(folder / "manifest.json")
    assert not any(p.is_symlink() for p in folder.rglob("*"))
    actual = {p.relative_to(folder).as_posix(): file_hash(p) for p in folder.rglob("*")
              if p.is_file() and p.name not in ("manifest.json", "READY")}
    assert data["files"] == actual
    return data


def check_frames(raw, model, clocks):
    counts = [0, 0]
    if (raw / "native_window.npz").exists():
        with np.load(raw / "native_window.npz", allow_pickle=False) as z:
            for view, key in VIEWS.items():
                if key not in z:
                    continue
                for t, pixels in zip(z[key + "_t"].tolist(), z[key], strict=True):
                    assert 17 <= t <= 56 and clocks[t]["t"] == t
                    assert digest(pixels) == clocks[t]["sha256"][key]
                    rel = f"frames/{view}/t{t:03d}.png"
                    assert np.array_equal(pixels, png(raw / rel))
                    if view in ("left", "right"):
                        pixels = cv2.cvtColor(pixels, cv2.COLOR_RGB2GRAY)
                        size = (16, 28)
                    else:
                        size = (256, 256)
                    expected = cv2.resize(pixels, size, interpolation=cv2.INTER_AREA)
                    assert np.array_equal(expected, png(model / rel))
                    counts[0] += 1
    assert counts[0] == len(list(raw.glob("frames/*/*.png")))
    frames = {}
    for path in model.glob("frames/*/*.png"):
        view, t = path.parent.name, int(path.stem[1:])
        assert view in VIEWS and 17 <= t <= 56
        frames[view, t] = png(path)
        counts[1] += 1
    return frames, counts


def check_packets(raw, model, frames, source):
    requests = {r["t"]: r for r in load(raw / "requests.json")}
    with np.load(raw / "plans.npz", allow_pickle=False) as z:
        plans = dict(z)
    with np.load(raw / "trajectory.npz", allow_pickle=False) as z:
        state = z["joints"]
    own, both = [], []
    for t in (48, 52, 56):
        info = load(model / f"t{t:03d}.json")
        original = requests[t]
        assert original["mode"] == info["source_mode"] == source["mode"]
        assert original["seed"] == info["train_seed"] == source["seed"]
        assert original["input_sha256"] == info["input_sha256"]
        assert info["noise_id"] == 0 and info["mask"] == 1 and info["executed"] == 4
        assert ("touch" in info["wire_input_sha256"]) == (info["source_mode"] == "NF")
        path = model / f"t{t:03d}.npz"
        assert file_hash(path) == info["packet_sha256"]
        with np.load(path, allow_pickle=False) as z:
            values = dict(z)
        assert np.array_equal(values["state"], state[t]) and values["length"].item() == 31
        for key in ("state", "length"):
            assert digest(values[key]) == original["input_sha256"][key] == info["common_sha256"][key]
        for key, views, ticks in (("rgb", ("agent", "wrist"), [*range(t-31, t, 2), t]),
                                  ("touch", ("left", "right"), list(range(t-31, t+1)))):
            assert ticks == info[key+"_indices"] == original[key+"_indices"]
            absent = [i for i in ticks if any((v, i) not in frames for v in views)]
            assert absent == info["missing_indices"][key]
            assert (key in values) == (not absent)
            if not absent:
                expected = np.asarray([[frames[v, i] for v in views] for i in ticks])
                assert np.array_equal(values[key], expected)
                assert digest(expected) == original["input_sha256"][key]
        if "rgb" in values:
            assert digest(values["rgb"]) == info["common_sha256"]["rgb"]
        if "touch" in values:
            assert digest(values["touch"]) == info["touch_sha256"]
        if "rgb" in values and (info["source_mode"] == "V" or "touch" in values):
            own.append(t)
        if "rgb" in values and "touch" in values:
            both.append(t)
        assert info["self_ready"] == (t in own) and info["cross_ready"] == (t in both)
        (index,) = np.flatnonzero(plans["t"] == t)
        for field, name in (("noise", "noise"), ("target", "prediction"), ("gates", "gates")):
            assert np.array_equal(plans[field][index], values[field])
            assert digest(values[field]) == info[name+"_sha256"] == original[name+"_sha256"]
        assert digest(values["noise"]) == info["common_sha256"]["noise"]
        split = 2 if source["mode"] == "V" else 1
        gates = values["gates"]
        assert gates.shape == (20, 16, 3) and np.all(gates[..., :split] == -1)
        assert np.all((0 <= gates[..., split:]) & (gates[..., split:] <= 1))
    assert own == source["self_ready"] and both == source["cross_ready"]
    return [len(own), len(both)]


def check_labels(model):
    labels = load(model / "roi.json")
    with np.load(model / "geometry.npz", allow_pickle=False) as z:
        native, policy = z["centers_native_xy"], z["centers_model_xy"]
        assert z["t"].tolist() == list(range(17, 57))
        np.testing.assert_allclose(native*256/448, policy, rtol=0, atol=1e-9)
    counted = set()
    for j, camera in enumerate(("agent", "wrist")):
        for time, frame in labels[camera].items():
            i = int(time[1:])-17
            for item in frame.values():
                np.testing.assert_allclose(item["projected_xy"], policy[i, j, item["slot"]], rtol=0, atol=1e-9)
                if not item["visible"]:
                    assert item["mask"] is None and item["grid_rc"] is None
                    continue
                pixels = png(model / item["mask"])
                counted.add(item["mask"])
                yy, xx = np.nonzero(pixels)
                xy = [xx.mean()+.5, yy.mean()+.5]
                assert pixels.shape == (256, 256) and len(xx) == item["area_px"]
                assert xy == item["center_xy"] and [int(v//64) for v in xy[::-1]] == item["grid_rc"]
                assert [xx.min(), yy.min(), np.ptp(xx)+1, np.ptp(yy)+1] == item["bbox_xywh"]
    assert len(counted) == len(list(model.glob("masks/*/*.png")))
    if labels["valid_for_comparison"]:
        ref = labels["agent"]["t027"]
        assert ref["target"]["grid_rc"] != ref["distractor"]["grid_rc"]
        assert all(win["valid_for_comparison"] for win in labels["windows"].values())


def test_private_export():
    root = Path(ROOT)
    summary = root / "06_data/inputs"
    manifest = check_manifest(summary)
    with (summary / "episodes.csv").open(encoding="utf8") as f:
        keys = [row["archive_key"] for row in csv.DictReader(f)]
    assert len(set(keys)) == len(keys) == manifest["count"] == 13
    assert set(keys) == set(manifest["annotation_sha256"])
    png_counts, packet_counts, archives = np.zeros(2, int), np.zeros(2, int), 0
    for key in keys:
        raw, model = root / "01_originals" / key, root / "02_inputs" / key
        original, source = check_manifest(raw), check_manifest(model)
        assert original["key"] == source["key"] == key
        assert file_hash(raw / "manifest.json") == source["original_manifest_sha256"]
        assert file_hash(model / "roi.json") == manifest["annotation_sha256"][key]
        assert file_hash(raw / "completed.json") == source["receipt_sha256"]
        for name, h in load(raw / "completed.json")["sha256"].items():
            if not name.startswith("raw/") and name != "results.json":
                assert original["files"][name] == h
        if original["full_native_archive"]:
            assert original["files"]["original.tar.zst"] == original["archive_sha256"]
            archives += 1
        frames, counts = check_frames(raw, model, load(raw / "frames.json"))
        png_counts += counts
        packet_counts += check_packets(raw, model, frames, source)
        check_labels(model)
    assert png_counts.tolist() == [manifest["native_png"], manifest["model_png"]]
    assert packet_counts.tolist() == [manifest["self_inputs"], manifest["paired_inputs"]]
    assert archives == manifest["full_archives"]
