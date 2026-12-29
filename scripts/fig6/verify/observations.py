"""Validate the source package against raw pixels, clocks, geometry and packet hashes."""
from __future__ import annotations

from collections import Counter

import cv2
import numpy as np
from PIL import Image

from .common import (DEPLOY, TIMES, arrays, check, digest, fingerprint, load, safe_child)
from .readouts import tensor

# Always disable OpenCL. Restrict OpenCV in addition to BLAS at the CLI.
cv2.ocl.setUseOpenCL(False)
cv2.setNumThreads(1)
STREAMS = {"agent": "agentview", "wrist": "wristview", "left": "gsmini_left", "right": "gsmini_right"}
ROLES = ("target", "distractor")
WINDOW = range(17, 57)


def sealed(folder, name="manifest.json"):
    path = folder / name
    check(digest(path) == (folder / "READY").read_text().strip(), "manifest seal")
    meta = load(path)
    files = {p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file()}
    check(files == {*meta["files"], name, "READY"}, "unexpected or missing package member")
    for rel, expected in meta["files"].items():
        check(digest(safe_child(folder, rel)) == expected, "file checksum " + rel)
    return meta


def calibration(root, weights):
    folder = root / "02_inputs/calibration"
    m = sealed(folder, "metadata.json")
    data = arrays(folder / "normalization.npz")
    check({w["sensor_sha256"] for w in weights.values()} == {m["sensor_sha256"]}
          and m["all_six_tensor_hashes_matched"] and set(m["norm_sha256"]) == {"cm", "cs", "ym", "ys"},
          "calibration references")
    for k, expected in m["norm_sha256"].items():
        check(fingerprint(tensor(data[k], (9 if k.startswith("c") else 8,))) == expected,
              "calibration byte mismatch")
    check(fingerprint(tensor(data["rest"], (2, 28, 16))) == m["calibration"]["rest_sha256"]
          and float(data["scale"]) == m["calibration"]["scale"]
          and np.array_equal(data["vision_mean"], [.485, .456, .406])
          and np.array_equal(data["vision_std"], [.229, .224, .225]), "sensor templates")


def pixels(file, rgb):
    with Image.open(file) as im:
        check(im.format == "PNG" and im.mode == ("RGB" if rgb else "L"), "non-native PNG layout")
        return np.asarray(im)


def frame_checks(orig, inp, k, index):
    series = {r["t"]: r for r in load(orig / "frames.json")}
    window = orig / "native_window.npz"
    native = arrays(window) if window.exists() else {}
    stats = Counter(model_png=0, native_png=0)
    decoded = {}
    for view, bank in STREAMS.items():
        camera = view in ("agent", "wrist")
        times = native.get(bank + "_t", np.array([], np.int64))
        check(set(times) <= set(WINDOW) and len(set(times)) == len(times), "native frame index")
        for t in WINDOW:
            rel = f"frames/{view}/t{t:03}.png"
            row, frame = index[k, str(t), view], series[t]
            check(float(row["time_s"]) == t / 20 and frame["time_s"] == t * .05
                  and row["native_pixel_sha256"] == frame["sha256"][bank], "frame receipt")
            model = inp / rel
            src = orig / rel
            check((digest(model) if model.exists() else "") == row["model_png_sha256"]
                  and (digest(src) if src.exists() else "") == row["native_png_sha256"]
                  and src.exists() == (t in times), "unedited views or missing frame")
            if model.exists():
                decoded[view, t] = tensor(pixels(model, camera), (256, 256, 3) if camera else (28, 16), np.uint8)
                stats["model_png"] += 1
            if t in times:
                i, = np.flatnonzero(times == t)
                array = tensor(native[bank][i], (448, 448, 3) if camera else (240, 320, 3), np.uint8)
                check(fingerprint(array) == row["native_pixel_sha256"]
                      and np.array_equal(pixels(src, True), array), "original PNG differs from recorded frame")
                small = cv2.resize(array if camera else cv2.cvtColor(array, cv2.COLOR_RGB2GRAY),
                                   (256, 256) if camera else (16, 28), interpolation=cv2.INTER_AREA)
                check(np.array_equal(small, decoded[view, t]), "pixel mapping or finger/camera order changed")
                stats["native_png"] += 1
    return decoded, stats


def cell(xy):
    x, y = xy
    check(0 <= x < 256 and 0 <= y < 256, "object outside display")
    return int(y // 64) * 4 + int(x // 64)


def regions(folder, track, trajectory):
    roi, geo = load(folder / "roi.json"), arrays(folder / "geometry.npz")
    slots = geo["slots_by_object"]
    check(roi["archive_key"] == track["archive_key"] and roi["reference_t"] == 27 and
          int(slots[1]) == int(track["target_slot"]) and sorted(slots) == [0, 1, 2] and
          np.array_equal(geo["t"], list(WINDOW)), "target slot identity")
    count = 0
    for i, t in enumerate(WINDOW):
        check(np.array_equal(geo["joints"][i], trajectory["joints"][t]), "joint timestamp")
        for c, cam in enumerate(("agent", "wrist")):
            basis = geo["camera_to_world"][i, c]
            delta = geo["centers_world_m"][i] - geo["origin_m"][i, c]
            rays = np.linalg.solve(basis, delta.T)
            native = 224 + geo["focal_px"][c] * np.column_stack((-rays[0], rays[1])) / rays[2, :, None]
            check(np.max(abs(native - geo["centers_native_xy"][i, c])) < 1e-8 and
                  np.max(abs(native / 1.75 - geo["centers_model_xy"][i, c])) < 1e-8, "camera convention")
            for role, slot, cap in zip(ROLES, slots[1:], ("cap_horizontal", "cap_crosshatch"), strict=True):
                item = roi[cam][f"t{t:03}"][role]
                check(item["slot"] == slot and item["cap"] == cap and
                      np.max(abs(native[slot] / 1.75 - item["projected_xy"])) < 1e-8, "annotation identity")
                if not item["visible"]:
                    check(item["mask"] is None and item["center_xy"] is None, "unseen object labeled")
                    continue
                mask = pixels(safe_child(folder, item["mask"]), False)
                y, x = np.nonzero(mask)
                check(mask.shape == (256, 256) and len(y) == item["area_px"] > 0 and
                      np.max(abs(np.array([x.mean(), y.mean()]) + .5 - item["center_xy"])) < 1e-9 and
                      list(divmod(cell(item["center_xy"]), 4)) == item["grid_rc"], "ROI centroid or grid")
                count += 1
    check(roi["agent"]["t027"]["target"]["visible"] is True and
          roi["wrist"]["t027"]["target"]["visible"] is False, "frame 27 visibility")
    obj = roi["agent"]
    locations = {}
    for t in TIMES:
        win = roi["windows"][f"t{t:03}"]
        locations[t] = {}
        for role in ROLES:
            ref = obj["t027"][role]
            group = [obj[f"t{i:03}"][role] for i in range(t - 31, t - 15, 2)]
            if not ref["visible"]:
                continue
            anchor = cell(ref["center_xy"])
            stable = all(cell(o["projected_xy"]) == anchor and
                         (not o["visible"] or cell(o["center_xy"]) == anchor) for o in group)
            check(stable == win[role]["stable"], "inconsistent ROI stability")
            if stable and all(o["policy_vote"] is not None for o in group):
                locations[t][role] = anchor
        if len(set(locations[t].values())) < 2:
            locations[t] = None
        check(win["valid_for_comparison"] == bool(locations[t]), "coarse object denominator")
    return locations, count, roi["reason"]


def packet_check(inp, tr, t, source, weight, clock, decoded, trajectory, plans):
    m = load(inp / f"t{t:03}.json")
    file = inp / f"t{t:03}.npz"
    data = arrays(file)
    mode = tr["source_mode"]
    check(m["packet_sha256"] == digest(file) and m["revision"] == DEPLOY and m["request_t"] == t
          and m["checkpoint_sha256"] == weight["checkpoint_sha256"] and m["config_hash"] == clock["config_hash"]
          and m["noise_id"] == 0 and m["length"] == 31 and m["mask"] == 1 and m["executed"] == 4 and
          all(str(m[k]) == tr[k] == source[k] for k in ("archive_key", "scene", "train_seed", "source_mode")),
          "crossed trajectory, seed, model or noise")
    recorded = {f: source[f + "_sha256"] for f in ("rgb", "state", "length", "touch")}
    wire = {k: v for k, v in recorded.items() if k != "touch" or mode == "NF"}
    check(m["input_sha256"] == recorded and m["wire_input_sha256"] == wire, "wire inputs")
    check({"state", "length", "gates", "target", "noise"} <= set(data)
          <= {"state", "length", "gates", "target", "noise", "rgb", "touch"}, "packet fields")
    check(np.array_equal(tensor(data["state"], (9,)), trajectory["joints"][t]) and
          tensor(data["length"], (), np.int64) == 31, "proprioception or history length")
    i, = np.flatnonzero(plans["t"] == t)
    for name, value in data.items():
        field = ("prediction" if name == "target" else name) + "_sha256"
        check(fingerprint(value) == source[field], "packet byte mismatch " + field)
        if name in ("gates", "target", "noise"):
            check(np.array_equal(value, plans[name][i]), "original rollout receipt")
    check(m["common_sha256"] == {k: fingerprint(data[k]) for k in ("state", "length", "noise", "rgb") if k in data},
          "common input digest")
    for bank, views, ticks in (("rgb", ("agent", "wrist"), list(range(t - 31, t, 2)) + [t]),
                               ("touch", ("left", "right"), list(range(t - 31, t + 1)))):
        missing = [s for s in ticks if any((v, s) not in decoded for v in views)]
        check(m[bank + "_indices"] == ticks and missing == m["missing_indices"][bank]
              and (bank in data) == (not missing), "missing values or clock")
        if not missing:
            a = np.array([[decoded[v, s] for v in views] for s in ticks])
            check(a.dtype == data[bank].dtype and np.array_equal(data[bank], a), "frame-to-input mismatch")
    check(m["self_ready"] == (set(wire) <= data.keys()) and
          m["cross_ready"] == (set(recorded) <= data.keys()), "packet readiness")
    return data, m


def track_check(root, track, source, clock, weight, index):
    k = track["archive_key"]
    orig, inp = root / "01_originals" / k, root / "02_inputs" / k
    archive, inputs = sealed(orig), sealed(inp)
    for meta in (archive, inputs):
        check(meta["train_config_hash"] == clock["train_config_hash"] == weight["config_hash"] and
              meta["config_hash"] == clock["config_hash"] and meta["archive_sha256"] == clock["archive_sha256"] and
              meta["archive_bytes"] == int(clock["archive_bytes"]), "archive index")
    if "original.tar.zst" in archive["files"]:
        check(archive["files"]["original.tar.zst"] == clock["archive_sha256"] and
              (orig / "original.tar.zst").stat().st_size == int(clock["archive_bytes"]), "archive bytes")
    for name in ("score.json", "plans.npz", "frames.json", "requests.json"):
        check(archive["files"][name] == clock[name.split(".")[0] + "_sha256"], "original file " + name)
    check(archive["files"]["completed.json"] == track["receipt_sha256"]
          and archive["files"]["trajectory.npz"] == track["trajectory_sha256"], "trajectory seal")
    state, plans = arrays(orig / "trajectory.npz"), arrays(orig / "plans.npz")
    decoded, stats = frame_checks(orig, inp, k, index)
    places, masks, reason = regions(inp, track, state)
    packets = {t: packet_check(inp, track, t, source[k, str(t)], weight, clock, decoded, state, plans)
               for t in TIMES}
    stats.update(native_archive=int("original.tar.zst" in archive["files"]), roi_masks=masks,
                 input_self=sum(m["self_ready"] for _, m in packets.values()),
                 input_both=sum(m["cross_ready"] for _, m in packets.values()))
    return packets, places, reason, stats
