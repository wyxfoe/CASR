"""Read-only CPU verification, scoring and synchronized video for U1.

--episode DIR [--video NEW.mp4] validates a completed rollout, including every
lossless image and every worker input. --root TASK_DIR --out NEW_DIR runs the
same validation over the fixed 60 keys and reports missing episodes separately.
"""
from __future__ import annotations

import argparse
from collections import deque
from contextlib import nullcontext
import csv
from fractions import Fraction
from itertools import product
import json
from pathlib import Path
import subprocess
from zipfile import ZipFile

import numpy as np

from adaptive_lab_archive import (CHANNELS, GOALS, HZ, LABELS, LIMIT, MODES, PACKED,
                                  fingerprint, identity, indices, inputs, key, publish)
from audit_univtac_vt import decode, distance_text, load
from casr_movie import AMBER, AQUA, GREEN, Movie, lines, tile, verify
from report_univtac import assess
from s3_eval_metrics import first_pad
from tacmind_rollout import checksum, read, require
from uni_eval_metrics import check_controller, geometry, motion
from univtac_data import EXEC, H, SEEDS, TASK as NATIVE_TASK


def score(z, choice):
    """Use the frozen pose, prefix and post-step tracking definitions from S3."""
    n = len(z["target"])
    goal = GOALS[choice]
    other = "orange" if goal == "green" else "green"
    ok, stage, dist = assess(z["item"], z[goal][0], z[other][0])
    np.testing.assert_array_equal(ok, z["success"])
    require(not ok[:-1].any(), "an earlier official success was ignored")
    g, m = geometry(z, goal), motion(z)
    pad, hit = first_pad(g, goal)
    e, jump, rewrite = (m[k] for k in ("post_mae_mrad", "jump_mrad", "rewrite_mrad"))
    alarms = np.flatnonzero(m["alarm"])
    early = strict = second_mae = None
    if n >= 2*EXEC:
        second_mae = float(e[8:16].mean())
        early = bool(rewrite[8] <= 20 and jump[8] <= 25 and second_mae <= 1)
        strict = bool(early and not len(alarms) and e.mean() <= 1.1)
    finger = z["q"][1:, 7:].astype(float) - z["target"][:, 7:8]
    return dict(stage=stage["stage"], first_pad=pad, first_pad_state=hit, first_correct=pad == goal,
                wrong_then_success=bool(pad == other and ok[-1]),
                final_goal_mm=stage["final_goal_mm"], min_goal_mm=stage["min_goal_mm"],
                strict_second=early, strict_all=strict, joint=None if strict is None else bool(ok[-1] and strict),
                rewrite8_mrad=float(rewrite[8]) if n > EXEC else None,
                jump8_mrad=float(jump[8]) if n > EXEC else None, block2_mae_mrad=second_mae,
                all_mae_mrad=float(e.mean()), finger_mae_mm=float(np.mean(np.abs(finger))*1000),
                max_rewrite_mrad=float(np.nanmax(rewrite)) if n > EXEC else None,
                max_jump_mrad=float(np.nanmax(jump)) if n > 1 else None,
                peak_step_mae_mrad=float(e.max()), first_alarm_t=int(alarms[0]) if len(alarms) else None), dist


def receipts(folder):
    done = read(folder / "completed.json")
    peer = identity(done, read(folder / "worker.json"))
    claim, official, result, ctrl = (read(folder / name) for name in
                                    ("claimed.json", "official.json", "result.json", "controller.json"))
    require(key(claim) == key(done) and all(done[k] == official[k] == v for k, v in peer.items()),
            "receipt identity mismatch")
    n, scene, choice, success = (done[k] for k in ("steps", "scene", "choice", "success"))
    require(type(n) is int and 0 < n <= LIMIT and type(success) is bool and
            done["reason"] == ("success" if success else "step_limit") and (success or n == LIMIT),
            "unrecognized native termination")
    require(all(done[k] == official[k] for k in ("success", "reason", "steps", "physical", "wall_ns")),
            "terminal receipt mismatch")
    expected = dict(task=NATIVE_TASK, policy=peer["mode"], train_seed=peer["seed"], scene=scene,
                    checkpoint=peer["checkpoint_sha256"], choice=LABELS[scene], goal=GOALS[choice],
                    clock_hz=HZ, physical_hz=2*HZ, force=False, max_steps=LIMIT, prefix_start=0,
                    contact_initialization="official pre_move", replans=(n+EXEC-1)//EXEC)
    require(all(result[k] == v for k, v in expected.items()) and all(
        done[k] == result[k] for k in ("success", "reason", "steps", "replans", "choice", "goal")),
        "native identity mismatch")
    base = {"claimed.json", "worker.json", "reset.json", "official.json", "trajectory.npz", "rgb.zip"}
    names = base | {"controller.npz", "controller.json", "result.json", "native/metadata.json"}
    names.update(str(p.relative_to(folder)) for p in (folder / "native/video").glob("*.mp4"))
    require(set(done["hashes"]) == names and set(result["files"]) == base, "bad file manifest")
    for name in sorted(names):
        path = folder / name
        require(not path.is_symlink() and path.resolve().is_relative_to(folder.resolve()) and
                checksum(path) == done["hashes"][name], "file hash mismatch " + name)
        if name in base:
            require(result["files"][name] == done["hashes"][name], "native file mismatch")
    require(ctrl["file"] == done["hashes"]["controller.npz"] and ctrl["result"] == done["hashes"]["result.json"]
            and ctrl["arm_rad"] == ctrl["finger_m"] == 0, "controller receipt mismatch")
    metadata = read(folder / "native/metadata.json")
    native = metadata[str(scene)]
    require(len(metadata) == 1 and native["result"] == ("success" if success else "failed") and
            native["cost_physics_step"] == done["physical"], "native metadata mismatch")
    return done, native


def check_trace(folder, z, done, native):
    n, k = done["steps"], done["replans"]
    reset = read(folder / "reset.json")
    require(reset["scene"] == done["scene"] and reset["choice"] == done["choice"], "reset identity")
    for field, shape in (("q", (9,)), ("ee", (7,)), ("item", (7,)), ("orange", (7,)), ("green", (7,)),
                         ("physical", ()), ("render_physical", ()), ("camera_timestamp", (2,)),
                         ("camera_frame", (2,)), ("wall_ns", ()), ("native_step", ()), ("success", ())):
        x = z[field]
        require(x.shape == (n+1, *shape) and np.isfinite(x).all(), "bad state " + field)
        np.testing.assert_array_equal(x[0], reset[field])
    require(z["q"].dtype == np.float32 and z["success"].dtype == np.bool_ and
            bool(z["success"][-1]) == done["success"] and z["physical"][-1] == done["physical"]
            and z["native_step"][-1] == native["cost_step"], "terminal trace mismatch")
    np.testing.assert_array_equal(z["time"], np.arange(n+1)/HZ)
    np.testing.assert_array_equal(np.diff(z["physical"]), np.full(n, 2))
    np.testing.assert_array_equal(z["physical"], z["render_physical"])
    np.testing.assert_array_equal(np.diff(z["native_step"]), np.ones(n, dtype="i8"))
    require((np.diff(z["camera_frame"], axis=0) > 0).all() and
            (np.diff(z["camera_timestamp"], axis=0) > 0).all(), "stale camera timestamp")
    np.testing.assert_array_equal(z["t"], np.arange(0, n, EXEC))
    np.testing.assert_array_equal(z["length"], np.minimum(z["t"], 31))
    for name, shape in (("state", (k, 8)), ("noise", (k, H, 8)), ("gates", (k, 20, H, 3)),
                        ("target", (n, 8)), ("predicted", (k, H, 8))):
        require(z[name].shape == shape and z[name].dtype == np.float32 and np.isfinite(z[name]).all(),
                "bad policy array " + name)
    for name in ("worker_ms", "compute_ms", "pack_ms", "client_ms"):
        require(z[name].shape == (k,) and np.isfinite(z[name]).all() and (z[name] >= 0).all(), name)
    np.testing.assert_allclose(z["worker_ms"], z["pack_ms"] + z["client_ms"], atol=1e-6)
    np.testing.assert_array_equal(z["target"], z["predicted"][:, :EXEC].reshape(-1, 8)[:n])
    mode = done["mode"]
    for i, live in enumerate((mode in ("D", "Full"), mode in ("NF", "Full"), True)):
        g = z["gates"][..., i]
        require(np.all(((g >= 0) & (g <= 1)) if live else (g == -1)), "gate availability mismatch")
    check_controller(load(folder / "controller.npz"), z)


def panel(frames, done, t, distance):
    finish = t == done["steps"]
    status = done["reason"] if finish else "running"
    color = (GREEN if done["success"] else AMBER) if finish else AQUA
    title = lines(960, 48, [(f'UniVTAC    /    {done["mode"]}    seed {done["seed"]}    '
                             f'scene {done["scene"]}    ·    state {t}    {t/HZ:.3f} s    {status}', color)], 20)
    views = np.hstack([tile(x, 480, 302, name) for x, name in zip(frames[:2], ("Head", "Wrist"))])
    touch = [tile(x, 320, 272, name) for x, name in zip(frames[2:], ("Left marker", "Right marker"))]
    current = "Reset" if not t else f"After command {t-1}    plan {((t-1)//EXEC)*EXEC}"
    details = lines(320, 272, [("Grasp classify", color), f'Surface    {done["choice"]}',
                               f'Goal pad    {done["goal"]}', distance_text(distance), current], 18)
    return np.vstack((title, views, np.hstack([*touch, details])))


def pixels(folder, z, done, dist, video=None):
    """Reconstruct model inputs independently of adaptive_sensors from the full-resolution PNGs."""
    n = done["steps"]
    records, distinct = deque(maxlen=32), [set() for _ in CHANNELS]
    if video:
        video.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(folder / "rgb.zip") as archive, (
            Movie(video, fps=HZ, threads=1) if video else nullcontext()) as movie:
        expected = [f"{t:04d}/{k}.png" for t in range(n+1) for k in CHANNELS]
        require(archive.namelist() == expected, "incomplete, duplicate or unordered PNG stream")
        for t in range(n+1):
            frames = decode(archive, t)
            for i, name in enumerate(CHANNELS):
                distinct[i].add(archive.getinfo(f"{t:04d}/{name}.png").CRC)
            records.append(inputs(z["q"][t], frames))
            if t < n and t % EXEC == 0:
                j = t // EXEC
                rgb, touch = indices(t)
                np.testing.assert_array_equal(z["rgb_idx"][j], rgb)
                np.testing.assert_array_equal(z["touch_idx"][j], touch)
                rows = [records[0]]*(32-len(records)) + list(records)
                packet = dict(state=rows[-1][0], length=np.int64(len(records)-1),
                              rgb=np.stack([r[1] for r in rows[::2] + rows[-1:]]),
                              touch=np.stack([r[2] for r in rows]))
                np.testing.assert_array_equal(z["state"][j], packet["state"])
                np.testing.assert_array_equal(z["input_sha256"][j], fingerprint(packet))
            if movie:
                movie.frame(panel(frames, done, t, dist[t]))
    qc = dict(png_frames_per_stream=n+1, **{f"{name}_unique_png": len(v)
              for name, v in zip(CHANNELS, distinct)})
    if video:
        receipt = verify(video, expected=n+1, fps=HZ, skip_top=48)
        qc.update(video=str(video), video_frames=receipt["decoded"], video_sha256=receipt["sha256"])
    return qc


def native_video(folder, scene, success, steps):
    """Upstream VideoHandler writes only post-command frames and tags them at 10 fps."""
    files = list((folder / "native/video").glob("*.mp4"))
    if not files:
        return dict(native_frames=None, native_playback_fps=None)
    status = "success" if success else "failed"
    require(len(files) == 1 and files[0].name == f"{scene}_{status}.mp4", "wrong native clip")
    probe = subprocess.run(["ffprobe", "-v", "error", "-threads", "1", "-count_frames",
                            "-select_streams", "v:0", "-show_entries",
                            "stream=codec_name,nb_read_frames,avg_frame_rate", "-of", "json",
                            str(files[0])], check=True, capture_output=True)
    stream, = json.loads(probe.stdout)["streams"]
    count, fps = int(stream["nb_read_frames"]), float(Fraction(stream["avg_frame_rate"]))
    require(not probe.stderr and stream["codec_name"] == "h264" and count == steps and fps == 10,
            "native video decode or clock mismatch")
    return dict(native_frames=count, native_playback_fps=fps)


def verify_episode(folder, video=None):
    done, native = receipts(folder)
    z = load(folder / "trajectory.npz")
    check_trace(folder, z, done, native)
    metrics, dist = score(z, done["choice"])
    qc = native_video(folder, done["scene"], done["success"], done["steps"])
    qc.update(pixels(folder, z, done, dist, video))
    row = {k: v for k, v in done.items() if k != "hashes"}
    for field in ("compute_ms", "worker_ms"):
        values = z[field]
        row[field + "_p50"], row[field + "_p95"] = np.percentile(values, (50, 95)).tolist()
        row[field + "_over_window"] = int((values > EXEC/HZ*1000).sum())
    return dict(**row, **metrics, **qc, completed_sha256=checksum(folder / "completed.json"),
                trajectory_sha256=done["hashes"]["trajectory.npz"], path=str(folder))


def summarize(rows):
    require(rows and len({(r["seed"], r["scene"]) for r in rows}) == len(rows)
            and len({r["mode"] for r in rows}) == 1, "duplicated or mixed cohort")
    result = dict(n=len(rows), success=sum(r["success"] for r in rows))
    result["success_rate"] = result["success"]/len(rows)
    rates = []
    for name in GOALS:
        group = [r for r in rows if r["choice"] == name]
        result[name + "_n"] = len(group)
        for flag in ("success", "first_correct"):
            count = sum(r[flag] for r in group)
            result[name + "_" + flag] = count
            result[name + "_" + flag + "_rate"] = count/len(group) if group else None
        if group:
            rates.append(result[name + "_first_correct_rate"])
    result["balanced_first"] = sum(rates)/2 if len(rates) == 2 else None
    for flag in ("strict_second", "strict_all", "joint"):
        valid = [r[flag] for r in rows if r[flag] is not None]
        result[flag], result[flag + "_eligible"] = sum(valid), len(valid)
    for metric in ("rewrite8_mrad", "jump8_mrad", "block2_mae_mrad", "all_mae_mrad"):
        valid = [r[metric] for r in rows if r[metric] is not None]
        result[metric + "_median"] = float(np.median(valid)) if valid else None
        result[metric + "_n"] = len(valid)
    return result


def table(path, rows):
    with path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def batch(root, out, videos=False):
    require(root.is_dir(), "missing task directory")
    out.mkdir(parents=True, exist_ok=False)
    rows, missing, groups = [], [], []
    for mode, seed, scene in product(MODES, range(3), SEEDS):
        rel = Path(f"{mode}_s{seed}") / str(scene)
        folder = root / rel
        if not (folder / "completed.json").exists():
            missing.append(dict(mode=mode, seed=seed, scene=scene, claimed=(folder/"claimed.json").exists(),
                                official=(folder/"official.json").exists()))
            continue
        path = out / "videos" / rel.with_suffix(".mp4") if videos else None
        row = verify_episode(folder, path)
        require((row["mode"], row["seed"], row["scene"]) == (mode, seed, scene), "wrong output directory")
        rows.append(row)
    for mode, seed in product(MODES, (0, 1, 2, "all")):
        subset = [r for r in rows if r["mode"] == mode and (seed == "all" or r["seed"] == seed)]
        if subset:
            require(seed == "all" or len({r["checkpoint_sha256"] for r in subset}) == 1, "changed weights")
            groups.append(dict(mode=mode, seed=seed, **summarize(subset)))
    if rows:
        table(out / "episodes.csv", rows)
        table(out / "summary.csv", groups)
    report = dict(planned=60, verified=len(rows), missing=missing, complete=not missing,
                  groups=groups, input_sha256_order=PACKED, script_sha256=checksum(Path(__file__)))
    publish(out / "audit.json", report)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    target = p.add_mutually_exclusive_group(required=True)
    target.add_argument("--episode", type=Path)
    target.add_argument("--root", type=Path)
    p.add_argument("--video", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--videos", action="store_true")
    args = p.parse_args()
    if args.episode:
        require(not args.out and not args.videos, "single episode takes --video NEW.mp4")
        result = verify_episode(args.episode, args.video)
    else:
        require(args.out and not args.video, "batch takes --out NEW_DIR [--videos]")
        result = batch(args.root, args.out, args.videos)
    print(json.dumps(result, indent=2, allow_nan=False, default=lambda v: v.tolist()))


if __name__ == "__main__":
    main()
