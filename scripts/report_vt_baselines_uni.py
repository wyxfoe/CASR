"""CPU reconstruction of official clean51 success, first arrivals and actuator tracking."""
from __future__ import annotations

import csv
import hashlib

import numpy as np

from scripts.report_vt_baselines_common import (
    POLICIES, ROOT, audit_training, digest, match_orders, moments, read, record, require, sha, split, verify,
)


TASK = "grasp_classify"
CHOICE = {8800: "rough", 8801: "rough", 8802: "plain", 8803: "rough", 8804: "plain"}
GOAL = {"rough": "orange", "plain": "green"}
RGB = {"act": "ACT-RGB", "diffusion": "DP-RGB"}
S3 = {"vision": "Vision", "parallel": "Parallel", "query": "CASR"}
ORDER = [*RGB.values(), *POLICIES.values(), *S3.values()]
SPLIT = "161d06fe1c802318d49947f12b8868094c1838c49c0e01bc6b1de097119afd6d"


def first(mask):
    idx = np.flatnonzero(mask)
    return int(idx[0]) if len(idx) else None


def pad_hit(item, pad):
    """Match grasp_classify.py, including strict inequalities and the reset pose."""
    from scipy.spatial.transform import Rotation

    q = item[:, [4, 5, 6, 3]]
    p = pad[[4, 5, 6, 3]]
    np.testing.assert_allclose(np.linalg.norm(np.vstack([q, p]), axis=1), 1., rtol=0, atol=1e-4)
    inv = Rotation.from_quat(p).inv()
    rel = inv.apply(item[:, :3] - pad[:3]) - [0, 0, .015]
    cos = (inv * Rotation.from_quat(q)).as_matrix()[:, 2, 2]
    ok = (np.abs(rel) < [.020, .020, .010]).all(axis=1) & (cos > .965)
    return ok, np.linalg.norm(rel, axis=1) * 1000


def track(predicted, target, q, start):
    """Use the same physical instant in the old and new prediction, including DP."""
    n = len(target)
    require(start in (0, 1) and 0 < n <= 300 and target.shape == (n, 8) and q.shape == (n+1, 9)
            and predicted.shape == ((n+7)//8, 16, 8) and
            all(np.isfinite(v).all() for v in (q, predicted, target)), "Bad command/state layout")
    np.testing.assert_array_equal(target, predicted[:, start:start+8].reshape(-1, 8)[:n])
    u = target[:, :7].astype(float)
    model = predicted[:, :, :7].astype(float)
    rewrite = abs(model[:-1, start+8] - model[1:, start]).max(axis=1) * 1000
    jump = abs(np.diff(u, axis=0)).max(axis=1) * 1000
    step_mae = abs(q[1:, :7] - u).mean(axis=1)*1000
    # Frozen FM-boundary preregistration. Short records cannot pass by omission.
    early = strict = b2 = None
    if n >= 16:
        b2 = step_mae[8:16].mean()
        early = int(rewrite[0] <= 20 and jump[7] <= 25 and b2 <= 1)
        strict = int(early and step_mae.mean() <= 1.1 and rewrite.max() <= 50 and
                     jump.max() <= 50 and step_mae.max() <= 5)
    # Positive J7 is green, negative orange. This is only a first-prefix descriptor.
    delta = 1000*(model[0, start+7, 6]-float(q[0, 6]))
    return dict(strict_second=early, strict_all=strict, all_mae=step_mae.mean(),
                block2_mae=b2, rewrite8=rewrite[0] if len(rewrite) else None,
                jump8=jump[7] if n > 8 else None, max_rewrite=rewrite.max() if len(rewrite) else None,
                max_jump=jump.max() if len(jump) else None, max_step_mae=step_mae.max(),
                prefix_start=start, plan_j7_8_mrad=delta,
                plan_direction="orange" if delta < -1 else "green" if delta > 1 else "undetermined")


def replay(z, goal, start, reason):
    n = len(z["target"])
    for k, width in (("physical", ()), ("q", (9,)), ("ee", (7,)), ("item", (7,)),
                     ("green", (7,)), ("orange", (7,)), ("time", ()), ("success", ())):
        require(z[k].shape == (n+1, *width) and np.isfinite(z[k]).all(), f"Invalid {k} series")
    np.testing.assert_array_equal(np.diff(z["physical"]), np.full(n, 2))
    np.testing.assert_allclose(z["time"], np.arange(n+1)/60, atol=5e-7, rtol=0)
    require(z["worker_ms"].shape == ((n+7)//8,) and (z["worker_ms"] > 0).all()
            and np.isfinite(z["worker_ms"]).all(), "Missing inference times")
    metrics = track(z["predicted"], z["target"], z["q"], start)
    pads = {k: z[k][0].astype(float) for k in GOAL.values()}
    other = "orange" if goal == "green" else "green"
    item = z["item"].astype(float)
    ok, dist = pad_hit(item, pads[goal])
    wrong, _ = pad_hit(item, pads[other])
    np.testing.assert_array_equal(ok, z["success"])
    require(not np.any(ok & wrong) and not ok[:-1].any(), "Ambiguous pad or late termination")
    win = bool(ok[-1])
    require((win and reason == "success") or
            (not win and (reason == "early_stop" or (reason == "step_limit" and n == 300))),
            "Inconsistent native termination")
    when = first(ok | wrong)
    first_pad = ("none" if when is None else goal if ok[when] else other)
    v = pads[goal][:2] - pads[other][:2]
    axis = (item[:, :2]-item[0, :2]) @ (v/np.linalg.norm(v))*1000
    return dict(success=int(win), reason=reason, steps=n, first_pad=first_pad, first_pad_state=when,
                first_goal=first(ok), first_other=first(wrong), first_correct=int(first_pad == goal),
                wrong_then_success=int(first_pad == other and win), first8_projected_mm=axis[8] if n >= 8 else None,
                first16_projected_mm=axis[16] if n >= 16 else None, min_goal_mm=dist.min(), final_goal_mm=dist[-1],
                plan_correct=int(metrics["plan_direction"] == goal), **metrics)


def summary(rows):
    """Two class-balanced rates use distinct per-scene flags and retain non-arrivals."""
    require([r["scene"] for r in rows] == list(CHOICE) and all(
        r["method"] == rows[0]["method"] and r["choice"] == CHOICE[r["scene"]]
        and r["goal"] == GOAL[r["choice"]] and r["first_correct"] == int(r["first_pad"] == r["goal"])
        for r in rows), "Incomplete, repeated or mislabeled scenes")
    out = dict(method=rows[0]["method"], total=len(rows))
    for label in GOAL:
        cohort = [v for v in rows if v["choice"] == label]
        out[label+"_n"] = len(cohort)
        for flag in ("success", "first_correct"):
            out[label+"_"+flag] = sum(v[flag] for v in cohort)
    for flag, key in (("first_correct", "balanced_first"), ("success", "balanced_success")):
        out[key] = float(np.mean([out[c+"_"+flag]/out[c+"_n"] for c in GOAL]))
    for flag in ("success", "first_correct", "strict_all", "wrong_then_success", "plan_correct"):
        values = [r[flag] for r in rows]
        out[flag] = None if None in values else sum(values)
    out.update(mae_median_mrad=np.median([r["all_mae"] for r in rows]),
               no_arrival=sum(r["first_pad"] == "none" for r in rows))
    return out


def development(root):
    """Read only the canonical 16 + 2 HDF5 files, with no access to other episodes."""
    import h5py

    folder = root / "data/isaac51" / TASK
    metadata = record(folder / "verified_16.json")
    folds = split([f"episode_{i:03d}" for i in range(100)])
    require(digest(metadata) == SPLIT and folds["train"][:16] == metadata["train"]
            and folds["val"][:2] == metadata["val"], "Changed UniVTAC development split")
    pairs = []
    for sub in ("train", "val"):
        for name in metadata[sub]:
            info = metadata["files"][name]
            path = root / "data" / info["file"]
            require(sha(path) == info["sha256"] and info["seed"] not in CHOICE, name)
            with h5py.File(path, "r") as f:
                q = f["embodiment/joint"][:]
                ticks = f["step"][:]
                require(q.shape == (len(ticks), 9) and np.all(np.diff(ticks) == 2), name)
                values = q[:, :8].astype("f")
                values[:, 7] /= .04
                pairs.append((name, info["seed"], values, ticks))
    require([sum(len(x)-16 for name, _, x, _ in pairs if name in metadata[s]) for s in ("train", "val")]
            == [515, 65], "Wrong number of UniVTAC windows")
    return metadata, pairs


def validation(pairs, folder, mode, new):
    ids, targets, past = [], [], []
    for _, scene, state, _ in pairs[-2:]:
        for t in range(len(state)-16):
            ids.append((scene, t))
            targets.append(state[t+1:t+17])
            past.append(state[max(1, t)])
    targets = np.array(targets)
    with np.load(folder / "val.npz", allow_pickle=False) as z:
        np.testing.assert_array_equal(z["ids"], ids)
        n = 8 if mode in RGB and not new else 16
        np.testing.assert_array_equal(z["target"], targets[:, :n])
        if new:
            dp = mode == "diffusion"
            labels = np.concatenate([np.asarray(past)[:, None], targets[:, :-1]], axis=1) if dp else targets
            pad = np.zeros((len(ids), 16), dtype=bool)
            pad[:, 0] = dp & (np.array(ids)[:, 1] == 0)
            seeds = [int.from_bytes(hashlib.sha256(f"0/grasp_classify/{s}/{t}/rgb_dev".encode()).digest()[:4],
                                    "little") for s, t in ids]
            np.testing.assert_array_equal(z["noise_seed"], seeds)
            np.testing.assert_array_equal(z["training_target"], labels)
            np.testing.assert_array_equal(z["pad"], pad)
            predicted = z["predicted"]
            require(int(z["prefix_start"]) == int(dp) and predicted.shape == (65, 16, 8) and
                    np.isfinite(predicted).all(), "Bad VT validation block")
            np.testing.assert_array_equal(z["native"], predicted[:, int(dp):int(dp)+8])
            actual = z["native"].astype(np.float64) - targets[:, :8]
            joint = 1000 * np.sqrt(np.square(actual[..., :7]).mean())
            grip = np.sqrt(np.square(actual[..., 7]).mean())
            report_path = folder / "eval_val.json"
            report = record(report_path)
            require(report["prefix"] == 8 and report["prefix_start"] == int(dp) and
                    report["n"] == 65, report_path)
            np.testing.assert_allclose([joint, grip, .04*grip],
                                       [report[k] for k in ("joint_mrad", "gripper_rmse", "gripper_rmse_m")],
                                       rtol=1e-12, atol=1e-12)


def jobs(runs, batch):
    uni = runs / "univtac_20261223"
    for mode, name in RGB.items():
        yield "RGB", mode, name, uni / f"rgbnative01/{TASK}/{mode}_s0", uni / "output/rgb01"
    if batch:
        for mode, name in POLICIES.items():
            yield "VT", mode, name, batch / f"uni/models/{TASK}/{mode}_s0", batch / "uni/sim"
    for mode, name in S3.items():
        base = (runs / "uni_20261225_083247/b/s3" if mode == "vision"
                else runs / f"uni_20261225_095514/train/{mode}/01")
        sim = (base / "sim" if mode == "vision" else runs / f"uni_20261225_095514/eval/{mode}/01/sim")
        yield "S3", mode, name, base / "train", sim


def verify_prior(rows):
    with (ROOT / "docs/results/uni_20261225_095514/episodes.csv").open() as f:
        archived = {(r["mode"], int(r["scene"])): r for r in csv.DictReader(f)}
    for r in rows:
        if r["cohort"] == "S3":
            old = archived[r["policy"], r["scene"]]
            for k in ("first_pad", "trace_sha256", "weights_sha256", "result_sha256"):
                require(old[k] == r[k], f"Archived S3 {k} mismatch")
            for k in ("strict_all", "success", "first_correct", "rewrite8", "jump8", "block2_mae", "all_mae"):
                np.testing.assert_allclose(float(old[k]), r[k], rtol=1e-12, atol=1e-12)
    for name, count in zip(RGB.values(), (5, 4)):
        require(sum(r["success"] for r in rows if r["method"] == name) == count, f"{name} historical discrepancy")


def finger_range(q, steps, start):
    """Review physical inputs to old and new policies without altering observations."""
    current = np.arange(0, steps, 8)
    frames = np.r_[np.maximum(current-1, 0), current] if start else current
    values = q[frames, 7].astype("d") / .04
    require(np.isfinite(values).all(), "non-finite finger position")
    return dict(obs_finger_min=values.min(), obs_finger_max=values.max(),
                obs_finger_count=len(values), obs_finger_outside=int(((values < 0) | (values > 1)).sum()))


def uni(runs, batch=None):
    root = runs / "univtac_20261223"
    verify(root / "UniVTAC", {
        "envs/grasp_classify.py": "8fa90936310ff445a72eb716a53d68d88a4f6d272c4d684110f468cefcfcf500",
        "task_config/clean51.yml": "af67272242494e07ed5700793a0feac5c9eeca523c7fa0b30799d1a571221f64",
    })
    _, pairs = development(root)
    stats = moments(np.concatenate([x[:-1] for _, _, x, _ in pairs[:16]]),
                    np.concatenate([x[1:] for _, _, x, _ in pairs[:16]]))
    episodes, table, training, requests = [], [], [], []
    for cohort, mode, name, path, sim in jobs(runs, batch):
        new = cohort == "VT"
        m, train = audit_training(path, TASK, mode, 0, 515, 65, new=new, stats=stats)
        complete = record(sim / "complete.json")
        if new:
            require(m["data"]["split_sha256"] == SPLIT and complete["episodes"] == 10 and
                    len(complete["results"]) == 10, "Incomplete VT cohort or changed training split")
        else:
            require(m.get("split", m.get("split_sha256")) == SPLIT, "Mismatched training data")
            require(read(sim / "exit_code").strip() == "0" and complete["plan"] == sha(sim / "plan.json"),
                    f"Bad simulation receipt in {sim}")
        cfg = m["config"]
        if cohort == "S3":
            require(cfg["schema"] == "S3" and cfg["condition_dim"] == 8 and
                    cfg["variant"] == "native" and cfg["execution"] == 8, "Not the S3 cohort")
        validation(pairs, path, mode, new)
        training.append(dict(method=name, cohort=cohort, path=str(path.relative_to(runs)), **train))
        policy = mode + "_tactile" if new else mode
        start = int(mode == "diffusion")
        rows = []
        for scene, choice in CHOICE.items():
            key = f"{scene}_{policy}"
            folder = sim / key
            r = record(folder / "result.json")
            require(r["task"] == TASK and r["train_seed"] == 0 and r["choice"] == choice
                    and r["goal"] == GOAL[choice] and r["policy"] == policy and r["scene"] == scene
                    and r["clock_hz"] == 60 and r["max_steps"] == 300 and r["force"] is False
                    and r["checkpoint"] == train["weights_sha256"] and
                    r["contact_initialization"] == "official pre_move", f"Wrong episode {folder}")
            require(complete["results"][key] == r, f"Modified result in {folder}")
            if new:
                require(r["prefix_start"] == start, f"Changed VT execution index in {folder}")
            verify(folder, r["files"])
            require({"trajectory.npz", "rgb.zip"} <= r["files"].keys(), "Missing observations")
            with np.load(folder / "trajectory.npz", allow_pickle=False) as a:
                trajectory = dict(a)
            replayed = replay(trajectory, r["goal"], start, r["reason"])
            require(replayed["success"] == r["success"] and replayed["steps"] == r["steps"]
                    and r["replans"] == len(trajectory["predicted"]), f"Score mismatch in {folder}")
            if new:
                requests.append(dict(method=name, scene=scene, **verify_requests(folder, r, trajectory, stats)))
            # Post-pregrasp poses are for retrospective pairing only.
            initial = {f"reset_{k}_{i}": float(v) for k in ("q", "item", "orange", "green")
                       for i, v in enumerate(trajectory[k][0])}
            rows.append(dict(method=name, cohort=cohort, policy=policy, scene=scene, choice=choice,
                             goal=r["goal"], **replayed, trace_sha256=r["files"]["trajectory.npz"],
                             weights_sha256=r["checkpoint"], result_sha256=sha(folder / "result.json"),
                             path=str(folder.relative_to(runs)), **initial,
                             **finger_range(trajectory["q"], r["steps"], start)))
        episodes.extend(rows)
        table.append(summary(rows))
    verify_prior(episodes)
    match_orders(training)
    result = dict(uni_scenes=episodes, uni_training=training, uni_summary=table)
    if batch:
        result["uni_requests"] = requests
    return result


def verify_requests(folder, r, trace, stats):
    """Independently join physical pre-state, online worker observation, network evidence and commands."""
    prefix, scene = r["prefix_start"], r["scene"]
    require(r["physical_hz"] == 120, "Wrong VT physics frequency")
    reset = record(folder / "reset.json")
    for key in ("q", "item", "orange", "green", "ee"):
        np.testing.assert_array_equal(trace[key][0], reset[key])
    request_log = record(folder / "requests.json")
    verify(folder / "requests", request_log)
    times = list(range(0, r["steps"], 8))
    require(set(request_log) == {f"{i:04d}.npz" for i in times}, "Incorrect worker request coverage")
    var = []
    for i, t in enumerate(times):
        with np.load(folder / "requests" / f"{t:04d}.npz", allow_pickle=False) as z:
            np.testing.assert_array_equal(z["key"], [prefix, scene, t])
            require(z["weight"].tobytes().hex() == r["checkpoint"] and
                    int(z["rng"]) == int.from_bytes(hashlib.sha256(
                        f"0/grasp_classify/{scene}/{t}/rgb_dev".encode()).digest()[:4], "little"),
                    "Wrong worker checkpoint or random seed")
            ix = [max(0, t-1), t] if prefix else [t]
            raw = trace["q"][ix, :8].astype("f")
            np.testing.assert_array_equal(z["raw"], raw)
            raw[:, 7] /= .04
            state = stats["observation.state"]
            norm = (raw-state["mean"])/(state["std"]+1e-8)
            np.testing.assert_allclose(z["normalized_state"], norm, rtol=1e-6, atol=1e-6)
            images = z["images"]
            require(images.shape == (1+prefix, 4, 256, 256, 3) and images.dtype == np.uint8,
                    "Missing camera or finger")
            # Recover exactly the tensors observed at the encoder, then compare the two finger
            # signals to ImageNet normalization independently of the preprocessing routine.
            pixels = np.moveaxis(images, -1, 2)
            actual = np.take_along_axis(z["lut"][..., None, :], pixels, axis=-1)
            require(hashlib.sha256(np.ascontiguousarray(actual)).digest() == z["normalized_sha"].tobytes(),
                    "Invalid normalized camera digest")
            np.testing.assert_array_equal(actual[:, 2:], z["normalized_touch"])
            expected = ((pixels[:, 2:].astype("f") / 255 - np.array([.485, .456, .406], "f")[:, None, None])
                        / (np.array([.229, .224, .225], "f")[:, None, None] + 1e-8))
            np.testing.assert_allclose(actual[:, 2:], expected, rtol=1e-6, atol=1e-6)
            y = z["block"].copy()
            y[:, 7] *= .04
            np.testing.assert_array_equal(y, trace["predicted"][i])
            np.testing.assert_array_equal(z["compute_ms"], trace["compute_ms"][i])
            np.testing.assert_array_equal(z["worker_ms"], trace["worker_ms"][i])
            fv = z["features_var"]
            require(fv.shape == (len(ix), 4) and np.isfinite(fv).all(), "Missing feature evidence")
            var.append(fv[:, 2:])
    var = np.concatenate(var)
    return dict(plans=len(times), left_min_feature_variance=var[:, 0].min(),
                right_min_feature_variance=var[:, 1].min(),
                compute_ms_median=np.median(trace["compute_ms"]), rtt_ms_median=np.median(trace["worker_ms"]))
