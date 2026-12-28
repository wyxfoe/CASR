"""Offline evidence checks shared by the VT tables. No policy or simulator imports."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
import runpy

import numpy as np


TASKS = ("cap", "draw", "dispense", "gauze")
POLICIES = {"act": "ACT-Tactile", "diffusion": "DP-Tactile"}
SEEDS = (0, 1, 2)
UNI_ORDER = "9bea9bed4bcd1526bf3c736377a5d40ebf546b751edf6ca5285201d0ec781acf"
ROOT = Path(__file__).resolve().parents[1]


def require(ok, why):
    if not ok:
        raise ValueError(str(why))


def read(path):
    return path.read_text(encoding="utf-8")


def record(path):
    return json.loads(read(path))


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def verify(folder, hashes):
    for filename, expected in hashes.items():
        p = folder / filename
        require(p.resolve().is_relative_to(folder.resolve()) and sha(p) == expected,
                f"Missing or changed artifact {p}")


def split(names):
    split_names = runpy.run_path(str(ROOT / "tacloop/splits.py"))["split_names"]
    return dict(zip(("train", "val", "test"), split_names(names, seed=0)))


def write_csv(path, rows):
    require(rows, f"No data for {path}")
    with path.open("x", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        for row in rows:
            require(set(row) == set(rows[0]), f"Malformed row in {path}")
            w.writerow({k: ("N/A" if v is None else v) for k, v in row.items()})


def audit_training(folder, task, mode, seed, n_train, n_val, *, new=False, stats=None):
    """Trust a checkpoint only after checking its committed bytes and training evidence."""
    status = record(folder / "completed.json")
    stamps = status["sha256"]
    model = "model.safetensors" if mode in POLICIES else "policy.pt"
    required = {"manifest.json", "val.npz", "progress.jsonl", "eval_val.json", model}
    require(required <= stamps.keys(), f"Missing training evidence in {folder}")
    verify(folder, stamps)
    m = record(folder / "manifest.json")
    cfg = m["config"]
    data = [json.loads(r) for r in read(folder / "progress.jsonl").splitlines()]
    steps = [r["step"] for r in data]
    require(steps and steps == sorted(set(steps)) and 0 < steps[0] <= steps[-1] == 8000 and
            np.isfinite([r["loss"] for r in data]).all(), f"Incomplete log in {folder}")
    require(m.get("task", cfg.get("task")) == task and m.get("policy", cfg.get("mode")) == mode and
            m.get("seed", cfg.get("seed")) == seed and cfg["batch"] == 128 and cfg["steps"] == 8000 and
            cfg["horizon"] == 16 and m["params"] > 0 and m["device"],
            f"Wrong training protocol at {folder}")
    for subset, size in (("train", n_train), ("val", n_val)):
        actual = m[subset]
        require((actual["windows"] if isinstance(actual, dict) else actual) == size,
                f"Incorrect {subset} window count in {folder}")
    order = status.get("order_sha256", status.get("order"))
    if new or task == "grasp_classify":
        require(status["steps"] == 8000 and isinstance(order, str) and len(order) == 64, folder)
    if task == "grasp_classify":
        require(order == UNI_ORDER, f"Different UniVTAC training order in {folder}")
    if new:
        proof = vt_receipt(folder, m, status, stats)
    else:
        proof = dict(preflight_sha256=None, initialization_sha256=m.get("initial_sha256"),
                     archive_sha256=m.get("archive"), lerobot_sha256=m.get("lerobot"),
                     config_sha256=m["config_sha256"], data_sha256=None,
                     reload_max=None, inverse_max=None, left_feature_grad_l2=None, right_feature_grad_l2=None,
                     left_feature_var=None, right_feature_var=None)
    return m, dict(task=task, policy=mode, seed=seed, train=n_train, val=n_val, steps=steps[-1],
                   batch=128, params=m["params"], device=m["device"], git=m["git"],
                   manifest_sha256=stamps["manifest.json"], weights_sha256=stamps[model],
                   predictions_sha256=stamps["val.npz"], log_sha256=stamps["progress.jsonl"],
                   completed_sha256=sha(folder / "completed.json"), order_sha256=order,
                   seconds=status.get("train_seconds", status.get("seconds")), **proof)


def moments(x, y):
    """Recreate fitted location/scale from authorized training observations and labels."""
    out = {}
    for key, value in (("observation.state", x), ("action", y)):
        raw = np.ascontiguousarray(value, dtype=np.float64).reshape(-1, 8)
        out[key] = {"mean": raw.mean(axis=0).astype("f"), "std": np.maximum(raw.std(axis=0), 1e-6).astype("f")}
    return out


def vt_receipt(folder, m, status, stats):
    cfg = m["config"]
    is_uni = m["task"] == "grasp_classify"
    dp = m["policy"] == "diffusion"
    streams = ["observation.images." + k for k in ("front", "wrist", "left", "right")]
    expected = list(range(16)) if dp and is_uni else list(range(1, 17))
    require(cfg["keys"] == streams and cfg["image_shape"] == [3, 256, 256] and cfg["state_dim"] == 8 and
            cfg["action_offset"] == 1 and cfg["prefix_start"] == int(dp and is_uni) and
            cfg["prefix"] == (8 if is_uni else None) and cfg["label_offsets"] == expected and
            cfg["n_obs_steps"] == 1 + int(dp) and cfg["draw_count"] == (4 if dp and not is_uni else 1)
            and cfg["validation_count"] == (8 if is_uni else 16), "Wrong VT time or sensor contract")
    require(cfg["optimizer"] == "AdamW" and cfg["grad_clip"] == 10 and
            ((dp and cfg["criterion"] == "epsilon MSE" and cfg["sampling"].startswith("DDIM 20")
              and cfg["initialization"] == "random" and cfg["ema"] is not None) or
             (not dp and "KL" in cfg["criterion"] and "L1" in cfg["criterion"] and
              cfg["initialization"] == "ImageNet1K_V1" and cfg["sampling"] == "zero latent")),
            "Changed native objective or sampler")
    for k, field in (("config", "config_sha256"), ("data", "data_sha256")):
        b = json.dumps(m[k], sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
        require(hashlib.sha256(b).hexdigest() == m[field], f"Changed {k}")
    require(stats is not None, "Training-only moments must be independently checked")
    for key, vals in stats.items():
        for field, val in vals.items():
            np.testing.assert_allclose(cfg["stats"][key][field], val, rtol=2e-7, atol=1e-8)
    for k in streams:
        np.testing.assert_array_equal(np.ravel(cfg["stats"][k]["mean"]), np.array([.485, .456, .406], "f"))
        np.testing.assert_array_equal(np.ravel(cfg["stats"][k]["std"]), np.array([.229, .224, .225], "f"))
    st = status["sha256"]
    require({"preflight.json", "losses.npy", "trained.json", "order.npy", "config.json"} <= st.keys(),
            "Missing VT provenance")
    order = np.load(folder / "order.npy", allow_pickle=False)
    losses = np.load(folder / "losses.npy", allow_pickle=False)
    require(order.shape == (8000, 128) and order.dtype == np.dtype("<i8") and
            order.min() >= 0 and order.max() < m["train"] and
            hashlib.sha256(order.tobytes()).hexdigest() == status["order_sha256"] == m["order_sha256"]
            and losses.shape == (8000,) and np.isfinite(losses).all(), "Invalid VT sampling or updates")
    training = record(folder / "trained.json")
    require(training["steps"] == 8000 and training["order_sha256"] == m["order_sha256"] and
            all(st[k] == v for k, v in training["sha256"].items()), "Training and validation differ")
    proof = record(folder / "preflight.json")
    for k in ("initialization_sha256", "order_sha256", "config_sha256", "data_sha256", "archive"):
        require(m[k] == proof["manifest"][k], f"Mismatched preflight {k}")
    ev = proof["evidence"]
    require(ev["updates"] == 0 and ev["batch"] == 128 and
            set(ev["streams"]) == set(streams) and np.isfinite(ev["reload_max_error"])
            and np.isfinite(ev["inverse_max_error"]), "Inconsistent preflight")
    for key in streams:
        stream = ev["streams"][key]
        require(0 <= stream["input_min"] < stream["input_max"] <= 1 and all(
            np.isfinite(stream[k]) and stream[k] > 0 for k in
            ("feature_grad_l2", "param_grad_l2", "feature_var", "input_var")), "Inactive camera")
    return dict(preflight_sha256=st["preflight.json"], initialization_sha256=m["initialization_sha256"],
                archive_sha256=m["archive"], lerobot_sha256=m["lerobot"], config_sha256=m["config_sha256"],
                data_sha256=m["data_sha256"], reload_max=ev["reload_max_error"], inverse_max=ev["inverse_max_error"],
                left_feature_grad_l2=ev["streams"][streams[2]]["feature_grad_l2"],
                right_feature_grad_l2=ev["streams"][streams[3]]["feature_grad_l2"],
                left_feature_var=ev["streams"][streams[2]]["feature_var"],
                right_feature_var=ev["streams"][streams[3]]["feature_var"])


def match_orders(rows):
    """ACT and DP must have used the identical row order for each new task and seed."""
    seen = {}
    for r in rows:
        if r["preflight_sha256"] is None:
            continue
        k = r["task"], r["seed"]
        paired = seen.setdefault(k, {})
        require(r["policy"] not in paired, "Repeated training key")
        paired[r["policy"]] = r["order_sha256"]
    for k, pair in seen.items():
        require(pair.keys() == POLICIES.keys() and len(set(pair.values())) == 1, f"Unmatched training order {k}")
