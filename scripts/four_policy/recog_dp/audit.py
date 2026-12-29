"""Read only the three frozen Recog 07 DP-VT exports. No model or simulator imports."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import re

import numpy as np
from safetensors import safe_open

# Pre-training anchors recorded independently while the first three jobs were running.
# Each initialized.json commits to manifest, native config, order and zero-update evidence.
SEALS = (
    "a86ccab9a52352e1eeda77f3c6258d1194ba198570365135a31621aa53d5cd3d",
    "199c87750239481326b0de1cdb0105701d47346b9504b105316839e0e00a3ad1",
    "ffdc19890710b0da6ec1e815eafb5079656e0bb4a229e2f416ff6c583bf4ecea",
)
# Numeric targets only, verified from the original 10-recording validation index.
IDS = "e3bf7468ffa2e924964d8053e2d4ac37302e44f0f4614220ea1fbb2d85d89006"
TARGET = "101a16b53b91fb3b00b6ae2953f057ce3e82df2986a1d997cc699d223d27ca72"
# Names and shapes from the pinned, randomly initialized native architecture.
LAYOUT = "8842454ea8bddd4941ff621f4117a8aa75f11d96c441e29a1cf5badd1eea27c6"
# Decoded RGB24 and state bytes from validation episode 1201007, frames 0 through 4.
# The NPZ container header depends on the Python release. Pin the actual inputs.
RAW_PROBE = {
    "state": ((5, 9), "17bba08b94e3c7bd9d62cead92e034d1b7b101d5d7ecbeed899bb92c9fde39c6"),
    "agentview": ((5, 448, 448, 3), "3e05d2f672bfef0a522e881675e5c4126e8963f485a654ef17474a37fcfceef8"),
    "wristview": ((5, 448, 448, 3), "1ae8cd808fea24be32610269b6e89f6d63238e87a5d0ddac9d08d569ac37f1e2"),
    "gsmini_left": ((5, 240, 320, 3), "6476ef08558b300505421672f1e3416283b83b70fd84640948b880646fe5ad41"),
    "gsmini_right": ((5, 240, 320, 3), "6476ef08558b300505421672f1e3416283b83b70fd84640948b880646fe5ad41"),
}
IMAGES = tuple("observation.images." + k for k in ("front", "wrist", "left", "right"))
STATE = "observation.state"
INITIAL = ("manifest.json", "config.json", "order.npy", "preflight.json")
FINAL = ("model.safetensors", "losses.npy", "progress.jsonl")
VALIDATION = ("eval_val.json", "metrics_dim.json", "val.npz", "worker_check.json", "probe.npz")
FILES = INITIAL + FINAL + VALIDATION + ("initialized.json", "trained.json")


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def sha(path):
    require(path.is_file() and not path.is_symlink(), f"missing or linked {path.name}")
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(4 << 20), b""):
            h.update(block)
    return h.hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def array_sha(x):
    return hashlib.sha256(np.ascontiguousarray(x)).hexdigest()


def read(path):
    require(path.is_file() and not path.is_symlink(), f"missing or linked {path.name}")
    return json.loads(path.read_text())


def noise(episode, t):
    key = f"0/recog/07/{episode}/{t}/rgb_dev".encode()
    return int.from_bytes(hashlib.sha256(key).digest()[:4], "little")


def receipts(folder, seed):
    require(type(seed) is int and seed in range(3) and folder.name == f"diffusion_s{seed}"
            and folder.parent.name == "recog07" and folder.absolute() == folder.resolve(),
            "unregistered or linked training directory")
    stamp = read(folder / "completed.json")
    # Reject path injection, absent evidence and any attempt to include recovery.
    require(set(stamp["sha256"]) == set(FILES), "unexpected completion file set")
    hashes = {k: sha(folder / k) for k in FILES}
    for name, value in hashes.items():
        require(stamp["sha256"][name] == value, f"checksum mismatch {name}")
    require(hashes["initialized.json"] == SEALS[seed] and
            read(folder / "initialized.json")["sha256"] == {k: hashes[k] for k in INITIAL},
            "unrecognized pre-training receipt")
    trained = read(folder / "trained.json")
    meta = read(folder / "manifest.json")
    require(trained["identity"] == SEALS[seed] and trained["sha256"] == {k: hashes[k] for k in FINAL}
            and stamp["seed"] == meta["seed"] == seed and meta["sampler_seed"] == 1000+seed
            and trained["order_sha256"] == stamp["order_sha256"] == meta["order_sha256"]
            and trained["steps"] == stamp["steps"] == meta["config"]["steps"] == 8000
            and trained["weights"] == stamp["weights"] == meta["weights"] == "final_ema"
            and meta["policy"] == "diffusion" and meta["task"] == "recog07"
            and meta["pretrained"] is None and (meta["train"], meta["val"]) == (20933, 2318)
            and digest(meta["config"]) == meta["config_sha256"]
            and digest(meta["stats"]) == meta["stats_sha256"], "inconsistent training identity")
    return meta, dict(checkpoint_sha256=hashes["model.safetensors"], train_seed=seed,
                      completed_sha256=sha(folder / "completed.json"), manifest_sha256=hashes["manifest.json"])


def weights(path, stats):
    """Read numeric tensors directly. No unpickling, policy construction or forward pass."""
    buffers = {"normalize_inputs.buffer_observation_state": stats[STATE],
               "normalize_targets.buffer_action": stats["action"],
               "unnormalize_outputs.buffer_action": stats["action"]}
    for key in IMAGES:
        buffers["normalize_inputs.buffer_"+key.replace(".", "_")] = {
            k: np.asarray(v, "f")[:, None, None] for k, v in
            (("mean", [.485, .456, .406]), ("std", [.229, .224, .225]))}
    with safe_open(str(path), framework="numpy") as f:
        shapes = {k: f.get_slice(k).get_shape() for k in f.keys()}
        require(digest(shapes) == LAYOUT, "unexpected native tensor layout")
        for key in shapes:
            v = f.get_tensor(key)
            require(v.dtype == np.float32 and np.isfinite(v).all(), "bad tensor " + key)
            prefix, field = key.rsplit(".", 1)
            if prefix in buffers:
                require(np.array_equal(v, np.asarray(buffers[prefix][field], "f")), "wrong buffer " + key)
    n = sum(math.prod(shape) for k, shape in shapes.items() if k.startswith("diffusion.")
            and not k.endswith(".pos_grid"))
    require(n == 274141992, "wrong trainable parameter count")
    return dict(tensors=len(shapes), trainable=n, finite=True)


def preflight(folder, meta):
    proof = read(folder / "preflight.json")
    e = proof["evidence"]
    order = np.load(folder / "order.npy", allow_pickle=False)
    require(order.shape == (8000, 128) and order.dtype == np.dtype("<i8")
            and 0 <= order.min() and order.max() < 20933 and array_sha(order) == meta["order_sha256"]
            and array_sha(order[0]) == e["first_indices_sha256"], "sampler or first batch mismatch")
    require(proof["manifest"] == meta and e["updates"] == 0 and e["batch"] == 128
            and e["boundaries"] == 90 and e["validation_input_ticks"] == [0, 4]
            and set(e["streams"]) == set(e["changes"]) == set(IMAGES)
            and math.isfinite(e["total_grad_l2"]) and e["total_grad_l2"] > 0, "zero-update evidence")
    for key in IMAGES:
        s, c = e["streams"][key], e["changes"][key]
        metrics = [s[k] for k in ("input_var", "feature_var", "feature_grad_l2", "param_grad_l2")]
        require(0 <= s["input_min"] < s["input_max"] <= 1 and all(
            0 < x < math.inf for x in (*metrics, c["batch_var"], c["temporal_max"])), "bad stream " + key)
    for name in ("inverse_max_error", "state_inverse_max_error", "native_prefix_max_error", "reload_max_error"):
        require(0 <= e[name] <= 2e-6, name)
    return e


def progress(folder, first_loss):
    losses = np.load(folder / "losses.npy", allow_pickle=False)
    require(losses.shape == (8000,) and losses.dtype == np.float32 and np.isfinite(losses).all()
            and (losses >= 0).all(), "incomplete or invalid loss history")
    rows = [json.loads(line) for line in (folder / "progress.jsonl").read_text().splitlines()]
    steps = [row["step"] for row in rows]
    required = {1, 10, 50, *range(250, 8001, 250)}
    require(steps == sorted(set(steps)) and required <= set(steps) and steps[0] == 1
            and steps[-1] == 8000, "missing, repeated or reordered progress")
    seconds = 0
    for row in rows:
        step = row["step"]
        factor = step/500 if step < 500 else (1+math.cos(math.pi*(step-500)/7500))/2
        require(type(step) is int and row["loss"] == float(losses[step-1])
                and seconds <= row["seconds"] < math.inf
                and math.isclose(row["lr"], 1e-4*factor, rel_tol=1e-12, abs_tol=1e-16),
                f"loss, clock or post-scheduler lr mismatch at step {step}")
        seconds = row["seconds"]
    return dict(loss_count=len(losses), progress_rows=len(rows), extra_steps=sorted(set(steps)-required),
                first_loss_gap=abs(first_loss-float(losses[0])), final_lr=rows[-1]["lr"])


def validation(folder):
    with np.load(folder / "val.npz", allow_pickle=False) as data:
        ids, target, full, native = (data[k] for k in ("ids", "target", "predicted", "native"))
        require(ids.shape == (2318, 2) and ids.dtype == np.int64 and array_sha(ids) == IDS
                and target.shape == (2318, 4, 8) and target.dtype == np.float32
                and array_sha(target) == TARGET, "non-native validation ids or labels")
        require(data["prefix_start"].item() == 1 and full.shape == (2318, 16, 8)
                and full.dtype == native.dtype == np.float32 and np.isfinite(full).all()
                and np.array_equal(full[:, 1:5], native), "wrong DP execution slots")
        require(np.array_equal(data["batch_seeds"], [noise(*pair) for pair in ids[::64]]),
                "validation batch RNG")
    square = np.square(native.astype("d") - target)
    arm, finger = square[..., :7], square[..., 7]
    values = dict(joint_mrad=1000*math.sqrt(arm.sum()/arm.size),
                  gripper_rmse=math.sqrt(finger.sum()/finger.size))
    result, axes = read(folder / "eval_val.json"), read(folder / "metrics_dim.json")
    require(result["n"] == axes["n"] == 2318 and result["prefix"] == axes["prefix"] == 4
            and result["batch"] == 64 and result["prefix_start"] == 1
            and all(math.isclose(result[k], v, rel_tol=1e-12, abs_tol=1e-14) for k, v in values.items())
            and np.shape(axes["rmse"]) == (8,) and np.allclose(axes["rmse"],
                np.sqrt(square.sum(axis=(0, 1))/(2318*4)), rtol=1e-12, atol=1e-14),
            "validation RMSE mismatch")
    return dict(**values, joint_n=arm.size, joint_sse=float(arm.sum()),
                gripper_n=finger.size, gripper_sse=float(finger.sum()), windows=len(ids))


def evidence(row, seed):
    inputs = row["input_sha256"]
    require(row["noise_seed"] == seed and set(inputs) == {STATE, *IMAGES}
            and all(re.fullmatch("[0-9a-f]{64}", v) for v in inputs.values())
            and set(row["feature_var"]) == set(IMAGES), "worker normalized inputs")
    var = np.array([row["feature_var"][k] for k in IMAGES])
    require(var.shape == (4, 2) and np.isfinite(var).all() and (var >= 0).all(), "worker features")


def probe(folder):
    reference = read(folder / "worker_check.json")
    with np.load(folder / "probe.npz", allow_pickle=False) as data:
        for key, (shape, expected_hash) in RAW_PROBE.items():
            x = data[key]
            dtype = np.float32 if key == "state" else np.uint8
            require(x.shape == shape and x.dtype == dtype and array_sha(x) == expected_hash,
                    "different raw probe " + key)
        expected, draw = data["expected"], data["noise"]
        require(data["episode"].item() == reference["episode"] == 1201007
                and data["t"].tolist() == [r["t"] for r in reference["requests"]] == [0, 4]
                and all(x.shape == (2, 16, 8) and x.dtype == np.float32 and np.isfinite(x).all()
                        for x in (expected, draw)), "invalid probe requests")
    output = []
    for i, r in enumerate(reference["requests"]):
        rng = noise(1201007, r["t"])
        evidence(r["worker"], rng)
        require(r["noise_seed"] == rng and 0 <= r["max_abs"] <= 1e-6*(1+abs(expected[i]).max()),
                "H200 offline/worker mismatch")
        output.append(dict(t=r["t"], noise_seed=rng, noise_sha256=array_sha(draw[i]),
                           input_sha256=r["worker"]["input_sha256"], expected_sha256=array_sha(expected[i]),
                           max_abs=r["max_abs"]))
    return output, expected


def audit(root, seed):
    folder = root / "train" / "recog07" / f"diffusion_s{seed}"
    meta, binding = receipts(folder, seed)
    first = preflight(folder, meta)
    report = dict(**binding, git=meta["git"], initialized_sha256=SEALS[seed], steps=8000,
                  **{k: meta[k] for k in ("initialization_sha256", "config_sha256", "cache_sha256",
                                          "split_sha256", "stats_sha256", "order_sha256")})
    report["training"] = progress(folder, first["loss"])
    report["validation"] = validation(folder)
    report["probe"], expected = probe(folder)
    report["weights"] = weights(folder / "model.safetensors", meta["stats"])
    return report, binding, meta, expected


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True, help="local run root containing train/")
    p.add_argument("--seed", type=int, choices=range(3), help="default checks all three")
    a = p.parse_args()
    seeds = range(3) if a.seed is None else [a.seed]
    reports = [audit(a.root, s)[0] for s in seeds]
    for k in ("initialization_sha256", "order_sha256", "checkpoint_sha256"):
        require(len({r[k] for r in reports}) == len(reports), "repeated " + k)
    for k in ("git", "config_sha256", "cache_sha256", "stats_sha256", "split_sha256"):
        require(len({r[k] for r in reports}) == 1, "inconsistent " + k)
    for i in range(2):
        for k in ("noise_sha256", "input_sha256"):
            require(len({digest(r["probe"][i][k]) for r in reports}) == 1, "changed probe " + k)
    print(json.dumps(dict(task="recog07", policy="diffusion", exports=reports, passed=True,
                          optimizer_and_ema_history_read=False), allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
