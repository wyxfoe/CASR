"""Reconcile endpoint training receipts, sample streams and deployment evidence."""
import numpy as np

from .common import (
    INFER_REV, OLD, TASK, TRAIN_REV, digest, encoded, hex_id, match, parent, read, require, sha, suffix,
)
from .trace import noise_bytes


def readout(mode):
    """Independent semantic contract. V and NF have no direct or instantaneous branch."""
    tactile = ("none" if parent(mode) == "V" else
               "block_mean_query" if mode == "NF_SHARED" else "per_position")
    injection = ("none" if parent(mode) == "V" else
                 "after_read" if mode == "NF_POST" else "in_query")
    return dict(ablation=mode, parent_mode=parent(mode), direct=False, instant=False,
                invalid="masked_before_norm_and_after_gate", tactile=tactile, injection=injection,
                read_second="present" if mode in ("V_CUR", "NF_CUR") else "strict_past")


def check_weight(path, manifest):
    """Read the already hashed file as data only. Never instantiate or run a policy."""
    import torch

    ck = torch.load(path, weights_only=True, map_location="cpu")
    fields = ["task", "mode", "seed", "config_hash", "git", "cache_sha256", "sensor_sha256",
              "architecture", "source_sha256", "protocol_sha256", "cond_dim"]
    if manifest["mode"] not in OLD:
        fields.extend(["parent_mode", "ablation_id", "readout"])
    match(ck, step=8000, **{k: manifest[k] for k in fields})
    tensors = ck["state_dict"]
    require(tensors.keys() == manifest["init_tensors"].keys(), "wrong parameter names")
    require(sum(t.numel() for t in tensors.values()) == manifest["params"], "wrong tensor count")
    require(all(np.isfinite(t.numpy()).all() for t in tensors.values()), "nonfinite endpoint")
    stats = {k: digest(v.contiguous().numpy().tobytes()) for k, v in ck["norm"].items()}
    require(stats == manifest["stats_sha256"], "weight normalization")


def deployment(root, mode, seed, model):
    path = root / "control" / f"deploy_{TASK}_{mode}_s{seed}.json"
    if not path.is_file():
        return {}
    proof = read(path)
    match(proof, valid=True, task=TASK, mode=mode, seed=seed,
          train_revision=model["git"], bank_sha256=model["cache_sha256"],
          checkpoint_sha256=model["checkpoint_sha256"])
    if mode in OLD:
        match(proof, train_revision=TRAIN_REV, revision=INFER_REV)
    cases = proof["rows"]
    require({0, 4, 52} <= {v["t"] for v in cases}, "missing deployment checks")
    noises = []
    for row in cases:
        noises.append(noise_bytes(row["episode"], row["t"]))
        match(row, valid=True, exact_singleton=True, noise=digest(noises[-1]))
        require(0 <= row["arm_max_mrad"] <= 5 and 0 <= row["grip_max"] <= .05, "deployment tolerance")
    if mode not in OLD:
        match(proof, parent_mode=parent(mode), ablation_id=mode, protocol_sha256=model["protocol_sha256"])
        fields = ["current", "length"]
        if mode in ("NF_POST", "NF_SHARED"):
            fields.append("past")
        if parent(mode) == "NF":
            fields.append("touch")
        mixed = proof["mixed"]
        match(mixed, valid=True, observer_exact=True, calls=20, fields=fields,
              keys=[[r["episode"], r["t"]] for r in cases], length=[min(31, r["t"]) for r in cases],
              noise_sha256=digest(b"".join(noises)))
        for pair in ("raw_vs_stored", "raw_vs_validation", "stored_vs_validation"):
            errors = mixed[pair]
            require(0 <= errors["arm_max_rad"] <= .005 and 0 <= errors["grip_max"] <= .05,
                    f"mixed batch tolerance {pair}")
    return dict(deploy_receipt_sha256=sha(path), inference_git=hex_id(proof["revision"], 40))


def training(root, mode, seed):
    folder = root / "train" / suffix(mode, seed)
    receipt = folder / "completed.json"
    if not receipt.is_file():
        return None
    c = read(receipt)
    hashes = c["sha256"]
    m = read(folder / "manifest.json", hex_id(hashes["manifest.json"]))
    p = parent(mode)
    size = 23_203_977 if p == "V" else 24_124_170
    expected = dict(task=TASK, mode=mode, seed=seed, steps=8000, train=20933, val=2318,
                    params=size, trainable=size)
    match(c, **expected, optimizer_steps=8000)
    match(m, **expected, batch=128, rng=[seed + x for x in (1000, 2000, 3000)])
    for field, expected_value in (("site", "block1"), ("cond_dim", 9), ("midpoint", 10),
                                  ("draws", 4), ("horizon", 16)):
        if field in m:
            match(m, **{field: expected_value})
    if mode in OLD:
        match(m, git=TRAIN_REV, architecture="adaptive_v1")
    else:
        for source in (m, c):
            match(source, parent_mode=p, ablation_id=mode, readout=readout(mode))
        match(m, run_id=root.name, architecture="adaptive_v1")
        match(c, **{k: m[k] for k in ("sensor_sha256", "source_manifest", "source_sha256", "protocol_sha256")})
    if "activity" in c:
        match(c["activity"]["8000"], connected=size, n_active=size, no_signal=[])
    if "windows" in c:
        match(c, windows=8000 * 128)
    match(c, **{k: m[k] for k in ("git", "config_hash", "cache_sha256", "init_sha256",
                                   "stats_sha256", "split_sha256")})
    require(digest(encoded(m["init_tensors"])) == m["init_sha256"], "initial tensor digest")
    for name in ("order.npy", "model.pt"):
        if (folder / name).is_file():
            require(sha(folder / name) == hashes[name], f"changed {name}")
    if (folder / "model.pt").is_file():
        check_weight(folder / "model.pt", m)
    if (folder / "order.npy").is_file():
        order = np.load(folder / "order.npy", allow_pickle=False)
        require(order.shape == (8000, 128) and order.dtype == np.int64 and
                order.min() >= 0 and order.max() < 20933 and
                digest(order.tobytes()) == c["streams"]["order"], "order array mismatch")
    model = dict(task=TASK, mode=mode, seed=seed, parent_mode=p, steps=8000, batch=128, params=size,
                 git=hex_id(m["git"], 40), receipt_sha256=sha(receipt),
                 checkpoint_sha256=hex_id(hashes["model.pt"]), manifest_sha256=hashes["manifest.json"],
                 weight_evidence="local_file" if (folder / "model.pt").is_file() else "receipt",
                 order_sha256=hex_id(hashes["order.npy"]), source_sha256=hex_id(m["source_manifest"]))
    for field in ("config_hash", "cache_sha256", "init_sha256", "split_sha256", "sensor_sha256",
                  "protocol_sha256"):
        model[field] = hex_id(m[field])
    for k in ("cm", "cs", "ym", "ys"):
        model["stats_" + k] = hex_id(m["stats_sha256"][k])
    for k in ("order", "noise", "tau"):
        model[k + "_digest"] = hex_id(c["streams"][k])
    model.update(deployment(root, mode, seed, model))
    return model


def check_training(models):
    seen = set()
    for (mode, seed), row in models.items():
        require(row["checkpoint_sha256"] not in seen, "reused checkpoint for distinct keys")
        seen.add(row["checkpoint_sha256"])
        require((parent(mode), seed) in models, f"missing {parent(mode)} s{seed} parent evidence")
        ref = models[parent(mode), seed]
        for field in ("split_sha256", "cache_sha256", "sensor_sha256", "init_sha256", "stats_cm",
                      "stats_cs", "stats_ym", "stats_ys", "order_sha256", "order_digest",
                      "noise_digest", "tau_digest"):
            require(ref[field] == row[field], f"{mode} s{seed} parent mismatch {field}")
