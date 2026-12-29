"""Reconcile endpoint training receipts, sample streams and the old deployment evidence."""
from .common import (
    INFER_REV, OLD, TASK, TRAIN_REV, digest, encoded, hex_id, match, parent, read, require, sha, suffix,
)


def deployment(root, mode, seed, model):
    path = root / "control" / f"deploy_{TASK}_{mode}_s{seed}.json"
    if not path.is_file():
        return {}
    proof = read(path)
    match(proof, valid=True, task=TASK, mode=mode, seed=seed,
          checkpoint_sha256=model["checkpoint_sha256"])
    if mode in OLD:
        match(proof, train_revision=TRAIN_REV, revision=INFER_REV, bank_sha256=model["cache_sha256"])
    cases = proof["rows"]
    require({0, 4, 52} <= {v["t"] for v in cases}, "missing deployment checks")
    for row in cases:
        match(row, valid=True, exact_singleton=True)
        require(0 <= row["arm_max_mrad"] <= 5 and 0 <= row["grip_max"] <= .05, "deployment tolerance")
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
    for source in (m, c):
        if "parent_mode" in source:
            match(source, parent_mode=p)
        if "ablation_id" in source and mode not in OLD:
            match(source, ablation_id=mode)
    if mode in OLD:
        match(m, git=TRAIN_REV, architecture="adaptive_v1")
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
