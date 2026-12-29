"""Read the actual last fit and its deployment gate, without constructing a model."""
import math

import numpy as np

from ..archive import array_sha
from ..identity import CURRENT, NATIVE_STATS, NEW, OLD, PARAMS, PATHWAYS, TASK, digest, require
from .common import (checksum, hex_id, match, model_spec, parse_json, present, read, route,
                     source_hash, suffix, variant)

PROBES = (0, 250, 1000, 4000, 8000)
INPUTS = ("model.pt", "manifest.json", "train.jsonl", "order.npy", "eval_val.json",
          "predictions.npz", "resume.pt", *(f"probes/step{k}.json" for k in PROBES))
STREAMS = ("order", "noise", "tau")
OPTIMIZER = "AdamW, fused, wd=.01, lr=2e-4, warmup=250, cosine floor .05, clip=1"
PRECISION = "BF16 autocast train, FP32 high validation"


def identity_fields(mode, protocol):
    if mode in NEW:
        return dict(**variant(mode), readout=variant(mode))
    if mode in CURRENT:
        config = protocol["arms"][mode]
        match(config, ablation=mode, parent_mode=model_spec(mode)["parent_mode"], read_second="present",
              instant=False, direct=False, invalid="masked_before_norm_and_after_gate",
              injection="none" if mode == "V_CUR" else "in_query",
              tactile="none" if mode == "V_CUR" else "per_position")
        return dict(ablation_id=mode, parent_mode=config["parent_mode"], readout=config)
    return {}


def checkpoint(path, info, fields):
    import torch

    ck = torch.load(path, map_location="cpu", weights_only=True)
    match(ck, step=8000, **fields, **{k: info[k] for k in (
        "task", "mode", "seed", "config_hash", "git", "cache_sha256", "sensor_sha256",
        "architecture", "source_sha256", "protocol_sha256", "cond_dim")})
    state = ck["state_dict"]
    require(state.keys() == info["init_tensors"].keys()
            and sum(t.numel() for t in state.values()) == info["params"], "checkpoint tensor set")
    require(all(t.dtype == torch.float32 and np.isfinite(t.numpy()).all() for t in state.values()),
            "nonfinite or low-precision checkpoint")
    norm = ck["norm"]
    require({k: tuple(t.shape) for k, t in norm.items()} ==
            {"cm": (9,), "cs": (9,), "ym": (8,), "ys": (8,)}
            and all(t.dtype == torch.float32 for t in norm.values())
            and {k: array_sha(t.numpy()) for k, t in norm.items()} == NATIVE_STATS, "checkpoint statistics")


def training_log(folder, info, receipt):
    records = [parse_json(x) for x in (folder / "train.jsonl").read_bytes().splitlines()]
    scheduled = [1, *range(250, 8001, 250)]
    # An interrupted run can replay logged steps after restoring a prior snapshot.
    seen = []
    for row in records:
        k = row["step"]
        require(type(k) is int and k in scheduled and row["loss"] >= 0 and row["grad"] >= 0,
                "training log")
        expected = 2e-4 * min(k/250, 1) * (.05+.95*(1+math.cos(math.pi*max(0, k-250)/7750))/2)
        require(math.isclose(row["lr"], expected, rel_tol=1e-12), "learning rate")
        if seen and k <= seen[-1]:
            seen = [i for i in seen if i < k]
        seen.append(k)
    require(seen == scheduled, "missing optimizer interval")
    match(receipt["activity"]["8000"], connected=info["params"], n_active=info["params"], no_signal=[])
    for step in PROBES:
        probes = read(folder / f"probes/step{step}.json")
        require(len(probes) == 3, "probe count")
        for probe, tau in zip(probes, (.1, .5, .9)):
            match(probe, mode=info["mode"], step=step, ids=info["probes"],
                  precision="fp32_matmul_high", action_index=list(range(16)))
            require(np.array_equal(probe["tau"], np.full(len(info["probes"]), tau, np.float32)),
                    "probe flow time")
    order = np.load(folder / "order.npy", allow_pickle=False)
    require(order.shape == (8000, 128) and order.dtype == np.int64 and order.min() >= 0
            and order.max() < 20933 and array_sha(order) == receipt["streams"]["order"], "window order")


def validation(folder, reference):
    with np.load(folder / "predictions.npz", allow_pickle=False) as z:
        pred, target, ids = z["pred"], z["target"], z["ids"]
    require(pred.shape == (4, 2318, 16, 8) and target.shape == pred.shape[1:] and ids.shape == (2318, 2)
            and pred.dtype == target.dtype == np.float32 and ids.dtype == np.int64
            and np.isfinite(pred).all() and np.isfinite(target).all(), "validation arrays")
    with np.load(reference / "predictions.npz", allow_pickle=False) as original:
        require(np.array_equal(ids, original["ids"]) and np.array_equal(target, original["target"]),
                "different validation windows or labels")
    metrics = read(folder / "eval_val.json")
    match(metrics, windows=len(ids), draws=4, action_elements=pred.size)
    err = np.square(pred.astype(float)-target)
    require(math.isclose(math.sqrt(err[..., :7].mean())*1000, metrics["joint_rmse_mrad"])
            and math.isclose(math.sqrt(err[..., 7].mean()), metrics["gripper_rmse"]), "validation summary")
    return array_sha(ids), array_sha(target)


def gates(root, manifest, receipt_sha, protocol):
    m, seed = manifest["mode"], manifest["seed"]
    control = root / "control"
    proof = read(control / f"preflight_{TASK}.json", manifest["preflight_sha256"])
    match(proof, task=TASK, protocol_sha256=manifest["protocol_sha256"], git=manifest["git"])
    if m in NEW:
        match(proof, banks=protocol["banks"], package=protocol["source_manifest"])
        match(proof["modes"][m]["stage2"], n_active=manifest["params"])
    else:
        match(proof, cache_sha256=manifest["cache_sha256"])
    match(proof["initial"], **{f"{m}_s{seed}": manifest["init_sha256"]})
    row = proof["modes"][m]
    match(row, n_total=manifest["params"], n_trainable=manifest["params"],
          routes=PATHWAYS[manifest["parent_mode"]].split())
    if seed == 0:
        match(row, init_sha=manifest["init_sha256"])
    gate = control / ("expand_recog07.json" if not seed else f"accepted_s{seed}.json")
    sign = read(gate)
    match(sign, task=TASK, engineering_accepted=True, seed=seed, protocol_sha256=digest(protocol))
    match(sign["pilots"], **{m: receipt_sha})
    if m in NEW:
        require(set(sign["pilots"]) == set(NEW), "wrong engineering group")
    if seed:
        expansion = read(control / "expand_recog07.json")
        match(expansion, task=TASK, engineering_accepted=True, seed=0, protocol_sha256=digest(protocol))
        match(expansion["pilots"], **{m: checksum(root / "train" / suffix(m, 0) / "completed.json")})
    return dict(preflight_sha256=manifest["preflight_sha256"], acceptance_sha256=checksum(gate))


def bounded(value, upper):
    return type(value) in (int, float) and 0 <= value <= upper


def deployment(path, model):
    proof = read(path)
    m, parent = model["mode"], model["parent_mode"]
    match(proof, task=TASK, mode=m, seed=model["seed"], checkpoint_sha256=model["checkpoint_sha256"],
          valid=True, train_revision=model["git"], bank_sha256=model["cache_sha256"])
    ticks = [0, 4, 52]
    require([r["t"] for r in proof["rows"]] == ticks, "deployment replay ticks")
    noises = ("187bffd8681a0ac10f5d22eb7069d459d19d7a4b61eb990e8f900d7873bda907",
              "71f1e70938e4786a9c6c6d555a4612fa9076e251a1d721003d4639e4ea658a86",
              "b63dedc644b86bbf0a2426899e4a94d2e591805558886ac74e64209757caaeca")
    for t, noise, r in zip(ticks, noises, proof["rows"]):
        match(r, t=t, episode=1201007, valid=True, exact_singleton=True, noise=noise)
        hex_id(r["target"])
        require(bounded(r["arm_max_mrad"], 5) and bounded(r["grip_max"], .05), "replay tolerance")
    if m not in OLD:
        spec = variant(m) if m in NEW else dict(ablation_id=m, parent_mode=parent)
        match(proof, **spec, protocol_sha256=model["protocol_sha256"], revision=model["git"])
        fields = ["current", "length"]
        if m in NEW:
            fields.append("past")
        if parent != "V":
            fields.append("touch")
        if parent == "D":
            fields.append("instant")
        mixed = proof["mixed"]
        match(mixed, valid=True, observer_exact=True, calls=20, length=[0, 4, 31], fields=fields,
              keys=[[1201007, t] for t in ticks],
              noise_sha256="2943ec26d5cb52aba82c8975829e095205aa972272c26c75912b8766459818f6")
        for pair in ("raw_vs_stored", "raw_vs_validation", "stored_vs_validation"):
            require(bounded(mixed[pair]["arm_max_rad"], .005) and bounded(mixed[pair]["grip_max"], .05),
                    "mixed replay tolerance")
    return dict(inference_git=hex_id(proof["revision"], 40), deploy_receipt_sha256=checksum(path),
                arm_max_mrad=max(r["arm_max_mrad"] for r in proof["rows"]),
                grip_max=max(r["grip_max"] for r in proof["rows"]))


def fit(root, old, mode, seed, reg, reference):
    folder = root / "train" / suffix(mode, seed)
    parent = model_spec(mode)["parent_mode"]
    prior = old / "train" / suffix(parent, seed)
    receipt = folder / "completed.json"
    done = read(receipt)
    files = done["sha256"]
    require(set(files) == set(INPUTS), "fit manifest file list")
    for name in INPUTS:
        expected = hex_id(files[name])
        if name == "resume.pt" or (name == "model.pt" and mode in OLD):
            if not present(folder / name):
                continue
        checksum(folder / name, expected)
    info = read(folder / "manifest.json", files["manifest.json"])
    n = PARAMS[parent]
    p = reg["protocol"] if reg else {}
    fields = identity_fields(mode, p)
    config = reference["config_hash"] if not reg else reg["fits"][mode, seed]["config_hash"]
    bank = (p["banks"][model_spec(mode)["visual_sampling"]] if mode in NEW else reference["cache_sha256"])
    common = dict(task=TASK, mode=mode, seed=seed, steps=8000, params=n, trainable=n,
                  git=p["training_revision"] if reg else reference["train_revision"],
                  config_hash=config, cache_sha256=bank, split_sha256=reference["split_sha256"],
                  train=20933, val=2318, init_sha256=reference["init_sha256"], stats_sha256=NATIVE_STATS,
                  **fields)
    match(info, **common, batch=128, cond_dim=9, site="block1", observation="native",
          architecture="adaptive_v1", horizon=16, midpoint=10, draws=4,
          optimizer=OPTIMIZER, precision=PRECISION, rng=[seed+j for j in (1000, 2000, 3000)],
          sensor_sha256=reference["sensor_sha256"], probe_steps=list(PROBES), probe_tau=[.1, .5, .9])
    match(done, **common, optimizer_steps=8000, windows=1024000, states=len(info["init_tensors"]),
          streams={k: reference[k+"_digest"] for k in STREAMS})
    require(digest(info["init_tensors"]) == info["init_sha256"]
            and files["order.npy"] == reference["order_sha256"], "unmatched parent fit")
    receipt_hash = checksum(receipt)
    engineering = dict(preflight_sha256=None, acceptance_sha256=None)
    if reg:
        prior_info = read(prior / "manifest.json")
        match(reg["parents"][f"{parent}_s{seed}"], init_tensors=info["init_tensors"], streams=done["streams"],
              checkpoint_sha256=reference["checkpoint_sha256"], completed_sha256=reference["receipt_sha256"],
              manifest_sha256=checksum(prior / "manifest.json"), stats_sha256=NATIVE_STATS,
              train_revision=reference["train_revision"], worker_revision=reference["inference_revision"])
        match(info, run_id=p["run_id"], plan_key=reg["fits"][mode, seed], protocol_sha256=digest(p),
              source_manifest=p["source_manifest"], probes=prior_info["probes"])
        match(done, source_manifest=p["source_manifest"], source_sha256=info["source_sha256"],
              sensor_sha256=info["sensor_sha256"], protocol_sha256=digest(p))
        required = set(prior_info["source_sha256"])
        if mode in NEW:
            required.update(("scripts/casr_st/spec.py", "scripts/casr_st/features/__init__.py",
                             "scripts/casr_st/gates.py", "scripts/adaptive_infer.py",
                             "scripts/casr_st/protocol.py", "scripts/casr_st/replay.py",
                             "scripts/casr_st/short_bank.py", "scripts/adaptive_client.py",
                             "scripts/adaptive_timing.py"))
        require(required <= info["source_sha256"].keys(), "incomplete source map")
        for name, h in info["source_sha256"].items():
            require(source_hash(info["git"], name) == h, f"changed source {name}")
        engineering = gates(root, info, receipt_hash, p)
        checkpoint(folder / "model.pt", info, fields)
    else:
        require(receipt_hash == reference["receipt_sha256"]
                and files["model.pt"] == reference["checkpoint_sha256"], "historical receipt")
    training_log(folder, info, done)
    ids, labels = validation(folder, prior)
    model = dict(**route(mode, seed), **engineering, steps=8000, batch=128, params=n, windows=1024000, git=info["git"],
                 config_hash=config, cache_sha256=bank, split_sha256=info["split_sha256"],
                 sensor_sha256=info["sensor_sha256"], protocol_sha256=info["protocol_sha256"],
                 init_sha256=info["init_sha256"], source_sha256=digest(info["source_sha256"]),
                 manifest_sha256=files["manifest.json"], receipt_sha256=receipt_hash,
                 checkpoint_sha256=files["model.pt"], order_sha256=files["order.npy"],
                 weight_evidence="local_file" if present(folder / "model.pt") else "sealed_reference",
                 resume_sha256=files["resume.pt"], validation_ids_sha256=ids, validation_target_sha256=labels,
                 **{k+"_digest": done["streams"][k] for k in STREAMS},
                 **{"stats_"+k: v for k, v in NATIVE_STATS.items()})
    model.update(deployment(root / "control" / f"deploy_{TASK}_{mode}_s{seed}.json", model))
    if not reg:
        match(model, inference_git=reference["inference_revision"], deploy_receipt_sha256=reference["deployment_sha256"])
    return model
