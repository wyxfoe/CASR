"""Single-model U1 worker API and offline deployment check. No simulator or transport."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
import torch

from four_policy.uni_vt import train
from train_univtac_vt import example, load_bank, sample_seed
from univtac_vt_data import EXEC, H, NTRAIN, NVAL, ORDER, SPLIT, executed, start
from univtac_vt_protocol import CASES, check_packet, key, seed_for, sha_array
from univtac_vt_worker import check_stats, predict as native_predict
from vt_baselines.common import ARMS, BATCH, KEYS, STEPS, UNI, check, digest, read, sha, write
from vt_baselines.models import IMPLEMENTATION, load_weights, source_hashes

CONFIG_FILES = {
    "act": "e42504c9adc3848e24a817d2ac5f3a38cc865b950c570ee5bf5a92b14cbbbbc7",
    "diffusion": "6f6c01f862e86e71acf326123e0230e2184139444273eb0f10977c29f9be510b",
}
OLD_WEIGHTS = {
    "act": "14ee0c412170df4de25639e89102c7e8d6977c3957a3f9f7dc6af4bbfe2c641a",
    "diffusion": "58050942662777347031b5df813ee65140c65e63a8f33b8a8f3f814e1bdd2d40",
}
ANCHORS = (0, 1, EXEC)


@dataclass(frozen=True)
class Policy:
    net: torch.nn.Module
    method: str
    seed: int
    weight: str
    device: torch.device
    report: dict


def verify_archive(folder, method, seed, bank):
    """CPU-capable receipt checks, including legacy s0. Never builds a network."""
    check(method in ARMS and type(seed) is int and seed in (0, 1, 2), "invalid VT identity")
    stamp = read(folder / "completed.json")
    files = stamp["sha256"]
    check(stamp["steps"] == STEPS and set(files) == set(train.SEALED) |
          {"trained.json", "val.npz", "eval_val.json"}, "incomplete final checkpoint")
    for name, checksum in files.items():
        check(sha(folder / name) == checksum, f"invalid artifact {name}")
    trained = read(folder / "trained.json")
    meta = read(folder / "manifest.json")
    cfg = meta["config"]
    weight = files["model.safetensors"]
    check(trained["steps"] == STEPS and trained["sha256"] == {k: files[k] for k in train.SEALED} and
          meta["order_sha256"] == trained["order_sha256"] == stamp["order_sha256"], "training seal")
    check(meta["task"] == cfg["task"] == UNI and meta["seed"] == cfg["seed"] == seed and
          meta["policy"] == cfg["arm"] == method and meta["params"] == train.PARAMS[method] and
          meta["shared"] == source_hashes() and meta["lerobot"] == IMPLEMENTATION[method] and
          (meta["train"], meta["val"]) == (NTRAIN, NVAL) and meta["data"] == bank["meta"] and
          meta["data_sha256"] == digest(bank["meta"]) == train.DATA and
          meta["config_sha256"] == digest(cfg) and digest(dict(cfg, seed=0)) == train.RECIPES[method] and
          files["config.json"] == CONFIG_FILES[method], "VT model/config/cache identity mismatch")
    order = np.load(folder / "order.npy", allow_pickle=False)
    check(order.shape == (STEPS, BATCH) and order.dtype == np.int64 and order.min() >= 0 and
          order.max() < NTRAIN and train.order_sha(torch.from_numpy(order)) == stamp["order_sha256"],
          "invalid sampled training windows")
    proof = read(folder / "preflight.json")
    ev = proof["evidence"]
    check(train.same_job(proof["manifest"], meta) and ev["updates"] == 0 and ev["batch"] == BATCH and
          all(ev["streams"][k][field] > 0 for k in KEYS for field in
              ("input_var", "feature_var", "feature_grad_l2", "param_grad_l2")), "native preflight")
    if seed == 0:
        check(weight == OLD_WEIGHTS[method] and stamp["order_sha256"] == ORDER, "wrong s0 reference")
    else:
        train.check_proof(proof, meta, torch.from_numpy(order))
        check(meta["entry_sha256"] == sha(train.__file__) and meta["sampler_seed"] == 1000+seed and
              meta["stats_sha256"] == digest(cfg["stats"]) and meta["split_sha256"] == SPLIT and
              meta["final_weights"] == ("ema" if method == "diffusion" else "model") and
              weight not in OLD_WEIGHTS.values() and stamp["order_sha256"] != ORDER,
              "incorrect multi-seed provenance")
    losses = np.load(folder / "losses.npy", allow_pickle=False)
    progress = [json.loads(line) for line in (folder / "progress.jsonl").read_text().splitlines()]
    check(losses.shape == (STEPS,) and np.isfinite(losses).all() and
          [r["step"] for r in progress] == [1, 10, 50, *range(250, STEPS+1, 250)] and
          all(float(losses[r["step"]-1]) == r["loss"] for r in progress), "loss/step mismatch")
    with np.load(folder / "val.npz", allow_pickle=False) as data:
        val = dict(data)
    np.testing.assert_array_equal(val["ids"], bank["ids"][NTRAIN:])
    target = bank["target"][NTRAIN:].cpu().numpy()
    np.testing.assert_array_equal(val["target"], target)
    check(val["predicted"].shape == (NVAL, H, 8) and val["predicted"].dtype == np.float32 and
          np.isfinite(val["predicted"]).all() and int(val["prefix_start"]) == start(method), "validation layout")
    np.testing.assert_array_equal(val["native"], executed(val["predicted"], method))
    labels, pad = target, np.zeros((NVAL, H), bool)
    if start(method):
        past = bank["target"][bank["prev"][NTRAIN:], :1].cpu().numpy()
        labels = np.concatenate([past, target[:, :-1]], axis=1)
        pad[:, 0] = val["ids"][:, 1] == 0
    np.testing.assert_array_equal(val["training_target"], labels)
    np.testing.assert_array_equal(val["pad"], pad)
    np.testing.assert_array_equal(val["noise_seed"], [seed_for(s, t) for s, t in val["ids"]])
    np.testing.assert_array_equal(val["noise_seed"], [sample_seed(UNI, s, t) for s, t in val["ids"]])
    return meta, weight, val


def errors(prediction, reference):
    delta = np.abs(prediction.astype(np.float64) - reference)
    return dict(max_abs=float(delta.max()), joint_mrad=float(delta[..., :7].max()*1000),
                finger_m=float(delta[..., 7].max()*.04),
                passed=bool(np.allclose(prediction, reference, atol=1e-5, rtol=1e-4)))


def check_model(folder, method, seed, cache, device):
    """Replay the archived per-window validation keys, with native one-draw preprocessing."""
    train.key(method, seed)  # s0 is receipt-only
    folder, device = Path(folder), torch.device(device)
    check(device.type == "cuda" and torch.cuda.device_count() == 1, "one controller-leased CUDA device required")
    torch.cuda.set_device(device)
    torch.set_float32_matmul_precision("high")
    bank = load_bank(Path(cache), device)
    meta, weight, val = verify_archive(folder, method, seed, bank)
    import diffusers
    check(str(torch.__version__) == meta["torch"] and diffusers.__version__ == meta["diffusers"],
          "different PyTorch or diffusion runtime")
    net = load_weights(folder, device)
    check_stats(net, bank)
    checks = []
    for i in ANCHORS:
        scene, t = map(int, val["ids"][i])
        check(scene == 83 and t == i, "wrong validation anchor")
        packet = example(bank, method, NTRAIN+i)
        reply = native_predict(net, method, weight, scene, t, **packet, dev=device)
        check(reply["rng"] == int(val["noise_seed"][i]) and (reply["features_var"] > 0).all() and
              np.isfinite(reply["block"]).all(), "native deployment check")
        estimate = reply["block"]
        checks.append(dict(episode=scene, t=t, rng=reply["rng"], raw_sha256=reply["raw_sha"].tobytes().hex(),
                           images_sha256=reply["images_sha"].tobytes().hex(),
                           normalized_sha256=reply["normalized_sha"].tobytes().hex(),
                           reference_sha256=sha_array(val["predicted"][i]).tobytes().hex(),
                           actual_sha256=sha_array(estimate).tobytes().hex(),
                           full=errors(estimate, val["predicted"][i]),
                           prefix=errors(executed(estimate, method), val["native"][i])))
    report = dict(task=UNI, method=method, train_seed=seed, weights_sha256=weight,
                  config_sha256=meta["config_sha256"], data_sha256=meta["data_sha256"],
                  validation_sha256=sha(folder / "val.npz"), training_revision=meta["git"],
                  training_device=meta["device"], deployment_device=torch.cuda.get_device_name(device),
                  worker_sha256=sha(__file__), torch=str(torch.__version__), diffusers=diffusers.__version__,
                  atol=1e-5, rtol=1e-4, checks=checks,
                  passed=all(r[k]["passed"] for r in checks for k in ("full", "prefix")))
    return Policy(net, method, seed, weight, device, report)


def load(folder, method, seed, cache, device="cuda:0"):
    """Return a verified policy, or refuse requests on deployment mismatch."""
    policy = check_model(folder, method, seed, cache, device)
    check(policy.report["passed"], f"U1 validation mismatch: {policy.report['checks']}")
    return policy


def predict(policy, scene, t, raw, images):
    """Return one untouched legacy reply including key. check_reply alone slices and converts to m."""
    train.key(policy.method, policy.seed)
    case = f"{scene}_{policy.method}_tactile"
    check(policy.report["passed"] and case in CASES and isinstance(t, (int, np.integer)), "unverified U1 request")
    request = dict(key=key(case, t), raw=raw, images=images)
    check_packet(request, case, t)
    reply = native_predict(policy.net, policy.method, policy.weight, scene, t, raw, images, policy.device)
    return dict(key=request["key"], **reply)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, required=True)
    p.add_argument("--method", choices=ARMS, required=True)
    p.add_argument("--seed", type=int, choices=(1, 2), required=True)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    check(not args.out.exists(), "refusing to overwrite deployment check")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(3)
    try:
        policy = check_model(args.folder, args.method, args.seed, args.cache, "cuda:0")
    except Exception as exc:
        write(args.out, dict(task=UNI, method=args.method, train_seed=args.seed, passed=False,
                             error=type(exc).__name__, detail=str(exc)))
        raise
    write(args.out, policy.report)
    print(json.dumps(policy.report, allow_nan=False), flush=True)
    check(policy.report["passed"], "deployment output differs from archived H200 validation")


if __name__ == "__main__":
    main()
