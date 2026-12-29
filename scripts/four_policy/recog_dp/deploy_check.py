"""Verify two archived validation requests on the deployment device, without a simulator."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from vt_baselines.common import read, sha

from .model import array_sha
from .protocol import H, ORDERS, PREFIX, PROBE, RAW, SENSORS, STEPS, TICKS, check, sample_seed
from .worker import check_manifest, predict, restore

# The compact check does not require the validation bank, original recordings or recovery state.
REQUIRED = ("manifest.json", "config.json", "model.safetensors", "worker_check.json", "probe.npz")


def errors(expected, actual):
    check(expected.shape == actual.shape == (H, 8) and expected.dtype == actual.dtype == np.float32
          and np.isfinite(expected).all() and np.isfinite(actual).all(), "invalid transferred prediction")
    delta = actual.astype("d") - expected
    result = {}
    for name, d in (("full", delta), ("prefix", delta[1:1+PREFIX])):
        result[name] = dict(max_abs=float(abs(d).max()), joint_max_mrad=float(abs(d[:, :7]).max()*1000),
                            gripper_max_abs=float(abs(d[:, 7]).max()),
                            max_abs_per_axis=abs(d).max(axis=0).tolist())
    # Preserve the native Recog worker's tolerance and also report the historical physical comparison.
    result.update(exact=bool(np.array_equal(actual, expected)),
                  native_close=bool(np.allclose(actual, expected, rtol=1e-5, atol=2e-5)),
                  physical_close=result["full"]["joint_max_mrad"] <= 5
                  and result["full"]["gripper_max_abs"] <= .05,
                  expected=expected.tolist(), actual=actual.tolist(), delta=delta.tolist())
    return result


def verify_files(folder, seed, expected_sha256):
    stamp = read(folder / "completed.json")
    check(type(seed) is int and seed in range(3) and folder.name == f"diffusion_s{seed}"
          and stamp["steps"] == STEPS and stamp["seed"] == seed and stamp["weights"] == "final_ema"
          and stamp["order_sha256"] == ORDERS[seed], "ineligible model or wrong seed")
    for name in REQUIRED:
        path = folder / name
        check(not path.is_symlink() and sha(path) == stamp["sha256"][name], "invalid " + name)
    check(stamp["sha256"]["model.safetensors"] == expected_sha256, "unexpected deployment weight")
    meta = read(folder / "manifest.json")
    check_manifest(meta, seed)
    return meta


def replay(model, probe, reference, result):
    check(probe["episode"].item() == reference["episode"] == PROBE
          and probe["t"].tolist() == [r["t"] for r in reference["requests"]] == list(TICKS)
          and probe["expected"].shape == probe["noise"].shape == (len(TICKS), H, 8)
          and probe["state"].shape == (max(TICKS)+1, 9)
          and all(probe[k].shape == (max(TICKS)+1, *shape) for k, shape in zip(SENSORS, RAW, strict=True)),
          "unregistered deployment probe")
    for i, old in enumerate(reference["requests"]):
        t = old["t"]
        seed = sample_seed(PROBE, t)
        check(seed == old["noise_seed"] == old["worker"]["noise_seed"], "reference RNG mismatch")
        ix = [max(0, t-1), t]
        evidence, calls = {}, []

        def capture(_, args):
            # Observe the real initial DDIM input without drawing a second sample.
            calls.append(args[0].detach().clone() if not calls else None)

        hook = model.diffusion.unet.register_forward_pre_hook(capture)
        try:
            actual = predict(model, probe["state"][ix], {k: probe[k][ix] for k in SENSORS},
                             seed, evidence=evidence)
        finally:
            hook.remove()
        check(len(calls) == 20, "not one native DDIM20 request")
        draw = calls[0][0].cpu().numpy()
        item = errors(probe["expected"][i], actual)
        item.update(t=t, indices=ix, noise_seed=seed, noise_sha256=array_sha(draw),
                    noise_equal=bool(np.array_equal(draw, probe["noise"][i])),
                    inputs_equal=evidence["input_sha256"] == old["worker"]["input_sha256"],
                    evidence=evidence, source_offline_vs_worker_max_abs=old["max_abs"])
        result["requests"].append(item)
    return all(r["native_close"] and r["noise_equal"] and r["inputs_equal"] for r in result["requests"])


def run(folder, seed, weight_sha256, out, device):
    check(not out.exists(), "refusing to overwrite a previous check")
    out.parent.mkdir(parents=True, exist_ok=True)
    result = dict(task="recog07", policy="diffusion", train_seed=seed, episode=PROBE,
                  weights_sha256=weight_sha256, device=str(device), torch=str(torch.__version__),
                  native_rtol=1e-5, native_atol=2e-5, passed=False, requests=[])
    try:
        torch.set_float32_matmul_precision("high")
        meta = verify_files(folder, seed, weight_sha256)
        result.update(training_device=meta["device"], training_git=meta["git"],
                      completed_sha256=sha(folder / "completed.json"), check_source_sha256=sha(__file__),
                      deployment_device=torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu")
        model = restore(folder / "model.safetensors", meta, device)
        with np.load(folder / "probe.npz", allow_pickle=False) as z:
            result["passed"] = replay(model, dict(z), read(folder / "worker_check.json"), result)
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        with out.open("x") as fp:
            json.dump(result, fp, indent=2, allow_nan=False)
            fp.write("\n")
        print("DEPLOY_CHECK", result["passed"], out, flush=True)
    check(result["passed"], "deployment mismatch, inspect saved errors")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, required=True)
    p.add_argument("--seed", type=int, choices=range(3), required=True)
    p.add_argument("--sha256", required=True, help="expected EMA SHA256 from the master")
    p.add_argument("--out", type=Path, required=True, help="new per-attempt JSON receipt")
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()
    run(args.folder, args.seed, args.sha256, args.out, torch.device(args.device))


if __name__ == "__main__":
    main()
