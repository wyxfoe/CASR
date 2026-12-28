"""Trace native arithmetic on the flagged Recog03 decision, or replay original layout batches."""
from __future__ import annotations

import argparse
from pathlib import Path
import hashlib

import numpy as np
import torch

from archive import checksum, load, require, save, sha, table
from run_probe import (build_readout, midpoint_trace, provenance, read_inputs,
                       sample, strict_checkpoint, velocity)


@torch.no_grad()
def numerical_trace(model, data, noise, precision):
    old = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision(precision)
    try:
        flow = velocity(model, data, slice(0, 192))
        trace = []
        def audited(x, tau, global_cond):
            v = flow(x, tau, global_cond=global_cond)
            trace.append(torch.stack((x[0], v[0])).cpu())
            return v
        out = sample(audited, data["c"][:192], noise, 10)
        result = out*data["ys"] + data["ym"]
        require(len(trace) == 20, "expected twenty reads")
        return result.cpu().numpy(), torch.stack(trace).numpy()
    finally:
        torch.set_float32_matmul_precision(old)


def compare_on_record(out, weights, dest):
    from train_tacmind import noise
    d = out/"shared/recog03"
    ck = load(d/"models.json")["models"]["parallel_s1"]
    first = np.load(d/"inputs.npz")["ids"][:192]
    require(first[0].tolist() == [20006, 0], "different outlier")
    path = weights/ck["root"]/"val.npz"
    checksum(path, ck["completed"]["sha256"]["val.npz"])
    with np.load(path) as original:
        np.testing.assert_array_equal(original["ids"][:192], first)
        target = original["native"][3, :192]
    z = torch.stack([noise(3, "recog/03", ep, t) for ep, t in first])
    model = build_readout("parallel", 36, "cpu")
    provenance(ck["manifest"])
    info = dict(policy_sha256=ck["completed"]["sha256"]["policy.pt"], reference_sha256=sha(path),
                noise_sha256=hashlib.sha256(z.numpy().tobytes()).hexdigest(),
                episode=20006, t=0, draw=3, seed=1, batch=192, torch=str(torch.__version__),
                GPU=str(torch.cuda.get_device_properties(0).uuid))
    summaries = {}
    traces = {}
    pred = {}
    for backend, precision in (("cpu", "highest"), ("cuda", "highest"), ("cuda", "high")):
        key = f"{backend}_{precision}"
        data, _ = read_inputs(d, backend)
        model.to(backend)
        strict_checkpoint(model, ck, weights, data)
        y, t = numerical_trace(model, data, z.to(backend), precision)
        diff = abs(y.astype("d") - target)
        arm = diff[..., :7]*1000
        ix = np.unravel_index(arm[0].argmax(), arm[0].shape)
        summaries[key] = dict(max_arm_mrad=float(arm[0].max()),
                              prefix4_max_mrad=float(arm[0, :4].max()), grip_max=float(diff[0, :, 7].max()),
                              step=int(ix[0]+1), axis=int(ix[1]+1),
                              all192_max_arm_mrad=float(arm.max()), all192_max_grip=float(diff[..., 7].max()))
        traces[key] = t.astype("d")
        pred[key] = y[0]
    rows = []
    for a, b in [("cpu_highest", "cuda_high"), ("cpu_highest", "cuda_highest"),
                 ("cuda_highest", "cuda_high")]:
        for i, delta in enumerate(traces[a]-traces[b]):
            rows.append(dict(a=a, b=b, call=i+1, tau=i/20, evaluation="middle" if i%2 else "start",
                             x_diff=np.linalg.norm(delta[0]), v_diff=np.linalg.norm(delta[1]),
                             relative_v=np.linalg.norm(delta[1])/np.linalg.norm(traces[b][i, 1])))
        summaries[a+"__"+b] = dict(max_arm_mrad=float(abs(pred[a][:, :7]-pred[b][:, :7]).max()*1000))
    table(dest/"recog03_calls.csv", rows)
    save(dest/"recog03_replay.json", dict(info=info, summaries=summaries))
    print(summaries, flush=True)


def check_layouts(out, weights, dest):
    from history import historic_paired
    rows = []
    for task in ("sim14", "m02"):
        folder = out/"shared"/task
        for seed in range(3):
            data, records = read_inputs(folder, "cuda", seed)
            for mode in ("vision", "parallel", "query", "hybrid"):
                key = f"{mode}_s{seed}"
                record = records[key]
                provenance(record["manifest"])
                model = build_readout(mode, 32, "cuda")
                strict_checkpoint(model, record, weights, data)
                count = 12 if task == "sim14" else 48
                # All first commands of original layouts. The native draw-0 is unchanged.
                if task == "sim14":
                    p = weights/record["root"]/"val.npz"
                    checksum(p, record["completed"]["sha256"][p.name])
                else:
                    p = weights/"runs/openvitac_20261215/crossed/challenge_1222b/offline01"/(key+".npz")
                    checksum(p, load(p.parent/"complete.json")["arrays"][key])
                with np.load(p) as f:
                    ref = f["native"][0]
                    targets = f["target"]
                np.testing.assert_array_equal(targets, data["y"][:count].cpu().numpy())
                info, replay = midpoint_trace(model, data, ref, count)
                old = historic_paired(ref[None], targets)
                new = historic_paired(replay[None], targets)
                rows.append(dict(task=task, mode=mode, seed=seed, draw=0, batch=count,
                                 uuid=str(torch.cuda.get_device_properties(0).uuid), torch=str(torch.__version__),
                                 z_sha256=hashlib.sha256(data["z"].cpu().numpy().tobytes()).hexdigest(),
                                 max_joint_mrad=1000*info["max_joint_rad"], max_grip=info["max_gripper"],
                                 pair_changes=int(np.sum(old != new)), n=old.size))
                del model
    table(dest/"layouts.csv", rows)


def check_shared(out, weights, dest):
    """Recheck mixed-precision replay on the original shared-task hardware."""
    from train_sim_codes import load_view
    rows = []
    for task in ("weight_classify", "hardness_classify", "pull_drawer"):
        folder = out/"shared"/task
        for seed in range(3):
            data, records = read_inputs(folder, "cuda", seed)
            for mode in ("hybrid", "parallel", "query", "vision"):
                key = f"{mode}_s{seed}"
                record = records[key]
                provenance(record["manifest"])
                model = build_readout(mode, 35, "cuda")
                strict_checkpoint(model, record, weights, data)
                if mode == "vision":
                    original = {"c": data["c"], "reference": data["touch"]}
                    load_view(None, original, "shared", seed, "none", data["c"])
                    data["touch"] = original["touch"]
                with np.load(folder/"native.npz") as ref:
                    info, replay = midpoint_trace(model, data, ref[key+"_ref"], 256)
                rows.append(dict(task=task, mode=mode, seed=seed, draw=0, batch=256,
                                 n=len(replay), uuid=str(torch.cuda.get_device_properties(0).uuid),
                                 torch=str(torch.__version__), max_joint_mrad=1000*info["max_joint_rad"],
                                 max_grip=info["max_gripper"]))
                del model
    table(dest/"shared.csv", rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--dest", type=Path, required=True)
    p.add_argument("--uuid", required=True)
    p.add_argument("--layouts", action="store_true")
    p.add_argument("--shared", action="store_true")
    a = p.parse_args()
    require(torch.cuda.device_count() == 1 and a.uuid.removeprefix("GPU-") ==
            str(torch.cuda.get_device_properties(0).uuid).removeprefix("GPU-"), "locked GPU only")
    torch.set_float32_matmul_precision("highest")
    if a.layouts:
        check_layouts(a.out, a.weights, a.dest)
    if a.shared:
        check_shared(a.out, a.weights, a.dest)
    if not a.layouts and not a.shared:
        compare_on_record(a.out, a.weights, a.dest)


if __name__ == "__main__":
    main()
