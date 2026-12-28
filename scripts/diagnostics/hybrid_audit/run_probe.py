"""Native, unmodified policy forward evaluation for the read-only Hybrid audit."""
from __future__ import annotations

import argparse
import importlib.util
import os
from pathlib import Path
import socket
import sys
import time

import numpy as np
import torch

from archive import MODES, TAU, arrays, checksum, load, require, save, sha

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT/"scripts"))
sys.path.insert(0, str(ROOT))

from openvitac_fm import ORIG, sample  # noqa: E402
from openvitac_readout import build_readout  # noqa: E402
from train_casr_crossed import bind  # noqa: E402

ROLES = {"features": "B_features", "gradients": "C_gradients"}


def strict_checkpoint(model, rec, weights, data):
    path = weights/rec["root"]/"policy.pt"
    digest = checksum(path, rec["completed"]["sha256"]["policy.pt"])
    m = rec["manifest"]
    ck = torch.load(path, map_location="cpu", weights_only=True)
    require(rec["mode"] == model["casr"].fusion == m["config"]["mode"], "fusion mismatch")
    require(rec["seed"] == m["config"]["seed"], "seed mismatch")
    if "plan" in ck:
        # train_sim_codes.py saves its plan before adding run metadata to the JSON.
        embedded = ck["plan"]
        norm = ck["normalization"]
        if "dataset" in rec:
            meta = dict(git="b72542d58c091687ee591bdcf7b5fb5d9a0fbf34",
                        device="NVIDIA GeForce RTX 5090", torch="2.7.0+cu128",
                        params=sum(p.numel() for p in model.parameters()))
            require(not embedded.keys() & meta.keys(), "non-native SIM-14 plan")
            embedded = {**embedded, **meta}
            norm = norm[rec["dataset"]]
        require(embedded == m, "embedded training manifest differs")
    else:
        require(ck["config"] == m["config"] and ck["code"] == m["source_sha256"], "stale policy")
        if "index_sha256" in m:
            require(ck["features"] == m["feature_sha256"] and ck["index"] == m["index_sha256"],
                    "frozen FR3 features differ")
        else:
            require(ck["feature_sha256"] == m["feature_sha256"] and
                    ck["split_sha256"] == m["split_sha256"], "crossed feature identity differs")
        norm = ck["norm"]
    require(set(norm) == {"cm", "cs", "ym", "ys"}, "incomplete normalization")
    for name, tensor in norm.items():
        require(tensor.dtype == torch.float32, "statistics type")
        np.testing.assert_array_equal(tensor.numpy(), data[name].cpu().numpy())
    for k, ref in model.state_dict().items():
        got = ck["state_dict"][k]
        require(got.dtype == ref.dtype and torch.isfinite(got).all(), f"wrong dtype or nonfinite {k}")
    model.load_state_dict(ck["state_dict"], strict=True)
    model.eval()
    require(model["casr"].fusion == rec["mode"], "loaded another route")
    return digest


def provenance(m):
    for key in ("tacloop/casr.py", "tacloop/video_memory.py", "scripts/openvitac_readout.py",
                "scripts/openvitac_fm.py", "scripts/train_casr_crossed.py",
                "utils/models/flow_net.py", "utils/models/layers.py",
                "policies/dp/models/diffusion/positional_embedding.py"):
        p = ROOT/key if key.startswith(("scripts/", "tacloop/")) else ORIG/"roboverse_learn"/"il"/key
        checksum(p, m["source_sha256"][key])


def read_inputs(folder, device, seed=0):
    meta = load(folder/"ready.json")
    for name, digest in meta["files"].items():
        checksum(folder/name, digest)
    m = load(folder/"models.json")
    checksum(folder/"native.npz", m["native_sha"])
    data = {}
    for name in ("inputs", "features"):
        with np.load(folder/f"{name}.npz", allow_pickle=False) as inp:
            for k in inp.files:
                if k in ("phase", "ids"):
                    continue
                if k.startswith("touch_s"):
                    if k != f"touch_s{seed}":
                        continue
                    data["touch"] = torch.from_numpy(inp[k]).to(device)
                else:
                    data[k] = torch.from_numpy(inp[k]).to(device)
    if "noise_len" in data:
        from train_casr_crossed import eval_noise
        # Use the native CUDA generator and batch shape before selecting first decisions.
        noises = [eval_noise(n, torch.device(device), 0) for n in data["noise_len"].tolist()]
        data["z"] = torch.cat(noises)[data["noise_rows"]]
    require(len(data["y"]) == len(data["touch"]) == len(data["z"]) and
            data["z"].shape == data["y"].shape, "misaligned bank")
    require(tuple(meta["tau"]) == TAU, "unexpected flow grid")
    data["x1"] = (data["y"] - data["ym"])/data["ys"]
    data["c"] = (data["cond"] - data["cm"])/data["cs"]
    if "task_index" in meta:
        from train_sim_codes import augment
        data["c"] = augment(data["c"], meta["task"])
        require(data["c"].shape[1] == 35, "wrong task ID width")
    return data, m["models"]


def velocity(model, data, ix):
    memory = model["memory"].project(data["video"][ix].float())
    return bind(model, "block1", data["touch"][ix].float(), memory)


@torch.no_grad()
def midpoint_trace(model, data, ref, n):
    """Original high-precision setting and first native batch. Never integrate expert interpolants."""
    n = min(n, int(data["nval"]))
    rows = slice(0, n)
    times = []
    queries = []
    inputs = []
    increments = []
    raw = []
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")
    def trace(module, args, result):
        queries.append(result.detach().float().norm(dim=(1, 2)))
    hook = model["casr"].q_vid.register_forward_hook(trace)
    try:
        forward = velocity(model, data, rows)
        def wrapper(x, tau, global_cond):
            v = forward(x, tau, global_cond=global_cond)
            times.append(tau[0])
            inputs.append(x[:len(ref)].clone())
            increments.append(v[:len(ref)].clone())
            return v
        y = sample(wrapper, data["c"][rows], data["z"][rows], 10)
        physical = y*data["ys"] + data["ym"]
        raw = physical[:len(ref)].cpu().numpy()
    finally:
        hook.remove()
        torch.set_float32_matmul_precision(previous)
    ticks = torch.stack(times).cpu().numpy()
    np.testing.assert_allclose(ticks, np.arange(20)/20, rtol=0, atol=1e-7)
    require(len(queries) == 20, "wrong midpoint read count")
    x, v = torch.stack(inputs), torch.stack(increments)
    grid = torch.linspace(0, 1, 11, device=x.device)
    dt = grid.diff()[:, None, None, None]
    left = x[::2]
    gap1 = (left + dt/2*v[::2] - x[1::2]).abs().max().item()
    gap2 = (left + dt*v[1::2] - torch.cat((left[1:], y[None, :len(ref)]))).abs().max().item()
    require(gap1 == 0 and gap2 == 0, "non-midpoint dependency")
    info = dict(steps=10, queries=len(queries), gap_half=gap1, gap_end=gap2,
                time=ticks.tolist(), q_vid_norm=torch.stack(queries).mean(1).cpu().tolist(),
                batch=n, ref=len(ref), precision="high")
    if len(ref):
        delta = abs(raw.astype("d") - ref)
        info.update(max_joint_rad=float(delta[..., :7].max()),
                    max_gripper=float(delta[..., 7].max()), mae=float(delta.mean()))
    return info, raw


def call_probe(probe, model, data, ix, tau):
    c, z, x1 = (data[k][ix] for k in ("c", "z", "x1"))
    times = c.new_full((len(c),), tau)
    x = torch.lerp(z, x1, times[:, None, None])
    out = probe(model, velocity(model, data, ix), x, times, c, x1-z)
    require(out["fm_mse"].shape == (len(ix),), "loss shape")
    require(all(p.grad is None for p in model.parameters()), "probe altered parameter buffers")
    require(not model["net"].transformer_blocks[0]._forward_hooks, "hook leak")
    return out


def run_grid(probe, model, data, ids, batch):
    columns = None
    store = {}
    for it, tau in enumerate(TAU):
        for i, ix in enumerate(ids.split(batch)):
            cols = call_probe(probe, model, data, ix, tau)
            if columns is None:
                columns = sorted(cols)
                for k, v in cols.items():
                    require(v.shape[1:] in ((), (16,)), f"unexpected metric {k}")
                    store[k] = np.empty((len(TAU), len(ids), *v.shape[1:]), dtype="f")
            require(sorted(cols) == columns, "variable metric schema")
            for dim in (1, 2):
                keys = [k for k in columns if cols[k].ndim == dim]
                if not keys:
                    continue
                buf = torch.stack([cols[k] for k in keys]).float().detach().cpu().numpy()
                require(not np.isinf(buf).any(), "infinite diagnostic")
                for key, block in zip(keys, buf):
                    store[key][it, i*batch:i*batch+len(ix)] = block
    require(np.isfinite(store["fm_mse"]).all(), "loss is nonfinite")
    return store


def job(a):
    device = torch.device(a.device)
    torch.manual_seed(491)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    if device.type == "cuda":
        require(torch.cuda.device_count() == 1 and os.environ["CUDA_VISIBLE_DEVICES"] == a.uuid,
                "GPU assignment differs")
        props = torch.cuda.get_device_properties(0)
        require(a.uuid.removeprefix("GPU-") == str(props.uuid).removeprefix("GPU-"), "device UUID")
    fn = HERE/a.role/"probe.py"
    spec = importlib.util.spec_from_file_location("native_audit_probe", fn)
    plugin = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(plugin)
    dest = a.out/ROLES[a.role]/a.label
    identity = dict(launch=sha(__file__), probe=sha(fn), catalog=sha(HERE/"archive.py"),
                    host=socket.gethostname(), uuid=a.uuid, torch=str(torch.__version__),
                    device=str(device) if device.type == "cpu" else props.name, precision="highest",
                    batch=a.batch, tau=list(TAU), role=a.role)
    for task in a.tasks:
        folder = a.out/"shared"/task
        data, records = read_inputs(folder, device)
        ids = (torch.where(data["grad"])[0] if a.role == "gradients" else
               torch.arange(len(data["c"]), device=device))
        if a.smoke:
            ids = torch.where(data["grad"])[0][:4]
        for mode in a.modes:
            model = build_readout(mode, data["c"].shape[1], device)
            for seed in a.seeds:
                key = f"{mode}_s{seed}"
                row = records[key]
                if "dataset" in row and mode == "vision":
                    # The original shared Vision model defines view=none and discards the unused branch.
                    from train_sim_codes import load_view
                    original = {"c": data["c"], "reference": data["touch"]}
                    load_view(None, original, "shared", seed, "none", torch.empty(0, device=device))
                    data["touch"] = original["touch"]
                elif task in ("m02", "sim14") or "dataset" in row:
                    with np.load(folder/"features.npz") as z:
                        data["touch"] = torch.from_numpy(z[f"touch_s{seed}"]).to(device)
                provenance(row["manifest"])
                result = dest/task/(key+".npz")
                receipt = dest/task/(key+".json")
                info = dict(**identity, task=task, key=key, ready=sha(folder/"ready.json"),
                            weights=row["completed"]["sha256"]["policy.pt"], n=len(ids), smoke=a.smoke)
                if receipt.exists():
                    prior = load(receipt)
                    require(all(prior[k] == v for k, v in info.items()), "unmatched resume")
                    checksum(result, prior["sha256"])
                    continue
                start = time.monotonic()
                strict_checkpoint(model, row, a.weights, data)
                if device.type == "cuda":
                    torch.cuda.reset_peak_memory_stats()
                extra = {}
                if "noise_len" in data:
                    import hashlib
                    info["native_noise_sha256"] = hashlib.sha256(data["z"].cpu().numpy().tobytes()).hexdigest()
                if a.role == "features":
                    with np.load(folder/"native.npz") as v:
                        reference = v[key+"_ref"]
                    n = {"m02": 48, "sim14": 12}.get(task, 192 if task.startswith("recog") else 256)
                    trace, extra["replay"] = midpoint_trace(model, data, reference, n)
                    info["midpoint"] = trace
                store = run_grid(plugin.probe, model, data, ids, a.batch)
                arrays(result, rows=ids.cpu().numpy(), tau=np.array(TAU),
                       **extra, **store)
                info.update(seconds=time.monotonic()-start, sha256=sha(result),
                            vram_max_bytes=torch.cuda.max_memory_allocated() if device.type == "cuda" else 0)
                save(receipt, info)
                print(task, key, a.role, len(ids), round(info["seconds"], 2),
                      "fm", round(float(store["fm_mse"].mean()), 7), "bytes", result.stat().st_size, flush=True)
            del model


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--role", required=True, choices=list(ROLES))
    p.add_argument("--label", required=True)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--modes", nargs="+", choices=MODES, default=list(MODES))
    p.add_argument("--seeds", nargs="+", type=int, choices=(0, 1, 2), default=[0, 1, 2])
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--uuid", default="")
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    p.add_argument("--tasks", nargs="+", required=True)
    job(p.parse_args())
