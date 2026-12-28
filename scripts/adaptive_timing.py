"""One process per mode, batch one, on a single GPU leased by the controller.

Use --run RUN --cache CACHE --task recog07 --mode Full --seed 0 --out NEW_DIR.
Inputs are the pinned raw CPU sensor packets in CACHE/TASK/replay.npz. Plan
timing stops when the unmodified physical action block is available on CPU.
No simulator, RPC, feature cache, optimizer or additional policy is involved.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from functools import partial

import numpy as np
import torch

from adaptive_timing_core import Timer, budget_ms, distribution, summarize
from openvitac_fm import sample


PINS = {"recog07": (1201007, (0, 4, 52)), "univtac_grasp_classify": (83, (0, 8, 16))}
MODES = ("V", "D", "SS", "SD", "IS", "Full", "NF", "NH", "DPX", "POS")
ROOT = Path(__file__).resolve().parents[1]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(path.read_text())


def write(path, data):
    tmp = path.with_suffix(".tmp")
    with tmp.open("x") as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.write("\n")
    tmp.rename(path)


def replay(path, task):
    """Read raw observations only. Refuse cached features and unregistered keys."""
    episode, ticks = PINS[task]
    dim = 9 if task == "recog07" else 8
    shapes = dict(state=((3, dim), np.float32), length=((3,), np.int64),
                  rgb=((3, 17, 2, 256, 256, 3), np.uint8),
                  touch=((3, 32, 2, 28, 16), np.uint8))
    with np.load(path, allow_pickle=False) as data:
        ids = data["ids"]
        require(ids.dtype == np.int64 and ids.tolist() == [[episode, t] for t in ticks],
                "unrecognized development replay keys")
        arrays = {k: data[k] for k in shapes}
    for k, (shape, dtype) in shapes.items():
        require(arrays[k].shape == shape and arrays[k].dtype == dtype, f"invalid replay {k}")
    require(np.isfinite(arrays["state"]).all()
            and arrays["length"].tolist() == [min(t, 31) for t in ticks],
            "invalid proprioception or history length")
    return [(episode, t, {k: a[i] for k, a in arrays.items()}) for i, t in enumerate(ticks)]


def sensor_components(worker, api, mode, inputs, features):
    """Use B's actual encoder boundaries and compare each output outside timing."""
    rgb, touch, length = inputs
    current = rgb[:, -1:].expand(-1, 4, -1, -1, -1, -1)
    stages = {"current": partial(api.visual_tokens, worker.vm, current)}
    if mode != "NH":
        require(length.item() > 0, "cannot benchmark history on the first observation")
        stages["past"] = partial(api.visual_tokens, worker.vm, rgb[:, :-1])
    if mode != "V":
        stages["touch"] = partial(api.tactile_tokens, worker.net, worker.rest, worker.scale, touch)
    expected = {"length", *stages}
    if "touch" in stages:
        expected.add("instant")
    require(set(features) == expected, "unexpected active sensor path")
    for name, fn in stages.items():
        keys = ("touch", "instant") if name == "touch" else (name,)
        values = fn() if name == "touch" else (fn(),)
        for k, v in zip(keys, values, strict=True):
            require(v.dtype == torch.float16 and torch.isfinite(v).all()
                    and torch.equal(v, features[k]), "independent encoder mismatch: " + k)
    return stages


def check_output(plan, ref=None):
    for name, shape in (("target", (16, 8)), ("noise", (16, 8)), ("gates", (20, 16, 3))):
        x = plan[name]
        require(isinstance(x, np.ndarray) and x.shape == shape
                and x.dtype == np.float32 and np.isfinite(x).all(), "invalid worker " + name)
        if name == "gates":
            require(np.all((x == -1) | ((x >= 0) & (x <= 1))), "invalid gate values")
        if ref is not None:
            np.testing.assert_array_equal(x, ref[name], err_msg="same-packet " + name + " changed")
    require(np.isfinite(plan["latency_ms"]) and plan["latency_ms"] >= 0, "invalid worker latency")


def key(request):
    episode, t, packed = request
    return dict(episode=episode, t=t, length=int(packed["length"]))


def run_series(timer, name, fn, *, output, warmup, repeats, check=None, deadline=None):
    # Attach before starting so failure.json retains even an interrupted series.
    phases = output[name] = {}
    for phase, count in (("warmup", warmup), ("steady", repeats)):
        rows = phases[phase] = []
        for _ in range(count):
            result, stats = timer.measure(fn)
            rows.append(stats)
            if check is not None:
                check(result)
                stats["worker_ms"] = float(result["latency_ms"])
            del result  # No previous result tensor held at the next memory reset.
    phases["summary"] = summarize(phases["steady"], deadline=deadline)
    if check is not None:
        phases["summary"]["worker_ms"] = distribution([r["worker_ms"] for r in phases["steady"]])


def benchmark(worker, packets, args, cuda, report, start_ns=None):
    """Complete the wall series before setting up or timing any component."""
    timer = Timer(cuda)
    initial = report["initial_plans"] = []
    for request in packets:
        plan, record = timer.measure(worker.plan, *request)
        if not initial and start_ns is not None:
            report["cold_start_ms"] = (time.perf_counter_ns() - start_ns) / 1e6
        check_output(plan)
        initial.append(dict(**key(request), **record, worker_ms=float(plan["latency_ms"]),
                            noise_sha256=hashlib.sha256(plan["noise"].tobytes()).hexdigest(),
                            target_sha256=hashlib.sha256(plan["target"].tobytes()).hexdigest()))
    # The last replay has real history. At t=0 the history encoder may be skipped.
    request = packets[-1]
    reference = {k: plan[k].copy() for k in ("target", "noise", "gates")}
    report["steady_input"] = key(request)
    run_series(timer, "local_plan", partial(worker.plan, *request), output=report,
               warmup=args.warmup, repeats=args.repeats, check=partial(check_output, ref=reference),
               deadline=budget_ms(args.task))
    report["components"] = {}
    components(worker, request[2], reference, args, cuda, report)


@torch.inference_mode()
def components(worker, packed, ref, args, cuda, report):
    import adaptive_policy as policy
    import adaptive_sensors as sensors

    timer = Timer(cuda, events=True)
    stages = report["components"]
    episode, ticks = PINS[args.task]
    noise = policy.keyed_noise(args.task, episode, ticks[-1], draw=0)
    np.testing.assert_array_equal(noise.numpy(), ref["noise"], err_msg="unpaired worker noise")
    series = partial(run_series, timer, output=stages, warmup=args.warmup, repeats=args.repeats)
    device = next(worker.model.parameters()).device
    norm = {k: torch.as_tensor(worker.norm[k], device=device) for k in ("cm", "cs", "ym", "ys")}
    cond = (torch.as_tensor(packed["state"], device=device)[None] - norm["cm"]) / norm["cs"]
    eps = torch.as_tensor(ref["noise"], device=device)[None]
    rgb = torch.as_tensor(packed["rgb"], device=device)[None]
    touch = None if args.mode == "V" else torch.as_tensor(packed["touch"], device=device)[None]
    length = torch.as_tensor(packed["length"], device=device)[None]
    inputs = rgb, touch, length
    encode = partial(sensors.encode, worker.vm, worker.net, worker.rest, worker.scale,
                     *inputs, mode=args.mode)
    features = encode()
    branches = sensor_components(worker, sensors, args.mode, inputs, features)

    def model(features):
        flow = policy.velocity(worker.model, features)
        return sample(flow, cond, eps, 10) * norm["ys"] + norm["ym"]

    def compare(result):
        target = result[0].cpu().numpy().copy()
        if args.task == "univtac_grasp_classify":
            target[:, 7] *= 0.04
        np.testing.assert_array_equal(target, ref["target"], err_msg="worker vs components")

    compare(model(features))
    del features
    for name, fn in branches.items():
        series(name, fn)
    series("sensors", encode)
    features = encode()
    series("model", partial(model, features))
    flow = policy.velocity(worker.model, features)
    calls = []

    def audit(x, tau, global_cond):
        calls.append(tau.detach())
        return flow(x, tau, global_cond=global_cond)

    compare(sample(audit, cond, eps, 10) * norm["ys"] + norm["ym"])
    require(len(calls) == 20, "expected 20 velocity evaluations per plan")
    report["flow_times"] = torch.cat(calls).cpu().tolist()
    del calls
    series("velocity20", partial(sample, flow, cond, eps, 10))


def provenance(args):
    cache = args.cache / args.task
    train = args.run / "train" / args.task / f"{args.mode}_s{args.seed}"
    paths = [cache / k for k in ("complete.json", "sensor.pt", "replay.npz")]
    paths += [train / k for k in ("model.pt", "completed.json")]
    hashes = {p.name: sha(p) for p in paths}
    meta, done = read(cache / "complete.json"), read(train / "completed.json")
    require(meta["task"] == args.task and meta["sensor_sha256"] == hashes["sensor.pt"],
            "sensor identity mismatch")
    require(meta["replay_sha256"] == hashes["replay.npz"], "replay identity mismatch")
    require((done["task"], done["mode"], done["seed"], done["steps"], done["optimizer_steps"])
            == (args.task, args.mode, args.seed, 8000, 8000), "wrong terminal training receipt")
    require(done["sha256"]["model.pt"] == hashes["model.pt"], "checkpoint digest mismatch")
    require(done["cache_sha256"] == hashes["complete.json"]
            and done["split_sha256"] == meta["split_sha256"], "training cache mismatch")
    training = {k: done[k] for k in ("config_hash", "git", "params", "trainable", "stats_sha256")}
    return hashes, training


def sources():
    return {k: sha(ROOT / k) for k in (
        "scripts/adaptive_timing.py", "scripts/adaptive_timing_core.py",
        "scripts/adaptive_infer.py", "scripts/adaptive_policy.py", "scripts/adaptive_sensors.py",
        "scripts/openvitac_fm.py", "scripts/train_casr_crossed.py", "scripts/train_policy.py",
        "scripts/train_tactile_vqvae.py", "scripts/sim_touch_codes.py", "scripts/eval_policy.py",
        "tacloop/adaptive_readout.py", "tacloop/video_memory.py", "tacloop/tactile_tokenizer.py")}


def execute(args):
    require(args.warmup >= 0 and args.repeats > 0, "invalid iteration counts")
    args.out.mkdir(parents=True, exist_ok=False)
    report = dict(task=args.task, mode=args.mode, seed=args.seed, batch=1,
                  warmup=args.warmup, repeats=args.repeats, revision=os.getenv("CASR_GIT_REVISION"),
                  run_id=args.run.name, started_ns=time.time_ns(),
                  scope="Worker.plan: packed CPU pixels/pads/state through CPU action, gates and noise",
                  excluded=["acquisition", "history packing", "RPC", "queue",
                            "serialization", "simulation"],
                  cold_scope="CUDA initialization through first CPU plan, after input verification",
                  components_scope="independent device-resident calls, overlapping scopes, do not add",
                  model_scope="velocity construction, projection, 20 calls and denormalization, no observer",
                  velocity20_scope="10 midpoint steps using a prepared velocity function")
    try:
        report["input_sha256"], report["training"] = provenance(args)
        packets = replay(args.cache / args.task / "replay.npz", args.task)
        report["source_sha256"] = sources()
        report["package_sha256"] = os.getenv("CASR_PACKAGE_SHA256")
        torch.set_float32_matmul_precision("high")
        cuda = torch.cuda
        start = time.perf_counter_ns()
        require(cuda.device_count() == 1, "expose exactly one controller-leased GPU")
        cuda.synchronize()
        report["cuda_init_ms"] = (time.perf_counter_ns() - start) / 1e6
        from adaptive_infer import Worker
        from adaptive_policy import check_backbone, tensor_hashes

        timer = Timer(cuda)
        worker, report["load_sensors"] = timer.measure(
            Worker, args.run, args.task, device="cuda:0", cache=args.cache)
        _, report["load_policy"] = timer.measure(worker.select, args.mode, args.seed)
        check_backbone(worker.model)
        require((worker.model.task, worker.model.mode, worker.model.train_seed)
                == (args.task, args.mode, args.seed), "loaded policy identity mismatch")
        require(not worker.model.training and torch.get_float32_matmul_precision() == "high"
                and not torch.is_autocast_enabled(), "unexpected inference mode or precision")
        training = report["training"]
        params = sum(p.numel() for p in worker.model.parameters())
        require(params == training["params"], "loaded parameter count differs from training")
        benchmark(worker, packets, args, cuda, report, start_ns=start)
        norm = {k: torch.as_tensor(worker.norm[k]) for k in ("cm", "cs", "ym", "ys")}
        require(tensor_hashes(norm) == training["stats_sha256"], "normalization mismatch")
        report["policy_parameters"] = dict(
            total=params, trainable=training["trainable"],
            requires_grad=sum(p.numel() for p in worker.model.parameters() if p.requires_grad))
        prop = cuda.get_device_properties(0)
        uuid = str(getattr(prop, "uuid", "") or os.getenv("CASR_GPU_UUID", ""))
        report["environment"] = dict(device=prop.name,
            uuid_sha256=hashlib.sha256(uuid.encode()).hexdigest() if uuid else None,
            total_bytes=prop.total_memory, torch=str(torch.__version__), cuda=torch.version.cuda,
            cudnn=torch.backends.cudnn.version(), threads=torch.get_num_threads(),
            matmul=torch.get_float32_matmul_precision(), policy_autocast=False,
            python=sys.version.split()[0], numpy=np.__version__)
        require((report["input_sha256"], training) == provenance(args), "inputs changed during timing")
        require(report["source_sha256"] == sources(), "source changed during timing")
        report["ended_ns"] = time.time_ns()
        write(args.out / "timing.json", report)
        write(args.out / "completed.json", dict(task=args.task, mode=args.mode, seed=args.seed,
              timing_sha256=sha(args.out / "timing.json"), checkpoint_sha256=report["input_sha256"]["model.pt"],
              warmup=args.warmup, repeats=args.repeats, steady_input=report["steady_input"],
              cold_start_ms=report["cold_start_ms"], first_plan_ms=report["initial_plans"][0]["wall_ms"],
              load_sensors_ms=report["load_sensors"]["wall_ms"], load_policy_ms=report["load_policy"]["wall_ms"],
              policy_parameters=report["policy_parameters"], local_plan=report["local_plan"]["summary"],
              components={k: v["summary"] for k, v in report["components"].items()}))
    except Exception as exc:
        write(args.out / "failure.json", dict(error=type(exc).__name__, reason=str(exc), partial=report))
        raise
    print(json.dumps(read(args.out / "completed.json"), allow_nan=False))


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("run", "cache", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--task", choices=PINS, required=True)
    p.add_argument("--mode", choices=MODES, required=True)
    p.add_argument("--seed", type=int, choices=(0, 1, 2), default=0)
    p.add_argument("--warmup", type=int, default=20)
    p.add_argument("--repeats", type=int, default=100)
    return p.parse_args(argv)


if __name__ == "__main__":
    execute(parse_args())
