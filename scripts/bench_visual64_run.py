"""One authorized offline GPU process. The controller owns leasing, launch and monitoring."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import re
import sys
import time

import numpy as np
import torch
import transformers

from bench_visual64_checks import check_model, native_check, validate_indices, verify_path
from bench_visual64_common import (CHECKPOINT, CONFIGS, MODE, TASK, TICKS, dump, load_pack,
                                    read, require, schedule, seal, sha, table, tensor_sha, verify)
from bench_visual64_model import StageEvents, predict, split_forward
from tacmind_worker import Worker, noise

PACK_SHA = "3b8e4196aaa099f25188b9c83714fffc1018d13a72905b647ef60f7bbc1cbca4"
CHECK_FILES = {"perf_env.json", "shape_checks.json"}
BATCH_FILES = CHECK_FILES | {"latency_raw.csv", "latency_stages.csv", "memory.json"}
WARMUP = 10


def now():
    return datetime.now(timezone.utc).isoformat()


def validate_host():
    gpu = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    require(re.fullmatch(r"GPU-[a-fA-F0-9]{8}(?:-[a-fA-F0-9]{4}){3}-[a-fA-F0-9]{12}", gpu),
            "controller must expose exactly one leased physical GPU UUID")
    require(re.fullmatch("[a-f0-9]{40}", os.environ.get("CASR_GIT_REVISION","")), "missing deployment SHA")
    require(os.environ.get("HF_HUB_OFFLINE") == "1" and os.environ.get("TACLOOP_JEPA_DIR"),
            "local snapshot required")
    require(torch.cuda.device_count() == 1, "wrong GPU count")
    prop = torch.cuda.get_device_properties(0)
    require("H200" in prop.name and str(prop.uuid).lower().removeprefix("gpu-") == gpu.lower()[4:],
            f"wrong physical GPU {prop.name} {prop.uuid}")


def environment(w, info):
    prop = torch.cuda.get_device_properties(0)
    cuda = torch.backends.cuda
    implementation = w.vm.jepa.config._attn_implementation
    require(implementation == "sdpa", "unexpected V-JEPA attention implementation")
    code = Path(__file__).parent
    sources = {f.name:sha(f) for f in sorted(code.glob("bench_visual64_*.py"))}
    return dict(device=prop.name, uuid=os.environ["CUDA_VISIBLE_DEVICES"], capacity_bytes=prop.total_memory,
                capability=list(torch.cuda.get_device_capability()), torch=str(torch.__version__),
                cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(), python=sys.version,
                numpy=np.__version__, transformers=transformers.__version__, threads=torch.get_num_threads(),
                sdpa=implementation, sdpa_enabled={k:getattr(cuda, k+"_sdp_enabled")()
                    for k in ("flash", "math", "mem_efficient", "cudnn")},
                matmul_precision=torch.get_float32_matmul_precision(), matmul_tf32=cuda.matmul.allow_tf32,
                cudnn_tf32=torch.backends.cudnn.allow_tf32, cudnn_benchmark=torch.backends.cudnn.benchmark,
                cudnn_deterministic=torch.backends.cudnn.deterministic,
                encoder="Worker BF16 autocast, original spatial mean, FP16 spatial storage",
                temporal="identity for T=4, FP32 group mean for T=16/32, FP16 output",
                projection="FP32 + camera/time/space", tactile="AE FP32 -> FP16 -> FP32", fm="FP32",
                jepa=w.video, ae=w.tok, policy=CHECKPOINT, normalized=info["normalization"],
                sensor_sha256=info["archive"]["cache_v1/recog/07/sensor.npz"],
                source_sha256=sources, worker_sources=w.hashes, pack_sha256=PACK_SHA,
                revision=os.environ["CASR_GIT_REVISION"])


def preflight(path):
    stamp = verify(path, CHECK_FILES)
    checks = read(path/"shape_checks.json")
    require(stamp["stage"] == "check" and stamp["pack_sha256"] == PACK_SHA and checks["passed"]
            and [r["t"] for r in checks["rows"]] == list(TICKS)
            and all(r["archive_passed"] and r["native_exact"] and r["native_features_exact"]
                    and r["native_prefix_exact"] and r["split_exact"] for r in checks["rows"]),
            "native R4 preflight missing or failed")
    return read(path/"perf_env.json")["environment"]


def memory_start():
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    return dict(allocated=torch.cuda.memory_allocated(), reserved=torch.cuda.memory_reserved())


def memory_end(resident):
    peaks = dict(allocated=torch.cuda.max_memory_allocated(), reserved=torch.cuda.max_memory_reserved())
    return dict(resident=resident, peak=peaks, increase={k:v-resident[k] for k,v in peaks.items()})


def full_call(w, request):
    e,t,p,_ = request
    torch.cuda.synchronize()
    start = time.perf_counter_ns()
    actions = predict(w,e,t,**p)
    torch.cuda.synchronize()
    end = time.perf_counter_ns()
    require(actions.shape == (16,8) and np.isfinite(actions).all(), "non-finite worker result")
    return (end-start)/1e6


def identifiers(job, sequence, request):
    r = request[3]
    return dict(run_id=job["run_id"], config=job["config"], round=job["round"], attempt=job["attempt"],
                position=job["position"], sequence=sequence, repeat=sequence//20+1, index=sequence%20,
                episode=r["episode"], t=r["t"], noise_sha256=r["noise_sha256"])


def measure(w, requests, out, job, raw, stages, memory):
    require(len(requests) == 20, "expected 20 requests")
    job["phase"] = "cold"
    memory["cold_ms"] = full_call(w, requests[0])
    job["phase"] = "untimed_validation"
    row = verify_path(w, requests[0], job["config"])
    dump(out/"shape_checks.json", dict(rows=[row], passed=True))
    job["phase"] = "warmup"
    events = StageEvents()
    memory["warm_ms"] = [full_call(w, requests[i]) for i in range(WARMUP)]
    job["phase"] = "worker"
    job["worker_start"] = now()
    resident = memory_start()
    for seq,request in enumerate(requests*2):
        ms = full_call(w,request)
        raw.append(dict(**identifiers(job,seq,request), worker_ms=ms))
    memory["worker"] = memory_end(resident)
    job["worker_end"] = now()
    job["phase"] = "stages"
    job["stages_start"] = now()
    resident = memory_start()
    for seq,request in enumerate(requests):
        e,t,p,_ = request
        action = split_forward(w,e,t,p,events.mark)
        times = events.elapsed()
        # The result remains on device, outside the event interval. No D2H in GPU planning.
        del action
        require(all(np.isfinite(v) and v >= 0 for v in times.values()), "invalid CUDA event")
        stages.append(dict(**identifiers(job,seq,request), **times))
    memory["stages"] = memory_end(resident)
    job["stages_end"] = now()
    job["phase"] = "saving"
    dump(out/"memory.json", memory)
    table(out/"latency_raw.csv", raw)
    table(out/"latency_stages.csv", stages)


def execute(a):
    a.out.mkdir(parents=True, exist_ok=False)
    job = dict(stage=a.stage, config=a.config, round=a.round, attempt=a.attempt,
               start=now(), pid=os.getpid(), command=sys.argv, phase="input", pack_sha256=PACK_SHA)
    raw, stages, memory = [], [], {"units":"bytes"}
    try:
        require(sha(a.pack/"complete.json") == PACK_SHA, "unrecognized sealed inputs")
        stamp, requests = load_pack(a.pack, a.stage, a.config)
        job["run_id"] = stamp["run_id"]
        info = read(a.pack/"provenance.json")
        for e,t,p,r in requests:
            validate_indices(r,p,a.config)
            require(tensor_sha(noise(0,TASK,e,t).numpy()) == r["noise_sha256"], "noise mismatch")
        if a.stage == "measure":
            job["position"] = schedule(a.round, a.config)
            expected = preflight(a.checks)
            job["preflight_sha256"] = sha(a.checks/"complete.json")
        job["phase"] = "load"
        require(all(sha(a.root/k) == h for k,h in info["archive"].items()), "archive mismatch")
        validate_host()
        start = time.perf_counter_ns()
        w = Worker(a.root)
        w.load(TASK, MODE)
        torch.cuda.synchronize()
        job["model_load_ms"] = (time.perf_counter_ns()-start)/1e6
        require(w.hashes == info["sources"] and w.video == info["jepa"] and w.tok == info["ae"],
                "model or source drift")
        check_model(w, info)
        env = environment(w, info)
        if a.stage == "check":
            job["phase"] = "native"
            result = native_check(w,requests)
            dump(a.out/"shape_checks.json",result)
            require(result["passed"], "archived output tolerance failed, see shape_checks.json")
        else:
            require(env == expected, "preflight environment changed")
            measure(w, requests, a.out, job, raw, stages, memory)
        job.update(phase="complete", end=now(), worker=len(raw), stages=len(stages))
        dump(a.out/"perf_env.json", dict(job=job, environment=env))
        seal(a.out, CHECK_FILES if a.stage == "check" else BATCH_FILES, **job)
        print("complete", a.stage, a.config, a.round, a.attempt, len(raw), len(stages), flush=True)
    except Exception as ex:
        oom = isinstance(ex, torch.cuda.OutOfMemoryError)
        if oom:
            memory["oom_peak"] = dict(allocated=torch.cuda.max_memory_allocated(),
                                      reserved=torch.cuda.max_memory_reserved())
        dump(a.out/"failure.json", dict(job=job, end=now(), type=type(ex).__name__, reason=str(ex),
                                        oom=oom, partial_raw=raw, partial_stages=stages, memory=memory))
        raise


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="stage", required=True)
    check, batch = sub.add_parser("check"), sub.add_parser("measure")
    for p in (check,batch):
        for name in ("root", "pack", "out"):
            p.add_argument("--"+name, required=True, type=Path)
    check.set_defaults(config="R4", round=0, attempt=1)
    batch.add_argument("--checks", type=Path, required=True)
    batch.add_argument("--config", choices=CONFIGS, required=True)
    batch.add_argument("--round", choices=range(1,5), type=int, required=True)
    batch.add_argument("--attempt", type=int, required=True)
    a = parser.parse_args(argv)
    if a.attempt < 1:
        parser.error("attempt must be a positive integer")
    return a


if __name__ == "__main__":
    execute(parse_args())
