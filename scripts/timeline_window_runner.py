"""Single-node, single-lease controller for the frozen Visual64 timing matrix.

Only an explicit 'execute' launches CUDA processes. 'inspect' just reads NVML.
No idle search, snapshots of training data, frequency changes, or job killing.
"""
from __future__ import annotations

import argparse
import ctypes as c
import datetime as dt
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import time


CONFIGS = ("R4", "L4", "L16", "D32")
PACK = "3b8e4196aaa099f25188b9c83714fffc1018d13a72905b647ef60f7bbc1cbca4"


def require(ok, message):
    if not ok:
        raise ValueError(str(message))


def stamp():
    return dict(utc=dt.datetime.now(dt.timezone.utc).isoformat(), mono_ns=time.monotonic_ns())


def load(p):
    return json.loads(p.read_text())


def digest(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for buf in iter(lambda: f.read(1048576), b""):
            h.update(buf)
    return h.hexdigest()


def publish(p, data):
    """Atomic and never replace a receipt for this task key."""
    tmp = p.with_suffix(f".{os.getpid()}.part")
    with tmp.open("x") as f:
        json.dump(data, f, indent=1, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    try:
        os.link(tmp, p)
    finally:
        tmp.unlink()


def planned():
    for i in range(4):
        for j, cfg in enumerate(CONFIGS[i:] + CONFIGS[:i]):
            yield cfg, i+1, j+1


def checked(folder, cfg, rnd, pos, attempt, rid, revision):
    mark = load(folder/"complete.json")
    fs = {"perf_env.json", "shape_checks.json"}
    if rnd:
        fs.update(("memory.json", "latency_raw.csv", "latency_stages.csv"))
    require(set(mark["sha256"]) == fs and all(digest(folder/k) == mark["sha256"][k] for k in fs),
            "payload set or hash drifted")
    meta = load(folder/"perf_env.json")
    job = meta["job"]
    require(dict(mark, sha256=None) == dict(job, sha256=None), "receipt vs worker")
    expected = dict(stage="measure" if rnd else "check", config=cfg, round=rnd, attempt=attempt,
                    phase="complete", run_id=rid, worker=40 if rnd else 0, stages=20 if rnd else 0,
                    pack_sha256=PACK)
    if rnd:
        expected["position"] = pos
    require(all(job[k] == v for k, v in expected.items()) and
            meta["environment"]["revision"] == revision, "foreign worker job")
    test = load(folder/"shape_checks.json")
    require(test["passed"], "model equivalence")
    if not rnd:
        require([r["t"] for r in test["rows"]] == [0, 31, 63] and
                all(all(r[k] for k in ("archive_passed", "native_exact", "native_features_exact",
                                      "native_prefix_exact", "split_exact")) for r in test["rows"]),
                "native R4 mismatch")
    return digest(folder/"complete.json")


class Processes(c.Structure):
    _fields_ = [("pid", c.c_uint), ("used", c.c_ulonglong), ("gpu", c.c_uint), ("instance", c.c_uint)]


class Memory(c.Structure):
    _fields_ = [(s, c.c_ulonglong) for s in ("total", "free", "used")]


class Usage(c.Structure):
    _fields_ = [("gpu", c.c_uint), ("memory", c.c_uint)]


class NVML:
    """Low-rate sampling from the controller. Raw telemetry remains in RAM per child."""

    def __init__(self, uuid):
        self.lib = c.CDLL("libnvidia-ml.so.1")
        self.dev = c.c_void_p()
        self.call("Init_v2")
        self.call("DeviceGetHandleByUUID", uuid.encode(), c.byref(self.dev))
        self.info = {"gpu": uuid, "host": socket.gethostname()}
        for name, api, args in (("name", "DeviceGetName", (self.dev,)),
                                ("driver", "SystemGetDriverVersion", ())):
            out = c.create_string_buffer(128)
            self.call(api, *args, out, 128)
            self.info[name] = out.value.decode()
        self.info.update(limit_mW=self.num("PowerManagementLimit"),
                         max_sm_mhz=self.num("MaxClockInfo", 1))

    def call(self, fn, *args):
        err = getattr(self.lib, "nvml"+fn)(*args)
        if err:
            raise RuntimeError(f"NVML {fn}={err}")

    def num(self, fn, *args):
        value = c.c_uint()
        self.call("DeviceGet"+fn, self.dev, *args, c.byref(value))
        return value.value

    def tasks(self, kind):
        procs = (Processes*128)()
        n = c.c_uint(len(procs))
        self.call("DeviceGet"+kind+"RunningProcesses_v3", self.dev, c.byref(n), procs)
        return [int(r.pid) for r in procs[:n.value]]

    def sample(self):
        u, m = Usage(), Memory()
        self.call("DeviceGetUtilizationRates", self.dev, c.byref(u))
        self.call("DeviceGetMemoryInfo", self.dev, c.byref(m))
        return dict(**stamp(), temperature_c=self.num("Temperature", 0), power_mw=self.num("PowerUsage"),
                    sm_mhz=self.num("ClockInfo", 1), mem_mhz=self.num("ClockInfo", 2),
                    gpu_pct=u.gpu, memory_pct=u.memory, used_bytes=m.used,
                    compute=self.tasks("Compute"), graphics=self.tasks("Graphics"),
                    load=os.getloadavg()[0])

    def idle(self):
        records = []
        for _ in range(120):
            s = self.sample()
            records.append(s)
            if not s["compute"] and not s["graphics"] and s["gpu_pct"] == 0 and s["used_bytes"] < 2**30:
                return records
            time.sleep(.5)
        raise RuntimeError("GPU not vacant: "+str(records[-1]))


def check_source(base, code, rev):
    manifest = load(base/"meta"/(rev+".json"))
    require(manifest["revision"] == rev and manifest["sources"], "no source stamp")
    for rel, h in manifest["sources"].items():
        require((code/rel).resolve().is_relative_to(code.resolve()) and digest(code/rel) == h, rel)
    require(digest(base/"pack/complete.json") == PACK, "unrecognized pack")


def environment(h, base, code, lease, rev):
    env = dict(os.environ)
    env.update(CUDA_VISIBLE_DEVICES=lease, CUDA_DEVICE_ORDER="PCI_BUS_ID",
               TACLOOP_JEPA_DIR=str(h/"jepa"), CASR_GIT_REVISION=rev, HOME=str(base/"home"),
               HF_HOME=str(base/"home/hf"), HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
               XDG_CACHE_HOME=str(base/"cache"), CUDA_CACHE_PATH=str(base/"cache/cuda"),
               TORCH_HOME=str(base/"cache/torch"), MPLCONFIGDIR=str(base/"cache/mpl"),
               TMPDIR=str(base/"tmp"), PYTHONPATH=str(code), PYTHONDONTWRITEBYTECODE="1",
               OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               TOKENIZERS_PARALLELISM="false", PYTHONNOUSERSITE="1")
    return env


def execute(args, nv, fd):
    h, rev = args.root.resolve(), args.revision
    base = h/args.run_id
    code = Path(__file__).resolve().parents[1]
    require(code.is_relative_to(base), "sources outside isolated run")
    check_source(base, code, rev)
    env = environment(h, base, code, args.uuid, rev)
    control = base/"receipts"/args.ticket
    control.mkdir(parents=True, exist_ok=False)
    records = dict(controller=os.getpid(), start=stamp(), device=nv.info, revision=rev,
                   ticket=args.ticket, run_id=args.run_id, code=str(code))
    publish(control/"lease.json", records)
    check = base/"check"
    valid, failed = [], []
    try:
        for cfg, rnd, pos in [("R4", 0, 0), *planned()]:
            out = base/cfg/f"r{rnd}"/"a1" if rnd else check
            key = f"{cfg}_r{rnd}_a1"
            require(not out.exists(), f"{key} already launched. Reconcile existing evidence first.")
            cmd = [str(h/"worker/bin/python"), "scripts/bench_visual64_run.py",
                   "measure" if rnd else "check", "--root", str(h), "--pack", str(base/"pack"),
                   "--out", str(out)]
            if rnd:
                cmd.extend(["--config", cfg, "--round", str(rnd), "--attempt", "1", "--checks", str(check)])
            job = dict(key=key, round=rnd, config=cfg, position=pos, attempt=1, command=cmd,
                       pre=nv.idle(), start=stamp())
            publish(control/(key+"_claim.json"), job)
            print(job["start"]["utc"], key, "start", flush=True)
            samples, foreign, errors = [], set(), []
            with (control/(key+".log")).open("x") as f:
                p = subprocess.Popen(cmd, cwd=code, stdout=f, stderr=subprocess.STDOUT, env=env,
                                     stdin=subprocess.DEVNULL, pass_fds=(fd,))
                while p.poll() is None:
                    try:
                        s = nv.sample()
                        samples.append(s)
                        foreign.update((set(s["compute"]) | set(s["graphics"])) - {p.pid})
                    except Exception as exc:
                        errors.append(str(exc))
                    try:
                        p.wait(timeout=.25)
                    except subprocess.TimeoutExpired:
                        pass
            job.update(pid=p.pid, end=stamp(), exit_code=p.returncode, samples=samples,
                       errors=errors, foreign=sorted(foreign), post=nv.sample())
            if p.returncode:
                failfile = out/"failure.json"
                oom = bool(failfile.exists() and load(failfile)["oom"])
                job["status"] = "oom" if oom else "failed"
            elif errors or foreign or not any(p.pid in s["compute"] for s in samples):
                job["status"] = "contaminated"
            else:
                job["status"] = "pending_verification"
                try:
                    job["receipt"] = checked(out, cfg, rnd, pos, 1, args.run_id, rev)
                    job["status"] = "verified"
                except Exception as exc:
                    job["error"] = repr(exc)
            publish(control/(key+".json"), job)
            print(job["end"]["utc"], key, job["status"], flush=True)
            if job["status"] == "verified":
                valid.append(key)
            else:
                failed.append(key)
                require(job["status"] == "oom" and rnd, f"stopped on {key} {job['status']}")
        require(len(valid)+len(failed) == 17, "incomplete schedule")
        records["state"] = "done" if not failed else "with_oom"
    finally:
        records.update(end=stamp(), verified=valid, failed=failed, final=nv.sample())
        records.setdefault("state", "interrupted")
        publish(control/"finished.json", records)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["inspect", "execute"])
    p.add_argument("--uuid", required=True)
    p.add_argument("--root", type=Path)
    p.add_argument("--run-id")
    p.add_argument("--ticket")
    p.add_argument("--revision")
    args = p.parse_args()
    require(re.fullmatch(r"GPU-[0-9a-fA-F\-]{36}", args.uuid), "physical UUID needed")
    nv = NVML(args.uuid)
    print(json.dumps(dict(device=nv.info, reading=nv.sample())), flush=True)
    if args.mode == "execute":
        require(args.root and re.fullmatch(r"timeline64_\d{8}_\d{6}", args.run_id or "")
                and re.fullmatch(r"[a-f0-9]{40}", args.revision or "")
                and re.fullmatch(r"[0-9a-z_]+", args.ticket or ""), "invalid controller key")
        lock = args.root/"campaign_locks"/(socket.gethostname()+"_"+args.uuid+".lock")
        with lock.open("a") as f:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            execute(args, nv, f.fileno())
        print("lease released", flush=True)


if __name__ == "__main__":
    main()
