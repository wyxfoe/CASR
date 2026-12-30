"""Direct temporal Recog 07 renderer. Only consume controller-issued ready.json files."""
from __future__ import annotations

import argparse
from copy import deepcopy
from functools import lru_cache
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

import numpy as np

import adaptive_tac_rollout as native
from adaptive_client import Client
from adaptive_sensors import pack_history
from adaptive_tac_archive import write_plans
from adaptive_tac_scenes import NATIVE_TASK, TASK, registry
from recog07_freeze_report_archive import hexadecimal
from recog07_freeze_rollout_io import FRAME_BYTES, MAX_STEPS, encoded, publish, sha_array, sync_dir
from recog07_freeze_rollout_static import resolve
from tacmind_rollout import PREFIX, checksum, require

from .archive import seal, verify_response
from .contract import (PROVENANCE, RUN, SCENES_SHA256, active, authorize, handshake, identity,
                       indices, output, provenance, read)


def pack(rows, t, key):
    """Check both cameras and both pads against the original 32-step ring before sending."""
    require(len(rows) == min(t+1, 32), "nonconsecutive history")
    expected = indices(t, key["mode"])
    packet = pack_history(rows, visual_sampling=key["visual_sampling"])
    start = t+1-len(rows)
    for name, field in (("rgb", 1), ("touch", 2)):
        ticks = expected[name + "_indices"]
        require(len(packet[name]) == len(ticks) and all(
            np.array_equal(frame, rows[i-start][field]) for frame, i in zip(packet[name], ticks)),
            "packed frames differ from source: " + name)
    require(packet["length"] == expected["length"], "history clock differs from source")
    return packet


class Planner:
    """Limit actual inputs at the socket boundary, independently of the wire codec."""
    def __init__(self, client, key):
        self.client, self.key = client, key
        self.next_t = 0

    def pack(self, rows):
        return pack(rows, self.next_t, self.key)

    def plan(self, t, packed):
        require(t == self.next_t, "unexpected planning step")
        packet = dict(packed)
        if self.key["mode"] == "D_CUR":
            # Only the present camera pair crosses the wire. Full tactile
            # history and the real segment length remain unchanged.
            packet["rgb"] = packed["rgb"][-1:]
        # The native recorder hashes all observed channels. Distinguish that
        # from the tensors actually given to the wire codec, before deduplication.
        self.input_hashes = {k: sha_array(v) for k, v in packet.items()}
        result = verify_response(self.client.plan(t, packet), self.key, t)
        self.next_t += PREFIX
        return result


class Runner(native.Runner):
    """Keep the native 32-state buffer, preprocessing, synchronous calls and four-action prefix."""
    def __init__(self, client, key):
        identity(key)
        planner = Planner(client, key)
        super().__init__(planner, planner.pack, key)

    def select_action(self, observation):
        count = len(self.requests)
        target = super().select_action(observation)
        if len(self.requests) > count:
            request = self.requests[-1]
            request.update(indices(request["t"], self.g["mode"]),
                           wire_sha256=self.client.input_hashes,
                           noise_key=[0, NATIVE_TASK, self.g["scene"], request["t"], "sample"])
        return target


@lru_cache(maxsize=1)
def renderer():
    """Persist the measured board and process-local compatibility identity outside the policy."""
    lease = Path(os.environ["CASR_LEASE"])
    uuid = os.environ["CASR_GPU_UUID"]
    raw = subprocess.check_output(
        ["nvidia-smi", "-i", uuid, "--query-gpu=uuid,name,driver_version", "--format=csv,noheader"],
        text=True, timeout=15)
    device, board, driver = (item.strip() for item in raw.strip().split(","))
    require(device == uuid and board and driver, "renderer identity not found")
    compat = lease / "kit.sha256"
    require(compat.is_file() == (os.environ.get("CASR_KIT51_NATIVE_COMPAT") == "1"),
            "unknown renderer compatibility state")
    return dict(name=board, driver=driver, lease=lease.name, lease_sha256=checksum(lease/"identity"),
                kit51_compat_sha256=checksum(compat) if compat.is_file() else None)


def execute(run, job, app, root, sock, reg, meta, sources, previous):
    signed = authorize(run, job, reg)
    folder = output(run, job)
    for t in (0, 1, 4, 15, 16, 30, 31, 32):
        indices(t, job["mode"])
    folder.parent.mkdir(parents=True, exist_ok=True)
    require(shutil.disk_usage(folder.parent).free >= (MAX_STEPS+1)*FRAME_BYTES + (64 << 20),
            "insufficient space for a full four-stream episode")
    scene = job["scene"]
    layout = next(r for r in reg["scenes"] if r["scene"] == scene)
    schedule = reg["schedules"][layout["group"]]
    began = time.perf_counter()
    with Client(str(sock)) as client:
        reply = client.reset(TASK, job["mode"], job["seed"], scene)
        ready = time.perf_counter()
        ids = handshake(reply, job, signed)
        public = dict(ids, **signed, train_seed=ids["seed"], scene_seed=scene, group=layout["group"])
        runner = Runner(client, public)
        gate = native.Episode(folder, runner)
        rec = native.TimedRecorder(folder, runner)
        # Keep layout and task truth out of the Runner and inference transport.
        key = dict(public, layout=layout, upstream=reg["source"],
                   scenes_sha256=SCENES_SHA256, code_sha256=sources,
                   renderer=renderer(), renderer_revision=os.environ["CASR_GIT_REVISION"],
                   renderer_package_sha256=os.environ["CASR_PACKAGE_SHA256"],
                   dispatched=dict(signed, attempt=job["attempt"], order=job.get("order")))
        rec.info.update(key)
        try:
            native.evaluate_one(app, root, gate, rec, deepcopy(meta), schedule)
            require(gate.initialized and rec.started, "missing reset or observation hook")
        except BaseException as exc:
            rec.gap("execution", exc)
            raise
        finally:
            if gate.created:
                ended = time.perf_counter()
                rec.passive("finalize", rec.close)
                rec.passive("plans", write_plans, folder, runner.plans)
                timing = rec.durations(began, ready, gate.entered, ended)
                receipt = seal(folder, key, rec.gaps.values(), timing=timing, began=began, previous=previous)
                print("SCENE_RECEIPT", folder, receipt["official_valid"], receipt["archive_complete"],
                      receipt["success"], receipt["steps"], receipt["gaps"], flush=True)
    require(gate.created and receipt["archive_complete"], "incomplete archive, reconcile the original verdict")
    return receipt


def consume(run, directory, execute_job):
    """A single outstanding job. On faults leave active.json for controller reconciliation."""
    require(RUN.fullmatch(run.name) and directory.parent == run and re.fullmatch(r"queue_[A-Za-z0-9_-]+", directory.name)
            and directory.resolve(strict=True) == directory, "invalid queue")
    ready, active, done, stop = (directory / name for name in ("ready.json", "active.json", "done.json", "STOP"))
    require(not os.path.lexists(active), "prior active.json requires reconciliation")
    seen = set()
    print("TAC_READY", directory, flush=True)
    while not os.path.lexists(stop):
        if os.path.lexists(done) or not os.path.lexists(ready):
            time.sleep(.1)
            continue
        require(ready.is_file() and not ready.is_symlink() and not os.path.lexists(active),
                "invalid queue state")
        # No replacement even if a stale claim appears concurrently.
        os.link(ready, active, follow_symlinks=False)
        ready.unlink()
        sync_dir(directory)
        job, folder = {}, None
        try:
            job = read(active)
            folder = output(run, job)
            token = (job["mode"], job["seed"], job["scene"])
            require(token not in seen, "already consumed logical key")
            seen.add(token)
            receipt = execute_job(job)
            identity(receipt, job)
            signed = provenance(receipt)
            require(all(signed[k] == job[k] for k in PROVENANCE if k in job)
                    and receipt["dispatched"] == dict(signed, attempt=job["attempt"], order=job.get("order"))
                    and encoded(read(folder / "completed.json")) == encoded(receipt),
                    "receipt differs from assignment or sealed evidence")
            require(receipt["official_valid"] is receipt["archive_complete"] is True
                    and type(receipt["success"]) is bool, "incomplete terminal")
            publish(done, dict(ok=True, out=str(folder), **receipt))
        except BaseException as exc:
            error = dict(ok=False, job=job, error=f"{type(exc).__name__}: {exc}")
            if folder is not None:
                error.update(out=str(folder), results_present=(folder / "results.json").is_file())
                for name in ("completed.json", "failed.json"):
                    if (folder / name).is_file():
                        try:
                            captured = read(folder / name)
                            identity(captured, job)
                            error = dict(captured, **error)
                        except (OSError, KeyError, ValueError, TypeError) as bad:
                            error["receipt_error"] = str(bad)
                        break
            publish(done, error)
            raise
        active.unlink()
        sync_dir(directory)


def source_hashes():
    code = Path(__file__).resolve().parents[2]
    names = ("adaptive_tac_rollout", "adaptive_tac_scenes", "adaptive_tac_archive", "adaptive_client",
             "adaptive_sensors", "adaptive_plan", "eval_tacmind", "tacmind_rollout", "tacmind_observer",
             "openvitac_transfer", "recog07_freeze_common", "recog07_freeze_dispatch",
             "recog07_freeze_rollout_io", "recog07_freeze_rollout_observer",
             "recog07_freeze_rollout_archive", "recog07_freeze_rollout_static", "recog07_freeze_report_archive")
    files = {k: checksum(code / (k+".py")) for k in names}
    for subdir in ("casr_st", "casr_st/features", "casr_st/rollout",
                   "casr_direct_temporal", "casr_direct_temporal/sim"):
        for path in sorted((code / subdir).glob("*")):
            if path.suffix in (".py", ".sh"):
                files[str(path.relative_to(code))] = checksum(path)
    return files


def verify_renderer(leased):
    """After Kit starts, check the actual process before consuming any assignment."""
    rows = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid,gpu_uuid", "--format=csv,noheader,nounits"],
        text=True, timeout=15)
    devices = {uuid.strip() for pid, uuid in (line.split(",", 1) for line in rows.splitlines() if "," in line)
               if pid.strip() == str(os.getpid())}
    require(devices == {leased}, "rendering process missing or outside its UUID lease")
    print("TAC_RENDER_DEVICE", os.getpid(), leased, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for name in ("root", "socket", "queue"):
        parser.add_argument("--"+name, type=Path, required=True)
    args = parser.parse_args()
    active()
    run = Path(os.environ["CASR_RUN"])
    root = args.root.resolve(strict=True)
    require(run.resolve(strict=True) == run and RUN.fullmatch(run.name)
            and root == Path(os.environ["CASR_BASE"]).resolve(strict=True)
            and args.socket.parent == args.queue.parent == run and args.socket.is_socket()
            and not args.socket.is_symlink() and args.queue.resolve(strict=True) == args.queue
            and Path(os.environ["CASR_LEASE"]).is_dir()
            and os.environ["CASR_GPU_UUID"].startswith("GPU-")
            and os.environ["CUDA_VISIBLE_DEVICES"] == os.environ["CASR_GPU_UUID"]
            and hexadecimal(os.environ["CASR_GIT_REVISION"], 40)
            and hexadecimal(os.environ["CASR_PACKAGE_SHA256"])
            and Path(__file__).resolve().parents[3] == run / "src" / os.environ["CASR_GIT_REVISION"],
            "use the leased renderer entry point")
    sys.argv[1:] = []
    reg = registry(root)
    meta, t1 = resolve(root)
    require(t1 == reg["schedules"]["T1"], "catalog and recording schedules differ")
    sources = source_hashes()
    print("TAC_PREFLIGHT", reg["source"], reg["schedules"], sources, flush=True)
    from benchmark.backends.gsmini.execution import load_app_launcher, simulation_app

    launcher = load_app_launcher()
    parser = argparse.ArgumentParser(allow_abbrev=False)
    launcher.add_app_launcher_args(parser)
    opts = parser.parse_args(["--headless", "--device", "cuda:0", "--enable_cameras", "--kit_args",
                              "--/rtx/hydra/geometrystreaming/enabled=false --/crashreporter/enabled=false"])
    with simulation_app(launcher(opts)) as app:
        verify_renderer(os.environ["CASR_GPU_UUID"])
        print("TAC_RENDERER", renderer(), flush=True)
        previous = {}

        def one(job):
            return execute(run, job, app, root, args.socket, reg, meta, sources, previous)

        consume(run, args.queue, one)


if __name__ == "__main__":
    main()
