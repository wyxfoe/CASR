"""One resident Recog 07 renderer. Only consume controller-issued ready.json files."""
from __future__ import annotations

import argparse
from copy import deepcopy
import os
from pathlib import Path
import re
import shutil
import sys
import time

import adaptive_tac_rollout as native
from adaptive_client import Client
from adaptive_sensors import pack_history
from adaptive_tac_archive import write_plans
from adaptive_tac_scenes import NATIVE_TASK, TASK, registry
from recog07_freeze_report_archive import parse
from recog07_freeze_rollout_io import FRAME_BYTES, MAX_STEPS, publish, sha_array, sync_dir
from recog07_freeze_rollout_static import resolve
from tacmind_rollout import checksum, read, require

from .archive import seal, verify_response
from .contract import CURRENT, SCENES_SHA256, authorize, identity, indices, output


class Planner:
    """Limit actual inputs at the socket boundary, independently of the wire codec."""
    def __init__(self, client, key):
        self.client, self.key = client, key

    def plan(self, t, packed):
        mode = self.key["mode"]
        packet = dict(packed)
        if mode in CURRENT:
            packet["rgb"] = packet["rgb"][-1:]
        if mode == "V_CUR":
            del packet["touch"]
        # The native recorder hashes all observed channels. Distinguish that
        # from the tensors actually given to the wire codec, before deduplication.
        self.input_hashes = {k: sha_array(v) for k, v in packet.items()}
        return verify_response(self.client.plan(t, packet), self.key, t)


class Runner(native.Runner):
    """Keep the native 32-state buffer, preprocessing, synchronous calls and four-action prefix."""
    def __init__(self, client, key):
        def pack(rows):
            if key["mode"] in CURRENT:
                # Replace before gathering. Keep the true history clock and pad timeline.
                current = rows[-1][1]
                rows = [(state, current, pads) for state, _, pads in rows]
            return pack_history(rows)

        super().__init__(Planner(client, key), pack, key)

    def select_action(self, observation):
        count = len(self.requests)
        target = super().select_action(observation)
        if len(self.requests) > count:
            request = self.requests[-1]
            request.update(indices(request["t"], self.g["mode"]),
                           wire_sha256=self.client.input_hashes,
                           noise_key=[0, NATIVE_TASK, self.g["scene"], request["t"], "sample"])
        return target


def execute(run, job, app, root, sock, reg, meta, sources, previous):
    provenance = authorize(run, job, reg)
    folder = output(run, job)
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
        ids = identity(reply, job)
        require(all(reply.get(k, v) == v for k, v in provenance.items() if k != "config_hash")
                and reply.get("bank_sha256", job["cache_sha256"]) == job["cache_sha256"],
                "worker provenance mismatch")
        public = dict(**ids, train_seed=ids["seed"], scene_seed=scene, group=layout["group"],
                      ablation_id=ids["mode"], parent_mode=job["parent_mode"])
        runner = Runner(client, public)
        gate = native.Episode(folder, runner)
        rec = native.TimedRecorder(folder, runner)
        # Keep layout and task truth out of the Runner and inference transport.
        key = dict(public, **provenance, layout=layout, upstream=reg["source"],
                   scenes_sha256=SCENES_SHA256, code_sha256=sources,
                   renderer_revision=os.environ["CASR_GIT_REVISION"],
                   dispatched=dict(provenance, attempt=job["attempt"], order=job.get("order")))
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
    require(directory.parent == run and re.fullmatch(r"queue_[A-Za-z0-9_-]+", directory.name)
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
            job = parse(active.read_bytes())
            folder = output(run, job)
            token = (job["mode"], job["seed"], job["scene"])
            require(token not in seen, "already consumed logical key")
            seen.add(token)
            receipt = execute_job(job)
            identity(receipt, job)
            require(receipt["official_valid"] is receipt["archive_complete"] is True
                    and type(receipt["success"]) is bool, "incomplete terminal")
            publish(done, dict(ok=True, out=str(folder), **receipt))
        except BaseException as exc:
            error = dict(ok=False, job=job, error=f"{type(exc).__name__}: {exc}")
            if folder is not None:
                error.update(out=str(folder), results_present=(folder / "results.json").is_file())
                for name in ("completed.json", "failed.json"):
                    if (folder / name).is_file():
                        error.update(read(folder / name))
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
    for path in sorted(Path(__file__).resolve().parent.iterdir()):
        if path.suffix in (".py", ".sh"):
            files[str(path.relative_to(code))] = checksum(path)
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for name in ("root", "socket", "queue"):
        parser.add_argument("--"+name, type=Path, required=True)
    args = parser.parse_args()
    run = Path(os.environ["CASR_RUN"])
    root = args.root.resolve(strict=True)
    require(run.resolve(strict=True) == run and re.fullmatch(r"table3_[0-9]{8}_[0-9]{6}", run.name)
            and root == Path(os.environ["CASR_BASE"]).resolve(strict=True)
            and args.socket.parent == args.queue.parent == run and args.socket.is_socket()
            and not args.socket.is_symlink() and args.queue.resolve(strict=True) == args.queue
            and Path(os.environ["CASR_LEASE"]).is_dir()
            and os.environ["CASR_GPU_UUID"].startswith("GPU-")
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
        previous = {}

        def one(job):
            return execute(run, job, app, root, args.socket, reg, meta, sources, previous)

        consume(run, args.queue, one)


if __name__ == "__main__":
    main()
