"""One R4/query H200 peer and one L20 official launcher, connected by private Unix sockets."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import socket
import stat
import struct
import sys
import time

REVISION = "5c955150e9d96575e6262e9da30782acb9991f66"
SCRIPT = Path(__file__).resolve()
if __name__ == "__main__":
    # The transport directory contains no copies of the frozen implementation.
    release = SCRIPT.parents[3] / "src" / REVISION
    sys.path[:1] = [str(release / "scripts"), str(release)]

import numpy as np

import recog07_freeze_dispatch as dispatch
import recog07_freeze_worker_service as bridge
from recog07_freeze_common import PROJECT, frames, history, require
from recog07_freeze_rollout_archive import identity
from recog07_freeze_rollout_io import MAX_STEPS, atomic_file, encoded, hashes, now, sync_dir
from tacmind_rollout import PREFIX, receive, send

TIMEOUT = 600
GPU = re.compile(r"GPU-[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}")


def digest(data):
    return sha256(data).hexdigest()


def save(path, data):
    with atomic_file(path) as stream:
        stream.write(data if isinstance(data, bytes) else encoded(data))
        os.fchmod(stream.fileno(), 0o400)


def binding(grant):
    g = identity(grant)
    require((g["window"], g["mode"], g["git"]) == ("R4", "query", REVISION), "only frozen R4 query")
    env = os.environ
    result = dict(**g, grant_sha256=env["CASR_GRANT_SHA256"], deploy_sha256=env["CASR_DEPLOY_SHA256"],
                  link_sha256=env["CASR_LINK_SHA256"], gpu=env["CASR_LINK_GPU"])
    require(all(dispatch.valid_hash(result[k]) for k in ("grant_sha256", "deploy_sha256", "link_sha256"))
            and GPU.fullmatch(result["gpu"]) and GPU.fullmatch(grant["gpu"])
            and result["gpu"] != grant["gpu"], "invalid link identity")
    return result


def check_release(run, server):
    env = os.environ
    code = run / "src" / REVISION
    require(run.name == PROJECT and run == run.resolve() and run.is_absolute()
            and env["CASR_GIT_REVISION"] == REVISION and bridge.CODE == code
            and SCRIPT.parents[2] == run / "transport" and SCRIPT.parent.name == "scripts"
            and dispatch.sha(SCRIPT) == env["CASR_LINK_SHA256"]
            and dispatch.sha(code / "source.sha256") == env["CASR_PACKAGE_SHA256"],
            "wrong release or transport")
    for name, module in list(sys.modules.items()):
        if name.startswith("recog07_freeze_") and name != "recog07_freeze_worker_link":
            require(Path(module.__file__).resolve() == code / "scripts" / (name + ".py"), "mixed sources")
    device = env["CASR_GPU_UUID"]
    require(env["CUDA_VISIBLE_DEVICES"] == device and (env["CASR_LINK_GPU"] == device) is server,
            "wrong device lease")
    if server:
        require(run.is_relative_to("/data/wyx") and Path(sys.executable).resolve() ==
                (run.parent / "worker/bin/python").resolve(), "unexpected H200 interpreter or root")


def remote_grant(run, path):
    """The original grant belongs only to L20. H200 has no reset or consume entry point."""
    raw = path.read_bytes()
    grant = json.loads(raw)
    bind = binding(grant)
    control = run / "control"
    root = Path(grant["root"])
    require(path.resolve() == path == control / "grants" / (grant["grant_id"] + ".json")
            and digest(raw) == bind["grant_sha256"] and grant["host"] and grant["host"] != socket.gethostname()
            and root.is_absolute() and root.name == PROJECT and root != run
            and dispatch.valid_hash(grant["preflight_sha256"])
            and grant["fixed"] == dispatch.verify_fixed(control) and not (control / "closed.json").exists(),
            "unbound inference copy")
    require(type(grant["issued"]) is type(grant["expires"]) is int
            and grant["issued"] - 120 <= time.time() <= grant["expires"]
            and 0 < grant["expires"] - grant["issued"] <= 7200, "expired inference copy")
    return grant


def endpoint(server):
    path = Path(os.environ["CASR_LINK_SOCKET"])
    require(path.is_absolute() and path.parent.resolve() == path.parent and len(os.fsencode(path)) <= 107
            and (not server or path.is_relative_to("/data/wyx")), "invalid local socket path")
    return path


def peer(sock):
    _, uid, _ = struct.unpack("3i", sock.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, 12))
    require(sock.family == socket.AF_UNIX and sock.type == socket.SOCK_STREAM
            and uid == os.geteuid(), "unexpected local forwarding peer")
    sock.settimeout(TIMEOUT)


@contextmanager
def listener(path):
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
        mask = os.umask(0o077)
        try:
            sock.bind(str(path))
        finally:
            os.umask(mask)
        created = path.lstat()
        try:
            sock.listen(1)
            sock.settimeout(TIMEOUT)
            yield sock
        finally:
            if path.exists() and os.path.samestat(created, path.lstat()):
                path.unlink()


def connect(sock, path):
    deadline = time.monotonic() + TIMEOUT
    while not os.path.lexists(path):
        require(time.monotonic() < deadline, "forwarding socket unavailable")
        time.sleep(.1)
    node = path.lstat()
    require(stat.S_ISSOCK(node.st_mode) and node.st_uid == os.geteuid() and not node.st_mode & 0o077,
            "non-private forwarding socket")
    sock.settimeout(max(.001, deadline - time.monotonic()))
    sock.connect(str(path))
    require(os.path.samestat(node, path.lstat()), "forwarding socket replaced")
    peer(sock)


def message(sock, field):
    data = receive(sock)
    require(set(data) == {field}, "expected " + field)
    return bridge.unpack(data[field])


def proof(run, grant, ready):
    """Run the release's original PID and start binding immediately before the first send."""
    pid = os.getpid()
    path = bridge.start_path(run, grant)
    sha = bridge.started(run, grant, pid)
    raw = path.read_bytes()
    folder = dispatch.result_dir(run, "R4", "query", grant["scene_seed"])
    entry = dispatch.read(folder / "reset_entered.json")
    require(digest(raw) == sha == entry["start_sha256"] and entry["start"] == str(path.relative_to(run))
            and entry["pid"] == pid and entry["worker"] == ready and entry["consumed"] is True
            and entry["grant_sha256"] == ready["grant_sha256"] and identity(entry) == identity(grant)
            and entry["host"] == grant["host"] and entry["gpu"] == grant["gpu"], "unrelated reset evidence")
    return dict(marker=np.frombuffer(raw, dtype="u1"),
                proof=bridge.wire(dict(pid=pid, grant_id=grant["grant_id"], grant_sha256=entry["grant_sha256"],
                                       start_sha256=sha, ready_sha256=digest(encoded(ready)))))


def verify_proof(packet, grant, ready, pid):
    require(set(packet) == {"marker", "proof"}, "missing L20 start proof")
    marker = packet["marker"]
    start = bridge.unpack(marker)
    raw = marker.tobytes()
    expected = dict(pid=pid, grant_id=grant["grant_id"], grant_sha256=ready["grant_sha256"],
                    start_sha256=digest(raw), ready_sha256=digest(encoded(ready)))
    require(type(pid) is int and pid > 0 and bridge.unpack(packet["proof"]) == expected,
            "invalid L20 start proof")
    actual = dict(**grant, grant_sha256=ready["grant_sha256"], pid=pid, started=start["started"])
    # Reproduce the exact on-disk dispatch.atomic JSON format, including its trailing newline.
    require(raw == (json.dumps(actual, ensure_ascii=False, sort_keys=True, indent=2,
                               allow_nan=False) + "\n").encode(), "different start marker")
    stamp = datetime.fromisoformat(start["started"])
    require(stamp.tzinfo and grant["issued"] - 120 <= stamp.timestamp() <= grant["expires"],
            "start outside authorization")
    return raw


class FirstSend:
    """The frozen Runner writes one complete numeric packet at a time."""
    def __init__(self, sock, run, grant, ready):
        self.sock, self.run, self.grant, self.ready = sock, run, grant, ready
        self.active = False

    def sendall(self, packet):
        if not self.active:
            data = proof(self.run, self.grant, self.ready)
            send(self.sock, **data)
            require(message(self.sock, "started") == digest(data["marker"].tobytes()), "start not confirmed")
            self.active = True
        self.sock.sendall(packet)

    def recv(self, count):
        return self.sock.recv(count)


def final_rows(rows, records):
    require(isinstance(rows, list) and len(rows) == len(records) > 0, "incomplete request count")
    for i, (r, record) in enumerate(zip(rows, records)):
        t = i * PREFIX
        n = r["executed"]
        require(type(n) is int and 1 <= n <= PREFIX and (i + 1 == len(rows) or n == PREFIX)
                and 0 < r["latency_ms"] < float("inf"), "invalid executed prefix")
        expected = dict(**record, time_s=t * .05, latency_ms=r["latency_ms"], executed=n,
                        rgb_indices=frames(t, "R4"), touch_indices=history(t))
        require(encoded(r) == encoded(expected), "request or prediction digest differs")
    return rows


def exchange(sock, grant, ready, worker, folder, records, recheck):
    hello = message(sock, "hello")
    pid = hello["pid"]
    require(type(pid) is int and pid > 0 and hello == dict(**binding(grant), pid=pid),
            "unrelated L20 launcher")
    recheck()
    send(sock, ready=bridge.wire(ready))
    raw = verify_proof(receive(sock), grant, ready, pid)
    recheck()
    save(folder / "start.json", raw)
    send(sock, started=bridge.wire(digest(raw)))
    while True:
        packet = receive(sock)
        if set(packet) == {"finish"}:
            return final_rows(bridge.unpack(packet["finish"]), records)
        t = len(records) * PREFIX
        require(t < MAX_STEPS, "excess replan")
        reply = bridge.respond(worker, identity(grant), t, packet)
        records.append(bridge.unpack(reply["meta"]))
        send(sock, **reply)


def complete(folder, ready, records, rows=None, error=None):
    save(folder / "requests.json", rows if rows is not None else records)
    result = dict(**ready, finished=now(), requests=len(records), passed=error is None,
                  sha256=hashes(folder), responses_sha256=digest(encoded(records)))
    if error is not None:
        result["error"] = f"{type(error).__name__}: {error}"
    name = "completed.json" if error is None else "failed.json"
    save(folder / name, result)
    print("LINK_RECEIPT", folder / name, digest(encoded(result)), len(records), flush=True)
    return result


def reserve(run, grant):
    base = run / "rollout/link"
    require(base.resolve() == base, "linked receipt directory")
    folder = base / binding(grant)["grant_id"]
    folder.mkdir(mode=0o700, parents=True, exist_ok=False)
    sync_dir(base)
    return folder


def serve(run, path):
    check_release(run, True)
    grant = remote_grant(run, path)
    address = endpoint(True)
    folder = reserve(run, grant)
    records = []
    ready = dict(**binding(grant), host=socket.gethostname(), pid=os.getpid(),
                 package_sha256=os.environ["CASR_PACKAGE_SHA256"])
    try:
        import torch
        from recog07_freeze_worker import Worker, check_path, source_hashes

        require(torch.cuda.device_count() == 1 and "H200" in torch.cuda.get_device_name(0), "expected H200")
        worker = Worker(run.parent, run)
        worker.load("R4", "query", policy_sha256=grant["policy_sha256"])
        sha = bridge.deployment(run, identity(grant), worker.sensor, source_hashes())
        report = check_path(run, "R4", "query", grant["policy_sha256"]) / "completed.json"
        device = torch.cuda.get_device_name(0)
        require(sha == ready["deploy_sha256"] and dispatch.read(report)["gpu"] == device,
                "different deployment report or device")
        ready.update(device=device, verified=now())

        def recheck():
            require(remote_grant(run, path) == grant and dispatch.sha(report) == sha, "authorization changed")

        recheck()
        with listener(address) as server:
            save(folder / "ready.json", ready)
            print("LINK_READY", address, ready, flush=True)
            sock, _ = server.accept()
        with sock:
            peer(sock)
            rows = exchange(sock, grant, ready, worker, folder, records, recheck)
            result = complete(folder, ready, records, rows)
            send(sock, completed=bridge.wire(result))
    except BaseException as exc:
        if not (folder / "completed.json").exists():
            complete(folder, ready, records, error=exc)
        raise


@contextmanager
def service(a, grant):
    require(bridge.authorize(a) == grant, "changed L20 grant")
    bind = binding(grant)
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
        connect(sock, endpoint(False))
        send(sock, hello=bridge.wire(dict(**bind, pid=os.getpid())))
        ready = message(sock, "ready")
        require(all(ready[k] == v for k, v in bind.items()) and ready["host"] != grant["host"]
                and type(ready["pid"]) is int and ready["pid"] > 0 and "H200" in ready["device"]
                and dispatch.valid_hash(ready["package_sha256"]), "wrong H200 peer")
        print("LINK_VERIFIED", ready, flush=True)
        channel = FirstSend(sock, a.run, grant, ready)
        runner = bridge.Runner(channel, grant, ready)
        yield runner
        require(channel.active and runner.requests, "missing inference requests")
        send(sock, finish=bridge.wire(runner.requests))
        receipt = message(sock, "completed")
        require(all(receipt[k] == v for k, v in ready.items()) and receipt["passed"] is True
                and receipt["requests"] == len(runner.requests)
                and receipt["sha256"] == {"requests.json": digest(encoded(runner.requests)),
                                          "start.json": bridge.started(a.run, grant, os.getpid()),
                                          "ready.json": digest(encoded(ready))}, "unconfirmed H200 receipt")
        print("LINK_CONFIRMED", digest(encoded(receipt)), receipt["requests"], flush=True)


def main():
    if sys.argv[1:2] == ["serve"]:
        p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
        p.add_argument("--run", required=True, type=Path)
        p.add_argument("--grant", required=True, type=Path)
        a = p.parse_args(sys.argv[2:])
        serve(a.run, a.grant)
        return
    require(sys.argv[1:2] == ["sim"] and len(sys.argv) == 12, "expected serve or sim with single-scene flags")
    del sys.argv[1]
    from unittest.mock import patch
    import recog07_freeze_rollout as rollout

    a = bridge.arguments()
    check_release(a.run, False)
    binding(bridge.authorize(a))
    endpoint(False)
    with patch.object(rollout, "service", service):
        rollout.main()


if __name__ == "__main__":
    main()
