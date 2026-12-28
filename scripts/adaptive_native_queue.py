"""Manage one finite native evaluation slice with per-job GPU and IPC leases.

Requires preconfigured private SSH ControlMaster sessions on both nodes. Never
restart an interrupted slice here. Reconcile receipts with adaptive_rollouts
and finish a partial slice in the existing process, or explicitly retire the
faulted service before assigning any new queue. No automatic outcome retries.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import os
from pathlib import Path
import re
import time

from adaptive_dispatch import Node, ledger, run_cmd
from adaptive_plan import read, require, sha
from adaptive_rollouts import TASKS, await_slice, dispatch_record, jobs


def identity(queue):
    require(re.fullmatch(r"[TU][0-9]{2,3}", queue), "invalid queue name")
    return queue[0].lower() + "svc" + queue[1:], "sim" + queue


def tunnel(server, renderer, queue, operation):
    """Link two existing multiplexed sessions. No TCP listener or login data on disk."""
    identity(queue)
    require(operation in ("forward", "cancel"), "unknown IPC operation")
    runtime = Path(os.getenv("XDG_RUNTIME_DIR", f"/run/user/{os.getuid()}"))
    owner = runtime.stat()
    require(owner.st_uid == os.getuid() and not owner.st_mode & 0o077, "need private runtime directory")
    key = queue.lower() + ".sock"
    relay = runtime / (server.local.name + "_" + key)
    upstream = Path(server.r) / key
    downstream = Path(renderer.r) / key
    require(all(len(os.fsencode(x)) < 106 for x in (upstream, relay, downstream)), "AF_UNIX length")
    hops = [(server, "-L", f"{relay}:{upstream}"), (renderer, "-R", f"{downstream}:{relay}")]
    if operation == "cancel":
        hops.reverse()
    for host, flag, pair in hops:
        cfg = host.cfg
        run_cmd([*cfg["conn"], "-o", "ExitOnForwardFailure=yes", "-O", operation, flag, pair, cfg["target"]])
        ledger(server.local, "relay_" + operation, queue=queue, host=host.host, direction=flag)
    if operation == "forward":
        require(relay.is_socket(), "missing local relay")
        renderer.sh(f"test -S {downstream}")


def released(root, renderer, queue, lo, hi):
    """Native slices after the first deployment require immutable persistence proofs."""
    identity(queue)
    c = root / "control"
    rev = (c / "inputs/deploy.sha").read_text().strip()
    keys = jobs(root, queue[0])
    require(2 <= lo < hi <= len(keys), "initial acceptance runs need manual inspection")
    require(not (c / "receipts" / (f"{queue[0]}_{lo:03d}.json")).exists(), "already executed")
    for i in range(lo):
        record = read(c / "receipts" / f"{queue[0]}_{i:03d}.json")
        require((record["mode"], record["seed"], record["scene"]) == keys[i], "unsealed predecessor")
    validated = set()
    for i in range(lo, hi):
        name = f"{queue[0]}_{i:03d}"
        require(not any((c / "grants").glob(f"{name}_*.json"))
                and not (c / "receipts" / (name + ".json")).exists(), "reconcile partial slice first")
        mode, seed, scene = keys[i]
        if (mode, seed) in validated:
            continue
        proof = dispatch_record(root, renderer.r, queue[0], i, rev)
        item = f'deploy_{proof["task"]}_{mode}_s{seed}.json'
        require(read(c / "persistent" / item)["sha256"] == sha(c / item), "persistence proof")
        validated.add((mode, seed))
    return rev


def watch(node, job, ready=None, timeout=720):
    deadline = time.monotonic() + timeout
    state = ""
    while time.monotonic() < deadline:
        check = f'elif grep -q "^{ready}" logs/{job}.log;then echo ready' if ready else ""
        state = node.sh(f"""cd {node.r}/control
if test -e leases/{job}/exitcode;then cat leases/{job}/exitcode
{check}
fi""").strip()
        if state:
            require(state == ("ready" if ready else "0"), f"{job} returned {state}")
            ledger(node.local, "native_status", job=job, status=state)
            print(job, state, flush=True)
            return
        time.sleep(2)
    raise TimeoutError("inspect lease " + job)


def close_slice(root, queue, end):
    serve, sim = identity(queue)
    require(0 < end <= len(jobs(root, queue[0])), "outside schedule")
    c = root / "control"
    name = f"{queue[0]}_{end-1:03d}"
    receipt = read(c / "receipts" / (name + ".json"))
    require((receipt["mode"], receipt["seed"], receipt["scene"]) == jobs(root, queue[0])[end-1],
            "wrong last receipt")
    key = queue.lower()
    server, renderer = Node(root, "h200"), Node(root, "l20")
    with (c / ("drive_" + queue[0] + ".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        renderer.sh(f"""cd {renderer.r}/queue_{queue}
test -f {name}.json
for f in active.json ready.json done.json; do test ! -e "$f";done
touch STOP""")
        ledger(root, "renderer_stop", queue=queue, last=end-1)
        server.sh(f"cd {server.r};test -S {key}.sock;touch {key}.stop")
    with ThreadPoolExecutor(max_workers=2) as pool:
        a = pool.submit(watch, server, serve)
        b = pool.submit(watch, renderer, sim)
        a.result()
        b.result()
    tunnel(server, renderer, queue, "cancel")
    ledger(root, "slice_stopped", queue=queue, end=end)


def start_slice(root, queue, start, end):
    serve, sim = identity(queue)
    task = TASKS[queue[0]]
    key = queue.lower()
    server, renderer = Node(root, "h200"), Node(root, "l20")
    rev = released(root, renderer, queue, start, end)
    sim_rev = (root / "control/inputs/sim2.sha").read_text().strip()
    for name, node in ((serve, server), (sim, renderer)):
        require(not (root / "control/receipts" / f"{name}.json").exists(), "claimed worker")
        node.sh(f"cd {node.r};test ! -e {key}.sock;test ! -e {key}.stop;test ! -e queue_{queue}")
    tunnel(server, renderer, queue, "forward")
    ledger(root, "slice_start", queue=queue, start=start, end=end, task=task)
    cmd = ('set -o pipefail; python -u scripts/adaptive_infer.py --run "{R}" '
           '--task ' + task + ' --socket "{R}/' + key + '.sock" | cat')
    server.submit(rev, serve, 0, ["bash", "-c", cmd])
    renderer.submit(sim_rev, sim, 0, ["bash", "scripts/adaptive_sim.sh", task,
                                    "{R}/" + key + ".sock", "{R}/queue_" + queue])
    with ThreadPoolExecutor(max_workers=2) as pool:
        a = pool.submit(watch, server, serve, "SERVICE_READY")
        b = pool.submit(watch, renderer, sim, "TAC_READY" if queue[0] == "T" else "QUEUE_READY")
        a.result()
        b.result()
    await_slice(root, queue, start, end)
    ledger(root, "slice_drained", queue=queue, start=start, end=end)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--queue", required=True)
    p.add_argument("--start", type=int, help="inclusive, only for launch")
    p.add_argument("--end", type=int, required=True, help="exclusive for launch or shutdown")
    p.add_argument("--close", action="store_true", help="stop only, after last receipt")
    args = p.parse_args()
    root = args.run.resolve()
    require((args.start is None) == args.close, "choose --start or --close")
    with (root / "control/resident.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.close:
            close_slice(root, args.queue, args.end)
        else:
            start_slice(root, args.queue, args.start, args.end)
            close_slice(root, args.queue, args.end)


if __name__ == "__main__":
    main()
