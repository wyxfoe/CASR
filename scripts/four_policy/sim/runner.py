"""Accept one controller job at a time. There is no job generation or recovery loop."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import re
import sys

from four_policy.sim.contract import RECOG, SCRIPTS, UNI, queue
from four_policy.sim.peer import begin, external_peer, local_worker
from recog07_freeze_rollout_io import hashes, now, publish
from tacmind_rollout import checksum, require


def sources(task):
    package = "uni_vt" if task == UNI else "recog_dp"
    files = [p for d in ("sim", package) for p in (SCRIPTS / "four_policy" / d).glob("*.py")]
    files += [SCRIPTS / "four_policy/sim/run.sh"]
    return {str(p.relative_to(SCRIPTS)): checksum(p) for p in sorted(files)}


def consume(args, sock, execute):
    code = sources(args.task)

    def one(path, ids):
        model = begin(sock, ids)
        g = dict(ids, completed_sha256=model["completed_sha256"], manifest_sha256=model["manifest_sha256"],
                 code_sha256=code)
        return execute(path, g, model)

    queue(args.queue, args.root, args.task, args.revision, one)


def seal(path, ids, row, gaps=(), **extra):
    """The native result survives independently of archive errors or controller ack."""
    data = dict(ids, consumed=True, official_valid=row is not None, steps=None, success=None,
                reason=None, archive_complete=False, gaps=list(gaps), finished=now(), **extra)
    if row is not None:
        data.update({k: row[k] for k in ("steps", "success", "reason")})
        stride = 8 if ids["task"] == UNI else 4
        data.update(frames=row["steps"]+1, requests=len(range(0, row["steps"], stride)))
    try:
        data["sha256"] = hashes(path)
    except Exception as exc:
        data["gaps"].append(f"hash: {exc}")
    data["archive_complete"] = row is not None and not data["gaps"]
    publish(path / ("completed.json" if data["archive_complete"] else "failed.json"), data)
    print("SIM_RECEIPT", ids["method"], ids["seed"], ids["scene"], data["official_valid"],
          data["success"], data["steps"], data["archive_complete"], data["gaps"], flush=True)
    return data


def arguments(argv):
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("task", choices=(UNI, RECOG))
    p.add_argument("--queue", required=True, type=Path)
    p.add_argument("--worker", type=Path, default=os.getenv("CASR_WORKER"))
    p.add_argument("--worker-path", default=os.getenv("CASR_WORKER_PATH"))
    p.add_argument("--cache", type=Path, default=os.getenv("CASR_UNI_CACHE"))
    args = p.parse_args(argv)
    args.root = Path(os.environ["CASR_RUN"]).resolve(strict=True)
    args.base = Path(os.environ["CASR_BASE"]).resolve(strict=True)
    args.revision = os.environ["CASR_GIT_REVISION"]
    require(re.fullmatch("[a-f0-9]{40}", args.revision), "invalid deployment revision")
    require(args.queue.is_absolute(), "absolute queue path required")
    if external_peer(args.root) is not None:
        return args
    runtime = args.root / "runtime/pi01"
    args.worker = args.worker or runtime / "env/bin/python"
    args.worker_path = args.worker_path or str(runtime / "lerobot-src")
    args.cache = args.cache or args.root / "cache" / UNI
    require(args.worker.is_absolute() and os.access(args.worker, os.X_OK) and args.queue.is_absolute()
            and args.cache.is_absolute(), "expected absolute worker, queue and cache paths")
    if args.task == UNI:
        require((args.cache / "manifest.json").is_file(), "provide the original VT cache")
    return args


def main():
    args = arguments(sys.argv[1:])
    sys.argv[1:] = []
    if args.task == UNI:
        from four_policy.sim.uni import renderer
    else:
        from four_policy.sim.recog import renderer
    with renderer(args) as execute, local_worker(args) as sock:
        consume(args, sock, execute(sock))


if __name__ == "__main__":
    main()
