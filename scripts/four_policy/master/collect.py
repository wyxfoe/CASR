"""Copy a finite, enumerated set of receipts. Never communicates with a policy.

Keep all native artifacts on the renderer, plus verified local copies. Store
the four large Recog byte streams as one lossless archive per scene locally.
"""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tarfile
import tempfile
import time

from .fit import publish
from .plan import T, require, sha, verify_plan


def read(path):
    return json.loads(path.read_text())


def verify_pack(path, hashes):
    with subprocess.Popen(["zstd", "-dqc", path], stdout=subprocess.PIPE) as p:
        seen = {}
        with tarfile.open(fileobj=p.stdout, mode="r|") as archive:
            for entry in archive:
                require(entry.isfile() and entry.name in hashes and entry.name not in seen, "packed paths")
                h = hashlib.sha256()
                with archive.extractfile(entry) as f:
                    for block in iter(lambda: f.read(1 << 20), b""):
                        h.update(block)
                seen[entry.name] = h.hexdigest()
        p.stdout.read()
        require(p.wait() == 0 and seen == hashes, "lossless pixel check failed")


def pack(path, archive, hashes):
    raw = {k: v for k, v in hashes.items() if k.startswith("raw/")}
    require(len(raw) == 4 and all(Path(k).suffix == ".rgb" and Path(k).parent == Path("raw") for k in raw),
            "unexpected sensor set")
    archive.parent.mkdir(exist_ok=True)
    if not archive.exists():
        with tempfile.TemporaryDirectory(dir=archive.parent) as stage:
            temp = Path(stage)/archive.name
            with subprocess.Popen(["tar", "-C", str(path), "-cf", "-", *sorted(raw)], stdout=subprocess.PIPE) as p:
                subprocess.run(["zstd", "-q", "-4", "-T2", "--long=26", "-o", temp], stdin=p.stdout, check=True)
                require(p.wait() == 0, "raw packing")
            verify_pack(temp, raw)
            os.link(temp, archive)
    else:
        verify_pack(archive, raw)
    return sha(archive)


def copy(src, dst, shell, *extra):
    subprocess.run(["rsync", "-a", "--partial", "--timeout=240", "-e", shell, *extra,
                    src, str(dst)], check=True)


def sync(root, origin, shell, job, wait, compress):
    from four_policy.sim.audit import audit
    c = root/"control"
    k = job["key"]
    marker = c/"collected"/(k+".json")
    if marker.exists():
        info = read(marker)
        require(sha(root/"media"/k/"READY") == info["ready_sha256"], "changed media receipt")
        return
    require(shutil.disk_usage(root).free > 8 << 30, "reserve local storage")
    start = time.monotonic()
    # Wait only for the listed final acknowledgement. No dispatch, retry or replacement of a verdict.
    remote = origin+"/control/finals/"+k+".json"
    while True:
        import shlex
        address, filename = remote.split(":", 1)
        poll = subprocess.run([*shlex.split(shell), address, "test", "-s", filename])
        if poll.returncode == 0:
            break
        require(poll.returncode == 1 and time.monotonic()-start < wait,
                f"no acknowledgement yet, inspect {k}")
        time.sleep(5)
    for name in ("finals", "permits"):
        copy(f"{origin}/control/{name}/{k}.json", c/name, shell)
    claim = c/"permits"/(k+".json")
    final = read(c/"finals"/(k+".json"))
    require(sha(claim) == final["job_sha256"] and final["ok"] is True and final["official_valid"] is True,
            "missing authentic terminal")
    cert = read(c/"verified"/(job["train"]+".json"))
    require(cert["checkpoint_sha256"] == final["checkpoint_sha256"] and
            cert["manifest_sha256"] == final["manifest_sha256"] and cert["completed_sha256"] == final["completed_sha256"],
            "unapproved checkpoint")
    folder = root/job["out"]
    media = root/"media"/k
    archive = root/"packed"/(k+".tar.zst")
    scratch = c/"incoming"/k
    src = origin+"/"+job["out"]+"/"
    # The staging copy is disposable only after SHA and decompression verification.
    if not folder.exists():
        scratch.mkdir(exist_ok=True)
        copy(src, str(scratch)+"/", shell)
        path = scratch
    else:
        path = folder
    raw = read(path/"completed.json")
    require(final == dict(raw, ok=True, out=read(claim)["out"]), "changed native receipt")
    if path == scratch:
        if not media.exists():
            with tempfile.TemporaryDirectory(dir=root/"media") as tmp:
                out = Path(tmp)/"out"
                summary = audit(path, out=out, weight=cert["checkpoint_sha256"])
                out.rename(media)
        else:
            summary = audit(path, verify_dir=media, weight=cert["checkpoint_sha256"])
        if job["task"] == T and compress:
            pack(path, archive, raw["sha256"])
            # Only remove transient local staging bytes, never the canonical original.
            require(path == c/"incoming"/k and not (path/"raw").is_symlink(), "staging only")
            shutil.rmtree(path/"raw")
        folder.parent.mkdir(parents=True, exist_ok=True)
        path.rename(folder)
    summary = read(media/"summary.json")
    require(summary["decoded_frames"] == raw["steps"]+1 and summary["receipt_sha256"] == sha(folder/"completed.json")
            and summary["video_sha256"] == sha(media/"video.mp4"), "incomplete local proof")
    info = dict(book=k, receipt_sha256=summary["receipt_sha256"], ready_sha256=sha(media/"READY"),
                video_sha256=summary["video_sha256"], frames=summary["decoded_frames"],
                packed_sha256=sha(archive) if archive.is_file() else None, success=raw["success"])
    publish(marker, info)
    print("VERIFIED", k, raw["success"], raw["steps"], summary["decoded_frames"], flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("digest")
    p.add_argument("keys", nargs="+")
    p.add_argument("--origin", required=True, help="authenticated SSH alias and run directory")
    p.add_argument("--shell", default="ssh")
    p.add_argument("--wait", type=int, default=0)
    p.add_argument("--no-pack", action="store_true")
    args = p.parse_args()
    c = args.root/"control"
    plan = verify_plan(c/"frozen_plan.json", args.digest)
    jobs = {j["key"]: j for j in plan["protocol"]["rollout"]}
    require(len(set(args.keys)) == len(args.keys) and set(args.keys) <= set(jobs)
            and args.root.name == plan["run_id"] and args.origin.endswith("/"+plan["run_id"]), "scope")
    for f in ("collected", "incoming", "permits", "finals"):
        (c/f).mkdir(exist_ok=True)
    (args.root/"media").mkdir(exist_ok=True)
    with (c/"collect.lock").open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for k in args.keys:
            sync(args.root, args.origin, args.shell, jobs[k], args.wait, not args.no_pack)


if __name__ == "__main__":
    main()
