"""Seal this run's transient training work area after all three controllers exit.

Copy only new logs and contracts under the project root, never replace prior
files, and check the durable copies. Stop the private workspace keeper only
after the complete training inventory and checksums have been verified.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import csv
import fcntl
import json
from pathlib import Path
import time

from adaptive_dispatch import Node, ledger
from adaptive_plan import TM, UNI, emit, encoded, read, require, sha
from adaptive_workspace import WorkingSet


def inventory(root):
    c = root / "control"
    sig = read(c / "frozen.json")
    require(all(sha(c / k) == v for k, v in sig.items()), "frozen inputs changed")
    results, jobs, proofs = {}, {}, {}
    with (c / "train_plan.csv").open() as f:
        for row in csv.DictReader(f):
            t, m, s = row["task"], row["mode"], int(row["train_seed"])
            name = f"{t}_{m}_s{s}"
            folder = f"train/{t}/{m}_s{s}"
            report = root / folder / "completed.json"
            rec = read(report)
            marker = read(c / "persistent" / (name + ".json"))
            require(marker["receipt"] == sha(report)
                    and rec["steps"] == rec["optimizer_steps"] == 8000
                    and rec["config_hash"] == row["config_hash"]
                    and marker["model"] == rec["sha256"]["model.pt"]
                    and marker["resume"] == rec["sha256"]["resume.pt"], "not durable " + name)
            results[folder] = marker["receipt"]
            if t in (TM, UNI):
                key = f"deploy_{name}.json"
                proofs[key] = read(c / "persistent" / key)["sha256"]
                require(sha(c / key) == proofs[key] and read(c / key)["valid"], "invalid " + key)
    for p in (c / "receipts").glob("*.json"):
        rec = read(p)
        if rec.get("execution_storage") == "leased working memory":
            require(rec["key"] == p.stem and rec["host"] == "h200", "foreign job")
            jobs[p.stem] = " ".join(rec[k] for k in ("revision", "package", "device"))
    for p in sorted(c.glob("expand_*.json")):
        require(read(p)["engineering_accepted"], "unreleased quartet")
        proofs[p.name] = sha(p)
    require(len(results) == 90 and len(proofs) == 48 and jobs, "incomplete inventory")
    return dict(results=results, jobs=jobs, proofs=proofs)


# Executed inside our own private workspace through the same namespace guard
# used for dispatch. Persistent model archives were already fully rehashed by
# adaptive_retain. This final pass additionally checks every file and size.
FINALIZE = r'''
from pathlib import Path
import hashlib, json, os, subprocess, sys
work, real = map(Path, sys.argv[1:3])
def need(ok, message):
    if not ok:
        raise RuntimeError(message)
def digest(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda:f.read(2**20), b""):
            h.update(chunk)
    return h.hexdigest()
def get(p):
    return json.loads(p.read_bytes())
def sync_file(p):
    fd = os.open(p, os.O_RDONLY)
    try: os.fsync(fd)
    finally: os.close(fd)
a, b = work / "control", real / "control"
jobs = inventory["jobs"]
need(set(jobs) == {p.name for p in (a/"leases").iterdir() if not p.is_symlink()}, "missing lease")
need(set(jobs) == {p.name for p in (a/"requests").iterdir() if not p.is_symlink()}, "missing request")
need(set(jobs) == {p.stem for p in (a/"logs").glob("*.log")}, "missing log")
for key, identity in jobs.items():
    d = a/"leases"/key
    need((d/"identity").read_text().strip() == identity, "mismatched package " + key)
    need((d/"exitcode").read_text().strip() == "0" and (d/"finished").is_file(), "unfinished " + key)
    need((a/"logs"/(key+".log")).is_file(), "missing stdout")
need({str(p.parent.relative_to(real)) for p in (real/"train").glob("*/*/completed.json")}
     == set(inventory["results"]), "incomplete durable training set")
sizes = {}
for folder, sha in inventory["results"].items():
    report = real/folder/"completed.json"
    need(digest(report) == sha == digest(work/folder/"completed.json"), "completion changed")
    manifest = get(report)["sha256"]
    for file, expected in manifest.items():
        p = real/folder/file
        need(p.is_file() and not p.is_symlink(), "not a permanent file " + str(p))
        # The exact optimizer data was fsync'ed and read back by adaptive_retain.
        # Check it once more along with the final weights before detaching.
        need(digest(p) == expected, "file changed " + str(p))
    sizes[folder] = sum((real/folder/k).stat().st_size for k in manifest)
for file, expected in inventory["proofs"].items():
    need(digest(a/file) == expected, "control mismatch " + file)
keys = ["leases", "requests", "logs"]
files = [p for g in keys for d in (a/g).iterdir() if not d.is_symlink()
         for p in ([d] if d.is_file() else list(d.rglob("*"))) if p.is_file()]
files += [p for p in a.glob("*.json") if p.is_file()]
files += [a/"train_plan.csv",a/"rollout_plan.csv"]
manifest = {}
for p in files:
    name = p.relative_to(a).as_posix()
    need(not p.is_symlink() and not (b/name).is_symlink(), "refuse link " + name)
    manifest[name] = digest(p)
    if (b/name).exists():
        need(digest(b/name) == manifest[name], "conflicting original " + name)
subprocess.run(["rsync","-rt","--ignore-existing","--from0","--files-from=-",str(a)+"/",str(b)+"/"],
               input=b"\0".join(os.fsencode(name) for name in manifest)+b"\0", check=True)
folders = set()
for name, sha in manifest.items():
    p = b/name
    need(digest(p) == sha, "control copy checksum " + name)
    sync_file(p)
    folders.add(p.parent)
for p in sorted(folders, key=lambda p:len(p.parts), reverse=True):
    sync_file(p)
for name, sha in inventory["proofs"].items():
    need(digest(b/name) == sha, "missing proof " + name)
print(json.dumps(dict(sizes=sizes, control=manifest, leases=len(jobs))))
'''


def close(root, stop):
    c = root / "control"
    dst = c / "persistent_workspace.json"
    with ExitStack() as stack:
        for name in ("fleet", "mirror", "persist", "finish"):
            lock = stack.enter_context((c / (name + ".lock")).open("a"))
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        work = WorkingSet(root)
        spec = inventory(root)
        if not dst.exists():
            result = json.loads(work.sh(
                f"python3 - {work.r} {work.real} <<'AUDIT_CLOSE'\n"
                f"inventory = {spec!r}\n" + FINALIZE + "\nAUDIT_CLOSE"))
            require(set(result["sizes"]) == set(spec["results"])
                    and result["leases"] == len(spec["jobs"]), "missing remote copy")
            emit(dst, encoded(dict(inventory=spec, **result)))
            ledger(root, "workspace_verified", sha256=sha(dst), leases=result["leases"],
                   durable_bytes=sum(result["sizes"].values()), models=len(result["sizes"]))
        else:
            require(read(dst)["inventory"] == spec, "inventory changed after export")
        print("DURABLE", len(spec["results"]), len(spec["jobs"]), sha(dst), flush=True)
        if not stop:
            return
        work.sh(f"test ! -f {work.r}/control/STOP; touch {work.r}/control/STOP")
        host = Node(root, "h200")
        for _ in range(30):
            state = host.sh(f"""if test -d /proc/{work.pid};then echo open
elif test "$(findmnt -n -o FSTYPE -T {host.r}/analysis)" = ext4;then echo detached;fi""").strip()
            if state == "detached":
                ledger(root, "workspace_released", sha256=sha(dst))
                print("WORKSPACE_RELEASED", flush=True)
                return
            time.sleep(2)
        raise TimeoutError("check private workspace keeper")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--stop", action="store_true")
    a = p.parse_args()
    close(a.run.resolve(), a.stop)
