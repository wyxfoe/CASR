"""One bounded single-device steady-state inference campaign, never a rollout.

The same deployed source archive, GPU UUID, and exclusive lease apply to every
subprocess. Completed measurements are immutable and are never re-timed.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import re
import shlex

from adaptive_dispatch import Node, ledger
from adaptive_native_queue import watch
from adaptive_plan import TM, UNI, authorize, emit, encoded, read, require, sha
from adaptive_timing_report import cohort

GROUPS = {TM: ("V", "D", "IS", "Full", "DPX"), UNI: ("V", "D", "Full", "NF")}


def attest(root, task, mode):
    spec = authorize(root, task, mode, 0)
    tag = f"{task}_{mode}_s0"
    proof = root / "control" / f"deploy_{tag}.json"
    dst = root / "control/persistent"
    model = root / "train" / task / f"{mode}_s0" / "completed.json"
    deploy = read(proof)
    done = read(model)
    require(sha(model) == read(dst / (tag + ".json"))["receipt"]
            and sha(proof) == read(dst / proof.name)["sha256"], "missing durable results")
    require(spec["config_hash"] == done["config_hash"] and deploy["valid"]
            and done["sha256"]["model.pt"] == deploy["checkpoint_sha256"]
            and deploy["revision"] == (root / "control/inputs/deploy.sha").read_text().strip(),
            "profile a released checkpoint only")
    return done["sha256"]["model.pt"]


def command(task, mode):
    require(mode in GROUPS[task], "not a designated profile")
    return shlex.join(["python", "-u", "scripts/adaptive_timing.py", "--run", "{R}",
                       "--cache", "{R}/cache", "--task", task, "--mode", mode,
                       "--seed", "0", "--warmup", "20", "--repeats", "100",
                       "--out", f"{{R}}/timing/{task}/{mode}_s0"])


def verify(root):
    uuids, periods = set(), []
    for task, modes in GROUPS.items():
        dirs = [root / "timing" / task / (mode + "_s0") for mode in modes]
        group = cohort(dirs)
        for mode, folder in zip(modes, dirs):
            done = read(folder / "completed.json")
            raw = read(folder / "timing.json")
            require(raw["run_id"] == root.name and raw["revision"] ==
                    (root / "control/inputs/deploy.sha").read_text().strip(),
                    "incorrect profiling revision")
            require((task, mode, 0, 20, 100) == tuple(done[k] for k in
                    ("task", "mode", "seed", "warmup", "repeats"))
                    and done["checkpoint_sha256"] == attest(root, task, mode), "timing receipt")
            uuids.add(raw["environment"]["uuid_sha256"])
            periods.append((raw["started_ns"], raw["ended_ns"]))
        emit(root / "timing" / (task + ".json"), encoded(group))
    periods.sort()
    require(len(uuids) == 1 and all(a < b for a, b in periods)
            and all(b <= c for (_, b), (c, _) in zip(periods, periods[1:])),
            "mixed or concurrent profiling")
    ledger(root, "profile_validated", groups=GROUPS, gpu_count=1)
    print("PROFILE_OK", len(periods), "single device", flush=True)


def execute(root, gpu, key, collect_only=False):
    require(re.fullmatch(r"profile_[0-9]{2}", key), "invalid lease")
    h = Node(root, "h200")
    rev = (root / "control/inputs/deploy.sha").read_text().strip()
    for task, modes in GROUPS.items():
        for mode in modes:
            attest(root, task, mode)
    if not collect_only:
        h.sh(f"cd {h.r}; test ! -e timing")
        script = "set -euo pipefail\n" + "\n".join(
            command(task, mode) for task, modes in GROUPS.items() for mode in modes)
        print("PROFILE", h.submit(rev, key, gpu, ["bash", "-c", script]), flush=True)
    watch(h, key, timeout=3600)
    h.sync(str(root / "timing") + "/", h.r + "/timing/", down=True, extra=["--ignore-existing"])
    verify(root)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--gpu", type=int, required=True)
    p.add_argument("--key", default="profile_01")
    p.add_argument("--collect-only", action="store_true")
    p.add_argument("--verify-only", action="store_true")
    a = p.parse_args()
    r = a.run.resolve()
    if a.verify_only:
        verify(r)
    else:
        execute(r, a.gpu, a.key, a.collect_only)
