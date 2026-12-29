"""Sequential CPU evidence transfer. No remote writes, reset, or inference."""
from __future__ import annotations

import argparse
import fcntl
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from inventory import check, digest, equal, files_ok, read


def output_path(job):
    return Path("rollout/recog07") / f"act_tactile_s{job['seed']}" / str(job["scene"])


def sync(remote, relative, dest):
    dest.mkdir(parents=True, exist_ok=True)
    cmd = ["rsync", "-a", "--no-owner", "--no-group", "--partial-dir=.partial-batch",
           "--protect-args", "--compress-choice=zstd", "--compress-level=1", "--timeout=180",
           "--ignore-existing", remote.rstrip("/") + "/" + str(relative), str(dest) + "/"]
    for attempt in range(3):
        r = subprocess.run(cmd, timeout=360)
        if r.returncode == 0:
            return
        time.sleep(5 * (attempt+1))
    raise RuntimeError(str(relative))


def verified(out, job):
    book = job["book"]
    folder = out / output_path(job)
    media = out / "media" / book
    evidence = read(media / "READY")
    files_ok(media, evidence, evidence.keys())
    done = read(out / "finals" / (book + ".json"))
    rec = read(folder / "completed.json")
    summary = read(media / "summary.json")
    equal(rec, job, "seed scene mode task group checkpoint_sha256")
    check(done == dict(rec, ok=True, out=done["out"]) and digest(folder / "completed.json") ==
          summary["receipt_sha256"] and digest(out / "permits" / (book + ".json")) == rec["job_sha256"],
          book + " receipt")
    equal(rec, summary, "seed scene mode task group checkpoint_sha256 requests frames success steps reason")
    score = read(media / "score.json")
    checks = score["checks"]
    check(checks["pixels_verified"] and checks["verified_input_packets"] == rec["requests"]
          and rec["frames"] == rec["steps"] + 1 and rec["official_valid"] and rec["archive_complete"]
          and rec["requests"] == (rec["steps"] + 3) // 4, book + " contract")
    video = read(media / "video.json")
    check(video["sha256"] == summary["video_sha256"] == evidence["video.mp4"]
          and summary["score_sha256"] == evidence["score.json"] and video["pts_checked"]
          and video["decoded_frames"] == rec["frames"] and video["codec"] == "h264" and video["fps"] == 20,
          book + " video")
    return summary


def collect(remote, root, plan):
    jobs = read(plan)["allowed"]
    check(len(jobs) == 55 and len({j["book"] for j in jobs}) == 55, "wrong external list")
    root.mkdir(parents=True, exist_ok=True)
    with (root / "media.lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        for i, job in enumerate(jobs):
            book = job["book"]
            media = root / "media" / book
            start = time.monotonic()
            if not (media / "READY").exists():
                while not (root / "finals" / (book + ".json")).is_file():
                    sync(remote, "control/finals/", root / "finals")
                    check(time.monotonic() - start < 1200, ("inspect lease", book))
                    if not (root / "finals" / (book + ".json")).is_file():
                        time.sleep(12)
                print("Fetch", book, flush=True)
                check(shutil.disk_usage(root).free > 10 * (1 << 30), "low local free space")
                sync(remote, "control/permits/" + book + ".json", root / "permits")
                rel = output_path(job)
                sync(remote, str(rel) + "/", root / rel)
                # A restart can only re-extract into a fresh path. It cannot touch a previous attempt.
                check(not media.exists(), ("inspect previous media attempt", media))
                subprocess.run([sys.executable, "-u", str(Path(__file__).resolve().parents[1] / "A/act.py"),
                                "extract", "--episode", str(root / rel), "--out", str(media)], check=True,
                               env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1",
                                    "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"})
            s = verified(root, job)
            print("CHECK", i+1, book, s["success"], s["steps"], s["reason"], time.time(), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--plan", type=Path, required=True)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--remote", required=True, help="private rsync root, normally an authorized SSH alias")
    a = p.parse_args()
    collect(a.remote, a.root, a.plan)
