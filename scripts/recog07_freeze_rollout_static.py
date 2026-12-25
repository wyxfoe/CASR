"""Read-only TacMind checks plus a lossless write/read test. No Kit or scene startup."""
from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

import numpy as np

from recog07_freeze_common import SCENES, TASK, require
from recog07_freeze_rollout_io import (FRAME_BYTES, MAX_STEPS, SENSORS, SHAPES, TICKS, VAL,
                                      RawWriter, check_catalog, check_frames, hashes, now,
                                      pixel_row, publish, validation_rows)
from tacmind_rollout import checksum, read

UPSTREAM = "c32136505ccd13ff919e7bb9623d27617e1466b2"
SOURCE = "c73561bd1078e192697218385eac81e6319a4b05750f8aa3e4cb0c93ed344e62"


def official_source(root):
    base = root / "TacMind"
    tag = base / "UPSTREAM"
    revision = (tag.read_text().strip() if tag.exists() else
                subprocess.check_output(["git", "-C", str(base), "rev-parse", "HEAD"], text=True).strip())
    require(revision == UPSTREAM, "wrong upstream simulator")
    digest = hashlib.sha256()
    files = sorted(p for p in (base / "benchmark").rglob("*") if p.suffix in (".json", ".py"))
    for path in files:
        digest.update(f"{path.relative_to(base)} {checksum(path)}\n".encode())
    require(digest.hexdigest() == SOURCE, "unexpected TacMind evaluator or task catalog")
    return dict(upstream=revision, benchmark_sha256=digest.hexdigest(), source_files=len(files))


def dependencies(root):
    base = root / "TacMind"
    sim = root / "isaac-sim-5.1.0"
    lab = base / "third_party/IsaacLab"
    version = (sim / "VERSION").read_text().strip()
    require(version.startswith("5.1.0-") and (lab / "_isaac_sim").resolve(strict=True) == sim.resolve(),
            "wrong Isaac Sim runtime")
    pkgs = root / "sim51/lib/python3.11/site-packages"
    paths = [sim / "setup_conda_env.sh", lab / "source/isaaclab/isaaclab/app/app_launcher.py",
             root / "cuda_core12/cuda/core/__init__.py", root / "sim51/bin/python"]
    paths.extend(pkgs / name / "__init__.py" for name in
                 ("torch", "cv2", "h5py", "hdf5plugin", "av", "warp", "curobo"))
    for p in paths:
        require(p.is_file(), f"missing deployment dependency {p}")
    manifest = base / "benchmark/config/asset_manifest.json"
    files = {k for g in read(manifest)["groups"].values() for k in g["files"]}
    require(len(files) == 1413, "unexpected asset inventory")
    sizes = {}
    for name in sorted(files):
        path = base / name
        with path.open("rb") as stream:
            prefix = stream.read(64)
        require(prefix and not prefix.startswith(b"version https://git-lfs."), f"unresolved asset {name}")
        sizes[name] = path.stat().st_size
    return dict(isaac=version, assets=len(files), asset_bytes=sum(sizes.values()),
                asset_manifest_sha256=checksum(manifest), dependencies=[str(p) for p in paths])


def resolve(root):
    """Reuse only the official catalog/recording resolver. No sampling or environment construction."""
    from eval_tacmind import resolve as resolve_training
    import benchmark
    from benchmark.catalog import candidate_names

    require(Path(benchmark.__file__).resolve().parent == root / "TacMind/benchmark", "wrong import root")
    check_catalog(root)
    meta, schedule = resolve_training(root, TASK)
    contract = meta["recording_contract"]
    task = contract["task_definition"]
    require(schedule["seeds"] == list(SCENES) and schedule["max_steps"] == MAX_STEPS
            and (meta["suite"], meta["task_id"], meta["backend"]) == ("tac_recog", 7, "gsmini")
            and contract["control_dt"] == .05 and contract["physics_dt"] == .01
            and task["obj_of_interest"][0] == "cap_horizontal"
            and tuple(candidate_names(task)) == ("cap_smooth", "cap_horizontal", "cap_crosshatch")
            and task["targets"][0] == "bowl", "changed scene, sensor clock or object order")
    return meta, schedule


def io_check(root, out):
    q, _, images = validation_rows(root)
    n = len(q)
    with tempfile.TemporaryDirectory(prefix="raw-", dir=out) as work:
        folder = Path(work)
        start = time.monotonic()
        writer = RawWriter(folder)
        try:
            for t in range(n):
                writer.append(t, t, pixel_row(images, t))
        finally:
            writer.close()
        elapsed = time.monotonic() - start
        publish(folder / "frames.json", writer.index(VAL, n - 1))
        restored = check_frames(folder, read(folder / "frames.json"), VAL, n - 1, 0)
        for key in SENSORS:
            np.testing.assert_array_equal(restored[key], images[key])
        digests = hashes(folder)
        del restored
    return dict(episode=VAL, ticks=TICKS, nframes=n, shapes=SHAPES,
                bytes=n * FRAME_BYTES, seconds_with_fsync=elapsed, write_bytes_s=n * FRAME_BYTES / elapsed,
                realtime_bytes_s=20 * FRAME_BYTES, roundtrip_sha256=digests, exact=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "shield GPUs for static checks")
    root, out = args.root.resolve(), args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    report = dict(task=TASK, started=now(), git=os.environ.get("CASR_GIT_REVISION"),
                  python=sys.executable, root=str(root), resets=0)
    try:
        report.update(official_source(root))
        report.update(dependencies(root))
        sys.path.insert(0, str(root / "TacMind"))
        meta, schedule = resolve(root)
        report.update(schedule=schedule, alignment=meta["recording_alignment"], spec=meta["contract"])
        free = shutil.disk_usage(out).free
        needed = 30 * (MAX_STEPS + 1) * FRAME_BYTES
        report.update(free_bytes=free, max_rgb_bytes=needed)
        require(free >= needed, "insufficient storage for four lossless streams")
        report["io"] = io_check(root, out)
        require(report["io"]["write_bytes_s"] >= 20 * FRAME_BYTES, "write throughput below 20 Hz")
        report.update(passed=True, finished=now())
    except BaseException as exc:
        report.update(passed=False, error=f"{type(exc).__name__}: {exc}", finished=now())
        publish(out / "failed.json", report)
        raise
    publish(out / "completed.json", report)
    print("STATIC_OK", out, checksum(out / "completed.json"), flush=True)


if __name__ == "__main__":
    main()
