"""Replay in-memory FR3 checks from local evidence. Seal only on explicit request."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import re
import subprocess

import numpy as np

from scripts.timeline_fr3_archive import Archive, BASE, PIN, ROOT, load, require, rows, save_json, sha
from scripts.timeline_fr3_events import changes, select, verified
from scripts.timeline_fr3_labels import publish
from scripts.timeline_fr3_summary import calculate


STAGES = ("interface", "protocol", "pilot", "sensors", "events", "review", "timing",
          "roles", "local", "visibility", "pixels", "summary")
GAPS = [
    "Seven excluded train records have no legal Dispense segment. No pickup images or first contact.",
    "No independent device exposure clocks or frame counters. JPEG repetition does not prove frame loss.",
    "Compressed episode image arrays were not decoded. The checks use legal HDF5/Parquet images directly.",
    "Image review uses crops, continuous strips and selected native detail. Uncertain labels remain unknown.",
    "Local tactile image change, opening and remaining commands are proxies. No force or success claim.",
    "Physical role review is supplementary. All original events retained. Ambiguous relevance remains unknown.",
    "Independent blind adjudication, sampled configuration comparisons and integration belong to the controller."
]


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def verify_files(folder, expected):
    for name, digest in expected.items():
        path = folder / name
        require(not Path(name).is_absolute() and path.resolve().is_relative_to(folder)
                and path.is_file() and sha(path) == digest, "artifact mismatch " + name)


def prior(a):
    files, receipts = {}, {}
    for stage in STAGES:
        path = a.out / f"READY_{stage}.json"
        rec = json.loads(load(path))
        require(rec["stage"] == stage and rec["role"] == "B" and rec["base_commit"] == BASE,
                "wrong stage, role or base")
        if stage not in ("interface", "protocol"):
            require(rec["annotation_sha256"] == PIN and rec["protocol_sha256"] == a.plan["protocol_sha256"]
                    and rec["configs_sha256"] == a.plan["configs_sha256"], "stage protocol changed")
        files[path.name] = sha(path)
        for name, digest in rec["artifacts"].items():
            require(files.setdefault(name, digest) == digest, "inconsistent stage digest " + name)
        receipts[stage] = rec
    verify_files(a.out, files)
    return files, receipts


def as_text(x):
    return "" if x is None else str(x)


def compare(records, rebuilt):
    require(len(records) == len(rebuilt), "record count changed")
    for row, check in zip(records, rebuilt):
        require(all(row[k] == as_text(v) for k, v in check.items()), "record mismatch " + str(list(row.values())[:3]))


def pilot_check(a):
    paths = []
    for ep, pilot in a.plan["training_pilot"].items():
        p = a.out / "tmp/training" / (ep + "_markers.npz")
        require(sha(p) == pilot["sha256"] and a.allowed[ep]["split"] == "train", "wrong training pilot")
        with np.load(p, allow_pickle=False) as f:
            x = f["pooled"]
        delta = x[:, 8:] - x[:, :-8]
        delta -= np.median(delta, axis=(2, 3), keepdims=True)
        scores = np.sqrt((delta ** 2).mean((2, 3)))
        d = verified(a, ep)
        np.testing.assert_array_equal(scores, [d["left"][8:], d["right"][8:]])
        require(float(scores[:, :52].min(0).max()) == pilot["early_bilateral_max"], "pilot changed")
        paths.append(p)
    return paths


def window_check(row, t, conf, source, win, previous):
    start, stop = row["start"], row["stop"]
    ids = json.loads(win["indices"])
    expected = list(range(t-(conf["T"]-1)*conf["d"], t+1, conf["d"]))
    require(ids == expected and ids == [t+k for k in conf["offsets"]] and t-31 >= start
            and start <= ids[0] <= ids[-1] == t and t+16 < stop, "frame bounds or offsets")
    times = [float(source[k-start]) for k in ids]
    h = len(ids)//2
    require(json.loads(win["source_times"]) == times and float(win["span_s"]) == times[-1]-times[0]
            and json.loads(win["first_half"]) == ids[:h] and json.loads(win["second_half"]) == ids[h:]
            and json.loads(win["phases_mod8"]) == sorted({k % 8 for k in ids})
            and win["shared_previous"] == (str(len(set(ids) & previous)) if previous else "")
            and int(win["unique"]) == len(ids) and win["padding"] == win["before_withdrawal"] == "0",
            "window timing or temporal grouping")
    bounds = [int(win[k]) for k in ("tactile_start", "tactile_stop", "target_start", "target_stop")]
    require(bounds == [t-31, t+1, t+1, t+17]
            and float(win["tactile_span_s"]) == times[-1]-source[t-31-start], "touch or action boundary")
    for name in ("over_gauze", "stand_release"):
        event = row[name]
        expect = dict(in_span=ids[0] <= event <= t, exact=event in ids, first_half=event in ids[:h],
                      second_half=event in ids[h:], tactile=t-31 <= event <= t, target=t < event <= t+16)
        require(all(int(win[name+"_"+k]) == v for k, v in expect.items()), "wrong input/target flag")
    return set(ids)


def replay(a):
    events, bursts = [], []
    totals = Counter()
    with (a.out / "frames.csv").open() as f, (a.out / "windows.csv").open() as w:
        frames, windows = csv.DictReader(f), csv.DictReader(w)
        for original in a.all_rows:
            ep = original["episode"]
            if ep not in a.allowed:
                group = []
                select(original, group)
                events.extend(group)
                continue
            r, d = a.allowed[ep], verified(a, ep)
            start, stop = r["start"], r["stop"]
            src = d["source_timestamp"]
            require(np.all(np.isfinite(src)) and np.all(np.diff(src) > 0), "unsupported clock")
            previous = {}
            for i in range(start, stop):
                frame = next(frames)
                require(frame["episode"] == ep and frame["split"] == r["split"]
                        and int(frame["frame_index"]) == int(frame["frame"]) == i
                        and float(frame["source_timestamp"]) == src[i-start], "recorder row mismatch")
                totals["recorded_rows"] += 1
                if (i-31) % 8 or i-start < 31 or i+16 >= stop:
                    continue
                totals[r["split"]+"_decisions"] += 1
                for key, conf in a.configs.items():
                    win = next(windows)
                    require(win["episode"] == ep and win["split"] == r["split"] and int(win["t"]) == i
                            and win["config"] == key, "duplicate, missing or misordered decision")
                    previous[key] = window_check(r, i, conf, src, win, previous.get(key))
                    totals["window_records"] += 1
            group, raw = changes(r, d)
            select(r, group)
            events.extend(group)
            bursts.extend(raw)
        require(next(frames, None) is None and next(windows, None) is None, "unexpected tail")
    compare(rows(a.out / "event_candidates.csv"), events)
    compare(rows(a.out / "bursts.csv"), bursts)
    full, visibility, summary = publish(a)
    compare(rows(a.out / "events.csv"), full)
    compare(rows(a.out / "visibility.csv"), visibility)
    require(summary == json.loads(load(a.out / "READY_visibility.json"))["denominators"],
            "visibility count changed")
    tables, continuous = calculate(a)
    for name, records in tables.items():
        compare(rows(a.out / name), records)
    require(continuous == json.loads(load(a.out / "continuous_summary.json")), "continuous summary changed")
    return dict(**totals, event_records=len(full), bursts=len(bursts), visibility_records=len(visibility),
                **{name: len(data) for name, data in tables.items()})


def version_info():
    packages = {name: version(name) for name in ("numpy", "h5py", "pyarrow", "Pillow", "pytest")}
    env = {k: os.environ.get(k) for k in ("CUDA_VISIBLE_DEVICES", "OMP_NUM_THREADS",
                                         "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")}
    return dict(python=platform.python_version(), packages=packages, environment=env)


def seal(a, stages, prior_files, pilot_paths, counts):
    require(not git("status", "--porcelain"), "uncommitted code")
    git("diff", "--check", BASE, "HEAD")
    sources = git("diff", "--name-only", BASE, "HEAD").splitlines()
    require(sources and all(p.startswith(("scripts/timeline_fr3_", "tests/test_timeline_fr3_"))
                            for p in sources), "unexpected source change")
    history = git("rev-list", "--reverse", BASE + "..HEAD").splitlines()
    for rec in stages.values():
        for k in ("git", "run_git"):
            if k in rec:
                require(rec[k] in history, "stage commit outside this branch")
    versions = version_info()
    require(all(v == ("" if k == "CUDA_VISIBLE_DEVICES" else "1")
                for k, v in versions["environment"].items()), "unexpected CPU environment")
    tests = load(a.out / "test_final_01.log").strip().splitlines()[-1]
    require(re.fullmatch(r"\d+ passed in [0-9.]+s", tests), "tests incomplete")
    extra = ["instructions.md", "REPORT.md", "REPRODUCE.md", "pilot.log", "sensors01.log",
             "events01.log", "timing01.log", "roles01.log", "local01.log", "labels01.log",
             "pixels01.log", "summary01.log", "test_labels_01.log", "test_summary_01.log",
             "test_final_01.log", "tmp/training/markers.log", "tmp/training/markers2.log"]
    artifacts = {a.out / n for n in list(prior_files) + extra} | set(pilot_paths)
    require(all(p.is_file() and p.stat().st_size for p in artifacts), "missing report or log")
    checks = dict(stages=list(stages), prior_hashes=len(prior_files), training_pilot_matches=len(pilot_paths),
                  replay=counts, pixels=stages["pixels"]["denominators"], prior_hashes_match=True,
                  tests=tests, git_diff_check=True, changed_only_owned_paths=True, clean_tree=True,
                  original_proxy_replay=True, source_timestamp_and_grid_replay=True,
                  all_visibility_rows_replayed=True)
    totals = dict(sensors=stages["sensors"]["denominators"], **counts)
    for split in ("train", "val"):
        totals[split] = dict(**stages["visibility"]["denominators"][split],
                             flow=stages["summary"]["denominators"][split],
                             segments=stages["events"]["denominators"][split]["segments"],
                             windows=counts[split+"_decisions"])
    verification = a.out / "verification.json"
    artifacts.add(verification)
    source_hashes = {n: sha(ROOT / n) for n in sources}
    save_json(verification, dict(checks=checks, versions=versions, source_sha256=source_hashes))
    a.receipt("final", sorted(artifacts), totals, GAPS, versions=versions, checks=checks, commits=history,
              source_sha256=source_hashes, interface_sha256=a.plan["interface_sha256"],
              stage_git={s: doc.get("run_git", doc.get("git")) for s, doc in stages.items()},
              commands="REPRODUCE.md", report="REPORT.md", verification="verification.json",
              split_scope=["train", "val"], branch=git("branch", "--show-current"))


def run(a, final=False):
    path = a.out / "READY.json"
    require(not final or not path.exists(), "final already sealed")
    files, stages = prior(a)
    pilots = pilot_check(a)
    counts = replay(a)
    print(json.dumps(dict(replayed=counts, prior_hashes=len(files), pilot=len(pilots)), indent=2))
    if final:
        seal(a, stages, files, pilots, counts)
    if path.exists():
        rec = json.loads(load(path))
        require(rec["stage"] == "final" and rec["role"] == "B" and rec["base_commit"] == BASE
                and rec["annotation_sha256"] == PIN and rec["protocol_sha256"] == a.plan["protocol_sha256"]
                and rec["configs_sha256"] == a.plan["configs_sha256"]
                and rec["checks"]["replay"] == counts, "wrong final receipt")
        require(all(rec["artifacts"][k] == v for k, v in files.items()), "missing stage output")
        verify_files(a.out, rec["artifacts"])
        verify_files(ROOT, rec["source_sha256"])
        print(len(rec["artifacts"]), "artifacts verified. READY.json", sha(path))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seal", action="store_true", help="publish the original B bundle, once")
    args = parser.parse_args()
    run(Archive(args.out), args.seal)
