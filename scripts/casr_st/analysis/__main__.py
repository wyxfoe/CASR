"""Offline Cap Retrieval release from four sealed numeric inputs. Use a fresh output directory."""
from __future__ import annotations

import argparse
import platform
import shutil
from collections import Counter
from pathlib import Path

import matplotlib
import numpy as np

from . import attention, figures, history, pixels, tables, timing
from .core import (ANALYSIS_SEED, BASELINE, DRAWS, OLD, PLAN, RESULTS, check, digest, new_output, read_json,
                   rows, seal, verify_sums, write_json)

FILES = {
    "native": ("models.csv", "per_episode.csv", "contacts.csv", "clocks.csv.gz", "source.json"),
    "same": ("frame_manifest.csv", "frame_votes.csv", "same_input_requests.csv", "same_input_coverage.csv"),
    "attention": ("attention_requests.csv.gz", "attention_axes.csv.gz"),
    "timing": ("cold.csv", "steady.csv.gz"),
}
# Double-checked against 757 paired lossless frames using the original labeler.
SAME_SHA256 = "28fe691824dfdf41d4a53713186a86ecf171931bc9cca8e8322598ef93a19827"


def copy_numeric(sources, target):
    """Allow-list files explicitly. Never copy private directories recursively."""
    new_output(target)
    for name, allowed in FILES.items():
        source, dest = sources[name], new_output(target / name)
        signed = verify_sums(source)
        check(set(signed) == set(allowed), f"unexpected {name} evidence")
        for filename in (*allowed, "READY", "SHA256SUMS"):
            check(not (source / filename).is_symlink(), "symlink in evidence")
            shutil.copyfile(source / filename, dest / filename)
        verify_sums(dest)
    check(digest(target / "same/SHA256SUMS") == SAME_SHA256, "unrecognized dual-view evidence")
    seal(target)


def status(public, inputs, complete):
    counts = read_json(public / "counts.json")
    requested = Counter(r["mode"] for r in rows(public / "replay_requests.csv"))
    measured = Counter(r["mode"] for r in rows(inputs / "attention/attention_requests.csv.gz"))
    replay = {m: dict(requested=requested[m], verified=measured[m], pending=requested[m] - measured[m])
              for m in OLD}
    local = [r for r in rows(public / "efficiency.csv") if r["clock"] == "local_plan"]
    missing = [r["mode"] for r in local if r["status"] != "verified"]
    ready = counts["complete"] and not missing and not replay["NF"]["pending"]
    if complete:
        check(ready, f"missing timed modes {missing}, pending NF requests {replay['NF']['pending']}")
    root = Path(__file__).parent
    return dict(status="complete" if ready else "preview", baseline=BASELINE, counts=counts,
                plan_sha256=digest(PLAN), scene_bootstrap=dict(seed=ANALYSIS_SEED, draws=DRAWS),
                attention=replay, local_timing_pending=missing,
                timing_cohorts=len({r["cohort"] for r in local if r["cohort"]}),
                table3="verified" if counts["table3"] else "pending_table3",
                same_input=dict(episodes=12, paired_frames=757, requests=109),
                inputs={name: digest(inputs / name / "SHA256SUMS") for name in FILES},
                analysis={p.name: digest(p) for p in sorted(root.glob("*.py"))},
                environment=dict(python=platform.python_version(), numpy=np.__version__, matplotlib=matplotlib.__version__))


def build(sources, out, complete=False, results=RESULTS):
    destination = new_output(out)
    evidence = destination / "inputs"
    copy_numeric(sources, evidence)
    native, same = evidence / "native", evidence / "same"
    tables.build_tables(native, destination, complete)
    history.analyze(destination, results, frame_manifest=same / "frame_manifest.csv")
    pixels.build(destination, same, destination)
    attention.build(destination, evidence / "attention", destination)
    timing.build(native, evidence / "timing", destination, results)
    details = status(destination, evidence, complete)
    figures.build(destination, destination, destination, destination, destination,
                  new_output(destination / "figures"))
    seal(destination / "figures")
    write_json(destination / "analysis_index.json", details)
    seal(destination)
    verify_sums(destination)
    return details


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in FILES:
        p.add_argument("--" + name, type=Path)
    p.add_argument("--inputs", type=Path, help="Rebuild a previous public release from its inputs directory")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--results", type=Path, default=RESULTS)
    p.add_argument("--complete", action="store_true", help="Require all 300 terminals, NF replay and local timing")
    args = p.parse_args()
    sources = {name: getattr(args, name) for name in FILES}
    if args.inputs:
        check(not any(sources.values()), "provide either --inputs or four sources")
        verify_sums(args.inputs)
        sources = {name: args.inputs / name for name in FILES}
    check(all(sources.values()), "provide --native, --same, --attention and --timing")
    details = build(sources, args.out, args.complete, args.results)
    print(details["status"], details["counts"], details["attention"], details["local_timing_pending"])


if __name__ == "__main__":
    main()
