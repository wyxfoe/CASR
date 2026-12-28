"""Build a portable numeric evidence packet. No raw observations or host names.

Read independent tables, the signed protocol and resource receipts. Match
trajectory, checkpoint, video and official results before a complete export.
Large public tables are gzip-compressed with a fixed timestamp. Per-request
tensor arrays remain under the run directory, identified by the audit hashes.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
from pathlib import Path
import re

from adaptive_plan import TM, UNI, encoded, emit, read, require, sha
from adaptive_provenance import safe

AUDIT = """
activity capacity_deltas contacts coverage deployment episodes exceptions fr3_demo
fr3_independent fr3_paired fr3_summary ledger online_latency paired paired_keys
paired_scenes probe_coverage probe_gates probe_gradients probe_terms probe_trajectory
reset_differences summary timing_cold timing_issues timing_steady training
unlinked_episodes unscored_episodes videos visibility
""".split()
PLAN = ("protocol.json train_plan.csv rollout_plan.csv scenes.json frozen.json sources.json "
        "commands.csv models.csv data_splits.csv deployment_replay.csv fr3_clocks.csv pathway_check.csv").split()
PROBE = ("gate_effects.csv gate_trajectory.csv gradient_summary.csv mode_summary.csv "
         "contrast_summary.csv readout.csv eligibility.csv summary.json checks.json").split()
PUBLIC_RAW = {"fr3_demo.csv", "episodes.csv", "reset_differences.csv", "archive_index.csv",
              "paired.csv", "summary.csv", "ledger.csv", "exceptions.csv", *PLAN}
COHORT = {TM: ("V", "D", "IS", "Full", "DPX"), UNI: ("V", "D", "Full", "NF")}


def rows(path):
    with path.open(encoding="utf8", newline="") as stream:
        return list(csv.DictReader(stream))


def secure(data):
    """Reject potential credentials and private infrastructure in any text artifact."""
    text = data.decode("utf8")
    safe(text)
    require(not re.search(r"(?i)://[^/\s]+@|@(?:\d{1,3}\.){3}|/run/user/|PRIVATE KEY|"
                          r"\b(?:ubuntu|root)@|authorization\s*[:=]|(?:gh[pousr]|hf)_[A-Za-z0-9]{20}", text),
            "private packet field")
    return data


def versions(path):
    # Keep the OpenCV library version and wheel build unambiguous to privacy scanners.
    versions = read(path)
    for env in versions.values():
        for name in ("opencv-python", "opencv-python-headless"):
            if env.get(name) == "4.11.0.86":
                env[name] = dict(version="4.11.0", wheel_build=86)
    return encoded(versions)


def identity(row):
    return tuple(row[k] for k in ("task", "mode", "seed", "scene"))


def index(records):
    table = {identity(row): row for row in records}
    require(len(table) == len(records), "duplicate episode")
    return table


def reconcile(audit, archive, videos, closed):
    episodes = index(rows(audit / "episodes.csv"))
    archives = index(rows(archive / "archive_index.csv"))
    media = index([r for r in rows(videos / "videos.csv") if r["status"] == "verified"])
    if closed:
        require(len(episodes) == 660 and episodes.keys() == archives.keys() == media.keys(),
                "incomplete media manifest")
    for items in (archives, media):
        for k in episodes.keys() & items.keys():
            result, record = episodes[k], items[k]
            for field in ("success", "steps", "receipt_sha256", "checkpoint_sha256",
                          "video_sha256", "score_sha256"):
                require(result[field] == record[field], f"evidence mismatch {k} {field}")
            frames = int(record.get("decoded_frames", record.get("frames")))
            require(frames == int(result["steps"]) + 1 == int(result["video_frames"]),
                    f"control clock mismatch {k}")
    return len(episodes)


def check(opt):
    closed = not opt.preview
    def match(folder, name):
        doc = read(folder / name)
        require(doc["run_id"] == opt.run.name, "wrong campaign " + name)
        return doc
    report = match(opt.audit, "audit.json")
    provenance = match(opt.provenance, "protocol.json")
    signatures = read(opt.provenance / "frozen.json")
    require(provenance["architecture"] == "adaptive_v1" and signatures == report["plan_sha256"]
            and all(sha(opt.provenance / f) == h for f, h in signatures.items()), "wrong frozen plan")
    for f, rec in report["outputs"].items():
        require(re.fullmatch("[a-z0-9_]+[.]csv", f) and sha(opt.audit / f) == rec["sha256"],
                "changed audit output " + f)
    require(report["invalid"] == 0 and report["counts"]["train"]["valid"] == 90, "invalid run")
    probes = read(opt.probes / "summary.json")
    require(probes["complete"] and not probes["issues"] and
            probes["train_plan_sha256"] == signatures["train_plan.csv"], "unverified probes")
    movie = match(opt.videos, "summary.json")
    require(movie["plan_sha256"] == signatures["rollout_plan.csv"] and not movie["invalid"], "wrong videos")
    storage = read(opt.archive / "storage.json")
    leases = read(opt.resources / "resources.json")
    n = reconcile(opt.audit, opt.archive, opt.videos, closed)
    if closed:
        require(report["complete"] and report.get("changed_tables") == [], "need two matching terminal audits")
        require(movie["complete"] and not movie["index_only"] and movie["verified"] == n
                and movie["decoded_single_frames"] == storage["frames"], "undecoded video")
        require(storage["cases"] == storage["rehash"] == n, "archive hash coverage")
        require(not leases["active"] and leases["updates"] == 720000 and leases["deployment"] == 42
                and sum(r["completed"] for r in leases["simulations"]) == n, "open leases")
    return dict(run=opt.run.name, sealed=closed, n=n, frozen=signatures)


def packet(opt):
    summary = check(opt)
    out = opt.out
    out.mkdir(parents=True, exist_ok=False)
    inventory = {}

    def add(source, name=None, compress=None):
        name = name or source.name
        require(not source.is_symlink() and re.fullmatch(r"[\w.-]+\.(json|csv)", name), "unsafe artifact")
        try:
            raw = secure(versions(source) if name == "versions.json" else source.read_bytes())
        except ValueError as exc:
            raise ValueError(f"check before disclosing {name}") from exc
        compressed = (len(raw) >= 400000 and name not in PUBLIC_RAW) if compress is None else compress
        body = gzip.compress(raw, compresslevel=7, mtime=0) if compressed else raw
        if compressed:
            name += ".gz"
        require(name not in inventory, "public name collision")
        emit(out / name, body)
        inventory[name] = dict(sha256=sha(out / name), bytes=len(body),
                               original_sha256=hashlib.sha256(raw).hexdigest(), original_bytes=len(raw))

    for name in AUDIT:
        add(opt.audit / (name + ".csv"))
    add(opt.audit / "audit.json")
    add(opt.run / "control" / "versions.json")
    for name in PLAN:
        add(opt.provenance / name)
    for f in PROBE:
        add(opt.probes / f, "fixed_" + f)
    for f in ("gradient_geometry.csv","gradient_endpoint.csv"):
        add(opt.geometry / f)
    for f in ("online_gate_axes.csv", "event_gate_pairs.csv", "event_gate_summary.csv"):
        add(opt.events / f)
    for f in ("fr3_crossed_intervals.csv", "fr3_gripper_range.csv"):
        add(opt.crossed / f)
    for f in ("archive_index.csv", "scene_geometry.csv", "storage.json"):
        add(opt.archive / f)
    for name in ("comparisons.json", "selection.json", "summary.json", "videos.csv"):
        add(opt.videos / name, "media_" + name)
    for f in ("resources.json", "leases.csv"):
        add(opt.resources / f)

    # The complete original timing records include all synchronized samples,
    # native inputs identified by hash, host class and a hashed device alias.
    clock = {(r["task"], r["mode"]): r["timing_sha256"] for r in rows(opt.audit / "timing_cold.csv")}
    for task, modes in COHORT.items():
        for m in modes:
            path = opt.run / "timing" / task / f"{m}_s0" / "timing.json"
            require(clock.get((task, m)) == sha(path), "changed timing sample")
            add(path, f"timing_{task}_{m}.json", compress=True)
    summary["files"] = inventory
    emit(out / "packet.json", encoded(summary))
    print(summary["run"], "sealed", summary["sealed"], "n", summary["n"], "objects", len(inventory))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("run", "audit", "provenance", "probes", "events", "crossed",
                "videos", "archive", "resources", "geometry", "out"):
        parser.add_argument("--" + key, required=True, type=Path)
    parser.add_argument("--preview", action="store_true", help="explicitly unsealed local rehearsal")
    packet(parser.parse_args())


if __name__ == "__main__":
    main()
