"""Validate blind joins and run-length tables, then atomically publish the Recog ledger."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import os
from pathlib import Path
import re
import subprocess

from timeline_recog_inputs import (
    BASE, CAMERAS, METHOD_SHA, PROTOCOL_SHA, check, check_hash, json_at, protocol,
    read_csv, require_cpu, sha, write_json,
)
from timeline_recog_pixels import CUES, binocular

STAGES = ("interface", "schema", "method", "train_raw", "clock", "blind",
          "events", "evidence", "paths", "audit")


def receipts(out, checks):
    files = {}
    for stage in STAGES:
        name = f"READY_{stage}.json"
        r = json_at(out/name)
        check((r["role"], r["stage"], r["base"]) == ("A", stage, BASE), name)
        check(r.get("method_sha256", METHOD_SHA) == METHOD_SHA and
              r.get("protocol_sha256", PROTOCOL_SHA) == PROTOCOL_SHA, name)
        files[name] = sha(out/name)
        if stage in checks["stage_receipts"]:
            check(files[name] == checks["stage_receipts"][stage], "receipt drift")
        for k, h in r["files"].items():
            file = out/k
            check(file.resolve() == file and file.is_relative_to(out), k)
            files[k] = check_hash(file, h)
    return files


def blind_alignment(out, events):
    expected = {}
    segments = {}
    for e in events:
        uid = e["blind_id"]
        if not uid:
            continue
        check(uid not in expected, "duplicate blind identity")
        expected[uid] = e
        segments[uid] = list(range(int(e["start"]), int(e["stop"])))
    sampling = read_csv(out/"blind/sampling.csv")
    check(len(sampling) == len(expected), "sample count")
    for row in sampling:
        uid = row["blind_id"]
        event = expected.pop(uid)
        check(all(row[k] == event[k] for k in ("split", "primary", "t", "start", "stop")) and
              row["cache"] == "blind/"+uid+".npz" and
              int(row["eligible_time"]) == int(event["adjustable"] == event["tactile_reliable"] == "1"),
              "blind timing join")
    for row in read_csv(out/"blind/index.csv"):
        uid = row["blind_id"]
        check(row["cache"] == "blind/"+uid+".npz" and
              segments[uid].pop(0) == int(row["frame"]), "blind continuity")
    check(not expected and not any(segments.values()), "blind completeness")


def verify_intervals(out):
    """Require all three states and both camera streams to round-trip exactly."""
    expanded = {}
    for r in read_csv(out/"intervals.csv"):
        a, b = int(r["start"]), int(r["stop"])
        check(a < b and int(r["first_frame"]) == a and int(r["last_frame"]) == b-1, "range")
        for frame in range(a, b):
            key = (r["event_id"], frame, r["view"], r["cue"])
            check(key not in expanded, "overlapping intervals")
            expanded[key] = int(r["visible"])
    total = len(expanded)
    with (out/"visibility.csv").open() as f:
        rows = csv.DictReader(f)
        for r in rows:
            eid, t = r["event_id"], int(r["frame"])
            v = int(r["visible"])
            check(r["cue"] in CUES and r["view"] in CAMERAS, "invalid stream")
            if r["view"] == CAMERAS[0]:
                other = expanded[eid, t, CAMERAS[1], r["cue"]]
                check(expanded.pop((eid, t, "either", r["cue"])) == binocular(v, other),
                      "invalid joint visibility")
            check(expanded.pop((eid, t, r["view"], r["cue"])) == v, "interval mismatch")
    check(not expanded, "extra intervals")
    return total


def counts(out, events):
    sources = read_csv(out/"inventory.csv")
    requests = read_csv(out/"requests.csv")
    results = {}
    for part in ("train", "val", "dev"):
        inventory = [r for r in sources if r["split"] == part]
        probes = [e for e in events if e["split"] == part]
        primary = [e for e in probes if e["primary"] == "1"]
        timed = [e for e in primary if e["adjustable"] == e["tactile_reliable"] == "1"]
        check(Counter(e["episode"] for e in primary) == Counter(r["episode"] for r in inventory),
              "lost denominators")
        results[part] = dict(episodes=len(inventory), scenes=len({r["scene"] for r in inventory}),
                             imaged_episodes=sum(int(r["has_rgb"]) for r in inventory),
                             frames=sum(int(r["n_frames"]) for r in inventory),
                             clocks=sum(r["split"] == part for r in requests),
                             events=len(probes), secondary_events=len(probes)-len(primary),
                             imaged_events=sum(bool(e["blind_id"]) for e in probes),
                             physical_bilateral_events=sum(bool(e["bilateral_tick"]) for e in probes),
                             primary_readable=sum(bool(e["t"]) for e in primary),
                             primary_adjustable=len(timed), primary_placeholders=len(primary)-len(timed),
                             primary_current_reliable=sum(e["cue_reliable"] == "1" for e in timed),
                             primary_enabled_tactile_path=sum(e["tactile_path"] == "1" for e in timed)
                             if part == "dev" else None)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--test-log", type=Path, required=True)
    args = parser.parse_args()
    require_cpu()
    root = Path(os.environ["CASR_EVIDENCE_REPO"])
    run, out, log = args.run.resolve(), args.out.resolve(), args.test_log.resolve()
    check(out.is_relative_to(run/"recog") and log.is_relative_to(out/"logs"), "output root")
    check(not (out/"READY.json").exists(), "already published")
    p = protocol(root, run)
    report = json_at(out/"checks/checks.json")
    check(report["passed"] and json_at(out/"proxy_check.json")["passed"], "checks")
    files = receipts(out, report)
    for file in (out/"instructions.md", out/"REPRODUCE.md", *sorted((out/"logs").glob("*.log"))):
        files[str(file.relative_to(out))] = sha(file)
    check(files["instructions.md"] == p["prompt_sha256"], "instruction copy")
    tests = re.fullmatch(r"(\d+) passed in [0-9.]+s", log.read_text().strip().splitlines()[-1])
    check(tests and int(tests[1]) > 0, "incomplete tests")
    events = read_csv(out/"events.csv")
    blind_alignment(out, events)
    expanded = verify_intervals(out)
    denominator = counts(out, events)
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    branch = subprocess.check_output(["git", "branch", "--show-current"], text=True).strip()
    check(not subprocess.check_output(["git", "status", "--porcelain", "--", "scripts/timeline_recog_*",
                                       "tests/test_timeline_recog_*"]), "uncommitted Recog source")
    code = {str(path): sha(path) for folder, pattern in
            (("scripts", "timeline_recog_*.py"), ("tests", "test_timeline_recog_*.py"))
            for path in sorted(Path(folder).glob(pattern))}
    ready = dict(role="A", task="recog/07", stage="final", run_id=p["run_id"], base=BASE,
                 git=head, branch=branch, sealed_utc=datetime.now(timezone.utc).isoformat(),
                 protocol_sha256=PROTOCOL_SHA, configs_sha256=p["configs_sha256"],
                 schema_sha256=files["schema.json"], method_sha256=METHOD_SHA,
                 split_sha256=p["split_sha256"], versions=report["libraries"],
                 denominators=denominator, files=files, source_code_sha256=code,
                 cache_manifest="blind_manifest.csv", commands="REPRODUCE.md",
                 checks=dict(passed=True, tests_passed=int(tests[1]), test_log=str(log.relative_to(out)),
                             expanded_interval_entries=expanded, blind_joins=True, nominal_rechecks=20,
                             independent_replay="checks/checks.json", **{k: report[k] for k in (
                                 "manifest_files", "source_spot_image_count", "clip_frames", "tail_frames",
                                 "episodes", "events", "pre_action_frames", "requests_or_projections",
                                 "visibility_rows", "independent_force_replay")}),
                 gaps=[
                     "Expert decision times are offline projections. Object placement and lift use proxies.",
                     "Only four nominal runs in one scene have visual/tactile archives. Camera JPEG is lossy.",
                     "Vision lacks a tactile output path. Current cue reliability does not certify history.",
                     "No separate camera/pad timestamps. Exact surface class and learned response are unknown.",
                     "Coverage comparison, blind adjudication, validation and selection belong to integration.",
                 ])
    write_json(out/"READY.json", ready)
    print(head, sha(out/"READY.json"), denominator)


if __name__ == "__main__":
    main()
