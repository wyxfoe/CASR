"""Integer-clock check on the 20 historical nominal rows. No validation or visibility scoring."""
from __future__ import annotations

import argparse
from decimal import Decimal
import json
import os
from pathlib import Path
from statistics import median
import subprocess

from timeline_recog_inputs import (BASE, METHOD_SHA, MODES, PROTOCOL_SHA, SEEDS, TABLE, TASK,
                                    check, json_at, protocol, read_csv, require_cpu, sha,
                                    write_csv, write_json)

METRICS = ("pre", "span_approach", "sample_approach", "approach_to_anchor", "two_post")
ANCHORS = ("onset", "confirmation", "bilateral", "bilateral_confirmation")


def tick(x):
    v = Decimal(x)*100
    check(v == int(v), "not on 10 ms clock")
    return int(v)


def aligned_t(tick100):
    return 4*((tick100+19)//20)


def nominal_rows(root):
    rows = [r for r in read_csv(root/TABLE) if r["group"] == "nominal" and r["task"] == TASK
            and r["policy"] in MODES and int(r["scene"]) in SEEDS]
    check(len(rows) == len({(r["policy"], r["scene"]) for r in rows}) == 20, "nominal count")
    return rows


def audit_window(approach, anchor, config):
    """The first t on the 20 Hz grid is allowed to coincide with the 100 Hz anchor."""
    t = aligned_t(anchor)
    offsets = config["offsets"]
    d, n, cut = config["d"], config["T"], config["group"]
    check(offsets == list(range(-(n-1)*d, 1, d)) and cut*2 == n, "sampling config")
    frames = [max(0, t+x) for x in offsets]
    ticks = [5*f for f in frames]
    check(ticks[-1] == 5*t and 0 <= 5*t-anchor < 20, "alignment")
    previous = {max(0, t-4+x) for x in offsets} if t >= 4 else set()
    return dict(t=t, frames=json.dumps(frames), early=json.dumps(frames[:cut]),
                late=json.dumps(frames[cut:]), frame_mod4=json.dumps(sorted({x % 4 for x in frames})),
                unique=len(set(frames)), padded=sum(t+x < 0 for x in offsets),
                shared_previous=len(previous.intersection(frames)),
                span_ms=10*(ticks[-1]-ticks[0]), pre=int(any(x < anchor for x in ticks)),
                span_approach=int(ticks[0] <= approach <= ticks[-1]),
                sample_approach=int(approach in ticks),
                approach_to_anchor=int(any(approach <= x < anchor for x in ticks)),
                two_post=int(sum(x >= anchor for x in ticks) >= 2),
                early_pre=sum(x < anchor for x in ticks[:cut]),
                late_pre=sum(x < anchor for x in ticks[cut:]))


def calculate(root, run):
    source = nominal_rows(root)
    configs = {k: v for k, v in json_at(run/"configs.json").items() if v["recog"]}
    records, gaps, delays = [], [], []
    for row in source:
        a, s = map(tick, (row["raw_approach_s"], row["first_touch_s"]))
        b = tick(row["bilateral_gel_s"]) if row["bilateral_gel_s"] else None
        gaps.append(10*(s-a))
        delays.append(10*(aligned_t(s)*5-a))
        for anchor, x in zip(ANCHORS, (s, s+4, b, None if b is None else b+4)):
            for key, cfg in configs.items():
                rec = dict(policy=row["policy"], scene=row["scene"], config=key, anchor=anchor,
                           approach_tick=a, first_touch_tick=s, anchor_tick=x, valid=int(x is not None))
                if x is not None:
                    rec.update(audit_window(a, x, cfg))
                records.append(rec)
    summary = []
    for anchor in ANCHORS:
        for key in configs:
            rows = [r for r in records if r["anchor"] == anchor and r["config"] == key and r["valid"]]
            summary.append(dict(config=key, anchor=anchor, n=len(rows), missing=len(source)-len(rows),
                                **{k: sum(r[k] for r in rows) for k in METRICS}))
    onset = {r["config"]: [r[k] for k in METRICS] for r in summary if r["anchor"] == "onset"}
    checks = {"R4": [20, 0, 0, 20, 7], "R4d7": [20, 20, 2, 20, 0],
              "R4d8": [20, 20, 5, 18, 0], "L4": [20, 20, 1, 18, 0],
              "L16": [20, 20, 6, 20, 7], "D32": [20, 20, 20, 20, 15]}
    example = {r["config"]: json.loads(r["frames"]) for r in records if r["policy"] == "query"
               and r["scene"] == "9002" and r["anchor"] == "onset"}
    checks_ok = (all(onset[k] == v for k, v in checks.items()) and
                 (median(gaps), median(delays), min(delays), max(delays)) == (745, 800, 350, 950)
                 and example["R4"] == [42, 44, 46, 48] and example["R4d8"] == [24, 32, 40, 48]
                 and all(r["frame_mod4"] == "[0]" for r in records if r["config"] == "R4d8" and r["valid"]))
    audit = dict(approach_to_onset_median_ms=median(gaps), approach_to_request_median_ms=median(delays),
                 range_ms=[min(delays), max(delays)], example_query_9002=example,
                 onset_expected=checks, onset_observed=onset, passed=checks_ok,
                 definition="Historical clock arithmetic only. Each sensitivity uses its own anchor "
                            "as the touch cutoff for both pre and post metrics, including ties in post.")
    return records, summary, audit


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    a = p.parse_args()
    require_cpu()
    root = Path(os.environ["CASR_EVIDENCE_REPO"])
    run, out = a.run.resolve(), a.out.resolve()
    check(out.is_relative_to(run/"recog"), "output")
    protocol(root, run)
    records, summary, audit = calculate(root, run)
    write_csv(out/"proxy_windows.csv", records)
    write_csv(out/"proxy_summary.csv", summary)
    write_json(out/"proxy_check.json", audit)
    check(audit["passed"], audit)
    print(audit)
    write_json(out/"READY_clock.json", dict(
        stage="clock", role="A", base=BASE, protocol_sha256=PROTOCOL_SHA, method_sha256=METHOD_SHA,
        git=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        denominators={r["anchor"]: r["n"] for r in summary if r["config"] == "R4"},
        files={k: sha(out/k) for k in ("proxy_windows.csv", "proxy_summary.csv", "proxy_check.json")},
        gaps=["Historical nominal clocks only. No decision visibility inferred."]))


if __name__ == "__main__":
    main()
