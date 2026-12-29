"""Additional natural Recog 07 position evidence at the frozen, previously unlabelled times."""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from typing import NamedTuple

from .events import check_events, evidence
from .frozen import (Final, binocular, check, clock, group_by, joined, number, read_inputs,
                     rows, seal, unique, write)
from .increment import measure_positions

NO_CHOICE = "non_nf_no_choice"
AFTER_TURN = "post_choice_turn"
FILES = ("audit.csv", "views.csv.gz", "visibility.csv.gz")
INPUTS = {"views.csv.gz", "request_audit.csv", "diagnostic_hashes.csv", "video_review.csv"}


class Plan(NamedTuple):
    identity: tuple[int, int, str]
    source: str
    times: tuple[int, ...]


def plans(final):
    """Derive both disjoint strata from the sealed episode and contact tables."""
    result = {}
    for k, e in final.episodes.items():
        if e["mode"] == "NF":
            continue
        key = final.archive[k]["key"]
        selection = number(e["selection_request_t"])
        turns = check_events(e, final.contacts[k])
        if selection is None:
            check(e["selection"] == "none" and e["no_clear_selection"] == "1"
                  and not final.annotations[k], f"unexpected no-choice episode {key}")
            result[key] = Plan(k, NO_CHOICE, tuple(range(0, int(e["steps"]), 4)))
        else:
            late = tuple(sorted(t for t in turns if t > selection))
            if late:
                result[key] = Plan(k, AFTER_TURN, late)
    for label, n, count in ((NO_CHOICE, 78, 10764), (AFTER_TURN, 18, 21)):
        items = [p for p in result.values() if p.source == label]
        check(len(items) == n and sum(len(p.times) for p in items) == count, f"wrong scope {label}")
    return dict(sorted(result.items()))


def plan(source):
    final = Final(Path(source))
    writer = csv.writer(sys.stdout, delimiter="\t", lineterminator="\n")
    writer.writerow(("key", "queue", "mode", "seed", "scene", "source", "requests", "t", "archive", "archive_sha256"))
    for key, item in plans(final).items():
        a = final.archive[item.identity]
        writer.writerow((key, a["group"], a["mode"], a["seed"], a["scene"], item.source, len(item.times),
                         joined(item.times), a["archive"], a["archive_sha256"]))


def annotate_one(source, rawscene_dir, key, out):
    """Read one verified native folder and seal one new lightweight output directory."""
    final = Final(Path(source))
    scope = plans(final)
    check(key in scope, f"key outside supplement {key}")
    item = scope[key]
    e = final.episodes[item.identity]
    out = Path(out)
    check(not out.exists() and not out.is_symlink(), f"output already exists {out.name}")
    phase = "no_choice" if item.source == NO_CHOICE else "after"
    audit, views, records = measure_positions(Path(rawscene_dir), e, key, phase, item.times)
    audit.update(queue=e["queue"], mode=e["mode"], source=item.source, measured=len(records),
                 archive_sha256=final.archive[item.identity]["archive_sha256"])
    out.mkdir(parents=True)
    write(out / "audit.csv", [audit])
    write(out / "views.csv.gz", views)
    write(out / "visibility.csv.gz", (dict(r, source=item.source) for r in records))
    seal(out)
    return out


def validate(final, audits, key, item, audit, views, records):
    """Cross-check each supplement against the earlier request audit and both image scales."""
    e = final.episodes[item.identity]
    original = audits[key]
    phase = "no_choice" if item.source == NO_CHOICE else "after"
    check(audit["key"] == key and audit["source"] == item.source and audit["registration_valid"] == "1"
          and audit["archive_sha256"] == final.archive[item.identity]["archive_sha256"]
          and audit["requests_sha256"] == original["requests_sha256"]
          and original["score_sha256"] == e["score_sha256"] and original["requests"] == e["requests"]
          and all(audit[n] == e[n] for n in ("scene", "seed", "mode", "queue", "receipt_sha256", "requests",
                                            "trajectory_sha256", "target_slot"))
          and int(audit["measured"]) == len(item.times) and int(audit["frames_annotated"]) == len(views),
          f"supplement audit mismatch {key}")
    check(tuple(int(r["t"]) for r in records) == item.times, f"wrong times {key}")
    images = {}
    for v in views:
        i = int(v["frame"])
        check(v["key"] == key and i not in images, f"wrong or duplicate frame {key}/{i}")
        pair = int(v["agent"]), int(v["wrist"])
        check(binocular(*pair) == int(v["either"]), f"binocular mismatch {key}/{i}")
        for name in ("agent", "wrist"):
            native, policy = int(v[name + "_native"]), int(v[name + "_policy"])
            check(native in (-1, 0, 1) and policy in (-1, 0, 1)
                  and int(v[name]) == (native if native == policy else -1) and v[name + "_reason"],
                  f"scale mismatch {key}/{i}")
        images[i] = pair
    issued = list(clock(e["mode"], int(e["steps"])))
    read = number(e["first_fusion_read_t"])
    needed = set(item.times)
    for t, r in zip(item.times, records):
        q = issued[t // 4]
        check(q["t"] == t and r["key"] == key and r["source"] == item.source and r["phase"] == phase
              and r["selection_request"] == "False" and all(r[n] == e[n] for n in ("mode", "scene", "seed", "queue")),
              f"wrong request {key}/{t}")
        if r["current"] == "0":
            needed.update(i for i in q["history_source_indices"] if i < t)
        check(t in images and (r["current"] != "0" or all(i in images for i in q["history_source_indices"])),
              f"missing frame {key}/{t}")
        evidence(q, images, r, None if read is None else t >= read)
        distances = json.loads(r["displacement_mm"])
        check(isinstance(distances, list) and len(distances) == len(json.loads(r["visible_past"]))
              and all(math.isfinite(x) and x >= 0 for x in distances), f"invalid displacement {key}/{t}")
    check(set(images) == needed, f"unexpected frames {key}")


def load(folder, final, audits, scope):
    sums = read_inputs(folder, set(FILES))
    tables = [group_by(rows(folder / name), lambda r: r["key"]) for name in FILES]
    check(all(set(table) == set(scope) for table in tables), "incomplete or extra supplement keys")
    audit, views, records = tables
    for key, item in scope.items():
        check(len(audit[key]) == 1, f"duplicate audit {key}")
        validate(final, audits, key, item, audit[key][0], views[key], records[key])
    return sums, tables


def merge(source, inputs, parts, out):
    """Combine exactly one sealed part per key. This step has no native-file dependency."""
    final = Final(Path(source))
    inputs, parts, out = map(Path, (inputs, parts, out))
    check(not out.exists() and not out.is_symlink(), f"output already exists {out.name}")
    read_inputs(inputs, INPUTS)
    audits = unique(rows(inputs / "request_audit.csv"), lambda r: r["key"])
    scope = plans(final)
    check({p.name for p in parts.iterdir() if p.is_dir()} == set(scope), "expected the 96 supplement directories")
    combined = [[] for _ in FILES]
    for key, item in scope.items():
        _, tables = load(parts / key, final, audits, {key: item})
        for dest, table in zip(combined, tables):
            dest.extend(table[key])
    out.mkdir(parents=True)
    for name, table in zip(FILES, combined):
        write(out / name, table)
    seal(out)
    print(f"{len(scope)} episodes, {len(combined[2])} additional requests")
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(required=True)
    for name, func, args in (("plan", plan, ()), ("one", annotate_one, ("rawscene-dir", "key", "out")),
                             ("merge", merge, ("inputs", "parts", "out"))):
        command = sub.add_parser(name)
        command.set_defaults(func=func)
        for arg in ("source", *args):
            command.add_argument("--" + arg, type=str if arg == "key" else Path, required=True)
    options = vars(parser.parse_args())
    options.pop("func")(**options)


if __name__ == "__main__":
    main()
