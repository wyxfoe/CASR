"""Recount Long history from actual source indices and link turns to rejected contacts."""
from __future__ import annotations

import argparse
from collections import Counter
from statistics import median

from scripts.paper_nf.C.events import check_events
from scripts.paper_nf.C.frozen import Final, binocular

from .core import (ADAPTIVE, OLD, PAPER, PLAN, RESULTS, check, digest, fraction, group_by, ident,
                   ints, joined, key, new_output, optional, request_key, rows, seal, short_indices,
                   unique, write, write_json)
from .events import reference, schedule

WINDOWS = (4, 8, 12, 16)


def outcome(indices, visible, unknown):
    chosen = set(indices)
    check(not set(visible).intersection(unknown), "inconsistent source visibility")
    if chosen.intersection(visible):
        return "visible"
    return "unknown" if chosen.intersection(unknown) else "absent"


def classified(r):
    now = optional(r["current"])
    if now is None:
        return "unannotated"
    check(now == binocular(int(r["current_agent"]), int(r["current_wrist"])), "binocular mismatch")
    if now == 1:
        return "current"
    if now == -1:
        return "unknown"
    past = {i for i in ints(r["history_source_indices"]) if i < int(r["t"])}
    seen, uncertain = ints(r["visible_past"]), ints(r["unknown_past"])
    check((set(seen) | set(uncertain)) <= past, "unsampled frame in visibility labels")
    if not past:
        return "no_past"
    return {"visible": "history_only", "absent": "neither", "unknown": "unknown"}[
        outcome(past, seen, uncertain)]


def spans(records):
    return dict(requests=len(records), episodes=len({r["key"] for r in records}),
                scenes=len({int(r["scene"]) for r in records}))


def archive_rows(results, out, raw_roots=(), frame_manifest=None):
    episodes, clocks = reference(results)
    final = Final(results / ADAPTIVE)
    archive = {(m, i, s): a for (s, i, m), a in final.archive.items() if m in OLD}
    for (m, i, s), e in episodes.items():
        old = final.episodes[s, i, m]
        check_events(old, final.contacts[s, i, m])
        e["first_rejection_request_t"] = old["first_rejection_request_t"]
    selection, active = schedule(episodes, clocks, archive, out)
    nf = [q for k, req in clocks.items() if k[0] == "NF" for q in req.values()]
    before = [q for q in nf if q["phase"] == "before" and q["after_read"] == "1"]
    eligible = [q for q in before if q["current"] == "0" and q["position"] in ("history_only", "neither")]
    manifests = []
    sparse = unique(rows(frame_manifest), key) if frame_manifest else {}
    for k, items in sorted(group_by(eligible, key).items()):
        a = archive[k]
        folder = find_raw(raw_roots, a)
        status = "present" if folder else "missing_local"
        if frame_manifest:
            snapshot = sparse[k]
            check(snapshot["key"] == a["key"] and snapshot["archive_sha256"] == a["archive_sha256"]
                  and snapshot["available"] == "1" and int(snapshot["requests"]) == len(items), "sparse manifest")
            status = "verified_frame_votes"
        manifests.append(dict(**ident(k), key=a["key"], requests=len(items), t=joined(r["t"] for r in items),
                              raw_status=status, archive=a["archive"],
                              archive_sha256=a["archive_sha256"], receipt_sha256=a["receipt_sha256"]))
    write(out / "coverage_archives.csv", manifests)
    return nf, before, eligible, selection, active, final


def find_raw(roots, record):
    sub = f"{record['mode']}_s{record['seed']}/{record['scene']}"
    for root in roots:
        for folder in (root / sub / "rawscene", root / sub, root / record["native"],
                       root / record["key"] / "rawscene", root / record["key"]):
            if all((folder / f"raw/{c}.rgb").is_file() for c in ("agentview", "wristview")):
                return folder
    return None


def cross_events(hist, nf, final):
    all_requests = unique(nf, request_key)
    selected = {}
    for name, field in (("turns", "turn_event"), ("choices", "choice_command")):
        subset = unique((q for q in rows(hist / f"history_{name}.csv") if q["mode"] == "NF"), request_key)
        check(set(subset) == {k for k, r in all_requests.items() if r[field]}, f"missing {name}")
        for k, event in subset.items():
            req = all_requests[k]
            check(all(event[f] == req[f] for f in req), f"event/request mismatch {k}")
        selected[name] = list(subset.values())
    delays = []
    for row in selected["turns"]:
        mode, seed, scene, t = request_key(row)
        c = final.contacts[scene, seed, mode][int(row["turn_event"]) - 1]
        start = int(row["rejected_pair_start"])
        lower = max(0, t - 31)
        pair = lower <= start and start + 1 <= t
        check(c["rejection"] == "1" and int(c["touch_frame"]) == start
              and int(c["touch_confirm_frame"]) == start + 1 and int(c["next_motion_request_t"]) == t
              and int(c["next_motion_t"]) == int(row["turn_command"])
              and t - start == int(row["rejected_pair_age"]) and lower == int(row["tactile_start"])
              and int(row["tactile_end"]) == t and pair == int(row["rejected_pair_in_window"])
              and int(row["turn_pair_in_window"]) == pair, f"rejected touch attribution {request_key(row)}")
        delays.append(dict(**ident(key(row)), key=row["key"], event=c["event"], t=t,
                           command=int(row["turn_command"]), phase=row["phase"], to=row["turn_to"],
                           position=row["position"], rejected_pair_start=start, rejected_pair_end=start + 1,
                           tactile_start=lower, tactile_end=t, pair_in_window=int(pair), delay_s=(t - start) / 20,
                           withdrawal_request_t=c["withdrawal_request_t"], confirmed_i=c["withdrawal_confirm_i"],
                           read_request_t=c["read_request_t"], new_cap=c["reexploration"]))
    return selected, delays


def phase_summary(scope, data):
    counts = Counter(r["position"] for r in data)
    hits = [r for r in data if r["position"] == "history_only"]
    eligible = len(hits) + counts["neither"]
    # The unannotated post-choice tail cannot be counted as a negative.
    den = len(data) - counts["unannotated"]
    return dict(scope=scope, **spans(data), current=counts["current"], history_only=len(hits),
                neither=counts["neither"], unknown=counts["unknown"], no_past=counts["no_past"],
                unannotated=counts["unannotated"], hit_episodes=spans(hits)["episodes"],
                hit_scenes=spans(hits)["scenes"], **fraction(len(hits), den),
                conditional_num=len(hits), conditional_den=eligible,
                conditional_pct=100 * len(hits) / eligible if eligible else None)


def long_windows(eligible):
    for r in eligible:
        seen, unknown = ints(r["visible_past"]), ints(r["unknown_past"])
        source, t = ints(r["history_source_indices"]), int(r["t"])
        for n in WINDOWS:
            last = source[-n:]
            check(t - last[0] == 2 * n - 1, "unexpected padding in fixed subset")
            yield dict(**ident(key(r)), key=r["key"], t=t, frames=n, age_s=(t - last[0]) / 20,
                       indices=joined(last), visible_past=joined(sorted(set(last).intersection(seen))),
                       unknown_past=joined(sorted(set(last).intersection(unknown))),
                       result=outcome(last, seen, unknown))


def summarize_windows(windows):
    summary = []
    for n, items in sorted(group_by(windows, lambda r: r["frames"]).items()):
        counts = Counter(x["result"] for x in items)
        hits = [x for x in items if x["result"] == "visible"]
        summary.append(dict(sampling="long_suffix", frames=n, age_s=items[0]["age_s"], **spans(items),
                            **fraction(len(hits), len(items)), unknown=counts["unknown"], absent=counts["absent"],
                            hit_episodes=spans(hits)["episodes"], hit_scenes=spans(hits)["scenes"]))
    return summary


def analyze(out, results=RESULTS, raw_roots=(), *, frame_manifest=None):
    nf, before, eligible, selection, active, final = archive_rows(results, out, raw_roots, frame_manifest)
    for r in nf:
        check(classified(r) == r["position"], f"visibility mismatch {request_key(r)}")
    selected, delays = cross_events(results / PAPER / "timeline/history", nf, final)
    noc = [r for r in nf if r["phase"] == "no_choice"]
    scopes = dict(all=nf, before_choice=[r for r in nf if r["phase"] == "before"],
                  before_after_read=before, fixed_hidden=eligible,
                  before_read_first_pair=[r for r in before if r["first_pair_in_window"] == "1"],
                  before_read_any_pair=[r for r in before if r["matched_in_window"]],
                  no_choice=noc, no_choice_after_read=[r for r in noc if r["after_read"] == "1"],
                  **selected)
    phases = [phase_summary(scope, data) for scope, data in scopes.items()]
    windows = list(long_windows(eligible))
    summary = summarize_windows(windows)
    ages = [x["delay_s"] for x in delays]
    turns = {**spans(delays), "min_s": min(ages), "median_s": median(ages), "max_s": max(ages),
             "retained": sum(x["pair_in_window"] for x in delays)}
    check(spans(nf) == dict(requests=6203, episodes=60, scenes=20)
          and len(noc) == 1656 and spans(noc)["episodes"] == 12 and len(selected["choices"]) == 48,
          "NF planning or choice coverage changed")
    check(Counter(r["position"] for r in before) == dict(current=1127, history_only=68, neither=41, unknown=21)
          and spans(eligible) == dict(requests=109, episodes=12, scenes=7), "NF visibility anchors changed")
    check([(r["frames"], r["num"], r["unknown"]) for r in summary] ==
          [(4, 8, 5), (8, 22, 5), (12, 42, 11), (16, 68, 0)], "Long window anchors changed")
    check((len(ages), turns["episodes"], min(ages), median(ages), max(ages), turns["retained"]) ==
          (77, 37, 3.4, 3.6, 4.85, 0) and Counter(r["position"] for r in delays) == dict(current=71, unknown=6),
          "turn anchors changed")
    write(out / "history_phases.csv", phases)
    write(out / "history_coverage.csv", summary)
    write(out / "history_by_request.csv", windows)
    write(out / "turn_delays.csv", delays)
    write(out / "history_by_scene.csv", (dict(scene=s, **phase_summary(scope, [r for r in data if int(r["scene"]) == s]))
                                         for scope, data in scopes.items() for s in sorted({int(r["scene"]) for r in nf})))
    write_json(out / "history_checks.json", dict(plan_sha256=digest(PLAN), **spans(nf), turns=turns,
                                                 selection=len(selection), replay=len(active)))
    return eligible, final


if __name__ == "__main__":
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--results", type=Path, default=RESULTS)
    parser.add_argument("--raw-root", type=Path, action="append", default=[])
    args = parser.parse_args()
    analyze(new_output(args.out), args.results, args.raw_root)
    seal(args.out)
