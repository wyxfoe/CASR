"""Freeze natural event selection before joining any attention or new results."""
from __future__ import annotations

from .core import (CASES, OLD, PAPER, SCENES, SEEDS, TASK, check, group_by, ident, joined, key,
                   long_indices, optional, request_key, rows, unique, verify_sums, write)

EVENTS = ("pre_read", "read", "withdrawal", "turn", "choice", "lift", "placement")


def issuing(state):
    if state is None:
        return None
    check(state > 0, "post-command state must be positive")
    return ((state - 1) // 4) * 4


def select(e, requests):
    """Use readable sensor time for V as well. V never consumes the tactile packet."""
    read = optional(e["first_read_request_t"])
    times = (None if read is None else read - 4, read, optional(e["first_rejection_request_t"]),
             optional(e["first_next_motion_request_t"]), optional(e["selection_request_t"]),
             issuing(optional(e["target_lift_i"])), issuing(optional(e["stable_i"])))
    for event, t in zip(EVENTS, times, strict=True):
        record = requests.get(t)
        if t is None:
            status = "no_event"
        elif t <= 0:
            status = "no_history"
        elif not record:
            status = "missing_request"
        else:
            status = "eligible" if int(record["mask"]) else "no_history"
        yield dict(**ident(key(e)), key=e["book"], event=event, t=t, status=status,
                   executed=int(record["executed"]) if record else None,
                   position=record["position"] if record else None, uses_touch=int(e["mode"] != "V"),
                   historical_example=int((*key(e), t) in CASES))


def reference(results):
    root = results / PAPER
    verify_sums(root / "tables", "0c2b6459c6cd1e5d7f65826c76670853ee5f048d2f13dd8fc5baff3c92520c74",
                ["per_episode.csv", "checkpoint_manifest.csv", "stage_metrics.csv"])
    hist = root / "timeline/history"
    verify_sums(hist, "fc939e2aea7d9158026aac1fa11d9a0a434cb2fccaeb1b79c2569a1091a9a9e4")
    episodes = unique((r for r in rows(root / "tables/per_episode.csv")
                       if r["mode"] in OLD and r["task"] == TASK), key)
    check(set(episodes) == {(m, i, s) for m in OLD for i in SEEDS for s in SCENES}, "old episode grid")
    requests = group_by((r for r in rows(hist / "history_requests.csv.gz") if r["mode"] in OLD), key)
    check(requests.keys() == episodes.keys(), "history key mismatch")
    result = {}
    for k, e in episodes.items():
        req = unique(requests[k], lambda r: int(r["t"]))
        n, read, choice = int(e["steps"]), optional(e["first_fusion_read_t"]), optional(e["selection_request_t"])
        check(sorted(req) == list(range(0, n, 4)), f"request gap {k}")
        for t, r in req.items():
            phase = "no_choice" if choice is None else "before" if t < choice else "choice" if t == choice else "after"
            check(r["key"] == e["book"] and r["queue"] == e["queue"] and r["phase"] == phase
                  and optional(r["after_read"]) == (None if read is None else int(t >= read))
                  and r["history_source_indices"] == joined(long_indices(t))
                  and int(r["executed"]) == min(4, n - t) and int(r["mask"]) == int(t > 0)
                  and int(r["length"]) == min(31, t), f"unmatched planning clock {k}/{t}")
        result[k] = req
    return episodes, result


def schedule(episodes, clocks, archive, out):
    selection, active = [], []
    for k in sorted(episodes):
        e, a, req = episodes[k], archive[k], clocks[k]
        check(e["book"] == a["key"] and all(e[name] == a[name] for name in
              ("receipt_sha256", "score_sha256", "checkpoint_sha256")), f"archive mismatch {k}")
        events = list(select(e, req))
        selection.extend(events)
        eligible = group_by((r for r in events if r["status"] == "eligible"), request_key)
        for rk in sorted(eligible):
            t = rk[-1]
            active.append(dict(**ident(k), t=t, key=a["key"], events=joined(v["event"] for v in eligible[rk]),
                               executed=req[t]["executed"], history_source_indices=req[t]["history_source_indices"],
                               source="reuse_example" if rk in CASES else "natural_replay",
                               checkpoint_sha256=e["checkpoint_sha256"], receipt_sha256=e["receipt_sha256"],
                               archive=a["archive"], archive_sha256=a["archive_sha256"]))
    check(CASES <= {request_key(r) for r in active}, "example request lost")
    write(out / "event_selection.csv", selection)
    write(out / "replay_requests.csv", active)
    return selection, active
