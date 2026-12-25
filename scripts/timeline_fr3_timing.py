"""Recompute the absolute decision grid, timestamps, phases and event anchors."""
from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

import numpy as np

from scripts.timeline_fr3_archive import Archive, STREAMS, check_slice, grid, require, rows, table
from scripts.timeline_fr3_events import verified


def compact(xs):
    return json.dumps(list(xs), separators=(",", ":"), allow_nan=False)


def describe(data):
    x = np.asarray(data, dtype=float)
    good = x[np.isfinite(x)]
    return dict(n=len(x), valid=len(good), missing=len(x)-len(good),
                **{name: float(val) for name, val in zip(("min", "p10", "p50", "p90", "max"),
                                                          np.percentile(good, (0, 10, 50, 90, 100)))})


def indices(t, row, config):
    ids = [t + offset for offset in config["offsets"]]
    require(ids == list(range(t-(config["T"]-1)*config["d"], t+1, config["d"]))
            and config["group"] * 2 == len(ids), "illegal temporal group")
    check_slice(row["start"], row["stop"], min(t - 31, ids[0]), t + 17)
    require(t % 8 == 7 and ids[-1] == t, "future input or shifted decision grid")
    return ids


def frame_rows(a, irregular, stats):
    for ep, r in a.allowed.items():
        d = verified(a, ep)
        source = d["source_timestamp"]
        dt = np.diff(source)
        for subset in (r["split"], "all"):
            s = stats[subset]
            s["dt"].extend(dt.tolist())
            s["segments"] += 1
            s["frames"] += len(source)
            for key in STREAMS:
                vals = d[key]
                s["streams"][key]["distinct"] += len(set(vals))
                s["streams"][key]["adjacent_equal"] += int(np.sum(vals[1:] == vals[:-1]))
                changes = np.flatnonzero(np.r_[True, vals[1:] != vals[:-1]])
                s["streams"][key]["max_run"] = max(s["streams"][key]["max_run"],
                    int(np.diff(np.r_[changes, len(vals)]).max()))
        for i, t in enumerate(range(r["start"], r["stop"])):
            row = dict(split=r["split"], episode=ep, frame=t, source_timestamp=float(source[i]),
                       timestamp=float(d["timestamp"][i]), frame_index=int(d["frame_index"][i]),
                       global_index=int(d["index"][i]), seconds_from_withdrawal=float(source[i]-source[0]),
                       previous_dt=None if i == 0 else float(dt[i-1]))
            if i > 0 and (not np.isfinite(dt[i-1]) or not 0 < dt[i-1] <= .05):
                irregular.append(dict(**row, previous_frame=t-1, above_100ms=int(dt[i-1] > .1)))
            for key in STREAMS:
                row[key + "_same"] = None if not i else int(d[key][i] == d[key][i-1])
            for key in ("left", "right"):
                row[key + "_rms"] = float(d[key][i]) if i >= 8 else None
            row.update(measured_open=float(d["state"][i, 7]), command_open=float(d["action"][i, 7]),
                       x=float(d["pose"][i, 0]), y=float(d["pose"][i, 1]), z=float(d["pose"][i, 2]))
            yield row


def anchor(ids, t, k):
    return dict(in_span=int(ids[0] <= k <= t), exact=int(k in ids),
                first_half=int(k in ids[:len(ids)//2]), second_half=int(k in ids[len(ids)//2:]),
                tactile=int(t-31 <= k <= t), target=int(t < k <= t+16))


def windows(a, stats):
    for ep, r in a.allowed.items():
        d = verified(a, ep)
        start, stop = r["start"], r["stop"]
        src = d["source_timestamp"]
        times = grid(start, stop)
        previous = {}
        for subset in (r["split"], "all"):
            s = stats[subset]
            s["first"].append(times[0]-start)
            s["earliest"].append(times[0]-30-start)
            s["decisions"] += len(times)
            s["step_s"].extend(np.diff(src[np.asarray(times)-start]).tolist())
        for t in times:
            touch = slice(t-31-start, t+1-start)
            sides = [len(set(d[k][touch])) for k in STREAMS[2:]]
            for subset in (r["split"], "all"):
                stats[subset]["left_distinct"].append(sides[0])
                stats[subset]["right_distinct"].append(sides[1])
                stats[subset]["touch_span"].append(float(src[t-start] - src[t-start-31]))
            for key, cfg in a.configs.items():
                ids = indices(t, r, cfg)
                mid = cfg["group"]
                actual = [float(src[i-start]) for i in ids]
                adj = len(set(ids) & previous[key]) if key in previous else None
                previous[key] = set(ids)
                span = actual[-1] - actual[0]
                checks = {}
                for name in ("over_gauze", "stand_release"):
                    checks.update({name + "_" + kind: value
                                   for kind, value in anchor(ids, t, r[name]).items()})
                local = slice(ids[0]-start, t+1-start)
                delta = np.diff(src[local])
                row = dict(split=r["split"], episode=ep, t=t, config=key, indices=compact(ids),
                           source_times=compact(actual), span_s=span, first_half=compact(ids[:mid]),
                           second_half=compact(ids[mid:]), nominal_s=(t-ids[0])/30.,
                           relative_to_withdrawal_s=actual[-1]-float(src[0]),
                           shared_previous=adj, phases_mod8=compact(sorted({i % 8 for i in ids})),
                           unique=len(set(ids)), padding=0, tactile_start=t-31, tactile_stop=t+1,
                           tactile_span_s=float(src[t-start] - src[t-start-31]),
                           left_distinct=sides[0], right_distinct=sides[1], target_start=t+1, target_stop=t+17,
                           irregular_over_50ms=int((delta>.05).sum()), gaps_over_100ms=int((delta>.1).sum()),
                           nonmonotone=int((delta<=0).sum()), before_withdrawal=int(ids[0]<start), **checks)
                for subset in (r["split"], "all"):
                    c = stats[subset]["configs"][key]
                    c["span"].append(span)
                    c["phases"].update(i % 8 for i in ids)
                    if adj is not None:
                        c["shared"][adj] += 1
                    for name in (*checks, "irregular_over_50ms", "gaps_over_100ms",
                                 "nonmonotone", "before_withdrawal"):
                        c["windows"][name] += int(row[name] > 0)
                yield row


def report(a):
    stats = {s: dict(dt=[], segments=0, frames=0, decisions=0, step_s=[], first=[], earliest=[],
                     left_distinct=[], right_distinct=[], touch_span=[],
                     streams={k: dict(distinct=0, adjacent_equal=0, max_run=0) for k in STREAMS},
                     configs={key: dict(span=[], phases=set(), shared=collections.Counter(),
                                        windows=collections.Counter()) for key in a.configs})
             for s in ("train", "val", "all")}
    irregular = []
    for name, data in (("frames", frame_rows(a, irregular, stats)), ("windows", windows(a, stats))):
        first = next(data)
        import itertools
        table(a.out / (name + ".csv"), itertools.chain([first], data), list(first))
    table(a.out / "clock_anomalies.csv", irregular,
          ["split", "episode", "frame", "source_timestamp", "timestamp", "frame_index",
           "global_index", "seconds_from_withdrawal", "previous_dt", "previous_frame", "above_100ms"])
    for subset, s in stats.items():
        require(s["decisions"] == {"train": 13201, "val": 1735, "all": 14936}[subset], "window total")
        delta = np.array(s["dt"])
        s.update(nonmonotone=int((delta<=0).sum()), over_50ms=int((delta>.05).sum()),
                 over_100ms=int((delta>.1).sum()))
        for k in ("dt", "step_s", "first", "earliest", "touch_span", "left_distinct", "right_distinct"):
            s[k] = describe(s[k])
        for key, c in s["configs"].items():
            c["span_s"] = describe(c.pop("span"))
            c["phases"] = sorted(c["phases"])
            c["nominal_s"] = -a.configs[key]["offsets"][0] / 30.
            require(c["windows"]["before_withdrawal"] == 0, "pre-withdrawal access")
    a.receipt("timing", [a.out / f"{k}.csv" for k in ("frames", "windows", "clock_anomalies")],
              stats, ["Only frame recording times. No per-device exposure timestamp or sequence id.",
                      "Over-gauze and stand release are offline anchors. Future target flags are not observations."])
    print(json.dumps(stats["all"], indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    report(Archive(parser.parse_args().out))
