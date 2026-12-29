"""Recompute Section 4.4–4.5 natural history tables from the final release and small audit tables."""
from __future__ import annotations

import argparse
from collections import Counter
from itertools import chain, groupby
from pathlib import Path

from . import supplement as supp
from .cases import case_frames, cases, diagnostic_rows
from .events import requests, summarize
from .extract import review_times
from .increment import missing
from .frozen import (MODES, SCENES, TARGET, Final, check, group_by, identity,
                     joined, number, read_inputs, rows, seal, unique, write)


def strata(episode, req):
    before = [r for r in req if r["phase"] == "before"]
    turns = [r for r in req if r["turn_event"]]
    yield "all", req
    no_choice = [r for r in req if r["phase"] == "no_choice"]
    yield "no_choice", no_choice
    yield "no_choice_after_read", [r for r in no_choice if r["after_read"] == 1]
    yield "no_choice_any_pair", [r for r in no_choice if r["matched_in_window"]]
    yield "after_choice", [r for r in req if r["phase"] == "after"]
    yield "before", before
    yield "before_after_read", [r for r in before if r["after_read"] == 1]
    yield "before_first_pair", [r for r in before if r["first_pair_in_window"]]
    yield "before_any_pair", [r for r in before if r["matched_in_window"]]
    yield "before_wrong_pair", [r for r in before if r["wrong_pair_in_window"]]
    yield "first_read", [r for r in req if r["t"] == number(episode["policy_read"])]
    yield "first_rejection", [r for r in req if r["t"] == number(episode["first_rejection_request"])]
    yield "turn", turns
    yield "first_turn", turns[:1]
    yield "turn_before", [r for r in turns if r["phase"] == "before"]
    yield "turn_after_hit", [r for r in turns if r["prior_frame"] is not None]
    yield "choice_after_hit", [r for r in req if r["phase"] == "choice" and r["prior_frame"] is not None]
    yield "turn_new", [r for r in turns if r["new_cap"] == "1"]
    yield "turn_target", [r for r in turns if r["turn_to"] == TARGET]
    yield "turn_no_choice", [r for r in turns if r["phase"] == "no_choice"]
    yield "choice", [r for r in req if r["phase"] == "choice"]


def counts(records):
    states = Counter(r["position"] for r in records)
    hits = [r for r in records if r["position"] == "history_only"]
    prior = Counter(r["prior_status"] for r in records)
    return dict(requests=len(records), episodes=len({r["key"] for r in records}),
                scenes=len({r["scene"] for r in records}), unannotated=states["unannotated"],
                unknown=states["unknown"], current=states["current"], no_past=states["no_past"],
                neither=states["neither"], eligible=len(hits) + states["neither"],
                history_only=len(hits), hit_episodes=len({r["key"] for r in hits}),
                hit_scenes=len({r["scene"] for r in hits}),
                hit_scene_ids=joined(sorted({int(r["scene"]) for r in hits})),
                expired=prior["expired"], retained=prior["retained"],
                matched_in_window=sum(bool(r["matched_in_window"]) for r in records),
                first_in_window=sum(r["first_pair_in_window"] for r in records),
                earlier_hit_with_pair=sum(r["same_pair_in_window"] is not None for r in records),
                same_pair_in_window=sum(r["same_pair_in_window"] == 1 for r in records),
                from_turn_pair_in_window=sum(r["turn_pair_in_window"] == 1 for r in records))


def coverage(episodes, req, *, extended=False):
    for g, scenes in SCENES.items():
        for mode in MODES:
            keys = [(s, i, mode) for s in scenes for i in range(3)]
            groups = {}
            for k in keys:
                for name, items in strata(episodes[k], req[k]):
                    groups.setdefault(name, []).extend(items)
            if extended:
                groups["turn_after_choice"] = [r for r in groups["turn"] if r["phase"] == "after"]
            for name, items in groups.items():
                applicable = not (mode == "V" and ("read" in name or "pair" in name))
                yield dict(queue=g, mode=mode, stratum=name, total_episodes=len(keys),
                           total_scenes=len(scenes), applicable=int(applicable), **counts(items))


def scene_coverage(episodes, req):
    for g, scenes in SCENES.items():
        for mode in MODES:
            for scene in scenes:
                keys = [(scene, i, mode) for i in range(3)]
                group = [episodes[k] for k in keys]
                record = dict(queue=g, mode=mode, scene=scene, target_slot=group[0]["target_slot"],
                              episodes=len(group), no_choice=sum(e["choice"] == "none" for e in group),
                              success=sum(e["success"] for e in group), requests=sum(e["requests"] for e in group))
                stages = [dict(strata(episodes[k], req[k])) for k in keys]
                for tag in ("before", "before_after_read", "before_any_pair", "no_choice", "turn", "choice"):
                    result = counts([r for stage in stages for r in stage[tag]])
                    for name in ("requests", "unannotated", "unknown", "current", "history_only", "hit_episodes"):
                        record[tag + "_" + name] = result[name]
                yield record


def scope_summary(req):
    """Coverage denominators across all modes, with overlapping stages listed separately."""
    all_rows = list(chain.from_iterable(req.values()))
    turns = [r for r in all_rows if r["turn_event"]]
    sources = Counter(r["source"] for r in all_rows)
    check(sources == {"original": 21358, "increment": 1656, supp.NO_CHOICE: 10764,
                      supp.AFTER_TURN: 21, "unannotated": 33114}, "release coverage mismatch")
    check(all((r["source"] == "unannotated") == (r["phase"] == "after" and not r["turn_event"])
              for r in all_rows), "wrong annotation boundary")
    check(Counter(r["phase"] for r in turns) == {"before": 424, "no_choice": 207, "after": 21},
          "wrong turn coverage")
    yield dict(stratum="all", **counts(all_rows))
    for name in ("original", "increment", supp.NO_CHOICE, supp.AFTER_TURN, "unannotated"):
        yield dict(stratum=name, **counts([r for r in all_rows if r["source"] == name]))
    for phase in ("before", "choice", "no_choice", "after"):
        yield dict(stratum=phase, **counts([r for r in all_rows if r["phase"] == phase]))
    yield dict(stratum="turn", **counts(turns))
    for phase, label in (("before", "turn_before"), ("no_choice", "turn_no_choice"), ("after", "turn_after_choice")):
        yield dict(stratum=label, **counts([r for r in turns if r["phase"] == phase]))


def windows(req):
    """Maximal consecutive runs of history-only position. Adjacent votes are not independent."""
    for items in req.values():
        for state, group in groupby(items, lambda r: r["position"]):
            if state != "history_only":
                continue
            span = list(group)
            first, last = span[0], span[-1]
            start, end = first["t"], last["t"]
            latest = max(r["latest_visible"] for r in span)
            previous = [r for r in items if r["turn_event"] and r["t"] < start]
            later = [r for r in items if r["turn_event"] and r["t"] > end]
            choice = next((r for r in items if r["phase"] == "choice" and r["t"] >= start), {})
            overlap = [r for r in span if r["turn_event"]]
            turn = later[0] if later else {}
            paired = {i for r in span for i in r["matched_in_window"].split("|") if i}

            def shared(row):
                if not row or not paired:
                    return None
                return int(bool(paired.intersection(row["matched_in_window"].split("|"))))

            yield dict(key=first["key"], queue=first["queue"], mode=first["mode"], scene=first["scene"],
                       source=first["source"], phase=first["phase"], paired_events=joined(sorted(paired)),
                       same_pair_at_next_turn=shared(turn), same_pair_at_choice=shared(choice),
                       seed=first["seed"], start=start, end=end, n=len(span),
                       before=sum(r["phase"] == "before" for r in span),
                       after_read=sum(r["after_read"] == 1 for r in span),
                       first_pair=sum(r["first_pair_in_window"] for r in span),
                       any_pair=sum(bool(r["matched_in_window"]) for r in span),
                       last_supported_frame=latest, previous_turn=previous[-1]["t"] if previous else None,
                       steps_since_turn=start - previous[-1]["t"] if previous else None,
                       first_request_without_frame=4 * ((latest + 31) // 4 + 1),
                       concurrent_turns=joined(r["t"] for r in overlap), next_turn=turn.get("t"),
                       expired_at_next_turn=int(turn["t"] - latest > 31) if turn else None,
                       choice=choice.get("t"), choice_position=choice.get("position"),
                       expired_at_choice=int(choice["t"] - latest > 31) if choice else None)


def decisions(final, req, videos, kind):
    for k, items in req.items():
        for q in items:
            if not q[kind]:
                continue
            contacts = final.contacts[k]
            if kind == "turn_event":
                c = contacts[int(q["turn_event"]) - 1]
            else:
                c = next((e for e in reversed(contacts) if e["rejection"] == "1"
                          and int(e["withdrawal_confirm_i"]) <= q["t"]), None)
            video = videos.get((q["key"], q["t"]), {})
            pad = number(c["touch_frame"]) if c else None
            age = q["t"] - pad if pad is not None else None
            applicable = c and c["read_request_t"] and q["uses_touch"]
            ids = q["matched_in_window"].split("|")
            earlier = q["earlier_hit_pairs"].split("|")
            frames = {e["event"]: f"{e['event']}@{e['touch_frame']}-{e['touch_confirm_frame']}"
                      for e in contacts if e["read_request_t"]}
            yield dict(**q, matched_pair_frames=joined(frames[i] for i in ids if i),
                       earlier_pair_frames=joined(frames[i] for i in earlier if i),
                       tactile_start=max(0, q["t"] - 31), tactile_end=q["t"],
                       rejected_event=c["event"] if c else None, rejected_cap=c["cap"] if c else None,
                       rejected_pair_start=pad, rejected_pair_age=age,
                       rejected_pair_in_window=int(c["event"] in ids) if applicable else None,
                       rejected_last_tick=c["last_tick"] if c else None,
                       last_tick_outside_window=int(int(c["last_tick"]) <= (q["t"] - 32) * 5) if c else None,
                       video_check=video.get("video_position"), video_source=video.get("source"))


def segment_summary(videos, req):
    """Keep compressed cross-checks separate, including unresolved calls and censored episodes."""
    requests_by_key = {items[0]["key"]: items for items in req.values()}
    groups = {}
    for (key, t), v in videos.items():
        q = requests_by_key[key][t // 4]
        check(q["t"] == t and q["mode"] == "NF" and all(q[n] == v[n] for n in ("scene", "seed", "queue")),
              "video identity")
        tags = [v["reason"]]
        if q["turn_event"] and v["reason"] == "no_choice":
            tags.append("turn_no_choice")
        for stage in tags:
            groups.setdefault((q["queue"], stage), []).append((q["position"], v["video_position"]))
    for (g, stage), records in sorted(groups.items()):
        original, video = (Counter(col) for col in zip(*records))
        yield dict(queue=g, mode="NF", stratum=stage, requests=len(records),
                   disagreements=sum(a != b for a, b in records),
                   **{f"{name}_{state}": tally[state] for name, tally in (("raw", original), ("video", video))
                      for state in ("current", "history_only", "neither", "unknown")})


def build(source, inputs, increment, out, supplement=None):
    final = Final(source)
    sums = read_inputs(inputs, supp.INPUTS)
    added = read_inputs(increment, {"no_choice_audit.csv", "no_choice_views.csv.gz", "no_choice_visibility.csv.gz"})
    audits = unique(rows(inputs / "request_audit.csv"), lambda r: r["key"])
    raw = group_by(rows(inputs / "views.csv.gz"), lambda r: r["key"])
    extra = unique(rows(increment / "no_choice_audit.csv"), lambda r: r["key"])
    nf = group_by(rows(increment / "no_choice_visibility.csv.gz"), identity)
    additional_views = group_by(rows(increment / "no_choice_views.csv.gz"), lambda r: r["key"])
    check(set(nf) == set(missing(final)) and not raw.keys() & additional_views.keys()
          and set(extra) == set(additional_views) == {final.archive[k]["key"] for k in nf},
          "unexpected or overlapping incremental annotations")
    views = {}
    for key, items in (raw | additional_views).items():
        index = unique(items, lambda r: int(r["frame"]))
        views[key] = {i: (int(r["agent"]), int(r["wrist"])) for i, r in index.items()}
    videos = unique(rows(inputs / "video_review.csv"), lambda r: (r["key"], int(r["t"])))
    check(set(audits) == {a["key"] for a in final.archive.values()} and set(views) <= set(audits),
          "evidence keys")
    provenance = [("source", final.sources), ("inputs", sums), ("increment", added)]
    more = {}
    if supplement is not None:
        checks, (_, images, more) = supp.load(supplement, final, audits, supp.plans(final))
        provenance.append(("supplement", checks))
        for key, items in images.items():
            target = views.setdefault(key, {})
            for row in items:
                i, pair = int(row["frame"]), (int(row["agent"]), int(row["wrist"]))
                check(target.setdefault(i, pair) == pair, f"overlapping frame mismatch {key}/{i}")
    episodes, req = {}, {}
    for k, e in sorted(final.episodes.items()):
        key = final.archive[k]["key"]
        a = audits[key]
        v = views.get(key, {})
        check(a["requests"] == e["requests"] and a["score_sha256"] == e["score_sha256"]
              and len(raw.get(key, [])) == int(a["frames_annotated"]), f"wrong audit {key}")
        if k in nf:
            b = extra[key]
            check(b["registration_valid"] == "1" and len(v) == int(b["frames_annotated"])
                  and b["requests_sha256"] == a["requests_sha256"]
                  and all(b[n] == e[n] for n in ("receipt_sha256", "target_slot", "requests", "trajectory_sha256"))
                  and all(r["phase"] == "no_choice" and r["key"] == key for r in nf[k]),
                  f"wrong no-choice audit {key}")
        annotations = nf.get(k, final.annotations[k])
        if k in nf:
            check(len(annotations) == int(e["requests"]), f"missing incremental requests {key}")
        req[k] = list(requests(e, key, final.contacts[k], annotations, v, increment=k in nf,
                               additional=more.get(key, ()), with_distances=supplement is not None))
        episodes[k] = summarize(e, key, final.contacts[k], req[k])
    expected = {(final.archive[k]["key"], t): why for k, e in final.episodes.items()
                for t, why in review_times(e, final.contacts[k], final.annotations[k]).items()}
    check({k: r["reason"] for k, r in videos.items()} == expected, "video selection mismatch")
    out.mkdir(parents=True)
    write(out / "history_events.csv", episodes.values())
    write(out / "history_requests.csv.gz", chain.from_iterable(req.values()))
    write(out / "history_turns.csv", decisions(final, req, videos, "turn_event"))
    write(out / "history_choices.csv", decisions(final, req, videos, "choice"))
    write(out / "history_windows.csv", windows(req))
    write(out / "history_coverage.csv", coverage(episodes, req, extended=supplement is not None))
    write(out / "history_scenes.csv", scene_coverage(episodes, req))
    write(out / "history_video_check.csv", segment_summary(videos, req))
    write(out / "case_selection.csv", cases(final, episodes, req))
    write(out / "case_9106.csv", case_frames(final, episodes, req, views))
    write(out / "representative_requests.csv", diagnostic_rows(
        final, episodes, req, rows(inputs / "diagnostic_hashes.csv")))
    if supplement is not None:
        write(out / "history_scope.csv", scope_summary(req))
    write(out / "history_sources.csv",
          (dict(root=root, path=path, sha256=sha) for root, files in provenance for path, sha in files.items()))
    seal(out)
    print(f"{len(episodes)} episodes, {sum(map(len, req.values()))} issued requests")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "inputs", "increment", "out"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--supplement", type=Path, help="sealed 96-episode position supplement")
    build(**vars(parser.parse_args()))
