"""Fixed ordering for development cases. Outcomes are descriptive, never selection criteria for models."""
from __future__ import annotations

from .events import retained
from .frozen import binocular, check, joined, unique


def cases(final, episodes, requests):
    # Resolve the reference and counterexample before inspecting attention or gate values.
    nf = sorted(k for k, e in episodes.items() if k[2] == "NF" and e["queue"] == "T2")
    # Freeze the diagnostic candidate set before the later no-choice increment.
    overlap = [k for k in nf if episodes[k]["choice_request"] is not None
               and episodes[k]["read_position"] == "history_only"]
    failed = [k for k in overlap if not episodes[k]["success"]]
    anchor = (9106, 1, "NF")
    check(anchor in overlap and failed[0] == (9104, 1, "NF"), "representatives changed")
    specs = [("anchor", anchor, ("NF", "V", "Full", "D", "DPX"), 1),
             ("first_read_failure", failed[0], ("NF",), len(failed))]
    for mode in ("D", "V"):
        for sign, tag in ((1, "win"), (-1, "loss")):
            candidates = []
            for k in nf:
                other = (*k[:2], mode)
                p = final.pairs[(*k[:2], tuple(sorted(("NF", mode))))]
                if p["physical"] == p["noise"] == "1" and episodes[k]["success"] - episodes[other]["success"] == sign:
                    candidates.append(k)
            check(candidates, f"no strict pair for {mode} {tag}")
            specs.append((f"NF_{mode}_{tag}", candidates[0], ("NF", mode), len(candidates)))
    for label, k, modes, n in specs:
        for mode in modes:
            arm = (*k[:2], mode)
            other = mode if mode != "NF" else (modes[1] if len(modes) == 2 else None)
            pair = final.pairs[(*k[:2], tuple(sorted(("NF", other))))] if other else {}
            if pair:
                check(pair["physical"] == pair["noise"] == "1", "unpaired case")
            e = episodes[arm]
            first = requests[arm][int(e["first_read_request"]) // 4]
            yield dict(case=label, candidates=n, comparator=other, **e,
                       **{f"matched_{name}": pair.get(name) for name in ("physical", "noise", "state", "rgb", "touch")},
                       sensor_clock_position=first["position"], video=final.archive[arm]["video"])


def diagnostic_rows(final, episodes, req, hashes):
    lookup = unique(hashes, lambda r: (r["key"], int(r["request_t"])))
    reasons = {
        9106: {52: "first readable wrong contact; target position only in history (latest 31)",
               72: "withdrawal request; target position absent in both",
               120: "turn toward horizontal cap; target already visible again",
               152: "horizontal selection command 152; target currently visible"},
        9104: {52: "first readable wrong contact; target position only in history (latest 31)",
               64: "wrong crosshatch selection command 66; frame 31 expired and 33 uncertain"},
    }
    for scene, steps in reasons.items():
        k = (scene, 1, "NF")
        a, e = final.archive[k], episodes[k]
        for t, reason in steps.items():
            q = req[k][t // 4]
            r = lookup.pop((e["key"], t))
            v = final.annotations[k][t // 4]
            check(q["t"] == int(v["t"]) == t, "bad representative clock")
            yield dict(key=e["key"], queue="T2", task="recog07", mode="NF", train_seed=1, scene=scene,
                       request_t=t, request_i=t // 4, reason=reason, success=a["success"], selection_t=e["choice_command"],
                       current=q["current"], visible_past=v["visible_past"], unknown_past=v["unknown_past"],
                       noise_sha256=r["noise_sha256"], prediction_sha256=r["prediction_sha256"],
                       checkpoint_sha256=a["checkpoint_sha256"], archive=a["archive"], archive_sha256=a["archive_sha256"])
    check(not lookup, "extra diagnostic requests")


def case_frames(final, episodes, req, views):
    """Frame 31 is an image. Requests 72 and 76 precede different arms' withdrawal confirmation."""
    for ref in final.case["records"]:
        k = (9106, 1, ref["mode"])
        e = episodes[k]
        key = e["key"]
        log = {int(r["request"]): r for r in final.review.get(key, [])}
        choose = int(e["choice_request"])
        check(ref["receipt_sha256"] == final.archive[k]["receipt_sha256"]
              and ref["selection_request_t"] == choose and ref["selection_t"] == int(e["choice_command"])
              and ref["success"] == bool(e["success"]) and ref["selection"] == e["choice"], "anchor mismatch")
        left, right = views[key][31]
        check(left == 1 and 31 == req[k][13]["latest_visible"], "missing target at frame 31")
        yield dict(key=key, mode=k[2], t=31, kind="image", agent=left, wrist=right, current=binocular(left, right),
                   position="", history_source_indices="", visible_past="", unknown_past="", recorded_pairs="",
                   gel_caps="", case_caps="", action="source_for_52", target="", command="", policy_uses_touch="")
        for t in sorted({52, 64, 72, 76, 84, 120, 140, 152, choose}):
            q = req[k][t // 4]
            r = log.get(t)
            if r:
                check(r["history_16"] == q["history_source_indices"] and r["current_agent"] ==
                      str(q["current_agent"]) and r["current_wrist"] == str(q["current_wrist"])
                      and r["annotated_visible_past"] == q["visible_past"], f"9106 cross-check {key}/{t}")
            action = ("choice" if q["choice"] else "turn" if q["turn_event"] else
                      "withdrawal" if q["withdrawal_events"] else "sensor_read" if q["read_events"] else "")
            yield dict(key=key, mode=k[2], t=t, kind="request", agent=q["current_agent"], wrist=q["current_wrist"],
                       current=q["current"], position=q["position"], history_source_indices=q["history_source_indices"],
                       visible_past=q["visible_past"], unknown_past=q["unknown_past"],
                       recorded_pairs=joined(c["event"] for c in final.contacts[k] if retained(t, c)),
                       gel_caps=r["gel_force_w_window_caps"] if r else "not_reviewed",
                       case_caps=r["case_force_w_window_caps"] if r else "not_reviewed",
                       action=action, target=q["choice"] or q["turn_to"], command=q["choice_command"] or q["turn_command"],
                       policy_uses_touch=q["uses_touch"])
