"""CPU regression tests for sealed Recog 07 event analysis."""
import json
from pathlib import Path

import pytest

from scripts.paper_nf.C import events
from scripts.paper_nf.C.frozen import Final, binocular, clock, seal, unique, verify_requests
from scripts.paper_nf.C.increment import missing, scene_path
from scripts.paper_nf.C.report import counts, read_inputs, strata

SOURCE = Path(__file__).resolve().parents[3] / "docs/results/adaptive_20261229_013742"


@pytest.fixture(scope="module")
def final():
    return Final(SOURCE)


def test_coverage_and_no_choice(final):
    assert len(final.episodes) == 600
    assert sum(len(a) for a in final.annotations.values()) == 21358
    extra = missing(final)
    assert len(extra) == 12
    assert sum(len(list(clock("NF", int(final.episodes[k]["steps"])))) for k in extra) == 1656
    assert sum(bool(c["next_motion_request_t"]) for k in extra for c in final.contacts[k]) == 38


def test_no_implicit_choice(final):
    k = (9112, 1, "NF")
    e = final.episodes[k]
    assert not final.contacts[k] and not final.annotations[k]
    req = list(events.requests(e, "T_537", [], [], {}))
    assert len(req) == 138
    assert all(r["phase"] == "no_choice" and r["position"] == "unannotated" for r in req)
    groups = dict(strata(events.summarize(e, "T_537", [], req), req))
    assert not groups["before"] and not groups["choice"] and not groups["turn"]
    assert len(groups["no_choice"]) == 138


def test_history_clock():
    q = list(clock("NF", 54))
    assert q[0]["length"] == 0 and q[0]["history_source_indices"] == [0] * 16
    assert q[1]["history_source_indices"] == [0] * 14 + [1, 3]
    assert q[-1]["executed"] == 2
    assert q[-1]["history_source_indices"] == list(range(21, 52, 2))
    assert q[-1]["touch_indices"] == list(range(21, 53))
    assert not next(clock("V", 10))["uses_touch"]
    assert list(clock("NH", 8))[1]["history_source_indices"] == [4] * 4


def test_bad_clock_and_command(final):
    e = final.episodes[(9106, 1, "NF")]
    bad = list(clock("NF", int(e["steps"])))
    bad[0]["length"] = 1
    with pytest.raises(ValueError, match="clock"):
        verify_requests(e, bad)
    with pytest.raises(ValueError, match="issuing"):
        events.issue(121, 124, 244)
    events.issue(121, 120, 244)
    with pytest.raises(ValueError, match="duplicate"):
        unique([1, 1], lambda x: x)


@pytest.mark.parametrize("now,past,seen,uncertain,state", [
    (1, [1], [1], [], "current"),
    (0, [1, 3], [1], [3], "history_only"),
    (0, [1], [], [], "neither"),
    (0, [1], [], [1], "unknown"),
    (-1, [1], [1], [], "unknown"),
    (0, [], [], [], "no_past"),
    (None, [1], [], [], "unannotated"),
])
def test_position(now, past, seen, uncertain, state):
    assert events.position(now, past, seen, uncertain) == state
    assert (binocular(-1, 1), binocular(0, -1), binocular(0, 0)) == (1, -1, 0)


def test_9106_and_time_boundaries(final):
    k = (9106, 1, "NF")
    first = final.contacts[k][0]
    assert events.check_events(final.episodes[k], final.contacts[k])[120]["next_motion_t"] == "121"
    assert not events.retained(48, first)
    assert all(events.retained(t, first) for t in (52, 72, 80))
    assert not any(events.retained(t, first) for t in (84, 120, 152))
    assert events.prior_status(60, 31, True) == "retained"
    assert events.prior_status(64, 31, True) == "expired"
    late = dict(first, read_request_t="48")
    with pytest.raises(ValueError, match="touch confirmation"):
        events.check_events(final.episodes[k], [late] + final.contacts[k][1:])


def test_reject_unsealed_and_modified_evidence(tmp_path):
    with pytest.raises(ValueError, match="unsealed"):
        scene_path(tmp_path, (9106, 2, "NF"))
    (tmp_path / "test.csv").write_text("v\n1\n")
    seal(tmp_path)
    assert read_inputs(tmp_path, {"test.csv"})
    (tmp_path / "test.csv").write_text("v\n2\n")
    with pytest.raises(ValueError, match="changed"):
        read_inputs(tmp_path, {"test.csv"})


def test_choice_denominators_and_prior_signal(final):
    # Supply the published binocular consensus to both sides of a test fixture.
    # True camera-specific annotations are verified separately by the archive exporter.
    for queue, expected in (("T1", (582, 14, 10, 6, 13, 2, 1)), ("T2", (1282, 78, 58, 34, 35, 10, 1))):
        q = []
        for k, e in final.episodes.items():
            if k[2] != "NF" or e["queue"] != queue or not e["selection_request_t"]:
                continue
            frames = {}
            for a in final.annotations[k]:
                frames[int(a["t"])] = (int(a["current"]),) * 2
                if a["current"] == "0":
                    seen, uncertain = map(json.loads, (a["visible_past"], a["unknown_past"]))
                    for j in json.loads(a["past"]):
                        frames[j] = (1 if j in seen else -1 if j in uncertain else 0,) * 2
            q.extend(events.requests(e, final.archive[k]["key"], final.contacts[k], final.annotations[k], frames))
        before = [r for r in q if r["phase"] == "before"]
        hits = [r for r in before if r["position"] == "history_only"]
        choice = counts([r for r in q if r["phase"] == "choice"])
        assert (len(before), len(hits), sum(r["after_read"] for r in hits),
                sum(bool(r["matched_in_window"]) for r in hits), choice["requests"],
                choice["expired"], choice["same_pair_in_window"]) == expected


def test_no_choice_does_not_enter_before_counts(final):
    k = (9112, 1, "NF")
    e = final.episodes[k]
    # A synthetic hidden current at t=4 can recover a position even with no choice.
    annotations, views = [], {}
    for q in clock("NF", int(e["steps"])):
        t = q["t"]
        past = sorted({x for x in q["history_source_indices"] if x < t})
        views[t] = (0, 0) if t == 4 else (1, 0)
        seen = [0, 1] if t == 4 else []
        annotations.append(dict(t=str(t), current=str(views[t][0]), hidden_both=str(t == 4),
                                past=json.dumps(past), visible_past=json.dumps(seen), unknown_past="[]",
                                at_or_after_read="", history_supplies_position="True" if seen else "",
                                selection_request="False"))
    views.update({0: (1, 0), 1: (1, 0), 3: (0, 0)})
    req = list(events.requests(e, "T_537", [], annotations, views, increment=True))
    episode = events.summarize(e, "T_537", [], req)
    assert episode["before"] == episode["history_only"] == 0
    assert episode["no_choice_history_only"] == 1 and episode["choice"] == "none"
    assert not any(r["phase"] == "choice" for r in req)
    with pytest.raises(ValueError, match="annotation times"):
        list(events.requests(e, "T_537", [], annotations[:-1], views, increment=True))
