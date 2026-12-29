from collections import Counter

import pytest

from scripts.casr_st.analysis import history, pixels
from scripts.casr_st.analysis.core import (RESULTS, long_indices, new_output, rows, seal,
                                           short_indices, verify_sums)
from scripts.casr_st.analysis.events import issuing, select


def test_sealed_history_and_schedule(tmp_path):
    dest = new_output(tmp_path / "history")
    history.analyze(dest, RESULTS)
    seal(dest)
    verify_sums(dest)
    coverage = list(rows(dest / "history_coverage.csv"))
    assert [(int(r["num"]), int(r["den"]), int(r["unknown"])) for r in coverage] == [
        (8, 109, 5), (22, 109, 5), (42, 109, 11), (68, 109, 0)]
    phases = {r["scope"]: r for r in rows(dest / "history_phases.csv")}
    assert phases["no_choice"]["episodes"] == "12"
    assert phases["no_choice"]["requests"] == "1656"
    assert phases["no_choice"]["history_only"] == "35"
    assert phases["before_after_read"]["den"] == "1257"
    assert phases["before_after_read"]["conditional_den"] == "109"
    for event in ("turns", "choices"):
        assert phases[event]["conditional_pct"] == ""
    cases = [r for r in rows(dest / "replay_requests.csv") if r["mode"] == "NF"]
    assert len(set((r["key"], r["t"]) for r in cases)) == len(cases) == 278
    assert Counter(r["source"] for r in cases) == dict(reuse_example=6, natural_replay=272)
    assert {int(r["t"]) for r in cases if r["seed"] == "1" and r["scene"] == "9106"
            and r["source"] == "reuse_example"} == {52, 72, 120, 152}
    assert len(pixels.fixed(dest)) == 109
    with pytest.raises(FileExistsError):
        new_output(dest)
    (dest / "turn_delays.csv").write_text("changed")
    with pytest.raises(ValueError, match="changed"):
        verify_sums(dest)


def test_visibility_priority_and_no_imputation():
    assert history.outcome([1, 3], [1], [3]) == "visible"
    assert history.outcome([1, 3], [4], [3]) == "unknown"
    assert history.outcome([1, 3], [4], [2]) == "absent"
    with pytest.raises(ValueError):
        history.outcome([1], [1], [1])
    assert long_indices(32) == list(range(1, 32, 2))
    assert short_indices(32) == list(range(16, 32))
    item = dict(mode="NF", seed=0, scene=9000, key="case", t=32, indices="|".join(map(str, long_indices(32))),
                visible_past="1", unknown_past="", result="visible")
    data = pixels.compare([item], [])
    assert data[0]["status"] == "missing_raw"
    assert all(r["pct"] is None and r["full_fixed_pct"] is None for r in pixels.summarize(data))
    frames = [dict(key="case", frame=i, either=int(i in (1, 16)), agentview=0, wristview=int(i in (1, 16)))
              for i in pixels.source_frames([item])]
    assert pixels.compare([item], frames)[0]["short_visible"] == "16"
    bad = [{**r, "either": 0, "wristview": 0} if r["frame"] == 1 else r for r in frames]
    with pytest.raises(ValueError, match="Long reannotation"):
        pixels.compare([item], bad)


def test_issuing_clock_and_unavailable_events():
    assert [issuing(i) for i in (1, 4, 5, 244, None)] == [0, 0, 4, 240, None]
    with pytest.raises(ValueError):
        issuing(0)
    e = dict(mode="V", scene=9000, seed=1, book="T", first_read_request_t=4,
             first_rejection_request_t=None, first_next_motion_request_t=None,
             selection_request_t=8, target_lift_i=None, stable_i=None)
    plans = {4: dict(mask=1, executed=2, position="unknown")}
    events = {r["event"]: r for r in select(e, plans)}
    assert events["read"]["uses_touch"] == 0
    assert events["read"]["executed"] == 2
    assert events["choice"]["status"] == "missing_request"
    assert events["lift"]["status"] == "no_event"
    assert events["pre_read"]["status"] == "no_history"
