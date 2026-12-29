import numpy as np
import pytest

from scripts.casr_st.analysis.attention import conditional, scene_means, summarize, tv
from scripts.casr_st.analysis.core import ADAPTIVE, RESULTS, read_json, rows
from scripts.casr_st.analysis.timing import distribution, local_data


def test_conditional_and_prefix_gates():
    probabilities = np.zeros(64)
    probabilities[0], probabilities[4], probabilities[16] = .15, .05, .8
    p = conditional(probabilities)
    assert p["agentview_s0"] == pytest.approx(.2)
    assert p["agentview_s0_0"] == pytest.approx(.75)
    assert p["wristview_s1_0"] is None
    probabilities[63] = 1e-15
    assert conditional(probabilities)["wristview_s1_15"] is None
    req = dict(mode="NF", seed=1, scene=9106, t=52, key="test", executed=1)
    history = np.zeros((20, 8, 16, 64))
    history[:, :, 0, :] = probabilities
    history[:, :, 1:, 17] = 1
    gates = np.zeros((20, 16, 3))
    gates[..., 0] = -1
    gates[:, 0, 1] = .7
    main, axes = summarize(req, history, gates)
    assert main["gq"] == pytest.approx(.7) and main["gf"] is None and main["action_tv"] is None
    assert main["agentview_s0"] == pytest.approx(.2)
    assert len(axes) == 29
    bad = history.copy()
    bad[1, 0, 0] = 0
    with pytest.raises(ValueError, match="softmax"):
        summarize(req, bad, gates)
    with pytest.raises(ValueError, match="inactive"):
        summarize(req, history, np.zeros_like(gates))


def test_scene_weighting_and_tv():
    assert tv(np.eye(4)) == pytest.approx(1.)
    data = [dict(scene=9000, mode="NF", seed=0, value=1),
            dict(scene=9001, mode="NF", seed=1, value=0), dict(scene=9001, mode="NF", seed=2, value=0)]
    assert scene_means(data, ["value"]) == {"value": .5}


def test_component_isolation_and_real_timing_sources():
    assert distribution([199., 200., 201.])["over_deadline"] == 1
    with pytest.raises(ValueError, match="duration"):
        distribution([1., np.nan])
    src = RESULTS / ADAPTIVE / "data"
    for mode, expected in (("V", 127.32669575), ("D", 137.43068835)):
        data = read_json(src / f"timing_recog07_{mode}.json.gz")
        model = next(m for m in rows(src / "models.csv") if m["task"] == "recog07"
                     and m["mode"] == mode and m["seed"] == "0")
        cold, samples = local_data(data, model, mode, "adaptive")
        assert cold["n"] == 100
        total = distribution([s["wall_ms"] for s in samples if s["phase"] == "local_plan"])
        assert total["p95_ms"] == pytest.approx(expected)
        data["task"] = "univtac_grasp_classify"
        with pytest.raises(ValueError, match="timing protocol"):
            local_data(data, model, mode, "adaptive")

def test_paired_events_do_not_require_equal_clocks_or_known_positions():
    from scripts.casr_st.analysis.attention import matched_events

    base = dict(event="read", seed="1", scene="9104", executed="4", status="pending_replay")
    selection = [dict(base, mode="NF", t="52", position="history_only"),
                 dict(base, mode="D", t="48", position="current"),
                 dict(base, mode="V", t="52", position="unknown")]
    direct, vision = matched_events(selection, {})
    assert direct["lag_s"] == -.2 and direct["same_position_class"] == 0
    assert vision["same_t"] == 1 and vision["same_position_class"] is None
    assert vision["both_verified"] == 0 and direct["agentview_s0"] is None
    selection[0]["status"] = "no_event"
    assert not list(matched_events(selection, {}))


def test_mistimed_replay_and_draw_rejected():
    src = RESULTS / ADAPTIVE / "data"
    raw = read_json(src / "timing_recog07_V.json.gz")
    model = next(m for m in rows(src / "models.csv") if m["task"] == "recog07"
                 and m["mode"] == "V" and m["seed"] == "0")
    from copy import deepcopy
    bad = deepcopy(raw)
    bad["input_sha256"]["replay.npz"] = "0"*64
    with pytest.raises(ValueError, match="timing tape"):
        local_data(bad, model, "V", "adaptive")
    raw["initial_plans"][-1]["noise_sha256"] = "0"*64
    with pytest.raises(ValueError, match="paired draw"):
        local_data(raw, model, "V", "adaptive")
