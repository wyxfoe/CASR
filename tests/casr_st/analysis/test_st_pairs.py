import numpy as np
import pytest

from scripts.casr_st.analysis.core import ANALYSIS_SEED, DRAWS, SCENES, SEEDS
from scripts.casr_st.analysis.native import POSE_FIELDS, poses, sampling, validate_variant, variant
from scripts.casr_st.analysis.paired import CONTRASTS, common, draws, estimate, paired
from scripts.casr_st.analysis.tables import event_counts, scores


def sample(mode, seed, scene, score, lift=1, strict="same"):
    return dict(mode=mode, seed=seed, scene=scene, success=str(score), correct_lift=str(lift),
                first_noise_sha256="same", first_rgb_sha256=mode, **dict.fromkeys(POSE_FIELDS, strict))


def test_common_scene_bootstrap_matches_direct_resampling():
    x = {(s, i): ((s+i) % 3 == 0) - ((s+2*i) % 5 == 0) for s in SCENES for i in SEEDS}
    result = estimate(x)
    means = np.array([sum(x[s, i] for i in SEEDS)/3 for s in SCENES])
    ref = np.random.default_rng(ANALYSIS_SEED).choice(means, (DRAWS, 20)).mean(1)
    np.testing.assert_allclose([result["ci95_low_pp"], result["ci95_high_pp"]],
                               100*np.quantile(ref, [.025, .975]), atol=1e-12)
    assert result["delta_pp"] == pytest.approx(means.mean()*100)
    assert result["pairs"] == 60 and result["clusters"] == 20
    assert np.all(draws().sum(1) == 20)


def test_interactions_use_only_common_keys_with_equal_scene_weights():
    index = {}
    for seed in SEEDS:
        for scene in (9000, 9100):
            for mode, score in zip(CONTRASTS["T_NF-T_V"], (1, 0, 0, int(scene == 9000))):
                index[mode, seed, scene] = sample(mode, seed, scene, score)
    del index["V_SHORT", 1, 9000], index["V_SHORT", 2, 9000]
    index["NF", 0, 9000]["reset_joints_sha256"] = "different"
    effects, cells, _ = paired(index)
    def result(name, subset="all"):
        return next(r for r in effects if r["contrast"] == name and r["metric"] == "success"
                    and r["subset"] == subset and r["seed"] == "all")
    r = result("T_NF-T_V")
    assert (r["pairs"], r["clusters"], r["delta_pp"], r["pooled_delta_pp"]) == (4, 2, 150, 125)
    assert r["wins"] is None and r["status"] == "exploratory"
    assert result("T_NF-T_V", "strict")["delta_pp"] == 100
    assert result("T_NF-T_V", "strict")["ci95_low_pp"] is None
    assert result("T_NF")["wins"] == 6
    assert result("T_V")["losses"] == 1 and result("T_V")["ties"] == 3
    assert result("S_NF-S_V")["delta_pp"] is None
    assert result("NF_long_minus_current")["status"] == "pending_table3"
    assert sum(c["delta_pp"] for c in cells if c["contrast"] == "T_V" and c["seed"] == "all"
               and c["subset"] == "all") == pytest.approx(result("T_V")["delta_pp"])
    index["V_SHORT", 0, 9000]["first_noise_sha256"] = "other"
    with pytest.raises(ValueError, match="noise"):
        common(index, CONTRASTS["T_NF-T_V"], "success")


def test_antipodal_rotations_missing_data_and_sampling():
    state = dict(joints=[0.]*9, objects=[[1, 2, 3, 1, 0, 0, 0]+[0]*6 for _ in range(3)],
                 destination=[0, 0, 0, 0, -1, 0, 0]+[0]*6)
    a = poses(dict(reset=state, initial=state))
    state["objects"][0][3] = -1
    state["destination"][4] = 1
    state["joints"][0] = -0.
    assert a == poses(dict(reset=state, initial=state))
    state["joints"][0] = 1e-12
    assert a != poses(dict(reset=state, initial=state))
    assert event_counts([dict(m=v) for v in ("1", "0", "-1", "")], "m") == dict(
        num=1, den=2, unknown=1, ineligible=1)
    assert scores({}, {})[0][0]["success_pct"] is None
    assert sampling("V_CUR", 52)["rgb_indices"] == [52]*17
    assert sampling("V_SHORT", 52)["rgb_indices"] == list(range(36, 53))
    assert sampling("NF_SHORT", 52)["touch_indices"] == list(range(21, 53))
    assert not sampling("V_SPAVG", 52)["uses_touch"]
    assert sampling("D_SPAVG", 52)["uses_touch"]
    with pytest.raises(ValueError):
        validate_variant(dict(ablation_id="V_SHORT", **variant("V_SHORT")), "V_SPAVG")
