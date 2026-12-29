"""Static lineage and denominators, independent of private runs and live evaluation."""
import numpy as np
import pytest

from paper_nf.A import external as ext
from paper_nf.A.weights import stats


def fixtures():
    models, history = [], []
    for task in ("recog07", "grasp_classify"):
        names = ["ACT-RGB", "DP-RGB", "ACT-Tactile"]
        if task == "grasp_classify":
            names.append("DP-Tactile")
        for name in names:
            for seed in range(3 if task == "recog07" and name == "ACT-Tactile" else 1):
                model = dict(task=task, method=name, seed=seed, weights_sha256=f"{task}/{name}/{seed}")
                models.append(model)
                if seed:
                    continue
                start = 9000 if task == "recog07" else 8800
                for scene in range(start, start+5):
                    history.append(dict(model, scene=scene, receipt="result", success=int(scene % 2 == 1),
                                        cohort="RGB" if name.endswith("RGB") else "VT"))
    return models, history


def test_static_vt_scope_matches_only_missing_weighted_keys():
    data = ext.eligibility(*fixtures())
    assert len(data) == len({(e["task"], e["method"], e["seed"], e["scene"]) for e in data}) == 150
    assert all(e["method"] in ("ACT-Tactile", "DP-Tactile") for e in data)
    candidates = {(e["seed"], e["scene"]) for e in data if e["disposition"] == "original_candidate"}
    expected = {(s, i) for s in range(3) for i in range(9100, 9115)}
    expected.update((s, i) for s in (1, 2) for i in range(9000, 9005))
    assert candidates == expected
    assert sum(e["historical_success"] is not None for e in data) == 15
    assert sum(e["historical_success"] == 0 for e in data) == 9
    missing = [e for e in data if e["disposition"] == "native_weight_unverified"]
    assert len(missing) == 80 and all(e["checkpoint_sha256"] is None for e in missing)


@pytest.mark.parametrize("bad", ["duplicate", "DPX", "RGB", "seed", "weight", "unknown"])
def test_reject_wrong_lineage_or_duplicate(bad):
    models, history = fixtures()
    if bad == "duplicate":
        history[-1] = history[-2]
    elif bad == "DPX":
        models[0]["method"] = "DPX"
    elif bad == "RGB":
        history[-1]["cohort"] = "RGB"
    elif bad == "seed":
        history[-1]["seed"] = 1
    elif bad == "weight":
        history[-1]["weights_sha256"] = models[0]["weights_sha256"]
    else:
        history[-1]["success"] = None
    with pytest.raises(ValueError):
        ext.eligibility(models, history)


def test_training_statistics_use_native_floor_and_precision():
    x = np.array([[0., 1., 2.], [0., 1.002, 3.]], np.float32)
    vt = stats({"x": x}, True)["x"]
    rgb = stats({"x": x}, False)["x"]
    np.testing.assert_array_equal(vt["std"], np.array([.01, .01, .5], "f"))
    assert vt["mean"].dtype == rgb["mean"].dtype == np.float32
    assert rgb["std"][0] == np.float32(1e-6) and 0 < rgb["std"][1] < .01
