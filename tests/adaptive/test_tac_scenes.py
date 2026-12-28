from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import adaptive_tac_scenes as scenes


def test_nominal_development_only():
    assert scenes.T1 == tuple(range(9000, 9005))
    assert len(set(scenes.SCENES)) == 20
    for scene in scenes.SCENES:
        assert scenes.key("Full", 0, scene)["scene"] == scene
    for mode, seed, scene in [("D", True, 9000), ("Full", 3, 9000), ("query", 1, 9000),
                              ("D", 0, 10000), ("D", 0, 9000.), ("V", 2, 1201007)]:
        with pytest.raises(ValueError):
            scenes.key(mode, seed, scene)


def test_common_translation_keeps_slot_identity():
    base = np.array([[.05, -.05], [.17, -.05], [.11, .08], [.04, -.24]])
    points = base[[2, 0, 1, 3]] + [-.012, .016]
    found = scenes.layout(points, base)
    assert found["permutation"] == "201" and found["target_slot"] == 0
    poses = {k: {"position": xy.tolist() + [.42]} for k, xy in zip(scenes.OBJECTS, points)}
    reset = dict(objects=points[:3].astype("f"), destination=points[3].astype("f"))
    assert scenes.compare_reset(dict(**found, poses=poses), reset)["matches"]
    reset["objects"][1, 0] += .001
    assert not scenes.compare_reset(dict(**found, poses=poses), reset)["matches"]
    with pytest.raises(ValueError):
        scenes.layout(points[[0, 0, 2, 3]], base)
