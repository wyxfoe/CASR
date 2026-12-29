"""CPU-only controls. Never construct a network or open the simulator."""
from copy import deepcopy
from itertools import product

import numpy as np
import pytest

from paper_nf.A.contract import (SCENES, SEEDS, SHAPES, T1, TICKS, check_packet, key, output,
                                 validate_preflight)


def test_only_missing_keys():
    valid = set()
    for seed, scene in product(SEEDS, SCENES):
        if seed == 0 and scene in T1:
            with pytest.raises(ValueError):
                key(seed, scene)
        else:
            valid.add((seed, scene, key(seed, scene)["group"]))
    assert len(valid) == 55
    assert sum(group == "T1" for _, _, group in valid) == 10
    for pair in ((0, 9005), (2, 9115), (1, 10000), (True, 9100), (3, 9100), (0, 9100.0)):
        with pytest.raises(ValueError):
            key(*pair)


def test_output_and_identity(tmp_path):
    records = [dict(checkpoint_sha256=str(s)*64) for s in SEEDS]
    path = tmp_path / "rollout/recog07/act_tactile_s1/9000"
    job = dict(seed=1, scene=9000, checkpoint_sha256="1"*64, out=str(path))
    assert output(job, records) == path
    for field, value in (("mode", "DPX"), ("mode", "act"), ("scene_id", 9001), ("seed", 2),
                         ("task", "recog03"), ("checkpoint_sha256", "2"*64), ("out", "9000")):
        with pytest.raises(ValueError):
            output(dict(job, **{field: value}), records)
    path.mkdir(parents=True)
    with pytest.raises(ValueError):
        output(job, records)


def test_native_preflight_is_complete_and_strict():
    expected = dict(revision="a"*40)
    checks = [dict(seed=s, t=t, arm_max_rad=.002, gripper_max=.009) for s, t in product(SEEDS, TICKS)]
    report = dict(passed=True, resets=0, inputs=expected, checks=checks)
    validate_preflight(report, expected)
    for field, value in (("arm_max_rad", .003), ("gripper_max", .01), ("arm_max_rad", np.nan),
                         ("t", 4), ("seed", 1)):
        bad = deepcopy(report)
        bad["checks"][0][field] = value
        with pytest.raises(ValueError):
            validate_preflight(bad, expected)
    for change in (dict(passed=False), dict(resets=1), dict(inputs={}), dict(checks=checks[:-1])):
        with pytest.raises(ValueError):
            validate_preflight(dict(report, **change), expected)


def test_four_raw_views_only():
    pixels = {k: np.zeros(shape, np.uint8) for k, shape in SHAPES.items()}
    packet = dict(state=np.zeros(9, np.float32), **pixels)
    check_packet(packet)
    for bad in (dict(packet, goal=np.zeros(1)), dict(packet, gsmini_left=np.zeros((28, 16), np.uint8)),
                dict(packet, state=np.zeros(8, np.float32)), dict(packet, wristview=pixels["gsmini_right"])):
        with pytest.raises(ValueError):
            check_packet(bad)
