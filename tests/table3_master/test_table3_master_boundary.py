"""Checks only, no model execution or policy rollouts."""
from copy import deepcopy
import itertools

import numpy as np
import pytest

from scripts.table3.controller.verify import (
    SCENES, SEEDS, TAGS, lift_index, pose_key, summarize, task_result,
)


def test_contact_and_dwell_use_horizontal_cap_and_exclude_reset():
    a = {k: np.zeros((9, 5, 2, 3, 3)) for k in ("gel_force_w", "case_force_w")}
    a.update(objects=np.zeros((9, 3, 13)), ee=np.zeros((9, 7)))
    a["objects"][1:, 1, 2] = .015
    a["case_force_w"][:, :, :, 0, 0] = 1
    assert lift_index(a) is None
    a["gel_force_w"][1:3, -1, 0, 1, 1] = -1.2
    assert lift_index(a) is None
    a["case_force_w"][4:7, 0, 1, 1, 1] = .4
    assert lift_index(a) == 4
    a["ee"][5, 0] = .061
    assert lift_index(a) is None
    a["ee"][5, 0] = 0
    a["objects"][5, 1, 2] = .014999
    assert lift_index(a) is None


def test_exact_pose_ignores_sign_and_velocity_but_not_microscopic_xyz():
    body = [0., 0., 0., 0., .6, 0., .8] + [0.]*6
    a = {k: dict(joints=[0.]*9, objects=[body.copy() for _ in range(3)],
                 destination=body.copy()) for k in ("reset", "initial")}
    b = deepcopy(a)
    b["initial"]["destination"][3:7] = [0., -.6, 0., -.8]
    b["reset"]["objects"][1][-1] = 1.
    assert pose_key(a) == pose_key(b)
    b["initial"]["objects"][0][0] += 1e-12
    assert pose_key(a) != pose_key(b)


def test_prevent_early_timeout_and_ignore_lift_as_a_success_substitute():
    e = dict(steps=552, reason="policy time limit", success=False)
    goals = [dict(success=False)] * 552
    report = dict(suite="tac_recog", task_id=7, backend="gsmini", max_steps=552,
                  score_complete=True, score_type="nominal", development_only=True,
                  status="completed", episodes_completed=1, episodes_requested=1,
                  replan_every_steps=4, control_hz=20, successes=0, success_rate=0.,
                  episodes=[e])
    assert task_result(report, goals, np.zeros(552, bool)) == 0
    e["steps"] -= 1
    with pytest.raises(ValueError, match="termination"):
        task_result(report, goals[:551], np.zeros(551, bool))
    with pytest.raises(ValueError, match="goal sequence"):
        task_result(report, goals[:551], np.ones(551, bool))


def test_interaction_and_strict_subset_keep_all_seeds_within_scene():
    data = {}
    for tag, seed, scene in itertools.product(TAGS, SEEDS, SCENES):
        data[tag, seed, scene] = dict(success=int(tag == "V" or (tag == "NF" and scene < 9100)),
                                      correct_lift=int(tag == "NF_SHARED"),
                                      pose="changed" if tag == "V_CUR" and scene < 9100 else "same")
    values = summarize(data)
    assert len(values) == 80
    assert {r["indices_sha256"] for r in values} == {
        "0584efab83399ba8e2a1ea1bb31007ddf8cba9a1f43c4b96a553adca16be2031"}
    x = {(r["contrast"], r["metric"], r["seed"], r["subset"]): r for r in values}
    delta = "(NF-NF_CUR)-(V-V_CUR)"
    a, b = [x[delta, "success", "all", k] for k in ("all", "strict")]
    assert (a["pairs"], a["delta_pp"], a["wins"]) == (60, -75., None)
    assert (b["pairs"], b["delta_pp"], b["ci95_high_pp"]) == (45, -100., -100.)
    z = x["NF-NF_SHARED", "correct_lift", 1, "all"]
    assert (z["wins"], z["ties"], z["losses"], z["delta_pp"]) == (0, 0, 20, -100.)
    # All three seeds have identical contrasts. Clustering keeps the same interval.
    for k in ("ci95_low_pp", "ci95_high_pp"):
        assert a[k] == x[delta, "success", 2, "all"][k]
