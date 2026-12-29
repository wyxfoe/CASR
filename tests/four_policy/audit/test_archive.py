import json

import numpy as np

from four_policy.audit.archive import incomplete, initial_pairs
from four_policy.audit.common import NA, U


def test_terminal_survives_missing_requests(tmp_path):
    k = U, "diffusion", 1, 8800
    item = dict(task=U, method=k[1], train_seed=1, scene_seed=k[3], scene_id=k[3], group="U1",
                mode=k[1], scene=k[3], seed=1, revision="0"*40, manifest_sha256="1"*64,
                completed_sha256="2"*64, checkpoint_sha256="3"*64, job_sha256="4"*64,
                steps=12, reason="early_stop", success=False, official_valid=True)
    (tmp_path/"terminal.json").write_text(json.dumps(item))
    row, pose = incomplete(tmp_path, k, "U1_dp_s1_8800", {})
    assert row["status"] == "valid_failure" and row["success"] == 0 and row["archive_ok"] == 0
    assert pose is None and row["noise_seed0"] == NA and row["terminal_recomputed"] == 0


def test_measured_reset_pair_is_same_seed_and_scene():
    a, b, c = [(U, m, s, 8800) for m, s in (("NF", 0), ("act", 0), ("diffusion", 2))]
    objects = np.array([[0., 0., 0., 1., 0., 0., 0.]])
    poses = {a: (np.zeros(7), objects), b: (np.ones(7)*.001, objects.copy()), c: (np.zeros(7), objects)}
    poses[b][1][0, 0] = .003
    row, = initial_pairs(poses, {a: "a", b: "b", c: "c"})
    assert row["target_xyz_mm"] == 3 and row["joint_linf_mrad"] == 1 and row["control"] == "ACT-VT"
