import hashlib

import pytest

from four_policy.audit.common import ROOT, dp_noise
from four_policy.audit.receipts import combine, key, public, terminal, weights


def fake(task="grasp_classify", method="diffusion", seed=1, scene=8800):
    def digest(x):
        return hashlib.sha256(f"{task}/{method}/{seed}/{scene}/{x}".encode()).hexdigest()
    uni = task == "grasp_classify"
    return dict(task=task, method=method, seed=seed, scene=scene,
                checkpoint_sha256=hashlib.sha256(f"{task}/{method}/{seed}".encode()).hexdigest(),
                receipt_sha256=digest("receipt"), trajectory_sha256=digest("trajectory"),
                steps=300 if uni else 552, success=False, reason="step_limit" if uni else "policy time limit",
                archive_ok=0, noise_seed0=dp_noise(task, scene), official_valid=1)


def test_partial_archive_does_not_erase_a_loss():
    example = fake()
    row = public(combine(ROOT, [example])[-1])
    assert row["status"] == "valid_timeout" and row["success"] == 0
    assert row["archive_ok"] == 0 and row["choice"] == "N/A"
    assert row["book"] == "U1_dp_s1_8800" and row["method"] == "DP-VT"
    terminal("grasp_classify", 0, "early_stop", 12)
    terminal("recog07", 0, "environment termination", 12)
    with pytest.raises(ValueError):
        terminal("recog07", 0, "infrastructure failure", 12)


def test_reject_duplicate_conflict_or_ineligible_keys():
    example = fake()
    with pytest.raises(ValueError, match="duplicate"):
        combine(ROOT, [example, example])
    with pytest.raises(ValueError, match="eligible"):
        combine(ROOT, [fake(seed=0)])
    with pytest.raises(ValueError, match="conflicting"):
        key(dict(example, train_seed=2))
    with pytest.raises(ValueError, match="scope"):
        key(dict(example, method="ACT-RGB"))
    with pytest.raises(ValueError, match="checkpoint changed"):
        weights([fake("recog07", scene=9000), dict(fake("recog07", scene=9100), checkpoint_sha256="0" * 64)])


@pytest.mark.parametrize("change", [
    dict(choice="plain"), dict(scene_seed=8801), dict(noise_seed0=1), dict(video="/private/clip.mp4"),
    dict(official_valid=0), dict(native_success=True), dict(steps=0), dict(prefix_start=0),
])
def test_reject_bad_protocol(change):
    with pytest.raises(ValueError):
        combine(ROOT, [dict(fake(), **change)])
