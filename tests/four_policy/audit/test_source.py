import pytest

from four_policy.audit.common import T, U
from four_policy.audit.source import ids, relative


def test_book_path_and_receipt_identity():
    k = U, "act", 2, 8800
    assert str(relative(k)) == "grasp_classify/act_s2/8800"
    record = dict(task=U, method="act", mode="act", seed=2, train_seed=2, scene=8800,
                  scene_seed=8800, scene_id=8800, group="U1", revision="a"*40, job_sha256="e"*64,
                  checkpoint_sha256="b"*64, manifest_sha256="c"*64, completed_sha256="d"*64)
    assert ids(k, record) == record
    for field, value in (("seed", 1), ("scene_id", 8801), ("mode", "diffusion"), ("revision", "main")):
        with pytest.raises(ValueError):
            ids(k, dict(record, **{field: value}))
    with pytest.raises(ValueError):
        relative((T, "act", 2, 9100))
