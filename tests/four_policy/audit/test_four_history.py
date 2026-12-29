from collections import Counter

import pytest

from four_policy.audit.common import ALL, HISTORY, NEW, NEW_MODELS, dp_noise, flag, index
from four_policy.audit.history import historical


def test_frozen_intersection():
    rows = historical()
    observed = {(r["task"], r["method"], r["seed"], r["scene"]) for r in rows}
    assert observed == HISTORY
    assert len(observed) == len(rows) == 220
    assert len(ALL) == 300 and ALL - observed == NEW and len(NEW_MODELS) == 7
    assert len({r["checkpoint_sha256"] for r in rows}) == 17
    assert Counter(r["policy"] for r in rows) == {"ACT-VT": 65, "DP-VT": 5, "Vision": 75, "CASR": 75}
    assert sum(r["success"] for r in rows) == 103
    assert sum(r["limitation"] != "N/A" for r in rows) == 5
    assert sum(r["video_sha256"] == "N/A" for r in rows) == 4
    assert sum(r["success"] for r in rows if r["queue"] == "T2" and r["method"] == "act") == 1


def test_noise_and_key_semantics():
    assert [dp_noise("recog07", 9000, t) for t in (0, 4)] == [3461913916, 2194370095]
    assert [dp_noise("grasp_classify", 8800, t) for t in (0, 8)] == [3368463095, 2066172333]
    assert flag("False") == 0
    with pytest.raises(ValueError, match="binary"):
        flag("N/A")
    with pytest.raises(ValueError, match="duplicate"):
        index([{"k": 1}, {"k": 1}], lambda x: x["k"])
