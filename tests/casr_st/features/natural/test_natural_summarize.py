import csv
import gzip
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.casr_st.features.natural import summarize as tables


def fixture(mode, n):
    row = dict(task="recog07", mode=mode, seed="1", scene="9000", queue="T1", key="T_999",
               t="48", executed=str(n), events="read|choice", source="natural_replay",
               checkpoint_sha256="model", receipt_sha256="episode")
    gates = np.full((20, n, 3), -1, dtype=np.float32)
    gates[..., 2] = np.arange(20)[:, None] / 20
    if mode != "V":
        gates[..., int(mode == "NF")] = .25
    history = np.zeros((20, 8, n, 64))
    for j in range(n):
        history[:, ::2, j, j] = 1
        history[:, 1::2, j, 1-j] = 1
    maps = dict(history=history, gates=gates)
    if mode != "V":
        maps.update(touch=np.full((20, 8, n, 16), 1/16))
    return row, maps


@pytest.mark.parametrize("mode", ["V", "D", "NF"])
def test_action_difference_can_cancel_when_pooling_heads(mode):
    row, maps = fixture(mode, 2)
    result, axes = tables.describe(row, "digest", maps)
    assert tuple(result) == tables.REQUEST
    assert result["action_tv"] == result["call_tv"] == 0
    assert result["action_tv_by_head"] == 1
    assert result["head_tv"] == pytest.approx(16/28)
    assert result["agentview_s0"] == 1 and result["agentview_s0_0"] == .5
    assert result["wristview_s1"] == 0 and result["wristview_s1_15"] is None
    assert (result["gf"] == .25) == (mode == "D")
    assert (result["gq"] == .25) == (mode == "NF")
    assert (result["touch_action_tv"] is None) == (mode == "V")
    assert len(axes) == 30 and all(tuple(v) == tables.AXIS for v in axes)
    assert axes[2]["axis"] == "head" and axes[2]["gh"] is None
    assert axes[-1]["axis"] == "call" and axes[-1]["gh"] == pytest.approx(.95)


def test_condition_on_group_after_pooling_and_keep_missing_pairs_empty():
    row, maps = fixture("NF", 1)
    h = maps["history"]
    h[:, 1::2, :, 1] = .25
    h[:, 1::2, :, 17] = .75
    result, axes = tables.describe(row, "digest", maps)
    assert len(axes) == 29 and result["action_tv"] is None and result["touch_action_tv"] is None
    assert result["action_tv_by_head"] is result["touch_tv_by_head"] is None
    assert result["agentview_s0"] == .625
    assert result["agentview_s0_0"] == .8
    assert result["agentview_s0_1"] == .2
    assert result["agentview_s1_1"] == 1


def test_no_silent_gaps_duplicate_inputs_or_mismatched_exports(tmp_path, monkeypatch):
    row, maps = fixture("V", 1)
    root = tmp_path / "verified"
    args = SimpleNamespace(verified=[root], out=tmp_path / "tables", source="all", allow_missing=False)
    monkeypatch.setattr(tables, "selection", lambda _: [({}, [row])])
    with pytest.raises(ValueError, match="missing verified"):
        tables.run(args)
    assert not args.out.exists()
    (root / "T_999/t048").mkdir(parents=True)
    with pytest.raises(ValueError, match="duplicate verified"):
        tables.load({}, row, [root, root])
    monkeypatch.setattr(tables, "load", lambda *args: (dict(status="replay_mismatch"), maps))
    with pytest.raises(ValueError, match="mismatched replies"):
        tables.run(args)
    for name, count in (("audit", 1), ("requests", 0), ("axes", 0)):
        with gzip.open(args.out / f"attention_{name}.csv.gz", "rt") as f:
            records = list(csv.DictReader(f))
            assert len(records) == count
            if count:
                assert records[0]["status"] == "replay_mismatch"
