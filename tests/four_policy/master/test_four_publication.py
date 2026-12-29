"""The published inputs keep terminal and weight identities distinct."""
from pathlib import Path
import pytest

from scripts.four_policy.master.publication import protocol, unique
from scripts.four_policy.master.plan import ALL, TRAIN, SCENES


def test_every_authorized_pair_has_its_native_prefix():
    root=Path(__file__).resolve().parents[3]/"docs/results/four_policy_20261230_012340"
    weights=unique(root/"checkpoint_manifest.csv", {k[:3] for k in ALL}, False)
    assert {k for k,v in weights.items() if v["status"]=="verified_supplement"} == set(TRAIN)
    cases=list(protocol(weights))
    assert len(cases) == 8
    for c in cases:
        u=c["task"]=="grasp_classify"
        dp=c["method"]=="DP-VT"
        assert c["start"] == int(dp)
        assert c["stop"]-c["start"] == (8 if u else 4)
        assert c["first_command"] == ("q[t+1]" if u else "A[t]")
        if dp:
            assert c["first_raw_slot"] == ("q[t]" if u else "A[t-1]")
    cover=unique(root/"coverage_before.csv",ALL)
    assert sum(r["source"]=="prior" for r in cover.values()) == 220
    assert set(v["queue"] for v in cover.values()) == set(SCENES)


def test_duplicated_outcome_is_rejected(tmp_path):
    p=tmp_path/"d.csv"
    p.write_text("task,method,train_seed,scene_id\n"+2*"recog07,ACT-VT,0,9000\n")
    with pytest.raises(ValueError,match="duplicate or missing"):
        unique(p,{("recog07","ACT-VT",0,9000)})
