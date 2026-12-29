import importlib
import sys
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def protocol(monkeypatch):
    if str(Path(__file__).resolve().parents[2]/"scripts") not in sys.path:
        monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2]/"scripts"))
    return importlib.import_module("scripts.table3.protocol")


def test_grid_excludes_history_and_binds_both_schedules(protocol):
    train, roll = protocol.grid({"run_id":"table3_20261230_020507"})
    assert len(train) == len({a["config_hash"] for a in train}) == 12
    assert len(roll) == len({b["config_hash"] for b in roll}) == 240
    assert set(a["mode"] for a in train) == {"V_CUR", "NF_CUR", "NF_SHARED", "NF_POST"}
    assert len(set(r["mode"] for r in roll[:4])) == 4
    for job in train:
        cases = [r for r in roll if r["train_hash"] == job["config_hash"]]
        assert [r["scene_id"] for r in cases] == [*range(9000, 9005), *range(9100, 9115)]
        assert all(job["train_seed"] == k["train_seed"] and job["mode"] == k["mode"] for k in cases)


@pytest.mark.parametrize("m,s,c", [("V",0,9000), ("NH",0,None), ("NF",1,None),
                                  ("DPX",2,9114), ("NF_POST",True,9003), ("V_CUR",2,9005)])
def test_supplement_rejects_out_of_scope_before_reading_disk(protocol, tmp_path, m, s, c):
    with pytest.raises(ValueError, match="outside supplement"):
        protocol.check(tmp_path, "recog07", m, s, c)


def test_same_shape_wrong_variant_is_rejected(protocol, tmp_path, monkeypatch):
    import scripts.table3.gates as g
    p = tmp_path/"train/recog07/NF_POST_s0"
    p.mkdir(parents=True)
    (tmp_path/"control").mkdir()
    for f in (tmp_path/"control/protocol.json", p/"manifest.json"):
        protocol.emit(f, protocol.encoded(dict(source_manifest="m", split_sha256="s",
                                              init_tensors={}, training_revision="r", sensor_sha256="z",
                                              task="recog07", mode="NF_POST", seed=0, readout={},
                                              ablation_id="NF_POST", parent_mode="NF")))
    monkeypatch.setattr(g, "reference", lambda *a: {"init_tensors":{}})
    done = dict(sha256={"manifest.json":protocol.sha(p/"manifest.json")},
                source_manifest="m",split_sha256="s", ablation_id="NF_CUR")
    with pytest.raises(ValueError, match="ablation identity"):
        g.check_payload(tmp_path, "NF_POST", 0, {}, done, {})


def test_deployment_gate_uses_physical_units(protocol):
    from scripts.table3.replay import difference
    a = np.zeros((3, 16, 8))
    b = a.copy()
    b[2, 15, 6] = .005
    b[1, 3, 7] = .05
    assert difference(a, b)["grip_max"] == .05
    b[1, 3, 7] = .050001
    with pytest.raises(ValueError):
        difference(a, b)
    b[1, 3, 7] = .04
    b[2, 15, 6] = .005001
    with pytest.raises(ValueError):
        difference(a, b)
