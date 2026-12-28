"""Statistical unit and data minimization for released evidence."""
from importlib import import_module
import itertools
from pathlib import Path

import pytest


@pytest.fixture
def checks(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2]/"scripts"))
    return import_module("adaptive_fr3_uncertainty"), import_module("adaptive_provenance")


def test_crossed_resampling_preserves_pairing_and_units(checks):
    fr, _=checks
    cells=[]
    for m,s,i in itertools.product(("V","D","IS","Full"),range(3),range(4)):
        sample=(i+1)**2
        diff=(s+1)*.01 if m in ("V","IS") else 0.
        cells.append(dict(task="draw",mode=m,seed=s,episode=i,
                          joint_sse_rad2=7*sample*(.002+diff)**2,joint_n=7*sample,
                          gripper_sse=sample*.25,gripper_n=sample))
    rows=fr.compare("draw",cells,replicates=100)
    assert len(rows)==6
    for r in rows:
        if r["metric"]=="gripper_rmse" or r["contrast"]=="Full-D":
            assert r["ci95_low"]==r["delta"]==r["ci95_high"]==0.
        else:
            assert r["lower_in_seeds"]==3 and r["ci95_high"]<0
            assert r["seed1"]==pytest.approx(-20.)
    with pytest.raises(ValueError,match="unpaired"):
        fr.compare("draw",cells[1:],replicates=10)


def test_no_private_connections_in_exported_arguments(checks):
    _,proof=checks
    ok='python scripts/adaptive_train.py --run {R}'
    assert proof.safe(ok)==ok
    for text in ("http://192.0.2.1:9000","sshpass", "GPU-0123fabc", "/home/alice/file", "token=sample"):
        with pytest.raises(ValueError):
            proof.safe(text)
