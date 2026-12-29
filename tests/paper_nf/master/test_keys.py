"""The sole admission rule never expands the historical scene namespace."""
from copy import deepcopy
import json
from pathlib import Path
import sys

import pytest

MASTER = Path(__file__).resolve().parents[3] / "scripts/paper_nf/master"
sys.path.insert(0, str(MASTER))
from issue import exclusive, fixed
from inventory import TM, ACT, GROUPS, index, make_plan


def fixture():
    weights = {s: str(s) * 64 for s in range(3)}
    models = {(TM, ACT, str(s)): dict(checkpoint_sha256=weights[s], noise="zero_latent") for s in weights}
    prior = [dict(task=TM, policy=ACT, seed="0", scene=str(scene), checkpoint_sha256=weights[0])
             for scene in GROUPS["T1"]]
    keys = list(make_plan(models, prior))
    assert len(keys) == 150
    jobs = [dict(book=r["book"], seed=int(r["seed"]), scene=int(r["scene"]), group=r["queue"],
                 checkpoint_sha256=r["checkpoint_sha256"], task=TM, mode="act_tactile")
            for r in keys if r["source"] == "confirmed_missing"]
    plan = dict(new_internal=0, new_training=0, offline_nf_repeat=False, allowed=jobs, external_additional_limit=55)
    pre = dict(checks=[{}] * 9, passed=True, resets=0,
               inputs=dict(models=[dict(seed=s, checkpoint_sha256=w) for s, w in weights.items()]))
    return plan, pre


def test_scope():
    plan, pre = fixture()
    keys = fixed(plan, pre)
    assert len(keys) == 55
    assert not any(k["seed"] == 0 and k["scene"] < 9100 for k in keys)
    for field, wrong in (("task", "univtac_grasp_classify"), ("mode", "NF"), ("seed", 0),
                         ("seed", True), ("checkpoint_sha256", "ABC"), ("scene", 10000)):
        x = deepcopy(plan)
        x["allowed"][0][field] = wrong
        with pytest.raises(ValueError):
            fixed(x, pre)
    keys[0] = keys[-1]
    with pytest.raises(ValueError):
        fixed(plan, pre)


def test_atomic_claim(tmp_path):
    path = tmp_path / "permit"
    exclusive(path, {"verdict": False})
    with pytest.raises(FileExistsError):
        exclusive(path, {"verdict": True})
    assert json.loads(path.read_text()) == {"verdict": False}
    with pytest.raises(ValueError):
        index([{"key": "one"}, {"key": "one"}], "key")
