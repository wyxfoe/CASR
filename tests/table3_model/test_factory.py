"""Pin each seed to its archived, CPU-initialized Recog 07 parent."""
import csv
import hashlib
import json
from pathlib import Path

import pytest
import torch

from scripts import train_policy
from tacloop import adaptive_readout
from .reference import PARENTS, ROWS, channels


@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("parent", ["V", "NF"])
def test_factory_and_named_initialization(parent, seed, monkeypatch):
    import adaptive_policy as policy

    # The historical manifest hashes each named tensor, then its sorted JSON map.
    archive = Path(__file__).resolve().parents[2] / "docs/results/adaptive_20261229_013742/data/training.csv"
    with archive.open(newline="") as handle:
        old, = (r for r in csv.DictReader(handle) if
                (r["task"], r["mode"], int(r["seed"])) == ("recog07", parent, seed))
    config = dict(architecture="adaptive_v1", task="recog07", mode=parent, seed=seed)
    before = torch.random.get_rng_state()
    original = train_policy.build_policy(None, config)
    named = original.state_dict()
    hashed = {k: hashlib.sha256(t.contiguous().numpy().tobytes()).hexdigest() for k, t in named.items()}
    encoded = (json.dumps(hashed, sort_keys=True, indent=2) + "\n").encode()
    assert hashlib.sha256(encoded).hexdigest() == old["init_sha256"]
    assert int(old["params"]) == (23_203_977 if parent == "V" else 24_124_170)

    factory = train_policy.build_policy
    calls = []

    def trace(norm, kwargs):
        calls.append((norm, kwargs.copy()))
        return factory(norm, kwargs)

    monkeypatch.setattr(train_policy, "build_policy", trace)
    for row in (key for key in PARENTS if PARENTS[key] == parent):
        model = policy.make_policy(row, "recog07", seed, "cpu")
        assert calls == [(None, dict(config, ablation=row))]
        calls.clear()
        assert (model.mode, model.parent_mode, model.train_seed) == (row, parent, seed)
        assert (model["casr"].mode, model["casr"].ablation) == (parent, row)
        policy.check_backbone(model)
        assert sum(p.numel() for p in model.parameters() if p.requires_grad) == int(old["params"])
        state = model.state_dict()
        assert state.keys() == named.keys()
        for name, t in state.items():
            assert t.dtype == named[name].dtype and torch.equal(t, named[name]), name
        del model, state
    assert torch.equal(before, torch.random.get_rng_state())


def test_legacy_registry_and_variant_channels():
    import adaptive_plan
    import adaptive_policy
    import adaptive_sensors

    old = ("V", "D", "SS", "SD", "IS", "Full", "NF", "NH", "DPX", "POS")
    for module in (adaptive_plan, adaptive_policy, adaptive_readout, adaptive_sensors):
        assert module.MODES == old
    assert adaptive_plan.TASKS["recog07"] == old
    assert adaptive_policy.TASK_MODES["recog07"] == old
    for row in ROWS:
        assert set(adaptive_policy.fields(mode=row)) == channels(row)


@pytest.mark.parametrize("row", PARENTS)
def test_reject_wrong_parent_or_task_and_implicit_modes(row):
    from tacloop.adaptive_readout import AdaptiveReadout

    wrong = "NF" if PARENTS[row] == "V" else "V"
    config = dict(architecture="adaptive_v1", task="recog07", mode=PARENTS[row], seed=0)
    for override in (dict(mode=wrong, ablation=row), dict(mode=row),
                     dict(ablation="typo"), dict(task="other", ablation=row)):
        with pytest.raises(ValueError):
            train_policy.build_policy(None, {**config, **override})
    with pytest.raises(ValueError):
        AdaptiveReadout(wrong, ablation=row)
