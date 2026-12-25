"""CPU-only checks for the two allowlisted UniVTAC Vision configurations."""
from copy import deepcopy
import json
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import uni_state_load as state
from uni_state_train import learning_rate
from uni_state_verify import check_exports, check_log
from openvitac_fm import scores, statistics
from train_univtac import aligned, native_windows, noise, policy_spec


@pytest.mark.parametrize("schema,dim,params", [("S2", 29, 23148041), ("S3", 8, 23137289)])
def test_raw_selection_then_training_statistics(schema, dim, params):
    q = np.arange(44*8, dtype="f").reshape(44, 8)*.0001
    raw, y = native_windows(*aligned(q))
    raw[24:] = 1e4
    y[24:] = -1e5
    c, stats = state.selected_stats(raw, y, 24, schema)
    expected = np.delete(raw, (15, 23, 31), axis=1) if schema == "S2" else raw[:, :8]
    np.testing.assert_array_equal(c, expected)
    assert state.params(schema) == params and c.shape == (28, dim)
    assert state.contract(schema)["variant"] == "native"
    np.testing.assert_allclose(c[:24, 7]*.04, q[:24, 7], atol=1e-8)
    ref = statistics(expected[:24], y[:24])
    norm = {k: torch.from_numpy(v) for k, v in stats.items()}
    state.check_norm(norm, ref)
    assert stats["cs"].min() >= np.float32(1e-5)
    for t in (0, 8, 16):
        x = state.shared.standardize(torch.from_numpy(raw[t:t+1]), norm, schema)
        np.testing.assert_array_equal(x.numpy(), ((c-stats["cm"])/stats["cs"])[t:t+1])
    with pytest.raises(ValueError, match="cm"):
        state.check_norm(dict(norm, cm=norm["cm"].flip(0)), ref)


@pytest.mark.parametrize("schema", ["S0", "S1", "s2", "S4"])
def test_reject_non_candidates(schema):
    with pytest.raises(ValueError):
        state.contract(schema)


def test_schedule_and_legacy_config(tmp_path, monkeypatch):
    assert learning_rate(1) == pytest.approx(2e-4/250)
    assert learning_rate(250) == 2e-4
    assert learning_rate(8000) == pytest.approx(1e-5)
    cache = tmp_path / "cache" / state.TASK
    cache.mkdir(parents=True)
    import train_univtac
    monkeypatch.setattr(train_univtac, "fingerprints", lambda: {})
    data = dict(train=["one"], val=["two"])
    meta = dict(spec=data, source={}, official=state.REV, tok="ae", jepa={},
                files={"sensor.npz": "calibration"})
    (cache / "complete.json").write_text(json.dumps(meta))
    monkeypatch.setattr(state, "CACHE_SHA", state.checksum(cache / "complete.json"))
    monkeypatch.setattr(state, "protocol", lambda root: data)
    old = policy_spec(cache, state.TASK, "vision", 0)
    assert old["config"]["condition_dim"] == 32
    for schema, dim in state.WIDTH.items():
        cfg = state.candidate_spec(tmp_path, schema)["config"]
        assert cfg["condition_dim"] == dim
        assert cfg["history"] == 32 and cfg["action_offset"] == 1 and cfg["midpoint"] == 10
        assert all(cfg[k] == v for k, v in old["config"].items() if k != "condition_dim")
    assert old == policy_spec(cache, state.TASK, "vision", 0)
    (cache / "complete.json").write_text("{}")
    with pytest.raises(ValueError, match="unidev01"):
        state.candidate_spec(tmp_path, "S2")


@pytest.fixture
def candidate(tmp_path, monkeypatch):
    """Small export fixture, with no optimizer or device calls."""
    rng = np.random.default_rng(7)
    n = state.N_TRAIN + state.N_VAL
    rows = dict(cond=rng.normal(size=(n, 32)).astype("f"),
                target=rng.normal(size=(n, 16, 8)).astype("f"),
                ids=np.column_stack((np.full(n, 83), np.arange(n))), sizes={},
                video=np.empty((n, 0)), touch=np.empty((n, 0)))
    spec = {"config": state.contract("S3")}
    b = state.adapt(rows, "S3", "cpu")
    model = torch.nn.Linear(8, 1)
    monkeypatch.setattr(state, "model_for", lambda schema, device: torch.nn.Linear(8, 1))
    monkeypatch.setattr(state, "candidate_spec", lambda root, schema: spec)
    monkeypatch.setattr(state, "cache_rows", lambda root: rows)
    folder = tmp_path / "train"
    folder.mkdir()
    plan = dict(spec, git="1"*40, device="NVIDIA H200", params=state.params("S3"),
                train=state.N_TRAIN, val=state.N_VAL, index=state.cache_index(rows, "S3"))
    (folder / "manifest.json").write_text(json.dumps(plan))
    progress = [json.dumps(dict(step=i, loss=.01, seconds=i/100))
                for i in range(500, 8001, 500)]
    (folder / "progress.jsonl").write_text("\n".join(progress))
    pred = b["eps"].numpy()
    np.savez(folder / "val.npz", native=pred, **b["ref"])
    np.savez(folder / "validation_inputs.npz", ids=b["ref"]["ids"], eps=pred,
             raw=rows["cond"][state.N_TRAIN:], x=b["c"][state.N_TRAIN:].numpy())
    metrics = {k: scores(v, b["ref"]["target"]) for k, v in
               (("native", pred), ("hold_state", b["ref"]["hold_state"]), ("ridge", b["ref"]["ridge"]))}
    (folder / "eval_val.json").write_text(json.dumps(metrics))
    (folder / "metrics_dim.json").write_text(json.dumps({k:v["per_dim"] for k,v in metrics.items()}))
    ck = dict(spec=deepcopy(spec), norm=b["norm"], state=model.state_dict())

    def publish():
        torch.save(ck, folder / "policy.pt")
        hashes = {k: state.checksum(folder / k) for k in state.ARTIFACTS}
        done = dict(seconds=90., order=state.shared.ORDER, schema="S3", steps=8000, sha256=hashes)
        (folder / "completed.json").write_text(json.dumps(done))
        return hashes["policy.pt"]
    return folder, ck, rows, b, publish


def test_reload_and_validation(candidate):
    folder, ck, rows, b, publish = candidate
    sha = publish()
    model, norm = state.load_candidate(folder.parent, folder, "S3", sha, "cpu")
    assert not model.training and torch.equal(model.weight, ck["state"]["weight"])
    assert norm["cm"].shape == (8,)
    assert check_exports(folder, rows, b)["normalization_max_abs"] == 0.
    assert torch.equal(b["eps"][0, 8], noise(0, state.TASK, *b["ref"]["ids"][8]))
    log, rc = folder.parent / "log", folder.parent / "rc"
    prefix = "grasp_classify vision S3 "
    log.write_text("".join(prefix+x+"\n" for x in (folder/"progress.jsonl").read_text().splitlines())
                   + "RESULT "+prefix+sha+" []\n")
    rc.write_text("0")
    assert check_log(folder, "S3", log, rc, "1"*40)["checkpoint_sha256"] == sha
    rc.write_text("1")
    with pytest.raises(ValueError, match="process failed"):
        check_log(folder, "S3", log, rc, "1"*40)


def test_reject_wrong_file_identity_and_schema(candidate):
    folder, ck, _, _, publish = candidate
    sha = publish()
    for schema, value in (("S2", sha), ("S3", "a"*64)):
        with pytest.raises(ValueError):
            state.load_candidate(folder.parent, folder, schema, value, "cpu")
    (folder / "val.npz").write_bytes(b"broken")
    with pytest.raises(ValueError, match="val.npz"):
        state.load_candidate(folder.parent, folder, "S3", sha, "cpu")


@pytest.mark.parametrize("error", ["mode", "indices", "norm", "missing", "nan"])
def test_strict_checkpoint_rejection(candidate, error):
    folder, ck, _, _, publish = candidate
    if error == "mode":
        ck["spec"]["config"]["mode"] = "query"
    elif error == "indices":
        ck["spec"]["config"]["indices"].reverse()
    elif error == "norm":
        ck["norm"]["cs"][0] = 0.
    elif error == "nan":
        ck["state"]["weight"][0, 0] = float("nan")
    else:
        del ck["state"]["bias"]
    with pytest.raises((ValueError, RuntimeError)):
        state.load_candidate(folder.parent, folder, "S3", publish(), "cpu")
