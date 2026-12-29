"""Synthetic files only. No model, evaluator, device or remote connection."""
from __future__ import annotations

from copy import deepcopy
import json
import math
from pathlib import Path

import numpy as np
import pytest
from safetensors.numpy import save_file

from four_policy.recog_dp import audit as a
from four_policy.recog_dp import audit_worker as w


def put(path, data):
    path.write_text(json.dumps(data, allow_nan=False))


def test_closed_file_list_and_initial_anchor(tmp_path, monkeypatch):
    path = tmp_path / "recog07" / "diffusion_s0"
    path.mkdir(parents=True)
    for name in (*a.INITIAL, *a.FINAL, *a.VALIDATION):
        (path / name).write_bytes(b"example")
    cfg = dict(steps=8000)
    meta = dict(seed=0, sampler_seed=1000, order_sha256="a"*64, policy="diffusion", task="recog07",
                train=20933, val=2318, weights="final_ema", pretrained=None, config=cfg,
                config_sha256=a.digest(cfg), stats={}, stats_sha256=a.digest({}))
    put(path / "manifest.json", meta)
    hashes = {name: a.sha(path / name) for name in (*a.INITIAL, *a.FINAL, *a.VALIDATION)}
    put(path / "initialized.json", dict(sha256={k: hashes[k] for k in a.INITIAL}))
    hashes["initialized.json"] = a.sha(path / "initialized.json")
    fields = dict(steps=8000, order_sha256=meta["order_sha256"], weights="final_ema")
    put(path / "trained.json", dict(**fields, identity=hashes["initialized.json"],
                                    sha256={k: hashes[k] for k in a.FINAL}))
    hashes["trained.json"] = a.sha(path / "trained.json")
    seal = dict(**fields, seed=0, sha256=hashes)
    put(path / "completed.json", seal)
    with pytest.raises(ValueError, match="pre-training"):
        a.receipts(path, 0)
    monkeypatch.setattr(a, "SEALS", (hashes["initialized.json"],))
    assert a.receipts(path, 0)[0] == meta
    (path / "recovery").mkdir()
    assert a.receipts(path, 0)[0] == meta
    (path / "model.safetensors").write_bytes(b"different")
    with pytest.raises(ValueError, match="checksum mismatch model"):
        a.receipts(path, 0)
    hashes["recovery/file.pt"] = "e"*64
    put(path / "completed.json", seal)
    with pytest.raises(ValueError, match="file set"):
        a.receipts(path, 0)


def test_weight_layout_rejects_unrelated_tensors(tmp_path):
    path = tmp_path / "model.safetensors"
    save_file({"test": np.zeros(2, "f")}, str(path))
    with pytest.raises(ValueError, match="tensor layout"):
        a.weights(path, {a.STATE: {}, "action": {}})


def test_expected_schedule_and_signal_boundary(tmp_path):
    loss = np.arange(1, 8001, dtype=np.float32)
    np.save(tmp_path / "losses.npy", loss)
    rows = []
    for step in sorted({1, 10, 50, 1279, *range(250, 8001, 250)}):
        lr = step*2e-7 if step <= 500 else 5e-5*(1+math.cos((step-500)/7500*math.pi))
        rows.append(dict(step=step, lr=lr, loss=step, seconds=step*.2))

    def progress():
        (tmp_path / "progress.jsonl").write_text("\n".join(map(json.dumps, rows)))
        return a.progress(tmp_path, 1.)

    assert progress() == dict(loss_count=8000, progress_rows=36, extra_steps=[1279],
                              first_loss_gap=0., final_lr=0.)
    rows[0]["lr"] = 0.
    with pytest.raises(ValueError, match="post-scheduler"):
        progress()
    rows.pop(0)
    with pytest.raises(ValueError, match="missing"):
        progress()


def test_window_denominators_and_rng(tmp_path, monkeypatch):
    n = 2318
    ids = np.stack((np.full(n, 1201007), np.arange(n)), 1)
    target = np.zeros((n, 4, 8), "f")
    full = np.full((n, 16, 8), 9, "f")
    pred = np.full_like(target, 1/1024)
    pred[:, :, 7] = -1/32
    full[:, 1:5] = pred
    monkeypatch.setattr(a, "IDS", a.array_sha(ids))
    monkeypatch.setattr(a, "TARGET", a.array_sha(target))
    batch_seeds = [a.noise(*k) for k in ids[::64]]
    fields = dict(n=n, prefix=4)
    put(tmp_path / "eval_val.json", dict(**fields, prefix_start=1, batch=64,
                                         joint_mrad=1000/1024, gripper_rmse=1/32))
    put(tmp_path / "metrics_dim.json", dict(**fields, rmse=[1/1024]*7+[1/32]))

    def verify():
        np.savez(tmp_path / "val.npz", ids=ids, target=target, predicted=full, native=pred,
                 batch_seeds=batch_seeds, prefix_start=1)
        return a.validation(tmp_path)

    result = verify()
    assert result["joint_n"] == 64904 and result["gripper_n"] == 9272
    assert result["joint_mrad"] == 1000/1024 and result["gripper_rmse"] == 1/32
    full[0, 1, 0] = 0
    with pytest.raises(ValueError, match="execution slots"):
        verify()
    full[0, 1, 0] = 1/1024
    batch_seeds[0] += 1
    with pytest.raises(ValueError, match="batch RNG"):
        verify()
    target[0, 0, 0] += 1
    with pytest.raises(ValueError, match="labels"):
        verify()


def sample():
    inputs = dict.fromkeys((a.STATE, *a.IMAGES), "d"*64)
    refs, requests = [], []
    expected = np.zeros((2, 16, 8), "f")
    for i, t in enumerate((0, 4)):
        ref = dict(t=t, noise_seed=a.noise(1201007, t), noise_sha256=str(i)*64,
                   input_sha256=inputs, max_abs=0.)
        refs.append(ref)
        ev = dict(noise_seed=ref["noise_seed"], input_sha256=inputs, feature_var=dict.fromkeys(a.IMAGES, [1, 1]))
        delta = expected[i].copy()
        delta[0, 0] = 2**-16
        delta[4, 7] = -2**-17
        requests.append(dict(t=t, indices=[max(0, t-1), t], noise_seed=ref["noise_seed"],
                             noise_sha256=ref["noise_sha256"], inputs_equal=True, noise_equal=True,
                             evidence=ev, source_offline_vs_worker_max_abs=0., expected=expected[i].tolist(),
                             actual=delta.tolist(), delta=delta.tolist(), physical_close=True,
                             exact=False, native_close=True,
                             full=dict(max_abs=2**-16, joint_max_mrad=1000*2**-16,
                                       gripper_max_abs=2**-17, max_abs_per_axis=[2**-16]+[0]*6+[2**-17]),
                             prefix=dict(max_abs=2**-17, joint_max_mrad=0.,
                                         gripper_max_abs=2**-17, max_abs_per_axis=[0]*7+[2**-17])))
    return dict(episode=1201007, requests=requests, passed=True), refs, expected


@pytest.mark.parametrize("field", ["noise_sha256", "input_sha256", "delta", "expected", "prefix", "indices"])
def test_worker_comparison_checks_values_even_when_passed(field):
    data, refs, expected = sample()
    row = deepcopy(data["requests"][1])
    assert not w.comparison(row, refs[1], expected[1])["exact"]
    if field == "input_sha256":
        row["evidence"]["input_sha256"][a.IMAGES[2]] = "a"*64
    elif field in ("delta", "expected"):
        row[field][4][7] += .005
    elif field == "noise_sha256":
        row[field] = "a"*64
    elif field == "prefix":
        row[field]["gripper_max_abs"] = 0.
    else:
        row[field] = [0, 4]
    with pytest.raises(ValueError):
        w.comparison(row, refs[1], expected[1])


def test_worker_and_standalone_file_binding(tmp_path):
    payload, refs, expected = sample()
    report = dict(probe=refs)
    meta = dict(stats={"action": {}}, git="f"*40, device="H200", torch="test")
    binding = dict(checkpoint_sha256="a"*64, manifest_sha256="b"*64, completed_sha256="c"*64, train_seed=1)
    worker = tmp_path / "worker.json"
    put(worker, dict(**binding, preflight=payload, stats=meta["stats"]))
    args = report, binding, meta, expected
    assert not w.verify(worker, *args, scene=9000)["scene_sealed"]
    seal = dict(**binding, task="recog07", method="diffusion", seed=1, scene=9000,
                sha256={"worker.json": a.sha(worker)})
    put(tmp_path / "completed.json", seal)
    assert w.verify(worker, *args, scene=9000)["scene_sealed"]
    with pytest.raises(ValueError, match="scene receipt"):
        w.verify(worker, *args, scene=9100)
    standalone = tmp_path / "deployment.json"
    data = dict(**payload, task="recog07", policy="diffusion", train_seed=1, training_git=meta["git"],
                weights_sha256="a"*64, completed_sha256="c"*64, training_device="H200", torch="test",
                native_rtol=1e-5, native_atol=2e-5, deployment_device="L20",
                check_source_sha256=a.sha(Path(w.__file__).with_name("deploy_check.py")))
    put(standalone, data)
    assert len(w.verify(standalone, *args, standalone=True)["requests"]) == 2
    put(standalone, dict(data, weights_sha256="d"*64))
    with pytest.raises(ValueError, match="standalone"):
        w.verify(standalone, *args, standalone=True)
