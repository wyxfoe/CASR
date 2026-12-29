"""Stage consistency from synthetic, non-policy arrays."""
import copy

import numpy as np
import pytest
import torch

from four_policy.uni_vt import reconcile as r


def paired():
    return [dict(method=m, train_seed=s, order_sha256=f"order{s}", first_batch_sha256=f"start{s}",
                 initialization_sha256=f"init{m}{s}", split_sha256="split", data_sha256="data", stats_sha256="stats")
            for m, s in r.JOBS.values()]


@pytest.mark.parametrize("field", ["order_sha256", "first_batch_sha256", "split_sha256", "data_sha256", "stats_sha256"])
def test_matching_seed_needs_identical_windows_attributes_and_statistics(field):
    rows = paired()
    r.cross_check(rows)
    rows[-1][field] = "different"
    with pytest.raises(ValueError):
        r.cross_check(rows)


def test_cross_seed_reuse_and_duplicate_detection():
    rows = paired()
    with pytest.raises(ValueError):
        r.cross_check(rows + [rows[0]])
    rows[0]["initialization_sha256"] = rows[-1]["initialization_sha256"]
    with pytest.raises(ValueError):
        r.cross_check(rows)
    rows = paired()
    for item in rows:
        item["order_sha256"] = "one"
    with pytest.raises(ValueError):
        r.cross_check(rows)


def test_reference_uses_validation_input_noise_and_full_prediction_hash(monkeypatch):
    monkeypatch.setattr(r, "NTRAIN", 0)
    bank = dict(raw=np.arange(72, dtype="f").reshape(9, 8), prev=torch.arange(-1, 8).clamp_min(0),
                images=torch.arange(9*4, dtype=torch.uint8).reshape(9, 4, 1, 1, 1))
    method = "diffusion"
    row = dict(task=r.UNI, method=method, train_seed=2, revision="v", weights_sha256="w",
               data_sha256="d", config_sha256="c", validation_sha256="val")
    val = dict(noise_seed=[r.noise(83, t) for t in range(9)],
               predicted=np.arange(9*16*8, dtype="f").reshape(9, 16, 8))
    report = dict(row, passed=True, training_revision="v", atol=1e-5, rtol=1e-4, checks=[])
    for t in r.worker.ANCHORS:
        which = [max(0, t-1), t]
        report["checks"].append(dict(
            t=t, episode=83, rng=val["noise_seed"][t],
            full=dict(passed=True, max_abs=0.), prefix=dict(passed=True, max_abs=0.),
            actual_sha256=r.sha_array(val["predicted"][t]).tobytes().hex(),
            reference_sha256=r.sha_array(val["predicted"][t]).tobytes().hex(),
            raw_sha256=r.sha_array(bank["raw"][which]).tobytes().hex(),
            images_sha256=r.sha_array(bank["images"][which].numpy()).tobytes().hex()))
    r.verify_deployment(report, row, val, bank)
    for field in ("images_sha256", "raw_sha256", "reference_sha256", "rng"):
        altered = copy.deepcopy(report)
        altered["checks"][2][field] = report["checks"][0][field]
        with pytest.raises(ValueError):
            r.verify_deployment(altered, row, val, bank)
    for field in ("weights_sha256", "validation_sha256", "train_seed", "training_revision", "rtol"):
        with pytest.raises(ValueError):
            r.verify_deployment({**report, field: "wrong"}, row, val, bank)


@pytest.mark.parametrize("method", ["act", "diffusion"])
def test_archived_validation_receipt_uses_native_eight_and_metre_scale(tmp_path, method):
    offset = int(method == "diffusion")
    pred = np.zeros((65, 16, 8), "f")
    pred[:, offset:offset+8] = 1
    val = dict(predicted=pred, native=np.ones((65, 8, 8), "f"), target=np.zeros_like(pred),
               ids=np.arange(130).reshape(65, 2), noise_seed=np.arange(65),
               pad=np.zeros((65, 16), bool), training_target=pred, prefix_start=np.int64(offset))
    proof = dict(n=65, prefix=8, prefix_start=offset, horizon=16, all_future_slots=16-offset,
                 label="q[t+1:t+9] executed prefix", joint_mrad=1000., gripper_rmse=1., gripper_rmse_m=.04)
    folder = tmp_path / "models" / r.UNI / (method + "_s0")
    folder.mkdir(parents=True)
    np.savez(folder / "val.npz", **val)
    r.write(folder / "eval_val.json", proof)
    files = {f: r.sha(folder / f) for f in ("val.npz", "eval_val.json")}
    files["model.safetensors"] = r.worker.OLD_WEIGHTS[method]
    r.write(folder / "completed.json", dict(sha256=files))
    shared = r.validation_summary(folder, method, val)
    assert r.compare_s0(tmp_path, method, shared) == files["val.npz"]
    with pytest.raises(ValueError, match="inputs differ"):
        r.compare_s0(tmp_path, method, {**shared, "noise_seed": "wrong"})
    r.write(tmp_path / "eval_val.json", dict(proof, gripper_rmse_m=1.))
    with pytest.raises(ValueError, match="gripper_rmse_m"):
        r.validation_summary(tmp_path, method, val)


def test_reject_mixed_worker_and_training_envelope():
    meta = dict(torch="torch", diffusers="diffusers", device="trainer")
    report = dict(torch="torch", diffusers="diffusers", worker_sha256=r.sha(r.worker.__file__),
                  training_device="trainer", deployment_device="worker")
    proof = dict(checkpoint_sha256="w", train_seed=2, completed_sha256="c", manifest_sha256="m",
                 stats=dict(mean=[0.]), preflight=report)
    row = dict(weights_sha256="w", completed_sha256="c", train_seed=2,
               seals={"manifest.json": "m"}, stats_sha256=r.digest(proof["stats"]))
    r.verify_envelope(report, row, meta)
    r.verify_envelope(proof, row, meta)
    for field in ("checkpoint_sha256", "completed_sha256", "manifest_sha256", "stats", "train_seed"):
        with pytest.raises(ValueError, match="training receipt"):
            r.verify_envelope({**proof, field: "wrong"}, row, meta)
    for field in ("worker_sha256", "torch", "diffusers", "training_device"):
        with pytest.raises(ValueError, match="source or runtime"):
            r.verify_envelope({**report, field: "wrong"}, row, meta)
