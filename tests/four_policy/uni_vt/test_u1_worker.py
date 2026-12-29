"""CPU-only deployment contract checks. No models, simulator or transport."""
from dataclasses import replace
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from four_policy.uni_vt import audit, train, worker
from train_univtac_vt import batch, online
from uni_eval_protocol import binary
from univtac_vt_data import executed, labels, physical, start
from univtac_vt_protocol import check_reply, indices, lookup, sha_array


def test_all_archived_noise_keys_have_native_task_and_step():
    path = Path(__file__).resolve().parents[3] / "docs/results/vt_baselines_20261228_173154/uni_packets.csv"
    packets = audit.records(path)
    assert len(packets) == 45
    for p in packets:
        scene, method = worker.CASES[p["case"]]
        t = int(p["step"])
        expected = audit.noise(scene, t)
        assert int(p["rng"]) == expected == worker.sample_seed("grasp_classify", scene, t) == worker.seed_for(scene, t)
        assert int(p["observation_frames"]) == 1+start(method)
    assert audit.noise(8800, 0) == 3368463095
    assert audit.noise(8800, 8) == 2066172333
    assert [audit.noise(83, t) for t in worker.ANCHORS] == [1817831163, 270449437, 117560266]


def test_reject_old_or_mislabeled_network_before_any_load(tmp_path):
    for method, seed in (("act", 0), ("diffusion", 0), ("act_rgb", 1), ("dp", 2)):
        with pytest.raises(ValueError, match="whitelist"):
            worker.load(tmp_path, method, seed, tmp_path)
    train.write(tmp_path / "completed.json", dict(steps=8000, sha256={"model.safetensors": "a"*64}))
    with pytest.raises(ValueError, match="incomplete"):
        worker.verify_archive(tmp_path, "act", 1, None)
    with pytest.raises(ValueError, match="ambiguous"):
        audit.one([dict(seed="1"), dict(seed="1")], seed=1)


def arrays():
    q = np.arange(25*9, dtype="f").reshape(25, 9)/100
    q[:, 7] = .001*np.arange(25)
    images = np.broadcast_to(np.arange(9*4, dtype="u1").reshape(9, 4, 1, 1, 1), (9, 4, 256, 256, 3)).copy()
    return q, images, {k: torch.from_numpy(v) for k, v in dict(labels(q), images=images).items()}


@pytest.mark.parametrize("method", train.ARMS)
@pytest.mark.parametrize("seed", (1, 2))
def test_one_native_call_and_one_slice(method, seed, monkeypatch):
    q, images, bank = arrays()
    calls = []

    def predict(net, arm, weight, scene, t, raw, images, device):
        calls.append((arm, scene, t))
        assert net is None and arm == method
        data = batch(bank, arm, torch.tensor([t]))
        deployed = online(arm, raw, images, device)
        for k in ("observation.state", *train.KEYS):
            torch.testing.assert_close(deployed[k], data[k], atol=0, rtol=0)
        assert data["action_is_pad"].sum().item() == int(arm == "diffusion" and t == 0)
        enc = np.moveaxis(images, -1, 2).astype("f") / 255
        return dict(weight=binary(weight), raw_sha=sha_array(raw), images_sha=sha_array(images),
                    lut=lookup(images, enc), normalized_sha=sha_array(enc), normalized_state=raw,
                    features_var=np.ones((len(raw), 4)), block=data["action"][0].numpy(),
                    compute_ms=1.5, rng=audit.noise(scene, t))

    monkeypatch.setattr(worker, "native_predict", predict)
    policy = worker.Policy(None, method, seed, "f"*64, torch.device("cpu"), {"passed": True})
    case = f"8800_{method}_tactile"
    for t in (0, 8):
        ix = indices(method, t)
        assert ix == ([t] if method == "act" else [max(0, t-1), t])
        req = dict(key=worker.key(case, t), raw=q[ix, :8], images=images[ix])
        reply = worker.predict(policy, 8800, t, req["raw"], req["images"])
        full, prefix, touch = check_reply(req, reply, case, t, policy.weight)
        np.testing.assert_array_equal(full, physical(reply["block"]))
        assert full.shape == (16, 8) and prefix.shape == (8, 8) and touch.shape[1] == 2
        np.testing.assert_allclose(prefix, q[t+1:t+9, :8], atol=1e-8)
    assert calls == [(method, 8800, 0), (method, 8800, 8)]


def test_only_authorized_requests_and_real_dp_history(monkeypatch):
    monkeypatch.setattr(worker, "native_predict", lambda *a: pytest.fail("invalid request reached model"))
    policy = worker.Policy(None, "diffusion", 1, "b"*64, torch.device("cpu"), {"passed": True})
    q, images, _ = arrays()
    for scene, t in [(8799, 0), (8805, 0), (8800, -8), (8802, 1), (8801, 304)]:
        with pytest.raises(ValueError):
            worker.predict(policy, scene, t, q[:2, :8], images[:2])
    with pytest.raises(ValueError, match="padding"):
        worker.predict(policy, 8800, 0, q[:2, :8], images[:2])
    with pytest.raises(ValueError):
        worker.predict(policy, 8804, 8, q[7:9, :8], images[7:9, :2])
    with pytest.raises(ValueError):
        worker.predict(replace(policy, report={"passed": False}), 8800, 8, q[7:9, :8], images[7:9])


@pytest.mark.parametrize("method", train.ARMS)
def test_offline_anchors_and_mismatch_outside_prefix(method, tmp_path, monkeypatch):
    # Test the gating code with archived-shaped CPU packets and synthetic outputs.
    monkeypatch.setitem(sys.modules, "diffusers", SimpleNamespace(__version__="fixture"))
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(torch.cuda, "set_device", lambda _: None)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda _: "fixture")
    monkeypatch.setattr(torch, "set_float32_matmul_precision", lambda _: None)
    _, _, bank = arrays()
    bank["raw"] = bank["raw"].numpy()
    monkeypatch.setattr(worker, "NTRAIN", 0)
    monkeypatch.setattr(worker, "load_bank", lambda *args: bank)
    monkeypatch.setattr(worker, "load_weights", lambda *args: object())
    monkeypatch.setattr(worker, "check_stats", lambda *args: None)
    meta = dict(torch=str(torch.__version__), diffusers="fixture", config_sha256="c"*64,
                data_sha256="d"*64, git="a"*40, device="fixture")
    outputs = np.zeros((9, 16, 8), "f")
    val = dict(ids=np.array([[83, t] for t in range(9)]), noise_seed=[audit.noise(83, t) for t in range(9)],
               predicted=outputs, native=executed(outputs, method))
    (tmp_path / "val.npz").write_bytes(b"fixture")
    monkeypatch.setattr(worker, "verify_archive", lambda *args: (meta, "e"*64, val))
    calls = []
    diff = 0.

    def archived(net, arm, weight, scene, t, raw, images, dev):
        calls.append(t)
        assert scene == 83 and arm == method and len(raw) == 1+start(method)
        x = outputs[t].copy()
        if t == 8:
            x[-1, 0] += diff
        return dict(block=x, rng=audit.noise(scene, t), raw_sha=sha_array(raw), images_sha=sha_array(images),
                    normalized_sha=sha_array(images), features_var=np.ones((len(raw), 4)))

    monkeypatch.setattr(worker, "native_predict", archived)
    policy = worker.load(tmp_path, method, 1, tmp_path)
    assert policy.report["passed"] and calls == [0, 1, 8]
    diff = .003
    failed = worker.check_model(tmp_path, method, 1, tmp_path, "cuda:0")
    assert not failed.report["passed"] and failed.report["checks"][-1]["prefix"]["passed"]
    assert failed.report["checks"][-1]["full"]["joint_mrad"] == pytest.approx(3.)
    with pytest.raises(ValueError, match="validation mismatch"):
        worker.load(tmp_path, method, 1, tmp_path)
