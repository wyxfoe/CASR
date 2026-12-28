"""FR3-only external VT contracts. CPU arrays only, no model training."""
from pathlib import Path
import csv
import io
import sys
from zipfile import ZipFile

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from eval_fr3_vt import errors, evaluate, noise_seed, recompute, summarize, validation_noise
from eval_policy import window_seed
from fr3_vt_data import align, digest_array, frames, mapping, resize_pads, sha, write
from train_fr3_vt import batch, train_stats
from vt_baselines.common import KEYS


def test_fr3_motion_uses_future_commands_not_state_or_old_decisions():
    state = np.arange(128, dtype="f")[:, None] + np.arange(8, dtype="f")[None, :] / 10
    command = 2 * state + 1000
    q = dict(state=state, action=command)
    windows = np.array([[0, 31], [0, 39], [1, 95]])
    x, y = align(q, windows, [0, 64, 128])
    np.testing.assert_array_equal(x, state[[[30, 31], [38, 39], [94, 95]]])
    for row, (_, t) in enumerate(windows):
        np.testing.assert_array_equal(y[row], command[t+1:t+17])
    for item in ([0, 48], [1, 94]):
        with pytest.raises(ValueError, match="cross-segment"):
            align(q, np.array([item]), [0, 64, 128])


def test_fr3_train_stats_use_only_decisions_before_split():
    state = np.arange(6*2*8, dtype="f").reshape(6, 2, 8)
    target = np.arange(6*16*8, dtype="f").reshape(6, 16, 8)
    stats = train_stats(state, target, 4)
    np.testing.assert_array_equal(stats["observation.state"]["mean"], state[:4, -1].mean(axis=0))
    np.testing.assert_array_equal(stats["action"]["mean"], target[:4].mean(axis=(0, 1)))


def test_fr3_split_order_and_empty_segments():
    idx = dict(split=dict(train=["ep112", "ep031"], val=["ep000"], test=["ep099"]),
               records={n: dict(bounds=[0, 56] if n != "ep031" else [0])
                        for n in ("ep112", "ep031", "ep000")})
    idx["totals"] = {s: {t: dict(windows=(2 if t == "cap" else 0))
                         for t in ("cap", "draw", "dispense", "gauze")}
                     for s in ("train", "val")}
    records, ids = mapping(idx)
    np.testing.assert_array_equal(ids["cap"], [[112, 31], [112, 39], [0, 31], [0, 39]])
    assert "ep099" not in records and records["ep031"] == {}


def test_original_pad_planes_follow_frame_and_finger_identity(tmp_path):
    pads = np.arange(70*2, dtype=np.uint8).reshape(70, 2, 1, 1)
    path = tmp_path/"raw.npz"
    np.savez_compressed(path, tactile=np.broadcast_to(pads, (70, 2, 224, 128)))
    with ZipFile(path) as z:
        selected = frames(z, "tactile", np.array([30, 31, 62, 63, 64, 65]), 70)
    x = resize_pads(selected)
    assert x.shape == (6, 2, 256, 256)
    np.testing.assert_array_equal(x[:, :, 10, 42], pads[[30, 31, 62, 63, 64, 65], :, 0, 0])


def fixture_bank():
    x = torch.arange(4*2*2, dtype=torch.uint8).reshape(4, 2, 2, 1, 1)
    return dict(rgb=x.unsqueeze(-1).expand(-1, -1, -1, 256, 256, 3),
                tactile=(x+20).expand(-1, -1, -1, 256, 256),
                state=torch.arange(4*2*8).float().reshape(4, 2, 8),
                target=torch.arange(4*16*8).float().reshape(4, 16, 8),
                ids=np.asarray([[5, 31], [5, 39], [2, 31], [2, 39]], dtype="i8"),
                nt=2, n=4, seed=0, task="draw")


@pytest.mark.parametrize("arm", ["act", "diffusion"])
def test_fr3_batch_uses_ordered_views_and_all_future_actions(arm):
    bank = fixture_bank()
    idx = torch.tensor([3, 1])
    data = batch(bank, arm, idx)
    q = bank["state"][idx]
    assert torch.equal(data["observation.state"], q if arm == "diffusion" else q[:, -1])
    assert not data["action_is_pad"].any()
    assert torch.equal(data["action"], bank["target"][idx])
    for i, key in enumerate(KEYS):
        v = bank["rgb"][idx, :, i, 0, 0, 0] if i < 2 else bank["tactile"][idx, :, i-2, 0, 0]
        v = v if arm == "diffusion" else v[:, -1]
        assert torch.equal(data[key][..., 0, 0, 0], v.float()/255)
        if i >= 2:
            assert torch.equal(data[key][..., 0, :, :], data[key][..., 2, :, :])


def test_fr3_dp_noise_reuses_archived_streams_and_is_order_independent():
    ids = np.asarray([[54, 31], [1, 103]])
    for draw in range(4):
        seed = window_seed(draw, ("ep054", 31), "sample")
        assert noise_seed(draw, *ids[0]) == seed
        actual = validation_noise(ids, draw)
        assert torch.equal(actual[0], torch.randn(16, 8, generator=torch.Generator().manual_seed(seed)))
        assert torch.equal(actual.flip(0), validation_noise(ids[::-1], draw))


def test_fr3_scores_do_not_average_predictions_or_resample_windows():
    ids = np.asarray([[54, 31], [54, 39], [3, 31]])
    target = np.zeros((3, 16, 8), dtype="f")
    pred = np.zeros((4, 3, 16, 8), dtype="f")
    pred[:, 1, -1, 0] = [2, -2, 4, -4]
    pred[:, 2, -1, 7] = [1, -1, 1, -1]
    sq = errors(ids, pred, target, "diffusion")
    summary, csv_text = summarize("draw", "diffusion", 0, ids, pred, target, sq)
    assert summary["joint_sse_rad2"] == 40 and summary["joint_count"] == 4*3*16*7
    assert summary["gripper_sse"] == 4 and summary["gripper_count"] == 4*3*16
    assert len(list(csv.DictReader(io.StringIO(csv_text)))) == 2
    with pytest.raises(ValueError):
        errors(ids, pred[:, :, 1:], target, "diffusion")
    with pytest.raises(ValueError):
        errors(ids, pred, target, "act")


@pytest.mark.parametrize("arm", ["act", "diffusion"])
def test_fr3_raw_prediction_export_and_recompute(monkeypatch, tmp_path, arm):
    from vt_baselines import models
    bank = fixture_bank()

    def output(_net, policy, data, noise):
        assert (noise is None) == (policy == "act")
        return data["action"] + (noise if policy == "diffusion" else 0.125)

    monkeypatch.setattr(models, "block", output)
    summary = evaluate(None, bank, arm, tmp_path, "cpu", batch)
    with np.load(tmp_path/"val.npz", allow_pickle=False) as f:
        assert f["native"].shape == ((4 if arm == "diffusion" else 1), 2, 16, 8)
        meta = dict(val_ids_sha256=digest_array(f["ids"]), val_target_sha256=digest_array(f["target"]))
    write(tmp_path/"manifest.json", dict(policy=arm, task="draw", seed=0, data=meta))
    write(tmp_path/"completed.json", dict(steps=8000, sha256={p.name:sha(p) for p in tmp_path.iterdir()}))
    assert recompute(tmp_path) == summary
