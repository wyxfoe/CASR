"""VT transport and label tests. No environment, weights, or optimizer."""
from collections import deque
from pathlib import Path
import sys

import cv2
import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from eval_univtac_vt import claim, fresh, packet, png
from train_univtac_vt import batch, online, sample_seed
from uni_eval_protocol import binary
from univtac_vt_data import (EXEC, SHAPES, TASK, executed, labels, physical, resize, scale,
                             start)
from univtac_vt_protocol import (CASES, cases_for, check_packet, check_reply, indices, lookup,
                                seed_for, sha_array, unpack)
from vt_baselines.common import KEYS


def stream(n):
    q = np.arange((n+16)*9, dtype="f").reshape(-1, 9)
    q[:, 7] = (np.arange(len(q)) + 1) * .001
    im = np.empty((n, 4, 256, 256, 3), dtype="u1")
    for i in range(4):
        im[:, i] = (np.arange(n) + 20*i)[:, None, None, None]
    a = labels(q)
    b = {k: torch.from_numpy(v) for k, v in dict(images=im, **a).items()}
    return q, im, b


def test_rgb_native_marker_order_and_lossless_png():
    images = [np.full(shape, (k+1, k+11, k+21), dtype=np.uint8) for k, shape in enumerate(SHAPES)]
    actual = resize(images)
    assert actual.shape == (4, 256, 256, 3) and actual.dtype == np.uint8
    for k, im in enumerate(images):
        np.testing.assert_array_equal(actual[k, 100, 100], im[0, 0])
        decoded = cv2.imdecode(np.frombuffer(png(im), "u1"), cv2.IMREAD_COLOR)
        np.testing.assert_array_equal(cv2.cvtColor(decoded, cv2.COLOR_BGR2RGB), im)
    with pytest.raises(ValueError):
        resize(images[:3])


@pytest.mark.parametrize("arm", ("act", "diffusion"))
def test_trajectory_start_history_and_deployment_exact(arm):
    q, images, bank = stream(10)
    first = int(arm == "diffusion")
    assert start(arm) == first
    for t in (0, 1, 8, 9):
        row = batch(bank, arm, torch.tensor([t]))
        ix = indices(arm, t)
        inputs = online(arm, q[ix, :8], images[ix], "cpu")
        for key in (*KEYS, "observation.state"):
            torch.testing.assert_close(row[key], inputs[key], atol=0, rtol=0)
        assert len(ix) == first + 1
        assert int(row["action_is_pad"].sum()) == int(first == 1 and t == 0)
        assert not row["action_is_pad"][:, 1:].any()
        if first and t:
            np.testing.assert_array_equal(row["action"][0, 0].numpy(), scale(q[t:t+1, :8])[0])
        y = physical(row["action"].numpy())[0]
        np.testing.assert_allclose(y[first:], q[t+1:t+17-first, :8], rtol=1e-7)
        np.testing.assert_allclose(executed(y, arm), q[t+1:t+1+EXEC, :8], rtol=1e-7)
        for view, name in enumerate(KEYS):
            assert inputs[name].shape == (*((1, 2) if first else (1,)), 3, 256, 256)
            np.testing.assert_allclose(inputs[name].reshape(len(ix), 3, 256, 256)[:, 0, 0, 0].numpy(),
                                       images[ix, view, 0, 0, 0] / 255, atol=1e-7)


@pytest.mark.parametrize("arm", ("act", "diffusion"))
def test_lossless_forward_receipt_and_prefix(arm):
    case = "8801_" + arm + "_tactile"
    q, im, _ = stream(9)
    im[8, :, :, :, :] = np.arange(256, dtype="u1")[:, None, None]
    history = deque([(q[i, :8], im[i]) for i in (7, 8)], maxlen=2)
    d = packet(history, case, 8)
    normalized = np.moveaxis(d["images"], -1, 2).astype("f") / 255 - .5
    lut = lookup(d["images"], normalized)
    np.testing.assert_array_equal(unpack(d["images"], lut), normalized)
    w = "d"*64
    n = start(arm)+1
    r = dict(key=d["key"], weight=binary(w), raw_sha=sha_array(d["raw"]),
             images_sha=sha_array(d["images"]), lut=lut, normalized_sha=sha_array(normalized),
             normalized_state=d["raw"], features_var=np.ones((n, 4), dtype="f"),
             block=np.arange(16*8, dtype="f").reshape(16, 8), compute_ms=1.25, rng=seed_for(8801, 8))
    full, prefix, markers = check_reply(d, r, case, 8, w)
    np.testing.assert_array_equal(markers, normalized[:, 2:])
    np.testing.assert_array_equal(prefix, full[start(arm):start(arm)+8])
    assert prefix[0, 0] == start(arm)*8
    assert r["rng"] == sample_seed(TASK, 8801, 8)
    with pytest.raises(AssertionError):
        check_reply(d, r, case, 8, "e"*64)
    with pytest.raises(ValueError):
        check_packet(dict(d, choice="plain"), case, 8)
    with pytest.raises(ValueError):
        check_packet(d, case, 16)


def test_atomic_claim_and_nominal_set(tmp_path):
    full = cases_for(["all"])
    assert len(full) == len(set(full)) == 10
    assert full[:4] == ["8800_act_tactile", "8800_diffusion_tactile",
                        "8801_diffusion_tactile", "8801_act_tactile"]
    case = full[0]
    for invalid in ([case, case], ["8799_act_tactile"], ["8800_act"], [], ["all", case]):
        with pytest.raises(ValueError):
            cases_for(invalid)
    fresh(tmp_path, full)
    claim(tmp_path / case, case, "c"*64, "first")
    with pytest.raises(FileExistsError):
        claim(tmp_path / case, case, "c"*64, "second")
    with pytest.raises(ValueError):
        fresh(tmp_path, full)
    fresh(tmp_path, list(CASES)[1:])


@pytest.mark.parametrize("arm", ("act", "diffusion"))
def test_cpu_audit_normalized_marker_roundtrip_and_raw_poses(tmp_path, arm):
    from audit_univtac_vt import check_request, panel
    from eval_univtac_vt import arrays
    from tacmind_rollout import checksum
    from vt_baselines.common import statistics

    case = f"8800_{arm}_tactile"
    folder = tmp_path / case
    (folder / "requests").mkdir(parents=True)
    q, im, _ = stream(9)
    d = packet([(q[0, :8], im[0])] * 2, case, 0)
    stats = statistics(scale(q[:-1, :8]), scale(q[1:, :8]))

    def transform(name, x):
        v = stats[name]
        return (x - v["mean"]) / (v["std"] + np.float32(1e-8))

    state = transform("observation.state", scale(d["raw"]))
    observed = np.stack([transform(k, np.moveaxis(d["images"][:, i], -1, 1).astype("f") / 255)
                         for i, k in enumerate(KEYS)], 1)
    model = "f"*64
    file = folder / "requests/0000.npz"
    block = np.arange(128, dtype="f").reshape(16, 8)
    arrays(file, **d, weight=binary(model), raw_sha=sha_array(d["raw"]), images_sha=sha_array(d["images"]),
           lut=lookup(d["images"], observed), normalized_sha=sha_array(observed), normalized_state=state,
           features_var=np.ones((len(d["raw"]), 4), dtype="f"), normalized_touch=observed[:, 2:],
           block=block, rng=seed_for(8800, 0), worker_ms=31., compute_ms=15.)
    z = dict(q=q, predicted=physical(block)[None], worker_ms=[31.], compute_ms=[15.])
    result = dict(checkpoint=model, policy=arm+"_tactile", scene=8800,
                  steps=10, choice="rough", goal="orange", success=False)
    var = check_request(folder, 0, checksum(file), {0: im[0]}, z, result, stats)
    np.testing.assert_array_equal(var, np.ones(4))
    frame = panel([np.full(s, 120, dtype=np.uint8) for s in SHAPES], result, 10, np.ones(11))
    assert frame.dtype == np.uint8 and frame.shape == (620, 960, 3)


def test_video_distance_matches_assess_millimetres():
    from audit_univtac_vt import distance_text
    from report_univtac import assess

    pad = np.array([0, 0, 0, 1, 0, 0, 0.], dtype=float)
    item = np.array([[.10, 0, .015, 1, 0, 0, 0], [.009, 0, .015, 1, 0, 0, 0.]])
    _, info, metres = assess(item, pad, pad)
    assert distance_text(metres[0]).endswith("100.0 mm")
    assert distance_text(metres[-1]).endswith(f"{info['final_goal_mm']:.1f} mm")
