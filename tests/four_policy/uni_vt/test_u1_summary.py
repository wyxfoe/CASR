"""CPU-only evidence checks for the controller's local mirror."""
import numpy as np
import pytest

from four_policy.uni_vt import summary as s
from four_policy.uni_vt.audit import save_rows


def test_normalization_recovered_only_from_observed_pixel_values(tmp_path, monkeypatch):
    # The first pair contributes 0..127, the other two contribute 128..255.
    pixels = np.tile(np.arange(256, dtype=np.uint8), 2).reshape(1, 4, 8, 16, 1)
    images = np.repeat(pixels, 3, axis=-1)
    lut = np.full((1, 4, 3, 256), -999., dtype="f")
    colors = np.arange(3, dtype="f")
    for j in range(4):
        used = pixels[0, j].ravel()
        lut[0, j, :, used] = used[:, None] + colors
    packet = tmp_path / "sim/8800_act_tactile/requests/0000.npz"
    packet.parent.mkdir(parents=True)
    np.savez(packet, images=images, lut=lut)
    save_rows(tmp_path / "requests.csv", [dict(method="act", scene=8800, t=0, request_sha256=s.sha(packet))])
    monkeypatch.setattr(s, "load_bank", lambda *_: None)
    monkeypatch.setattr(s, "example", lambda _, method, i: dict(images=images if method == "act"
                                                                else np.repeat(images, 2, axis=0)))
    actual = s.normalized_anchors(tmp_path, tmp_path)
    expected = np.moveaxis(images + colors, -1, 2)
    assert actual["act"]["0"] == s.sha_array(expected).tobytes().hex()
    assert actual["diffusion"]["8"] == s.sha_array(np.repeat(expected, 2, axis=0)).tobytes().hex()
    with packet.open("ab") as f:
        f.write(b"unexpected")
    with pytest.raises(ValueError, match="changed s0"):
        s.normalized_anchors(tmp_path, tmp_path)


def test_worker_files_count_once_per_distinct_probe_and_never_fill_missing(tmp_path):
    row = dict(weights_sha256="w", deployment=[])
    assert s.probes([], "act_s2", row, {})["status"] == "pending"
    paths = [tmp_path / str(scene) / "worker.json" for scene in [8800, 8801]]
    anchors = {str(t): f"norm{t}" for t in s.ANCHORS}
    checks = [dict(t=t, normalized_sha256=anchors[str(t)], reference_sha256="y", actual_sha256="y",
                   full=dict(max_abs=0.), prefix=dict(max_abs=0.)) for t in s.ANCHORS]
    for path in paths:
        path.parent.mkdir()
        s.write(path, dict(preflight=dict(method="act", train_seed=2, weights_sha256="w",
                                          deployment_device="worker", checks=checks)))
        row["deployment"].append(s.sha(path))
    evidence = s.probes(paths, "act_s2", row, anchors)
    assert len(evidence["scenes"]) == 2 and evidence["distinct_reports"] == 1
    assert evidence["identical_blocks"] == evidence["checked_blocks"] == 3
    with pytest.raises(ValueError, match="encoder inputs"):
        s.probes(paths, "act_s2", row, {**anchors, "8": "wrong"})
    with pytest.raises(ValueError, match="another job"):
        s.probes(paths, "act_s1", row, anchors)


def test_missing_deployment_is_explicit_in_four_model_summary(tmp_path, monkeypatch):
    previous = tmp_path / "preflight.json"
    s.write(previous, dict(stage="preflight", jobs={j: {} for j in s.JOBS}))
    fixed = dict(stats_sha256="stats", split_sha256="split", data_sha256="data")
    ref = dict(fixed, initialization_sha256="init0", weights_sha256="w0", order_sha256="o0", validation_sha256="val0")
    jobs = {j: dict(fixed, method=m, initialization_sha256=j, weights_sha256=j, order_sha256=j,
                    s0_validation_sha256="val0", deployment=[]) for j, (m, _) in s.JOBS.items()}
    monkeypatch.setattr(s, "original", lambda *_: dict(models={m: ref for m in s.ARMS}))
    monkeypatch.setattr(s, "normalized_anchors", lambda *_: {m: {} for m in s.ARMS})
    monkeypatch.setattr(s, "reconcile", lambda *_: dict(jobs=jobs))
    args = (tmp_path, tmp_path, previous, tmp_path)
    assert s.summarize(*args)["pending_workers"] == list(s.JOBS)
    with pytest.raises(ValueError, match="waiting for worker"):
        s.summarize(*args, require_workers=True)
    jobs["diffusion_s2"]["weights_sha256"] = "w0"
    with pytest.raises(ValueError, match="reused model"):
        s.summarize(*args)
