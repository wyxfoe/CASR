"""Synthetic numeric contracts in memory or pytest temporary directories. No policy or device."""
import csv
import gzip

import numpy as np
import pytest

from scripts.fig6.replay import common, trace
from scripts.fig6.replay.queue import review_cached


def fixture(mode="NF", n=16):
    grid = np.arange(11, dtype=np.float32) / 10
    tau = np.stack((grid[:-1], grid[:-1] + np.diff(grid) / 2), axis=1).flatten()
    raw = dict(noise=np.zeros((16, 8), np.float32), target=np.ones((16, 8), np.float32),
               gates=np.tile(np.array([-1., .25 if mode == "NF" else -1., .5], np.float32), (20, 16, 1)),
               x=np.ones((20, n, 512), np.float32), tau=tau, valid=np.ones(20, bool))
    for branch, width in trace.branches(mode).items():
        layout = (20 if n == 16 else 1, width, 512)
        raw[branch + "_q"] = np.zeros_like(raw["x"])
        raw[branch + "_k"] = np.zeros(layout, np.float32)
        raw[branch + "_v"] = np.full(layout, .125, np.float32)
        raw[branch + "_out"] = np.full_like(raw["x"], .125)
    raw["query_input"] = raw["x"] + (.25 * raw["touch_out"] if mode == "NF" else 0)
    raw["y"] = raw["current_out"] + .5 * raw["history_out"]
    return raw


@pytest.mark.parametrize("mode", ["V", "NF"])
@pytest.mark.parametrize("n", [4, 16])
def test_unmodified_readout_layout_and_masks(mode, n):
    raw = fixture(mode, n)
    weights, checks = trace.reconstruct(raw, mode, n)
    assert set(weights) == ({"cur", "hist", "q"} if mode == "NF" else {"cur", "hist"})
    for branch, size in trace.branches(mode).items():
        w = weights[trace.SHORT[branch]]
        assert w.shape == (20, 8, n, size) and w.dtype == np.float64
        assert np.all(w == 1 / size)
    assert all(r["max_abs"] == 0 for r in checks)
    assert ("hist_all16" in trace.reduce_means(weights, n)) == (n == 16)


@pytest.mark.parametrize("field", ["query_input", "y", "gates", "valid", "tau", "history_k", "touch_out"])
def test_reject_wrong_wiring_sentinel_shape_and_clock(field):
    raw = fixture()
    if field == "valid":
        raw[field][-1] = False
    elif field == "history_k":
        raw[field] = raw[field][:1]
    elif field == "gates":
        raw[field][0, 0, 0] = 0
    else:
        raw[field].flat[-1] += .01
    with pytest.raises(ValueError):
        trace.reconstruct(raw, "NF", 16)


def test_split_softmax_scale_and_elementwise_bound():
    q, k, v = (np.zeros((1, n, 512), np.float32) for n in (4, 64, 64))
    q[0, 1, 128] = 4
    k[0, 2, 128] = 2
    out = np.zeros_like(q)
    out[0, -1, -1] = 4.99e-5
    w, audit = trace.attention(q, k, v, out)
    assert w[0, 2, 1, 2] == pytest.approx(np.e / (np.e + 63))
    assert w[0, 3, 1, 2] == 1 / 64
    assert 0.99 < audit["max_bound_fraction"][0] <= 1
    out[0, -1, -1] = 5.01e-5
    with pytest.raises(ValueError, match="SDPA"):
        trace.attention(q, k, v, out)


def test_action_and_clock_windows_are_distinct():
    w = np.zeros((20, 8, 16, 64))
    w[0, :, :4, 0] = 1
    w[1:, :, :4, 1] = 1
    w[:, :, 4:, 2] = 1
    means = trace.reduce_means({"hist": w}, 16)
    np.testing.assert_array_equal(means["hist_first4"][:3], [.05, .95, 0])
    np.testing.assert_array_equal(means["hist_tau0_first4"][:3], [1, 0, 0])
    np.testing.assert_array_equal(means["hist_all16"][:3], [.0125, .2375, .75])
    np.testing.assert_array_equal(means["hist_tau0_all16"][:3], [.25, 0, .75])


def test_export_integrity_order_and_unpaired_guard(tmp_path):
    raw = fixture("V")
    job = dict(job_id="fixture", role="self", replay_mode="V", source_mode="V", request_t=52)
    hashes = dict(rgb="r", state="s", length="l")
    destination = tmp_path / "out"
    meta = trace.export(destination, job, raw, raw, hashes, {}, origin="forward", n=16)
    info = dict(common_sha256=meta["common_sha256"], touch_sha256=None,
                noise_sha256=common.fingerprint(raw["noise"]), prediction_sha256=common.fingerprint(raw["target"]),
                gates_sha256=common.fingerprint(raw["gates"]))
    review_cached(destination, job, info, True)
    with gzip.open(destination / "heads.csv.gz", "rt") as f:
        assert len(list(csv.DictReader(f))) == 20 * 8 * 16
    tokens = common.csv_rows(destination / "tokens.csv")
    assert tokens[0]["source_indices"] == "21|23|25|27|29|31|33|35"
    assert tokens[16]["source_indices"] == "37|39|41|43|45|47|49|51"
    assert tokens[32]["view"] == "wrist" and tokens[32]["slot"] == "0"
    assert tokens[46]["row"] == "3" and tokens[46]["col"] == "2"
    assert tokens[-1]["source_indices"] == "52|52|52|52"
    with pytest.raises(ValueError, match="cross before source"):
        trace.export(tmp_path / "other", dict(job, role="cross"), raw, raw, hashes, {}, origin="forward", n=16)
    with pytest.raises(ValueError, match="output already exists"):
        with common.publish(destination, {}):
            pass
    (destination / "weights.npz").write_bytes(b"changed")
    with pytest.raises(ValueError, match="content hash"):
        common.checked_output(destination, job)


def test_import_saved_raw_after_interrupted_cpu_validation(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from scripts.fig6.replay import journal

    job = dict(job_id="fixture", archive_key="test", request_t=52, source_mode="V", role="self",
               replay_mode="V", replay_checkpoint_sha256="model")
    args = SimpleNamespace(journal=tmp_path / "journal", root=tmp_path / "root", inputs=tmp_path / "inputs")
    attempt = args.journal / "jobs/fixture/0001"
    attempt.mkdir(parents=True)
    raw = fixture("V")
    info = dict(input_sha256=dict(rgb="r", length="l", state="s"))
    rows = [dict(job_id="fixture", packet_sha256="p", input_ready=True)]
    jobs = {"fixture": job}
    monkeypatch.setattr(journal, "read_audit", lambda root: ([dict(archive_key="test", request_t="52")], []))
    monkeypatch.setattr(journal, "check_request", lambda *a: (raw, info))
    journal.put(attempt / "start.json", dict(job=job, packet_sha256="p", revision=common.REVISION,
                environment=common.ENVIRONMENT, model_sha256="model", card_sha256="c",
                capture_sha256="h", probe6_card_sha256=None))
    journal.put(attempt / "invoked.json", {"job_id": "fixture"})
    np.savez(attempt / "raw.npz", **raw)
    np.savez(attempt / "response.npz", **{k: raw[k] for k in common.OUTPUTS})
    assert journal.prior(args.journal, job, "p")[1] == "interrupted"
    journal.ingest(args, rows, jobs)
    assert journal.prior(args.journal, job, "p")[1] == "complete"
    assert common.read(attempt / "result.json")["recovered_from_saved_raw"]
    before = common.sha(args.root / "03_attention/fixture/READY")
    journal.ingest(args, rows, jobs)
    assert before == common.sha(args.root / "03_attention/fixture/READY")
    with pytest.raises(ValueError, match="completed"):
        journal.permit(args.journal, job, "p", "unnecessary retry")
