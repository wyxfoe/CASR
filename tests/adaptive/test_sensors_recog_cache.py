"""Offline miniature of the native per-episode materializer and CPU reducer."""
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import adaptive_recog_cache as cache
import adaptive_recog_cache_data as data
import adaptive_sensors as sensors


class Video:
    def encode_pooled(self, x):
        marker = x[:, :, ::2, 0, 0, 0] + 1
        return marker.flatten(1).repeat_interleave(16, 1)[..., None].expand(-1, -1, 1024)


def episode(n, shift):
    rng = np.random.default_rng(shift)
    state = rng.normal(size=(n, 9)).astype("f")
    cmd = rng.normal(size=(n+15, 8)).astype("f")
    target = cmd[np.arange(n)[:, None]+np.arange(16)]
    rgb = rng.integers(256, size=(n, 2, 256, 256, 3), dtype="u1")
    pads = rng.integers(256, size=(n+15, 2, 28, 16), dtype="u1")
    return state, target, rgb, pads


def reference(pads):
    x = pads.astype("f") / 255
    mean = x.mean(0, dtype="d").astype("f")
    return torch.from_numpy(mean), float((x - mean).std())


def test_two_shards_and_replay(tmp_path, monkeypatch):
    from sim_touch_codes import make_model

    rows = [dict(ordinal=i, seed=seed, split=split, count=n, frames=n+15, sha256=str(i))
            for i, (seed, split, n) in enumerate(((200, "train", 3), (data.PROBE, "val", 5)))]
    values = [episode(row["count"], i) for i, row in enumerate(rows)]
    plan = dict(rows=rows, shards=2, batch=2, revision="f"*40, spec={}, ntrain=3, nval=5,
                ae="AE", jepa={})
    initial = make_model("cpu")
    rest, scale = reference(values[0][3])
    ae = {k: v.state_dict() for k, v in initial.items()}
    sensor = dict(enc=ae["enc"], vq=ae["vq"], rest=rest, scale=scale)
    tok = tmp_path / "ae.pt"
    torch.save(dict(ae, no_vq=True, rest=rest.view(1, 2, 1, 1, 28, 16), scale=scale), tok)
    monkeypatch.setattr(cache, "plan_for", lambda *a: (plan, sensor))
    monkeypatch.setattr(data, "read_episode", lambda root, r, spec, **kw: values[r["ordinal"]])
    for module in (data, cache):
        monkeypatch.setattr(module, "TICKS", (0, 2, 4))
    monkeypatch.setattr(cache, "NTRAIN", 3)
    monkeypatch.setattr(cache, "NVAL", 5)
    monkeypatch.setattr(cache, "TRAIN_PADS", data.array_sha(values[0][3]))
    monkeypatch.setattr(cache, "EXPECTED", {
        r["split"]: {"ids": data.array_sha(data.ids(r)), "target": data.array_sha(values[i][1])}
        for i, r in enumerate(rows)})
    folder = tmp_path / data.TASK
    cache.share_json(folder / "plan.json", plan)
    cache.share_json(folder / "plan.json", plan)
    with pytest.raises(ValueError):
        cache.share_json(folder / "plan.json", dict(plan, batch=4))
    sensor_sha = cache.save_sensor(folder / "sensor.pt", sensor)
    assert cache.save_sensor(folder / "sensor.pt", sensor) == sensor_sha
    with pytest.raises(ValueError):
        cache.save_sensor(folder / "sensor.pt", dict(sensor, scale=1.))
    net, rest, scale = sensors.load_sensor(folder / "sensor.pt", "cpu")
    for i in (1, 0):
        row = rows[i]
        cache.materialize(None, folder, plan, row, tok, Video(), net, rest, scale)
        receipt = folder / cache.filenames(row)[1]
        stamp = dict(plan_sha256=data.sha(folder / "plan.json"), sensor_sha256=sensor_sha,
                     shard=i, rows=[[row["seed"], data.sha(receipt)]])
        cache.publish(folder / "workers" / f"{i}.json", stamp)
        if i == 1:
            with pytest.raises(FileNotFoundError):
                cache.reduce_cache(None, tmp_path, tok)
            assert not (folder / "complete.json").exists()
    result = cache.reduce_cache(None, tmp_path, tok)
    assert [s["split"] for s in result["shards"]] == ["train", "val"]
    assert result["ntrain"] == 3 and result["nval"] == 5
    assert result["metadata"]["calibration"]["frames"] == 18
    assert result["metadata"]["probe"]["reference"]["exact"]
    assert result == cache.reduce_cache(None, tmp_path, tok, verify=True)
    with pytest.raises(ValueError):
        cache.reduce_cache(None, tmp_path, tok)
    with np.load(folder / "replay.npz") as a:
        np.testing.assert_array_equal(a["length"], [0, 2, 4])
        assert set(a.files) == {"ids", "state", "rgb", "touch", "length"}
    with (folder / "part000.npz").open("ab") as f:
        f.write(b"changed")
    with pytest.raises(ValueError, match="shard identity"):
        cache.reduce_cache(None, tmp_path, tok, verify=True)


def test_calibration_detects_tail_and_validation_contamination():
    train = episode(2, 0)[-1]
    val = episode(3, 1)[-1]
    rest, scale = reference(train)
    sensor = dict(rest=rest, scale=scale)
    assert data.audit_calibration(train, sensor)["frames"] == len(train)
    for wrong in (train[:-15], np.concatenate([train, val])):
        with pytest.raises(AssertionError):
            data.audit_calibration(wrong, sensor)


def test_s3_label_validation_rejects_error():
    state, target, _, _ = episode(4, 8)
    row = dict(count=len(state), seed=202)
    a = {k: np.ones((len(state), *dims), np.float16) for k, dims in cache.FEATURES.items()}
    a["past"][0] = 0
    a.update(state=state, target=target, length=np.arange(4), ids=data.ids(row))
    cache.check_part(row, a)
    with pytest.raises(ValueError, match="history present"):
        cache.check_part(row, dict(a, past=np.ones_like(a["past"])))
    with pytest.raises(AssertionError):
        cache.check_part(row, dict(a, ids=a["ids"][::-1]))
    with pytest.raises(ValueError, match="invalid feature state"):
        cache.check_part(row, dict(a, state=np.tile(state, (1, 4))))
    with pytest.raises(ValueError, match="command alignment"):
        cache.check_part(row, dict(a, target=target[:, ::-1]))
