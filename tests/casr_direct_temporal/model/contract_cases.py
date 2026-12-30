"""Read-only checks for Direct. Inputs are test fixtures, never policy trial data."""
import sys

import numpy as np
import pytest

from scripts.casr_st.spec import (TASK, PARENT, PARAMETERS, SAMPLING, SPATIAL,
                                  config, current_only, parent)
import adaptive_client as wire
import adaptive_sensors as sensors


def legacy():
    assert "D_SHORT" not in PARENT and "D_CUR" not in PARENT
    assert len(PARENT) == 5 and current_only("NH") and not current_only("D_CUR")
    with pytest.raises(ValueError):
        sensors.window_indices(32, visual_sampling="current")
    assert sensors.window_indices(32)[0].tolist() == [*range(1, 32, 2), 32]
    assert sensors.window_indices(32, visual_sampling="short")[0].tolist() == list(range(16, 33))


def observations(t, only_now):
    for i in range(max(0, t-31), t+1):
        # Prior RGB bytes need not exist in a Current ring.
        rgb = None if only_now and i != t else np.full((2, 256, 256, 3), i, np.uint8)
        pads = np.zeros((2, 28, 16), np.uint8)
        pads[0], pads[1] = i, i+1
        yield np.full(9, i, np.float32), rgb, pads


def pack():
    from adaptive_tac_archive import indices
    assert PARENT == {"D_SHORT": "D", "D_CUR": "D"}
    for mode in PARENT:
        only_now = mode == "D_CUR"
        sent, received = set(), {}
        for t in (0, 4, 16, 28, 32, 52):
            v = [t]*17 if only_now else [max(i, 0) for i in range(t-16, t+1)]
            z = [max(i, 0) for i in range(t-31, t+1)]
            ticks = indices(t, mode)
            assert ticks == dict(rgb_indices=v, length=min(t, 31), current_indices=[t]*4,
                                 touch_indices=z, uses_touch=True,
                                 history_source_indices=[t]*4 if only_now else v[:-1])
            packet = sensors.pack_history(list(observations(t, only_now)),
                                          visual_sampling=SAMPLING[mode])
            assert packet["rgb"][:, 0, 0, 0, 0].tolist() == v
            assert packet["length"] == min(t, 31)
            assert packet["touch"][:, 0, 0, 0].tolist() == z
            assert packet["touch"][:, 1, 0, 0].tolist() == [i+1 for i in z]
            meta, data, sent = wire.encode_packet(packet, mode, sent)
            assert meta["input_spec"] == config(mode)
            assert len(meta["frames"]) == (1 if only_now else 17)
            with pytest.raises(ValueError, match="specification"):
                wire.decode_packet(meta, dict(data), "D_SHORT" if only_now else "D_CUR", received)
            decoded, received = wire.decode_packet(meta, data, mode, received)
            assert all(np.array_equal(decoded[k], x) for k, x in packet.items())
        ticks = np.arange(80, 633, dtype=np.uint16)
        vi, ti, length = sensors.window_indices(ticks, 80, visual_sampling=SAMPLING[mode])
        expected = ticks.astype(np.int64)[:, None]
        assert np.array_equal(vi, np.maximum(expected + (np.zeros(17, int) if only_now
                                                         else np.arange(-16, 1)), 80))
        assert np.array_equal(ti, np.maximum(expected + np.arange(-31, 1), 80))
        assert np.array_equal(length, np.minimum(ticks-80, 31))


def sensor_cases():
    import torch
    from adaptive_policy import fields
    from unittest.mock import patch

    class RecordedCalls:
        def __init__(self):
            self.seen = []

        def encode_pooled(self, x):
            self.seen.append((x[:, 0, :, 0, 0, 0] * 255).round().long())
            return torch.arange(x.shape[2]*16)[None, :, None].expand(len(x), -1, 1024).float()

    def pad_path(net, rest, scale, pads):
        assert torch.equal(pads, pad_windows)
        return torch.zeros(len(pads), 16, 512), torch.ones(len(pads), 2, 64)

    t = np.array([0, 4, 35])
    video = torch.arange(36, dtype=torch.uint8)[:, None, None, None, None].expand(-1, 2, 256, 256, 3)
    pads = torch.arange(36, dtype=torch.uint8)[:, None, None, None].expand(-1, 2, 28, 16)
    pad_windows = pads[np.maximum(t[:, None] + np.arange(-31, 1), 0)]
    for mode in PARENT:
        train, online = RecordedCalls(), RecordedCalls()
        args = (None, torch.zeros(2, 28, 16), 1.)
        vi, _, length = sensors.window_indices(t, visual_sampling=SAMPLING[mode])
        with patch.object(sensors, "tactile_tokens", side_effect=pad_path):
            f = sensors.encode_sequence(train, *args, video, pads, t, mode=mode)
            g = sensors.encode(online, *args, video[vi], pad_windows, torch.as_tensor(length), mode=mode)
        assert set(f) == set(g) == set(fields(mode))
        assert all(torch.equal(f[k], g[k]) for k in f)
        assert all(torch.equal(x, y) for x, y in zip(train.seen, online.seen, strict=True))
        assert train.seen[0].tolist() == [[int(i)]*4 for i in t]
        assert f["current"].shape == (3, 64, 1024) and f["current"].dtype == torch.float16
        if mode == "D_CUR":
            assert len(train.seen) == 1 and "past" not in f
        else:
            assert len(train.seen) == 2 and train.seen[1].tolist() == vi[1:, :-1].tolist()
            assert not f["past"][0].any()
            expected = torch.arange(256).reshape(2, 2, 4, 16).float().mean(2)
            assert torch.equal(f["past"][1, :, 0], expected.flatten().half())


def bank():
    """An unreadable past member ensures selective extraction cannot regress."""
    from pathlib import Path
    import tempfile
    import torch
    from unittest.mock import patch
    import adaptive_bank
    from adaptive_plan import encoded, sha
    from adaptive_policy import tensor_hashes
    from openvitac_fm import statistics
    import recog07_freeze_train as native
    with tempfile.TemporaryDirectory() as d:
        folder = Path(d) / TASK
        folder.mkdir()
        (folder / "sensor.pt").write_bytes(b"unit fixture")
        shards = []
        for seed, split in enumerate(("train", "val")):
            path = folder / f"part{seed:03d}.npz"
            rows = {k: np.ones((2, *shape), np.float16)
                    for k, shape in adaptive_bank.SHAPES.items() if k not in ("length", "past")}
            rows.update(length=np.arange(2), past=np.array(["forbidden"], object),
                        ids=np.array([[seed, 0], [seed, 1]]),
                        state=np.full((2, 9), seed, np.float32), target=np.full((2, 16, 8), seed, np.float32))
            if split == "train":
                stats = {k: torch.as_tensor(x) for k, x in statistics(rows["state"], rows["target"]).items()}
            np.savez(path, **rows)
            shards.append(dict(file=path.name, n=2, sha256=sha(path), split=split))
        table = dict(task=TASK, ntrain=2, nval=2, shards=shards, sensor_sha256=sha(folder/"sensor.pt"))
        (folder / "complete.json").write_bytes(encoded(table))
        with patch.dict(adaptive_bank.TRAIN, {TASK: (2, 2)}), patch.object(
                native, "REFERENCE_STATS", tensor_hashes(stats)):
            b = adaptive_bank.Bank(Path(d), TASK, torch.device("cpu"), mode="D_CUR")
            assert set(b.features) == {"current", "touch", "instant", "length"}
            assert tensor_hashes(b.norm) == tensor_hashes(stats)
            assert "past" not in b.batch("D_CUR", [0, 2])
            with pytest.raises(ValueError, match="Object arrays"):
                adaptive_bank.Bank(Path(d), TASK, torch.device("cpu"), mode="D_SHORT")


def labels():
    from recog07_freeze_train_data import labels as label_windows

    class Episode:
        demo = {"actions": np.arange(25*8, dtype=np.float32).reshape(25, 8)}
        q = np.arange(25*9, dtype=np.float32).reshape(25, 9) + .5

        def action(self, s):
            return self.demo["actions"][s]

        def proprio(self, s):
            return self.q[s]

    e = Episode()
    q, y = label_windows(e)
    assert np.array_equal(q, e.q[:10]) and y.shape == (10, 16, 8)
    for i in range(len(q)):
        assert np.array_equal(y[i], e.demo["actions"][i:i+16])


def model_cases():
    import torch
    from adaptive_check import synthetic
    from adaptive_policy import check_backbone, fields, make_policy, tensor_hashes, velocity
    from adaptive_probe import probe
    from scripts.casr_direct_temporal.model import check_modes
    for mode in PARENT:
        assert parent(mode) == "D" and SPATIAL[mode] == "intact"
        stats = check_modes(None, mode)
        assert stats["modes"][mode]["n_total"] == PARAMETERS["D"]
        with pytest.raises(ValueError):
            make_policy(mode, "univtac_grasp_classify", 0, "cpu")
    for seed in (0, 1, 2):
        d = make_policy("D", TASK, seed, "cpu")
        reference = tensor_hashes(d.state_dict())
        shapes = {k: v.shape for k, v in d.named_parameters()}
        for mode in PARENT:
            m = make_policy(mode, TASK, seed, "cpu")
            check_backbone(m)
            assert m.input_spec == config(mode)
            assert tensor_hashes(m.state_dict()) == reference
            assert {k: v.shape for k, v in m.named_parameters()} == shapes
            assert sum(p.numel() for p in m.parameters() if p.requires_grad) == 24190218
            if seed != 0:
                continue
            f, c, y, z, t = synthetic(torch.device("cpu"))
            if mode == "D_CUR":
                with pytest.raises(ValueError):
                    velocity(m, f)
            spec = {k: f[k] for k in fields(mode)}
            # The optimizer-free probe must obey the sampling contract too.
            row = probe(m, spec, c, y, z, t, velocity_fn=velocity)
            assert row["mode"] == mode and ("past" in row["sha256"]) == (mode == "D_SHORT")
            assert "instant" in row["sha256"] and "touch" in row["sha256"]
            sink = {}
            feature = f["past"] if mode == "D_SHORT" else f["current"]
            captures = []
            handle = m["memory"].register_forward_hook(lambda mod, inputs, out: captures.append((inputs, out)))
            try:
                velocity(m, spec, sink)(z, t, c)
            finally:
                handle.remove()
            (seen, (now, second)), = captures
            assert seen[0] is f["current"] and seen[1] is feature
            assert now.shape == (3, 32, 512) and second.shape == (3, 64, 512)
            # Recompute independently before the second projection. The two
            # current temporal slots remain distinct even for identical frames.
            p = m["memory"]
            slots = feature.float().reshape(3, 2, 2, 16, 1024)
            raw = p.proj(slots) + p.cam_emb[None, :, None, None]
            expected = raw + p.time_emb[None, None, :2, None] + p.pos_emb[None, None, None]
            torch.testing.assert_close(second, expected.flatten(1, 3))
            assert "u" not in sink and "gq" not in sink
            assert torch.equal(sink["q"], m["casr"].norm_q(sink["x"]))
            assert torch.equal(sink["valid"], f["length"] > 0)
            residual = sink["c"] + sink["gf"]*sink["f"]
            second_read = (sink["gh"]*sink["r"]).masked_fill(~sink["valid"][:, None, None], 0)
            torch.testing.assert_close(sink["y"], residual + second_read)
            assert torch.equal(sink["y"][0], residual[0])


def flow():
    import torch
    from adaptive_check import synthetic
    from adaptive_policy import fields, keyed_noise, make_policy, physical, velocity
    from openvitac_fm import sample
    examples, state, _, _, _ = synthetic(torch.device("cpu"))
    noise = torch.stack([keyed_noise(TASK, 9000+i, 4*i) for i in range(3)])
    norm = {"cm": torch.arange(9) / 2, "cs": torch.arange(1, 10) / 3,
            "ym": torch.arange(8) / 3, "ys": torch.arange(1, 9) / 2}
    for mode in PARENT:
        m = make_policy(mode, TASK, 1, "cpu")
        f = {k: examples[k] for k in fields(mode)}
        seen = []
        pred = physical(m, norm, f, state, noise, lambda obs: seen.append(set(obs)))
        assert len(seen) == 20 and pred.shape == (3, 16, 8)
        assert all({"gf", "gh", "a", "f", "r"} <= obs and "gq" not in obs for obs in seen)
        c = (state - norm["cm"]) / norm["cs"]
        out = sample(velocity(m, f), c, noise, 10)
        assert torch.equal(pred, out * norm["ys"] + norm["ym"])


if __name__ == "__main__":
    {"legacy": legacy, "pack": pack, "sensors": sensor_cases, "bank": bank, "labels": labels,
     "model": model_cases, "flow": flow}[sys.argv[1]]()
