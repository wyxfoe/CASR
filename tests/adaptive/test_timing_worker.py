"""CPU fixtures for the two timing passes, using the native midpoint integrator."""
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import adaptive_timing as timing


class FakeCuda:
    def synchronize(self):
        pass

    def reset_peak_memory_stats(self):
        pass

    def memory_allocated(self):
        return 128

    memory_reserved = max_memory_allocated = max_memory_reserved = memory_allocated

    def Event(self, enable_timing):
        return SimpleNamespace(record=lambda: None, elapsed_time=lambda end: 1.0)


class Sensors:
    def __init__(self):
        self.encodes = 0

    def visual_tokens(self, vm, clip):
        assert clip.shape[1] in (4, 16)
        return clip[:, :, 0, 0, 0, 0].float().mean().half()

    def tactile_tokens(self, net, rest, scale, touch):
        return touch[0, 0, 0, 0, 0].half(), touch[0, -1, 1, 0, 0].half()

    def encode(self, vm, net, rest, scale, rgb, touch, length, *, mode):
        self.encodes += 1
        features = dict(current=rgb[0, -1, 0, 0, 0, 0].half(), length=length)
        if mode != "NH":
            features["past"] = rgb[0, :-1, 0, 0, 0, 0].float().mean().half()
        if mode != "V":
            features["touch"], features["instant"] = self.tactile_tokens(net, rest, scale, touch)
        return features


def keyed_noise(task, scene, t, draw):
    assert draw == 0 and (scene, t) == (timing.PINS[task][0], timing.PINS[task][1][-1])
    return torch.arange(128, dtype=torch.float32).reshape(16, 8) / 100


def velocity(model, features, observer=None):
    assert observer is None and not torch.is_grad_enabled()
    assert features["length"].shape == (1,)
    assert features["current"].item() == 16
    return lambda x, tau, global_cond: global_cond[:, None, :8] + features["current"].float()


class Worker:
    def __init__(self, args):
        self.args = args
        self.vm = self.net = self.rest = self.scale = None
        self.model = torch.nn.Linear(1, 1).eval()
        self.norm = dict(cm=torch.tensor(2.), cs=torch.tensor(3.),
                         ym=torch.tensor(4.), ys=torch.tensor(5.))
        self.calls = []

    def plan(self, scene, t, packed):
        self.calls.append(t)
        assert set(packed) == {"state", "rgb", "touch", "length"}
        assert scene == timing.PINS[self.args.task][0] and np.ndim(packed["length"]) == 0
        assert packed["rgb"].shape == (17, 2, 256, 256, 3)
        assert packed["touch"].shape == (32, 2, 28, 16)
        state = torch.from_numpy(packed["state"])[None]
        cond = (state - 2.) / 3.
        noise = torch.arange(128, dtype=torch.float32).reshape(1, 16, 8) / 100
        fn = lambda x, tau, global_cond: global_cond[:, None, :8] + 16
        out = timing.sample(fn, cond, noise, 10)[0].numpy() * 5 + 4
        if self.args.task == "univtac_grasp_classify":
            out[:, 7] *= 0.04
        return dict(target=out, gates=np.zeros((20, 16, 3), dtype="f"),
                    noise=noise[0].numpy(), latency_ms=3.0)


def make_replay(path, task, invalid=None):
    episode, ticks = timing.PINS[task]
    dim = 9 if task == "recog07" else 8
    data = dict(ids=np.array([(episode, t) for t in ticks], dtype=np.int64),
                length=np.minimum(ticks, 31), state=np.arange(3*dim, dtype="f").reshape(3, dim),
                touch=np.zeros((3, 32, 2, 28, 16), dtype=np.uint8),
                rgb=np.broadcast_to(np.arange(17, dtype=np.uint8)[None, :, None, None, None, None],
                                    (3, 17, 2, 256, 256, 3)))
    if invalid:
        data.update(invalid)
    np.savez_compressed(path, **data)
    return timing.replay(path, task)


@pytest.mark.parametrize(("task", "mode"), [
    ("recog07", "Full"), ("recog07", "NH"), ("recog07", "V"),
    ("univtac_grasp_classify", "D"),
])
def test_native_plan_vs_independent_components(task, mode, tmp_path, monkeypatch):
    sensors = Sensors()
    monkeypatch.setitem(sys.modules, "adaptive_sensors", sensors)
    monkeypatch.setitem(sys.modules, "adaptive_policy", SimpleNamespace(velocity=velocity, keyed_noise=keyed_noise))
    args = SimpleNamespace(task=task, mode=mode, warmup=1, repeats=2)
    packets = make_replay(tmp_path / "replay.npz", task)
    worker, result = Worker(args), {}
    timing.benchmark(worker, packets, args, FakeCuda(), result)
    ticks = timing.PINS[task][1]
    assert worker.calls == [*ticks, ticks[-1], ticks[-1], ticks[-1]]
    assert sensors.encodes == 5
    assert [r["t"] for r in result["initial_plans"]] == list(ticks)
    summary = result["local_plan"]["summary"]
    assert "cuda_ms" not in summary
    assert summary["wall_ms"]["deadline_ms"] == timing.budget_ms(task)
    assert summary["wall_ms"]["n"] == 2
    assert len(result["local_plan"]["warmup"]) == 1
    stages = result["components"]
    assert ("past" in stages) == (mode != "NH")
    assert ("touch" in stages) == (mode != "V")
    assert {"current", "sensors", "model", "velocity20"} <= stages.keys()
    for series in stages.values():
        assert series["summary"]["cuda_ms"]["n"] == 2
        assert len(series["warmup"]) == 1
    np.testing.assert_allclose(result["flow_times"], np.arange(20)/20, atol=1e-7)


@pytest.mark.parametrize("invalid", [
    {"ids": np.array([[1201007, 0], [1201007, 4], [1201007, 53]])},
    {"length": np.array([0, 4, 0])},
    {"state": np.full((3, 9), np.nan, dtype="f")},
    {"touch": np.zeros((3, 16, 512), dtype=np.float16)},
])
def test_reject_misaligned_or_cached_inputs(tmp_path, invalid):
    with pytest.raises(ValueError):
        make_replay(tmp_path / "replay.npz", "recog07", invalid)


def test_worker_drift_is_not_accepted():
    base = dict(gates=np.zeros((20, 16, 3), dtype="f"), latency_ms=0.,
                noise=np.zeros((16, 8), dtype="f"), target=np.zeros((16, 8), dtype="f"))
    with pytest.raises(AssertionError):
        timing.check_output(dict(base, noise=base["noise"] + 1), base)
    with pytest.raises(ValueError):
        timing.check_output(dict(base, target=base["target"] * np.nan))


def test_no_overwrite_or_gpu_on_missing_inputs(tmp_path):
    args = timing.parse_args(["--run", str(tmp_path), "--cache", str(tmp_path), "--out",
                              str(tmp_path / "result"), "--task", "recog07", "--mode", "IS"])
    assert args.warmup == 20 and args.repeats == 100
    with pytest.raises(FileNotFoundError):
        timing.execute(args)
    assert not (args.out / "completed.json").exists()
    failed = args.out / "failure.json"
    receipt = failed.read_bytes()
    with pytest.raises(FileExistsError):
        timing.execute(args)
    assert failed.read_bytes() == receipt


def test_cli_receipt_on_cpu(monkeypatch, tmp_path):
    args = timing.parse_args(["--run", str(tmp_path), "--cache", str(tmp_path / "cache"),
                              "--out", str(tmp_path / "timing"), "--task", "recog07",
                              "--mode", "Full", "--warmup", "1", "--repeats", "2"])
    cache = args.cache / args.task
    cache.mkdir(parents=True)
    make_replay(cache / "replay.npz", args.task)
    (cache / "sensor.pt").write_bytes(b"CPU sensor fixture")
    timing.write(cache / "complete.json", dict(task=args.task, split_sha256="d" * 64,
                 sensor_sha256=timing.sha(cache / "sensor.pt"),
                 replay_sha256=timing.sha(cache / "replay.npz")))
    folder = tmp_path / "train" / "recog07" / "Full_s0"
    folder.mkdir(parents=True)
    (folder / "model.pt").write_bytes(b"CPU model fixture")
    timing.write(folder / "completed.json", dict(task=args.task, mode=args.mode, seed=0, steps=8000,
                 optimizer_steps=8000, cache_sha256=timing.sha(cache / "complete.json"),
                 split_sha256="d" * 64, config_hash="e" * 64, git="f" * 40, stats_sha256={},
                 params=2, trainable=2, sha256={"model.pt": timing.sha(folder / "model.pt")}))

    class Loaded(Worker):
        def __init__(self, run, task, device, cache):
            assert (run, task, device, cache) == (args.run, args.task, "cuda:0", args.cache)
            super().__init__(args)

        def select(self, mode, seed):
            self.model.task, self.model.mode, self.model.train_seed = args.task, mode, seed

    device = FakeCuda()
    device.device_count = lambda: 1
    device.get_device_properties = lambda n: SimpleNamespace(name="fixture", total_memory=512, uuid="opaque")
    monkeypatch.setattr(torch, "cuda", device)
    monkeypatch.setattr(torch.backends.cudnn, "version", lambda: None)
    monkeypatch.setattr(torch, "set_float32_matmul_precision", lambda p: None)
    monkeypatch.setattr(torch, "get_float32_matmul_precision", lambda: "high")
    monkeypatch.setattr(timing, "sources", lambda: {"fixture": "a" * 64})
    monkeypatch.setitem(sys.modules, "adaptive_infer", SimpleNamespace(Worker=Loaded))
    monkeypatch.setitem(sys.modules, "adaptive_sensors", Sensors())
    monkeypatch.setitem(sys.modules, "adaptive_policy", SimpleNamespace(
        velocity=velocity, keyed_noise=keyed_noise, check_backbone=lambda model: None,
        tensor_hashes=lambda norm: {}))

    timing.execute(args)
    done = timing.read(args.out / "completed.json")
    raw = timing.read(args.out / "timing.json")
    assert done["timing_sha256"] == timing.sha(args.out / "timing.json")
    assert done["steady_input"] == dict(episode=1201007, t=52, length=31)
    assert done["policy_parameters"]["total"] == 2
    assert done["first_plan_ms"] == raw["initial_plans"][0]["wall_ms"]
    assert done["cold_start_ms"] >= done["first_plan_ms"]
    assert done["local_plan"]["worker_ms"]["n"] == 2
    assert done["components"]["velocity20"]["cuda_ms"]["n"] == 2
    assert "opaque" not in str(raw)
    import adaptive_timing_report as report
    assert report.cohort([args.out])["by_mode"]["Full"]["local_plan"] == done["local_plan"]
    with pytest.raises(ValueError, match="duplicate mode"):
        report.cohort([args.out, args.out])
    other = tmp_path / "other"
    other.mkdir()
    raw["mode"] = done["mode"] = "D"
    raw["environment"]["uuid_sha256"] = "2" * 64
    timing.write(other / "timing.json", raw)
    done["timing_sha256"] = timing.sha(other / "timing.json")
    timing.write(other / "completed.json", done)
    with pytest.raises(ValueError, match="mixed input"):
        report.cohort([args.out, other])
    with (args.out / "timing.json").open("a") as f:
        f.write(" ")
    with pytest.raises(ValueError, match="checksum"):
        report.cohort([args.out])
    (folder / "model.pt").write_bytes(b"other checkpoint")
    with pytest.raises(ValueError, match="checkpoint digest"):
        timing.provenance(args)


def test_partial_series_survives_failure_without_summary():
    results = iter([1, 2, 3])
    output = {}
    with pytest.raises(StopIteration):
        timing.run_series(timing.Timer(FakeCuda()), "local_plan", lambda: next(results),
                          output=output, warmup=1, repeats=4)
    assert len(output["local_plan"]["warmup"]) == 1
    assert len(output["local_plan"]["steady"]) == 2
    assert "summary" not in output["local_plan"]
