import json
from contextlib import contextmanager
from io import BytesIO

import numpy as np
import pytest

from tacloop.datasets import WindowConfig, open_dataset
from tacloop.datasets.base import EpisodeInfo, WindowDataset
from tacloop.datasets.preprocessing import fit_preprocessing


class SyntheticEpisodes(WindowDataset):
    def __init__(self, window, splits=None):
        self.reads = []
        self.lengths = {"0": 7, "1": 9, "2": 3, "3": 8, "4": 11}
        super().__init__([EpisodeInfo(k, "task", v) for k, v in self.lengths.items()],
                         dataset_id="synthetic", sampling_rate=20, action_dim=2, cond_dim=1,
                         sensor_names=("left", "right"), window=window, split="train", seed=5, splits=splits)

    @contextmanager
    def open_episode(self, episode):
        self.reads.append(episode)
        yield SyntheticReader(int(episode), self.lengths[episode])


class SyntheticReader:
    def __init__(self, episode, length):
        self.values = np.arange(length) + 30 * episode

    def cams(self, rows):
        return np.broadcast_to(self.values[rows][None, :, None, None, None], (1, len(self.values[rows]), 1, 1, 3))

    def tactile(self, rows):
        return np.concatenate((self.cams(rows) + 1, self.cams(rows) + 11)).astype(np.uint8)

    def proprio(self, rows):
        return self.values[rows, None].astype(np.float32)

    def action(self, rows):
        return np.stack((self.values[rows], -self.values[rows]), axis=1).astype(np.float32)

    def timestamps(self, rows):
        return np.arange(len(self.values))[rows] / 20


SPLITS = {"train": ("0", "1", "2"), "val": ("3",), "test": ("4",)}


def test_default_episode_splits_are_deterministic_and_disjoint():
    window = WindowConfig(history_frames=2, action_horizon=2)
    data = SyntheticEpisodes(window)
    groups = data.episode_splits()
    assert groups == SyntheticEpisodes(window).episode_splits()
    assert sum(map(len, groups.values())) == len(set().union(*groups.values())) == len(data.lengths)
    for split, names in groups.items():
        assert {item["episode"] for item in data.for_split(split)} == set(names)
    invalid = dict(SPLITS, test=("0", "4"))
    with pytest.raises(ValueError, match="disjoint"):
        SyntheticEpisodes(window, invalid)


@pytest.mark.parametrize("offset", [0, 1, 3])
def test_action_offset_and_no_cross_episode_windows(offset):
    data = SyntheticEpisodes(WindowConfig(3, 2, offset, stride=2), SPLITS)
    expected = [(episode, t) for episode in SPLITS["train"]
                for t in range(2, data.lengths[episode]) if (t - 2) % 2 == 0
                and t + offset + 1 < data.lengths[episode]]
    assert len(data) == len(expected)
    assert data.reads == []
    for i, (episode, t) in enumerate(expected):
        sample = data[i]
        identity = 30 * int(episode)
        assert sample["episode"] == episode
        assert sample["timestamp"] == t / 20
        assert sample["history_duration"] == 2 / 20
        assert sample["action_duration"] == 2 / 20
        np.testing.assert_array_equal(sample["cams"][0, :, 0, 0, 0], np.arange(t - 2, t + 1) + identity)
        np.testing.assert_array_equal(sample["tactile"][1, :, 0, 0, 0], np.arange(t - 2, t + 1) + identity + 11)
        np.testing.assert_array_equal(sample["proprio"], [t + identity])
        np.testing.assert_array_equal(sample["action"][:, 0], [t + offset + identity, t + offset + identity + 1])
    assert data[-1]["episode"] == expected[-1][0]
    with pytest.raises(IndexError):
        data[len(data)]


def test_statistics_and_rest_labels_only_read_training_episodes(monkeypatch):
    data = SyntheticEpisodes(WindowConfig(3, 2, 1), SPLITS).for_split("test")
    native_open = data.open_episode
    selected_episodes = set()

    def guarded_open(episode):
        assert episode in SPLITS["train"]
        return native_open(episode)

    def rest_labels(episode, rows):
        assert episode.episode in SPLITS["train"]
        selected_episodes.add(episode.episode)
        indices = np.arange(rows.start, rows.stop)
        return np.stack((indices == 0, indices == 1))

    monkeypatch.setattr(data, "open_episode", guarded_open)
    stats = fit_preprocessing(data, rest_labels, chunk_frames=2)
    assert data.reads == list(SPLITS["train"])
    assert selected_episodes == set(SPLITS["train"])
    train_values = np.concatenate([SyntheticReader(int(e), data.lengths[e]).values for e in SPLITS["train"]])
    np.testing.assert_allclose(stats.proprio.mean, [train_values.mean()])
    np.testing.assert_allclose(stats.action.mean, [train_values.mean(), -train_values.mean()])
    np.testing.assert_allclose(stats.action.std, [train_values.std()] * 2)
    np.testing.assert_array_equal(stats.rest_counts, [3, 3])
    np.testing.assert_allclose(stats.rest[:, 0, 0, 0], [31, 42])
    np.testing.assert_allclose(stats.tactile.mean, [train_values.mean() - 30, train_values.mean() - 31])
    np.testing.assert_allclose(stats.tactile.std, [train_values.std()] * 2)


def _write_video(av, target, values, *, format, rate):
    with av.open(target, "w", format=format) as container:
        stream = container.add_stream("libx264rgb", rate=rate, options={"crf": "0", "threads": "1"})
        stream.width = stream.height = 16
        stream.pix_fmt = "rgb24"
        for value in values:
            pixels = np.full((16, 16, 3), value, np.uint8)
            container.mux(stream.encode(av.VideoFrame.from_ndarray(pixels, format="rgb24")))
        container.mux(stream.encode())


def test_tacmind_decodes_controller_targets_and_packed_rgb(tmp_path, capsys):
    h5py, av = pytest.importorskip("h5py"), pytest.importorskip("av")
    rate, length = 20, 6
    scale, offset = np.arange(1, 8), np.arange(7) - 3
    meta = {"format": "tacmind.recording.v2", "backend": "gsmini", "suite": "tac_precision",
            "task_id": 4, "control_dt": 1 / rate,
            "joint_action": {"arm_joint_names": [f"j{i}" for i in range(7)], "state_names": [f"j{i}" for i in range(9)],
                             "arm_scale": scale.tolist(), "arm_offset": offset.tolist()}}
    commands = np.broadcast_to(np.arange(length, dtype=np.float32)[:, None], (length, 8)).copy()
    commands[:, -1] = np.linspace(-1, 1, length)
    for episode in range(3):
        with h5py.File(tmp_path / f"{episode}.hdf5", "w") as file:
            data = file.create_group("data")
            data.attrs["env_args"] = json.dumps(meta)
            demo = data.create_group("demo_0")
            demo.attrs.update(success=True, seed=episode, num_samples=length)
            demo["actions"] = commands
            demo["obs/joint_pos"] = np.ones((length, 9), dtype=np.float32)
            for i, key in enumerate(("agentview", "wristview", "gsmini_left", "gsmini_right")):
                group = demo.create_group(f"obs/{key}")
                group.attrs.update(format="tacmind.rgb.lossless-h264", frame_shape=(16, 16, 3), num_frames=length)
                payload, index = bytearray(), []
                for start in (0, 2):
                    last = 2 if start == 0 else length
                    sink = BytesIO()
                    _write_video(av, sink, np.arange(start, last) + 20 * i, format="h264", rate=rate)
                    block = sink.getvalue()
                    index.append((start, last - start, len(payload), len(block)))
                    payload.extend(block)
                group["index"] = np.asarray(index, dtype=np.int64)
                group["encoded"] = np.frombuffer(payload, dtype=np.uint8)
    data = open_dataset("tacmind", root=tmp_path, cam_size=None, window=WindowConfig(3, 2, 0))
    sample = data[0]
    assert (data.cond_dim, data.action_dim, data.sampling_rate) == (9, 8, 20)
    np.testing.assert_allclose(sample["action"][:, :-1], commands[2:4, :-1] * scale + offset)
    np.testing.assert_array_equal(sample["action"][:, -1], commands[2:4, -1])
    np.testing.assert_array_equal(sample["cams"][0, :, 0, 0, 0], [0, 1, 2])
    np.testing.assert_array_equal(sample["tactile"][1, :, 0, 0, 0], [60, 61, 62])
    from scripts.inspect_dataset import inspect_hdf5

    inspect_hdf5(tmp_path / "0.hdf5")
    schema = capsys.readouterr().out
    assert "data/demo_0/actions (6, 8) float32" in schema
    assert '"physics_dt": "not present"' in schema


@pytest.mark.parametrize("domain", ["real", "sim"])
def test_openvitac_uses_actual_parquet_and_episode_video(tmp_path, domain):
    pa, pq, av = (pytest.importorskip(name) for name in ("pyarrow", "pyarrow.parquet", "av"))
    video_keys = [f"observation.images.{k}" for k in ("head", "wrist", "tactile_left", "tactile_right")]
    data_pattern = "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet"
    video_pattern = "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4"
    features = {key: {"dtype": "video", "shape": [16, 16, 3]} for key in video_keys}
    features["observation.state"] = {"dtype": "float32", "shape": [8]}
    rate, length = (30 if domain == "real" else 60), 7
    state = np.arange(length * 8, dtype=np.float32).reshape(length, 8)
    columns = {"observation.state": pa.array(state.tolist(), type=pa.list_(pa.float32())),
               "timestamp": pa.array(np.arange(length) / rate, type=pa.float32())}
    if domain == "real":
        features["action"] = {"dtype": "float32", "shape": [7]}
        columns["action"] = pa.array(state[:, :7].tolist(), type=pa.list_(pa.float32()))
    else:
        columns["timestamp"] = pa.array((np.arange(length)[:, None] / rate).tolist(),
                                        type=pa.list_(pa.float32(), 1))
    (tmp_path / "meta").mkdir()
    (tmp_path / "meta/info.json").write_text(json.dumps({"codebase_version": "v2.1", "fps": rate, "chunks_size": 2,
                                                        "features": features, "data_path": data_pattern,
                                                        "video_path": video_pattern}))
    with (tmp_path / "meta/episodes.jsonl").open("w") as metadata:
        for episode in range(3):
            metadata.write(json.dumps({"episode_index": episode, "length": length}) + "\n")
            fields = {"episode_chunk": episode // 2, "episode_index": episode}
            path = tmp_path / data_pattern.format(**fields)
            path.parent.mkdir(parents=True, exist_ok=True)
            pq.write_table(pa.table(columns), path, row_group_size=2)
            for i, key in enumerate(video_keys):
                path = tmp_path / video_pattern.format(**fields, video_key=key)
                path.parent.mkdir(parents=True, exist_ok=True)
                _write_video(av, str(path), np.arange(length) + 20 * i, format="mp4", rate=rate)
    window = WindowConfig(3, 2, 1) if domain == "real" else WindowConfig(3, 0)
    data = open_dataset("openvitac", root=tmp_path, task_id="insert_USB", domain=domain, window=window, cam_size=None)
    sample = data.for_split("test")[1]
    assert sample["timestamp"] == pytest.approx(3 / rate)
    np.testing.assert_array_equal(sample["proprio"], state[3])
    np.testing.assert_array_equal(sample["cams"][1, :, 0, 0, 0], [21, 22, 23])
    if domain == "real":
        np.testing.assert_array_equal(sample["action"], state[4:6, :7])
    else:
        assert sample["action"] is None


def test_tactile_bench_reads_measured_state_without_promoting_it_to_action(tmp_path):
    h5py = pytest.importorskip("h5py")
    from PIL import Image

    task = "tb_insert_hdmi"
    length = 5
    with (tmp_path / "episodes.jsonl").open("w") as metadata:
        for episode in range(3):
            relative = f"{task}/{episode}.hdf5"
            metadata.write(json.dumps({"task": task, "seed": episode, "num_frames": length, "hdf5": relative}) + "\n")
            path = tmp_path / relative
            path.parent.mkdir(exist_ok=True)
            with h5py.File(path, "w") as file:
                file["embodiment/joint"] = np.broadcast_to(np.arange(length)[:, None], (length, 9))
                file["step"] = 2 * np.arange(length) + 10
                keys = ["observation/head/rgb", "observation/wrist/rgb", "tactile/left_tactile/rgb_marker",
                        "tactile/right_tactile/rgb_marker"]
                for sensor, key in enumerate(keys):
                    stream = file.create_dataset(key, (length,), dtype=h5py.vlen_dtype(np.uint8))
                    for row in range(length):
                        sink = BytesIO()
                        Image.new("RGB", (16, 16), (sensor * 20 + row,) * 3).save(sink, format="JPEG")
                        stream[row] = np.frombuffer(sink.getvalue(), dtype=np.uint8)
    data = open_dataset("tactile-bench", root=tmp_path, task_id=task, cam_size=None, window=WindowConfig(2, 0))
    sample = data[-1]
    assert sample["action"] is None and data.action_dim == 0
    assert sample["action_horizon"] == 0 and sample["action_duration"] == 0
    assert sample["timestamp"] == 18 / 120
    np.testing.assert_array_equal(sample["proprio"], np.full(9, 4))
    np.testing.assert_array_equal(sample["tactile"][1, :, 0, 0, 0], [63, 64])
