"""Read local OpenViTac LeRobot v2.1 episodes without changing action space."""

import json
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from ._io import json_lines, release_path, stack_rgb, video_rows
from .base import EpisodeInfo, WindowConfig, WindowDataset


_CAMS = ("observation.images.head", "observation.images.wrist")
_TACTILE = ("observation.images.tactile_left", "observation.images.tactile_right")


class OpenViTacDataset(WindowDataset):
    """Point root at a single sensor/task directory, with its original meta and videos.

    Both Xense releases share the default camera names. Simulation enables BC
    only when given an explicit action key from a release with commands.
    """

    def __init__(self, root, *, task_id, domain, cam_keys=None, tactile_keys=None,
                 proprio_key="observation.state", action_key=None, cam_size=(256, 256),
                 tactile_size=None, window=None, split="train", seed=0, splits=None):
        if domain not in ("real", "sim"):
            raise ValueError("domain must be 'real' or 'sim'")
        self.root = Path(root).resolve()
        with (self.root / "meta/info.json").open(encoding="utf-8") as source:
            info = json.load(source)
        if info["codebase_version"] != "v2.1":
            raise ValueError("The OpenViTac adapter expects a LeRobot v2.1 release")
        self.cam_keys = _CAMS if cam_keys is None else tuple(cam_keys)
        self.tactile_keys = _TACTILE if tactile_keys is None else tuple(tactile_keys)
        if domain == "real" and action_key is None:
            action_key = "action"
        if not self.cam_keys or not self.tactile_keys:
            raise ValueError("Specify both camera and tactile feature keys from the release metadata")
        self.cam_size, self.tactile_size = cam_size, tactile_size
        self.proprio_key, self.action_key = proprio_key, action_key
        self._info = info
        features = info["features"]
        for key in (*self.cam_keys, *self.tactile_keys):
            if features[key]["dtype"] != "video":
                raise ValueError(f"Expected an MP4 video feature for {key!r}")
        for key in (proprio_key, action_key):
            if key is not None and (len(features[key]["shape"]) != 1 or features[key]["dtype"] != "float32"):
                raise ValueError(f"Expected a float32 vector feature for {key!r}")
        action_dim = features[action_key]["shape"][0] if action_key else 0
        cond_dim = features[proprio_key]["shape"][0]
        if domain == "real" and (action_dim, cond_dim) != (7, 8):
            raise ValueError("Expected OpenViTac real-world 7-D commands and 8-D state")
        self._episode_indices = {}
        episodes = []
        for row in json_lines(self.root / "meta/episodes.jsonl"):
            index = row["episode_index"]
            episode = str(index)
            self._episode_indices[episode] = index
            episodes.append(EpisodeInfo(episode, task_id, row["length"]))
        if window is None:
            if action_dim:
                raise ValueError("Set WindowConfig(action_offset=...) after verifying release action alignment")
            window = WindowConfig(action_horizon=0)
        super().__init__(episodes, dataset_id=f"openvitac/{domain}", sampling_rate=info["fps"],
                         action_dim=action_dim, cond_dim=cond_dim, sensor_names=self.tactile_keys,
                         window=window, split=split, seed=seed, splits=splits)

    @contextmanager
    def open_episode(self, episode):
        import pyarrow.parquet as pq

        index = self._episode_indices[episode]
        fields = {"episode_index": index, "episode_chunk": index // self._info["chunks_size"]}
        path = release_path(self.root, self._info["data_path"].format(**fields))
        with pq.ParquetFile(path) as file:
            required = {"timestamp", self.proprio_key}
            if self.action_key:
                required.add(self.action_key)
            missing = required.difference(file.schema_arrow.names)
            if missing or file.metadata.num_rows != self._episodes[episode].length:
                raise ValueError(f"{path}: Parquet differs from release metadata, missing columns {sorted(missing)}")
            yield _LeRobotEpisode(self, file, fields)


class _LeRobotEpisode:
    def __init__(self, dataset, parquet, fields):
        self.dataset, self.parquet, self.fields = dataset, parquet, fields

    def _column(self, key, rows, dtype):
        chunks = []
        offset = 0
        for group in range(self.parquet.num_row_groups):
            length = self.parquet.metadata.row_group(group).num_rows
            if offset + length > rows.start:
                for batch in self.parquet.iter_batches(batch_size=256, row_groups=[group], columns=[key]):
                    start = max(rows.start - offset, 0)
                    stop = min(rows.stop - offset, len(batch))
                    if start < stop:
                        chunks.extend(batch.column(0).slice(start, stop - start).to_pylist())
                    offset += len(batch)
                    if offset >= rows.stop:
                        return np.asarray(chunks, dtype=dtype)
            else:
                offset += length
        raise ValueError(f"Missing rows {rows} for Parquet column {key!r}")

    def _videos(self, keys, rows, size):
        path = self.dataset._info["video_path"]
        streams = (video_rows(release_path(self.dataset.root, path.format(video_key=key, **self.fields)), rows)
                   for key in keys)
        return stack_rgb(streams, size)

    def cams(self, rows):
        return self._videos(self.dataset.cam_keys, rows, self.dataset.cam_size)

    def tactile(self, rows):
        return self._videos(self.dataset.tactile_keys, rows, self.dataset.tactile_size)

    def proprio(self, rows):
        return self._column(self.dataset.proprio_key, rows, np.float32)

    def action(self, rows):
        if self.dataset.action_key is None:
            raise ValueError("No expert action column configured")
        return self._column(self.dataset.action_key, rows, np.float32)

    def timestamps(self, rows):
        timestamps = self._column("timestamp", rows, np.float64)
        return timestamps.reshape(rows.stop - rows.start)
