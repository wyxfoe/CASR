"""Read tactile-bench trajectories for observation and contact analysis."""

from contextlib import contextmanager
from pathlib import Path

import numpy as np

from ._io import jpeg_rows, json_lines, release_path, stack_rgb
from .base import EpisodeInfo, WindowConfig, WindowDataset


class TactileBenchDataset(WindowDataset):
    """Use the published HDF5 observation fields and expose action=None."""

    def __init__(self, root, *, task_id, tactile_stream="rgb_marker", cam_size=(256, 256),
                 tactile_size=None, window=WindowConfig(action_horizon=0), split="train",
                 seed=0, splits=None):
        root = Path(root).resolve()
        self.tactile_stream = tactile_stream
        if tactile_stream not in ("rgb", "rgb_marker"):
            raise ValueError("Expected the rgb or rgb_marker tactile stream")
        self.cam_size, self.tactile_size = cam_size, tactile_size
        self._files = {}
        episodes = []
        for row in json_lines(root / "episodes.jsonl"):
            if row["task"] != task_id:
                continue
            name = f"{task_id}/{row['seed']}"
            self._files[name] = release_path(root, row["hdf5"])
            episodes.append(EpisodeInfo(name, task_id, row["num_frames"]))
        super().__init__(episodes, dataset_id="tactile-bench", sampling_rate=60,
                         action_dim=0, cond_dim=9, sensor_names=("left_tactile", "right_tactile"),
                         window=window, split=split, seed=seed, splits=splits)

    @contextmanager
    def open_episode(self, episode):
        import h5py

        with h5py.File(self._files[episode], "r") as file:
            length = self._episodes[episode].length
            if file["embodiment/joint"].shape != (length, 9) or file["step"].shape != (length,):
                raise ValueError(f"{episode}: HDF5 joint or step shape disagrees with episode index")
            yield _TactileBenchEpisode(self, file)


class _TactileBenchEpisode:
    def __init__(self, dataset, file):
        self.dataset, self.file = dataset, file

    def cams(self, rows):
        streams = (jpeg_rows(self.file[f"observation/{role}/rgb"], rows) for role in ("head", "wrist"))
        return stack_rgb(streams, self.dataset.cam_size)

    def tactile(self, rows):
        streams = (jpeg_rows(self.file[f"tactile/{side}/{self.dataset.tactile_stream}"], rows)
                   for side in self.dataset.sensor_names)
        return stack_rgb(streams, self.dataset.tactile_size)

    def proprio(self, rows):
        return np.asarray(self.file["embodiment/joint"][rows], dtype=np.float32)

    def action(self, rows):
        raise ValueError("tactile-bench expert commands have not been verified")

    def timestamps(self, rows):
        return np.asarray(self.file["step"][rows], dtype=np.float64) / 120
