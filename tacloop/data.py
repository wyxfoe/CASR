"""Frame-aligned policy samples from the per-episode LeRobot cache."""

import glob
import os
from math import prod
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch
from torch.utils.data import Dataset


DEC = 8
WINDOW = 32
HORIZON = 16
DEFAULT_CACHE = "/home/sia/Workspace/IROS2027/tac-loop/work/d1/cache_all"


class _FrameReader:
    """Read windows from a C-order NPY member, keeping the last window for overlap."""

    def __init__(self, stream):
        self.stream = stream
        version = np.lib.format.read_magic(stream)
        read_header = {
            (1, 0): np.lib.format.read_array_header_1_0,
            (2, 0): np.lib.format.read_array_header_2_0,
        }[version]
        shape, fortran_order, self.dtype = read_header(stream)
        if fortran_order or self.dtype.hasobject:
            raise ValueError("Image members must be C-order numeric arrays")
        self.frame_shape = shape[1:]
        self.frame_bytes = prod(self.frame_shape) * self.dtype.itemsize
        self.offset = stream.tell()
        self.start = self.stop = 0
        self.window = None

    def read(self, start, stop):
        if self.start <= start < stop <= self.stop:
            return self.window[start - self.start:stop - self.start]

        overlap = self.start <= start < self.stop
        first_new = self.stop if overlap else start
        self.stream.seek(self.offset + first_new * self.frame_bytes)
        raw = self.stream.read((stop - first_new) * self.frame_bytes)
        frames = np.frombuffer(raw, dtype=self.dtype).reshape(-1, *self.frame_shape)
        if overlap:
            frames = np.concatenate((self.window[start - self.start:], frames))
        self.window, self.start, self.stop = frames, start, stop
        return frames


class _EpisodeReader:
    def __init__(self, path):
        with np.load(path, allow_pickle=False, mmap_mode="r") as data:
            self.state, self.pose, self.grip, self.action = (
                data[key] for key in ("state", "pose", "grip", "action")
            )
        self.archive = ZipFile(path)
        self.readers = {}

    def frames(self, key, t):
        if key not in self.readers:
            stream = self.archive.open(f"{key}.npy")
            try:
                self.readers[key] = _FrameReader(stream)
            except Exception:
                stream.close()
                raise
        return self.readers[key].read(t - WINDOW + 1, t + 1)

    def close(self):
        for reader in self.readers.values():
            reader.stream.close()
        self.archive.close()


class EpisodeDataset(Dataset):
    """A sample is one decision with a 32-frame history and 16 future actions.

    The cache can be a directory or an episode file glob. Episode IDs are the
    file stems, such as `ep000`. Only one episode's small numeric arrays and
    the most recent image windows are retained per process.
    """

    def __init__(self, cache=DEFAULT_CACHE):
        cache = os.path.expanduser(os.fspath(cache))
        pattern = os.path.join(cache, "ep*.npz") if os.path.isdir(cache) else cache
        self.files = {path.stem: path for path in map(Path, sorted(glob.glob(pattern)))}
        if not self.files:
            raise FileNotFoundError(f"No episode archives match {pattern!r}")

        self.samples = []
        for episode, path in self.files.items():
            with np.load(path, allow_pickle=False, mmap_mode="r") as data:
                n_frames = len(data["timestamp"])
            self.samples.extend(
                (episode, t) for t in range(WINDOW - 1, n_frames - HORIZON, DEC)
            )
        self._active_episode = None
        self._reader = None
        self._pid = None

    def episode_splits(self):
        """Return train, validation and test episode names, including short episodes."""
        from tacloop.splits import split_names
        # must match the tactile tokenizer exactly, otherwise held-out episodes
        # were seen during Stage I
        return split_names(self.files)

    def split_indices(self):
        """Return ordered train, validation and test sample indices by episode."""
        groups = self.episode_splits()
        split_by_episode = {ep: i for i, group in enumerate(groups) for ep in group}
        splits = ([], [], [])
        for index, (episode, _) in enumerate(self.samples):
            splits[split_by_episode[episode]].append(index)
        return splits

    def __len__(self):
        return len(self.samples)

    def __getstate__(self):
        return {**self.__dict__, "_reader": None, "_active_episode": None, "_pid": None}

    def close(self):
        if self._reader is not None:
            self._reader.close()
            self._reader = None
            self._active_episode = None

    def _episode(self, episode):
        pid = os.getpid()
        if self._active_episode != episode or self._pid != pid:
            self.close()
            self._reader = _EpisodeReader(self.files[episode])
            self._active_episode, self._pid = episode, pid
        return self._reader

    def camera_window(self, episode, t):
        frames = self._episode(episode).frames("cams", t).transpose(1, 0, 4, 2, 3)
        return torch.from_numpy(np.ascontiguousarray(frames, dtype=np.float32)).div_(255)

    def sample(self, index, *, load_cams=True):
        episode, t = self.samples[index]
        reader = self._episode(episode)
        proprio = np.concatenate((reader.state[t], reader.pose[t], reader.grip[t:t + 1]))
        tactile = reader.frames("tactile", t).transpose(1, 0, 2, 3)
        sample = {
            "tactile": torch.from_numpy(np.ascontiguousarray(tactile, dtype=np.float32)).div_(255),
            "proprio": torch.from_numpy(proprio.astype(np.float32, copy=False)),
            "action": torch.from_numpy(reader.action[t + 1:t + 1 + HORIZON].astype(np.float32)),
            "action_now": torch.from_numpy(reader.action[t].astype(np.float32)),
            "episode": episode,
            "t": t,
        }
        if load_cams:
            sample["cams"] = self.camera_window(episode, t)
        return sample

    def __getitem__(self, index):
        return self.sample(index)
