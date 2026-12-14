"""Episode-local, map-style benchmark windows with native timing."""

from bisect import bisect_right
from contextlib import AbstractContextManager
from copy import copy
from dataclasses import dataclass
from math import isfinite
from operator import index as integer_index
from typing import Literal, Mapping, NamedTuple, Protocol, Sequence, TypedDict

import numpy as np

from tacloop.splits import split_names


Split = Literal["train", "val", "test"]


class EpisodeInfo(NamedTuple):
    episode: str
    task_id: str
    length: int


@dataclass(frozen=True)
class WindowConfig:
    history_frames: int = 32
    action_horizon: int = 16
    action_offset: int = 0
    stride: int = 1

    def __post_init__(self):
        for name, minimum in (("history_frames", 1), ("action_horizon", 0),
                              ("action_offset", 0), ("stride", 1)):
            if integer_index(getattr(self, name)) < minimum:
                raise ValueError(f"{name} must be at least {minimum}")


class Sample(TypedDict):
    cams: np.ndarray          # (camera, time, height, width, RGB), uint8
    tactile: np.ndarray       # (sensor, time, height, width, RGB), uint8
    proprio: np.ndarray       # (cond_dim,), float32 at the decision
    action: np.ndarray | None # (action_horizon, action_dim), float32 for BC
    episode: str
    timestamp: float          # Decision timestamp in seconds in the recording clock
    task_id: str
    dataset_id: str
    history_frames: int
    history_duration: float   # Oldest to newest observation, in seconds
    action_horizon: int
    action_duration: float    # Time covered by the chunk at native rate, in seconds
    sampling_rate: float      # Native Hz


class EpisodeReader(Protocol):
    def cams(self, rows: slice) -> np.ndarray: ...
    def tactile(self, rows: slice) -> np.ndarray: ...
    def proprio(self, rows: slice) -> np.ndarray: ...
    def action(self, rows: slice) -> np.ndarray: ...
    def timestamps(self, rows: slice) -> np.ndarray: ...


class EpisodeDataset(Protocol):
    dataset_id: str
    action_dim: int
    cond_dim: int
    sensor_names: tuple[str, ...]
    split: Split
    history_frames: int
    history_duration: float
    action_horizon: int
    action_duration: float
    action_offset: int
    sampling_rate: float

    def __len__(self) -> int: ...
    def __getitem__(self, index: int) -> Sample: ...
    def episode_splits(self) -> dict[Split, tuple[str, ...]]: ...
    def training_episodes(self) -> Sequence[EpisodeInfo]: ...
    def open_episode(self, episode: str) -> AbstractContextManager[EpisodeReader]: ...


class WindowDataset:
    """Keep one prefix count per episode and open the source only when it is read."""

    def __init__(self, episodes: Sequence[EpisodeInfo], *, dataset_id: str,
                 sampling_rate: float, action_dim: int, cond_dim: int,
                 sensor_names: tuple[str, ...], window: WindowConfig, split: Split,
                 seed: int, splits: Mapping[Split, Sequence[str]] | None):
        if not isfinite(sampling_rate) or sampling_rate <= 0:
            raise ValueError("sampling_rate must be finite and positive")
        if action_dim < 0 or cond_dim < 1 or bool(action_dim) != bool(window.action_horizon):
            raise ValueError("BC requires positive action_dim and horizon. Analysis requires both to be zero.")
        if not sensor_names or len(set(sensor_names)) != len(sensor_names):
            raise ValueError("sensor_names must be nonempty and unique")
        self._episodes = {e.episode: e for e in episodes}
        if not episodes or len(self._episodes) != len(episodes) or any(e.length < 1 for e in episodes):
            raise ValueError("Episode IDs must be unique and all episodes must have frames")
        if splits is None:
            lists = split_names(self._episodes, seed=seed)
            splits = dict(zip(("train", "val", "test"), lists))
        names = tuple(name for group in splits.values() for name in group)
        if (set(splits) != {"train", "val", "test"} or len(set(names)) != len(names)
                or set(names) != self._episodes.keys()):
            raise ValueError("Episode splits must be disjoint and cover the episode catalog")
        self._splits = {key: tuple(sorted(group)) for key, group in splits.items()}
        self.dataset_id = dataset_id
        self.action_dim, self.cond_dim, self.sensor_names = action_dim, cond_dim, sensor_names
        self.history_frames = window.history_frames
        self.history_duration = (window.history_frames - 1) / sampling_rate
        self.action_horizon, self.action_offset = window.action_horizon, window.action_offset
        self.action_duration = window.action_horizon / sampling_rate
        self.sampling_rate = sampling_rate
        self._stride = window.stride
        self._set_split(split)

    def _set_split(self, split: Split):
        self.split = split
        self._active: list[EpisodeInfo] = []
        self._ends: list[int] = []
        tail = max(0, self.action_offset + self.action_horizon - 1) if self.action_dim else 0
        end = 0
        for name in self._splits[split]:
            episode = self._episodes[name]
            count = len(range(self.history_frames - 1, episode.length - tail, self._stride))
            if count:
                end += count
                self._active.append(episode)
                self._ends.append(end)

    def for_split(self, split: Split):
        view = copy(self)
        view._set_split(split)
        return view

    def episode_splits(self) -> dict[Split, tuple[str, ...]]:
        return dict(self._splits)

    def training_episodes(self) -> tuple[EpisodeInfo, ...]:
        return tuple(self._episodes[name] for name in self._splits["train"])

    def __len__(self) -> int:
        return self._ends[-1] if self._ends else 0

    def __getitem__(self, index: int) -> Sample:
        index = integer_index(index)
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        episode_index = bisect_right(self._ends, index)
        first = self._ends[episode_index - 1] if episode_index else 0
        episode = self._active[episode_index]
        t = self.history_frames - 1 + (index - first) * self._stride
        history = slice(t - self.history_frames + 1, t + 1)
        decision = slice(t, t + 1)
        action_start = t + self.action_offset
        with self.open_episode(episode.episode) as reader:
            action = None
            if self.action_dim:
                action = reader.action(slice(action_start, action_start + self.action_horizon))
                if action.shape != (self.action_horizon, self.action_dim):
                    raise ValueError(f"{episode.episode}: unexpected action shape {action.shape}")
            proprio = reader.proprio(decision)
            if proprio.shape != (1, self.cond_dim):
                raise ValueError(f"{episode.episode}: unexpected proprio shape {proprio.shape}")
            cams, tactile = reader.cams(history), reader.tactile(history)
            if (cams.shape[1] != self.history_frames
                    or tactile.shape[:2] != (len(self.sensor_names), self.history_frames)):
                raise ValueError(f"{episode.episode}: incomplete camera or tactile history")
            timestamp = float(reader.timestamps(decision)[0])
        return {
            "cams": cams, "tactile": tactile, "proprio": proprio[0], "action": action,
            "episode": episode.episode, "timestamp": timestamp, "task_id": episode.task_id,
            "dataset_id": self.dataset_id, "history_frames": self.history_frames,
            "history_duration": self.history_duration, "action_horizon": self.action_horizon,
            "action_duration": self.action_duration, "sampling_rate": self.sampling_rate,
        }

    def open_episode(self, episode: str) -> AbstractContextManager[EpisodeReader]:
        raise NotImplementedError
