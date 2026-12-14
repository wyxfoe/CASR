"""Fit training-only statistics with bounded memory and explicit rest labels."""

from dataclasses import dataclass
from math import isfinite
from typing import Callable

import numpy as np

from .base import EpisodeDataset, EpisodeInfo


# Selection has shape (time,) for shared labels or (sensor, time) for per-pad labels.
# The callback gets the episode and absolute row slice so it can use external labels.
RestSelector = Callable[[EpisodeInfo, slice], np.ndarray]


@dataclass(frozen=True)
class Moments:
    mean: np.ndarray
    std: np.ndarray

    def normalize(self, values):
        return (np.asarray(values, dtype=np.float32) - self.mean) / self.std

    def denormalize(self, values):
        return np.asarray(values, dtype=np.float32) * self.std + self.mean


@dataclass(frozen=True)
class Preprocessing:
    sensor_names: tuple[str, ...]
    rest: np.ndarray
    rest_counts: np.ndarray
    proprio: Moments
    action: Moments | None
    tactile: Moments

    def tactile_residual(self, frames: np.ndarray) -> np.ndarray:
        """Preprocess a window in dataset sensor order, producing float32 residuals."""
        if frames.ndim != 5 or (frames.shape[0], *frames.shape[2:]) != self.rest.shape:
            raise ValueError("Tactile window geometry differs from the fitted sensors")
        residual = np.asarray(frames, dtype=np.float32) - self.rest[:, None]
        return (residual - self.tactile.mean[:, None, None, None, None]) / self.tactile.std[:, None, None, None, None]


class _Population:
    def __init__(self):
        self.count = 0
        self.mean = self.m2 = None

    def add(self, values):
        values = np.asarray(values, dtype=np.float64)
        if not len(values) or not np.isfinite(values).all():
            raise ValueError("Expected a nonempty chunk of finite training frames")
        n = len(values)
        mean = values.mean(axis=0)
        m2 = np.square(values - mean).sum(axis=0)
        if self.count == 0:
            self.count, self.mean, self.m2 = n, mean, m2
            return
        delta = mean - self.mean
        self.m2 += m2 + np.square(delta) * (self.count * n / (self.count + n))
        self.count += n
        self.mean += delta * n / self.count

    def moments(self, std_floor):
        if not self.count:
            raise ValueError("Cannot fit normalization without training frames")
        return _moments(self.mean, self.m2 / self.count, std_floor)


def _moments(mean, variance, std_floor):
    return Moments(mean.astype(np.float32), np.sqrt(np.maximum(variance, std_floor ** 2)).astype(np.float32))


def fit_preprocessing(dataset: EpisodeDataset, rest_frames: RestSelector, *,
                      chunk_frames: int = 32, std_floor: float = 1e-3) -> Preprocessing:
    """Use each raw train row once, regardless of window overlap, stride or action offset.

    The rest image is a per-sensor pixel mean over labeled unloaded frames.
    Tactile normalization uses one scalar mean and standard deviation per sensor
    over its pixel residuals across all training frames.
    """
    if chunk_frames < 1 or not isfinite(std_floor) or std_floor <= 0:
        raise ValueError("chunk_frames and std_floor must be positive")
    sensors = len(dataset.sensor_names)
    proprio, action, pixels = _Population(), _Population(), _Population()
    rest_sums = None
    rest_counts = np.zeros(sensors, dtype=np.int64)
    for episode in dataset.training_episodes():
        with dataset.open_episode(episode.episode) as reader:
            for start in range(0, episode.length, chunk_frames):
                rows = slice(start, min(start + chunk_frames, episode.length))
                n = rows.stop - rows.start
                state = reader.proprio(rows)
                if state.shape != (n, dataset.cond_dim):
                    raise ValueError(f"{episode.episode}: invalid training proprio shape {state.shape}")
                proprio.add(state)
                if dataset.action_dim:
                    commands = reader.action(rows)
                    if commands.shape != (n, dataset.action_dim):
                        raise ValueError(f"{episode.episode}: invalid training action shape {commands.shape}")
                    action.add(commands)
                tactile = reader.tactile(rows)
                if tactile.ndim != 5 or tactile.shape[:2] != (sensors, n):
                    raise ValueError(f"{episode.episode}: invalid training tactile shape {tactile.shape}")
                if rest_sums is None:
                    rest_sums = np.zeros((sensors, *tactile.shape[2:]), dtype=np.float64)
                if tactile.shape[2:] != rest_sums.shape[1:]:
                    raise ValueError("Tactile geometry changed between training episodes")
                pixels.add(tactile.swapaxes(0, 1))
                mask = np.asarray(rest_frames(episode, rows))
                if mask.shape == (n,):
                    mask = np.broadcast_to(mask, (sensors, n))
                if mask.dtype != np.bool_ or mask.shape != (sensors, n):
                    raise ValueError("Rest labels must be boolean with shape (time,) or (sensor, time)")
                for sensor, selected in enumerate(mask):
                    rest_sums[sensor] += tactile[sensor, selected].sum(axis=0, dtype=np.float64)
                rest_counts += mask.sum(axis=1)
    if rest_sums is None or (rest_counts == 0).any():
        raise ValueError("Each sensor needs labeled rest frames in the training split")
    rest = rest_sums / rest_counts[:, None, None, None]
    axes = (1, 2, 3)
    pixel_residual_mean = pixels.mean - rest
    residual_mean = pixel_residual_mean.mean(axis=axes)
    residual_variance = (pixels.m2 / pixels.count + np.square(pixel_residual_mean)).mean(axis=axes)
    residual_variance -= np.square(residual_mean)
    return Preprocessing(dataset.sensor_names, rest.astype(np.float32), rest_counts,
                         proprio.moments(std_floor), action.moments(std_floor) if action.count else None,
                         _moments(residual_mean, residual_variance, std_floor))
