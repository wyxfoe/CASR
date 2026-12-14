"""Read extracted TacMind GSmini v2 recordings and decode native joint targets."""

import json
from contextlib import contextmanager
from importlib import import_module
from io import BytesIO
from math import isclose
from pathlib import Path

import numpy as np

from ._io import stack_rgb
from .base import EpisodeInfo, WindowConfig, WindowDataset


CAMERAS = ("agentview", "wristview")
TACTILE = ("gsmini_left", "gsmini_right")
RGB_FORMATS = ("tacmind.rgb.lossless-h264", "tacmind.rgb.h264")


class TacMindDataset(WindowDataset):
    """Point root at the extracted recordings for a single task or pass one HDF5 path."""

    def __init__(self, root, *, cam_size=(256, 256), tactile_size=None,
                 window=WindowConfig(), split="train", seed=0, splits=None):
        import h5py

        root = Path(root)
        self.cam_size, self.tactile_size = cam_size, tactile_size
        self._files = {}
        signature = None
        episodes = []
        paths = sorted(root.rglob("*.hdf5")) if root.is_dir() else [root]
        for path in paths:
            with h5py.File(path, "r") as file:
                data = file["data"]
                if tuple(data) != ("demo_0",):
                    raise ValueError(f"{path}: expected exactly one demo_0 recording")
                demo = data["demo_0"]
                meta = json.loads(data.attrs["env_args"])
                if meta["format"] != "tacmind.recording.v2" or meta["backend"] != "gsmini":
                    raise ValueError(f"{path}: expected a TacMind GSmini v2 recording")
                if not demo.attrs["success"]:
                    continue
                task = f"{meta['suite'].removeprefix('tac_')}/{meta['task_id']:02d}"
                episode = f"{task}/{demo.attrs['seed']}"
                joint = meta["joint_action"]
                arm_names, state_names = tuple(joint["arm_joint_names"]), tuple(joint["state_names"])
                length = int(demo.attrs["num_samples"])
                if (len(arm_names) != 7 or len(state_names) != 9
                        or demo["actions"].shape != (length, 8) or demo["obs/joint_pos"].shape != (length, 9)):
                    raise ValueError(f"{path}: invalid command or state axes")
                for name in (*CAMERAS, *TACTILE):
                    stream = demo[f"obs/{name}"]
                    if stream.attrs["format"] not in RGB_FORMATS or stream.attrs["num_frames"] != length:
                        raise ValueError(f"{path}: invalid RGB format or frame count for {name}")
                current = (task, arm_names, state_names)
                if signature is None:
                    signature, dt = current, float(meta["control_dt"])
                if signature != current or not isclose(dt, meta["control_dt"]):
                    raise ValueError("TacMind requires one task, joint ordering and control rate per dataset")
                self._files[episode] = path
                episodes.append(EpisodeInfo(episode, task, length))
        if not episodes:
            raise ValueError(f"{root}: no successful TacMind HDF5 episodes found")
        super().__init__(episodes, dataset_id="tacmind/gsmini", sampling_rate=1 / dt,
                         action_dim=8, cond_dim=9, sensor_names=TACTILE,
                         window=window, split=split, seed=seed, splits=splits)

    @contextmanager
    def open_episode(self, episode):
        import h5py

        try:
            import_module("hdf5plugin")  # Registers the Zstd filter used by the official writer.
        except ModuleNotFoundError as error:
            if error.name != "hdf5plugin":
                raise
        with h5py.File(self._files[episode], "r") as file:
            data = file["data"]
            yield _TacMindEpisode(self, data["demo_0"], json.loads(data.attrs["env_args"]))


class _TacMindEpisode:
    def __init__(self, dataset, demo, meta):
        self.dataset, self.demo = dataset, demo
        joint = meta["joint_action"]
        self.scale = np.asarray(joint["arm_scale"], dtype=np.float32)
        self.offset = np.asarray(joint["arm_offset"], dtype=np.float32)
        if (self.scale.shape != (7,) or self.offset.shape != (7,)
                or not np.isfinite(self.scale).all() or not np.isfinite(self.offset).all()):
            raise ValueError("Invalid TacMind arm_scale or arm_offset")
        self.dt = float(meta["control_dt"])

    def cams(self, rows):
        streams = (_h264_rows(self.demo[f"obs/{key}"], rows) for key in CAMERAS)
        return stack_rgb(streams, self.dataset.cam_size)

    def tactile(self, rows):
        streams = (_h264_rows(self.demo[f"obs/{key}"], rows) for key in TACTILE)
        return stack_rgb(streams, self.dataset.tactile_size)

    def proprio(self, rows):
        return np.asarray(self.demo["obs/joint_pos"][rows], dtype=np.float32)

    def action(self, rows):
        commands = np.asarray(self.demo["actions"][rows], dtype=np.float32)
        commands[:, :-1] = commands[:, :-1] * self.scale + self.offset
        return commands

    def timestamps(self, rows):
        return np.arange(rows.start, rows.stop, dtype=np.float64) * self.dt


def _h264_rows(group, rows):
    import av

    # Index entries are first frame, frame count, byte offset, byte count.
    index = group["index"][:]
    block = int(np.searchsorted(index[:, 0], rows.start, side="right")) - 1
    chunks = []
    cursor = rows.start
    while cursor < rows.stop and 0 <= block < len(index):
        start, count, offset, size = map(int, index[block])
        if not start <= cursor < start + count:
            break
        end = min(start + count, rows.stop)
        encoded = group["encoded"][offset:offset + size].tobytes()
        with av.open(BytesIO(encoded), mode="r", format="h264") as stream:
            frames = [frame.to_ndarray(format="rgb24") for i, frame in enumerate(stream.decode(video=0))
                      if cursor - start <= i < end - start]
        if len(frames) != end - cursor:
            raise ValueError(f"{group.name}: H.264 block differs from its index")
        chunks.extend(frames)
        cursor = end
        block += 1
    if cursor != rows.stop:
        raise ValueError(f"{group.name}: incomplete H.264 frame index")
    return np.stack(chunks)
