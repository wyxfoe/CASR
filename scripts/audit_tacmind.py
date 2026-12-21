"""D01-D02. Verify release bytes and the GSmini contract; compare CASR with upstream."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
import tarfile

import numpy as np

from fetch_tacmind import TASKS, checksums, digest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tacloop.splits import split_names


def require(value, message):
    if not value:
        raise ValueError(message)


def catalog(folder, task):
    import h5py
    from benchmark.contracts import (ObservationActionSpec, GRIPPER_REPRESENTATION,
                                     STATE_NAMES, ARM_JOINT_NAMES, RECORDING_FORMAT)

    for name, expected in checksums(folder / 'SHA256SUMS').items():
        require(digest(folder/name) == expected, f"{task} corrupted {name}")
    info = json.loads((folder/'collection.json').read_text())
    episodes = info["episodes"]
    suite, num = task.split("/")
    require(info["format"] == "tacmind.collection.v2" and info["suite"] == "tac_" + suite
            and info["task_id"] == int(num), "wrong collection")
    table = {f"{task}/{e['seed']}":e for e in episodes}
    names = {e['file'] for e in episodes}
    counts = Counter(e['shard'] for e in episodes)
    require(len(table) == len(names) == len(episodes) == 100 and len(counts) == 10
            and all(n == 10 for n in counts.values()), "wrong shard membership")
    splits = dict(zip(("train", "val", "test"), map(sorted, split_names(table, seed=0))))
    files = {}
    dest = folder / 'episodes'
    dest.mkdir(exist_ok=True)
    first_spec = None
    frames = {}
    for shard in sorted(counts):
        require(shard in checksums(folder / 'SHA256SUMS'), "unlisted shard")
        with tarfile.open(folder/shard, "r:") as tf:
            selected = {n:e for n,e in table.items() if e['shard'] == shard}
            recorded = [m.name for m in tf if m.name.endswith(".hdf5")]
            require(sorted(recorded) == sorted(e["file"] for e in selected.values()), "unexpected tar contents")
            for name, row in selected.items():
                seed = row["seed"]
                filename = f"{suite}{int(num)}_seed{seed}.hdf5"
                require(row["file"] == "episodes/" + filename, "unexpected name")
                member = tf.getmember(row["file"])
                require(member.isfile() and member.size == row['bytes'], "invalid file")
                path = dest / filename
                if not path.exists():
                    raw = tf.extractfile(member).read()
                    require(hashlib.sha256(raw).hexdigest() == row["sha256"], f"corrupt {name}")
                    tmp = path.with_suffix('.tmp')
                    tmp.write_bytes(raw)
                    tmp.replace(path)
                else:
                    require(digest(path) == row["sha256"], f"corrupt extracted file {name}")
                files[name] = path
                # The held-out split participates in checksums and schema only.
                with h5py.File(path, "r") as f:
                    meta = json.loads(f["data"].attrs["env_args"])
                    d = f["data/demo_0"]
                    spec = ObservationActionSpec.from_env_args(meta)
                    if first_spec is None:
                        first_spec = spec
                    require(meta["format"] == RECORDING_FORMAT and meta["backend"] == "gsmini"
                            and all(meta[k] == info[k] for k in ('suite','task_id','task_name'))
                            and d.attrs["success"] and d.attrs['seed'] == seed
                            and meta['joint_action']['observations'] == 'pre-action'
                            and meta['gripper_action']['representation'] == GRIPPER_REPRESENTATION
                            and meta['control_dt'] == 0.05 and spec == first_spec
                            and spec.state_names == STATE_NAMES and spec.arm_joint_names == ARM_JOINT_NAMES
                            and all(s != 0 for s in spec.arm_scale), f"contract error {name}")
                    n = frames[name] = row['frames']
                    require(d.attrs['num_samples'] == n and d["actions"].shape == (n,8)
                            and d["obs/joint_pos"].shape == (n,9), f"shape error {name}")
                    for camera in spec.camera_names:
                        g = d["obs"][camera]
                        require(tuple(g.attrs["frame_shape"]) == spec.camera_shape(camera)
                                and g.attrs["num_frames"] == n and g.attrs['lossless']
                                and g.attrs['format'] == 'tacmind.rgb.lossless-h264', "invalid RGB")
    require(set(dest.glob("*.hdf5")) == set(files.values()), "unexpected HDF5 files on disk")
    return info, first_spec, splits, files, frames


def compare(files, splits, spec):
    import h5py
    from benchmark.io.image_storage import RGBSequence
    from tacloop.datasets.tacmind import TacMindDataset
    ds = TacMindDataset(next(iter(files.values())).parent, cam_size=None)
    require({k:list(v) for k,v in ds.episode_splits().items()} == splits, "split mismatch")
    require(ds.action_offset == 0 and ds.sampling_rate == 20, "wrong action clock")
    rows, windows, images = 0, 0, 0
    for split in ("train","val"):
        for key in splits[split]:
            with ds.open_episode(key) as ep:
                target, _ = spec.read_joint_trajectory(ep.demo)
                state = ep.proprio(slice(0, len(target)))
                require(np.isfinite(state).all() and np.isfinite(target).all()
                        and abs(target[:,-1]).max() <= 1.00001, f"invalid control {key}")
                np.testing.assert_array_equal(target, ep.action(slice(0,len(target))))
                rows += len(target)
        part = ds.for_split(split)
        for item in (part[0], part[-1]):
            t = round(item['timestamp'] * spec.fps)
            with h5py.File(files[item["episode"]], "r") as f:
                demo = f['data/demo_0']
                y = spec.target_action(demo["actions"][t:t+16])
                np.testing.assert_array_equal(item['action'], y)
                np.testing.assert_array_equal(item['proprio'], demo['obs/joint_pos'][t])
                require(t >= 31 and len(y) == 16, "bad timing")
                for i,camera in enumerate(spec.camera_names):
                    actual = item["cams" if i < 2 else "tactile"][i%2]
                    np.testing.assert_array_equal(actual, RGBSequence(demo["obs"][camera])[t-31:t+1])
                    images += len(actual)
                windows += 1
    return dict(physical_targets_matched=rows, checked_boundary_windows=windows,
                matched_rgb_frames=images, test_payloads_decoded=0)


def audit(root, task, official):
    folder = root / "hdf5" / task
    info,spec,splits,files,frames = catalog(folder, task)
    print(task,"all shards, episodes and headers OK",flush=True)
    comparisons = compare(files,splits,spec)
    lengths = json.loads((official/'benchmark/config/gsmini_evaluation_lengths.json').read_text())
    limits = lengths["tasks"][info["suite"]][info["task_id"]]
    require(limits['task_name'] == info["task_name"], "official task name mismatch")
    limit = max(max(frames[n] for n in splits['train']), limits['max_recorded_steps']) + lengths['margin_steps']
    report = dict(task=task, task_name=info["task_name"], catalog_sha256=digest(folder/"collection.json"),
                  sums_sha256=digest(folder/"SHA256SUMS"), episodes=len(files), shards=10,
                  split=splits, split_sha256=hashlib.sha256(json.dumps(splits,sort_keys=True).encode()).hexdigest(),
                  frames={s:sum(frames[n] for n in group) for s,group in splits.items()},
                  spec=spec.to_dict(), action_offset=0, max_steps=limit,
                  checks=comparisons, reference={n:digest(official/"benchmark"/n)
                      for n in ("contracts.py","io/image_storage.py","config/gsmini_evaluation_lengths.json")})
    output = folder/'verified.json'
    content = json.dumps(report,indent=2,sort_keys=True,allow_nan=False) + "\n"
    if output.exists():
        require(output.read_text() == content,"different catalog exists")
    else:
        output.write_text(content)
    print(task, report['frames'], limit, comparisons, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("tasks", choices=TASKS, nargs="+")
    p.add_argument("--deps", type=Path, nargs="*", default=[])
    p.add_argument("--official", type=Path)
    args = p.parse_args()
    official = args.official or args.root/"TacMind"
    sys.path[:0] = [str(d.resolve()) for d in [official,*args.deps]]
    import hdf5plugin  # register Zstd before decoding
    for task in args.tasks:
        audit(args.root, task, official)
