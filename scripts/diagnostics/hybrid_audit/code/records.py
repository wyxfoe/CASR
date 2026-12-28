"""Read only the pinned development archives and independently decode numeric inputs."""
from __future__ import annotations

import ast
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import subprocess
from zipfile import ZipFile

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[4]
X = Path("/home/sia/Workspace/IROS2027/tacloop")
BATCH = X / "runs/hybrid_audit_20261228_230819"
OUT = BATCH / "A_code"
EXTERNAL = X.parent / "tac-loop/latent-A2A"
FR = X / "runs/fr3_subtasks_20261217"
TM = X / "runs/bench_dev_20261221"
OV = X / "runs/openvitac_20261215"
ORIGINAL = OV / "vq_multitask_v1"
M02 = OV / "crossed/challenge_1222b"
DUAL = M02 / "memory_cache"
ARMS = ("vision", "parallel", "query", "hybrid")
FR_TASKS = ("cap", "draw", "dispense", "gauze")
TM_TASKS = ("recog/07", "recog/03")
MAIN = ("draw", "dispense", "recog/07")
EXTRA = ("cap", "gauze", "recog/03", "crossed")
FIRST = {"recog/07": 1201007, "recog/03": 20006}
REV = {"fr3": "931c75582c521d01ce11aa6d609219f6622f540b",
       "tm": "1bb3ada49fe38804187880f46af6df67bd9fa9da",
       "crossed": "b72542d58c091687ee591bdcf7b5fb5d9a0fbf34"}
# Digest of the entire source_sha256 dictionary, including the external DiT.
SOURCES = {"fr3": "0f5371ec2e9959e5b90ae6910bd18f32c99596721a9e60479392929db82630d1",
           "tm": "76be57f5d3e21c87100573f8b1ef9ce41f3e8495b0abc8ac13d697b46213d8c8",
           "hybrid": "a22ff8094355e1da02895548bd984b13302201b694a1e24cd531016a67e5f70b",
           "vision": "630cf7467ca56ed8e771aa714ebbbf7223bf2e404dcb773e784d592d0c7b94e0",
           "transfer": "f2c2bb74d4ed2d20b8930ef37234b79c6bf2ff01f1dafec3570f9e5b37a38898"}


def require(ok, label):
    if not ok:
        raise ValueError(label)


def read(path):
    return json.loads(path.read_text())


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def digest(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


def array_sha(x):
    return hashlib.sha256(np.ascontiguousarray(x)).hexdigest()


def verify(path, expected):
    require(sha(path) == expected, f"SHA256 mismatch {path}")


def git_bytes(rev, file):
    return subprocess.check_output(["git", "show", f"{rev}:{file}"], cwd=ROOT)


def family(task):
    if task in FR_TASKS:
        return "fr3"
    if task in TM_TASKS:
        return "tm"
    require(task == "crossed", f"unknown task {task}")
    return task


def folder(task, arm, seed):
    require(arm in ARMS and seed in range(3), "arm or seed")
    key = f"{arm}_s{seed}"
    kind = family(task)
    if kind == "fr3":
        return FR / "models/dit02" / task / key
    if kind == "tm":
        return TM / "policy" / ("caps01" if seed == 0 else "caps12") / task / key
    if arm in ("vision", "hybrid"):
        return ORIGINAL / "paths/crossed" / (key if arm == "vision" else f"ae_s{seed}")
    return ORIGINAL / "crossed/ae" / f"block1_{key}"


def expected_config(task, arm, seed):
    cfg = dict(mode=arm, seed=seed, site="block1", batch=128, steps=8000, lr=2e-4,
               horizon=16, draws=4, midpoint=10)
    kind = family(task)
    if kind == "fr3":
        cfg.update(task=task, objective="fm", target="absolute command +1 to +16")
    if kind == "tm":
        cfg.update(task=task, objective="flow matching", target="physical commands at t through t+15",
                   condition_dim=36, axis="7 arm joints and continuous gripper", action_offset=0,
                   history=32, execution=4, clipping="official simulator only")
    if kind == "crossed":
        cfg.update(objective="factorial", steps=2500, pilot=False)
        if arm != "vision":
            cfg.update(representation="ae", tactile_fit="shared simulation, frozen")
    return cfg


@lru_cache(None)
def source_check(tag, encoded):
    sources = json.loads(encoded)
    require(digest(sources) == SOURCES[tag], f"unknown source bundle {tag}")
    for rel, h in sources.items():
        path = (ROOT if rel.startswith(("tacloop/", "scripts/")) else EXTERNAL / "roboverse_learn/il") / rel
        if rel == "scripts/train_tacmind.py":
            old = git_bytes(REV["tm"], rel)
            require(hashlib.sha256(old).hexdigest() == h, "TacMind historical trainer")
            # Only these functions are used from the current TacMind trainer.
            def selected(text):
                return {n.name: ast.dump(n) for n in ast.parse(text).body
                        if isinstance(n, ast.FunctionDef) and n.name in ("noise", "project")}
            require(selected(old) == selected(path.read_bytes()) and len(selected(old)) == 2,
                    "TacMind project or noise differs")
        else:
            verify(path, h)
        if tag == "fr3" and rel.startswith(("scripts/", "tacloop/")):
            require(hashlib.sha256(git_bytes(REV["crossed"], rel)).hexdigest() == h,
                    f"FR3 release snapshot mismatch {rel}")


def physical_rows(state, command, ts, offset):
    c = np.concatenate([state[ts]] + [state[ts] - state[np.maximum(ts - lag, 0)]
                                        for lag in (1, 4, 8)], axis=1)
    return c, command[ts[:, None] + np.arange(offset, offset + 16)]


def training_norm(c, y):
    def stats(x):
        return x.astype("d").mean(0).astype("f"), np.maximum(x.astype("d").std(0), 1e-5).astype("f")
    cm, cs = stats(c)
    ym, ys = stats(y.reshape(-1, 8))
    return dict(cm=cm, cs=cs, ym=ym, ys=ys)


def fr_windows(index, name, task, subset):
    row = index["records"][name]
    require(row["split"] == subset and subset in ("train", "val")
            and name in index["split"][subset], "FR3 partition")
    j = FR_TASKS.index(task)
    bounds = row["bounds"]
    if j + 1 >= len(bounds):
        return None
    lo, hi = bounds[j:j + 2]
    ts = np.arange(31, row["frames"], 8)
    ts = ts[(ts - 31 >= lo) & (ts + 16 < hi)]
    path = EXTERNAL.parent / "work/d1/cache_all" / (name + ".npz")
    with ZipFile(path) as archive:
        for item in ("state.npy", "action.npy"):
            info = archive.getinfo(item)
            require([info.CRC, info.file_size] == row["archive"][item], f"{name} raw {item}")
    with np.load(path, allow_pickle=False) as raw:
        state, u = raw["state"], raw["action"]
    return ts, *physical_rows(state, u, ts, 1), u[ts]


def tm_windows(catalog, task, name, subset):
    require(subset in ("train", "val") and name in catalog["split"][subset], "TacMind partition")
    os.environ["HDF5_PLUGIN_PATH"] = str(TM / "deps/hdf5plugin/plugins")
    import h5py
    episode = int(name.split("/")[-1])
    key = int(task.split("/")[-1])
    path = TM / "hdf5" / task / "episodes" / f"recog{key}_seed{episode}.hdf5"
    with h5py.File(path, "r") as f:
        demo = f["data/demo_0"]
        spec = json.loads(f["data"].attrs["env_args"])
        require(int(demo.attrs["seed"]) == episode and int(spec["task_id"]) == key
                and spec["backend"] == "gsmini" and spec["control_dt"] == .05, "TacMind identity")
        q = demo["obs/joint_pos"][:].astype("f")
        u = demo["actions"][:].astype("f")
        joint = spec["joint_action"]
        u[:, :7] = u[:, :7] * np.asarray(joint["arm_scale"], "f") + np.asarray(joint["arm_offset"], "f")
    return physical_rows(q, u, np.arange(len(q) - 15), 0)


@dataclass
class Evidence:
    task: str
    ids: np.ndarray
    cond: np.ndarray
    target: np.ndarray
    video: np.ndarray
    touch: np.ndarray
    norm: dict
    binding: dict
    details: dict

    def validate(self):
        n = len(self.ids)
        width = 36 if self.task in TM_TASKS else 32
        for a, shape, dtype in ((self.video, (n, 64, 1024), "f2"), (self.touch, (n, 16, 512), "f2"),
                                (self.cond, (n, width), "f4"), (self.target, (n, 16, 8), "f4")):
            require(a.shape == shape and a.dtype == dtype and np.isfinite(a).all(), "input contract")
        self.details.update(ids=self.ids.tolist(), binding=self.binding, condition_dim=width,
                            input_hashes={k: array_sha(getattr(self, k))
                                          for k in ("video", "touch", "cond", "target")},
                            norm_hashes={k: array_sha(a) for k, a in self.norm.items()})
        return self


@lru_cache(None)
def video_snapshot():
    from tacloop.video_memory import JEPA_DIR
    snapshot, = (Path(JEPA_DIR) / "snapshots").iterdir()
    return {name: sha(snapshot / name) for name in ("config.json", "model.safetensors")}


def fr_data(task):
    index = read(FR / "index.json")
    complete = read(FR / "features/complete.json")
    verify(FR / "features/manifest.json", complete["manifest"])
    spec = read(FR / "features/manifest.json")
    verify(FR / "index.json", spec["index"])
    verify(X / "runs/tactile_ae_v3.pt", spec["ae"])
    require(video_snapshot()["model.safetensors"] == spec["jepa"], "FR3 vision encoder")
    verify(ROOT / "scripts/fr3_subtasks.py", spec["builder"])
    for rel, h in spec["scripts"].items():
        verify(ROOT / rel, h)
    require(index["video_offsets"] == [-30, -20, -10, 0] and index["split"]["val"][0] == "ep041",
            "FR3 val order or clip")
    train = [fr_windows(index, name, task, "train") for name in index["split"]["train"]]
    c, y = [np.concatenate([row[j] for row in train if row is not None]) for j in (1, 2)]
    require(len(c) == index["totals"]["train"][task]["windows"], "FR3 train count")
    times, cond, target, anchor = fr_windows(index, "ep041", task, "val")
    ids = np.column_stack((np.full(len(times), 41), times))
    path = FR / "features/ep041.npz"
    verify(path, complete["files"]["ep041"])
    # Fixed boundary rows, two interior rows and the final valid row in this episode.
    ix = np.array([0, 1, 2, 3, 4, len(times) // 3, len(times) // 2, len(times) - 1])
    with np.load(path, allow_pickle=False) as a:
        rows = np.flatnonzero(a["ids"][:, 0] == FR_TASKS.index(task))
        np.testing.assert_array_equal(a["ids"][rows, 1], times)
        for k, v in (("condition", cond), ("target", target), ("anchor", anchor)):
            np.testing.assert_array_equal(a[k][rows], v)
        video, touch = (a[k][rows[ix]] for k in ("video", "touch"))
    ref = FR / "models/dit02" / task / "validation.npz"
    with np.load(ref, allow_pickle=False) as a:
        for k, v in (("ids", ids), ("target", target), ("anchor", anchor)):
            np.testing.assert_array_equal(a[k][:len(times)], v)
        np.testing.assert_array_equal(a["hold_state"][:len(times), 0], cond[:, :8])
    binding = dict(feature_sha256=sha(FR / "features/complete.json"), index_sha256=spec["index"],
                   validation_sha256=sha(ref), split_sha256=digest(index["split"]),
                   train=index["totals"]["train"][task], val=index["totals"]["val"][task])
    details = dict(cache=str(path), cache_sha256=complete["files"]["ep041"],
                   raw_windows=len(cond), train_norm_windows=len(c), archive_rows=ix.tolist())
    return Evidence(task, ids[ix], cond[ix], target[ix], video, touch,
                    training_norm(c, y), binding, details).validate()


def sensor_input(task, ix, spec, cond, target):
    """Read native frames of one release validation demo in memory. No new cache."""
    import cv2
    import tacmind_features as features

    cv2.setNumThreads(1)
    ep = FIRST[task]
    name = f"{task}/{ep}"
    collection = read(TM / "hdf5" / task / "collection.json")
    record, = [r for r in collection["episodes"] if r["seed"] == ep]
    path = TM / "hdf5" / task / "episodes" / f"recog{int(task[-2:])}_seed{ep}.hdf5"
    verify(path, record["sha256"])
    require(spec["names"][spec["ntrain"]] == name and record["frames"] == len(cond) + 15,
            "sensor input is not the first validation demo")
    # A single-file dataset prevents the constructor scanning any other HDF5 file.
    ds = features.TacMindDataset(path, cam_size=None, split="val",
                                 splits={"train": [], "val": [name], "test": []})
    rgb, state, commands = features.read_sensors(ds, features.CAMERAS, name)
    pads = features.read_sensors(ds, features.TACTILE, name)
    c, y = features.windows(state, commands)
    np.testing.assert_array_equal(c, cond)
    np.testing.assert_array_equal(y, target)
    vm, ae = features.encoders(X / "runs/tactile_ae_v3.pt", torch.device("cpu"))
    with np.load(TM / "cache_v1" / task / "sensor.npz", allow_pickle=False) as sensor:
        features.calibrate(ae, sensor["rest"], sensor["scale"])
    tactile = features.tactile_tokens(ae, torch.from_numpy(pads), features.history(ix))
    clips = torch.from_numpy(rgb).permute(0, 1, 4, 2, 3)[features.frames(ix, "full")]
    # Keep CPU float32 in the frozen encoder. Stored reference clips used CUDA bf16.
    # Convert its pooled output to fp16 at exactly the original cache boundary.
    with torch.no_grad():
        video = torch.cat([vm.encode_pooled(chunk.transpose(1, 2).contiguous().float() / 255).half()
                           for chunk in clips.split(2)])
    return video.numpy(), tactile.numpy(), path, record["sha256"]


def tm_data(task, supplied=None, *, raw=False):
    require(task in TM_TASKS, "task")
    meta = TM / "hdf5" / task / "verified.json"
    cache = TM / "cache_v1" / task
    catalog, spec = read(meta), read(cache / "complete.json")
    verify(meta, spec["catalog"])
    split = catalog["split"]
    verify(meta.parent / "collection.json", catalog["catalog_sha256"])
    verify(ROOT / "scripts/tacmind_features.py", spec["source"])
    for rel, h in spec["encoding"].items():
        verify(ROOT / rel, h)
    require(video_snapshot() == spec["jepa"] and digest(split) == spec["split_sha256"],
            "TacMind snapshot or split")
    require(spec["task"] == task and spec["ntrain"] == len(split["train"]) == 80
            and len(split["val"]) == 10 and spec["names"] == split["train"] + split["val"]
            and spec["action_offset"] == 0 and spec["offsets"] == [-6, -4, -2, 0]
            and spec["split_sha256"] == catalog["split_sha256"] and spec["history"] == 32
            and spec["horizon"] == 16 and spec["views"][0] == "full", "TacMind cache contract")
    verify(cache / "sensor.npz", spec["files"]["sensor.npz"])
    verify(X / "runs/tactile_ae_v3.pt", spec["ae"])
    ep = FIRST[task]
    require(split["val"][0] == f"{task}/{ep}", "first validation episode")
    path = cache / f"{ep}.npz"
    if supplied is not None:
        require(task == "recog/03" and supplied.name == path.name
                and supplied.resolve().is_relative_to(BATCH / "shared"), "shared Recog03 only")
        path = supplied
    require(not raw or (task == "recog/03" and supplied is None), "Recog03 raw inputs only")
    if not raw:
        verify(path, spec["files"][path.name])
    train = [tm_windows(catalog, task, name, "train") for name in split["train"]]
    c, y = (np.concatenate(a) for a in zip(*train))
    cond, target = tm_windows(catalog, task, split["val"][0], "val")
    ix = np.array([0, 1, 2, 3, 31, 52, 63, len(cond) - 1])
    if raw:
        video, touch, path, file_sha = sensor_input(task, ix, spec, cond, target)
    else:
        file_sha = spec["files"][path.name]
        with np.load(path, allow_pickle=False) as a:
            np.testing.assert_array_equal(cond, a["cond"])
            np.testing.assert_array_equal(target, a["y"])
            video, touch = a["full"][ix], a["touch"][ix]
    ids = np.column_stack((np.full(len(ix), ep), ix))
    binding = dict(cache_sha256=sha(cache / "complete.json"), split_sha256=spec["split_sha256"],
                   train=len(c))
    details = dict(cache=str(path), cache_sha256=file_sha,
                   feature_source="raw HDF5, CPU float32 frozen encoder" if raw else "original cache_v1",
                   raw_windows=len(cond), train_norm_windows=len(c), archive_rows=ix.tolist())
    return Evidence(task, ids, cond[ix], target[ix], video, touch,
                    training_norm(c, y), binding, details).validate()


def crossed_data(seed):
    # M02's stored unaltered inputs, shared with the later content study.
    # This function never calls the benchmark's intervention runner.
    spec = read(DUAL / "complete.json")
    for key in ("common.npz", "original.json", f"touch_s{seed}.npz"):
        verify(DUAL / key, spec["files"][key])
    source = read(DUAL / "original.json")
    verify(OV / "crossed/weight_v1/models/factorial/cache/complete.json", spec["original"])
    n = source["ntrain"]
    require(n == 3168 and source["pilot"] is False and spec["geometries"][0] == "g100",
            "dual layout data version")
    with np.load(DUAL / "common.npz", allow_pickle=False) as a:
        norm = training_norm(a["condition"][:n], a["target"][:n])
        video = a["extra_video"][:2].repeat(2, axis=0)
        c, y = a["extra_c"][:4], a["extra_y"][:4]
    with np.load(DUAL / f"touch_s{seed}.npz", allow_pickle=False) as a:
        stored_tokens = array_sha(a["touch"])
        z = a["extra_z"][:4]
    for i in range(4):
        rel = f"g100/l{i // 2}_m{i % 2}.npz"
        path = M02 / "expert" / rel
        verify(path, spec["extra"][rel])
        with np.load(path, allow_pickle=False) as a:
            require(int(a["layout"]) == i // 2 and int(a["mass"]) == i % 2, "scene key")
            np.testing.assert_array_equal(a["video_ticks"], [228, 232, 236, 240])
            q, u = a["state"].astype("f"), a["target"].astype("f")
            q[:, 7] /= .04
            u[:, 7] /= .04
            cond, target = physical_rows(q, u, np.array([31]), 1)
            np.testing.assert_allclose(c[i], cond[0], rtol=0, atol=1e-5)
            np.testing.assert_array_equal(y[i], target[0])
    np.testing.assert_array_equal(c[:2], c[2:])
    np.testing.assert_array_equal(z[:2], z[2:])
    ids = np.array([[100, i // 2, i % 2] for i in range(4)])
    binding = dict(split_sha256=source["split_sha256"], ntrain=n,
                   data_sha256=source["data_sha256"], eval_group_names=source["split"]["val"])
    details = dict(cache=str(DUAL), cache_sha256=sha(DUAL / "complete.json"),
                   tokens=stored_tokens, origin=spec["original"], raw_windows=4,
                   train_norm_windows=n, archive_rows=[0, 1, 2, 3])
    return Evidence("crossed", ids, c, y, video, z, norm, binding, details).validate()


def get_evidence(task, seed, supplied=None, *, raw_recog03=False):
    if task in FR_TASKS:
        return fr_data(task)
    if task in TM_TASKS:
        return tm_data(task, supplied if task == "recog/03" else None,
                       raw=raw_recog03 and task == "recog/03")
    require(task == "crossed", "unknown task")
    return crossed_data(seed)


def checkpoint(e, arm, seed):
    """Verify archive identity before loading. Access only normal prediction keys."""
    task, kind = e.task, family(e.task)
    base = folder(task, arm, seed)
    cfg = expected_config(task, arm, seed)
    completed = read(base / "completed.json")
    for name in ("manifest.json", "policy.pt", "val.npz"):
        verify(base / name, completed["sha256"][name])
    if kind != "crossed":
        verify(base / "progress.jsonl", completed["sha256"]["progress.jsonl"])
    progress = [json.loads(x) for x in (base / "progress.jsonl").read_text().splitlines()]
    require(progress[-1]["step"] == cfg["steps"] and np.isfinite(progress[-1]["loss"]),
            "incomplete training record")
    plan = read(base / "manifest.json")
    require(plan["config"] == cfg and plan["config_sha256"] == digest(cfg) and plan["seed"] == seed
            and plan["git"] == REV[kind] and all(plan[k] == v for k, v in e.binding.items()),
            "task, seed, mode, configuration, source revision or cache mismatch")
    tag = kind if kind != "crossed" else arm if arm in ("vision", "hybrid") else "transfer"
    source_check(tag, json.dumps(plan["source_sha256"], sort_keys=True))
    ck = torch.load(base / "policy.pt", map_location="cpu", weights_only=True)
    if kind == "tm":
        require(ck["plan"] == plan, "embedded training plan mismatch")
        norm = ck["normalization"]
    else:
        require(ck["config"] == cfg and ck["code"] == plan["source_sha256"], "embedded policy identity")
        norm = ck["norm"]
        if kind == "fr3":
            require(ck["features"] == plan["feature_sha256"] and ck["index"] == plan["index_sha256"],
                    "FR3 embedded cache identity")
        else:
            require(ck["feature_sha256"] == plan["feature_sha256"]
                    and ck["split_sha256"] == plan["split_sha256"], "dual layout cache identity")
            if arm == "vision":
                require(plan["feature_sha256"] == e.details["origin"], "vision cache")
            else:
                require(plan["features"]["tokens"] == e.details["tokens"]
                        and plan["features"]["origin"] == e.details["origin"]
                        and digest(plan["features"]) == plan["feature_sha256"], "AE transfer")
    require(set(norm) == set(e.norm), "missing normalization tensors")
    for key, value in norm.items():
        require(value.dtype == torch.float32, key)
        np.testing.assert_array_equal(value.numpy(), e.norm[key])
    require((norm["cs"] >= 1e-5).all() and (norm["ys"] >= 1e-5).all(), "normalization denominator")
    rows = e.details["archive_rows"]
    archived = None
    if kind == "crossed":
        m = read(M02 / "offline01/complete.json")
        name = f"{arm}_s{seed}"
        require(m["models"][name] == completed["sha256"]["policy.pt"], "M02 vs SIM-14 weights")
        prediction = M02 / f"offline01/{name}.npz"
        verify(prediction, m["arrays"][name])
        with np.load(prediction, allow_pickle=False) as a:
            np.testing.assert_array_equal(a["target"][rows], e.target)
    else:
        prediction = base / "val.npz"
        with np.load(prediction, allow_pickle=False) as a:
            np.testing.assert_array_equal(a["ids"][rows], e.ids)
            if kind == "tm":
                np.testing.assert_array_equal(a["target"][rows], e.target)
            all_native = a["native"]
            require(all_native.shape == (4, len(a["ids"]), 16, 8), "normal archive shape")
            archived = all_native[:, rows]
    record = dict(task=task, arm=arm, seed=seed, path=str(base), revision=plan["git"],
                  source_bundle=digest(plan["source_sha256"]), config_sha256=digest(cfg),
                  params=plan["params"], device_record=plan["device"], last_step=progress[-1]["step"],
                  order_sha256=completed.get("order_sha256"), archive=str(prediction),
                  asset_sha256={k: completed["sha256"][k] for k in ("policy.pt", "manifest.json", "val.npz")})
    return ck["state_dict"], norm, archived, record
