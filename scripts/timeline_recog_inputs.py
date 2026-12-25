"""Read only protocol-listed TacMind Recog 07 recordings. No policy or simulator imports."""
from __future__ import annotations

import csv
from contextlib import contextmanager
import fcntl
import hashlib
from io import BytesIO
import json
import os
from pathlib import Path
import re
import sys
import tempfile
import zipfile

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tacloop.splits import split_names

BASE = "d762fa1402af68149d91988470d711337334e54f"
TASK = "recog/07"
BENCH = Path("runs/bench_dev_20261221")
CAT = BENCH / "hdf5" / TASK
NOMINAL = BENCH / "l20/devrecog07fma" / TASK
TABLE = Path("docs/results/uni_20261225_083247/c/per_episode.csv")
CAMERAS = ("agentview", "wristview")
PADS = ("gsmini_left", "gsmini_right")
CAPS = ("cap_smooth", "cap_horizontal", "cap_crosshatch")
MODES = ("vision", "parallel", "query", "hybrid")
SEEDS = tuple(range(9000, 9005))
METHOD_SHA = "97c438cbe3dc389fb0d973688b0a9230cb3460f717e8e1ca537da5000da62cb8"
PROTOCOL_SHA = "d579076fa0ad0419738cd821d3c147e197ea6638b6ab51bd9f0c436301a79008"


def check(ok, msg):
    if not ok:
        raise ValueError(str(msg))


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(2**20), b""):
            h.update(b)
    return h.hexdigest()


def read(path):
    return Path(path).read_bytes()


def json_at(path):
    return json.loads(read(path))


def check_hash(p, expected):
    actual = sha(p)
    check(actual == expected, f"SHA-256 mismatch {p} {actual}")
    return actual


@contextmanager
def atomic(path, mode="w"):
    """Link a completed local file once. Refuse even concurrent duplicate publishers."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode, dir=path.parent, delete=False,
                                     prefix="."+path.name+".") as stream:
        try:
            yield stream
            stream.flush()
            os.fsync(stream.fileno())
            os.link(stream.name, path)
        finally:
            os.unlink(stream.name)


def write_json(path, data):
    with atomic(path) as f:
        json.dump(data, f, indent=2, ensure_ascii=False, allow_nan=False,
                  default=lambda x: x.tolist())
        f.write("\n")


def write_csv(path, rows):
    with atomic(path) as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for row in rows for k in row)),
                                lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path):
    with Path(path).open() as f:
        return list(csv.DictReader(f))


def write_npz(path, **arrays):
    with atomic(path, "wb") as f:
        np.savez(f, **arrays)


def require_cpu():
    for k in ("CUDA_VISIBLE_DEVICES", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        check(os.environ.get(k) == ("" if k == "CUDA_VISIBLE_DEVICES" else "1"), k)
    cv2.setNumThreads(1)


@contextmanager
def episode_lock(run):
    with (run / "integration/recog_read.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def protocol(root, run):
    check_hash(run/"protocol.json", PROTOCOL_SHA)
    p = json_at(run/"protocol.json")
    check(p["base_git"] == BASE and p["modes"] == list(MODES) and
          p["scene_groups"] == list(SEEDS) and p["nominal_episodes"] == 20, "protocol")
    check_hash(run/"configs.json", p["configs_sha256"])
    check_hash(run/"recog/instructions.md", p["prompt_sha256"])
    check_hash(run/"recog/method.json", METHOD_SHA)
    for path in (CAT/"collection.json", CAT/"verified.json", TABLE):
        check_hash(root/path, p["sources"][str(path)])
    return p


def plan(root, run):
    p = protocol(root, run)
    manifest = json_at(root/CAT/"verified.json")
    collection = json_at(root/CAT/"collection.json")
    rows = {f'{TASK}/{r["seed"]}': r for r in collection["episodes"]}
    split = dict(zip(("train", "val", "test"), map(sorted, split_names(rows, seed=0))))
    digest = hashlib.sha256(json.dumps(split, sort_keys=True).encode()).hexdigest()
    check(manifest["task"] == TASK and manifest["action_offset"] == 0
          and manifest["spec"]["fps"] == 20 and manifest["split"] == split
          and manifest["split_sha256"] == digest == p["split_sha256"]
          and manifest["catalog_sha256"] == sha(root/CAT/"collection.json")
          and len(rows) == len(collection["episodes"]) == 100, "catalog/split")
    jobs = []
    for part in ("train", "val"):
        check(p["allowed_recog"][part] == split[part], "allow list")
        for name in split[part]:
            r = rows[name]
            check(r["file"] == f'episodes/recog7_seed{r["seed"]}.hdf5', "unexpected file")
            jobs.append(dict(split=part, episode=name, scene=r["seed"], policy="expert",
                             n_frames=r["frames"], source=str(CAT/r["file"]), sha256=r["sha256"]))
    history = {(r["policy"], int(r["scene"])): r for r in read_csv(root/TABLE)
               if r["task"] == TASK and r["group"] == "nominal" and r["policy"] in MODES}
    check(set(history) == {(m, s) for m in MODES for s in SEEDS}, "nominal rows")
    for mode in MODES:
        folder = NOMINAL/mode
        file = folder/"results.json"
        check_hash(root/file, p["sources"][str(file)])
        z = json_at(root/file)
        check(z["seeds"] == list(SEEDS) and z["replan_every_steps"] == 4
              and z["control_hz"] == 20 and len(z["episodes"]) == 5, mode)
        latencies = json_at(root/folder/"worker_ms.json")
        cursor = 0
        for i, seed in enumerate(SEEDS):
            e, row = z["episodes"][i], history[(mode, seed)]
            check(row["source"] == str(file) and row["source_sha256"] == p["sources"][str(file)]
                  and int(row["steps"]) == e["steps"] and not e["perturbation"]["enabled"]
                  and e["seed"] == seed, (mode, seed))
            nreq = (e["steps"]+3)//4
            jobs.append(dict(split="dev", episode=f"{TASK}/{mode}/{seed}", scene=seed,
                             policy=mode, n_frames=e["steps"],
                             source=str(folder/f"scene_{seed}"/"trajectory.npz"),
                             worker_ms=latencies[cursor:cursor+nreq], worker_start=cursor,
                             worker_sha256=sha(root/folder/"worker_ms.json")))
            cursor += nreq
        check(len(latencies) == cursor and np.all(np.asarray(latencies) > 0), "request count")
    check(len(jobs) == len({r["episode"] for r in jobs}) == 110, "duplicate job")
    return jobs


def load_expert(root, run, job):
    """Read only a verified single path. Never recursively initialize the full dataset."""
    import h5py

    part, name = job["split"], job["episode"]
    p = protocol(root, run)
    check(part in ("train", "val") and name in p["allowed_recog"][part], "sealed or invalid")
    seed = int(name.split("/")[-1])
    path = root/CAT/f"episodes/recog7_seed{seed}.hdf5"
    check(seed == job["scene"] and path == root/job["source"]
          and path.resolve() == path and not path.is_symlink(), "unexpected source")
    with episode_lock(run):
        buf = read(path)
    check(hashlib.sha256(buf).hexdigest() == job["sha256"], f"source mismatch {name}")
    n = job["n_frames"]
    with h5py.File(BytesIO(buf), "r") as h:
        meta = json.loads(h["data"].attrs["env_args"])
        demo = h["data/demo_0"]
        obs = demo["obs"]
        joint, c = meta["joint_action"], meta["gsmini_contact"]
        spec = json_at(root/CAT/"verified.json")["spec"]
        check(meta["suite"] == "tac_recog" and meta["task_id"] == 7 and
              meta["backend"] == "gsmini" and meta["control_dt"] == .05
              and meta["physics_dt"] == c["physics_dt"] == .01
              and demo.attrs["num_samples"] == n and demo.attrs["seed"] == seed
              and [s.split("/")[-1] for s in c["filter_paths"]] == list(CAPS)
              and c["side_order"] == ["left", "right"] and c["history_length"] == 5
              and c["history_order"] == "oldest to newest" and joint["observations"] == "pre-action"
              and all(joint[k] == spec[k] for k in
                      ("arm_joint_names", "state_names", "arm_scale", "arm_offset")), name)
        a = demo["actions"][:]
        a[:, :7] = a[:, :7]*np.float32(joint["arm_scale"])+np.float32(joint["arm_offset"])
        q = obs["joint_pos"][:]
        check(q.shape == (n, 9) and a.shape == (n, 8), name)
        clock = obs["gsmini_contact_time"][:]
        np.testing.assert_allclose(clock, clock[0, -1]+np.arange(-4, 5*n-4).reshape(n, 5)/100,
                                   rtol=0, atol=1e-7)
        data = dict(q=q, raw=a, sent=a, clock=clock, **{
            k: demo["search"][k][:] for k in ("phase", "slot", "post_contact_match")})
        for k in ("gel", "case"):
            data[k] = obs[f"gsmini_{k}_target_normal_force_w_history"][:]
            check(data[k].shape == (n, 5, 2, 3, 3), name)
            np.testing.assert_array_equal(data[k][:, -1], obs[f"gsmini_{k}_target_normal_force_w"][:])
        check(all(np.isfinite(v).all() for v in data.values()), "nonfinite data")
        replay = json.loads(demo.attrs["open_loop_replay"]) if "open_loop_replay" in demo.attrs else {}
        info = dict(job, origin_s=float(clock[0, -1]), has_rgb=1, has_touch=1, has_force=1,
                    clock_kind="gsmini_contact_time_pre_action", cameras=meta["cameras"],
                    fields=sorted(obs.keys()), search_fields=sorted(demo["search"].keys()),
                    base=meta["task_definition"]["robot_base_pos"]+meta["task_definition"]["robot_base_ori"],
                    replay_success_step=replay.get("first_success_step"),
                    teacher=meta["expert_target_source"], stream_format="lossless-h264")
        streams = {}
        for k in CAMERAS+PADS:
            g = obs[k]
            index = g["index"][:]
            shape = (448, 448, 3) if k in CAMERAS else (240, 320, 3)
            check(tuple(g.attrs["frame_shape"]) == shape and g.attrs["num_frames"] == n
                  and g.attrs["format"] == "tacmind.rgb.lossless-h264" and g.attrs["lossless"]
                  and np.array_equal(index[:, 0], np.cumsum(index[:, 1])-index[:, 1])
                  and np.array_equal(index[:, 2], np.cumsum(index[:, 3])-index[:, 3])
                  and index[:, 1].sum() == n and index[:, 3].sum() == len(g["encoded"]), k)
            streams[k] = (index, g["encoded"][:].tobytes())
    return info, data, streams


def load_dev(root, run, job):
    mode, seed, n = job["policy"], job["scene"], job["n_frames"]
    path = root/NOMINAL/mode/f"scene_{seed}"
    check(job["split"] == "dev" and mode in MODES and seed in SEEDS
          and path.resolve() == path and path/"trajectory.npz" == root/job["source"], "scope")
    with episode_lock(run):
        tr = json_at(path/"trace.json")
        files = tr["files"]
        check(tr["task"] == TASK and tr["mode"] == mode and tr["scene_seed"] == seed
              and tr["decimation"] == 5 and tr["dt"] == .05 and tr["physics_dt"] == .01
              and tr["object_names"] == list(CAPS)
              and [s.split("/")[-1] for s in tr["filters"]] == list(CAPS)
              and tr["steps"] == n and tr["scene_keys"][1] == "object", path)
        for file in ("trajectory.npz", "goals.json", "reset.json"):
            check_hash(path/file, files[file])
        has_zip = (path/"rgb.zip").is_file()
        check(has_zip == ("rgb.zip" in files), "image archive mismatch")
        archive = None
        if has_zip:
            archive = read(path/"rgb.zip")
            check(hashlib.sha256(archive).hexdigest() == files["rgb.zip"], "zip SHA")
        goals = json_at(path/"goals.json")
        with np.load(path/"trajectory.npz", allow_pickle=False) as f:
            z = {k: f[k] for k in f.files}
    check(z["predicted_chunks"].shape == ((n+3)//4, 16, 8)
          and len(goals) == n and len(job["worker_ms"]) == (n+3)//4, "request count")
    np.testing.assert_array_equal(z["predicted_chunks"][:, :4].reshape(-1, 8)[:n], z["raw_targets"])
    np.testing.assert_array_equal(z["sim_step"], np.arange(n+1)+tr["first_counter"])
    np.testing.assert_allclose(z["time"], np.arange(n+1)/20, rtol=0, atol=1e-10)
    np.testing.assert_array_equal(z["success"], [g["success"] for g in goals])
    np.testing.assert_allclose(z["arm_processed"], z["applied_targets"][:, :7], rtol=0, atol=3e-6)
    np.testing.assert_allclose(z["finger_processed"].sum(1),
                               (z["applied_targets"][:, 7]+1)*.04, rtol=0, atol=1e-6)
    for k in ("gel_force_w", "case_force_w"):
        check(z[k].shape == (n+1, 5, 2, 3, 3), k)
    data = dict(q=z["joints"], raw=z["raw_targets"],
                sent=np.column_stack([z["arm_processed"], z["applied_targets"][:, 7]]),
                clock=z["time"][:, None]+np.arange(-4, 1)/100, base=z["robot_base"],
                gel=z["gel_force_w"], case=z["case_force_w"], ee=z["ee"], objects=z["objects"],
                destination=z["destination"], sim_step=z["sim_step"],
                placed=np.array(["target_released" in g for g in goals]),
                released=np.array([g.get("target_released", False) for g in goals]),
                stable=z["success"])
    check(all(np.isfinite(v).all() for v in data.values()), "nonfinite data")
    info = dict(job, origin_s=0., clock_kind="sim_step_relative_reconstructed_100Hz",
                counter0=int(z["sim_step"][0]), has_rgb=int(has_zip), has_touch=int(has_zip),
                has_force=1, sha256=files["trajectory.npz"], cameras=tr["contract"]["cameras"],
                zip_sha256=files.get("rgb.zip"), trace_sha256=sha(path/"trace.json"),
                directory=sorted(p.name for p in path.iterdir()), stream_format="jpeg98+png" if has_zip else "missing")
    return info, data, archive


def decode_h264(stream, select):
    import av
    index, payload = stream
    for start, count, offset, size in index.tolist():
        if not select[start:start+count].any():
            continue
        with av.open(BytesIO(payload[offset:offset+size]), "r", format="h264") as container:
            container.streams.video[0].thread_count = 1
            found = 0
            for frame in container.decode(video=0):
                check(found < count, "excess frames")
                t = start+found
                if select[t]:
                    yield t, frame.to_ndarray(format="rgb24", threads=1)
                found += 1
            check(found == count, "truncated block")


def decode_zip(archive, key, select):
    ext = "jpg" if key in CAMERAS else "png"
    with zipfile.ZipFile(BytesIO(archive)) as z:
        files = [p for p in z.namelist() if p.startswith(key+"/")]
        check(sorted(files) == [f"{key}/{i:05d}.{ext}" for i in range(len(select)+1)],
              "missing or duplicate archived sensor frame")
        for t in np.flatnonzero(select):
            b = z.read(f"{key}/{t:05d}.{ext}")
            im = cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR)
            check(im is not None, "corrupt sensor image")
            yield int(t), cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
