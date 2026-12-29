"""Read archived VT requests and optional raw sensor streams using one CPU reader."""

import hashlib
import json
from pathlib import Path
import subprocess
import tarfile
from zipfile import ZipFile

import numpy as np

from .common import NA, T, U, digest, dp_noise, expect, require, sha
from .native import array_sha

SENSORS = {"agentview": 448*448*3, "wristview": 448*448*3,
           "gsmini_left": 240*320*3, "gsmini_right": 240*320*3}
PNG = ("head", "wrist", "left_tactile", "right_tactile")
ENCODERS = {f"observation.images.{k}" for k in ("front", "wrist", "left", "right")}


def checked(path, expected):
    require(path.is_file() and not path.is_symlink() and digest(path) == sha(expected),
            f"missing or changed {path.name}")
    return expected


def load(path, expected=None):
    if expected is not None:
        checked(path, expected)
    return json.loads(path.read_text(encoding="utf-8"))


def noise_record(rng):
    if not rng:
        return dict(noise_seed0=NA, noise_requests=0, noise_sha256=NA)
    return dict(noise_seed0=int(rng[0]), noise_requests=len(rng),
                noise_sha256=array_sha(np.asarray(rng, dtype="<u4")))


def uni_requests(k, path, evidence, z, checkpoint, fresh):
    _, method, _, scene = k
    dp = method == "diffusion"
    n = len(z["target"])
    book = load(path/"requests.json", evidence["requests.json"])
    require(set(book) == {f"{t:04d}.npz" for t in range(0, n, 8)}, "missing U1 request")
    clock, noise = [], []
    for t in range(0, n, 8):
        name = f"{t:04d}.npz"
        packet = path/"requests"/name
        checked(packet, book[name])
        if fresh:
            require(evidence["requests/"+name] == book[name], "U1 request manifest")
        indices = [max(0, t-1), t] if dp else [t]
        with np.load(packet, allow_pickle=False) as p:
            block, state, images, features = p["block"], p["raw"], p["images"], p["features_var"]
            block[:, 7] *= .04
            rng = int(p["rng"])
            require(p["key"].tolist() == [int(dp), scene, t] and p["weight"].tobytes().hex() == checkpoint
                    and rng == dp_noise(U, scene, t) and np.array_equal(block, z["predicted"][t//8])
                    and np.array_equal(state, z["q"][indices, :8]) and array_sha(state) == p["raw_sha"].tobytes().hex()
                    and images.shape == (len(indices), 4, 256, 256, 3) and images.dtype == np.uint8
                    and array_sha(images) == p["images_sha"].tobytes().hex()
                    and features.shape == (len(indices), 4) and np.isfinite(features).all()
                    and np.all(features >= 0), f"invalid U1 request at {t}")
            if dp:
                require(t != 0 or np.array_equal(images[0], images[1]), "U1 missing first-frame repeat")
                noise.append(rng)
        clock.append(dict(t=t, executed=min(8, n-t), rgb_indices=indices, touch_indices=indices,
                          rng=rng, request_sha256=book[name]))
    if fresh:
        require(clock == load(path/"request_clock.json", evidence["request_clock.json"]), "U1 request clock")
    return dict(requests_checked=len(clock), **noise_record(noise))


def uni_images(path, evidence, n):
    checked(path/"rgb.zip", evidence["rgb.zip"])
    with ZipFile(path/"rgb.zip") as z:
        names = z.namelist()
    require(len(names) == len(PNG)*(n+1) and set(names) ==
            {f"{t:04d}/{k}.png" for t in range(n+1) for k in PNG}, "U1 sensor inventory")
    return "zip_sha256"


def dp_request(r, t, scene, joints):
    rng = dp_noise(T, scene, t)
    ix = [max(0, t-1), t]
    expect(r, rgb_indices=ix, touch_indices=ix, rng=rng)
    expect(r["worker"], noise_seed=rng)
    hashes, worker = r["input_sha256"], r["worker"]
    require(set(hashes) == {"state", *SENSORS} and hashes["state"] == array_sha(joints[ix])
            and set(worker["input_sha256"]) == {"observation.state", *ENCODERS}
            and set(worker["feature_var"]) == ENCODERS, "Recog observation contract")
    for value in [*hashes.values(), *worker["input_sha256"].values()]:
        sha(value)
    for values in worker["feature_var"].values():
        a = np.asarray(values)
        require(a.shape == (2,) and np.isfinite(a).all() and (a >= 0).all(), "Recog image features")
    return rng


def recog_requests(k, path, evidence, z, checkpoint, ids):
    _, method, seed, scene = k
    n, noise = len(z["raw_targets"]), []
    rows = load(path/"requests.json", evidence["requests.json"])
    checked(path/"plans.npz", evidence["plans.npz"])
    ticks = list(range(0, n, 4))
    with np.load(path/"plans.npz", allow_pickle=False) as plan:
        require(len(rows) == len(ticks) and np.array_equal(plan["t"], ticks)
                and np.array_equal(plan["target"], z["predicted_chunks"]), "Recog replan clock")
        for i, (t, r) in enumerate(zip(ticks, rows)):
            expect(r, t=t, time_s=t*.05, seed=seed, scene=scene, scene_seed=scene, train_seed=seed,
                   mode="act_tactile" if method == "act" else method, checkpoint_sha256=checkpoint,
                   executed=min(4, n-t), uses_touch=method != "V",
                   prediction_sha256=array_sha(z["predicted_chunks"][i]))
            if method == "diffusion":
                expect(r, **ids)
                noise.append(dp_request(r, t, scene, z["joints"]))
            elif method == "act":
                expect(r, rgb_indices=[t], touch_indices=[t])
            else:
                for name in ("rgb_indices", "touch_indices"):
                    require(all(0 <= j <= t for j in r[name]), "future frame")
        if noise:
            require(plan["rng"].tolist() == noise, "Recog saved plan noise")
    return dict(requests_checked=len(ticks), **noise_record(noise)), rows


def sensor_stream(src, name, expected, frames, requests, frame_bytes):
    """Hash one channel, its boundaries and the two-frame request inputs in a single pass."""
    h = hashlib.sha256()
    previous = None
    for t, frame in enumerate(frames):
        data = src.read(frame_bytes)
        require(len(data) == frame_bytes and hashlib.sha256(data).hexdigest() == frame["sha256"][name],
                f"Recog boundary {name} at {t}")
        h.update(data)
        if t < len(frames)-1 and t % 4 == 0:
            pair = hashlib.sha256(data if previous is None else previous)
            pair.update(data)
            require(pair.hexdigest() == requests[t//4]["input_sha256"][name],
                    f"Recog two-frame input {name} at {t}")
        previous = data
    require(not src.read(1) and h.hexdigest() == sha(expected), f"Recog raw stream {name}")


def packed(path, sizes, inspect):
    """Read the four members of the master's tar.zst without extracting files to disk."""
    require(not path.is_symlink() and path.is_file(), "missing Recog sensor archive")
    seen = set()
    with path.open("rb") as src, subprocess.Popen(
            ["zstd", "-qdc", "-T1", "--long=26"], stdin=src, stdout=subprocess.PIPE, cwd=Path.cwd()) as proc:
        with proc.stdout as stream:
            with tarfile.open(fileobj=stream, mode="r|", bufsize=1024*1024) as archive:
                for member in archive:
                    name = member.name
                    require(name in sizes and name not in seen and member.isreg()
                            and member.size == sizes[name], "invalid Recog pack inventory")
                    seen.add(name)
                    with archive.extractfile(member) as payload:
                        inspect(name, payload)
            while chunk := stream.read(1024*1024):
                require(not chunk.strip(b"\0"), "extra data following Recog tar")
        require(proc.wait() == 0 and seen == sizes.keys(), "invalid zstd stream or missing sensors")


def recog_images(path, archive, evidence, z, requests, scene, deep):
    frames = load(path/"frames.json", evidence["frames.json"])
    n = len(z["raw_targets"])
    require(len(frames) == n+1, "wrong Recog boundary count")
    for t, r in enumerate(frames):
        expect(r, t=t, time_s=t*.05, sim_step=int(z["sim_step"][t]), scene_seed=scene,
               request_t=t//4*4 if t < n else None)
        require(r["sha256"].keys() == SENSORS.keys(), "Recog sensor names")
        for value in r["sha256"].values():
            sha(value)
    members = {f"raw/{name}.rgb": size*(n+1) for name, size in SENSORS.items()}
    require(members.keys() == {f for f in evidence if f.startswith("raw/")}, "Recog raw inventory")
    for f in members:
        sha(evidence[f])

    def inspect(member, src):
        name = Path(member).stem
        sensor_stream(src, name, evidence[member], frames, requests, SENSORS[name])

    if (path/"raw").is_dir():
        for member, size in members.items():
            require((path/member).stat().st_size == size, "Recog raw length")
            if deep:
                with (path/member).open("rb") as src:
                    inspect(member, src)
        return "raw_streams" if deep else "raw_index_only"
    require(archive.is_file() and archive.stat().st_size > 0, "missing Recog raw or packed sensors")
    if deep:
        packed(archive, members, inspect)
    return "packed_streams" if deep else "packed_index_only"
