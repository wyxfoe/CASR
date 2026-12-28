"""Shared write-once sharded feature cache for Adaptive FR3 and UniVTAC."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
from pathlib import Path

import numpy as np

from adaptive_fr3_cache_source import AE_SHA, array_sha, publish, save_json
from fr3_subtasks import ROOT, sha
from fr3_vt_data import require

UNI = "univtac_grasp_classify"
JEPA = {"config.json": "b551a0a7da28acf386db6bf66d43f4ac841ed4f4d63b3c93cd527f9a24b8a7f1",
        "model.safetensors": "b0dec8132070562db7bd5ee0ba650d51f76f9b31157c5e87e4c593f98e81155c"}
SHAPE = dict(current=(64, 1024), past=(64, 1024), touch=(16, 512), instant=(2, 64),
             length=(), state=(8,), target=(16, 8), ids=(2,))
DTYPE = {k: np.dtype({"state": "f", "target": "f", "length": "i8", "ids": "i8"}.get(k, "f2"))
         for k in SHAPE}
NUMERIC = ("ids", "state", "target")
REPLAY = (0, 8, 16)


def read(path):
    return json.loads(path.read_text())


def digest(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, allow_nan=False).encode()).hexdigest()


def code(task):
    names = ["scripts/adaptive_fr3_cache_core.py", "scripts/adaptive_fr3_cache_source.py",
             "scripts/fr3_vt_data.py", "scripts/fr3_subtasks.py", "tacloop/splits.py",
             "scripts/train_tactile_vqvae.py", "tacloop/tactile_tokenizer.py",
             "tacloop/video_memory.py", "tacloop/looped_dit.py"]
    names += (["scripts/adaptive_uni_cache.py", "scripts/univtac_data.py", "scripts/tacmind_rollout.py"]
              if task == UNI else ["scripts/adaptive_fr3_cache.py", "tacloop/data.py"])
    return {k: sha(ROOT/k) for k in names}


def parser(doc):
    p = argparse.ArgumentParser(description=doc)
    p.add_argument("phase", choices=("prepare", "build", "reduce", "verify"))
    p.add_argument("--cache", type=Path, required=True, help="parent of the task directories")
    p.add_argument("--ae", type=Path, help="original tactile_ae_v3.pt (prepare only)")
    p.add_argument("--shards", type=int, default=1, help="number of workers (prepare only)")
    p.add_argument("--shard", type=int, default=0, help="0-based worker index (build only)")
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--device", default="cuda:0")
    return p


def sensor(ae, calibration=None):
    import torch
    require(ae is not None and sha(ae) == AE_SHA, "expected dit02/S3 continuous AE")
    ck = torch.load(ae, weights_only=True, map_location="cpu")
    require(ck["no_vq"] and ck["window"] == 32, "invalid continuous encoder")
    if calibration is None:
        rest, scale = ck["rest"].reshape(2, 28, 16).contiguous(), float(ck["scale"])
    else:
        rest, scale = torch.from_numpy(calibration[0]), float(calibration[1])
    require(rest.shape == (2, 28, 16) and rest.dtype == torch.float32 and torch.isfinite(rest).all()
            and np.isfinite(scale) and scale > 0, "invalid training calibration")
    return dict(enc=ck["enc"], vq=ck["vq"], rest=rest, scale=scale)


def prepare(cache, task, parts, split, frozen, metadata, shards, numeric):
    """No model execution. A part covers one episode within a single task/split."""
    import torch
    require(0 < shards <= len(parts) and all(0 <= x["rank"] < shards for x in parts),
            "invalid worker count")
    require([x["split"] for x in parts] == sorted((x["split"] for x in parts)) and
            {x["split"] for x in parts} == {"train", "val"} and
            len({x["episode"] for x in parts}) == len(parts), "duplicated or mixed episodes")
    buf = io.BytesIO()
    torch.save(frozen, buf)
    blob = buf.getvalue()
    item = dict(task=task, parts=parts, workers=shards, split_sha256=digest(split),
                sensor_sha256=hashlib.sha256(blob).hexdigest(), numeric_sha256=dict(zip(NUMERIC, numeric)),
                metadata=dict(metadata, ae_sha256=AE_SHA, jepa=JEPA, code=code(task),
                              rest_sha256=array_sha(frozen["rest"].numpy()), scale=frozen["scale"],
                              current_offsets=[0]*4, past_offsets=list(range(-31, 0, 2)),
                              touch_offsets=list(range(-31, 1)), target_offsets=list(range(1, 17)),
                              current_pool="two frozen slots per camera; average before projection",
                              past_pool="two groups of four temporal slots per camera after spatial pooling"))
    for split_name in ("train", "val"):
        item["n"+split_name] = sum(x["n"] for x in parts if x["split"] == split_name)
    folder = cache / task
    require(not (folder/"complete.json").exists(), "task already complete")
    if not (folder/"sensor.pt").exists():
        publish(folder/"sensor.pt", lambda f: f.write(blob))
    require(sha(folder/"sensor.pt") == item["sensor_sha256"], "mismatched sensor file")
    if not (folder/"plan.json").exists():
        save_json(folder/"plan.json", item)
    require(read(folder/"plan.json") == item, "configuration differs from existing plan")
    print("PREPARED", task, item["ntrain"], item["nval"], digest(item), flush=True)


def load_plan(cache, task):
    folder = cache / task
    plan = read(folder/"plan.json")
    require(plan["task"] == task and plan["metadata"]["code"] == code(task)
            and sha(folder/"sensor.pt") == plan["sensor_sha256"], "stale task, scripts or sensor")
    return plan


class Encoder:
    """Shared production encoder. Instantiate only in a centrally assigned build."""
    def __init__(self, folder, device, batch):
        import torch
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        from tacloop.video_memory import JEPA_DIR, VideoMemory
        from tacloop.tactile_tokenizer import TemporalVQVAE
        from train_tactile_vqvae import TactileEncoder
        from adaptive_sensors import encode

        snaps = list((Path(JEPA_DIR)/"snapshots").glob("*"))
        require(len(snaps) == 1 and all(sha(snaps[0]/k) == h for k, h in JEPA.items()),
                "expected one pinned JEPA snapshot")
        self.dev = torch.device(device)
        require(self.dev.type == "cuda" and batch > 0, "use the allocated CUDA device for materialization")
        torch.cuda.set_device(self.dev)
        torch.set_float32_matmul_precision("high")
        frozen = torch.load(folder/"sensor.pt", weights_only=True, map_location="cpu")
        self.net = torch.nn.ModuleDict(dict(enc=TactileEncoder(), vq=TemporalVQVAE(k=4)))
        for key, module in self.net.items():
            module.load_state_dict(frozen[key], strict=True)
        self.net["vq"].set_ema_enabled(False)
        self.net.eval().requires_grad_(False).to(self.dev)
        self.rest, self.scale = frozen["rest"].to(self.dev), frozen["scale"]
        self.vm = VideoMemory(t_slots=2).to(self.dev).eval().requires_grad_(False)
        self.encode = encode
        self.identity = dict(sensors_sha256=sha(ROOT/"scripts/adaptive_sensors.py"),
                             torch=str(torch.__version__), cuda=torch.version.cuda,
                             device=torch.cuda.get_device_name(self.dev), batch=batch,
                             precision=torch.get_float32_matmul_precision(),
                             revision=os.environ.get("CASR_GIT_REVISION"))

    def __call__(self, rgb, touch, length):
        import torch
        with torch.inference_mode():
            args = [torch.as_tensor(x, device=self.dev) for x in (rgb, touch, length)]
            result = self.encode(self.vm, self.net, self.rest, self.scale, *args)
            return {k: x.cpu().numpy() for k, x in result.items()}


def times(part):
    return part["first"] + np.arange(part["n"], dtype=np.int64)*part["stride"]


def validate(data, part):
    n, t = part["n"], times(part)
    require(set(data) == set(SHAPE) and n > 0, "invalid feature names")
    for name, shape in SHAPE.items():
        a = data[name]
        require(a.shape == (n, *shape) and a.dtype == DTYPE[name] and np.isfinite(a).all(),
                "invalid array " + name)
    np.testing.assert_array_equal(data["ids"][:, 0], np.full(n, part["episode"]))
    np.testing.assert_array_equal(data["ids"][:, 1], t)
    np.testing.assert_array_equal(data["length"], np.minimum(t-part["lo"], 31))
    require(t[0] >= part["lo"] and t[-1] + 16 < part["hi"], "invalid decision range")


def materialize(part, state, target, batches, encoder):
    """Consume batches of causal inputs. Targets never cross into the encoder."""
    t = times(part)
    ids = np.stack([np.full_like(t, part["episode"]), t], axis=1)
    data = dict(ids=ids, state=state, target=target)
    for key in ("current", "past", "touch", "instant", "length"):
        data[key] = np.empty((len(t), *SHAPE[key]), dtype=DTYPE[key])
    pos = 0
    for rgb, touch, length in batches:
        n = len(rgb)
        require(rgb.shape == (n, 17, 2, 256, 256, 3) and rgb.dtype == np.uint8 and
                touch.shape == (n, 32, 2, 28, 16) and touch.dtype in (np.uint8, np.float32) and
                length.shape == (n,) and length.dtype == np.int64 and n > 0, "bad causal inputs")
        values = encoder(rgb, touch, length)
        require(set(values) == {"current", "past", "touch", "instant", "length"}, "encoder keys")
        np.testing.assert_array_equal(values["length"], length)
        for k, x in values.items():
            require(x.shape == (n, *SHAPE[k]) and x.dtype == DTYPE[k], "encoder layout " + k)
            data[k][pos:pos+n] = x
        pos += n
    require(pos == len(t), "missing windows")
    validate(data, part)
    return data


def paths(folder, i):
    return folder/f"part{i:04d}.npz", folder/f"part{i:04d}.json"


def check_receipt(folder, plan, i):
    dst, stamp = paths(folder, i)
    row = read(stamp)
    require(row["plan_sha256"] == digest(plan) and row["file"] == dst.name and
            row["sha256"] == sha(dst), "unmatched feature receipt " + dst.name)
    return row


def pending(folder, plan, rank):
    require(0 <= rank < plan["workers"], "unassigned shard")
    require(not (folder/"complete.json").exists(), "completed cache is read-only")
    for i, part in enumerate(plan["parts"]):
        if part["rank"] != rank:
            continue
        if paths(folder, i)[1].is_file():
            check_receipt(folder, plan, i)
            continue
        yield i, part


def save_arrays(path, data):
    if path.exists():
        # A crash may leave an intact atomic NPZ before its receipt. Recompute
        # and check every byte of its arrays. Never overwrite an earlier file.
        with np.load(path, allow_pickle=False) as old:
            require(set(old.files) == set(data), "stale unreceipted cache")
            for k, x in data.items():
                y = old[k]
                require(y.dtype == x.dtype and y.shape == x.shape and array_sha(x) == array_sha(y),
                        "different unreceipted data " + k)
    else:
        publish(path, lambda f: np.savez(f, **data))


def finish(folder, plan, i, data, engine, source, replay=None):
    dst, stamp = paths(folder, i)
    save_arrays(dst, data)
    row = dict(file=dst.name, plan_sha256=digest(plan), sha256=sha(dst),
               runtime=engine.identity, source=source)
    if replay is not None:
        save_arrays(folder/"replay.npz", replay)
        row["replay_sha256"] = sha(folder/"replay.npz")
    save_json(stamp, row)
    print("PART", plan["task"], i, plan["parts"][i]["episode"], len(data["ids"]), flush=True)


def reduce_task(cache, task, verify=False):
    """CPU-only reconciliation in original sample order, independent of rank count."""
    folder = cache/task
    plan = load_plan(cache, task)
    hashes = {k: hashlib.sha256() for k in NUMERIC}
    receipts, shards, counts = [], [], {"train": 0, "val": 0}
    replay_sha = None
    for i, part in enumerate(plan["parts"]):
        row = check_receipt(folder, plan, i)
        with np.load(folder/row["file"], allow_pickle=False) as f:
            data = dict(f)
        validate(data, part)
        for k in NUMERIC:
            hashes[k].update(memoryview(np.ascontiguousarray(data[k])).cast("B"))
        if "replay_sha256" in row:
            require(task == UNI and part["episode"] == 83 and part["split"] == "val"
                    and replay_sha is None, "unexpected replay")
            replay_sha = sha(folder/"replay.npz")
            require(replay_sha == row["replay_sha256"], "replay changed")
            with np.load(folder/"replay.npz", allow_pickle=False) as raw:
                for key in ("ids", "state", "length"):
                    np.testing.assert_array_equal(raw[key], data[key][list(REPLAY)])
        counts[part["split"]] += len(data["ids"])
        shards.append(dict(file=row["file"], sha256=row["sha256"], split=part["split"], n=part["n"]))
        receipts.append(row)
        del data
    require((replay_sha is not None) == (task == UNI), "missing validation replay")
    require({k: v.hexdigest() for k, v in hashes.items()} == plan["numeric_sha256"],
            "native ids, state or target mismatch")
    require(all(plan["n"+k] == n for k, n in counts.items()), "split coverage")
    runtime = receipts[0]["runtime"]
    require(all(r["runtime"] == runtime for r in receipts), "incompatible feature producers")
    require(runtime["sensors_sha256"] == sha(ROOT/"scripts/adaptive_sensors.py"), "sensor code changed")
    require({p.name for p in folder.glob("part*.npz")} == {r["file"] for r in receipts},
            "unexpected cache files")
    manifest = {k: v for k, v in plan.items() if k != "parts"}
    manifest.update(plan_sha256=digest(plan), receipts_sha256=digest(receipts), shards=shards,
                    runtime=runtime)
    if replay_sha:
        manifest["replay_sha256"] = replay_sha
    path = folder/"complete.json"
    if not verify and not path.exists():
        save_json(path, manifest)
    require(read(path) == manifest, "unmatched final manifest")
    print("VERIFIED", task, counts, sha(path), flush=True)
    return manifest
