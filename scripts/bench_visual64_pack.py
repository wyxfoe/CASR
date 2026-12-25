"""CPU-only pack of preprocessed native Recog observations. Never extracts encoder features."""
from __future__ import annotations

import argparse
import fcntl
from importlib.metadata import version
from io import BytesIO
import json
import os
from pathlib import Path
import shutil
import sys

import numpy as np
import torch

from bench_visual64_common import (BASE, CHECKPOINT, COMPLETED, CONFIGS, KEYS, MATRIX, MODE, PACK_FILES,
                                    TASK, TICKS, atomic, check_keys, dump, matrix, packet, packet_hashes,
                                    read, require, seal, sha, table, tensor_sha)
import openvitac_fm as fm
import tacmind_worker as native
from openvitac_transfer import pack_history
from tacloop.datasets.tacmind import TacMindDataset, _h264_rows
from tacmind_features import frames, history, windows

PROTOCOL = "d579076fa0ad0419738cd821d3c147e197ea6638b6ab51bd9f0c436301a79008"


def check_archive(root, run):
    require(sha(run/"protocol.json") == PROTOCOL, "unrecognized frozen protocol")
    plan = read(run/"protocol.json")
    require(plan["base_git"] == BASE and plan["configs_sha256"] == MATRIX
            and plan["benchmark"]["input_manifest_sha256"] == KEYS, "version mismatch")
    repo = Path(os.environ["CASR_EVIDENCE_REPO"])
    # Isolated worktrees need an explicit upstream-only location for versions().
    if not (fm.ORIG/"roboverse_learn").is_dir():
        fm.ORIG = repo.parent/"tac-loop/latent-A2A"
    tok = repo/"runs/tactile_ae_v3.pt"
    folder = native.checkpoint(root, TASK, MODE)
    require(folder == root/"policy/caps01"/TASK/"query_s0" and sha(folder/"completed.json") == COMPLETED,
            "unexpected checkpoint")
    origin = {k.removeprefix("runs/bench_dev_20261221/"): h for k, h in plan["sources"].items()
              if k.startswith(("runs/bench_dev_20261221/hdf5/", "runs/bench_dev_20261221/cache_v1/",
                               "runs/bench_dev_20261221/policy/"))}
    require(all(sha(root/k) == h for k, h in origin.items()), "archive source hash mismatch")
    versions, video, ae = native.versions(), native.jepa_sha(), sha(tok)
    cfg = native.validate_plan(root, TASK, MODE, versions, video, ae)
    require(sha(folder/"policy.pt") == CHECKPOINT and cfg["git"] == plan["plan_git"]
            and cfg["config_sha256"] == plan["config_sha256"] and cfg["config"]["condition_dim"] == 36
            and cfg["split_sha256"] == plan["split_sha256"] and video == plan["jepa"]
            and ae == plan["sources"]["runs/tactile_ae_v3.pt"], "wrong training or encoder identity")
    checkpoint = torch.load(folder/"policy.pt", map_location="cpu", weights_only=True)
    require(checkpoint["plan"] == cfg and all(torch.isfinite(x).all() for x in checkpoint["state_dict"].values()),
            "invalid policy")
    with np.load(root/"cache_v1"/TASK/"sensor.npz") as f:
        rest, scale = f["rest"], float(f["scale"])
        require(rest.shape == (2,28,16) and np.isfinite(rest).all() and 0 < scale < np.inf, "bad calibration")
    names = plan["allowed_recog"]
    selected = native.selected(root/"hdf5"/TASK, TASK)
    require([f"{TASK}/{s['seed']}" for s in selected] == names["train"]+names["val"][:1]
            and plan["benchmark"]["validation_equivalence"] == [names["val"][0], list(TICKS)],
            "unauthorized episode")
    info = dict(base=BASE, protocol_sha256=PROTOCOL, run_id=plan["run_id"], plan_git=cfg["git"],
                config_sha256=cfg["config_sha256"], split_sha256=cfg["split_sha256"], archive=origin,
                sources=versions, training_sources=cfg["source_sha256"], jepa=video, ae=ae,
                rest_sha256=tensor_sha(rest), scale=scale, policy_sha256=CHECKPOINT, params=cfg["params"],
                camera_order=native.CAMERAS, tactile_order=native.PADS,
                versions={k:version(k) for k in ("av", "hdf5plugin", "h5py", "numpy", "torch", "transformers")},
                python=sys.version, pack_source=sha(__file__), worker_source=sha(native.__file__))
    return selected, info, checkpoint["normalization"]


def training_episode(folder, source, ticks):
    name = f"{TASK}/{source['seed']}"
    path = folder/source["file"]
    require(path.resolve().parent == (folder/"episodes").resolve()
            and sha(path) == source["sha256"], f"bad HDF5 {name}")
    ds = TacMindDataset(path, cam_size=None, splits=dict(train=[name], val=[], test=[]))
    with ds.open_episode(name) as ep:
        n = source["frames"]
        require(len(ep.demo["actions"]) == n and abs(ep.dt - .05) < 1e-8
                and json.loads(ep.demo.parent.attrs["env_args"])["joint_action"]["observations"] == "pre-action", "invalid recording")
        q, y = ep.proprio(slice(0,n)), ep.action(slice(0,n))
        c, labels = windows(q, y)
        require(np.isfinite(c).all() and np.isfinite(labels).all(), "nonfinite training observations")
        if not ticks:
            return c, labels, []
        lo, hi = min(ticks)-31, max(ticks)+1
        require(lo >= 0 and hi+15 <= n and all(t % 4 == 0 for t in ticks), "illegal window")
        # One pass over intersecting compressed blocks per stream, one episode at a time.
        streams = {k:_h264_rows(ep.demo["obs"][k], slice(lo,hi)) for k in native.CAMERAS+native.PADS}
        packets = []
        for t in ticks:
            sequence = []
            for i in range(t-31, t+1):
                obs = {"observation.state": torch.from_numpy(q[i])}
                obs.update({"observation.images."+k:torch.from_numpy(a[i-lo]) for k,a in streams.items()})
                sequence.append(native.preprocess(obs))
            p = pack_history(sequence)
            rgb32 = np.stack([x[1] for x in sequence])
            np.testing.assert_array_equal(p["rgb"], rgb32[frames(t)-(t-31)])
            np.testing.assert_array_equal(fm.condition(p["state"]), c[t])
            np.testing.assert_array_equal(labels[t], y[t:t+16])
            packets.append(dict(p, rgb=rgb32))
        return c, labels, packets


def request_row(i, source, t, split, cfg, spec, p, target):
    seed = source["seed"]
    idx = [max(0, t+o) for o in spec["offsets"]]
    if cfg == "R4":
        np.testing.assert_array_equal(idx, frames(t))
    key = np.array([native.TASKS.index(TASK), native.MODES.index(MODE), seed, t], dtype=np.int64)
    with BytesIO() as buf:
        np.savez(buf, **p, key=key)
        wire_bytes = buf.tell()+4
    require(p["rgb"].shape == (len(idx),2,256,256,3) and p["touch"].shape == (32,2,28,16)
            and p["state"].shape == (9,9) and np.isfinite(p["state"]).all(), "bad host packet")
    return dict(split=split, index=i, episode=f"{TASK}/{seed}", t=t, config=cfg, frames=source["frames"],
                rgb_frames=json.dumps(idx), touch_frames=json.dumps(history(t).tolist()),
                state_frames=json.dumps(history(t,9).tolist()), unique_rgb=len(set(idx)),
                rgb_bytes=p["rgb"].nbytes, state_bytes=p["state"].nbytes, touch_bytes=p["touch"].nbytes,
                packet_bytes=sum(x.nbytes for x in p.values()), native_wire_bytes=wire_bytes,
                source_sha256=source["sha256"], **packet_hashes(p),
                condition_sha256=tensor_sha(fm.condition(p["state"])),
                noise_sha256=tensor_sha(native.noise(0,TASK,seed,t).numpy()),
                target_sha256=tensor_sha(target))


def save_inputs(path, packets):
    arrays = {k:np.stack([p[k] for p in packets]) for k in ("state","rgb","touch")}
    with atomic(path) as tmp, tmp.open("wb") as fp:
        np.savez_compressed(fp, **arrays)
    return arrays


def build(root, run, out):
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "CPU pack requires CUDA_VISIBLE_DEVICES=''")
    import cv2
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    out.mkdir(parents=True, exist_ok=False)
    selected, info, norm = check_archive(root, run)
    info["versions"]["opencv"] = cv2.__version__
    sources = run/"integration"
    matrix_spec = matrix(run/"configs.json")
    keys = check_keys(sources/"benchmark_keys.csv", selected)
    for path in (run/"configs.json", sources/"benchmark_keys.csv"):
        shutil.copyfile(path, out/path.name)
    packets, metadata, census, cond, targets = [], [], [], [], []
    for source in selected[:-1]:
        name = f"{TASK}/{source['seed']}"
        ticks = [int(k["t"]) for k in keys if k["episode"] == name]
        with (sources/"recog_read.lock").open("rb") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            c, y, inputs = training_episode(root/"hdf5"/TASK, source, ticks)
        cond.append(c)
        targets.append(y)
        census.append(dict(episode=name, frames=source["frames"], windows=len(c),
                           input_windows=len(inputs), sha256=source["sha256"]))
        packets.extend(inputs)
        metadata.extend((source, t, y[t]) for t in ticks)
        if ticks or len(census) % 20 == 0:
            print("checked", len(census), "training episodes,", len(packets), "packets", flush=True)
    require(len(packets) == 20 and sum(map(len,cond)) == 20933, "training population")
    actual = fm.statistics(np.concatenate(cond), np.concatenate(targets))
    for k,v in actual.items():
        np.testing.assert_array_equal(v, norm[k].numpy(), err_msg="normalizer "+k)
    info["normalization"] = {k:tensor_sha(v) for k,v in actual.items()}
    info["training_windows"] = sum(map(len,cond))
    with (sources/"recog_read.lock").open("rb") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        seed, refs, target = native.val_inputs(root, TASK)
    require(seed == selected[-1]["seed"] == 1201007 and tuple(refs) == TICKS, "validation selection")
    with np.load(native.checkpoint(root, TASK, MODE)/"val.npz") as f:
        ids, labels = f["ids"], f["target"]
        for t in TICKS:
            (j,) = np.flatnonzero((ids == [seed,t]).all(axis=1))
            np.testing.assert_array_equal(target[t:t+16], labels[j])
    info["validation"] = dict(episode=f"{TASK}/{seed}", ticks=TICKS, targets_exact=True,
                              source_sha256=selected[-1]["sha256"], source="tacmind_worker.val_inputs")
    train = save_inputs(out/"train.npz", packets)
    val = save_inputs(out/"val.npz", list(refs.values()))
    manifest = [request_row(i,s,t,"train",cfg,spec,packet(train,i,cfg),label)
                for cfg,spec in matrix_spec.items() for i,(s,t,label) in enumerate(metadata)]
    manifest.extend(request_row(i,selected[-1],t,"val","R4",matrix_spec["R4"],packet(val,i,"R4"),
                                target[t:t+16]) for i,t in enumerate(TICKS))
    table(out/"input_manifest.csv", manifest)
    table(out/"train_sources.csv", census)
    dump(out/"provenance.json", info)
    seal(out, PACK_FILES, run_id=info["run_id"], protocol_sha256=PROTOCOL, policy_sha256=CHECKPOINT,
         train_keys=len(packets), validation_keys=len(refs), training_episodes=len(census), timed_episodes=5)
    print("complete", out, sha(out/"complete.json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "run", "out"):
        parser.add_argument("--"+name, required=True, type=Path)
    build(**vars(parser.parse_args()))
