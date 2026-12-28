"""FR3 offline ACT-Tactile / DP-Tactile fits on original dit02 windows."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from eval_fr3_vt import evaluate
from fr3_vt_data import (COMMAND, INDEX_SHA, OBS, SENSORS, SHAPES, TASKS, digest,
                         digest_array, mapping, read_reference, require, sha)
from vt_baselines.common import KEYS, fit, observation, statistics


def verify(cache, task):
    """Validate the CPU archive against the official train/validation keys."""
    root = cache / task
    index = read_reference(cache)
    ranges, ids = mapping(index)
    builder = json.loads((cache / "builder.json").read_text())
    meta = json.loads((root / "manifest.json").read_text())
    receipts = {n + ".json": sha(cache / "checks" / (n + ".json")) for n in ranges}
    nt, nv = (index["totals"][s][task]["windows"] for s in ("train", "val"))
    require(meta["task"] == task and meta["train"] == nt and meta["val"] == nv
            and meta["builder_sha256"] == sha(cache / "builder.json")
            and builder["builder"] == sha(Path(__file__).with_name("fr3_vt_data.py"))
            and meta["index_sha256"] == INDEX_SHA and meta["split_sha256"] == digest(index["split"])
            and meta["checks"] == digest(receipts)
            and meta["sensors"] == list(SENSORS) and meta["obs"] == list(OBS)
            and meta["label"] == list(COMMAND), "FR3 cache provenance")
    require(meta["sha256"]["windows.npz"] == sha(root / "windows.npz"), "FR3 windows changed")
    with np.load(root / "windows.npz", allow_pickle=False) as f:
        np.testing.assert_array_equal(f["ids"], ids[task])
        state, target = f["state"], f["target"]
    n = nt + nv
    require(state.shape == (n, 2, 8) and target.shape == (n, 16, 8)
            and state.dtype == target.dtype == np.float32
            and np.isfinite(state).all() and np.isfinite(target).all(), "invalid FR3 numeric bank")
    for name, tasks in ranges.items():
        if task in tasks:
            lo, hi = tasks[task]
            proof = json.loads((cache / "checks" / (name + ".json")).read_text())
            require(proof["split"] == ("train" if lo < nt else "val")
                    and proof["checks"][task]["state"] == digest_array(state[lo:hi])
                    and proof["checks"][task]["target"] == digest_array(target[lo:hi]),
                    "FR3 row or command order mismatch")
    return meta, ids[task], state, target


def load_pixels(path, n, shape, expected_sha, device):
    """One task per worker. Move uint8 in bounded chunks, without a second host copy."""
    require(sha(path) == expected_sha, f"image bank checksum mismatch at {path}")
    x = np.load(path, mmap_mode="c", allow_pickle=False)
    require(x.shape == (n, *shape) and x.dtype == np.uint8 and x.flags.c_contiguous,
            "wrong image layout")
    result = torch.empty(x.shape, device=device, dtype=torch.uint8)
    for start in range(0, n, 256):
        result[start:start+256].copy_(torch.from_numpy(x[start:start+256]))
    return result


def train_stats(state, target, nt):
    """Use the same decision row population for ACT and both observations of DP."""
    return statistics(state[:nt, -1], target[:nt].reshape(-1, 8))


def load_bank(cache, task, dev):
    meta, ids, state, target = verify(cache, task)
    n, nt = len(ids), meta["train"]
    meta.update(manifest_sha256=sha(cache / task / "manifest.json"),
                window_ids_sha256=digest_array(ids), val_ids_sha256=digest_array(ids[nt:]),
                val_target_sha256=digest_array(target[nt:]), image_order=dict(zip(KEYS, SENSORS)),
                state_stats="training decisions only, q[t], 8 measured channels",
                label_stats="training windows only, pooled A[t+1]..A[t+16]",
                action_units="rad x7 and recorded gripper command",
                inference="ACT q[t], zero latent. DP q[t-1:t+1], 4 dit02 draws. Both use [0:16].",
                adapter={s: sha(Path(__file__).with_name(s)) for s in (
                    "train_fr3_vt.py", "eval_fr3_vt.py", "fr3_vt_data.py", "fr3_subtasks.py")})
    bank = dict(nt=nt, n=n, ids=ids, task=task, reference=None, meta=meta,
                state=torch.as_tensor(state, device=dev),
                target=torch.as_tensor(target, device=dev),
                stats=train_stats(state, target, nt))
    for key, shape in SHAPES.items():
        filename = key + ".npy"
        bank[key] = load_pixels(cache / task / filename, n, shape, meta["sha256"][filename], dev)
    return bank


def batch(bank, arm, idx):
    """DP trains the raw 16-slot diffusion horizon shifted to start at A[t+1].

    Its past observation is the immediately preceding *frame*, not the previous
    stride-eight decision. There is no past action slot or mask on this platform.
    """
    require(arm in ("act", "diffusion"), "unknown FR3 baseline")
    selector = (idx, -1) if arm == "act" else idx
    rgb = bank["rgb"][selector]
    pads = bank["tactile"][selector]
    images = [*rgb.unbind(-4), *(x.unsqueeze(-1).expand(*x.shape, 3) for x in pads.unbind(-3))]
    data = observation(bank["state"][selector], images)
    data["action"] = bank["target"][idx]
    data["action_is_pad"] = torch.zeros((len(idx), 16), dtype=torch.bool, device=idx.device)
    return data


def validate(net, bank, arm, folder, dev):
    return evaluate(net, bank, arm, folder, dev, batch)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--task", choices=TASKS, required=True)
    p.add_argument("--policy", choices=("act", "diffusion"), required=True)
    p.add_argument("--seed", type=int, choices=(0, 1, 2), required=True)
    p.add_argument("--phase", choices=("check", "train", "validate"), required=True)
    args = p.parse_args()
    dev = torch.device("cuda:0")
    torch.cuda.set_device(dev)
    torch.set_num_threads(1)
    bank = load_bank(args.cache, args.task, dev)
    bank["seed"] = args.seed
    fit(bank=bank, batch=batch, validate=validate, out=args.out, task=args.task,
        arm=args.policy, seed=args.seed, phase=args.phase)


if __name__ == "__main__":
    main()
