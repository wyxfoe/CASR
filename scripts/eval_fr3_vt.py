"""Full 16-command FR3 validation and CPU recomputation of a completed VT run."""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path

import numpy as np
import torch

from fr3_vt_data import digest_array, require, sha, write
from openvitac_fm import scores

DRAWS = {"act": 1, "diffusion": 4}


def noise_seed(draw, episode, t):
    """Same key as eval_policy.window_seed, without importing a video encoder."""
    window = (draw, f"ep{int(episode):03d}", int(t), "sample")
    key = json.dumps(window, ensure_ascii=False).encode("utf-8")
    return int.from_bytes(hashlib.sha256(key).digest()[:8], "big")


def validation_noise(ids, draw):
    """CPU normal variates match the archived dit02 draw for each window."""
    return torch.stack([torch.randn(16, 8, generator=torch.Generator().manual_seed(
                        noise_seed(draw, ep, t))) for ep, t in ids])


def errors(ids, native, target, arm):
    n = len(ids)
    require(ids.shape == (n, 2) and len(np.unique(ids, axis=0)) == n and n > 0
            and target.shape == (n, 16, 8) and native.shape == (DRAWS[arm], n, 16, 8)
            and np.isfinite(target).all() and np.isfinite(native).all(),
            "incomplete validation prediction")
    return np.square(native.astype("d") - target[None])


def counts(sq):
    j, g = sq[..., :7], sq[..., 7]
    return dict(draws=len(sq), windows=sq.shape[1], joint_sse_rad2=float(j.sum()),
                joint_count=j.size, gripper_sse=float(g.sum()), gripper_count=g.size,
                joint_rmse_mrad=float(1000 * np.sqrt(j.mean())), gripper_rmse=float(np.sqrt(g.mean())))


def summarize(task, arm, seed, ids, native, target, sq):
    meta = dict(task=task, policy=arm, seed=seed)
    metrics = scores(native, target)
    summary = dict(**meta, native=metrics, **counts(sq))
    np.testing.assert_allclose(summary["joint_rmse_mrad"], metrics["joint"]["chunk"]*1000, rtol=1e-12)
    np.testing.assert_allclose(summary["gripper_rmse"], metrics["gripper"]["chunk"], rtol=1e-12)
    rows = [dict(**meta, episode=f"ep{int(ep):03d}", **counts(sq[:, ids[:, 0] == ep]))
            for ep in np.unique(ids[:, 0])]
    for k in ("joint_count", "gripper_count", "joint_sse_rad2", "gripper_sse"):
        np.testing.assert_allclose(sum(row[k] for row in rows), summary[k], rtol=1e-12)
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=rows[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return summary, buf.getvalue()


@torch.inference_mode()
def evaluate(net, bank, arm, folder, dev, batch):
    from vt_baselines.models import block
    nt = bank["nt"]
    ids = bank["ids"][nt:]
    target = bank["target"][nt:].cpu().numpy()
    chunks = []
    for idx in torch.arange(nt, bank["n"], device=dev).split(64):
        rows = ids[int(idx[0])-nt:int(idx[-1])+1-nt]
        data = batch(bank, arm, idx)
        outputs = []
        for draw in range(DRAWS[arm]):
            noise = validation_noise(rows, draw).to(dev) if arm == "diffusion" else None
            outputs.append(block(net, arm, data, noise=noise))
        chunks.append(torch.stack(outputs).cpu().numpy())
    native = np.concatenate(chunks, axis=1)
    sq = errors(ids, native, target, arm)
    summary, detail = summarize(bank["task"], arm, bank["seed"], ids, native, target, sq)
    with (folder / "val.npz").open("xb") as f:
        np.savez_compressed(f, ids=ids, native=native, target=target, squared_error=sq)
    with (folder / "episodes.csv").open("x") as f:
        f.write(detail)
    write(folder / "metrics_dim.json", {"native": summary["native"]["per_dim"]})
    write(folder / "eval_val.json", summary)
    return summary


def recompute(folder):
    stamp = json.loads((folder / "completed.json").read_text())
    require(stamp["steps"] == 8000, "incomplete fit")
    for file in ("manifest.json", "eval_val.json", "val.npz", "episodes.csv", "metrics_dim.json"):
        require(stamp["sha256"][file] == sha(folder / file), f"changed validation artifact {file}")
    manifest = json.loads((folder / "manifest.json").read_text())
    arm, task, seed = manifest["policy"], manifest["task"], manifest["seed"]
    data = manifest["data"]
    with np.load(folder / "val.npz", allow_pickle=False) as f:
        ids, native, target = (f[k] for k in ("ids", "native", "target"))
        require(digest_array(ids) == data["val_ids_sha256"]
                and digest_array(target) == data["val_target_sha256"], "validation rows changed")
        sq = errors(ids, native, target, arm)
        np.testing.assert_array_equal(f["squared_error"], sq)
    summary, detail = summarize(task, arm, seed, ids, native, target, sq)
    recorded = json.loads((folder / "eval_val.json").read_text())
    for k, expected in summary.items():
        if k == "native":
            for name, item in expected.items():
                if isinstance(item, dict):
                    for group, value in item.items():
                        np.testing.assert_allclose(recorded[k][name][group], value, rtol=1e-12)
                else:
                    np.testing.assert_allclose(recorded[k][name], item, rtol=1e-12)
        elif isinstance(expected, float):
            np.testing.assert_allclose(recorded[k], expected, rtol=1e-12)
        else:
            require(recorded[k] == expected, f"wrong validation field {k}")
    observed = list(csv.DictReader(io.StringIO((folder / "episodes.csv").read_text())))
    expected = list(csv.DictReader(io.StringIO(detail)))
    require(len(expected) == len(observed), "episode count")
    for left, right in zip(observed, expected):
        for k in right:
            if k in ("task", "policy", "episode"):
                require(left[k] == right[k], "episode order changed")
            else:
                np.testing.assert_allclose(float(left[k]), float(right[k]), rtol=1e-12)
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folders", nargs="+", type=Path)
    for folder in p.parse_args().folders:
        print(json.dumps({k: v for k, v in recompute(folder).items() if k != "native"}))
