"""Restore the original SIM-14 AE checkpoints on their native data and M02 dev inputs."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

from archive import MODES, OV, TAU, arrays, checksum, load, require, save, sha, table
from prepare import stratify

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from openvitac_fm import TASKS, digest, split_episodes, statistics, windows  # noqa: E402

WEIGHTS = Path(OV).parent/"vq_multitask_v1"


def policy(repo, mode, seed, joint):
    view = "none" if mode == "vision" else "ae"
    if joint:
        sub = f"paths/joint/ae_s{seed}" if mode == "hybrid" else f"policies/012_shared_{mode}_{view}_s{seed}"
    elif mode in ("hybrid", "vision"):
        sub = f"paths/crossed/{'ae' if mode == 'hybrid' else 'vision'}_s{seed}"
    else:
        sub = f"crossed/ae/block1_{mode}_s{seed}"
    d = repo/WEIGHTS/sub
    m = load(d/"manifest.json")
    done = load(d/"completed.json")
    for k, h in done["sha256"].items():
        checksum(d/k, h)
    step = json.loads((d/"progress.jsonl").read_text().splitlines()[-1])["step"]
    cfg = m["config"]
    require(cfg["mode"] == mode and cfg["seed"] == seed and cfg["site"] == "block1" and
            cfg["steps"] == step == (8000 if joint else 2500) and cfg["midpoint"] == 10 and
            cfg["draws"] == 4 and cfg["lr"] == 2e-4, "SIM-14 model identity")
    if joint:
        require(cfg["dim"] == 35 and cfg["view"] == view and cfg["tasks"] == list(TASKS)
                and cfg["per_task_batch"] == 48 and cfg["encoder"] == "shared", "not a shared model")
    else:
        require(cfg["batch"] == 128 and cfg["objective"] == "factorial" and not cfg["pilot"],
                "wrong crossed training cohort")
    return dict(mode=mode, seed=seed, root=str(d.relative_to(repo)), manifest=m, completed=done,
                completed_sha256=sha(d/"completed.json"), step=step)


def native(record, key, data, pred, n):
    sq = (pred.astype("d")-data["target"][None])**2
    require(pred.shape == (4, len(data["ids"]), 16, 8) and np.isfinite(sq).all(), "native output")
    data[key+"_joint_mse"] = sq[..., :7].mean((0, 2, 3))
    data[key+"_grip_mse"] = sq[..., 7].mean((0, 2))
    data[key+"_ref"] = pred[0, :n]
    record.update(joint_mrad=np.sqrt(data[key+"_joint_mse"].mean())*1000,
                  gripper=np.sqrt(data[key+"_grip_mse"].mean()))


def finish(out, task, inputs, features, refs, records, sources, rows, nt, meta):
    folder = out/"shared"/task
    table(folder/"windows.csv", rows)
    arrays(folder/"inputs.npz", **inputs)
    arrays(folder/"features.npz", **features)
    arrays(folder/"native.npz", **refs)
    (folder/"weights.txt").write_text("".join(r["root"]+"/policy.pt\n" for r in records.values()))
    save(folder/"models.json", dict(task=task, models=records, native_sha=sha(folder/"native.npz")))
    files = {name: sha(folder/name) for name in ("inputs.npz", "features.npz", "models.json", "windows.csv")}
    save(folder/"ready.json", dict(task=task, ntrain=nt, nval=int(inputs["nval"]), tau=TAU,
                                   files=files, sources=sources, **meta))
    print(task, nt, int(inputs["nval"]), int(inputs["grad"].sum()), len(rows), flush=True)


def crossed(repo, out, task):
    """M02 uses the unmodified SIM-14 parameters, not the content-study refits."""
    new = task == "m02"
    d = repo/OV/"challenge_1222b"
    root = d/"memory_cache"
    source = load(root/"complete.json")
    for k, v in source["files"].items():
        checksum(root/k, v)
    spec = load(root/"original.json")
    require(spec["groups"] == spec["split"]["train"]+spec["split"]["val"] and
            spec["ntrain"] == 3168 and len(spec["groups"]) == 27, "wrong geometry bank")
    with np.load(root/"common.npz") as w:
        orig = {k: w[k] for k in w.files}
    steps = 33
    nt = spec["ntrain"]
    norm = statistics(orig["condition"][:nt], orig["target"][:nt])
    groups = source["geometries"] if new else spec["groups"]
    n = len(groups)*4*(1 if new else steps)
    ix = np.arange(n)
    ticks = np.zeros(n, int) if new else ix % steps
    scene = ix if new else ix//steps
    ids = np.column_stack(([int(groups[j//4][1:]) for j in scene], ticks))
    # Episode here means independent geometry. The scene field carries layout and mass.
    stage = np.where(ticks == 0, "handoff", np.where(ticks < 17, "transfer_1", "transfer_2"))
    if new:
        c, y = orig["extra_c"], orig["extra_y"]
        videos = orig["extra_video"][scene//2]
        keep = ix
        grad = np.ones(len(keep), bool)
        nv = len(keep)
        noise_len = [nv*steps]
        noise_rows = ix*steps
    else:
        c, y = orig["condition"], orig["target"]
        videos = orig["video"][scene//2]
        nt = spec["ntrain"]
        nv = n-nt
        # Put 12 first decisions first to reproduce the archived first-batch layout.
        rank = np.r_[np.arange(nt, n, steps), np.flatnonzero(ticks[nt:])+nt]
        train = stratify(ids[:nt], stage[:nt], 128, task+"/train/v1")
        keep = np.r_[rank, train]
        selected = stratify(ids[rank], stage[rank], 192, task+"/val/v1")
        grad = np.zeros(len(keep), bool)
        grad[selected] = grad[nv:] = True
        noise_len = [nv, nt]
        noise_rows = np.r_[rank-nt, nv+train]
    inputs = dict(cond=c[keep], y=y[keep], ids=ids[keep], grad=grad, phase=stage[keep],
                  nval=nv, noise_len=np.array(noise_len), noise_rows=noise_rows, **norm)
    features = dict(video=videos[keep])
    rows = [dict(row=i, split="train" if i >= nv else "val", episode=ids[j, 0], t=ticks[j],
                 phase=stage[j], gradient=int(grad[i]), layout=scene[j]//2 % 2, mass=scene[j] % 2)
            for i, j in enumerate(keep)]
    refs = dict(ids=ids[keep[:nv]], target=y[keep[:nv]])
    ledger = load(d/"offline01/complete.json")
    models = {}
    for s in range(3):
        with np.load(root/f"touch_s{s}.npz") as z:
            features[f"touch_s{s}"] = z["extra_z" if new else "touch"][keep]
        for mode in MODES:
            key = f"{mode}_s{s}"
            r = policy(repo, mode, s, False)
            require(r["completed"]["sha256"]["policy.pt"] == ledger["models"][key],
                    "M02 and SIM-14 checkpoint mismatch")
            require(r["manifest"]["split_sha256"] == spec["split_sha256"] and
                    r["manifest"]["eval_group_names"] == spec["split"]["val"], "wrong original split")
            p = d/"offline01"/(key+".npz") if new else repo/r["root"]/"val.npz"
            if new:
                checksum(p, ledger["arrays"][key])
            with np.load(p, allow_pickle=False) as a:
                if new:
                    np.testing.assert_array_equal(a["target"], y)
                    pred = a["native"]
                else:
                    np.testing.assert_array_equal(a["future"], y[nt:])
                    pred = a["all_pred"][:, rank-nt]
                    np.testing.assert_array_equal(pred[:, :12], a["native"])
                native(r, key, refs, pred, 16 if new else 12)
            models[key] = r
    finish(out, task, inputs, features, refs, models, source["files"], rows, nt,
           dict(cohort="12 extra development geometries" if new else "3 validation geometries",
                action_offset=1, noise="train_casr_crossed.eval_noise(draw=0) on CUDA",
                objective="FM component only at the 5 tau values. Original fit also used factorial_loss."))

def shared(repo, out, task):
    """Single 3-task AE policy per seed/route. Never open any held-out parquet."""
    import pyarrow.parquet as pq
    from sim_touch_codes import token_positions, expand_tokens

    w = repo/WEIGHTS
    models = {f"{m}_s{s}": policy(repo, m, s, True) for s in range(3) for m in MODES}
    desc = models["hybrid_s0"]["manifest"]["data"][task]
    cache = w.parent/"cache_v1"/task
    checksum(cache/"complete.json", desc["cache"])
    checksum(cache/"sensor.npz", desc["sensor"])
    spec = load(cache/"complete.json")
    require(desc["data"] == spec["data"] and spec["stride"] == 4, "wrong cache")
    paths = w.parent/"data/Simulation/GelSight_mini"/task
    files = {f.stem: f for f in paths.glob("data/chunk-*/*.parquet")}
    parts = split_episodes(sorted(files))
    require(digest(parts) == desc["split"] == spec["split"], "split mismatch")
    names = parts["train"]+parts["val"]
    require(names == spec["names"] and len(names) == 90, "unexpected observation set")
    hashes = {p: sha(cache/(p+".npz")) for p in names}
    require(digest(list(hashes.values())) == desc["features"], "feature manifest")
    sources = {"cache": desc["cache"], "features": desc["features"]}
    states = {}
    for name in names:
        x = pq.read_table(files[name], columns=["observation.state", "episode_index", "frame_index"])
        i = int(name.split("_")[-1])
        require(np.all(np.asarray(x["episode_index"]) == i), name)
        np.testing.assert_array_equal(np.asarray(x["frame_index"]), np.arange(len(x)))
        states[name] = np.array(x["observation.state"].to_pylist(), dtype="f")
        sources[files[name].name] = sha(files[name])
    cond, y, ids = windows(states, names)
    nt = sum(len(states[name])-16 for name in parts["train"])
    nv = len(y)-nt
    require(nt == desc["ntrain"] and nv == desc["nval"], "window count")
    val = w/"validation"/(task+".npz")
    checksum(val, desc["validation"])
    with np.load(val) as z:
        np.testing.assert_array_equal(z["ids"], ids[nt:])
        np.testing.assert_array_equal(z["target"], y[nt:])
    norm = statistics(cond[:nt], y[:nt])
    stage = np.concatenate([np.array(["early", "middle", "late"])[3*np.arange(len(v)-16)//(len(v)-16)]
                            for v in states.values()])
    dev = stratify(ids[nt:], stage[nt:], 192, task+"/val/v1")
    train = stratify(ids[:nt], stage[:nt], 128, task+"/train/v1")
    keep = np.r_[np.arange(nt, len(y)), train]
    grad = np.zeros(len(keep), bool)
    grad[dev] = grad[nv:] = True
    ids = ids[keep]
    look = np.empty((len(keep), 64, 1024), np.float16)
    for name in names:
        match = np.where(ids[:, 0] == int(name.split("_")[-1]))[0]
        if not len(match):
            continue
        with np.load(cache/(name+".npz")) as rec:
            lut = rec["lookup"][ids[match, 1]]
            np.testing.assert_array_equal(lut, ids[match, 1]//4)
            frames = rec["video"][lut].reshape(-1, 64, 1024)
            require(frames.dtype == look.dtype, "non-native input dtype")
            look[match] = frames
    require(np.isfinite(look).all(), "nonfinite video")
    features = dict(video=look)
    refs = dict(ids=ids[:nv], target=y[nt:])
    pos = token_positions("cpu")
    for s in range(3):
        enc = w/"encoders/shared"/f"s{s}"
        digest_ae = sha(enc/"completed.json")
        bank = enc/(task+"_ae.npz")
        sources[f"ae_s{s}"] = checksum(bank, load(enc/"completed.json")["artifacts"][bank.name])
        with np.load(bank) as rep:
            np.testing.assert_array_equal(rep["ids"][keep], ids)
            z = torch.from_numpy(rep["ae"][keep])
            features[f"touch_s{s}"] = expand_tokens(z, pos).half().numpy()
        for mode in MODES:
            key = f"{mode}_s{s}"
            r = models[key]
            r["dataset"] = task
            m = r["manifest"]
            require(m["data"][task] == desc, "unpaired simulation input")
            if mode != "vision":
                require(m["encoder_sha256"] == digest_ae, "unmatched AE")
            folder = repo/r["root"]
            with np.load(folder/(task+".npz")) as z:
                np.testing.assert_array_equal(z["ids"], ids[:nv])
                native(r, key, refs, z["native"], 16)
            archived = load(folder/"eval_val.json")[task]["native"]
            diff = np.array([r["joint_mrad"]*1e-3-archived["joint"]["chunk"],
                             r["gripper"]-archived["gripper"]["chunk"]])
            r["archive_max_rmse_diff"] = float(abs(diff).max())
            require(abs(diff).max() < 1e-10, "failure reproducing joint RMSE")
    from scripts.eval_policy import window_seed
    z = torch.stack([torch.randn(16, 8, generator=torch.Generator().manual_seed(
        window_seed(0, (task, ep, t), "sample"))) for ep, t in ids.tolist()])
    inputs = dict(cond=cond[keep], ids=ids, grad=grad, phase=stage[keep], nval=nv, y=y[keep],
                  z=z.numpy(), **norm)
    rows = [dict(row=i, split="train" if i >= nv else "val", episode=ids[i, 0], t=ids[i, 1],
                 phase=stage[j], gradient=int(grad[i])) for i, j in enumerate(keep)]
    finish(out, task, inputs, features, refs, models, sources, rows, nt,
           dict(task_index=TASKS.index(task), action_offset=1, offsets=spec["camera_offsets"],
                cohort="SIM-14 shared 3-task, future observed states, not native commands"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("tasks", nargs="+", choices=(*TASKS, "sim14", "m02"))
    args = p.parse_args()
    for name in args.tasks:
        (shared if name in TASKS else crossed)(args.repo, args.out, name)
