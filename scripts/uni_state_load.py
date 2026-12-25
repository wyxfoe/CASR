"""Read-only UniVTAC clean51 cache adapter and strict Vision S2/S3 loader."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import sys

import numpy as np
import torch

# Support both the deployed scripts/ entry points and scripts.uni_state_load.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
if __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

import campaign_shared as shared
from openvitac_fm import digest, statistics
from openvitac_readout import build_readout
from tacmind_rollout import checksum, read, require
from train_univtac import (BATCH, DRAWS, H, NFE, REV, STEPS, TASK, TOK, aligned,
                           jepa_sha, native_windows, noise, policy_spec, probes, protocol)

CACHE_SHA = "9673cbbbafabc269c9bbc09970ce4e2b022d7e5b54ee551c13653206f07c99fc"
LEGACY_CONFIG = "7c745ccbe80564cecdf1c62d4a987247e0a3bf81c8536c750db82ba64f0c0805"
WIDTH = {"S2": 29, "S3": 8}
N_TRAIN, N_VAL = 515, 65
ARTIFACTS = {"manifest.json", "progress.jsonl", "policy.pt", "val.npz",
             "eval_val.json", "metrics_dim.json", "validation_inputs.npz"}


def contract(schema):
    require(schema in WIDTH, "only S2 and S3 are trainable")
    job = shared.config("b_" + schema.lower())
    require((job["mode"], job["schema"], job["variant"], job["cond_dim"],
             job["steps"], job["batch"], job["midpoint"], job["train_seed"]) ==
            ("vision", schema, "native", WIDTH[schema], STEPS, BATCH, NFE, 0),
            "different campaign protocol")
    return job


def candidate_spec(root, schema):
    job = contract(schema)
    cache = root / "cache" / TASK
    require(checksum(cache / "complete.json") == CACHE_SHA, "not the unidev01 cache")
    meta = read(cache / "complete.json")
    spec = policy_spec(cache, TASK, "vision", 0)
    require(spec["config_sha256"] == LEGACY_CONFIG and meta["official"] == REV and
            meta["source"] == spec["source"] and meta["spec"] == protocol(root),
            "legacy config, dependencies or split changed")
    cfg = dict(spec["config"], condition_dim=job["cond_dim"], indices=job["indices"],
               schema=schema, variant="native", optimizer="AdamW fused", weight_decay=.01,
               warmup=250, cosine_floor=.05, clip_grad_norm=1., precision="bf16 autocast",
               generators=[1000, 2000, 3000], order=shared.ORDER)
    return dict(spec, config=cfg, config_sha256=digest(cfg), campaign_sha256=digest(job),
                split_names={k: meta["spec"][k] for k in ("train", "val")},
                adapter={k: checksum(Path(__file__).with_name(k)) for k in
                         ("campaign_shared.py", "uni_state_load.py", "uni_state_train.py")})


def check_encoders(spec, tok=TOK):
    require(checksum(tok) == spec["tok"] and jepa_sha() == spec["jepa"],
            "different frozen encoders")


def array_sha(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def cache_rows(root, features=False):
    """Only the two pinned splits. Reconstruct all labels from original raw q."""
    import h5py
    cache = root / "cache" / TASK
    require(checksum(cache / "complete.json") == CACHE_SHA, "unrecognized cache")
    meta = read(cache / "complete.json")
    data = meta["spec"]
    require(len(data["train"]) == 16 and len(data["val"]) == 2, "wrong split sizes")
    for name, sha in meta["files"].items():
        require(checksum(cache / name) == sha, f"changed cached file {name}")
    columns = ["cond", "target"] + (["touch", "video"] if features else [])
    rows, ids, sizes = [], [], {}
    for name in data["train"] + data["val"]:
        record = data["files"][name]
        path = root / "data" / record["file"]
        require(checksum(path) == record["sha256"], f"changed raw file {name}")
        with h5py.File(path, "r") as f:
            q = f["embodiment/joint"][:]
            require(q.shape == (len(q), 9) and np.all(np.diff(f["step"][:]) == 2),
                    "wrong joint or clock contract")
        c, y = native_windows(*aligned(q[:, :8].astype("f")))
        with np.load(cache / (name + ".npz")) as z:
            row = {k: z[k] for k in columns}
        np.testing.assert_array_equal(row["cond"], c)
        np.testing.assert_array_equal(row["target"], y)
        if features:
            require(row["touch"].shape == (len(c), 16, 512) and
                    row["video"].shape == (len(c), 64, 1024) and
                    all(np.isfinite(x).all() for x in row.values()), "bad feature cache")
        rows.append(row)
        ids.extend((record["seed"], i) for i in range(len(c)))
        sizes[name] = len(c)
    require(sum(sizes[k] for k in data["train"]) == N_TRAIN and
            len(ids) == N_TRAIN + N_VAL and len(set(ids)) == len(ids), "window count or ID")
    return dict(ids=np.array(ids, dtype="<i8"), sizes=sizes,
                **{k: np.concatenate([r[k] for r in rows]) for k in columns})


def selected_stats(raw, targets, n, schema):
    contract(schema)
    c = shared.select_condition(raw, schema)
    return c, statistics(c[:n], targets[:n])


def adapt(rows, schema, device):
    """Reuse original target normalization, frozen tokens, probes and validation draws."""
    n = N_TRAIN
    raw, y, ids = rows["cond"], rows["target"], rows["ids"][n:]
    c, stats = selected_stats(raw, y, n, schema)
    norm = {k: torch.as_tensor(v, device=device) for k, v in stats.items()}
    eps = torch.stack([torch.stack([noise(s, TASK, *key) for key in ids])
                       for s in range(DRAWS)]).to(device)
    x = (torch.as_tensor(c, device=device) - norm["cm"]) / norm["cs"]
    for t in (0, 8, 16):
        r = torch.as_tensor(raw[n+t:n+t+1], device=device)
        require(torch.equal(x[n+t:n+t+1], shared.standardize(r, norm, schema)),
                "online/offline normalization mismatch")
    return dict(n=n, ref=dict(ids=ids, target=y[n:], **probes(c, y, n)), norm=norm,
                c=x, y=(torch.as_tensor(y[:n], device=device) - norm["ym"]) / norm["ys"],
                eps=eps, video=torch.as_tensor(rows["video"], device=device),
                touch=torch.as_tensor(rows["touch"], device=device))


def cache_index(rows, schema):
    c = shared.select_condition(rows["cond"], schema)
    return dict(windows=rows["sizes"], ids_sha256=array_sha(rows["ids"]),
                raw_sha256=array_sha(rows["cond"]), selected_sha256=array_sha(c),
                target_sha256=array_sha(rows["target"]))


def params(schema):
    return 23149577 - (32 - WIDTH[schema]) * 512


def model_for(schema, device):
    width = contract(schema)["cond_dim"]
    model = build_readout("vision", width, device)
    require(model["casr"].fusion == "vision" and
            model["net"].cond_embed.in_features == width and
            sum(v.numel() for v in model.parameters()) == params(schema), "incorrect factory")
    return model


def check_receipt(folder, schema, checkpoint_sha256):
    contract(schema)
    done = read(folder / "completed.json")
    require(re.fullmatch("[0-9a-f]{64}", checkpoint_sha256 or "") and
            done["sha256"]["policy.pt"] == checkpoint_sha256, "wrong checkpoint SHA-256")
    require(done["order"] == shared.ORDER and done["schema"] == schema and
            done["steps"] == STEPS and set(done["sha256"]) == ARTIFACTS,
            "incomplete or mismatched training receipt")
    for name, sha in done["sha256"].items():
        require(checksum(folder / name) == sha, f"changed candidate {name}")
    progress = [json.loads(x) for x in (folder / "progress.jsonl").read_text().splitlines()]
    require([r["step"] for r in progress] == list(range(500, STEPS+1, 500)) and
            all(np.isfinite(r["loss"]) and r["loss"] >= 0 for r in progress) and
            np.all(np.diff([0.] + [r["seconds"] for r in progress]) > 0) and
            done["seconds"] >= progress[-1]["seconds"], "invalid training log")
    return done


def check_norm(norm, stats):
    require(set(norm) == set(stats) == {"cm", "cs", "ym", "ys"}, "missing statistics")
    for k, ref in stats.items():
        v = norm[k]
        require(v.dtype == torch.float32 and torch.isfinite(v).all().item() and
                torch.equal(v.cpu(), torch.from_numpy(ref)), f"wrong train-only {k}")


def load_candidate(root: Path, folder: Path, schema: str, checkpoint_sha256: str, device):
    """Return a single strict Vision FM model and checkpoint statistics for the worker."""
    check_receipt(folder, schema, checkpoint_sha256)
    spec = candidate_spec(root, schema)
    if torch.device(device).type == "cuda":
        check_encoders(spec)
    plan = read(folder / "manifest.json")
    require(digest({k: plan[k] for k in spec}) == digest(spec) and
            (plan["train"], plan["val"], plan["params"]) == (N_TRAIN, N_VAL, params(schema))
            and re.fullmatch("[0-9a-f]{40}", plan["git"]), "candidate manifest mismatch")
    rows = cache_rows(root)
    require(plan["index"] == cache_index(rows, schema), "cache index mismatch")
    ck = torch.load(folder / "policy.pt", map_location="cpu", weights_only=True)
    require(digest(ck["spec"]) == digest(spec), "checkpoint configuration mismatch")
    _, stats = selected_stats(rows["cond"], rows["target"], N_TRAIN, schema)
    check_norm(ck["norm"], stats)
    model = model_for(schema, device)
    require(all(torch.isfinite(v).all().item() and v.dtype == torch.float32
                for v in ck["state"].values()), "invalid model tensor")
    model.load_state_dict(ck["state"], strict=True)
    return model.eval(), {k: v.to(device) for k, v in ck["norm"].items()}
