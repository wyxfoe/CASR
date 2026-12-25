"""Strict S3-only training provenance and the shared deployment loader."""
from __future__ import annotations

import random
import sys
from pathlib import Path

import numpy as np
import torch

if __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

import s3_campaign_contract as contract
import s3_train_reference as ref
import uni_state_load as legacy
from campaign_shared import ORDER, digest
from openvitac_readout import build_readout
from tacmind_rollout import checksum, read, require
from train_univtac import REV, TASK, policy_spec, protocol
from uni_eval_worker import check_model
from uni_state_load import N_TRAIN, N_VAL, array_sha, cache_index, cache_rows, check_norm
from uni_state_train import initialization

PARAMS = 23_137_289
TIMES = (0, 8, 16)
MODES = ("parallel", "query")


def training_spec(root: Path, job: dict) -> dict:
    """Use the actual controller settings from S3, keeping the job hash separate."""
    job = contract.validate(job, training=True)
    cache = root / "cache" / TASK
    require(checksum(cache / "complete.json") == contract.CACHE, "wrong S3 feature cache")
    meta = read(cache / "complete.json")
    source = policy_spec(cache, TASK, job["mode"], 0)
    require(meta["official"] == REV and meta["spec"] == protocol(root)
            and meta["source"] == source["source"], "changed data, split or forward dependencies")
    cfg = dict(source["config"], condition_dim=8, indices=list(range(8)), schema="S3",
               variant="native", optimizer="AdamW fused", weight_decay=.01, warmup=250,
               cosine_floor=.05, clip_grad_norm=1., precision="bf16 autocast",
               generators=[1000, 2000, 3000], order=ORDER)
    require(digest(dict(cfg, mode="vision")) == ref.VISION_CONFIG_SHA256,
            "training settings differ from historical S3")
    adapter = {k: checksum(Path(__file__).with_name(k)) for k in (
        "campaign_shared.py", "uni_state_load.py", "uni_state_train.py", "uni_eval_worker.py",
        "s3_train_load.py", "s3_train_reference.py", "s3_train_run.py")}
    return dict(source, config=cfg, config_sha256=job["config_sha256"],
                policy_config_sha256=digest(cfg), job=job, adapter=adapter,
                split_names={k: meta["spec"][k] for k in ("train", "val")},
                reference_manifest_sha256=ref.MANIFEST_SHA256)


def checked_index(rows):
    index = cache_index(rows, "S3")
    require(digest(index) == ref.INDEX_SHA256, "S3 sample, label or order mismatch")
    return index


def checked_stats(rows):
    # cache_rows already reconstructed all 580 raw vectors and q[t+1:t+17] from HDF5.
    # The first finger is a fraction at this point. Never divide it a second time.
    raw = rows["cond"][:N_TRAIN]
    selected = legacy.shared.select_condition(raw, "S3")
    np.testing.assert_array_equal(selected, raw[:, :8])
    stats = legacy.statistics(selected, rows["target"][:N_TRAIN])
    require({k: array_sha(v) for k, v in stats.items()} == ref.NORM_SHA256,
            "train-only statistics differ from historical S3")
    return stats


def model_for(mode, device):
    require(mode in MODES, "only S3 Parallel or Query may be built for training")
    model = build_readout(mode, 8, device)
    layer = model["casr"]
    require(layer.fusion == mode and layer.uses_tactile_query == (mode == "query")
            and layer.uses_tactile_residual == (mode == "parallel")
            and model["net"].cond_embed.in_features == 8
            and len(model["net"].transformer_blocks) == 4
            and sum(x.numel() for x in model.parameters()) == PARAMS, "wrong S3 factory")
    return model


def check_initial(values):
    changed = sorted(k for k in set(values) | set(ref.INITIAL_SHA256)
                     if values.get(k) != ref.INITIAL_SHA256.get(k))
    require(len(values) == 102 and not changed, f"wrong S3 initialization: {changed}")


def seeded_model(mode, device):
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    model = model_for(mode, device)
    values = initialization(model)
    check_initial(values)
    return model, values


def check_updates(counts, mode):
    expected = {k: 0 if mode == "query" and k == "casr.tac_gate" else 8000
                for k in ref.INITIAL_SHA256}
    require(digest(counts) == digest(expected), "unexpected optimizer participation")


def check_routes(rows, mode):
    require(mode in contract.MODES and [r["t"] for r in rows] == list(TIMES),
            "missing validation routes")
    for r in rows:
        require((r["seed"], r["calls"], r["prefix"]) == (83, 20, 8)
                and r["mode"] == mode, "wrong validation key")
        for key, active in (("query_delta_l2", mode == "query"),
                            ("direct_l2", mode == "parallel"), ("casr_l2", True),
                            ("query_sum_error", False)):
            x = np.asarray(r[key])
            require(x.shape == (20,) and np.isfinite(x).all() and
                    (np.all(x > 0) if active else np.all(x == 0)), "wrong S3 route " + key)


def receipt(folder, job, done):
    return dict(run_id=job["run_id"], job_id=job["job_id"], schema="S3", mode=job["mode"],
                variant="native", cond_dim=8, seed=0, step=8000, git_sha=job["source_sha"],
                config_sha256=job["config_sha256"], weights_sha256=done["sha256"]["policy.pt"],
                completed_sha256=checksum(folder / "completed.json"), sha256=done["sha256"],
                params=PARAMS, train=N_TRAIN, val=N_VAL, order=ORDER, seconds=done["seconds"],
                initial_sha256=digest(ref.INITIAL_SHA256), norm_sha256=ref.NORM_SHA256)


def load_s3(root: Path, folder: Path, job: dict, device):
    """Load one explicitly named model. Never resolve a candidate by mode or directory."""
    root, folder = Path(root), Path(folder)
    if job["mode"] == "vision":
        require(digest(job) == digest(contract.vision_job()), "wrong historical Vision job")
        require(checksum(folder / "completed.json") == ref.COMPLETED_SHA256,
                "changed historical Vision receipt")
        model, norm = legacy.load_candidate(root, folder, "S3", contract.VISION, device)
    else:
        verified = contract.verify_receipt(folder, job)
        train = contract.train_spec(job["run_id"], job["job_id"], job["train_sha"])
        done = legacy.check_receipt(folder, "S3", job["checkpoint_sha256"])
        require(digest(verified) == digest(receipt(folder, train, done))
                and digest(done["job"]) == digest(train) and np.isfinite(done["seconds"]),
                "inconsistent S3 training receipt")
        check_routes(done["validation"], train["mode"])
        spec = training_spec(root, train)
        if torch.device(device).type == "cuda":
            legacy.check_encoders(spec)
        plan = read(folder / "manifest.json")
        require(digest({k: plan[k] for k in spec}) == digest(spec)
                and (plan["git"], plan["params"], plan["train"], plan["val"]) ==
                (train["source_sha"], PARAMS, N_TRAIN, N_VAL), "wrong S3 manifest")
        check_initial(plan["initial_sha256"])
        require("H200" in plan["device"] and plan["gpu_uuid"]
                and plan["visible"] == "GPU-" + plan["gpu_uuid"] and plan["pid"] > 0,
                "wrong S3 trainer identity")
        rows = cache_rows(root)
        require(plan["index"] == checked_index(rows), "changed window manifest")
        ck = torch.load(folder / "policy.pt", map_location="cpu", weights_only=True)
        require(digest(ck["spec"]) == digest(spec) and ck["step"] == 8000
                and ck["order"] == ORDER, "checkpoint mode or training identity mismatch")
        check_norm(ck["norm"], checked_stats(rows))
        check_updates(ck["optimizer_steps"], train["mode"])
        state = ck["state"]
        require(all(v.dtype == torch.float32 and torch.isfinite(v).all().item()
                    for v in state.values()), "nonfinite or non-FP32 S3 weights")
        # The Query gate never participates in the graph. AdamW skips it entirely.
        if train["mode"] == "query":
            require(array_sha(state["casr.tac_gate"].numpy()) == ref.INITIAL_SHA256["casr.tac_gate"],
                    "Query contains an updated direct residual gate")
        model = model_for(train["mode"], device)
        model.load_state_dict(state, strict=True)
        model.eval()
        norm = {k: v.to(device) for k, v in ck["norm"].items()}
    check_model(model, norm, job)
    return model, norm
