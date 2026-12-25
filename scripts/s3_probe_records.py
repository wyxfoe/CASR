"""Read and authenticate S3 probe records on either host. No forward passes."""
from __future__ import annotations

import re

import numpy as np

from campaign_shared import digest
from campaign_shared_plan import read, sha, write
from eval_univtac import policy_block
from fm_vision_probe import physical
from s3_campaign_contract import SCENES, require, validate, vision_job
from s3_probe_inputs import INPUT_SHA, RUN_ID
from train_tacmind import noise
from uni_eval_verify import check_integrator, check_route
from uni_state_load import array_sha
from univtac_data import TASK
from verify_fm_campaign import read_npz

STAGES = {"vision0": ("vision", range(1)), "vision-rest": ("vision", range(1, 32)),
          "parallel": ("parallel", range(32)), "query": ("query", range(32))}
PRIOR = {"vision0": (), "vision-rest": ("vision0",),
         "parallel": ("vision0", "vision-rest"), "query": ("vision0", "vision-rest")}


def keys(stage):
    mode, draws = STAGES[stage]
    return [(mode, s, d) for s in SCENES for d in draws]


def name(key):
    mode, scene, draw = key
    return f"{mode}_{scene}_{draw:02d}"


def check_job(stage, job):
    if STAGES[stage][0] == "vision":
        require(job == vision_job(), "only the original S3 Vision job is permitted")
    else:
        validate(job)
        require(job["mode"] == stage and job["run_id"] == RUN_ID, "wrong S3 mode or run")


def feature_evidence(source_sha, rows, meta):
    return dict(run_id=RUN_ID, source_sha=source_sha, inputs_sha256=INPUT_SHA,
                tok=meta["tok"], jepa=meta["jepa"], sensor_sha256=meta["files"]["sensor.npz"],
                equality="array_equal", observations=list(rows.values()))


def identity(key, stage_info, obs):
    mode, scene, draw = key
    return dict(run_id=RUN_ID, mode=mode, scene=scene, draw=draw, t=0,
                stage_sha256=digest(stage_info), weights_sha256=stage_info["job"]["checkpoint_sha256"],
                observation_sha256=digest(obs), packet_sha256=obs["packet_sha256"],
                eps_sha256=array_sha(noise(draw, TASK, scene, 0).numpy()))


def replay_errors(result, packet):
    errors = {}
    for field in ("physical", "prefix"):
        diff = abs(result[field].astype(float) - packet[field])
        errors[field + "_arm_max_mrad"] = float(diff[:, :7].max() * 1000)
        errors[field + "_f1_max_um"] = float(diff[:, 7].max() * 1e6)
    return errors


def check_result(key, result, packet, norm, gate):
    """Reconstruct every midpoint, the 20 route observations, and the command conversion."""
    mode, scene, draw = key
    require(all(v.dtype == np.float32 and np.isfinite(v).all() for v in result.values()),
            "nonfinite or mistyped probe output")
    np.testing.assert_array_equal(result["x"], packet["x"])
    np.testing.assert_array_equal(result["eps"], noise(draw, TASK, scene, 0).numpy()[None])
    if draw == 0:
        np.testing.assert_array_equal(result["eps"], packet["eps"])
    check_integrator(result)
    check_route(result, mode, gate)
    np.testing.assert_array_equal(result["output"], result["output_z"] * norm["ys"] + norm["ym"])
    np.testing.assert_array_equal(physical(result["output"]), result["physical"])
    _, prefix = policy_block({"target": result["physical"]}, mode)
    np.testing.assert_array_equal(prefix, result["prefix"])
    errors = {}
    if mode == "vision" and draw == 0:
        errors = replay_errors(result, packet)
        for field in ("physical", "prefix", "output_z", "output"):
            np.testing.assert_array_equal(result[field], packet[field], err_msg=f"{scene} {field} {errors}")
    return errors


def key_path(out, key):
    return out / "blocks" / name(key)


def claim(out, key, info, obs):
    """A permanent per-key reservation precedes the one allowed integration."""
    path = key_path(out, key)
    path.mkdir(parents=True, exist_ok=False)
    write(path / "claim.json", identity(key, info, obs))
    return path


def receipt(path, key, info, obs, result, errors):
    expected = identity(key, info, obs)
    require(read(path / "claim.json") == expected, "wrong probe reservation")
    require(array_sha(result["eps"]) == expected["eps_sha256"], "unexpected noise")
    return dict(**expected, result_sha256=sha(path / "result.npz"), replay=errors,
                physical_sha256=array_sha(result["physical"]), prefix_sha256=array_sha(result["prefix"]))


def verify_key(out, key, info, data):
    proof, packets, rows = data
    path = key_path(out, key)
    require((path / "receipt.json").is_file(), f"unresolved reserved key {name(key)}, inspect original attempt")
    record = read(path / "receipt.json")
    require(record["result_sha256"] == sha(path / "result.npz"), "changed prediction file")
    result = read_npz(path / "result.npz")
    norm = {k: np.asarray(v, dtype="f") for k, v in proof["norm"].items()}
    gate = np.asarray(info["tac_gate"], dtype="f")
    errors = check_result(key, result, packets[key[1]], norm, gate)
    require(record == receipt(path, key, info, rows[key[1]], result, errors), "invalid prediction receipt")
    return result, record


def check_info(info, stage, source_sha, features):
    check_job(stage, info["job"])
    require(re.fullmatch("[0-9a-f]{40}", source_sha) and info["source_sha"] == source_sha
            and info["stage"] == stage and info["run_id"] == RUN_ID and info["inputs_sha256"] == INPUT_SHA
            and info["features_sha256"] == digest(features) and info["keys"] == list(map(name, keys(stage)))
            and info["precision"] == "high" and info["device"] == "NVIDIA H200"
            and info["torch"] == "2.7.0+cu126" and info["cuda"] == "12.6"
            and len(info["tac_gate"]) == 1 and np.isfinite(info["tac_gate"]).all(), "wrong probe manifest")


def stage_summary(out, stage, info, records):
    require(list(records) == info["keys"], "incomplete stage")
    maxima = {}
    if stage == "vision0":
        for field in next(iter(records.values()))["replay"]:
            maxima[field] = max(r["replay"][field] for r in records.values())
        require(len(maxima) == 4 and not any(maxima.values()), "Vision must reproduce exactly")
    return dict(run_id=RUN_ID, stage=stage, source_sha=info["source_sha"], count=len(records),
                start_sha256=sha(out / f"{stage}.start.json"), replay_max=maxima,
                receipts={k: sha(out / "blocks" / k / "receipt.json") for k in records})


def verify_stage(out, stage, source_sha, features, data):
    path = out / f"{stage}.complete.json"
    require(path.is_file(), "required completed stage " + stage)
    info = read(out / f"{stage}.start.json")
    check_info(info, stage, source_sha, features)
    records = {}
    for key in keys(stage):
        _, records[name(key)] = verify_key(out, key, info, data)
    require(read(path) == stage_summary(out, stage, info, records), "stage receipt mismatch")
    return info, records
