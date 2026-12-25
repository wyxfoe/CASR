"""Master-only H200 entry for the four fixed S3 initial-state probe stages."""
from __future__ import annotations

import argparse
import fcntl
from pathlib import Path
import re

import numpy as np
import torch

from campaign_shared import digest
from campaign_shared_plan import read, sha, write
from eval_univtac import policy_block
from fm_vision_probe import host, integrate
from s3_campaign_contract import CACHE, read_job, require, verify_receipt, vision_job
from s3_probe_inputs import INPUT_SHA, RUN_ID, original_inputs, raw_condition
from s3_probe_records import (PRIOR, STAGES, check_info, check_job, check_result, claim,
                              feature_evidence, key_path, keys, name, receipt, stage_summary,
                              verify_key, verify_stage)
from tacmind_features import calibrate, encoders, tactile_tokens, visual_tokens
from train_openvitac_native import TOK
from train_tacmind import noise, readout
from uni_eval_worker import Route, check_model, conditions
from uni_state_load import check_encoders
from univtac_data import TASK


def verify_features(cache, meta, packets, device):
    """Only frozen encoders. Prove equality before allowing any policy computation."""
    check_encoders(meta)
    calibration = cache / "sensor.npz"
    require(sha(calibration) == meta["files"]["sensor.npz"], "wrong tactile calibration")
    vm, ae = encoders(TOK, device)
    with np.load(calibration) as f:
        calibrate(ae, f["rest"], f["scale"])
    compare_features(vm, ae, packets, device)


@torch.inference_mode()
def compare_features(vm, ae, packets, device):
    for scene, a in packets.items():
        rgb = torch.as_tensor(a["rgb"], device=device).permute(0, 1, 4, 2, 3)
        touch = torch.as_tensor(a["touch"], device=device)
        vis = visual_tokens(vm, rgb, np.arange(4)[None])
        tact = tactile_tokens(ae, touch, np.arange(32)[None])
        for k, v in (("vis", vis), ("tact", tact)):
            np.testing.assert_array_equal(host(v), a[k], err_msg=f"{scene} {k}")
        print("FEATURES_EXACT", scene, flush=True)


@torch.inference_mode()
def predict(model, norm, key, packet):
    """Single original readout and integration. No labels, metadata or archived actions enter the flow."""
    mode, scene, draw = key
    dev = norm["cm"].device
    raw = torch.as_tensor(raw_condition(packet), device=dev)
    x0, x, effective = conditions(raw, norm, "S3")
    for v, field in ((raw, "condition"), (effective, "effective"), (x0, "x_native"), (x, "x")):
        np.testing.assert_array_equal(host(v), packet[field])
    vis = torch.as_tensor(packet["vis"], device=dev)
    tact = torch.as_tensor(packet["tact"], device=dev)
    flow = readout(model, tact.float(), vis)
    eps = noise(draw, TASK, scene, 0).to(dev)[None]
    if draw == 0:
        np.testing.assert_array_equal(host(eps), packet["eps"])
    with Route(model, x) as route:
        result = integrate(flow, x, eps, norm, track=True)
    _, prefix = policy_block({"target": result["physical"]}, mode)
    return dict(x=host(x), eps=host(eps), prefix=prefix, **route.record(), **result)


def stage_job(stage, job_path, folder, proof):
    if STAGES[stage][0] == "vision":
        require(job_path is None, "Vision has a fixed historical job")
        job = vision_job()
        require(sha(folder / "completed.json") == proof["completed"]
                and sha(folder / "policy.pt") == job["checkpoint_sha256"], "wrong Vision folder")
    else:
        require(job_path is not None, "evaluation job required")
        job = read_job(job_path)
        check_job(stage, job)
        verify_receipt(folder, job)
    return job


def prepare(args, data, device):
    from s3_train_load import load_s3

    out, stage, rev = args.out, args.stage, args.source_sha
    proof, packets, rows = data
    job = stage_job(stage, args.job, args.folder, proof)
    cache = args.root / "cache" / TASK
    require(sha(cache / "complete.json") == CACHE, "wrong unidev01 cache")
    meta = read(cache / "complete.json")
    features = feature_evidence(rev, rows, meta)
    stamp = out / "features.json"
    if stage == "vision0" and not stamp.exists():
        verify_features(cache, meta, packets, device)
        write(stamp, features)
    require(stamp.is_file() and read(stamp) == features, "missing or changed exact feature check")
    for previous in PRIOR[stage]:
        verify_stage(out, previous, rev, features, data)
    model, norm = load_s3(args.root, args.folder, job, device)
    check_model(model, norm, job)
    require(sum(v.numel() for v in model.parameters()) == proof["params"], "unexpected parameter count")
    for k, v in proof["norm"].items():
        np.testing.assert_array_equal(host(norm[k]), np.asarray(v, dtype="f"), err_msg=k)
    info = dict(stage=stage, run_id=RUN_ID, source_sha=rev, job=job, inputs_sha256=INPUT_SHA,
                features_sha256=digest(features), tac_gate=host(model["casr"].tac_gate).tolist(),
                train_receipt_sha256=sha(args.folder / ("completed.json" if job["mode"] == "vision"
                                                        else "train_verified.json")),
                device=torch.cuda.get_device_name(0), precision=torch.get_float32_matmul_precision(),
                torch=str(torch.__version__), cuda=torch.version.cuda, keys=list(map(name, keys(stage))))
    check_info(info, stage, rev, features)
    start = out / f"{stage}.start.json"
    if start.exists():
        require(read(start) == info, "changed stage identity")
    else:
        write(start, info)
    return model, norm, info


def run(args):
    out, stage = args.out, args.stage
    require(re.fullmatch("[0-9a-f]{40}", args.source_sha), "expected frozen probe Git SHA")
    data = original_inputs(args.inputs)
    proof, packets, rows = data
    out.mkdir(parents=True, exist_ok=True)
    with (out / f".{stage}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        done = out / f"{stage}.complete.json"
        require(not done.exists(), f"duplicate completed stage {stage}")
        for prior in PRIOR[stage]:
            require((out / f"{prior}.complete.json").is_file(), "missing prior stage " + prior)
        require(torch.cuda.device_count() == 1, "one assigned H200 required")
        torch.set_num_threads(3)
        torch.set_float32_matmul_precision("high")
        require(torch.cuda.get_device_name(0) == proof["device"] and torch.version.cuda == proof["cuda"]
                and str(torch.__version__) == proof["torch"], "wrong Vision replay environment")
        model, norm, info = prepare(args, data, torch.device("cuda:0"))
        norm_np = {k: host(v) for k, v in norm.items()}
        gate = host(model["casr"].tac_gate)
        records = {}
        # Inspect every existing reservation before adding any new one. A gap in a
        # seal is ambiguous and needs manual inspection, never a second forward.
        for key in keys(stage):
            if key_path(out, key).exists():
                _, records[name(key)] = verify_key(out, key, info, data)
        for key in keys(stage):
            if name(key) in records:
                print("VERIFIED_EXISTING", name(key), flush=True)
                continue
            _, scene, _ = key
            path = claim(out, key, info, rows[scene])
            print("RESERVED", name(key), flush=True)
            result = predict(model, norm, key, packets[scene])
            with (path / "result.npz").open("xb") as f:
                np.savez(f, **result)
            errors = check_result(key, result, packets[scene], norm_np, gate)
            record = receipt(path, key, info, rows[scene], result, errors)
            write(path / "receipt.json", record)
            print("SEALED", name(key), record["result_sha256"], errors, flush=True)
        records = {name(k): verify_key(out, k, info, data)[1] for k in keys(stage)}
        summary = stage_summary(out, stage, info, records)
        write(done, summary)
        print("PROBE_COMPLETE", stage, len(records), sha(done), summary["replay_max"], flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", choices=STAGES, required=True)
    for arg in ("root", "inputs", "folder", "out"):
        p.add_argument("--" + arg, type=Path, required=True)
    p.add_argument("--source-sha", required=True, help="same frozen probe revision for all four stages")
    p.add_argument("--job", type=Path, help="new mode evaluation job only")
    run(p.parse_args())


if __name__ == "__main__":
    main()
