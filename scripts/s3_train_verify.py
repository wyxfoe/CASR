"""Read-only CPU audit of sealed S3 training artifacts, logs, labels and validation."""
from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import sys
import tarfile

import h5py
import numpy as np
import torch

if __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

import s3_campaign_contract as contract
import s3_train_reference as reference
from campaign_shared import ORDER, digest
from campaign_shared_plan import read, sha
from s3_train_load import (N_TRAIN, PARAMS, checked_index, checked_stats, load_s3,
                           seeded_model)
from s3_train_run import validation_routes
from tacmind_rollout import require
from train_univtac import TASK, protocol
from uni_state_conditions import train_prefixes
from uni_state_load import (adapt, array_sha, cache_rows, candidate_spec, check_encoders,
                            check_norm)
from uni_state_verify import check_exports, check_windows


def verified_data(evidence):
    root = evidence / "runs" / contract.OLD_RUN / "b/unidev01"
    spec = candidate_spec(root, "S3")
    check_encoders(spec, evidence / "runs/tactile_ae_v3.pt")
    rows = cache_rows(root, features=True)
    b = adapt(rows, "S3", "cpu")
    check_norm(b["norm"], checked_stats(rows))
    source = protocol(root)
    # Independently rebuild the current state and every future label without sim_state.
    start = 0
    for name in source["train"] + source["val"]:
        item = source["files"][name]
        with h5py.File(root / "data" / item["file"], "r") as h:
            q = h["embodiment/joint"][:, :8].astype("f")
        t = np.arange(len(q) - 16)
        section = slice(start, start + len(t))
        np.testing.assert_array_equal(rows["ids"][section], np.column_stack((t*0+item["seed"], t)))
        raw = rows["cond"][section, :8]
        future = rows["target"][section]
        np.testing.assert_array_equal(raw[:, :7], q[t, :7])
        np.testing.assert_allclose(raw[:, 7] * .04, q[t, 7], atol=1e-8, rtol=0)
        truth = q[t[:, None] + np.arange(1, 17)]
        np.testing.assert_array_equal(future[:, :, :7], truth[:, :, :7])
        np.testing.assert_allclose(future[:, :, 7] * .04, truth[:, :, 7], atol=1e-8, rtol=0)
        start += len(t)
    require(start == 580, "missing samples")
    demos = list(train_prefixes(root, rows["ids"][:N_TRAIN]))
    classes = {}
    for name in ("plain", "rough"):
        counts = [r["origins"] for r in demos if r["choice"] == name]
        classes[name] = [len(counts), sum(counts)]
    require(classes == {"plain": [11, 353], "rough": [5, 162]}, "unexpected training distribution")
    audit = dict(cache=spec["cache"], split=spec["split"], split_names=spec["split_names"],
                 index=checked_index(rows), train_episodes_windows=classes,
                 normalizer={k: v.tolist() for k, v in b["norm"].items()},
                 windows=check_windows(root, rows, "S3", b),
                 validation_noise_sha256=array_sha(b["eps"].numpy()))
    return root, rows, b, audit


def training_job(run, mode):
    """Bind the requested new job to the immutable plan before inspecting any model."""
    o = run / "orchestrator"
    lock = read(o / "protocol_lock.json")
    require(lock == {n: sha(run / n) for n in ("protocol.json", "plan.json")}, "changed protocol")
    p, plan, pin = read(run / "protocol.json"), read(run / "plan.json"), read(o / "train_pin.json")
    require(pin["phase"] == "train" and pin["run_id"] == p["run_id"] == run.name
            and p["base_git"] == contract.BASE and p["train_git"] == pin["git"]
            and p["plan_digest"] == digest(plan) and p["cache"] == contract.CACHE
            and p["initialization"] == digest(reference.INITIAL_SHA256)
            and p["reference_manifest"] == reference.MANIFEST_SHA256
            and p["params"] == PARAMS and digest(p["index"]) == reference.INDEX_SHA256,
            "different S3 protocol or revision")
    jobs = [contract.train_spec(run.name, j, pin["git"]) for j in contract.JOBS]
    require(digest(plan["train"]) == digest(jobs), "missing, extra or duplicated train job")
    job, = [j for j in jobs if j["mode"] == mode]
    require(p["configs"][job["job_id"]] == job["config_sha256"], "changed campaign configuration")
    return job, pin


def verify_transfer(batch, parent, job, plan, archive):
    """Cross-check published files against the remote SHA list and process evidence."""
    key = "train_" + job["job_id"]
    slot = batch / "orchestrator/jobs" / key / "01"
    remote = slot / "train"
    meta = remote / "meta"
    deploy, returned = read(slot / "deployment.json"), read(slot / "returned.json")
    peer, = read(slot / "received.json")
    transfer = read(parent / "train_transfer.json")
    require(transfer["job"] == deploy and transfer["receipts"] == [peer]
            and Path(transfer["slot"]).parts[-4:] == slot.parts[-4:]
            and (deploy["job"], deploy["run"], deploy["attempt"], deploy["candidate"]) ==
            (key, batch.name, "01", "01") and returned["ok"] is True,
            "wrong training transfer")
    ident = [job["source_sha"], archive, plan["visible"], sha(slot / "job.json"), "train", "01"]
    require((meta / "identity").read_text().split() == ident and deploy["archive"] == archive
            and deploy["revision"] == job["source_sha"] == plan["git"] == peer["rev"]
            and deploy["spec_sha256"] == sha(slot / "job.json") == sha(remote / "job.json")
            and digest(read(slot / "job.json")) == digest(job), "wrong training identity")
    process = read(meta / "process.json")
    end = (meta / "ended").read_text().strip()
    require(peer == dict(**process, side="train", exit_code=0, manifest=sha(slot / "train.sha256"),
                         end=end) and plan["pid"] == peer["pid"]
            and deploy["sides"] == {"train": peer["uuid"]}
            and peer["uuid"] == peer["visible"] == plan["visible"] == "GPU-" + plan["gpu_uuid"]
            and all((meta / k).read_text().strip() == "0" for k in ("exit_code", "python.rc")),
            "wrong process, device or exit code")
    argv = peer["argv"]
    entry = "uni_state_train.py" if job["mode"] == "vision" else "s3_train_run.py"
    require(argv[2].endswith(f"/{batch.name}/sources/{archive}/scripts/{entry}")
            and argv[3] == "--root" and argv[4].endswith("/unidev01") and argv[5] == "--out"
            and argv[6].endswith(f"/{batch.name}/jobs/{key}/01/train")
            and argv[7:] == (["--schema", "S3"] if job["mode"] == "vision" else
                            ["--job", str(Path(argv[6]).with_name("job.json"))]),
            "wrong trainer command")
    index = {}
    for line in (slot / "train.sha256").read_text().splitlines():
        expected, rel = line.split("  ./", 1)
        require(not Path(rel).is_absolute() and ".." not in Path(rel).parts and rel not in index
                and sha(remote / rel) == expected, "duplicate or changed transfer file")
        index[rel] = expected
    require(set(index) == {str(f.relative_to(remote)) for f in remote.rglob("*") if f.is_file()},
            "incomplete transfer manifest")
    local = parent / "train"
    require({f.name: sha(f) for f in local.iterdir() if f.is_file()} ==
            {k[6:]: v for k, v in index.items() if k.startswith("train/")}, "published copy differs")
    package = batch / "orchestrator/archives" / plan["git"] / "source.tar"
    require(sha(package) == archive, "changed source archive")
    with tarfile.open(package) as tar:
        for name, expected in plan["adapter"].items():
            source = tar.extractfile("scripts/" + name)
            require(hashlib.sha256(source.read()).hexdigest() == expected, "changed adapter " + name)
    started = datetime.fromisoformat(peer["start"])
    elapsed = (datetime.fromisoformat(end.replace("Z", "+00:00")) - started).total_seconds()
    require(elapsed > 0, "inverted training time")
    return meta, dict(archive_sha256=archive, transfer_sha256=peer["manifest"],
                      files=len(index), log_sha256=sha(meta / "train.log"), exit_code=0,
                      start=peer["start"], end=end, process_seconds=elapsed, gpu=peer["uuid"],
                      pid=peer["pid"])


def verify_log(meta, folder, plan, mode, metrics):
    prefix = f"{TASK} {mode} S3 "
    lines = (meta / "train.log").read_text().splitlines()
    start = f'START {prefix}{plan["git"]} {plan["pid"]} {plan["gpu_uuid"]}'
    result = f'RESULT {prefix}{sha(folder / "policy.pt")} {metrics}'
    progress = (folder / "progress.jsonl").read_text().splitlines()
    expected = [start, *(prefix + s for s in progress), result]
    require([s for s in lines if s.startswith(("START ", TASK+" ", "RESULT "))] == expected,
            "stdout or progress mismatch")
    return [json.loads(line) for line in progress]


def rmse(predictions, target):
    require(predictions.shape == (4, 65, 16, 8) and target.shape == (65, 16, 8)
            and np.isfinite(predictions).all() and np.isfinite(target).all(), "bad validation arrays")
    err2 = (predictions.astype("d") - target[None]) ** 2
    results = {}
    for k, label in ((1, "t1"), (8, "first8"), (16, "chunk")):
        results["arm_" + label + "_mrad"] = float(np.sqrt(err2[:, :, :k, :7].mean()) * 1e3)
        results["finger_" + label + "_um"] = float(np.sqrt(err2[:, :, :k, 7].mean()) * 4e4)
    return results


def audit_mode(evidence, run, mode, data):
    root, rows, b, audit = data
    vision = mode == "vision"
    if vision:
        batch = evidence / "runs" / contract.OLD_RUN
        parent = batch / "b/s3"
        job = contract.vision_job()
        train = dict(job, source_sha="eeff3582de02394719c878aa3460431dfb739905",
                     checkpoint_sha256=None)
        archive = "9d9c6dec6960466b250e86734fb0d94657df4b4dd3226a0c0d5ecc4ff9ff84bd"
        require(sha(parent / "train/manifest.json") == reference.MANIFEST_SHA256,
                "wrong historical manifest")
        receipt_path = parent / "train_verified.json"
        rec = read(receipt_path)
        require(rec["git"] == train["source_sha"] and rec["exit_code"] == 0
                and rec["checkpoint_sha256"] == contract.VISION
                and rec["completed_sha256"] == reference.COMPLETED_SHA256, "wrong Vision receipt")
    else:
        batch = run
        parent = run / "train" / mode / "01"
        train, pin = training_job(run, mode)
        archive = pin["archive"]
        require(contract.read_train(parent / "job.json") == train, "different published job")
        eval_pin = read(run / "orchestrator/eval_pin.json")
        require(eval_pin["phase"] == "eval" and eval_pin["run_id"] == run.name, "wrong evaluation pin")
        job = contract.job_spec(run.name, train["job_id"], eval_pin["git"],
                                sha(parent / "train/policy.pt"), pin["git"])
        receipt_path = parent / "train/train_verified.json"
        contract.verify_receipt(parent / "train", job)
    folder = parent / "train"
    manifest, done = read(folder / "manifest.json"), read(folder / "completed.json")
    meta, transfer = verify_transfer(batch, parent, train, manifest, archive)
    require(manifest["initial_sha256"] == reference.INITIAL_SHA256
            and manifest["index"] == audit["index"] and manifest["split"] == audit["split"]
            and manifest["split_names"] == audit["split_names"]
            and manifest["cache"] == audit["cache"] and done["order"] == ORDER
            and 0 < done["seconds"] <= transfer["process_seconds"], "training mismatch")
    if not vision:
        rebuilt, initial = seeded_model(mode, "cpu")
        require(initial == manifest["initial_sha256"], "initial values differ on CPU")
        del rebuilt
    model, norm = load_s3(root, folder, job, "cpu")
    check_norm(norm, checked_stats(rows))
    exports = check_exports(folder, rows, b)
    score = exports["joint_rmse_mrad"]
    metrics = [round(score[k], 4) for k in ("native", "hold_state", "ridge")]
    curve = verify_log(meta, folder, manifest, mode, metrics)
    with np.load(folder / "val.npz", allow_pickle=False) as val:
        errors = rmse(val["native"], val["target"])
        np.testing.assert_allclose(errors["arm_chunk_mrad"], score["native"], rtol=1e-12)
        replay = validation_routes(model, norm, mode, rows, val)
    for origin in (replay,) if vision else (replay, done["validation"]):
        for sample, window in zip(origin, audit["windows"], strict=True):
            require(all(sample[k] == window[k] for k in ("seed", "t", "prefix", "eps_sha256", "x_sha256")),
                    "validation sample, noise or normalization mismatch")
    summary = dict(mode=mode, origin="historical" if vision else "new", run_id=batch.name,
                   job_id=train["job_id"], schema="S3", variant="native", cond_dim=8, seed=0,
                   params=manifest["params"], step=done["steps"], batch=manifest["config"]["batch"],
                   train_demos=16, train_windows=manifest["train"], val_demos=2,
                   val_windows=manifest["val"], draws=manifest["config"]["draws"],
                   seconds=done["seconds"], final_500_loss=curve[-1]["loss"], **errors,
                   git_sha=train["source_sha"], config_sha256=train["config_sha256"],
                   weights_sha256=job["checkpoint_sha256"], order_sha256=done["order"],
                   initial_sha256=digest(manifest["initial_sha256"]), cache_sha256=audit["cache"],
                   receipt_sha256=sha(receipt_path))
    return dict(summary=summary, transfer=transfer, validation=exports, cpu_replay=replay,
                curve=curve, completed_sha256=sha(folder / "completed.json"), files=done["sha256"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, default=os.environ.get("CASR_EVIDENCE_REPO"),
                        required="CASR_EVIDENCE_REPO" not in os.environ)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--mode", choices=contract.MODES, required=True)
    args = parser.parse_args()
    data = verified_data(args.evidence)
    result = audit_mode(args.evidence, args.run, args.mode, data)
    print(json.dumps(dict(data=data[3], **result), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
