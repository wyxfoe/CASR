"""Recheck sealed S3 peers on CPU. Only the two new jobs are accepted by this CLI."""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
from pathlib import Path
import re
import subprocess
import sys
import tempfile

import numpy as np

from campaign_shared import digest
from fm_boundary_audit import save_json, table
from fm_vision_probe import read
from s3_campaign_contract import CACHE, LABELS, OLD_RUN, PAD, read_job, validate, verify_receipt, vision_job
from s3_eval_protocol import BASE_CODE, EXTRA, INSTRUCTION, SIMULATOR, attempt_id
from tacmind_rollout import checksum, require
from train_univtac import fingerprints
from uni_eval_metrics import edit_counts, summarize_episode, training_reference
from uni_eval_protocol import CLEAN51, OFFICIAL, binary
from uni_eval_verify import (check_code, check_identity, check_requests, check_training, check_validation)
from uni_eval_video import render
from uni_eval_worker import check_checkpoint, check_model, reference_norm
from univtac_data import REV, SEEDS, TASK, protocol

TOP = Path(__file__).resolve().parents[1]
VISION_INPUTS = "a3077f99d805ebf075b8d5e21ff9a6b10e4492573460998eb437273ded32a6cc"
VISION_DONE = "63e03cdf843d86048ea2793d43e7de3af7fffa500e8b30a482d2c83bcf785251"
VISION_TRAIN = "0ebbb84c4ddf3433aaaeb7cb33feaf2edeafc8f63df6bd4ff2698a130bd94b1e"


def check_source(job, code):
    base = {k: v for k, v in code.items() if k not in EXTRA}
    require(digest(base) == BASE_CODE and set(code) == set(base) | set(EXTRA), "wrong code manifest")
    check_code(job, base)
    for name in EXTRA:
        deployed = subprocess.check_output(["git", "show", f'{job["source_sha"]}:scripts/{name}'], cwd=TOP)
        require(hashlib.sha256(deployed).hexdigest() == code[name], "changed source " + name)


def check_new_identity(original, root, job, plan, done, proof, worker_exit, worker_log):
    validate(job)
    sim, src = root / "sim", root / "inputs"
    mode, ck = job["mode"], job["checkpoint_sha256"]
    attempt = attempt_id(sim)
    keys = [f"{scene}_{mode}" for scene in SEEDS]
    require(all(digest(x["job"]) == digest(job) and x["attempt"] == attempt for x in (plan, done, proof)),
            "different job or attempt")
    require(plan["weights"] == {mode: ck} and plan["cases"] == [[s, mode] for s in SEEDS]
            and plan["variant"] == "native" and plan["prefix_start"] == {mode: 0}
            and proof["fusion"] == mode and proof["cond_dim"] == 8 and proof["params"] == 23137289
            and proof["source"] == "lossless" and proof["precision"] == "high", "wrong policy")
    reference = read(original / "output/control02/plan.json")
    require(plan["task"] == TASK and plan["upstream"] == REV and plan["train_seed"] == 0
            and plan["config"] == CLEAN51 == checksum(original / "UniVTAC/task_config/clean51.yml")
            and all(plan[k] == reference[k] for k in ("seeds", "config", "step_lim", "instruction",
                    "offset", "clock", "decimation", "horizon", "prefix", "label"))
            and plan["score"] == "task.eval_success in task.take_action" and digest(plan["instruction"]) == INSTRUCTION
            and digest(plan["simulator"]) == SIMULATOR
            and plan["simulator"] == {k: checksum(original / "UniVTAC" / k) for k in OFFICIAL},
            "changed clean51 or native trial")
    require(plan["implementation"] == proof["implementation"] and all(
            plan["implementation"][k] == v for k, v in reference["implementation"].items()), "peer code mismatch")
    check_source(job, proof["implementation"])
    binary(plan["archive"])
    require(proof["archive"] == plan["archive"] == (sim / "source.sha256").read_text().strip()
            and done["plan"] == checksum(sim / "plan.json") and done["inputs"] == checksum(src / "inputs.json")
            and read(src / "preflight.json") == dict(proof, receipts={}, episodes={})
            and plan["preflight"] == proof["preflight"], "bad provenance")
    require(done["episodes"] == 5 and all(list(d) == keys for d in
            (done["results"], done["controller"], proof["episodes"]))
            and {d.name for d in sim.glob("88[0-9][0-9]_*")} == set(keys), "missing or duplicated scene")
    require(int((sim / "exit_code").read_text()) == int(worker_exit.read_text()) == 0, "peer exit code")
    log = (sim / "sim.log").read_text(errors="replace")
    expected = [f'RESULT {TASK} {r["scene"]} {mode} {r["success"]} {r["reason"]} {r["steps"]}'
                for r in done["results"].values()]
    require(re.findall(r"RESULT grasp_classify \d+ \w+ (?:True|False) \w+ \d+", log) == expected,
            "simulator RESULT events")
    require(re.findall(r"BEGIN_SCENE \w+ \d+ \d+ \w+", log) ==
            [f'BEGIN_SCENE {job["job_id"]} {attempt} {s} {ck}' for s in SEEDS], "wrong reset sequence")
    require("s3_eval_sim.py" in (sim / "command.txt").read_text()
            and Path(plan["argv"][0]).name == "s3_eval_sim.py"
            and Path(proof["argv"][0]).name == "s3_eval_worker.py", "wrong peer entry")
    marker = f'WORKER_COMPLETE {done["calls_this_run"]} {done["inputs"]}'
    log = worker_log.read_text(errors="replace")
    require(log.count("WORKER_COMPLETE") == log.count(marker) == 1 and
            re.findall(r"SEALED \w+ \w+ \d+", log) ==
            [f'SEALED {job["job_id"]} {k} {done["results"][k]["replans"]}' for k in keys],
            "worker completion or scene seals")


def check_new_training(original, candidate, job, proof):
    verify_receipt(candidate, job)
    from s3_train_load import load_s3

    cache = original / "unidev01/cache" / TASK
    record = read(cache / "complete.json")
    require(checksum(cache / "complete.json") == CACHE == proof["cache"]
            and record["spec"] == protocol(original) and record["source"] == fingerprints()
            and record["official"] == REV and record["git"] == proof["cache_revision"]
            and record["files"]["sensor.npz"] == checksum(cache / "sensor.npz"), "cache mismatch")
    require(checksum(candidate / "train_verified.json") == proof["train_verified"]
            and checksum(candidate / "completed.json") == proof["completed"]
            and check_checkpoint(candidate, job) == proof["weights"], "training provenance mismatch")
    # The local mirror joins the original raw data and unidev01 cache via read-only links.
    mirror = original.parent / OLD_RUN / "b/unidev01"
    require((mirror / "data").samefile(original / "data") and (mirror / "cache" / TASK).samefile(cache),
            "different raw data or cache")
    model, norm = load_s3(mirror, candidate, job, "cpu")
    check_model(model, norm, job)
    require(sum(p.numel() for p in model.parameters()) == proof["params"], "parameter count mismatch")
    for k, v in reference_norm(cache, record, "S3").items():
        np.testing.assert_array_equal(norm[k].numpy(), v)
        np.testing.assert_array_equal(proof["norm"][k], v)
    return norm, model["casr"].tac_gate.detach().numpy().copy(), record


def check_trial(root, job, done, scene, z, historical):
    key = f'{scene}_{job["mode"]}'
    result, ack = done["results"][key], done["controller"][key]
    require(result["choice"] == LABELS[scene] and result["goal"] == PAD[LABELS[scene]]
            and result["contact_initialization"] == "official pre_move", "wrong class or reset")
    native = read(root / "sim" / key / "native/metadata.json")
    require(list(native) == [str(scene)] and native[str(scene)]["result"] ==
            ("success" if result["success"] else "failed") and
            native[str(scene)]["cost_physics_step"] == z["physical"][-1], "official metadata mismatch")
    if not historical:
        proof = read(root / "inputs" / f'{job["job_id"]}_{key}.json')
        require(proof["attempt"] == ack["attempt"] == done["attempt"] and
                ack["trace_sha256"] == result["files"]["trajectory.npz"], "wrong attempt or trace")
    return result["files"]["trajectory.npz"]


def audit(original, root, job, candidate, worker_exit, worker_log):
    """Reconstruct all scores from raw data, using the historical verifier only for pinned Vision."""
    original, root = original.resolve(), root.resolve()
    src, sim = root / "inputs", root / "sim"
    historical = digest(job) == digest(vision_job())
    plan, done, proof = read(sim / "plan.json"), read(sim / "complete.json"), read(src / "inputs.json")
    if historical:
        require(root == (original.parent / OLD_RUN / "b/s3").resolve() and candidate.samefile(root / "train")
                and digest(read(root / "job.json")) == digest(job)
                and checksum(src / "inputs.json") == VISION_INPUTS and checksum(sim / "complete.json") == VISION_DONE
                and checksum(root / "train_verified.json") == VISION_TRAIN, "different historical evidence")
        check_identity(original, root, job, plan, done, proof, worker_exit, worker_log)
        _, norm, gate, record = check_training(original, root, job, proof)
    else:
        check_new_identity(original, root, job, plan, done, proof, worker_exit, worker_log)
        norm, gate, record = check_new_training(original, candidate, job, proof)
    labels = {k: job[k] for k in ("run_id", "job_id", "mode", "schema", "train_seed", "variant")}
    labels.update(attempt="01" if historical else done["attempt"], historical=historical)
    ref = training_reference(original)
    tables, sources = defaultdict(list), []
    tables["validation"] = check_validation(original, src, job, proof, candidate, norm, gate, record)
    for scene in SEEDS:
        data, z, info, dist = summarize_episode(sim, plan, done, scene, job["mode"], job["job_id"], ref, "S3")
        trace = check_trial(root, job, done, scene, z, historical)
        rows = check_requests(src, job, proof, done, scene, z, norm, gate)
        r = data["episodes"][0]
        r.update(**edit_counts(rows), score_reproduced=True, checkpoint_sha256=job["checkpoint_sha256"],
                 result_sha256=info["result_sha256"], trace_sha256=trace, nn_calls=sum(x["calls"] for x in rows),
                 worker_compute_p50_ms=np.median([x["compute_ms"] for x in rows]),
                 worker_compute_p95_ms=np.percentile([x["compute_ms"] for x in rows], 95))
        require(r["n_edited_requests"] == 0 and r["nn_calls"] == 20*r["requests"], "wrong S3 calls")
        data["requests"] = rows
        for name, values in data.items():
            tables[name].extend(values)
        sources.append((sim / f'{scene}_{job["mode"]}', info, dist))
    requests, scores = tables["requests"], tables["episodes"]
    require(len(requests) == done["calls_this_run"] == len(proof["receipts"])
            and {p.name for p in src.glob("*.npz")} == set(proof["receipts"]) | set(proof["validation"])
            and {r["file"] for r in requests} == set(proof["receipts"])
            and done["successes"] == sum(r["success"] for r in scores), "incomplete aggregate receipts")
    return {k: [{**labels, **r} for r in values] for k, values in tables.items()}, sources


def verify(original, root, job, candidate, worker_exit, worker_log, out):
    require(not out.exists(), "verified output already exists")
    spec = read_job(job)
    tables, sources = audit(original, root, spec, candidate, worker_exit, worker_log)
    sim, src = root / "sim", root / "inputs"
    evidence = [sim / k for k in ("source.sha256", "command.txt", "sim.log", "exit_code", "plan.json", "complete.json")]
    evidence.extend([job, worker_exit, worker_log, src / "preflight.json", src / "inputs.json",
                     candidate / "train_verified.json", candidate / "completed.json"])
    evidence.extend(d / "native/metadata.json" for d, _, _ in sources)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".s3-verification-", dir=out.parent) as tmp:
        dest = Path(tmp) / "verified"
        dest.mkdir()
        for name, rows in tables.items():
            table(dest / (name + ".csv"), rows)
        scores = tables["episodes"]
        table(dest / "decisions.csv", scores)
        videos = [render(spec, d, dest / "videos", info, dist) for d, info, dist in sources]
        manifest = dict(job=spec, revision=spec["source_sha"], archive=read(sim / "plan.json")["archive"],
                        verification_revision=subprocess.check_output(["git", "rev-parse", "HEAD"],
                                                                     cwd=TOP, text=True).strip(),
                        verifier_sha256=checksum(Path(__file__)), argv=sys.argv, exits=dict(worker=0, simulator=0),
                        sources={str(p.resolve()): checksum(p) for p in evidence},
                        episodes=len(scores), successes=sum(r["success"] for r in scores), steps=len(tables["steps"]),
                        requests=len(tables["requests"]), network_calls=sum(r["nn_calls"] for r in scores),
                        strict_second=sum(r["strict_second"] == 1 for r in scores),
                        strict_all=sum(r["strict_all"] == 1 for r in scores),
                        videos=videos, preflight=tables["validation"], params=23137289,
                        files={str(p.relative_to(dest)): checksum(p) for p in sorted(dest.rglob("*")) if p.is_file()})
        save_json(dest / "manifest.json", manifest)
        require(not out.exists(), "output conflict")
        dest.rename(out)
    print("VERIFIED_JOB", spec["job_id"], manifest["successes"], manifest["requests"],
          checksum(out / "manifest.json"), flush=True)
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for name in ("original", "root", "job", "candidate", "worker-exit", "worker-log", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    verify(**vars(parser.parse_args()))
