"""Audit a completed one-job deployment on CPU. Do not launch either peer or rerun any episode."""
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
import torch

from campaign_shared import FINGER, read_job, select_condition, standardize
from fm_boundary_audit import physical_condition, save_json, table
from fm_vision_probe import physical, read, THRESHOLD
from openvitac_native_worker import valid_history
from tacmind_rollout import checksum, require
from train_openvitac_native import native_windows
from train_tacmind import noise
from train_univtac import fingerprints, policy_spec
from uni_eval_metrics import (edit_counts, initial_comparison, LAGS, summarize_episode, training_reference)
from uni_eval_protocol import CLEAN51, OFFICIAL, binary, match, packet_name, request_id
from uni_eval_video import render
from uni_eval_worker import check_checkpoint, reference_norm, validation_packet
from univtac_data import aligned, episode, H, EXEC, MODES, protocol, REV, SEEDS, TASK
from verify_fm_campaign import read_npz

TOP = Path(__file__).resolve().parents[1]


def check_code(job, hashes):
    names = {"campaign_shared", "uni_eval_worker", "uni_eval_sim", "uni_eval_protocol", "casr_stdio",
             "eval_univtac", "eval_fm_boundary", "univtac_data", "univtac_worker", "openvitac_transfer",
             "fm_vision_probe", "openvitac_fm", "openvitac_readout", "train_univtac", "train_tacmind",
             "train_casr_crossed", "tacmind_features", "openvitac_policy", "train_openvitac_native"}
    if job["schema"] != "S1":
        names.add("uni_state_load")
    require(set(hashes) == {n + ".py" for n in names}, "incomplete code manifest")
    for name, sha in hashes.items():
        # Resolve the deployed Git objects, independently of the current verifier revision.
        code = subprocess.check_output(["git", "show", f'{job["source_sha"]}:scripts/{name}'], cwd=TOP)
        require(hashlib.sha256(code).hexdigest() == sha, "wrong deployed file " + name)


def check_identity(original, root, job, plan, done, proof, worker_exit, worker_log):
    sim, src = root / "sim", root / "inputs"
    original_plan = read(original / "output/control02/plan.json")
    original_vision = read(original / "output/fm_single01/plan.json")
    mode, schema = job["mode"], job["schema"]
    keys = [f"{s}_{mode}" for s in SEEDS]
    require(all(v["job"] == job for v in (plan, done, proof)) and plan["weights"] == {mode: job["checkpoint_sha256"]}
            and plan["cases"] == [[s, mode] for s in SEEDS] and plan["variant"] == job["variant"]
            and plan["prefix_start"] == {mode: 0} and proof["fusion"] == mode and proof["cond_dim"] == job["cond_dim"]
            and proof["source"] == "lossless" and proof["precision"] == "high"
            and proof["params"] == 23149577 - (32-job["cond_dim"])*512, "configuration mismatch")
    require(plan["task"] == TASK and plan["upstream"] == REV and plan["train_seed"] == 0
            and plan["config"] == CLEAN51 == checksum(original / "UniVTAC/task_config/clean51.yml")
            and all(plan[k] == original_plan[k] for k in ("seeds", "config", "step_lim", "instruction", "offset",
                "clock", "decimation", "horizon", "prefix", "label")), "changed official settings")
    require(plan["simulator"] == original_vision["simulator"] ==
            {k: checksum(original / "UniVTAC" / k) for k in OFFICIAL}, "changed simulator")
    require(plan["implementation"] == proof["implementation"]
            and all(plan["implementation"][k] == v for k, v in original_plan["implementation"].items()),
            "changed evaluation dependencies")
    check_code(job, proof["implementation"])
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
            "simulation RESULT events")
    require((sim / "command.txt").read_text().strip(), "missing simulator command")
    if worker_log is not None:
        marker = f'WORKER_COMPLETE {done["calls_this_run"]} {done["inputs"]}'
        require(worker_log.read_text(errors="replace").count(marker) == 1, "worker completion log")
    if schema == "S1":
        require(original_plan["weights"][mode] == job["checkpoint_sha256"], "unexpected historical weight")


def check_training(original, root, job, proof):
    base = original / "unidev01"
    cache = base / "cache" / TASK
    record = read(cache / "complete.json")
    require(proof["cache"] == checksum(cache / "complete.json") and record["spec"] == protocol(original)
            and record["source"] == fingerprints() and record["official"] == REV
            and record["files"]["sensor.npz"] == checksum(cache / "sensor.npz"), "cache mismatch")
    mode, schema = job["mode"], job["schema"]
    folder = base / "policy" / TASK / (mode + "_s0") if schema == "S1" else root / "train"
    require(proof["completed"] == checksum(folder / "completed.json")
            and proof["weights"] == check_checkpoint(folder, job), "training receipt")
    ck = torch.load(folder / "policy.pt", map_location="cpu", weights_only=True)
    if schema == "S1":
        require(ck["spec"] == policy_spec(cache, TASK, mode, 0), "wrong historical factory inputs")
    else:
        # The worker has already performed strict factory loading through uni_state_load.
        # The local unidev01 mirror has no data/ or encoder links. Verify the candidate
        # independently by identity, weights, projection, training statistics and val.npz.
        require(mode == "vision" and schema in ("S2", "S3") and job["variant"] == "native",
                "wrong candidate")
    require(tuple(ck["state"]["net.cond_embed.weight"].shape) == (512, job["cond_dim"]),
            "condition projection width")
    norm = ck["norm"]
    for k, expected in reference_norm(cache, record, schema).items():
        np.testing.assert_array_equal(norm[k].numpy(), expected)
        np.testing.assert_array_equal(np.asarray(proof["norm"][k]), expected)
    return folder, norm, ck["state"]["casr.tac_gate"].numpy(), record


def check_integrator(a):
    starts, speeds, times = (a[k] for k in ("call_inputs", "call_velocities", "call_times"))
    require(starts.shape == speeds.shape == (20, 16, 8) and times.shape == (20,)
            and a["ends"].shape == (10, 16, 8), "midpoint evidence shape")
    np.testing.assert_allclose(times, np.arange(20)*.05, atol=1e-7, rtol=0)
    dt = np.diff(np.r_[times[::2], np.float32(1)])
    np.testing.assert_array_equal(times[1::2], times[::2] + dt/2)
    dt = dt[:, None, None]
    np.testing.assert_array_equal(starts[0], a["eps"][0])
    np.testing.assert_array_equal(starts[1::2], starts[::2] + dt/2*speeds[::2])
    np.testing.assert_array_equal(a["ends"], starts[::2] + dt*speeds[1::2])
    np.testing.assert_array_equal(a["ends"][:-1], starts[2::2])
    np.testing.assert_array_equal(a["ends"][-1], a["output_z"][0])


def check_route(a, mode, gate):
    np.testing.assert_array_equal(a["tac_gate"], gate)
    for k, active in (("query_delta_l2", mode in ("query", "hybrid")),
                      ("direct_l2", mode in ("parallel", "hybrid")), ("casr_l2", True),
                      ("query_sum_error", False)):
        v = a[k]
        require(v.shape == (20,) and np.isfinite(v).all() and (v > 0 if active else v == 0).all(),
                "wrong forward path " + k)


def check_packet(a, job, scene, t, raw, norm, gate, validation=False):
    require(all(np.isfinite(v).all() for v in a.values()), "nonfinite packet")
    valid_history(a["state"], a["rgb"], a["touch"])
    require(a["vis"].shape == (1, 64, 1024) and a["tact"].shape == (1, 16, 512)
            and a["vis"].dtype == a["tact"].dtype == np.float16 and a["compute_ms"] > 0
            and a["output_z"].shape == (1, H, 8) and a["output_z"].dtype == np.float32, "feature, output or latency")
    check_route(a, job["mode"], gate)
    np.testing.assert_array_equal(a["eps"][0], noise(0, TASK, scene, t).numpy())
    np.testing.assert_array_equal(a["condition"], raw[None])
    schema = job["schema"]
    selected = select_condition(raw[None], schema).copy()
    x0 = (selected - norm["cm"].numpy()) / norm["cs"].numpy()
    np.testing.assert_array_equal(a["x_native"], x0)
    edits = np.zeros(3, dtype=bool)
    if schema == "S1" and not validation:
        edits = abs(x0[0, list(FINGER)]) > THRESHOLD
        selected[0, np.asarray(FINGER)[edits]] = 0
    np.testing.assert_array_equal(selected, a["effective"])
    np.testing.assert_array_equal(a["x"], (selected - norm["cm"].numpy()) / norm["cs"].numpy())
    x = standardize(torch.tensor(raw[None]), norm, "S0" if validation and schema == "S1" else schema)
    np.testing.assert_array_equal(a["x"], x.numpy())
    require((a["x"] != a["x_native"]).sum() == edits.sum() and (t > 0 or not edits.any()), "extra edit")
    np.testing.assert_array_equal(a["output_z"]*norm["ys"].numpy()+norm["ym"].numpy(), a["output"])
    np.testing.assert_array_equal(physical(a["output"]), a["physical"])
    np.testing.assert_array_equal(a["physical"][:EXEC], a["prefix"])
    if t <= 16:
        check_integrator(a)
    return edits


def check_validation(original, src, job, proof, folder, norm, gate, record):
    spec = record["spec"]
    val = spec["files"][spec["val"][0]]
    scene = val["seed"]
    q, rgb, pads = episode(original, val)
    c, y = native_windows(*aligned(q))
    ref = read_npz(folder / "val.npz")
    mode = job["mode"]
    old = read(original / "output/control02/plan.json")["preflight"][MODES.index(mode)]
    rows = []
    for j, t in enumerate((0, 8, 16)):
        p = src / f'{job["job_id"]}_val_{scene}_{t:03d}.npz'
        require(proof["validation"][p.name] == checksum(p), "changed validation evidence")
        a = read_npz(p)
        for k, x in validation_packet(q, rgb, pads, mode, t).items():
            np.testing.assert_array_equal(a[k], x)
        check_packet(a, job, scene, t, c[t], norm, gate, validation=True)
        i, = np.flatnonzero((ref["ids"] == [scene, t]).all(1))
        np.testing.assert_array_equal(a["label"], y[t])
        np.testing.assert_array_equal(ref["target"][i], y[t])
        np.testing.assert_array_equal(a["reference"], ref["native"][0, i])
        np.testing.assert_allclose(a["output"][0], a["reference"], atol=.005, rtol=.01)
        e = abs(a["output"][0] - a["reference"])
        errors = [float(e[:, :7].max()), float(e[:, 7].max()*.04)]
        np.testing.assert_allclose(errors, proof["preflight"][j], rtol=1e-7, atol=0)
        row = dict(validation_scene=scene, t=t, arm_mrad=errors[0]*1000, finger_um=errors[1]*1e6,
                   query_l2=a["query_delta_l2"].mean(), direct_l2=a["direct_l2"].mean(),
                   calls=len(a["casr_l2"]), sha256=proof["validation"][p.name])
        if job["schema"] == "S1":
            row.update(previous_arm_mrad=old[j][0]*1000, previous_finger_um=old[j][1]*1e6,
                       delta_arm_mrad=(errors[0]-old[j][0])*1000, delta_finger_um=(errors[1]-old[j][1])*1e6)
        rows.append(row)
    require(len(proof["validation"]) == 3, "wrong preflight count")
    return rows


def check_requests(src, job, proof, done, scene, z, norm, gate):
    key = f'{scene}_{job["mode"]}'
    p = src / f'{job["job_id"]}_{key}.json'
    receipt = read(p)
    ack = done["controller"][key]
    require(proof["episodes"][key] == checksum(p) == ack["inputs"] and receipt["job"] == ack["job"] == job
            and receipt["scene"] == ack["scene"] == scene, "episode identity mismatch")
    cond = physical_condition(z["q"], False)
    rows, previous = [], None
    for j, block in enumerate(z["predicted"]):
        t = j*EXEC
        f = src / packet_name(job, scene, t)
        record = receipt["receipts"][f.name]
        require(record == proof["receipts"][f.name] and record["sha256"] == checksum(f)
                and record["weights"] == job["checkpoint_sha256"], "bad packet hash")
        a = read_npz(f)
        match({k: a[k] for k in ("job", "key")}, request_id(job, scene, t))
        np.testing.assert_array_equal(a["state"], z["q"][np.maximum(0, t+np.arange(-8, 1)), :8])
        if t == 0:
            for name in ("touch", "rgb"):
                np.testing.assert_array_equal(a[name], np.broadcast_to(a[name][0], a[name].shape))
        else:
            np.testing.assert_array_equal(a["touch"][:-EXEC], previous[EXEC:])
        previous = a["touch"]
        edits = check_packet(a, job, scene, t, cond[t], norm, gate)
        np.testing.assert_array_equal(a["physical"], block)
        u = z["target"][t:t+EXEC]
        np.testing.assert_array_equal(a["prefix"][:len(u)], u)
        rows.append(dict(scene=scene, t=t, file=f.name, sha256=record["sha256"], edits=int(edits.sum()),
                         worker_ms=z["worker_ms"][j], compute_ms=float(a["compute_ms"]),
                         query_l2=a["query_delta_l2"].mean(), direct_l2=a["direct_l2"].mean(),
                         gate=float(gate.item()), casr_l2=a["casr_l2"].mean(), calls=len(a["casr_l2"]),
                         **{f"edit_lag{lag}": int(b) for lag, b in zip(LAGS, edits)},
                         **{f"{name}_{i}": v for name in ("condition", "effective", "x_native", "x")
                            for i, v in enumerate(a[name][0])}))
    require(len(rows) == len(receipt["receipts"]), "duplicate packet or count mismatch")
    return rows


def verify(original, root, worker_exit, worker_log=None, out=None):
    root, original = root.resolve(), original.resolve()
    dest = out or root / "verified"
    require(not dest.exists(), "verified output already exists")
    sim, src = root / "sim", root / "inputs"
    job = read_job(root / "job.json")
    plan, done, proof = read(sim / "plan.json"), read(sim / "complete.json"), read(src / "inputs.json")
    check_identity(original, root, job, plan, done, proof, worker_exit, worker_log)
    folder, norm, gate, record = check_training(original, root, job, proof)
    ref = training_reference(original)
    mode, schema, group = job["mode"], job["schema"], job["job_id"]
    tables = defaultdict(list)
    tables["validation"] = check_validation(original, src, job, proof, folder, norm, gate, record)
    videos = []
    for scene in SEEDS:
        data, z, info, dist = summarize_episode(sim, plan, done, scene, mode, group, ref, schema)
        r = data["episodes"][0]
        requests = check_requests(src, job, proof, done, scene, z, norm, gate)
        r.update(**edit_counts(requests), score_reproduced=True, checkpoint_sha256=job["checkpoint_sha256"],
                 result_sha256=info["result_sha256"], nn_calls=sum(x["calls"] for x in requests),
                 worker_compute_p50_ms=np.median([x["compute_ms"] for x in requests]))
        require(r["nn_calls"] == 20*r["requests"], "missing network calls")
        data["requests"] = requests
        for other in (["control02", "fm_native01", "fm_single01"] if mode == "vision" else ["control02"]):
            data["comparison"].append(initial_comparison(original, z, r, other))
        for name, values in data.items():
            tables[name].extend(values)
        videos.append((sim / f"{scene}_{mode}", info, dist))
        print("VERIFIED", group, scene, r["stage"], r["steps"], "strict", r["strict_second"],
              r["strict_all"], "first alarm", r["first_alarm_t"], flush=True)
    requests, scores = tables["requests"], tables["episodes"]
    require(len(requests) == done["calls_this_run"] == len(proof["receipts"])
            and {p.name for p in src.glob("*.npz")} == set(proof["receipts"]) | set(proof["validation"])
            and done["successes"] == sum(r["success"] for r in scores), "incomplete aggregate receipts")
    labels = {k: job[k] for k in ("run_id", "job_id", "mode", "schema", "train_seed", "variant")}
    evidence = [sim / k for k in ("source.sha256", "command.txt", "sim.log", "exit_code", "plan.json", "complete.json")]
    evidence.extend([root / "job.json", src / "preflight.json", src / "inputs.json", worker_exit])
    if worker_log is not None:
        evidence.append(worker_log)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".verification-", dir=dest.parent) as tmp:
        staging = Path(tmp) / "verified"
        staging.mkdir()
        for name, values in tables.items():
            table(staging / (name+".csv"), [{**labels, **r} for r in values])
        table(staging / "decisions.csv", [{**labels, **r} for r in scores])
        media = [render(job, d, staging / "videos", info, dist) for d, info, dist in videos]
        manifest = dict(job=job, revision=job["source_sha"], archive=plan["archive"],
                        verification_revision=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=TOP, text=True).strip(),
                        scripts={n: checksum(TOP / "scripts" / n) for n in
                                 ("uni_eval_metrics.py", "uni_eval_verify.py", "uni_eval_video.py")},
                        argv=sys.argv, exits=dict(worker=0, simulator=0),
                        sources={str(p.resolve()): checksum(p) for p in evidence}, training_reference=checksum(
                            original.parent / "fm_boundary_20261225/training_reference/training.json"),
                        pre_registration=checksum(TOP / "docs/results/fm_boundary/PREREGISTRATION.md"),
                        episodes=len(scores), successes=done["successes"], steps=len(tables["steps"]),
                        requests=len(requests), network_calls=sum(r["nn_calls"] for r in scores),
                        strict_second=sum(r["strict_second"] == 1 for r in scores),
                        strict_all=sum(r["strict_all"] == 1 for r in scores),
                        recurrences=sum(r["recurrence"] for r in scores), videos=media,
                        preflight=tables["validation"], params=proof["params"],
                        notes="Raw 32-column projections only in per_channel/steps/boundaries. Actual model inputs in requests. "
                              "States include reset at 0. Post state for command t is t+1. Press denotes indentation, not force.",
                        files={str(p.relative_to(staging)): checksum(p) for p in sorted(staging.rglob("*")) if p.is_file()})
        save_json(staging / "manifest.json", manifest)
        require(not dest.exists(), "output conflict")
        staging.rename(dest)
    print("VERIFIED_JOB", group, done["successes"], len(requests), checksum(dest / "manifest.json"), flush=True)
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original", type=Path, required=True, help="Unmodified runs/univtac_20261223")
    parser.add_argument("--root", type=Path, required=True, help="Folder containing job.json, sim, inputs and optional train")
    parser.add_argument("--worker-exit", type=Path, required=True)
    parser.add_argument("--worker-log", type=Path)
    parser.add_argument("--out", type=Path, help="Fresh directory. Default is ROOT/verified")
    verify(**vars(parser.parse_args()))
