"""Audit the five sealed S3 Vision resets, without loading a policy or sampling actions."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from campaign_shared_plan import read, sha, write
from openvitac_fm import condition
from openvitac_policy import sim_state
from s3_campaign_contract import CACHE, LABELS, PAD, SCENES, VISION, require, vision_job
from train_tacmind import noise
from uni_eval_protocol import implementation, match, packet_name, request_id
from uni_eval_verify import check_packet, check_training
from uni_state_compare import table
from uni_state_load import array_sha
from univtac_data import TASK
from verify_fm_campaign import read_npz

RUN_ID = "uni_20261225_095514"
# Independently pinned to the original model worker and simulator completion receipts.
INPUT_SHA = "a3077f99d805ebf075b8d5e21ff9a6b10e4492573460998eb437273ded32a6cc"
SIM_SHA = "63e03cdf843d86048ea2793d43e7de3af7fffa500e8b30a482d2c83bcf785251"
OBS_FIELDS = ("state", "rgb", "touch", "condition", "effective", "x", "vis", "tact")


def raw_condition(packet):
    """Original worker order, first finger in metres converted once by sim_state."""
    return condition(np.stack([sim_state(q) for q in packet["state"]]))[None]


def original_inputs(src):
    """The remote subset contains 5 packets, 5 episode receipts and inputs.json."""
    job = vision_job()
    require(sha(src / "inputs.json") == INPUT_SHA, "unknown Vision inputs.json")
    proof = read(src / "inputs.json")
    require(proof["job"] == job and proof["implementation"] == implementation(job)
            and proof["weights"]["policy.pt"] == VISION and proof["cache"] == CACHE
            and proof["source"] == "lossless" and proof["precision"] == "high"
            and proof["fusion"] == "vision" and proof["cond_dim"] == 8
            and proof["params"] == 23137289, "wrong historical policy or source")
    norm = {k: torch.tensor(v, dtype=torch.float32) for k, v in proof["norm"].items()}
    packets, rows = {}, {}
    for scene in SCENES:
        key = f"{scene}_vision"
        receipt = src / f'b_s3_{key}.json'
        require(sha(receipt) == proof["episodes"][key], f"bad receipt {key}")
        episode = read(receipt)
        path = src / packet_name(job, scene, 0)
        record = proof["receipts"][path.name]
        require(episode["job"] == job and episode["scene"] == scene
                and episode["receipts"][path.name] == record
                and record == dict(weights=VISION, sha256=sha(path)), f"bad packet {key}")
        a = read_npz(path)
        match({k: a[k] for k in ("job", "key")}, request_id(job, scene, 0))
        require(a["state"].dtype == a["eps"].dtype == np.float32
                and a["eps"].shape == (1, 16, 8), "bad state or noise")
        for k in ("state", "rgb", "touch"):
            np.testing.assert_array_equal(a[k], np.broadcast_to(a[k][0], a[k].shape), err_msg=k)
        # Rebuild t=0 selection and check all 20 archived velocity calls, route and mapping.
        check_packet(a, job, scene, 0, raw_condition(a)[0], norm, np.ones(1, "f"))
        packets[scene] = a
        rows[scene] = dict(scene=scene, t=0, file=path.name, packet_sha256=record["sha256"],
                           receipt_sha256=proof["episodes"][key],
                           **{k + "_sha256": array_sha(a[k]) for k in (*OBS_FIELDS, "eps")},
                           state_repeats=len(a["state"]), rgb_repeats=len(a["rgb"]),
                           touch_repeats=len(a["touch"]))
    return proof, packets, rows


def audit(history, original):
    proof, packets, rows = original_inputs(history / "inputs")
    sim = history / "sim"
    require(sha(sim / "complete.json") == SIM_SHA, "unrecognized simulation receipt")
    done = read(sim / "complete.json")
    job = vision_job()
    require(done["inputs"] == INPUT_SHA and done["job"] == read(history / "job.json") == job
            and done["plan"] == sha(sim / "plan.json"), "wrong historical campaign")
    plan = read(sim / "plan.json")
    task = "envs/grasp_classify.py"
    require(plan["simulator"][task] == sha(original / "UniVTAC" / task), "official task changed")
    _, norm, gate, _ = check_training(original, history, job, proof)
    verified = read(history / "train_verified.json")
    require(verified["checkpoint_sha256"] == VISION and verified["sha256"] == proof["weights"]
            and verified["completed_sha256"] == proof["completed"] and verified["exit_code"] == 0
            and verified["git"] == read(history / "train/manifest.json")["git"], "unverified training")
    for s, a in packets.items():
        k = f"{s}_vision"
        folder = sim / k
        ack, result = done["controller"][k], done["results"][k]
        require(ack == read(folder / "controller.json") and ack["job"] == job and ack["scene"] == s
                and ack["inputs"] == rows[s]["receipt_sha256"] and ack["file"] == sha(folder / "controller.npz")
                and ack["result"] == sha(folder / "result.json") and result == read(folder / "result.json")
                and result["files"]["trajectory.npz"] == sha(folder / "trajectory.npz")
                and result["checkpoint"] == VISION and result["scene"] == s and result["policy"] == "vision"
                and result["choice"] == LABELS[s] and result["goal"] == PAD[LABELS[s]], f"bad peer {s}")
        z = read_npz(folder / "trajectory.npz")
        control = read_npz(folder / "controller.npz")
        np.testing.assert_array_equal(z["q"][0, :8], a["state"][-1])
        check_packet(a, job, s, 0, raw_condition(a)[0], norm, gate)
        np.testing.assert_array_equal(z["predicted"][0], a["physical"])
        np.testing.assert_array_equal(z["target"][:8], a["prefix"])
        for name in ("receiver", "sim_buffer", "adopted"):
            np.testing.assert_array_equal(control[name][1:9], a["prefix"][:, [0, 1, 2, 3, 4, 5, 6, 7, 7]])
        rows[s].update(choice=result["choice"], goal=result["goal"], trace_sha256=result["files"]["trajectory.npz"],
                       result_sha256=ack["result"], controller_sha256=ack["file"],
                       **{f"q0_{j}": float(v) for j, v in enumerate(z["q"][0])})
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("history", "original", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    args = p.parse_args()
    rows = audit(args.history, args.original)
    hashes = [dict(scene=s, draw=d, eps_sha256=array_sha(noise(d, TASK, s, 0).numpy()))
              for s in SCENES for d in range(32)]
    require(len({r["eps_sha256"] for r in hashes}) == 160 and all(
        r["eps_sha256"] == rows[r["scene"]]["eps_sha256"] for r in hashes if not r["draw"]), "noise identity")
    args.out.mkdir(parents=True, exist_ok=False)
    table(args.out / "observations.csv", list(rows.values()))
    table(args.out / "noise_keys.csv", hashes)
    info = dict(run_id=RUN_ID, historical_job=vision_job(), inputs_sha256=INPUT_SHA, sim_sha256=SIM_SHA,
                cache_sha256=CACHE, verified_initial_packets=len(rows), paired_noise_keys=len(hashes),
                action_calls=0, encoder_recomputation="required on H200 before first probe",
                files={k: sha(args.out / k) for k in ("observations.csv", "noise_keys.csv")})
    write(args.out / "checks.json", info)
    print(info)


if __name__ == "__main__":
    main()
