"""Compare returned online validation packets to historical S3 and replay the readout on CPU.

Only trajectory 83 is accessed. No development-scene requests, encoders, or simulator.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch

if __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

import s3_campaign_contract as contract
from campaign_shared import digest
from campaign_shared_plan import read, sha
from fm_vision_probe import integrate
from s3_train_load import MODES, PARAMS, TIMES, load_s3
from s3_train_verify import training_job
from tacmind_rollout import require
from train_univtac import TASK, readout
from uni_eval_verify import check_route, check_validation
from uni_eval_worker import Route
from uni_state_load import array_sha


COMMON = ("state", "rgb", "touch", "condition", "effective", "x_native", "x",
          "vis", "tact", "eps", "label", "call_times")


def paired_hashes(left, right):
    result = {}
    for k in COMMON:
        a, b = left[k], right[k]
        require(a.shape == b.shape and a.dtype == b.dtype and np.isfinite(a).all()
                and a.tobytes() == b.tobytes(), "unpaired validation field " + k)
        result[k] = array_sha(a)
    return result


def check_transfer(batch, parent, job, proof):
    transfer = read(parent / "eval_transfer.json")
    info = transfer["job"]
    receipt, = [r for r in transfer["receipts"] if r["side"] == "model"]
    slot = batch / "orchestrator/jobs" / job["job_id"] / "01"
    manifest = slot / "model.sha256"
    require((info["job"], info["run"], info["revision"], info["attempt"], info["candidate"]) ==
            (job["job_id"], batch.name, job["source_sha"], "01", "01")
            and info["archive"] == proof["archive"] and receipt["exit_code"] == 0
            and info["spec_sha256"] == sha(parent / "job.json")
            and receipt["manifest"] == sha(manifest), "wrong validation transfer")
    lines = [line.split("  ./", 1) for line in manifest.read_text().splitlines()]
    files = {**proof["validation"], "inputs.json": sha(parent / "inputs/inputs.json")}
    for name, expected in files.items():
        require([h for h, path in lines if path == "inputs/" + name] == [expected],
                "unbound packet " + name)
    return receipt["manifest"]


@torch.inference_mode()
def replay(packet, model, norm, mode):
    """Compare the same archived features under the CPU and deployed readouts."""
    x = torch.from_numpy(packet["x"])
    flow = readout(model, torch.from_numpy(packet["tact"]).float(), torch.from_numpy(packet["vis"]))
    with Route(model, x) as route:
        result = integrate(flow, x, torch.from_numpy(packet["eps"]), norm, track=True)
    check_route(route.record(), mode, packet["tac_gate"])
    np.testing.assert_allclose(result["output"], packet["output"], atol=.005, rtol=.01)
    error = abs(result["physical"] - packet["physical"])
    return dict(cpu_vs_online_max_mrad=float(error[:, :7].max()*1e3),
                cpu_vs_online_max_um=float(error[:, 7].max()*1e6))


def audit(evidence, run, mode):
    old = evidence / "runs" / contract.OLD_RUN
    root = old / "b/unidev01"
    if mode == "vision":
        batch = old
        parent = old / "b/s3"
        folder = parent / "train"
        job = contract.vision_job()
    else:
        batch = run
        parent = run / "eval" / mode / "01"
        folder = run / "train" / mode / "01/train"
        train, _ = training_job(run, mode)
        pin = read(run / "orchestrator/eval_pin.json")
        job = contract.job_spec(run.name, train["job_id"], pin["git"], sha(folder / "policy.pt"),
                                train["source_sha"])
    src = parent / "inputs"
    proof = read(src / "inputs.json")
    require(digest(proof["job"]) == digest(read(parent / "job.json")) == digest(job)
            and (proof["params"], proof["fusion"], proof["cond_dim"], proof["source"]) ==
            (PARAMS, mode, 8, "lossless") and proof["cache"] == contract.CACHE
            and proof["completed"] == sha(folder / "completed.json")
            and proof["weights"] == read(folder / "completed.json")["sha256"]
            and len(proof["preflight"]) == len(TIMES), "wrong online model")
    if mode != "vision":
        require((pin["phase"], pin["run_id"], pin["archive"], proof["attempt"]) ==
                ("eval", run.name, proof["archive"], "01")
                and proof["train_verified"] == sha(folder / "train_verified.json"),
                "wrong online training receipt")
    transfer = check_transfer(batch, parent, job, proof)
    model, norm = load_s3(root, folder, job, "cpu")
    require(proof["norm"] == {k: v.tolist() for k, v in norm.items()}, "different online statistics")
    gate = model["casr"].tac_gate.detach().numpy()
    record = read(root / "cache" / TASK / "complete.json")
    rows = check_validation(evidence / "runs/univtac_20261223", src, job, proof, folder,
                            norm, gate, record)
    packets = []
    for t, row in zip(TIMES, rows, strict=True):
        require((row["validation_scene"], row["t"], row["calls"]) == (83, t, 20),
                "wrong preflight window")
        with np.load(src / f'{job["job_id"]}_val_83_{t:03d}.npz', allow_pickle=False) as z:
            packet = dict(z)
        require(all(np.isfinite(a).all() for a in packet.values()), "invalid validation packet")
        row.update(replay(packet, model, norm, mode))
        for k in ("query_l2", "direct_l2"):
            row[k] = float(row[k])
        packets.append(packet)
    return dict(job_id=job["job_id"], source_sha=job["source_sha"],
                checkpoint_sha256=job["checkpoint_sha256"], transfer_sha256=transfer,
                inputs_sha256=sha(src / "inputs.json"), validation=rows), packets


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, default=os.environ.get("CASR_EVIDENCE_REPO"),
                        required="CASR_EVIDENCE_REPO" not in os.environ)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--mode", choices=MODES, required=True)
    args = parser.parse_args()
    vision, reference = audit(args.evidence, args.run, "vision")
    candidate, new = audit(args.evidence, args.run, args.mode)
    shared = [dict(seed=83, t=t, sha256=paired_hashes(a, b))
              for t, a, b in zip(TIMES, reference, new, strict=True)]
    print(json.dumps(dict(run_id=args.run.name, mode=args.mode, vision=vision, candidate=candidate,
                          shared=shared), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
