"""Compare offline exports and replay cached validation inputs on the CPU, without fitting."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import torch

if __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from uni_state_load import (N_TRAIN, NFE, TASK, cache_rows, check_norm, load_candidate,
                            policy_spec, require, shared)
from uni_state_train import initialization
from uni_state_compare import ORIGINAL, read, read_npz, sha, table, write
from openvitac_fm import sample, scores, statistics
from openvitac_readout import build_readout
from train_tacmind import noise, readout
from eval_univtac import policy_block


@torch.inference_mode()
def replay(model, norm, schema, rows, val):
    """Only native, existing validation windows and draw zero. No online observations."""
    first = int(val["ids"][0, 0])
    for t in (0, 8, 16):
        i, = np.flatnonzero((val["ids"] == [first, t]).all(1))
        j = N_TRAIN + i
        x = shared.standardize(torch.from_numpy(rows["cond"][j:j+1]), norm, schema)
        flow = readout(model, torch.from_numpy(rows["touch"][j:j+1]).float(),
                       torch.from_numpy(rows["video"][j:j+1]))
        z = noise(0, TASK, first, t)[None]
        calls = []
        handle = model["net"].register_forward_hook(lambda *args: calls.append(1))
        try:
            block = sample(flow, x, z, NFE)*norm["ys"] + norm["ym"]
        finally:
            handle.remove()
        require(len(calls) == 20, "unexpected call count")
        ref = val["native"][0, i]
        y = block[0].numpy()
        err = abs(y - ref)
        physical = y.copy()
        physical[:, 7] *= .04
        _, sent = policy_block({"target": physical}, "vision")
        np.testing.assert_array_equal(sent[:, :7], y[:8, :7])
        np.testing.assert_array_equal(sent[:, 7], y[:8, 7]*.04)
        # The online gate is on H200, this is an independent cross-device check.
        yield dict(schema=schema, validation_seed=first, t=t, calls=len(calls), prefix=len(sent),
                   arm_max_mrad=err[:, :7].max()*1e3, finger_max_um=err[:, 7].max()*4e4,
                   prefix_arm_max_mrad=err[:8, :7].max()*1e3,
                   prefix_finger_max_um=err[:8, 7].max()*4e4,
                   within_worker_tolerance=int(np.allclose(y, ref, atol=.005, rtol=.01)))


def audit(root, batch, out):
    rows = cache_rows(root, features=True)
    results, checks, initial, norms = [], [], {}, []
    for schema in ("S0", "S2", "S3"):
        dim = len(shared.indices(schema))
        torch.manual_seed(0)
        reference = build_readout("vision", dim, "cpu")
        initial[schema] = initialization(reference)
        if schema == "S0":
            folder = root / "policy" / TASK / "vision_s0"
            ck = torch.load(folder / "policy.pt", map_location="cpu", weights_only=True)
            require(sha(folder / "policy.pt") == ORIGINAL and
                    ck["spec"] == policy_spec(root / "cache" / TASK, TASK, "vision", 0),
                    "legacy checkpoint changed")
            reference.load_state_dict(ck["state"], strict=True)
            model, norm = reference.eval(), ck["norm"]
        else:
            run = batch / schema.lower()
            folder = run / "train"
            receipt = read(run / "train_verified.json")
            require(receipt["completed_sha256"] == sha(folder / "completed.json") and
                    receipt["schema"] == schema and receipt["exit_code"] == 0, "wrong training receipt")
            model, norm = load_candidate(root, folder, schema, receipt["checkpoint_sha256"], "cpu")
            require(initial[schema] == read(folder / "manifest.json")["initial_sha256"],
                    "seed-zero initialization mismatch")
        plan = read(folder / "manifest.json")
        done = read(folder / "completed.json")
        require(done["order"] == shared.ORDER and all(sha(folder / k) == h
                for k, h in done["sha256"].items()), "order or file mismatch")
        c = shared.select_condition(rows["cond"][:N_TRAIN], schema)
        expected = statistics(c, rows["target"][:N_TRAIN])
        check_norm(norm, expected)
        for i, raw in enumerate(shared.indices(schema)):
            norms.append(dict(schema=schema, column=i, raw=raw, cm=expected["cm"][i],
                              cs=expected["cs"][i], training_abs_z_max=float(abs(
                                  (c[:, i]-expected["cm"][i])/expected["cs"][i]).max())))
        val = read_npz(folder / "val.npz")
        np.testing.assert_array_equal(val["ids"], rows["ids"][N_TRAIN:])
        np.testing.assert_array_equal(val["target"], rows["target"][N_TRAIN:])
        require(val["native"].shape == (4, 65, 16, 8), "wrong validation export")
        if schema == "S0":
            old_norm = norm
        else:
            for k in ("ym", "ys", "cm", "cs"):
                ref = shared.select_condition(old_norm[k], schema) if k.startswith("c") else old_norm[k]
                require(torch.equal(norm[k], ref), f"training statistics changed {schema} {k}")
        score = scores(val["native"], val["target"])
        err = (val["native"].astype(float) - val["target"][None])**2
        results.append(dict(schema=schema, params=plan["params"], dim=dim, steps=plan["config"]["steps"],
                            seconds=done["seconds"], train_git=plan["git"],
                            checkpoint_sha256=done["sha256"]["policy.pt"],
                            order_sha256=done["order"], arm_t1_mrad=score["joint"]["t1"]*1e3,
                            arm_first8_mrad=np.sqrt(err[:, :, :8, :7].mean())*1e3,
                            arm_chunk_mrad=score["joint"]["chunk"]*1e3,
                            finger_first8_um=np.sqrt(err[:, :, :8, 7].mean())*4e4,
                            finger_chunk_um=score["gripper"]["chunk"]*4e4))
        checks.extend(replay(model, norm, schema, rows, val))
    out.mkdir(parents=True, exist_ok=False)
    table(out / "offline.csv", results)
    table(out / "validation_replay.csv", checks)
    table(out / "normalization.csv", norms)
    write(out / "initialization.json", initial)
    table(out / "initialization.csv", [dict(tensor=k, same_s0_s2=int(h == initial["S2"][k]),
          same_s0_s3=int(h == initial["S3"][k]), same_s2_s3=int(initial["S2"][k] == initial["S3"][k]))
          for k, h in initial["S0"].items()])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("root", "batch", "out"):
        p.add_argument("--"+field, type=Path, required=True)
    args = p.parse_args()
    audit(args.root, args.batch, args.out)
