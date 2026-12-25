"""CPU verification of the immutable cache and one returned final-step candidate."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

if __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from uni_state_load import (N_TRAIN, N_VAL, TASK, WIDTH, adapt, array_sha, cache_index, cache_rows,
                            candidate_spec, check_encoders, checksum, load_candidate,
                            model_for, params, read, require, shared)
from uni_state_train import initialization
from openvitac_fm import condition, scores
from openvitac_policy import sim_state
from openvitac_transfer import pack_history
from tacmind_features import frames, history
from univtac_data import EXEC, H, episode, protocol


def check_windows(root, rows, schema, b):
    source = protocol(root)
    ref = source["files"][source["val"][0]]
    q, rgb, touch = episode(root, ref)
    evidence = []
    for t in (0, 8, 16):
        ix, = np.flatnonzero((b["ref"]["ids"] == [ref["seed"], t]).all(1))
        packet = pack_history([tuple(x[max(0, i)] for x in (q, rgb, touch))
                               for i in range(t-31, t+1)])
        np.testing.assert_array_equal(packet["state"], q[history(t, 9)])
        np.testing.assert_array_equal(packet["rgb"], rgb[frames(t)])
        np.testing.assert_array_equal(packet["touch"], touch[history(t)])
        c = condition(np.stack([sim_state(x) for x in packet["state"]]))
        np.testing.assert_array_equal(c, rows["cond"][N_TRAIN+ix])
        x = shared.standardize(torch.from_numpy(c[None]), b["norm"], schema)
        require(torch.equal(x[0], b["c"][N_TRAIN+ix]), "online selection mismatch")
        y = b["ref"]["target"][ix].copy()
        y[:, 7] *= .04
        np.testing.assert_array_equal(y[:, :7], q[t+1:t+1+H, :7])
        err = abs(y[:, 7] - q[t+1:t+1+H, 7])
        require(err.max() <= 1e-8, "incorrect finger scale")
        evidence.append(dict(seed=ref["seed"], t=t, prefix=EXEC, finger_max_um=float(err.max()*1e6),
                             eps_sha256=array_sha(b["eps"][0, ix].numpy()),
                             x_sha256=array_sha(x.numpy()),
                             **{k+"_sha256": array_sha(v) for k, v in packet.items()}))
    return evidence


def check_exports(folder, rows, b):
    with np.load(folder / "validation_inputs.npz") as z:
        np.testing.assert_array_equal(z["ids"], b["ref"]["ids"])
        np.testing.assert_array_equal(z["raw"], rows["cond"][N_TRAIN:])
        np.testing.assert_array_equal(z["eps"], b["eps"].numpy())
        dx = float(abs(z["x"] - b["c"][N_TRAIN:].numpy()).max())
        np.testing.assert_allclose(z["x"], b["c"][N_TRAIN:].numpy(), rtol=1e-6, atol=1e-6)
    with np.load(folder / "val.npz") as z:
        for key in ("ids", "target", "hold_state"):
            np.testing.assert_array_equal(z[key], b["ref"][key])
        np.testing.assert_allclose(z["ridge"], b["ref"]["ridge"], atol=1e-6, rtol=1e-6)
        require(z["native"].shape == tuple(b["eps"].shape), "wrong prediction count")
        computed = {k: scores(z[k], z["target"]) for k in ("native", "hold_state", "ridge")}
    metric, dims = read(folder / "eval_val.json"), read(folder / "metrics_dim.json")
    require(metric.keys() == dims.keys() == computed.keys(), "missing metrics")
    for k, value in computed.items():
        for part in ("joint", "gripper"):
            for horizon, expected in value[part].items():
                np.testing.assert_allclose(metric[k][part][horizon], expected, rtol=1e-12, atol=1e-12)
        for saved in (metric[k]["per_dim"], dims[k]):
            np.testing.assert_allclose(saved, value["per_dim"], rtol=1e-12, atol=1e-12)
    return dict(normalization_max_abs=dx, joint_rmse_mrad={
        k: v["joint"]["chunk"]*1000 for k, v in computed.items()})


def check_log(folder, schema, log, exit_code, revision):
    plan = read(folder / "manifest.json")
    done = read(folder / "completed.json")
    require("H200" in plan["device"] and revision == plan["git"], "device or revision")
    require(exit_code.read_text().strip() == "0", "training process failed")
    lines = log.read_text().splitlines()
    prefix = f"{TASK} vision {schema} "
    require([s[len(prefix):] for s in lines if s.startswith(prefix)] ==
            (folder / "progress.jsonl").read_text().splitlines(), "progress/log mismatch")
    sha = done["sha256"]["policy.pt"]
    require(sum(s.startswith("RESULT " + prefix + sha + " ") for s in lines) == 1,
            "missing final training result")
    return dict(checkpoint_sha256=sha, log_sha256=checksum(log), exit_code=0,
                git=revision, completed_sha256=checksum(folder / "completed.json"), **done)


def verify(args):
    root, schema = args.root, args.schema
    spec = candidate_spec(root, schema)
    check_encoders(spec, args.tok)
    rows = cache_rows(root, features=True)
    b = adapt(rows, schema, "cpu")
    report = dict(config=spec["config"], config_sha256=spec["config_sha256"],
                  campaign_sha256=spec["campaign_sha256"], cache=spec["cache"],
                  train=N_TRAIN, val=N_VAL, params=params(schema), index=cache_index(rows, schema),
                  windows=check_windows(root, rows, schema, b))
    if args.folder:
        receipt = check_log(args.folder, schema, args.log, args.exit_code, args.revision)
        model, norm = load_candidate(root, args.folder, schema, receipt["checkpoint_sha256"], "cpu")
        require(not model.training and all(torch.equal(norm[k], v) for k, v in b["norm"].items()),
                "reload mismatch")
        report.update(receipt=receipt, **check_exports(args.folder, rows, b))
    else:
        torch.manual_seed(0)
        report.update(initial_sha256=initialization(model_for(schema, "cpu")))
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--schema", choices=WIDTH, required=True)
    p.add_argument("--tok", type=Path, required=True)
    p.add_argument("--folder", type=Path)
    p.add_argument("--log", type=Path)
    p.add_argument("--exit-code", type=Path)
    p.add_argument("--revision")
    a = p.parse_args()
    returned = (a.folder, a.log, a.exit_code, a.revision)
    if any(returned) and not all(returned):
        p.error("supply --folder, --log, --exit-code and --revision together")
    print(json.dumps(verify(a), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
