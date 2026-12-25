"""Run one S3 fusion job on a single H200 already locked by the campaign launcher."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch

if __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

import s3_campaign_contract as contract
from campaign_shared import ORDER, standardize
from eval_univtac import policy_block
from fm_vision_probe import integrate
from s3_train_load import (PARAMS, TIMES, check_routes, check_updates, checked_index, checked_stats,
                           receipt, seeded_model, training_spec)
from tacmind_rollout import checksum, require
from train_univtac import (BATCH, H, STEPS, TASK, evaluate, loss, noise, readout,
                           save_arrays, save_json)
from uni_eval_worker import Route, check_model
from uni_state_load import (ARTIFACTS, N_TRAIN, N_VAL, adapt, array_sha, cache_rows,
                            check_encoders, check_norm, check_receipt)
from uni_state_train import learning_rate


@torch.inference_mode()
def validation_routes(model, norm, mode, rows, val):
    """Audit the original solver and both actual use sites on three validation windows."""
    check_model(model, norm, {"mode": mode, "cond_dim": 8})
    device = norm["cm"].device
    records = []
    for t in TIMES:
        i, = np.flatnonzero((val["ids"] == [83, t]).all(1))
        j = N_TRAIN + i
        np.testing.assert_array_equal(rows["ids"][j], [83, t])
        np.testing.assert_array_equal(val["target"][i], rows["target"][j])
        raw = torch.as_tensor(rows["cond"][j:j+1], device=device)
        x = standardize(raw, norm, "S3")
        z = noise(0, TASK, 83, t)[None].to(device)
        flow = readout(model, torch.as_tensor(rows["touch"][j:j+1], device=device).float(),
                       torch.as_tensor(rows["video"][j:j+1], device=device))
        with Route(model, x) as route:
            result = integrate(flow, x, z, norm, track=True)
        traces = route.record()
        y = result["output"][0]
        reference = val["native"][0, i]
        np.testing.assert_allclose(y, reference, rtol=.01, atol=.005)
        full, sent = policy_block({"target": result["physical"]}, mode)
        np.testing.assert_array_equal(full[:, :7], y[:, :7])
        np.testing.assert_array_equal(full[:, 7], y[:, 7] * .04)
        np.testing.assert_array_equal(sent, full[:8])
        error = abs(y - reference)
        records.append(dict(mode=mode, seed=83, t=t, calls=len(route.rows), prefix=len(sent),
                            x_sha256=array_sha(x.cpu().numpy()), eps_sha256=array_sha(z.cpu().numpy()),
                            arm_max_mrad=float(error[:, :7].max() * 1e3),
                            finger_max_um=float(error[:, 7].max() * 4e4),
                            **{k: a.tolist() for k, a in traces.items()}))
    check_routes(records, mode)
    return records


def update_model(model, b, out, mode, start):
    """Match uni_state_train's order of draws, autocast, update and logging."""
    dev = b["c"].device
    opt = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=.01, fused=True)
    gen = [torch.Generator(device=dev).manual_seed(k) for k in (1000, 2000, 3000)]
    model.train()
    order = hashlib.sha256()
    total = torch.zeros((), device=dev)
    with (out / "progress.jsonl").open("x") as f:
        for step in range(1, STEPS + 1):
            opt.param_groups[0]["lr"] = learning_rate(step)
            ix = torch.randint(b["n"], (BATCH,), generator=gen[0], device=dev)
            z = torch.randn(BATCH, H, 8, generator=gen[1], device=dev)
            tau = torch.rand(BATCH, generator=gen[2], device=dev)
            order.update(ix.cpu().numpy().astype("<i8").tobytes())
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                flow = readout(model, b["touch"][ix].float(), b["video"][ix])
                value = loss(flow, b["c"][ix], b["y"][ix], z, tau)
            value.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            opt.step()
            total += value.detach()
            if step % 500 == 0:
                line = json.dumps(dict(step=step, loss=total.item()/500,
                                      seconds=round(time.monotonic()-start, 2)), allow_nan=False)
                print(line, file=f, flush=True)
                print(TASK, mode, "S3", line, flush=True)
                total.zero_()
    require(order.hexdigest() == ORDER, "different S3 sample order")
    counts = {name: int(opt.state[p]["step"].item()) if p in opt.state else 0
              for name, p in model.named_parameters()}
    check_updates(counts, mode)
    return order.hexdigest(), counts


def train(root: Path, out: Path, job: dict):
    job = contract.validate(job, training=True)
    require(os.environ.get("CASR_GIT_REVISION") == job["source_sha"], "wrong deployment revision")
    require(not out.resolve().is_relative_to(root.resolve()), "unidev01 is read-only")
    if out.exists() or out.is_symlink():
        raise FileExistsError(out)
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    require(visible and torch.cuda.device_count() == 1, "one assigned H200 required")
    dev = torch.device("cuda:0")
    torch.cuda.set_device(dev)
    name = torch.cuda.get_device_name(dev)
    uuid = str(torch.cuda.get_device_properties(dev).uuid)
    require("H200" in name and torch.cuda.is_bf16_supported() and visible == "GPU-" + uuid,
            "wrong H200 UUID or BF16 support")
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("high")
    mode = job["mode"]
    spec = training_spec(root, job)
    check_encoders(spec)
    rows = cache_rows(root, features=True)
    index = checked_index(rows)
    b = adapt(rows, "S3", dev)
    check_norm(b["norm"], checked_stats(rows))
    out.mkdir(exist_ok=False)
    start = time.monotonic()
    model, initial = seeded_model(mode, dev)
    plan = dict(**spec, git=job["source_sha"], device=name, torch=str(torch.__version__),
                gpu_uuid=uuid, visible=visible, pid=os.getpid(), params=PARAMS, train=b["n"],
                val=len(b["ref"]["ids"]), index=index, initial_sha256=initial)
    require((plan["train"], plan["val"]) == (N_TRAIN, N_VAL), "wrong S3 split")
    save_json(out / "manifest.json", plan)
    print("START", TASK, mode, "S3", plan["git"], plan["pid"], uuid, flush=True)
    order, counts = update_model(model, b, out, mode, start)
    with (out / "policy.pt").open("xb") as f:
        torch.save(dict(state=model.state_dict(), norm={k: v.cpu() for k, v in b["norm"].items()},
                        spec=spec, step=STEPS, order=order, optimizer_steps=counts), f)
    result = evaluate(model, b, out)
    save_arrays(out / "validation_inputs.npz", ids=rows["ids"][N_TRAIN:],
                raw=rows["cond"][N_TRAIN:], x=b["c"][N_TRAIN:].cpu().numpy(),
                eps=b["eps"].cpu().numpy())
    hashes = {k: checksum(out / k) for k in sorted(ARTIFACTS)}
    seconds = time.monotonic() - start
    with np.load(out / "val.npz") as val:
        routes = validation_routes(model, b["norm"], mode, rows, val)
    save_json(out / "completed.json", dict(seconds=seconds, schema="S3", steps=STEPS,
              order=order, sha256=hashes, job=job, validation=routes))
    done = check_receipt(out, "S3", hashes["policy.pt"])
    save_json(out / "train_verified.json", receipt(out, job, done))
    print("RESULT", TASK, mode, "S3", hashes["policy.pt"], result, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "out", "job"):
        p.add_argument("--" + key, type=Path, required=True)
    args = p.parse_args()
    train(args.root, args.out, contract.read_train(args.job))


if __name__ == "__main__":
    main()
