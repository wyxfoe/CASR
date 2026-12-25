"""One seed-zero UniVTAC Vision FM run on a single externally allocated H200."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import sys
import time

import numpy as np
import torch

if __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from uni_state_load import (ARTIFACTS, BATCH, H, N_TRAIN, STEPS, TASK, WIDTH, adapt,
                            array_sha, cache_index, cache_rows, candidate_spec, check_encoders,
                            checksum, model_for, require, shared)
from train_univtac import evaluate, loss, readout, save_arrays, save_json


def learning_rate(step):
    frac = max(0, (step - 250) / (STEPS - 250))
    return 2e-4 * min(1, step / 250) * (.05 + .95 * (1 + math.cos(math.pi * frac)) / 2)


def initialization(model):
    # Width changes the consumption of the CPU RNG even outside cond_embed.
    return {k: array_sha(v.detach().cpu().numpy()) for k, v in model.named_parameters()}


def train(root, out, schema):
    spec = candidate_spec(root, schema)
    revision = os.environ["CASR_GIT_REVISION"]
    require(re.fullmatch("[0-9a-f]{40}", revision), "missing deployment revision")
    require(not out.resolve().is_relative_to(root.resolve()), "unidev01 is read-only")
    require(os.environ.get("CUDA_VISIBLE_DEVICES") and torch.cuda.device_count() == 1,
            "one externally assigned device required")
    dev = torch.device("cuda:0")
    torch.cuda.set_device(dev)
    name = torch.cuda.get_device_name(dev)
    require("H200" in name and torch.cuda.is_bf16_supported(), "expected H200 with BF16")
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("high")
    out.mkdir(exist_ok=False)
    check_encoders(spec)
    rows = cache_rows(root, features=True)
    b = adapt(rows, schema, dev)
    start = time.monotonic()
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    model = model_for(schema, dev)
    plan = dict(**spec, git=revision, device=name, torch=str(torch.__version__),
                gpu_uuid=str(getattr(torch.cuda.get_device_properties(dev), "uuid", "")),
                visible=os.environ["CUDA_VISIBLE_DEVICES"], pid=os.getpid(),
                params=sum(x.numel() for x in model.parameters()), train=b["n"],
                val=len(b["ref"]["ids"]), index=cache_index(rows, schema),
                initial_sha256=initialization(model))
    save_json(out / "manifest.json", plan)
    print("START", TASK, "vision", schema, revision, plan["pid"], plan["gpu_uuid"], flush=True)

    # Same update sequence as train_univtac.train. Independent generators keep
    # the window/noise/time streams unchanged when the model width changes.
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
                row = dict(step=step, loss=total.item()/500, seconds=round(time.monotonic()-start, 2))
                line = json.dumps(row, allow_nan=False)
                print(line, file=f, flush=True)
                print(TASK, "vision", schema, line, flush=True)
                total.zero_()
    require(order.hexdigest() == shared.ORDER, "window schedule differs from unidev01")
    with (out / "policy.pt").open("xb") as f:
        torch.save(dict(state=model.state_dict(), norm={k: v.cpu() for k, v in b["norm"].items()},
                        spec=spec), f)
    result = evaluate(model, b, out)
    save_arrays(out / "validation_inputs.npz", ids=rows["ids"][N_TRAIN:],
                raw=rows["cond"][N_TRAIN:], x=b["c"][N_TRAIN:].cpu().numpy(),
                eps=b["eps"].cpu().numpy())
    hashes = {k: checksum(out / k) for k in sorted(ARTIFACTS)}
    save_json(out / "completed.json", dict(seconds=time.monotonic()-start, schema=schema,
              steps=STEPS, order=order.hexdigest(), sha256=hashes))
    print("RESULT", TASK, "vision", schema, hashes["policy.pt"], result, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--schema", choices=WIDTH, required=True)
    a = p.parse_args()
    train(a.root, a.out, a.schema)


if __name__ == "__main__":
    main()
