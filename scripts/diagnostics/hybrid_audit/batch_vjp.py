"""Check whether window-wise gradients survive averaging. No optimizer, no backward accumulation."""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import torch
import numpy as np

from archive import PRIMARY, TAU, require, save, sha, table
from run_probe import build_readout, provenance, read_inputs, strict_checkpoint, velocity
from gradients.probe import _observe

GROUPS = ("q_act", "k_tac", "v_tac", "norm_z")


def vectors(casr, nodes, loss):
    """Independent parameter VJPs after reducing the loss, including bias and norm_z."""
    params = [p for k in GROUPS for p in getattr(casr, k).parameters()]
    require(len(params) == 2*len(GROUPS), "expected four affine modules")
    t, pre, y = (nodes[k] for k in ("t", "query", "y"))
    q, r, *full = torch.autograd.grad(loss, [pre, y, *params], retain_graph=True)
    grads = [torch.autograd.grad(t, params, g.detach(), retain_graph=True)
             for g in (q, r*casr.tac_gate.detach())] + [full]
    out = {}
    for i, key in enumerate(GROUPS):
        out[key] = torch.stack([torch.cat([p.flatten() for p in arm[2*i:2*i+2]]) for arm in grads])
    out["p"] = torch.cat([out[k] for k in GROUPS[:3]], dim=1)
    return out


def geometry(values):
    q, d, total = values.double()
    qn, dn, norm = (v.norm() for v in (q, d, total))
    dot = q@d
    require(qn > 0 and dn > 0 and norm > 0, "zero gradient, no angle")
    error = (total-q-d).norm()/(qn+dn)
    require(error < 5e-4, f"inexact batch VJP {error.item()}")
    return dict(query=qn.item(), direct=dn.item(), combined=norm.item(),
                ratio=(qn/dn).item(), cos=(dot/(qn*dn)).item(), add_error=error.item(),
                versus_query=(total@q/(norm*qn)).item(), versus_direct=(total@d/(norm*dn)).item(),
                cross_fraction=(2*dot/(qn**2+dn**2)).item())


def paired(model, data, idx, time, split, task, seed):
    c, z, x1 = (data[name][idx] for name in ("c", "z", "x1"))
    tau = z.new_full((len(idx),), time)
    x = torch.lerp(z, x1, tau[:, None, None]).requires_grad_(True)
    value, nodes, _ = _observe(model, velocity(model, data, idx), x, tau, c, x1-z)
    square = (value-(x1-z)).square()
    losses = dict(total=square.mean(), joint=square[..., :7].mean(), grip=square[..., 7].mean())
    vjps = {name: vectors(model["casr"], nodes, loss) for name, loss in losses.items()}
    rows = []
    for key in vjps["total"]:
        total, j, g = (vjps[k][key] for k in ("total", "joint", "grip"))
        res = (total - (7*j+g)/8).norm() / ((7*j.norm()+g.norm())/8)
        require(res < 5e-4, f"incorrect joint/gripper mix {res.item()}")
        for k in losses:
            values = geometry(vjps[k][key])
            rows.append(dict(task=task, seed=seed, split=split, tau=time,
                             count=len(idx), loss=k, fm=losses[k].item(),
                             space=key, mix_error=res.item(), **values))
    require(all(p.grad is None for p in model.parameters()), "unwanted gradient accumulation")
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--dest", type=Path, required=True)
    p.add_argument("--uuid", required=True)
    a = p.parse_args()
    require(torch.cuda.device_count() == 1 and a.uuid.removeprefix("GPU-") ==
            str(torch.cuda.get_device_properties(0).uuid).removeprefix("GPU-"), "unexpected GPU")
    torch.manual_seed(491)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    rows = []
    provenance_log = {}
    for task in PRIMARY:
        d = a.out/"shared"/task
        data, records = read_inputs(d, "cuda")
        model = build_readout("hybrid", data["c"].shape[1], "cuda")
        for seed in range(3):
            key = f"hybrid_s{seed}"
            provenance(records[key]["manifest"])
            digest = strict_checkpoint(model, records[key], a.weights, data)
            provenance_log[task+"/"+key] = dict(weight=digest, ready=sha(d/"ready.json"))
            for split in ("train", "val"):
                idx = torch.where(data["grad"])[0]
                idx = idx[idx >= data["nval"]] if split == "train" else idx[idx < data["nval"]]
                require(len(idx) == (128 if split == "train" else 192), "unmatched decision rows")
                for tau in TAU:
                    rows.extend(paired(model, data, idx, tau, split, task, seed))
            print(task, seed, "window identities unchanged, 10 aggregate VJPs", flush=True)
    table(a.dest/"batch_vjp.csv", rows)
    save(a.dest/"receipt.json", dict(sha256=sha(a.dest/"batch_vjp.csv"), source=sha(__file__),
                                     torch=str(torch.__version__), uuid=a.uuid,
                                     vram=torch.cuda.max_memory_allocated(), files=provenance_log))


if __name__ == "__main__":
    main()
