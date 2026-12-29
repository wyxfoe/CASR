"""Controller-only H200 extraction. Exactly one native plan per frozen request, no service."""
from __future__ import annotations

import argparse
from collections import defaultdict
from contextlib import ExitStack
import os
from pathlib import Path

import numpy as np
import torch

from scripts.adaptive_plan import authorize, require, sha
from .evidence import (INPUTS, OUTPUTS, PACKAGE, REVISION, RUN, TICKS, fingerprint,
                       packets, seal, verified, verify, verify_list)


class Capture:
    """Keep references only. No replacement outputs, extra projections or SDPA calls."""

    def __init__(self):
        self.rows = defaultdict(list)

    def install(self, model, stack):
        read = model["casr"]
        require(read.mode == "NF" and not read.direct and read.correction
                and not read.shared and read.observer is None, "unexpected readout")
        rows = self.rows

        def clock(module, args):
            rows["tau"].append(args[1])
            if len(rows["tau"]) == 1:
                rows["start"].append(args[0])

        def capture_input(module, args):
            rows["query_input"].append(args[0])

        def collect(module, args, result):
            record = module.observer  # supplied by the original Worker.plan
            for name, key in (("current_out", "c"), ("touch_out", "u"), ("history_out", "r"),
                              ("valid", "valid"), ("x", "x"), ("y", "y"),
                              ("gq", "gq"), ("gh", "gh")):
                rows[name].append(record[key])

        def save(name):
            def hook(module, args, result):
                rows[name].append(result)
            return hook

        stack.callback(model["net"].register_forward_pre_hook(clock).remove)
        stack.callback(read.norm_q.register_forward_pre_hook(capture_input).remove)
        stack.callback(read.register_forward_hook(collect).remove)
        for branch, module in (("current", read.attn_cur), ("touch", read.attn_q),
                               ("history", read.attn_hist)):
            for label in "qkv":
                hook = getattr(module, label).register_forward_hook(save(branch + "_" + label))
                stack.callback(hook.remove)

    def arrays(self, reply, length):
        # Materialize only after the native target, noise and all gates have matched.
        require(all(len(v) == (1 if k == "start" else 20) for k, v in self.rows.items()),
                "unexpected number of velocity or projection calls")
        data = {k: torch.cat(v).cpu().numpy() for k, v in self.rows.items()}
        require(fingerprint(data.pop("start")[0]) == fingerprint(reply["noise"]), "initial FM input")
        require(np.all(data["valid"] == (length > 0)), "sample mask mismatch")
        grid = torch.linspace(0, 1, 11, device=self.rows["tau"][0].device)
        times = torch.stack((grid[:-1], grid[:-1] + grid.diff() / 2), dim=1).flatten()
        require(torch.equal(torch.cat(self.rows["tau"]), times), "midpoint clock mismatch")
        gates = reply["gates"]
        require(np.all(gates[:, :, 0] == -1)
                and np.array_equal(gates[:, :, 1:], np.concatenate((data.pop("gq"), data.pop("gh")), 2)),
                "observer gate order or precision")
        return dict(data, gates=gates)


def one(worker, scene, record, packet, expected):
    t = record["t"]
    verify(packet, INPUTS, record["inputs"])
    capture = Capture()
    with ExitStack() as cleanup:
        capture.install(worker.model, cleanup)
        reply = worker.plan(scene, t, packet)
    verify(reply, OUTPUTS, record["outputs"])
    for name in OUTPUTS:
        require(reply[name].tobytes() == expected[name].tobytes(), "nonidentical " + name)
    return capture.arrays(reply, int(packet["length"]))


def inputs(run, folder):
    import adaptive_infer as native

    source = run / "src" / REVISION
    require(run.name == RUN and os.environ.get("CASR_GIT_REVISION") == REVISION
            and Path(native.__file__).resolve() == (source / "scripts/adaptive_infer.py").resolve()
            and sha(source / "source.sha256") == PACKAGE, "use the original deployed source")
    verify_list(source, "source.sha256")
    groups = []
    for scene in TICKS:
        path = folder / str(scene)
        meta = verified(path, "NF packets")
        require(meta["scene"] == scene and authorize(run, "recog07", "NF", 1, scene)["config_hash"]
                == meta["config_hash"] and sha(native.check_file(run, "recog07", "NF", 1))
                == meta["deploy_sha256"] and sha(run / "train/recog07/NF_s1/completed.json")
                == meta["train_receipt_sha256"], "unexpected deployment or training receipt")
        payloads = packets(path, meta)
        for r in meta["requests"]:
            eps = native.keyed_noise("recog07", scene, r["t"], 0).numpy()
            require(fingerprint(eps) == r["outputs"]["noise"], "different noise before inference")
        groups.append((meta, payloads))
    return groups


def run_probe(run, folder, out):
    import adaptive_infer as native

    require(not out.exists() and not out.resolve().is_relative_to(run.resolve()),
            "choose a new isolated output outside the historic run")
    groups = inputs(run, folder)
    require(torch.__version__ == "2.7.0+cu126" and torch.version.cuda == "12.6"
            and torch.cuda.device_count() == 1 and torch.cuda.get_device_name(0) == "NVIDIA H200",
            "expected one leased H200 and the original CUDA/PyTorch")
    worker = native.Worker(run, "recog07")
    precision = torch.get_float32_matmul_precision()
    require(precision == "high", "unexpected native FP32 precision")
    out.mkdir(mode=0o700, parents=True)
    for meta, payloads in groups:
        scene = meta["scene"]
        selected = native.handshake(worker, meta)
        require(all(meta[k] == v for k, v in selected.items())
                and worker.bank_sha == meta["cache_sha256"] and not worker.model.training,
                "different deployment identity")
        target = out / str(scene)
        target.mkdir(mode=0o700)
        for r, (packet, expected) in zip(meta["requests"], payloads, strict=True):
            arrays = one(worker, scene, r, packet, expected)
            np.savez_compressed(target / f't{r["t"]:03}.npz', **arrays)
            print("Exact archived input, noise, target and gates", scene, r["t"], flush=True)
        seal(target, dict(meta, kind="NF projections", device=torch.cuda.get_device_name(),
                          torch=str(torch.__version__), precision=precision, package_sha256=PACKAGE,
                          probe_sha256=sha(__file__), packets_sha256=sha(folder / str(scene) / "manifest.json")))
    (out / "READY").touch(exist_ok=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("run", "packets", "out"):
        parser.add_argument("--" + arg, type=Path, required=True)
    args = parser.parse_args()
    run_probe(args.run, args.packets, args.out)
