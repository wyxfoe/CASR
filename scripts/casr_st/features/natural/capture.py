"""Operator-run H200 capture, one unmodified native Worker.plan per new observation."""
from __future__ import annotations

import argparse
from collections import defaultdict
from contextlib import ExitStack
from importlib import import_module
import os
from pathlib import Path
import sys

import numpy as np

from scripts.adaptive_plan import require, sha
from scripts.paper_nf.E.evidence import PACKAGE, REVISION, RUN, fingerprint, verify_list
from .schedule import REUSE, options, packets, publish, selection, verified
from .trace import compact, read_maps, response


class Capture:
    """Only retain references while the original solver and observer run."""

    def __init__(self, mode):
        self.mode = mode
        self.rows = defaultdict(list)

    def install(self, model, stack):
        read = model["casr"]
        require(read.mode == self.mode and read.direct == (self.mode == "D")
                and read.correction == (self.mode == "NF") and not read.shared
                and read.observer is None and not read.training, "unexpected readout")
        modules = dict(current=read.attn_cur, history=read.attn_hist)
        fields = dict(current_out="c", history_out="r", valid="valid", x="x", y="y", gh="gh")
        if read.correction:
            modules.update(touch=read.attn_q)
            fields.update(touch_out="u", gq="gq")
        if read.direct:
            modules.update(touch=read.attn_f)
            fields.update(touch_out="a", gf="gf", f="f")
        rows = self.rows

        def clock(module, args):
            if not rows["tau"]:
                rows["start"].append(args[0])
            rows["tau"].append(args[1])

        def query(module, args):
            rows["query_input"].append(args[0])

        def collect(module, args, result):
            for name, key in fields.items():
                rows[name].append(module.observer[key])

        def save(name):
            def hook(module, args, result):
                rows[name].append(result)
            return hook

        stack.callback(model["net"].register_forward_pre_hook(clock).remove)
        stack.callback(read.norm_q.register_forward_pre_hook(query).remove)
        stack.callback(read.register_forward_hook(collect).remove)
        if read.direct:
            stack.callback(read.instant.register_forward_hook(save("instant_out")).remove)
        for name, module in modules.items():
            for label in "qkv":
                hook = getattr(module, label).register_forward_hook(save(name + "_" + label))
                stack.callback(hook.remove)

    def arrays(self, reply, n):
        import torch

        require("tau" in self.rows and all(len(v) == (1 if k == "start" else 20)
                                           for k, v in self.rows.items()), "wrong hook call count")
        grid = torch.linspace(0, 1, 11, device=self.rows["tau"][0].device)
        expected = torch.stack((grid[:-1], grid[:-1] + grid.diff() / 2), dim=1).flatten()
        require(torch.equal(torch.cat(self.rows["tau"]), expected), "midpoint clock mismatch")
        data = {k: torch.cat(v).cpu().numpy() for k, v in self.rows.items()}
        require(fingerprint(data.pop("start")[0]) == fingerprint(reply["noise"]), "initial noise")
        for i, gate in enumerate(("gf", "gq", "gh")):
            if gate in data:
                require(np.array_equal(data.pop(gate), reply["gates"][..., i:i+1]), "observer gate")
        return compact(data, reply, self.mode, n)


def one(worker, meta, record, packet, expected, folder, header):
    """Publish every valid observation once, retaining differing replies for review."""
    t, n = record["t"], record["executed"]
    require((meta["mode"], meta["seed"], meta["scene"], t) not in REUSE, "reuse only")
    if folder.exists():
        return verified(folder, header)["status"]
    capture = Capture(meta["mode"])
    with ExitStack() as cleanup:
        capture.install(worker.model, cleanup)
        reply = worker.plan(meta["scene"], t, packet)
    audit = response(reply, expected, record)
    data = capture.arrays(reply, n)
    maps, errors = read_maps(data, meta["mode"], n)
    with publish(folder, dict(header, **audit, reconstruction=errors)) as work:
        np.savez_compressed(work / "trace.npz", **data)
        np.savez_compressed(work / "attention.npz", **maps)
    if audit["status"] != "exact":
        print("replay_mismatch", meta["key"], t, audit["differences"], flush=True)
    return audit["status"]


def deployment(root):
    root = root.resolve()
    require(os.environ.get("CASR_GIT_REVISION") == REVISION
            and sha(root / "source.sha256") == PACKAGE, "expected the original Adaptive package")
    verify_list(root, "source.sha256")
    sys.path[:0] = [str(root / "scripts"), str(root)]
    for name in ("adaptive_infer", "adaptive_client", "adaptive_sensors", "adaptive_policy",
                 "adaptive_plan", "openvitac_fm", "train_casr_crossed", "scripts.adaptive_policy",
                 "scripts.train_policy", "scripts.eval_policy", "tacloop.adaptive_readout",
                 "tacloop.video_memory"):
        path = name.replace(".", "/") if "." in name else "scripts/" + name
        require(Path(import_module(name).__file__).resolve() == (root / (path + ".py")).resolve(),
                "wrong deployed module " + name)
    return sys.modules["adaptive_infer"]


def authorize(native, run, meta):
    task, mode, seed = meta["task"], meta["mode"], meta["seed"]
    require(run.name == RUN and native.authorize(run, task, mode, seed, meta["scene"])["config_hash"]
            == meta["config_hash"] and native.authorize(run, task, mode, seed)["config_hash"]
            == meta["train_config_hash"] and sha(native.check_file(run, task, mode, seed))
            == meta["deploy_sha256"] and sha(run / "train" / task / f"{mode}_s{seed}/completed.json")
            == meta["train_receipt_sha256"], "wrong signed plan or deployment receipt")


def capture_header(meta, record, folder):
    return dict(meta, request=record, kind="natural_capture", packets_sha256=sha(folder / "manifest.json"),
                device="NVIDIA H200", torch="2.7.0+cu126", precision="high", package_sha256=PACKAGE,
                capture_sha256=sha(__file__), trace_sha256=sha(Path(__file__).with_name("trace.py")))


def run(args):
    import torch

    groups = selection(args)
    require(all(not args.out.resolve().is_relative_to(p.resolve()) for p in
                (args.run, args.deployment_root, args.packets)), "use a separate output tree")
    native = deployment(args.deployment_root)
    worker = None
    failures = []
    for meta, rows in groups:
        authorize(native, args.run, meta)
        source = args.packets / meta["key"]
        payloads = list(packets(source, meta, rows))
        for record, _, _ in payloads:
            noise = native.keyed_noise(meta["task"], meta["scene"], record["t"], 0).numpy()
            require(fingerprint(noise) == record["outputs"]["noise"], "draw 0 noise mismatch")
        if args.check_only:
            print("CPU preflight", meta["key"], len(payloads), flush=True)
            continue
        if worker is None:
            require(torch.__version__ == "2.7.0+cu126" and torch.version.cuda == "12.6"
                    and torch.cuda.device_count() == 1 and torch.cuda.get_device_name(0) == "NVIDIA H200",
                    "expected one assigned H200 and the original PyTorch/CUDA")
            worker = native.Worker(args.run, "recog07")
        identity = native.handshake(worker, meta)
        require(all(meta[k] == v for k, v in identity.items()) and worker.bank_sha == meta["cache_sha256"]
                and not worker.model.training and torch.get_float32_matmul_precision() == "high",
                "unexpected model, cache or precision")
        for record, packet, expected in payloads:
            folder = args.out / meta["key"] / f"t{record['t']:03d}"
            header = capture_header(meta, record, source)
            status = one(worker, meta, record, packet, expected, folder, header)
            print(status, meta["key"], record["t"], record["executed"], flush=True)
            if status != "exact":
                failures.append((meta["key"], record["t"]))
    require(not failures, f"quarantined replay mismatches {failures}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    options(parser)
    for name in ("run", "deployment-root", "packets"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--check-only", action="store_true", help="CPU plan, source, packet and noise checks")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
