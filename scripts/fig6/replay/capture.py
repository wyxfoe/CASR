"""Private child of recover. One serial native Worker on the assigned H200. No service or warm-up."""
from __future__ import annotations

from collections import defaultdict
from contextlib import ExitStack
from importlib import import_module
import os
from pathlib import Path
import time

import numpy as np

from scripts.adaptive_plan import read, require, sha
from .common import (BANK, ENVIRONMENT, OUTPUTS, REVISION, RUN, TASK, compare, fingerprint, frozen, identity,
                     match, packet_for, verify_code)
from .journal import permit, put, validate
from .lease import card_hash, grant_ok, verify_inherited_lock
from .queue import check_request, read_audit, source_id


class Hooks:
    """Only retain references. The callbacks never replace a module's input or output."""

    def __init__(self, mode):
        require(mode in ("V", "NF"), "unknown replay mode")
        self.mode, self.rows = mode, defaultdict(list)

    def install(self, model, stack):
        readout = model["casr"]
        require(readout.mode == self.mode and not readout.direct and not readout.shared
                and readout.correction == (self.mode == "NF") and readout.observer is None
                and not readout.training, "unexpected readout")
        projections = dict(current=readout.attn_cur, history=readout.attn_hist)
        fields = dict(current_out="c", history_out="r", valid="valid", x="x", y="y", gh="gh")
        if self.mode == "NF":
            projections["touch"] = readout.attn_q
            fields.update(touch_out="u", gq="gq")

        def clock(module, args):
            if not self.rows["tau"]:
                self.rows["start"].append(args[0])
            self.rows["tau"].append(args[1])

        def query(module, args):
            self.rows["query_input"].append(args[0])

        def observe(module, args, result):
            for name, key in fields.items():
                self.rows[name].append(module.observer[key])

        def projection(name):
            def save(module, args, result):
                self.rows[name].append(result)
            return save

        stack.callback(model["net"].register_forward_pre_hook(clock).remove)
        stack.callback(readout.norm_q.register_forward_pre_hook(query).remove)
        stack.callback(readout.register_forward_hook(observe).remove)
        for branch, layer in projections.items():
            for suffix in "qkv":
                hook = getattr(layer, suffix).register_forward_hook(projection(branch + "_" + suffix))
                stack.callback(hook.remove)

    def collect(self, reply):
        import torch

        require("tau" in self.rows and all(len(v) == (1 if k == "start" else 20)
                                           for k, v in self.rows.items()), "hook counts")
        grid = torch.linspace(0, 1, 11, device=self.rows["tau"][0].device)
        expected = torch.stack((grid[:-1], grid[:-1] + grid.diff() / 2), dim=1).flatten()
        require(torch.equal(torch.cat(self.rows["tau"]), expected), "native solver times")
        raw = {k: torch.cat(v).detach().cpu().numpy() for k, v in self.rows.items()}
        require(fingerprint(raw.pop("start")[0]) == fingerprint(reply["noise"]), "initial noise mismatch")
        for i, name in ((2, "gh"), (1, "gq")):
            if name == "gh" or self.mode == "NF":
                require(np.array_equal(raw.pop(name), reply["gates"][..., i:i+1]), "observer gate mismatch")
        return dict(raw, **{k: reply[k] for k in OUTPUTS})


def native_modules(run):
    src = (run / "src" / REVISION).resolve()
    require(run.name == RUN and Path.cwd() == src and os.environ["CASR_GIT_REVISION"] == REVISION,
            "wrong deployment root")
    verify_code(src)
    for name in ("scripts.adaptive_plan", "adaptive_plan", "adaptive_infer", "adaptive_client",
                 "adaptive_sensors", "adaptive_policy", "scripts.adaptive_policy", "openvitac_fm",
                 "train_casr_crossed", "scripts.train_policy", "scripts.eval_policy",
                 "tacloop.adaptive_readout", "tacloop.video_memory", "tacmind_features"):
        filename = name.replace(".", "/") if "." in name else "scripts/" + name
        require(Path(import_module(name).__file__).resolve() == (src / (filename + ".py")).resolve(),
                "module outside verified deployment " + name)
    return import_module("adaptive_infer")


def plan_one(worker, job, packet, packed, folder):
    hooks = Hooks(job["replay_mode"])
    with ExitStack() as stack:
        hooks.install(worker.model, stack)
        put(folder / "invoked.json", dict(epoch_ns=time.time_ns(), job_id=job["job_id"]))
        reply = worker.plan(job["scene"], job["request_t"], packet)
    # Keep the unaltered response even if checking the hooks or SDPA subsequently fails.
    np.savez(folder / "response.npz", **{k: reply[k] for k in OUTPUTS})
    raw = hooks.collect(reply)
    np.savez(folder / "raw.npz", **raw)
    comparison = compare(raw, packed, job)
    put(folder / "comparison.json", comparison)
    response, sdpa = validate(raw, job, packed)
    return dict(status="complete", response=response, sdpa=sdpa, raw_sha256=sha(folder / "raw.npz"))


def capture(plan, grant):
    import torch

    run, inputs, root = (Path(plan[k]) for k in ("run", "inputs", "root"))
    require(torch.__version__ == ENVIRONMENT["torch"] and torch.version.cuda == "12.6"
            and torch.cuda.device_count() == 1 and torch.cuda.get_device_name(0) == ENVIRONMENT["device"],
            "one assigned H200 with the original runtime required")
    native = native_modules(run)
    records, models = read_audit(root)
    jobs = {r["job_id"]: identity(r) for r in frozen(Path(plan["reference"]))["replay_jobs"]}
    worker = native.Worker(run, TASK)
    require(worker.bank_sha == BANK and not worker.vm.training and not worker.net.training,
            "incorrect deployed encoders")
    completed = set(plan["sources"])
    for row in plan["selected"]:
        grant_ok(grant, plan["ledger_sha256"])
        job = jobs[row["job_id"]]
        jid, mode, seed = job["job_id"], job["replay_mode"], job["train_seed"]
        require(jid in grant["jobs"] and (job["role"] == "self" or source_id(job) in completed),
                "unassigned or missing source")
        packed, info = check_request(inputs, job, match(records, archive_key=job["archive_key"],
                                                        request_t=job["request_t"]))
        require(plan["models"][f"{mode}_s{seed}"] == job["replay_checkpoint_sha256"]
                and info[job["role"] + "_ready"] and info["packet_sha256"] == row["packet_sha256"]
                and not (root / "03_attention" / jid).exists(), "blocked or already completed")
        packet = packet_for(mode, packed, info["input_sha256"])
        model = match(models, mode=mode, seed=seed)
        request = dict(task=TASK, mode=mode, seed=seed, scene=job["scene"])
        noise = native.keyed_noise(TASK, job["scene"], job["request_t"], 0)
        require(fingerprint(noise.numpy()) == info["noise_sha256"] and
                sha(native.check_file(run, TASK, mode, seed)) == model["deploy_sha256"] and
                native.handshake(worker, request) == dict(request, checkpoint_sha256=job["replay_checkpoint_sha256"],
                                                          revision=REVISION) and not worker.model.training and
                torch.get_float32_matmul_precision() == "high", "unexpected checkpoint, noise or precision")
        journal = Path(plan["journal"])
        retry = grant.get("retry", {}).get(jid)
        attempt = permit(journal, job, info["packet_sha256"], retry)
        folder = journal / "jobs" / jid / f"{attempt:04d}"
        folder.mkdir(mode=0o700, parents=True)
        header = dict(job=job, revision=REVISION, environment=ENVIRONMENT, model_sha256=worker.weight,
                      packet_sha256=info["packet_sha256"], card_sha256=card_hash(grant["uuid"]),
                      probe6_card_sha256=plan["probe6_card_sha256"], capture_sha256=sha(__file__),
                      retry=retry, epoch_ns=time.time_ns(), ledger_sha256=plan["ledger_sha256"])
        put(folder / "start.json", header)
        try:
            grant_ok(grant, plan["ledger_sha256"])
            outcome = plan_one(worker, job, packet, packed, folder)
        except BaseException as exc:
            status = "infrastructure" if isinstance(exc, (OSError, RuntimeError, KeyboardInterrupt)) else "failed_validation"
            put(folder / "result.json", dict(status=status, error_class=type(exc).__name__,
                start_sha256=sha(folder / "start.json"), invocation_recorded=(folder / "invoked.json").is_file()))
            raise
        put(folder / "result.json", dict(outcome, start_sha256=sha(folder / "start.json"),
                                          epoch_ns=time.time_ns(), invocation_recorded=True))
        completed.add(jid)
        print("captured", jid, flush=True)


def main():
    path = Path(os.environ["FIG6_PRIVATE_PLAN"])
    require(sha(path) == os.environ["FIG6_PLAN_SHA256"], "changed plan")
    plan = read(path)
    grant = read(plan["grant"])
    require(sha(plan["grant"]) == plan["grant_sha256"], "changed assignment")
    grant_ok(grant, plan["ledger_sha256"])
    base = Path(plan["run"]).parent
    verify_inherited_lock(base, grant, int(os.environ["FIG6_LOCK_FD"]))
    capture(plan, grant)


if __name__ == "__main__":
    main()
