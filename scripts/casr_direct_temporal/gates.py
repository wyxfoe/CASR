"""Matched Direct temporal execution gates. No metric, score or relative ranking controls release."""
from __future__ import annotations

import argparse
import os
from pathlib import Path

from adaptive_plan import authorize, digest, emit, encoded, read, require, sha
from scripts.casr_st.spec import PARENT, PARAMETERS, config, TASK, SAMPLING, cache_root
from scripts.casr_st.protocol import ROOT, verify_short


def extra_sources():
    names = ["casr_st/spec.py", "casr_st/protocol.py", "casr_st/replay.py", "casr_st/gates.py",
             "casr_st/features/__init__.py", "casr_st/short_bank.py",
             "adaptive_infer.py", "adaptive_client.py", "adaptive_timing.py"]
    names += ["adaptive_tac_archive.py","casr_direct_temporal/protocol.py","casr_direct_temporal/gates.py",
              "casr_direct_temporal/model/__init__.py","casr_direct_temporal/engine/__init__.py",
              "casr_direct_temporal/engine/fit.py","casr_direct_temporal/engine/replay.py"]
    return {"scripts/"+k: sha(ROOT/"scripts"/k) for k in names}


def reference(run, mode, seed):
    c = run/"control"
    return read(c/"parents.json")[f"{PARENT[mode]}_s{seed}"]


def check_initial(run, model, seed, bank, hashes, report):
    c = run/"control"
    p = read(c/"protocol.json")
    m = model.mode
    old = reference(run, m, seed)
    from adaptive_policy import tensor_hashes
    require(model.task == TASK and model.parent_mode == PARENT[m] and model.ablation == m
            and model.input_spec == config(m) and model["memory"].spatial_rule == config(m)["spatial_rule"] and model["casr"].mode == model.parent_mode
            and model["casr"].direct == (PARENT[m] == "D")
            and model["casr"].correction == (PARENT[m] == "NF") and hashes == old["init_tensors"]
            and report["initial"][f"{m}_s{seed}"] == digest(hashes)
            and report["modes"][m]["stage2"]["n_active"] == PARAMETERS[PARENT[m]]
            and sum(q.numel() for q in model.parameters()) == PARAMETERS[PARENT[m]]
            and bank.cache_sha == p["banks"][SAMPLING[m]] and tensor_hashes(bank.norm) == old["stats_sha256"]
            and os.environ["CASR_GIT_REVISION"] == report["git"] == p["training_revision"]
            and os.environ["CASR_PACKAGE_SHA256"] == report["package"] == p["source_manifest"]
            and report["protocol_sha256"] == sha(c/"protocol.json"), "matched initialization or cache gate")


def check_terminal(run, info, audit):
    m = info["mode"]
    ref = reference(run, m, info["seed"])
    require(audit["streams"] == ref["streams"] and info["init_sha256"] == digest(ref["init_tensors"])
            and info["stats_sha256"] == ref["stats_sha256"]
            and audit["activity"]["8000"]["connected"] == PARAMETERS[PARENT[m]]
            and audit["activity"]["8000"]["n_active"] == PARAMETERS[PARENT[m]],
            "unmatched RNG streams, initial state, normalization or disconnected model")


def check_payload(run, mode, seed, plan, done, payload):
    """Check semantic identity in addition to tensor compatibility on every new load."""
    from adaptive_train import HASH_FILES
    folder = run/"train"/TASK/f"{mode}_s{seed}"
    meta = read(folder/"manifest.json")
    p = read(run/"control/protocol.json")
    expected = {**{f: sha(ROOT/f) for f in HASH_FILES}, **extra_sources()}
    require(sha(folder/"manifest.json") == done["sha256"]["manifest.json"] and
            p["source_manifest"] == done["source_manifest"] == meta["source_manifest"]
            and meta["split_sha256"] == done["split_sha256"] == p["split_sha256"]
            and meta["init_tensors"] == reference(run, mode, seed)["init_tensors"],
            "missing or changed training provenance")
    for identity in (meta, done, payload):
        require(identity["task"] == TASK and identity["mode"] == identity["ablation_id"] == mode
                and identity["seed"] == seed and identity["parent_mode"] == PARENT[mode]
                and identity["readout"] == config(mode) and identity["git"] == p["training_revision"]
                and all(identity[k] == v for k,v in config(mode).items())
                and identity["cache_sha256"] == p["banks"][SAMPLING[mode]] and identity["sensor_sha256"] == p["sensor_sha256"]
                and identity["config_hash"] == plan["config_hash"]
                and identity["protocol_sha256"] == sha(run/"control/protocol.json")
                and identity["source_sha256"] == expected, "deployment or ablation identity")
    check_terminal(run, meta, done)


def check_release(run, mode, seed, proof):
    require(proof["task"] == TASK and proof["mode"] == mode == proof["ablation_id"] and proof["seed"] == seed
            and proof["parent_mode"] == PARENT[mode] and proof["protocol_sha256"] == sha(run/"control/protocol.json")
            and all(proof[k] == v for k,v in config(mode).items())
            and proof["revision"] == proof["train_revision"] == read(run/"control/protocol.json")["training_revision"]
            and proof["bank_sha256"] == read(run/"control/protocol.json")["banks"][SAMPLING[mode]] and proof["valid"] and proof["mixed"]["valid"]
            and proof["mixed"]["observer_exact"] and [r["t"] for r in proof["rows"]] == [0, 4, 52]
            and all(r["valid"] and r["exact_singleton"] and r["arm_max_mrad"] <= 5
                    and r["grip_max"] <= .05 for r in proof["rows"]), "unverified native deployment")


def preflight(run):
    import torch
    from adaptive_bank import Bank
    from scripts.casr_direct_temporal.engine import execution
    from scripts.casr_direct_temporal.model import check_modes as check_bank
    execution(run, TASK)
    from adaptive_check import check_modes
    from adaptive_policy import make_policy, tensor_hashes
    from adaptive_train import levels
    from adaptive_probe import capture_initial
    c = run/"control"
    require(os.environ["CASR_RUN"] == str(run) and os.environ["CASR_LEASE"]
            and torch.cuda.device_count() == 1, "exclusive lease")
    p = read(c/"protocol.json")
    require(p["training_revision"] == os.environ["CASR_GIT_REVISION"]
            and p["source_manifest"] == os.environ["CASR_PACKAGE_SHA256"], "unchecked source")
    device = torch.device("cuda:0")
    for mode in PARENT:
        authorize(run, TASK, mode, 0)
    synthetic = check_modes(TASK, device, casr_st=True)
    emit(c/"synthetic_gpu.json", encoded(synthetic))
    banks = {}
    actual = dict(task=TASK, device=str(device), torch=str(torch.__version__), modes={}, matched={})
    for horizon in ("current", "short"):
        modes = tuple(m for m in PARENT if SAMPLING[m] == horizon)
        folder = cache_root(run, modes[0])
        bank = Bank(folder, TASK, device, mode=modes[0])
        require(bank.cache_sha == p["banks"][horizon] and len(set(bank.ids[:bank.nt, 0])) == 80
                and len(set(bank.ids[bank.nt:, 0])) == 10, "changed datasets")
        if horizon == "short":
            import numpy as np
            old = banks["current"]
            require(verify_short(folder/TASK, old.manifest) == bank.cache_sha and
                    all(np.array_equal(getattr(old, k), getattr(bank, k)) for k in ("ids","q","y"))
                    and all(torch.equal(old.features[k], v) for k,v in bank.features.items() if k != "past")
                    and "past" not in old.features and "past" in bank.features,
                    "short must change only the strictly past frames")
        result = check_bank(bank, modes[0], device=device)
        actual["modes"].update(result["modes"])
        actual["matched"][horizon] = result["matched"]
        banks[horizon] = bank
    initial = {}
    for mode in PARENT:
        bank = banks[SAMPLING[mode]]
        for seed in (0, 1, 2):
            net = make_policy(mode, TASK, seed, device)
            hashes = tensor_hashes(net.state_dict())
            ref=reference(run, mode, seed)
            require(hashes == ref["init_tensors"] and tensor_hashes(bank.norm)==ref["stats_sha256"]
                    and digest(hashes)==ref["spatial_match"]["init"], "parent tensor identity")
            initial[f"{mode}_s{seed}"] = digest(hashes)
            if seed == 0:
                marks = levels(net, bank, bank.probe_indices(), 0, capture_initial(net))
                require(len(marks) == 3 and all(z["mode"] == mode for z in marks), "probe mode")
            del net
    actual.update(banks=p["banks"], initial=initial, package=p["source_manifest"],
                  git=p["training_revision"], protocol_sha256=sha(c/"protocol.json"))
    emit(c/"preflight_recog07.json", encoded(actual))
    print("Matched all six initial states, original train normalization and active paths.", flush=True)


def accept(run, mode, seed):
    import torch
    from adaptive_policy import tensor_hashes
    from recog07_freeze_train_resume import schedule
    key = authorize(run, TASK, mode, seed)
    root = run/"train"/TASK/f"{mode}_s{seed}"
    done = read(root/"completed.json")
    require(done["optimizer_steps"] == done["steps"] == 8000 and done["windows"] == 8000*128
            and all(sha(root/n) == v for n,v in done["sha256"].items()), "damaged training packet")
    ck = torch.load(root/"model.pt", weights_only=True, map_location="cpu")
    check_payload(run, mode, seed, key, done, ck)
    recovery = torch.load(root/"resume.pt", weights_only=True, map_location="cpu")
    require(recovery["step"] == ck["step"] == 8000 and recovery["schedule"] == schedule(8000)
            and recovery["manifest"] == sha(root/"manifest.json") and recovery["rng"]
            and recovery["optimizer"]["state"] and all(int(s["step"]) == 8000
                 for s in recovery["optimizer"]["state"].values())
            and tensor_hashes(ck["state_dict"]) == tensor_hashes(recovery["state_dict"])
            and tensor_hashes(ck["norm"]) == done["stats_sha256"]
            and tensor_hashes({s: recovery[s] for s in ("order", "noise", "tau")}) == done["streams"],
            "incomplete restart state or changed terminal weights")
    return sha(root/"completed.json")


def release(run, mode, seed):
    # Each model can be released independently of other keys or scores.
    receipt=accept(run, mode, seed)
    result=dict(task=TASK,mode=mode,seed=seed,engineering_accepted=True,receipt=receipt,
                protocol_sha256=sha(run/"control/protocol.json"))
    emit(run/"control"/f"accepted_{mode}_s{seed}.json",encoded(result))
    print("ACCEPTED", mode, seed, receipt, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("run", type=Path)
    p.add_argument("--accept", choices=list(PARENT))
    p.add_argument("--seed", type=int, choices=range(3))
    args = p.parse_args()
    if args.accept is None and args.seed is None:
        preflight(args.run)
    elif args.accept is not None and args.seed is not None:
        release(args.run, args.accept, args.seed)
    else:
        p.error("provide both --accept and --seed, or neither")
