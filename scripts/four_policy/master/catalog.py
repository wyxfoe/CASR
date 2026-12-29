"""Summarize verified private training packets without including hosts, paths or UUIDs."""
import argparse
import json
import math
from pathlib import Path
import re

from .plan import (ALL, TRAIN, PHYSICS, T, U, read, require, sha, table, training, verify_plan)


def read_json(p):
    return json.loads(p.read_text())


def keys(r):
    return r["task"], r["method"], int(r["train_seed"])


def summarize(root, k, digest):
    t, m, s = k
    job = training(k)
    name = job["key"]
    ctl = root/"control"
    cert = ctl/"verified"/(name+".json")
    sig = read_json(cert)
    path = root/job["folder"]
    sealed = path/"completed.json"
    stamp = read_json(sealed)
    raw = read_json(path/"manifest.json")
    proof = read_json(path/"preflight.json")["evidence"]
    cfg = raw["config"]
    last = read_json(path/"trained.json")
    h = stamp["sha256"]
    method = job["method"]
    dp = method == "diffusion"
    require(sig["verified"] is True and sig["plan_sha256"] == digest and sig["train"] == name
            and sig["task"] == t == raw["task"] and sig["seed"] == s == raw["seed"]
            and sig["method"] == method == raw["policy"] and sig["git"] == raw["git"]
            and sig["archive_sha256"] == raw["archive"] and sha(sealed) == sig["completed_sha256"]
            and h["model.safetensors"] == sig["checkpoint_sha256"] and h["manifest.json"] == sig["manifest_sha256"]
            and h["val.npz"] == sig["validation_sha256"], f"certificate mismatch {name}")
    require(all(Path(f).name == f and sha(path/f) == h[f] for f in h), f"broken packet {name}")
    require(last["steps"] == stamp["steps"] == cfg["steps"] == sig["steps"] == 8000
            and last["order_sha256"] == stamp["order_sha256"] == raw["order_sha256"]
            and raw["sampler_seed"] == 1000+s and cfg["batch"] == 128 and cfg["horizon"] == 16
            and raw["device"] == sig["training_hardware"] and [raw["train"], raw["val"]] == PHYSICS[t]["windows"],
            f"training record {name}")
    weights = raw["weights"] if t == T else raw["final_weights"]
    offset = int(t == U)-int(dp)
    require(weights == ("final_ema" if t == T else "ema" if dp else "model")
            and cfg["label_offsets"] == list(range(offset, offset+16))
            and cfg["n_obs_steps"] == 1+int(dp) and cfg["state_dim"] == PHYSICS[t]["state"]
            and [cfg["prefix_start"], cfg["prefix_start"]+cfg["prefix"]] == PHYSICS[t]["execute"][method]
            and cfg["sampling"] == ("DDIM 20, train T=100, clip_sample=False" if dp else "zero latent"),
            f"readout {name}")
    channels = ["observation.images."+x for x in ("front", "wrist", "left", "right")]
    require(cfg["keys"] == channels and set(proof["streams"]) == set(channels)
            and proof["updates"] == 0 and proof["batch"] == 128 and proof["reload_max_error"] <= 1e-6,
            f"preflight {name}")
    lease = sig["lease"]
    folder = ctl/"fit_evidence"/"ledger"/name/lease
    entered = read_json(folder/"entered.json")
    require(entered["job"] == job and entered["revision"] == raw["git"] and entered["plan_sha256"] == digest
            and sha(ctl/"fit_evidence"/"logs"/(lease+".log")) == sig["log_sha256"]
            and (ctl/"fit_evidence"/"leases"/lease/"exitcode").read_text().strip() == "0",
            f"training lease {name}")
    row = dict(task=t, method=m, train_seed=s, status="verified_supplement",
               registered=root.name+"/"+job["folder"], revision=raw["git"], steps=8000, batch=128,
               checkpoint_sha256=h["model.safetensors"], config_sha256=raw["config_sha256"],
               manifest_sha256=h["manifest.json"], completed_sha256=sha(sealed), split_sha256=raw["split_sha256"],
               normalization="stats_sha256="+raw["stats_sha256"], version=root.name,
               label=PHYSICS[t]["labels"][method]+" at index 0", identity="weights+train+adapter")
    fields = ["initialization_sha256", "order_sha256", "stats_sha256", "sampler_seed", "params", "train", "val",
              "device", "torch", "cuda", "diffusers"]
    extra = dict(task=t, method=m, train_seed=s, train_key=name, weights=weights, lease=lease, exitcode=0,
                 phase=entered["phase"], start_utc=entered["start"], optimizer_steps=8000, batch=128,
                 **{v: raw[v] for v in fields}, **{v: cfg[v] for v in (
                     "state_dim", "horizon", "n_obs_steps", "prefix_start", "prefix", "units", "optimizer",
                     "lr", "schedule", "precision", "sampling", "initialization")},
                 seconds=json.loads((path/"progress.jsonl").read_text().splitlines()[-1])["seconds"],
                 reload_max_error=proof["reload_max_error"], preflight_updates=proof["updates"],
                 weights_sha256=h["model.safetensors"], data_sha256=raw.get("data_sha256", raw.get("cache_sha256")),
                 config_file_sha256=h["config.json"], checks_sha256=h["preflight.json"], certificate_sha256=sha(cert),
                 log_sha256=sig["log_sha256"], package_sha256=sig["archive_sha256"],
                 order_file_sha256=h["order.npy"], loss_file_sha256=h["losses.npy"],
                 progress_sha256=h["progress.jsonl"], validation_sha256=h["val.npz"])
    sensors = []
    metrics = ["input_var", "feature_var", "feature_grad_l2", "param_grad_l2"]
    for ch in channels:
        p = proof["streams"][ch]
        require(all(math.isfinite(p[f]) and p[f] > 0 for f in metrics), f"stream check {name}")
        sensors.append(dict(train_key=name, channel=ch, **{f: p[f] for f in metrics}))
    return row, extra, sensors


def validate(rows, details):
    indexed = {keys(r): r for r in rows}
    require(set(indexed) == {k[:3] for k in ALL} and len(indexed) == len(rows) == 24, "checkpoint count")
    digests = {r["checkpoint_sha256"] for r in rows}
    require(len(digests) == 24 and all(re.fullmatch("[a-f0-9]{64}", d) for d in digests), "reused weight")
    supplements = {keys(r): r for r in details}
    require(len(details) == 7 and set(supplements) == TRAIN, "supplement weight keys")
    for k, r in supplements.items():
        require(r["weights_sha256"] == indexed[k]["checkpoint_sha256"] and int(r["sampler_seed"]) == 1000+k[2],
                f"weight binding {k}")
    for t, m in {(k[0], k[1]) for k in TRAIN}:
        group = [v for k, v in supplements.items() if k[:2] == (t, m)]
        for f in ("order_sha256", "initialization_sha256"):
            require(len({r[f] for r in group}) == len(group), f"constant seed stream {f}")
        require(len({r["stats_sha256"] for r in group}) == 1, "changed training normalizer")
    for s in [1, 2]:
        require(supplements[U, "ACT-VT", s]["order_sha256"] == supplements[U, "DP-VT", s]["order_sha256"],
                "different U1 sample orders")


def run(root, before, out):
    plan = root/"control/frozen_plan.json"
    digest = sha(before/"frozen_plan.json")
    require(verify_plan(plan, digest)["run_id"] == root.name, "incorrect run")
    rows = read(before/"checkpoints_before.csv")
    details, streams = [], []
    for k in sorted(TRAIN):
        row, extra, branch = summarize(root, k, digest)
        rows.append(row)
        details.append(extra)
        streams.extend(branch)
    validate(rows, details)
    out.mkdir(parents=True, exist_ok=True)
    table(out/"checkpoint_manifest.csv", sorted(rows, key=keys))
    table(out/"training_checks.csv", details)
    table(out/"stream_checks.csv", streams)
    print("Confirmed", len(rows), "weights,", len(details), "new,", len(streams), "training streams.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "before", "out"):
        parser.add_argument(name, type=Path)
    run(**vars(parser.parse_args()))
