"""Verify lightweight receipts from adaptive_train, without loading a policy."""
from __future__ import annotations

from collections import defaultdict
import io
import math

import numpy as np

from .capacity import check_capacity
from .core import FR3, PROBES, TM, array_sha, check, digest, is_hash, matches, parse
from .offline import evaluate, fr3_grids


def check_log(blob):
    rows = [parse(line) for line in blob.splitlines()]
    expected = [1, *range(250, 8001, 250)]
    # A resumed job may append a repeated suffix from the last intact snapshot.
    seen = []
    for r in rows:
        k = r["step"]
        check(type(k) is int and k in expected, "unrecognized training log step")
        if seen and k <= seen[-1]:
            check(k in seen and k > 250 and (k == 500 or (k-250) % 1000 == 0),
                  "log rollback without a snapshot boundary")
            seen = seen[:seen.index(k)]
        seen.append(k)
        scale = min(k/250, 1)*(.525+.475*math.cos(math.pi*max(0, k-250)/7750))
        check(math.isclose(r["lr"], .0002*scale, rel_tol=1e-9) and
              min(r["grad"], r["loss"], r["seconds"], r["peak_bytes"]) >= 0, "invalid training log")
    check(seen == expected, "missing optimizer log steps")
    return len(rows)-len(expected)


def verify_training(ev, plan, key):
    task, mode, seed = key
    row = plan.train[key]
    done = ev.seal("sha256")
    info = ev.json("manifest.json")
    identity = dict(task=task, mode=mode, seed=seed, config_hash=row["config_hash"])
    matches(done, dict(**identity, steps=8000, optimizer_steps=8000, windows=8000*128), "train receipt")
    matches(info, dict(**identity, run_id=row["run_id"], steps=8000, batch=128, plan_key=row,
                       protocol_sha256=plan.hashes["protocol.json"], architecture="adaptive_v1",
                       draws=4, horizon=16, midpoint=10, cond_dim=9 if task == TM else 8,
                       site="block1", observation="native", probe_steps=PROBES, probe_tau=[.1, .5, .9],
                       optimizer="AdamW, fused, wd=.01, lr=2e-4, warmup=250, cosine floor .05, clip=1",
                       precision="BF16 autocast train, FP32 high validation",
                       rng=[1000+seed, 2000+seed, 3000+seed]), "manifest")
    check("H200" in info["device"], "unexpected training device")
    if task == TM and seed == 0:
        check(done["streams"]["order"] == "90539fcd0ea4b08de7062087e5e5f21a3a1e3aceea12f37cfb16b8396dba3627",
              "Recog seed zero order")
    attrs = ("git", "cache_sha256", "params", "trainable", "train", "val",
             "init_sha256", "stats_sha256", "split_sha256")
    matches(done, {k: info[k] for k in attrs}, "train vs manifest")
    train, val = plan.protocol["train_windows"][task]
    check(info["train"] == train and info["val"] > 0 and (val is None or info["val"] == val)
          and 0 < info["trainable"] <= info["params"] and done["states"] > 0, "training counts")
    check(set(done["streams"]) == {"order", "noise", "tau"} and
          set(info["stats_sha256"]) == {"cm", "cs", "ym", "ys"} and
          info["init_tensors"] and digest(info["init_tensors"]) == info["init_sha256"] and
          all(is_hash(v) for v in [*info["init_tensors"].values(), *info["stats_sha256"].values(),
                                   *info["source_sha256"].values(), *done["streams"].values(),
                                   info["cache_sha256"], info["sensor_sha256"], info["split_sha256"]]),
          "invalid stream, tensor or source hashes")
    required = {"manifest.json", "model.pt", "resume.pt", "predictions.npz", "eval_val.json", "order.npy",
                "train.jsonl", *(f"probes/step{i}.json" for i in PROBES)}
    check(required <= ev.declared.keys(), "missing declared training artifacts")
    sizes = check_capacity(info, done)
    repeated = check_log(ev.blob("train.jsonl"))
    activity = []
    for k in (1, 2, 3, 250, 1000, 4000, 8000):
        a = done["activity"][str(k)]
        check(0 < a["n_active"] <= a["connected"] <= info["trainable"], "invalid gradient participation")
        activity.append(dict(**identity, step=k, total=info["params"], trainable=info["trainable"], **a))
    order_local = (ev.folder / "order.npy").exists()
    if order_local:
        order = np.load(io.BytesIO(ev.blob("order.npy")), allow_pickle=False)
        check(order.dtype == np.int64 and order.shape == (8000, 128) and order.min() >= 0
              and order.max() < train and array_sha(order) == done["streams"]["order"], "order.npy disagreement")
    model_local = ev.optional_hash("model.pt")
    metrics, demos = evaluate(ev.arrays("predictions.npz"), ev.json("eval_val.json"),
                              task, mode, seed, info["val"])
    if task == TM:
        matches(metrics, dict(ids_sha256="e3bf7468ffa2e924964d8053e2d4ac37302e44f0f4614220ea1fbb2d85d89006",
                              target_sha256="7b5d195fe701f472a356f8c82cc52642ec732a4e4be26864185f827ed87829f5"),
                "pinned Recog validation")
    if task in FR3:
        ids = fr3_grids()[task, "train"]
        check(len(ids) == train, "FR3 training grid")
        eps, first = np.unique(ids[:, 0], return_index=True)
        probes = []
        for ep in eps[np.argsort(first)][np.linspace(0, len(eps)-1, 4, dtype=int)]:
            group = ids[ids[:, 0] == ep]
            probes.extend(group[[len(group)//4, 3*len(group)//4]].tolist())
        check(info["probes"] == probes, "wrong FR3 probe windows")
    record = dict(**identity, **sizes, **{k: done[k] for k in attrs}, **metrics, sensor_sha256=info["sensor_sha256"],
                  steps=done["optimizer_steps"], windows=done["windows"], seconds=done["seconds"],
                  device=info["device"], torch=info["torch"], cuda=info["cuda"], precision=info["precision"],
                  checkpoint_sha256=ev.declared["model.pt"], local_model_hash=model_local,
                  receipt_sha256=ev.checked["completed.json"],
                  local_order_hash=order_local, source_digest=digest(info["source_sha256"]),
                  repeated_log_rows=repeated, n_active_8000=activity[-1]["n_active"],
                  streams=done["streams"], _init=info["init_tensors"], _probe_ids=info["probes"])
    return record, demos, activity


def conflicts(records):
    """Quarantine everyone in inconsistent blocks, independently of arrival order."""
    problems = defaultdict(set)
    groups = defaultdict(list)
    checkpoints = defaultdict(list)
    for key, record in records.items():
        task, mode, seed = key
        groups[task].append(key)
        groups[task, seed].append(key)
        checkpoints[record["checkpoint_sha256"]].append(key)
    for keys in checkpoints.values():
        if len(keys) > 1:
            for k in keys:
                problems[k].add("checkpoint reused across training keys")
    for group, keys in groups.items():
        fields = (["cache_sha256", "split_sha256", "sensor_sha256", "stats_sha256", "ids_sha256",
                   "target_sha256", "_probe_ids"] if isinstance(group, str) else ["streams"])
        for field in fields:
            if len({digest(records[k][field]) for k in keys}) > 1:
                for k in keys:
                    problems[k].add("incompatible "+field)
        if isinstance(group, tuple):
            shared = {}
            for k in keys:
                for name, h in records[k]["_init"].items():
                    if shared.setdefault(name, h) != h:
                        for q in keys:
                            if name in records[q]["_init"]:
                                problems[q].add("different shared initialization")
    return problems
