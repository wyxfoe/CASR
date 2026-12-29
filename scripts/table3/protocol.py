"""Freeze the Recog-only supplement. Existing adaptive ledgers are never opened for writing."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
import re

from adaptive_plan import digest, emit, encoded, read, require, sha, tabulate
from scripts.table3.spec import ORDER, PARENT, PARAMETERS, SCENES, TASK, config

BASE = "c9a37c55810116ac5284dec0be8b436d319578cc"
LEGACY = "adaptive_20261229_013742"
CACHE = "9d56c76fe47561df98f6d7191a0d6ad7599e9efa4bbef39c75dc72d3fe34a5bc"
LAYOUT = "dfdcd1d8b82cf52f8e37b889a7c99699844cddf0b7ffd0f871637fda44941bc3"
OLD_PROTOCOL = "6268ba40dd8d7c7f91b49be8d6d877818b3f1796096016a1ae72c47790d26a30"
CACHE_PLAN = "7b8fa282706c160591c01ddfcf81f31521fc69a27429fd0aa4c2a31ad261a6c8"
PROMPT = "1d45763b40822bd011d40e35096de11ed5b21e146b29b58eb397acba5a5fe75f"
FILES = ("protocol.json", "parents.json", "scenes.json", "train_plan.csv", "rollout_plan.csv", "inventory.csv")
ROOT = Path(__file__).resolve().parents[2]


def parent_proofs(prior, h200):
    entries = {name: value for name, _, _, value in read(h200)["files"]}
    parents = {}
    stream = {}
    for m in ("V", "NF"):
        for seed in range(3):
            key = f"{m}_s{seed}"
            path = prior / "train"/TASK/key
            record = read(path/"completed.json")
            meta = read(path/"manifest.json")
            signed = record["sha256"]
            deployed = read(prior/"control"/f"deploy_{TASK}_{key}.json")
            require(meta["git"] == record["git"] == "44fef51c16a0753d9e8ed9154fb02f2c0fae1c47"
                    and meta["cache_sha256"] == record["cache_sha256"] == CACHE
                    and (record["task"], record["mode"], record["seed"]) == (TASK, m, seed)
                    and record["optimizer_steps"] == 8000 and record["params"] == PARAMETERS[m]
                    and meta["rng"] == [seed+i for i in (1000, 2000, 3000)]
                    and sha(path/"manifest.json") == signed["manifest.json"]
                    and deployed["valid"] and deployed["checkpoint_sha256"] == signed["model.pt"]
                    and entries[f"{LEGACY}/train/{TASK}/{key}/model.pt"] == signed["model.pt"]
                    and stream.setdefault(seed, record["streams"]) == record["streams"]
                    and meta["init_sha256"] == digest(meta["init_tensors"]), f"legacy identity {key}")
            parents[key] = dict(checkpoint_sha256=signed["model.pt"], completed_sha256=sha(path/"completed.json"),
                                manifest_sha256=signed["manifest.json"], train_revision=meta["git"],
                                worker_revision=deployed["revision"], init_tensors=meta["init_tensors"],
                                streams=record["streams"], stats_sha256=record["stats_sha256"])
    return parents


def inventory(path):
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    keys = {(r["task"], r["variant"], int(r["seed"]), r["scene"]) for r in rows}
    require(len(rows) == 378 and keys == {(TASK, m, s, i) for m in ORDER for s in range(3)
                                         for i in ("", *map(str, SCENES))}, "duplicate or unassigned inventory")
    for r in rows:
        new = r["variant"] in PARENT
        require(r["kind"] == ("episode" if r["scene"] else "model")
                and r["parent"] == PARENT.get(r["variant"], r["variant"])
                and r["evidence"] == ("absent_from_sealed_exports" if new else "sealed_reuse")
                and (not r["checkpoint_sha256"] if new else len(r["checkpoint_sha256"]) == 64),
                "unresolved identity or unexpected reusable key")
    return sha(path)


def grid(p):
    h = digest(p)
    train, rollout = [], []
    for seed in range(3):
        for mode in PARENT:
            key = dict(run_id=p["run_id"], task=TASK, mode=mode, train_seed=seed)
            train.append(dict(**key, scene_id="", config_hash=digest([h, key, config(mode)]),
                              queue="T1+T2", steps=8000, batch=128, attempt=1))
    by = {(r["mode"], r["train_seed"]): r for r in train}
    for i, scene in enumerate(SCENES):
        for j in range(3):
            seed = (i+j) % 3
            names = list(PARENT)
            start = (i+seed) % len(names)
            for mode in names[start:]+names[:start]:
                row = by[mode, seed]
                rollout.append(dict(run_id=p["run_id"], task=TASK, mode=mode, train_seed=seed, attempt=1,
                                    scene_id=scene, queue="T1" if i < 5 else "T2",
                                    config_hash=digest([row["config_hash"], scene]), order=len(rollout),
                                    train_hash=row["config_hash"]))
    return train, rollout


def freeze(run, prior, audit, revision, package):
    c = run/"control"
    require(prior.name == LEGACY and re.fullmatch(r"table3_\d{8}_\d{6}", run.name)
            and re.fullmatch("[0-9a-f]{40}", revision) and re.fullmatch("[0-9a-f]{64}", package),
            "unidentified source")
    require(sha(c/"brief.md") == PROMPT and sha(prior/"control/protocol.json") == OLD_PROTOCOL
            and sha(prior/"control/scenes.json") == LAYOUT, "wrong brief, protocol or scene list")
    folder = prior/"cache"/TASK
    require(sha(folder/"complete.json") == CACHE and sha(folder/"plan.json") == CACHE_PLAN, "cache identity")
    table = read(folder/"complete.json")
    plan = read(folder/"plan.json")
    require((table["ntrain"], table["nval"]) == (20933, 2318) and table["task"] == TASK
            and plan["action_offset"] == 0 and plan["hz"] == 20 and plan["horizon"] == 16 and plan["no_vq"]
            and plan["state_dim"] == 9 and plan["current_offsets"] == [0]*4
            and plan["past_offsets"] == list(range(-31, 0, 2)) and plan["touch_offsets"] == list(range(-31, 1)),
            "cache geometry")
    for name in ("local", "h20", "h200", "l20"):
        survey = read(c/"inbox"/(name+".json"))
        require(not survey["read_errors"] and survey["host"] == name, "ambiguous scan")
    inv = audit/"inventory.csv"
    parents = parent_proofs(prior, c/"inbox/h200.json")
    original = read(prior/"control/protocol.json")
    params = {k: original[k] for k in ("architecture", "steps", "batch", "lr", "optimizer", "weight_decay",
              "warmup", "clip", "cosine_floor", "precision", "checkpoint", "seeds", "randomness", "probes",
              "past_offsets", "present_offsets", "touch_offsets", "model_init", "midpoint_steps", "horizon")}
    p = dict(run_id=run.name, base=BASE, training_revision=revision, source_manifest=package,
             task=TASK, native_task="recog/07", prompt_sha256=PROMPT, parent_protocol_sha256=OLD_PROTOCOL,
             registry_sha256=LAYOUT, cache_sha256=CACHE, cache_plan_sha256=CACHE_PLAN,
             split_sha256=table["split_sha256"], sensor_sha256=table["sensor_sha256"],
             parent_sha256=digest(parents), inventory_sha256=inventory(inv),
             arms={k: config(k) for k in PARENT}, params=params, scenes=list(SCENES),
             official=dict(physics_hz=100, control_hz=20, prefix=[0, 4], max_steps=552, nominal=True),
             pairing=dict(clusters="scene", n_bootstrap=10000, seed=20261230, quantiles=[.025, .975]),
             schedule="scene-major, cyclic seed and variant rotation", updates_limit=96000, terminal_limit=240)
    train, rollout = grid(p)
    for name, contents in zip(FILES, (encoded(p), encoded(parents), (prior/"control/scenes.json").read_bytes(),
                                      tabulate(train), tabulate(rollout), inv.read_bytes())):
        emit(c/name, contents)
    emit(c/"frozen.json", encoded({k: sha(c/k) for k in FILES}))
    print(sha(c/"frozen.json"), digest(p), len(train), len(rollout))


def check(c, task, mode, seed, scene=None):
    """In addition to adaptive_plan.authorize, never permit old arms in this experiment."""
    require(task == TASK and mode in PARENT and type(seed) is int and seed in range(3)
            and (scene is None or type(scene) is int and scene in SCENES), "outside supplement")
    stamps = read(c/"frozen.json")
    p = read(c/"protocol.json")
    require(set(stamps) == set(FILES) and stamps["scenes.json"] == LAYOUT
            and p["arms"] == {v: config(v) for v in PARENT} and p["task"] == TASK
            and p["inventory_sha256"] == stamps["inventory.csv"] and p["parent_sha256"] == stamps["parents.json"]
            and p["prompt_sha256"] == PROMPT and p["cache_sha256"] == CACHE and p["scenes"] == list(SCENES)
            and p["base"] == BASE and p["registry_sha256"] == LAYOUT, "different experiment identity")
    a, b = grid(p)
    for name, rows in (("train_plan.csv", a), ("rollout_plan.csv", b)):
        require((c/name).read_bytes() == tabulate(rows), "unauthorized grid")
    return p


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("run", "prior", "audit"):
        parser.add_argument(field, type=Path)
    parser.add_argument("revision")
    parser.add_argument("package")
    freeze(**vars(parser.parse_args()))
