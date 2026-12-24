"""Verify primary development data and checkpoint receipts without opening a test episode."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import runpy
import subprocess
import sys

import numpy as np

from collect_openvitac_native import CLASSES, protocol, validate
from tacmind_rollout import TASKS, MODES, SEEDS, checksum, read, require

TOP = Path(__file__).resolve().parents[1]
TM = Path("runs/bench_dev_20261221")
OV = Path("runs/openvitac_20261215/native01")
UNI = Path("runs/univtac_20261223")
sys.path.insert(0,str(TOP))


def digest(x):
    return hashlib.sha256(json.dumps(x, sort_keys=True).encode()).hexdigest()


def native(task):
    root = OV / task
    m = read(root / "manifest.json")
    require(m == protocol(task), f"changed native protocol {task}")
    data = read(root / "complete.json")
    require(set(data) == set(m["split"]["train"] + m["split"]["val"]), "unregistered demonstration")
    stats = {}
    for split in ("train", "val"):
        labels = Counter()
        frames = ticks = 0
        for key in m["split"][split]:
            rec = data[key]
            file = root / (key + ".npz")
            require(rec["sha256"] == checksum(file) and rec == read(file.with_suffix(".json"))
                    and rec["seed"] == m["seeds"][key] and rec["success"], f"bad demonstration {key}")
            if task in CLASSES:
                expected = random.Random(rec["seed"]).choice(CLASSES[task])
                require(rec["label"] == expected, "wrong randomizer")
            labels[rec["label"]] += 1
            with np.load(file, allow_pickle=False) as source:
                row = dict(source)
            validate(row)
            require(len(row["commands"]) == rec["ticks"] and len(row["state"]) == rec["frames"],
                    "command counter mismatch")
            frames += rec["frames"]
            ticks += rec["ticks"]
        require(task not in CLASSES or len(labels) == 2 and len(set(labels.values())) == 1, "unbalanced")
        stats[split] = dict(labels=dict(labels), frames=frames, ticks=ticks)
    require(not set(m["seeds"].values()).intersection(m["control_scenes"]), "overlapping development seeds")
    return dict(splits=stats, split=digest(m), episodes=len(data), source=checksum(root / "complete.json"),
                manifest=checksum(root / "manifest.json"), version=m["release"], scenes=m["control_scenes"])


def catalog(task):
    root = TM / "hdf5" / task
    meta = read(root / "verified.json")
    listed = read(root / "collection.json")
    require(meta["task"] == task and checksum(root / "collection.json") == meta["catalog_sha256"]
            and checksum(root / "SHA256SUMS") == meta["sums_sha256"], "dataset metadata changed")
    episodes = {f"{task}/{r['seed']}": r for r in listed["episodes"]}
    split_names = runpy.run_path(str(TOP / "tacloop/splits.py"))["split_names"]
    split = dict(zip(("train", "val", "test"), map(sorted, split_names(episodes, seed=0))))
    require(len(episodes) == 100 and split == meta["split"] and digest(split) == meta["split_sha256"],
            "changed split")
    require(not set(SEEDS).intersection(e["seed"] for e in episodes.values()), "overlapping seeds")
    require(meta["action_offset"] == 0 and meta["spec"]["fps"] == 20 and
            meta["checks"]["test_payloads_decoded"] == 0, "bad source contract")
    # Exclude reserved files even from payload verification. Shard hashes are from the original import.
    for key in split["train"] + split["val"]:
        e = episodes[key]
        file = root / e["file"]
        require(file.stat().st_size == e["bytes"] and checksum(file) == e["sha256"], f"changed HDF5 {key}")
    require(all((root / name).is_file() for name in set(e["shard"] for e in episodes.values())),
            "missing original shard")
    return dict(split=meta["split_sha256"], source=meta["catalog_sha256"], episodes=len(episodes),
                checksummed_train_val=90, test_payloads_accessed=0, scenes=list(SEEDS), limit=meta["max_steps"],
                version=checksum(TM / "TacMind/benchmark/contracts.py"), manifest=checksum(root / "verified.json"))


def checkpoint(path, task, expected):
    receipts = read(path / "completed.json")["sha256"]
    m = read(path / "manifest.json")
    cfg = m["config"]
    mode, seed = path.name.rsplit("_s", 1)
    rgb=mode in ("act","diffusion")
    if rgb:
        log=read(path/"completed.json")
        require(m["policy"]==mode and log["steps"]==8000 and len(log["order_sha256"])==64,
                "invalid RGB model")
        if task.startswith("recog/"):
            source=TM/"policy/caps01"/task/"vision_s0"
            require(log["order_sha256"]==read(source/"completed.json")["order_sha256"]
                    and m["source"]==checksum(TOP/"scripts/train_rgb_baseline.py"),"TacMind RGB provenance")
        else:
            source=UNI/"unidev01/policy"/task/"vision_s0" if task=="grasp_classify" else OV/"stage01"/task/"vision_s0"
            require(log["order_sha256"]==read(source/"completed.json")["order"] and
                    m["source"]==checksum(TOP/"scripts/train_native_rgb.py"),"native RGB provenance")
    config_digest=digest(cfg)
    require(cfg["seed"] == int(seed) and (m.get("config_sha256") == config_digest
            or (rgb and task.startswith("recog/") and "config_sha256" not in m))
            and cfg["steps"] == 8000 and not m.get("smoke", False), f"bad configuration {path}")
    require(cfg.get("task", m.get("task")) == task and cfg.get("mode", cfg.get("policy_type", mode)) == mode,
            f"wrong model {path}")
    require(m.get("split_sha256", m.get("split")) == expected, f"wrong split {path}")
    weight = None
    for key, fingerprint in receipts.items():
        if key.endswith(("model.safetensors", "policy.pt")):
            require(weight is None, "ambiguous weights")
            weight = fingerprint
        if key.endswith("/model.safetensors") and mode == "pi05":
            require(key.endswith("/8000/model.safetensors") and
                    (path / "weights.sha256").read_text().strip() == fingerprint, f"bad weight receipt {path}")
        else:
            require(checksum(path / key) == fingerprint, f"corrupt artifact {path}/{key}")
    require(weight is not None and {"val.npz", "manifest.json", "eval_val.json"}.issubset(receipts),
            "incomplete checkpoint")
    if mode != "pi05":
        log = [json.loads(x) for x in (path / "progress.jsonl").read_text().splitlines()]
        require(log[-1]["step"] == cfg["steps"] and np.isfinite([x["loss"] for x in log]).all(),
                f"incomplete training {path}")
    return dict(task=task, mode=mode, seed=int(seed), steps=cfg["steps"], batch=cfg.get("batch", cfg.get("batch_size")),
                params=m.get("params"), git=m["git"], checkpoint=weight, config_sha256=config_digest,
                split=expected, path=str(path), completion=checksum(path / "completed.json"),
                validation=receipts["val.npz"], evidence="remote_sha256_receipt" if mode == "pi05" else "local_sha256")


def models(data):
    for task in TASKS:
        for seed in (0, 1, 2):
            fm = ("caps" if task.startswith("recog") else "pilot") + ("01" if seed == 0 else "12")
            for name in (*MODES, "act_tactile", "pi05"):
                pi_group = "pi12dev" if seed and task.startswith("recog/") else "pi01dev"
                group = {"act_tactile": "act01", "pi05": pi_group}.get(name, fm)
                yield checkpoint(TM / "policy" / group / task / f"{name}_s{seed}", task, data[task]["split"])
        if task.startswith("recog/"):
            for mode in ("act","diffusion"):
                yield checkpoint(TM/"policy/rgb01"/task/(mode+"_s0"),task,data[task]["split"])
    for task in CLASSES:
        for group in ("stage01", "ovpi01","rgbnative01"):
            for stamp in sorted((OV / group / task).glob("*/completed.json")):
                yield checkpoint(stamp.parent, task, data[task]["split"])
    for mode in MODES:
        yield checkpoint(UNI/"unidev01/policy/grasp_classify"/(mode+"_s0"),"grasp_classify",
                         data["grasp_classify"]["split"])
    for stamp in sorted((UNI/"rgbnative01/grasp_classify").glob("*/completed.json")):
        yield checkpoint(stamp.parent,"grasp_classify",data["grasp_classify"]["split"])


def uni_audit():
    from univtac_data import REV,SEEDS as DEV,protocol as contract
    spec=contract(UNI)
    for key,r in spec["files"].items():
        require(checksum(UNI/"data"/r["file"])==r["sha256"],"UniVTAC "+key)
    cache=UNI/"unidev01/cache/grasp_classify"
    index=read(cache/"complete.json")
    require(index["spec"]==spec and index["official"]==REV and
            all(checksum(cache/k)==v for k,v in index["files"].items()),"invalid feature bank")
    return dict(episodes=len(spec["files"]),split=digest(spec),source=spec["version"],version=REV,
                scenes=DEV,limit=300,test_payloads_accessed=0,manifest=checksum(cache/"complete.json"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    require(not args.out.exists(), "please use a fresh verification path")
    data = {}
    for task in (*CLASSES, "pull_drawer", *TASKS):
        data[task] = catalog(task) if task in TASKS else native(task)
        print("verified", task, data[task]["episodes"], flush=True)
    data["grasp_classify"]=uni_audit()
    rows = list(models(data))
    counts = Counter(row["task"] for row in rows)
    require(all(counts[key]==(20 if key.startswith("recog/") else 18) for key in TASKS) and
            counts["weight_classification"]>=15 and counts["hardness_classification"]>=7 and
            counts["grasp_classify"] in (4,6),"missing policy")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as stream:
        json.dump(dict(data=data, models=rows, by_task=counts, audit_code=checksum(__file__),
                       revision=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()),
                  stream, indent=2, allow_nan=False)
        stream.write("\n")
    print("OK", dict(counts))


if __name__ == "__main__":
    main()
