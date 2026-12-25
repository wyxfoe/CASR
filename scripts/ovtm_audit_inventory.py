"""Bind the 196 scored episodes to their receipts, preserving separate populations."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re

import numpy as np

from ovtm_audit_io import (DEV, FM, FM_DATA, ID, MAIN, OV, OV_SEEDS, PLUG,
                           RGB, SORT, TASKS, TM, TM_SEEDS, check, clips, identity,
                           index, ov_arrays, read, rows, sha, sparse, tacmind_arrays,
                           tacmind_result, write)


def roster():
    return {(t, p, s) for t in TASKS for p in FM + ("pi05",) +
            (RGB if t not in PLUG else ()) + (("act_tactile",) if t not in SORT else ())
            for s in (OV_SEEDS if t in SORT else TM_SEEDS)}


def verify_models(root):
    """Load no model state. Check sealed files and the six archived pi receipts."""
    registry = [r for r in rows(DEV/"model_inventory.csv") if r["task"] in TASKS and r["seed"] == "0"]
    remote = {line.split()[0] for line in (root/MAIN/"reports/pi05_remote.sha256").read_text().splitlines()}
    check(set(index(registry, "task", "mode")) == {(t, p) for t, p, _ in roster()}, "model roster")
    result = []
    for r in registry:
        folder = root/r["path"]
        sha(folder/"completed.json", r["completion"])
        signatures = read(folder/"completed.json")["sha256"]
        m = read(folder/"manifest.json")
        cfg = m["config"]
        check((cfg["seed"], cfg["steps"], cfg.get("task", m.get("task")), m["git"],
               m.get("split_sha256", m.get("split")), cfg.get("mode", cfg.get("policy_type", r["mode"]))) ==
              (0, 8000, r["task"], r["git"], r["split"], r["mode"]) and not m.get("smoke"), folder)
        check(hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest() == r["config_sha256"]
              and signatures["val.npz"] == r["validation"], folder)
        weights, = [k for k in signatures if k.endswith(("policy.pt", "model.safetensors"))]
        check(signatures[weights] == r["checkpoint"], folder)
        for name, fingerprint in signatures.items():
            if name == weights and r["mode"] == "pi05":
                check(fingerprint in remote and (folder/"weights.sha256").read_text().strip() == fingerprint
                      and name.endswith("8000/model.safetensors"), folder)
            else:
                sha(folder/name, fingerprint)
        result.append({**r, "weight_file": weights, "rehashed_locally": r["mode"] != "pi05"})
    return result


def evidence(root):
    sources = index(rows(DEV / "nominal_sources.csv"), "task", "policy")
    models = index(rows(DEV / "model_inventory.csv"), "task", "mode", "seed")
    table = [r for r in rows(DEV / "failure_analysis.csv") if r["task"] in TASKS]
    by_key = index(table, "task", "policy", "scene_seed")
    check({(t, p, int(s)) for t, p, s in by_key} == roster(), "nominal roster")
    anchors = [r for r in rows(FM_DATA / "per_episode.csv") if r["task"] in TASKS]
    full = index(anchors, *ID)
    gaps = [r for r in rows(FM_DATA / "gaps.csv") if r["task"] in TASKS]
    check(Counter(r["group"] for r in anchors) == dict(nominal=146, diagnostic_repeat=12, expert=2)
          and sum(int(r["n"]) for r in gaps) == 290, "coverage")
    out = []
    for (t, p, s), line in by_key.items():
        ref, model = sources[t, p], models[t, p, "0"]
        check(line["train_seed"] == "0" and model["steps"] == "8000"
              and model["checkpoint"] == ref["checkpoint"]
              and model["git"] == ref["train_revision"], (t, p))
        r = dict(group="nominal", task=t, policy=p, scene=int(s), success=line["success"] == "True",
                 steps=int(line["steps"]), duration_s=float(line["sim_s"]), source=line["source"],
                 termination=line["termination"], checkpoint=ref["checkpoint"], video=line["video"],
                 previous_stage=line["failure_stage"])
        path = root / r["source"]
        if t in SORT:
            receipt = root/ref["receipt"]
            sha(receipt, ref["sha256"])
            data = read(path)
            check(read(receipt)[path.stem] == data and
                  (data["task"], data["mode"], data["seed"], data["success"]) ==
                  (t, p, int(s), r["success"]), path)
            r.update(source_sha256=sha(path), ipc_wait_ms=line["ipc_wait_ms"])
            if line["transport_receipt"]:
                tr = read(root / line["transport_receipt"])
                check(tr["published"][path.name] == r["source_sha256"], path)
        else:
            check(ref["receipt"] == line["source"], path)
            r.update(tacmind_result(root, r, ref["sha256"]))
            check(r["clip_n"] == int(line["gripper_clip_count"]), path)
        r["coverage"] = "trajectory" if line["evidence"] == "trajectory" else "sparse"
        check((("nominal", t, p, s) in full) == (r["coverage"] == "trajectory"), path)
        out.append(r)
    for a in anchors:
        if a["group"] == "nominal":
            continue
        t, p, s = a["task"], a["policy"], int(a["scene"])
        d = Path(a["source"]).parent
        m = read(root/d/"metrics.json")
        src = Path(m["source"])
        expert = p == "expert"
        check(t in PLUG and src.parts[3].startswith("obs_") and m["mode"] == p
              and (expert or src.parts[3] not in by_key[t, p, str(s)]["source"]), src)
        path = src/"trace.json" if expert else src.parent/"results.json"
        r = dict(group=a["group"], task=t, policy=p, scene=s, steps=int(a["steps"]),
                 success=bool(int(a["success"])), duration_s=int(a["steps"])/20,
                 checkpoint=None if expert else sources[t, p]["checkpoint"], source=str(path),
                 source_sha256=sha(root/path), coverage="trajectory", termination=m["official_reason"],
                 video=str(d/"overview.mp4") if (root/d/"overview.mp4").exists() else "")
        if not expert:
            res = read(root/path)
            e, = res["episodes"]
            check((e["seed"], e["success"], e["steps"], res["checkpoint_sha256"]) ==
                  (s, r["success"], r["steps"], r["checkpoint"]), path)
            r.update(sparse(root/path.parent, e))
        out.append(r)
    for t in SORT:
        path = MAIN / ("openvitac_"+t.split("_")[0]) / "expert/expert.json"
        m = read(root/path)
        out.append(dict(group="expert", task=t, policy="expert", scene=m["seed"],
                        steps=m["n"], success=m["success"], duration_s=m["n"]/120, source=str(path),
                        source_sha256=sha(root/path), trajectory=str(path.with_suffix(".npz")),
                        trajectory_sha256=m["trace_sha256"], coverage="trajectory",
                        video=str(MAIN/"videos"/path.parts[-3]/f"seed_{m['seed']}"/"expert.mp4"),
                        termination="expert", checkpoint=None))
    checked = index(out, *ID)
    for (g, t, p, scene), a in full.items():
        r = checked[g, t, p, int(scene)]
        check((r["steps"], r["success"]) == (int(a["steps"]), bool(int(a["success"]))), a["source"])
        r.update(trajectory=a["source"], trajectory_sha256=a["hash"])
    return out


def verify_traces(root, ledger):
    for r in ledger:
        if r["coverage"] != "trajectory":
            continue
        p, t, n = r["policy"], r["task"], r["steps"]
        if t in SORT:
            a, d, m = ov_arrays(root, r)
            if p != "expert":
                off = int(p == "diffusion")
                grip = a["blocks"][:, off:off+8, 7].ravel()[:n]
                r.update(clips(np.arange(n), grip, n, 60, 0, .039/.04))
                r["arm_clip_n"] = 0
            r.update(label=m["label"], target=m["target_plate"], trace_sha256=m["trace_sha256"],
                     pad_lag_max=int((d["tick"]-d["pad_step"]).max()))
        else:
            z, tr, goals = tacmind_arrays(root, r)
            actual = clips(np.arange(n), z["raw_targets"][:, 7], n, 20)
            if p != "expert":
                check(all(r[k] == v for k, v in actual.items()), identity(r))
            else:
                r.update(actual)
            r.update(trace_sha256=sha(root/read((root/r["trajectory"]).parent/"metrics.json")["source"]
                                      /"trace.json"), target=tr["destination"])
    print("Verified raw arrays, predictions and controller paths", flush=True)


def presets(root, ledger):
    nominal = index([r for r in ledger if r["group"] == "nominal"], "task", "policy", "scene")
    out = []
    for line in rows(DEV / "generalization_episodes.csv"):
        t, p, s = line["task"], line["mode"], int(line["scene"])
        ref = nominal[t, p, s]
        check(t == "recog/07" and p in FM and line["train_seed"] == "0" and
              str(ref["success"]) == line["nominal_success"], line["look"])
        path = TM/"l20"/line["run"]/t/p/"results.json"
        r = dict(group="preset", task=t, policy=p, scene=s, look=line["look"], family=line["family"],
                 success=line["success"] == "True", steps=int(line["steps"]), source=str(path),
                 termination=line["reason"], checkpoint=ref["checkpoint"])
        info = tacmind_result(root, r, line["sha256"], True)
        r["source_sha256"] = info["source_sha256"]
        out.append(r)
    check(len(index(out, *ID, "look")) == 240 and
          set(Counter(r["look"] for r in out).values()) == {20}, "preset totals")
    return out


def exclusions(root):
    replay = []
    for tag, name in (("replayrecog03a", "recog03"), ("replayrecog07a", "recog07"),
                      ("expert02", "precision04"), ("dynexpert01", "dynamic00")):
        p = TM/"l20"/tag/(name+".json")
        x = read(root/p)
        check(x["success"] and x["executed_steps"] == x["recorded_steps"], p)
        replay.append(dict(task=name, scene=x["seed"], steps=x["executed_steps"],
                           first_success_step=x["first_success_step"], source=p, sha256=sha(root/p)))
    retries = []
    for p in sorted((root/OV/"control01").glob("hardness_classification_stage01.*.log")):
        log = p.read_text(errors="replace")
        for step in re.findall(r"TactileTimeout: state did not reach physx_step (\d+)", log):
            check("START hardness_classification 7804 vision" in log and
                  "RESULT hardness_classification 7804 vision" not in log, p)
            retries.append(dict(task=SORT[1], policy="vision", scene=7804, physx_step=step,
                                source=p.relative_to(root), sha256=sha(p)))
    check(len(retries) == 4, "IPC attempts")
    return replay, retries


def media(root, ledger):
    import av

    receipts = index(rows(DEV/"media_checks.csv"), "path")
    out = []
    for r in ledger:
        if not r["video"]:
            continue
        p = root/r["video"]
        m = receipts[r["video"],]
        sha(p, m["sha256"])
        with av.open(str(p)) as movie:
            stream = movie.streams.video[0]
            stream.thread_count = 2
            count = sum(1 for _ in movie.decode(video=0))
            check(count == int(m["decoded"]) == int(m["nb_frames"]) > 0, p)
        out.append(dict(**identity(r), video=r["video"], decoded=count, sha256=m["sha256"]))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--decode", action="store_true")
    a = parser.parse_args()
    out, root = a.out, a.root.resolve()
    out.mkdir(parents=True, exist_ok=False)
    write(out/"models.csv", verify_models(root))
    ledger = evidence(root)
    replay, retries = exclusions(root)
    looks = presets(root, ledger)
    print("Verified scores", Counter(r["group"] for r in ledger), len(looks), flush=True)
    verify_traces(root, ledger)
    write(out/"replays.csv", replay)
    write(out/"ipc.csv", retries)
    write(out/"presets.csv", looks)
    write(out/"inventory.csv", ledger)
    (out/"verified.json").write_text(json.dumps(ledger, indent=2, allow_nan=False,
        default=lambda x: x.item()) + "\n")
    if a.decode:
        movies = media(root, ledger)
        write(out/"movies.csv", movies)
        print("Decoded", len(movies), sum(r["decoded"] for r in movies), flush=True)


if __name__ == "__main__":
    main()
