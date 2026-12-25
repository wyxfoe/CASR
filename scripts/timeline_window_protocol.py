"""Read-only source identity and prospective timeline/benchmark contract."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path

BASE = "d762fa1402af68149d91988470d711337334e54f"
PROMPT = "b0ffbaf7dbfddff70e08df6ef556ac51d655ed9463f0001e3219bfc11e5240e7"
MATRIX = "5ab33bb5ffecb04f80072a313f4ee3819eed5d2fb995f34ceeae798282d7a8b3"
KEYS = "dd5d01fe489777291c37c3080eb43d86062f4d32ab03b6302e4229b64fdb94e1"
TM = "runs/bench_dev_20261221"
FR = "runs/fr3_subtasks_20261217"
DEV = "docs/results/uni_20261225_083247/c/per_episode.csv"
WEIGHTS = "8aee23f2339a8bbfa4e291fc807849d858fe77afae8100e17fe054c43caabdd9"
CONFIGS = ("R4", "L4", "L16", "D32")
MODES = ("vision", "parallel", "query", "hybrid")
SETTINGS = {k: (t, d) for k, t, d in [
    ("R4", 4, 2), ("L4", 4, 10), ("L16", 16, 2), ("D32", 32, 1),
    ("R4d4", 4, 4), ("R4d6", 4, 6), ("R4d7", 4, 7), ("R4d8", 4, 8),
    ("F4d3", 4, 3), ("F4d6", 4, 6)]}


def require(cond, reason):
    if not cond:
        raise ValueError(reason)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


def verify(path, expected):
    require(sha(path) == expected, "checksum mismatch " + str(path))


def read(path):
    return json.loads(Path(path).read_text())


def rows(path):
    with Path(path).open(newline="") as stream:
        return list(csv.DictReader(stream))


def save_json(path, obj):
    path = Path(path)
    tmp = path.parent / f".{path.name}.{os.getpid()}.tmp"
    with tmp.open("x") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")
    try:
        os.link(tmp, path)
    finally:
        tmp.unlink()


def table(path, data):
    data = iter(data)
    first = next(data)
    with Path(path).open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(first), lineterminator="\n")
        writer.writeheader()
        writer.writerow(first)
        writer.writerows(data)


def config(run):
    verify(run/"configs.json", MATRIX)
    cfg = read(run/"configs.json")
    require(list(cfg) == list(SETTINGS), "unexpected window keys")
    for key, (t, d) in SETTINGS.items():
        r = cfg[key]
        require(r == dict(T=t, d=d, offsets=list(range(-(t-1)*d, 1, d)), group=t//2,
                          recog=not key.startswith("F"), fr3=not key.startswith("R4d"),
                          gpu=key in CONFIGS), "unexpected offsets or domain")
    return cfg


def development(x):
    chosen = [r for r in rows(x/DEV) if r["group"] == "nominal" and r["task"] == "recog/07"
              and r["policy"] in MODES and r["scene"] in {str(s) for s in range(9000, 9005)}]
    require(len(chosen) == len({(r["policy"], r["scene"]) for r in chosen}) == 20, "dev keys")
    for mode in MODES:
        path = Path(TM)/"l20/devrecog07fma/recog/07"/mode/"results.json"
        require(all(r["source"] == str(path) and r["source_sha256"] == sha(x/path)
                    for r in chosen if r["policy"] == mode), "nominal source")
    return chosen


def allowlist(x, run):
    raw = x/TM/"hdf5/recog/07"
    cat = read(raw/"verified.json")
    verify(raw/"collection.json", cat["catalog_sha256"])
    split = cat["split"]
    require([len(split[k]) for k in ("train", "val", "test")] == [80, 10, 10] and
            len(set(sum(split.values(), []))) == 100, "TacMind split")
    source = {f"recog/07/{e['seed']}": e for e in read(raw/"collection.json")["episodes"]}
    require(set(source) == set(sum(split.values(), [])), "incorrect catalog IDs")
    episodes = {s: split[s] for s in ("train", "val")}
    keys = []
    for name in sorted(episodes["train"])[:5]:
        n = source[name]["frames"]
        grid = list(range(32, n-15, 4))
        for p in (20, 40, 60, 80):
            j = min(range(len(grid)), key=lambda j: (abs(100*j-p*(len(grid)-1)), -j))
            keys.append(dict(episode=name, frames=str(n), percent=str(p), t=str(grid[j])))
    verify(run/"integration/benchmark_keys.csv", KEYS)
    require(keys == rows(run/"integration/benchmark_keys.csv") and
            len({(r["episode"], r["t"]) for r in keys}) == 20, "non-prospective performance keys")
    root = x/FR
    index = read(root/"index.json")
    verify(root/"segments.csv", index["csv"])
    verify(x/"docs/results/casr_studies/data/boundaries.csv", index["csv"])
    verify(x/"scripts/fr3_subtasks.py", index["script"])
    require(index["history"] == 32 and index["horizon"] == 16 and index["stride"] == 8 and
            index["video_offsets"] == [-30,-20,-10,0] and index["start_inclusive_stop_exclusive"],
            "FR3 history changed")
    eligible = []
    for r in rows(root/"segments.csv"):
        if r["task"] == "dispense" and r["split"] in episodes:
            require(r["episode"] in index["split"][r["split"]] and
                    r["episode"] not in index["split"]["test"], "FR3 split")
            eligible.append(r)
    require(len(eligible) == len({r["episode"] for r in eligible}) == 196, "FR3 names")
    return episodes, eligible


def contract(x, run):
    cfg = config(run)
    verify(run/"integration/instructions.md", PROMPT)
    names, segments = allowlist(x, run)
    selected = development(x)
    p = x/TM/"policy/caps01/recog/07/query_s0"
    c = x/TM/"cache_v1/recog/07"
    raw = x/TM/"hdf5/recog/07"
    plan = read(p/"manifest.json")
    stamp = read(p/"completed.json")
    spec = read(c/"complete.json")
    for file in ("policy.pt", "manifest.json", "val.npz"):
        verify(p/file, stamp["sha256"][file])
    require(stamp["sha256"]["policy.pt"] == WEIGHTS, "wrong policy")
    verify(c/"complete.json", plan["cache_sha256"])
    verify(c/"sensor.npz", spec["files"]["sensor.npz"])
    verify(x/"runs/tactile_ae_v3.pt", spec["ae"])
    verify(raw/"verified.json", spec["catalog"])
    require(plan["split_sha256"] == spec["split_sha256"] == read(raw/"verified.json")["split_sha256"]
            and spec["names"] == names["train"] + names["val"], "inconsistent partitions")
    ids = sorted({str(f.relative_to(x)) for f in [p/"completed.json", p/"manifest.json", p/"policy.pt",
                 p/"val.npz", c/"complete.json", c/"sensor.npz", raw/"collection.json", raw/"verified.json",
                 x/FR/"index.json", x/FR/"segments.csv", x/DEV, x/"runs/tactile_ae_v3.pt"]} |
                 {r["source"] for r in selected})
    return dict(run_id=run.name, base_git=BASE, prompt_sha256=PROMPT, configs_sha256=MATRIX,
                paths="relative to CASR_EVIDENCE_REPO", sources={s: sha(x/s) for s in ids},
                jepa=spec["jepa"], plan_git=plan["git"], config_sha256=plan["config_sha256"],
                split_sha256=plan["split_sha256"], allowed_recog=names, allowed_fr3=segments,
                nominal_episodes=20, scene_groups=list(range(9000,9005)), modes=list(MODES),
                hardware="one idle H200 with physical UUID lock. No authorized RTX 4090 in inventory.",
                benchmark=dict(time_budget_ms=200, input_manifest_sha256=KEYS,
                               validation_equivalence=[names["val"][0], [0,31,63]],
                               ids=list(CONFIGS), rounds=[list(CONFIGS[i:]+CONFIGS[:i]) for i in range(4)],
                               warm_min=10, worker=40, stages=20, batch=1, size=256, cameras=2,
                               touch_frames=32, tactile_tokens=16, tactile_sides=["left","right"],
                               camera_order=["agentview","wristview"], vision_tokens=64, policy_dim=36,
                               action_dim=8, horizon=16, steps=10, calls=20, precision="native Worker",
                               seed=0, endpoint="CPU input packets to complete CPU actions",
                               keep_all="no latency trimming or remeasurement for slow results"),
                timeline=dict(domains={k: [n for n in cfg if cfg[n][k]] for k in ("recog","fr3")},
                              baseline=dict(recog="R4", fr3="L4"), control_grid_steps=dict(recog=4, fr3=8),
                              manual="independent blind review at least 10% per evaluable stratum, "
                                     "deterministic order with conflict enrichment, no success-based filtering",
                              main="first qualified event per episode, request at or after readable fresh "
                                   "touch with still adjustable action, same cue absent now in BOTH views "
                                   "and observed earlier at a sampled policy-resolution input in either",
                              uncertainty="unknown if signals or annotation insufficient; no votes by missingness",
                              strict="earlier sampled cue strictly before physical contact or identified proxy",
                              recent="also count loss of cue hits from native sampling and of two-frame "
                                     "post-contact coverage, separately from new historical evidence",
                              divisions="early and late index halves, not causal temporal partitions",
                              decision="Recog train only, fixed common four GPU shapes. Rank challengers by "
                                       "paired net new primary hits, then retain native recent cue hits and "
                                       "two post-onset frames, then lower compute cost, then shorter span. "
                                       "Freeze one challenger before one validation comparison. No expansion "
                                       "if gains absent, fragile, lost in validation or infeasible. "
                                       "Additional four-frame strides are descriptive only. FR3 separate.",
                              assess="descriptive evidence only, no ablation or action performance"),
                forbidden=["training", "new rollouts", "test payloads", "presets", "interventions", "real robot"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--freeze", action="store_true")
    args = parser.parse_args()
    result = contract(args.evidence.resolve(), args.run.resolve())
    lock = args.run/"protocol.json"
    if args.freeze:
        save_json(lock, result)
        lock.chmod(0o444)
    require(read(lock) == result, "protocol drift")
    print("Verified", lock.name, sha(lock))
