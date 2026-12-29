"""Paired physical and bytewise checks for the registered spatial and temporal contrasts.

Only native state records enter this report. Private paths, pixels and
positions are not exported. Measured offsets never filter the main sample.
"""
from __future__ import annotations

import argparse
import csv
from functools import lru_cache
import hashlib
from itertools import product
import json
from pathlib import Path

import numpy as np

SCENES = (*range(9000, 9005), *range(9100, 9115))
SEEDS = (0, 1, 2)
CASES = {
    "S_V": ("V", "V_SPAVG"), "S_D": ("D", "D_SPAVG"), "S_NF": ("NF", "NF_SPAVG"),
    "T_V": ("V", "V_SHORT"), "T_NF": ("NF", "NF_SHORT"),
    "V_short_minus_current": ("V_SHORT", "V_CUR"), "V_long_minus_current": ("V", "V_CUR"),
    "NF_short_minus_current": ("NF_SHORT", "NF_CUR"), "NF_long_minus_current": ("NF", "NF_CUR"),
}
VIEW = ("agentview", "wristview", "gsmini_left", "gsmini_right")
MAGNITUDES = ("arm_mrad", "finger_mm", "object_mm", "object_quat", "bowl_mm", "bowl_quat")


def require(ok, label):
    if not ok:
        raise ValueError(str(label))


def table(path):
    with path.open(newline="", encoding="utf8") as f:
        return list(csv.DictReader(f))


def write(path, rows):
    with path.open("x", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def delta(a, b):
    """L-infinity over like coordinates, never mixes velocities and positions."""
    out = {}
    for field, prefix, shape in (("joints", None, (9,)), ("objects", "object", (3, 13)),
                                 ("destination", "bowl", (13,))):
        x, y = [np.asarray(r[field], dtype=np.float64) for r in (a, b)]
        require(x.shape == y.shape == shape and np.isfinite(x).all() and np.isfinite(y).all(), field)
        if prefix is None:
            out["arm_mrad"] = float(np.max(np.abs(x[:7]-y[:7])) * 1000)
            out["finger_mm"] = float(np.max(np.abs(x[7:]-y[7:])) * 1000)
            continue
        out[prefix+"_mm"] = float(np.max(np.abs(x[..., :3]-y[..., :3]))*1000)
        q, r = x[..., 3:7], y[..., 3:7]
        for arr in (q, r):
            require(np.max(np.abs(np.linalg.norm(arr, axis=-1)-1)) < 1e-5, "invalid quaternion")
        flips = (q*r).sum(axis=-1, keepdims=True) < 0
        out[prefix+"_quat"] = float(np.max(np.abs(q-np.where(flips, -r, r))))
    return out


def read_one(base, tag, seed, scene, expected):
    rel = Path("recog07") / f"{tag}_s{seed}" / str(scene)
    folder = base/"rollout"/rel
    score = base/"media"/rel/"score.json"
    rec = read(folder/"completed.json")
    receipt = sha(folder/"completed.json")
    require((rec["mode"], rec["seed"], rec["scene"]) == (tag, seed, scene)
            and rec["official_valid"] and rec["archive_complete"] and not rec["gaps"], rel)
    if expected is not None:
        require(expected["receipt_sha256"] == receipt and expected["score_sha256"] == sha(score)
                and expected["checkpoint_sha256"] == rec["checkpoint_sha256"], rel)
    for name in ("reset.json", "trace.json"):
        require(sha(folder/name) == rec["sha256"][name], rel)
    reset = read(folder/"reset.json")
    tr = read(folder/"trace.json")
    media = read(score)
    require(media["receipt_sha256"] == receipt and media["official_valid"] is True, rel)
    counts = media["checks"]
    require(counts["decoded_per_stream"] == rec["steps"]+1 and
            counts["verified_input_packets"] == (rec["steps"]+3)//4, (rel, "frame checks"))
    # The parent archive predates the explicit pixel flag.
    if tag not in {"V", "D", "NF"} or "pixels_verified" in media:
        require(media["pixels_verified"] is True, (rel, "pixels"))
    for when in ("initial", "reset"):
        require(reset[when] == tr[when] == media[when], (rel, when))
    first = media["first"]
    require(set(first["raw"]) == set(VIEW) and all(len(h) == 64 for h in first["raw"].values()), rel)
    return dict(reset=reset["reset"], initial=reset["initial"], layout=rec["layout"], receipt=receipt,
                first=first, device="RTX5090" if tag.endswith(("_SHORT", "_SPAVG")) else "L20")


def compare(case, seed, scene, left, right):
    a, b = CASES[case]
    x, y = left["first"], right["first"]
    out = dict(contrast=case, scene=scene, seed=seed, left=a, right=b,
               left_receipt=left["receipt"], right_receipt=right["receipt"],
               left_device=left["device"], right_device=right["device"],
               nominal_equal=int(left["layout"] == right["layout"]),
               counter_equal=int(x["counter"] == y["counter"]),
               noise_equal=int(x["noise_sha256"] == y["noise_sha256"]))
    require(out["nominal_equal"] and out["noise_equal"], (case, seed, scene, "protocol"))
    for name in VIEW:
        out[name+"_equal"] = int(x["raw"][name] == y["raw"][name])
    for when in ("reset", "initial"):
        offsets = delta(left[when], right[when])
        out.update({when+"_"+field: offsets[field] for field in MAGNITUDES})
    out["strict"] = int(all(out[f"{t}_{k}"] == 0 for t in ("initial", "reset") for k in MAGNITUDES))
    return out


def summary(records, complete=True):
    expected = set(product(CASES, SCENES, SEEDS))
    keys = set()
    for r in records:
        key = r["contrast"], int(r["scene"]), int(r["seed"])
        require(key in expected and key not in keys, key)
        keys.add(key)
        require((r["left"], r["right"]) == CASES[key[0]], key)
        for f in ("nominal_equal", "noise_equal", "counter_equal", "strict",
                  *(k+"_equal" for k in VIEW)):
            require(str(r[f]) in ("0", "1"), f)
        require(int(r["nominal_equal"]) == int(r["noise_equal"]) == 1, key)
        offsets = [float(r[f"{t}_{k}"]) for t in ("initial", "reset") for k in MAGNITUDES]
        require(min(offsets) >= 0 and np.isfinite(offsets).all()
                and int(r["strict"]) == int(not any(offsets)), key)
    if complete:
        require(keys == expected, "missing reset pairs")
    output = []
    for case in CASES:
        chunk = [r for r in records if case == r["contrast"]]
        if not chunk:
            continue
        record = dict(contrast=case, n=len(chunk))
        for k in ("nominal_equal", "noise_equal", "counter_equal", "strict",
                  *(v+"_equal" for v in VIEW)):
            record[k] = sum(int(r[k]) for r in chunk)
        for k in MAGNITUDES:
            record["max_"+k] = max(float(r[t+"_"+k]) for t in ("reset", "initial") for r in chunk)
        output.append(record)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--new", type=Path)
    parser.add_argument("--adaptive", type=Path)
    parser.add_argument("--current", type=Path)
    parser.add_argument("--tables", type=Path)
    parser.add_argument("--public", type=Path)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    opt = parser.parse_args()
    require(not opt.out.exists(), "need fresh output")
    records = []
    if opt.public:
        require(not any([opt.pilot, opt.new, opt.adaptive, opt.current]), "use only public rows")
        records = table(opt.public/"reset_pairs.csv")
    else:
        require(opt.new and opt.adaptive, "run roots")
        require((opt.pilot and not opt.current and not opt.tables) or
                (not opt.pilot and opt.current and opt.tables), "full comparison needs sealed Current")
        refs = {}
        if opt.tables:
            refs = {(e["mode"], int(e["seed"]), int(e["scene"])): e for e in table(opt.tables/"per_episode.csv")}
            require(len(refs) == 600, "ten complete arms")

        @lru_cache(None)
        def one(tag, seed, scene):
            root = (opt.current if tag.endswith("_CUR") else
                    opt.new if tag.endswith(("_SPAVG", "_SHORT")) else opt.adaptive)
            ref = None if opt.pilot else refs[tag, seed, scene]
            return read_one(root, tag, seed, scene, ref)

        for case, (a, b) in CASES.items():
            for scene, seed in product(SCENES, SEEDS):
                if opt.pilot and (b.endswith("_CUR") or seed or scene != 9000):
                    continue
                records.append(compare(case, seed, scene, one(a, seed, scene), one(b, seed, scene)))
    totals = summary(records, not opt.pilot)
    if opt.tables:
        strict = {r["contrast"]: int(r["strict_pairs"]) for r in table(opt.tables/"paired_effects.csv")
                  if r["subset"] == r["seed"] == "all" and r["metric"] == "success"}
        require(all(strict[r["contrast"]] == r["strict"] for r in totals), "strict pair mismatch")
    opt.out.mkdir(parents=True)
    write(opt.out/"reset_pairs.csv", records)
    write(opt.out/"reset_summary.csv", totals)
    if opt.public:
        for f in ("reset_pairs.csv", "reset_summary.csv"):
            require(sha(opt.out/f) == sha(opt.public/f), f)
    print("Matched", len(records), "reset pairs")


if __name__ == "__main__":
    main()
