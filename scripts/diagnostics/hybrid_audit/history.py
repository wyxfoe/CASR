"""Rescore saved outputs only. Never generate an intervention or contact a simulator."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from archive import MODES, OV, TM, checksum, load, require, save, sha, table


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def successes(rows, key, label, n):
    out = []
    for mode in MODES:
        subset = [r for r in rows if r[key] == mode]
        require(len(subset) == n, f"unmatched {label} {mode}")
        require(all(r["success"] in ("1", "0", "False", "True") for r in subset), "boolean outcome")
        wins = sum(r["success"] in ("1", "True") for r in subset)
        out.append(dict(group=label, mode=mode, wins=wins, n=n, rate=wins/n))
    return out


def rollouts(docs, batch):
    d = docs/"casr_development"
    episodes = read(d/"failure_analysis.csv")
    result = successes([e for e in episodes if e["task"] == "recog/07"], "policy", "recog07_dev", 5)
    meta = load(batch/"shared/recog07/models.json")["models"]
    for x in result:
        m = x["mode"]
        row, = [r for r in read(d/"main_results.csv") if r["task"] == "recog/07" and r["policy"] == m]
        require(x["wins"] == int(row["successes"]) and
                row["checkpoint_sha256"] == meta[m+"_s0"]["completed"]["sha256"]["policy.pt"],
                "dev score or checkpoint identity")
    g = read(d/"generalization_episodes.csv")
    require({x["task"] for x in g} == {"recog/07"}, "different generalization tasks")
    require(len(set((x["mode"], x["look"], x["scene"]) for x in g)) == len(g), "duplicate scene")
    result += successes(g, "mode", "recog07_presets", 60)
    u = read(docs/"uni_20261225_083247/a/data/episodes.csv")
    result += successes([r for r in u if r["schema"] == "S1"], "policy", "univtac_S1", 5)
    return result


def historic_paired(pred, y):
    """Array axes are [draw, geometry*layout*mass, horizon, command]."""
    a = y[..., :7].astype("d")
    b = a[np.arange(len(a)) ^ 2]
    direction = a-b
    value = ((2*pred[..., :7].astype("d")-a-b)*direction).sum((-1, -2))
    require(np.all((direction**2).sum((-1, -2)) > 1e-9), "degenerate goal pair")
    return (value > 0).reshape(len(pred), -1, 2, 2).all(2)


def crossed(repo, docs):
    path = repo/OV/"challenge_1222b/offline01"
    j = load(docs/"tacmind_pilot/m02.json")
    later = load(docs/"tacmind_pilot/m02_content.json")
    require("full/hybrid" not in later["models"], "different content study")
    rows = []
    for mode in MODES:
        summary = j["results"][mode]
        cases = [("primary", k) for k in ("native", "query", "residual", "touch", "video")]
        cases.append(("probes", "uniform"))
        for typ, case in cases:
            hits = []
            for s in range(3):
                tag = f"{mode}_s{s}"
                file = path/(tag+".npz")
                checksum(file, j["arrays"][tag])
                with np.load(file) as a:
                    pred = a[case if typ == "primary" else "probe_"+case]
                    hits.append(historic_paired(pred, a["target"]))
            flags = np.array(hits)
            require(flags.shape == (3, 4, 12, 2), "unmatched M02 pairs")
            np.testing.assert_allclose(flags.mean(), summary[typ][case]["both_layouts"], atol=1e-12)
            rows.append(dict(mode=mode, source="original_frozen", case=case,
                             pairs=int(flags.sum()), n=flags.size, geometries=12,
                             **{f"seed_{s}": int(h.sum()) for s, h in enumerate(hits)}))
    return rows


def sensor_history(repo, docs):
    """Recreate the exact M04 fixed-seed paired episode bootstrap from old predictions."""
    src = load(docs/"tacmind_pilot/extensions/comparisons.json")
    records = []
    for task in ("recog/03", "recog/07"):
        for cell, methods in src["tasks"][task]["joint_mrad"]["cells"].items():
            data = {k: [] for k in ("native", "query_only", "direct_only")}
            refs = []
            for s in range(3):
                d = repo/TM/"policy/sensor01"/cell/task/f"hybrid_s{s}"
                refs.append(checksum(d/"val.npz", load(d/"completed.json")["sha256"]["val.npz"]))
                with np.load(d/"val.npz", allow_pickle=False) as f:
                    if s == 0:
                        ids = f["ids"]
                        y = f["target"]
                    np.testing.assert_array_equal(ids, f["ids"])
                    np.testing.assert_array_equal(y, f["target"])
                    for k in data:
                        err = f[k][..., :7].astype("d")-y[None, ..., :7]
                        data[k].append((err**2).mean((0, 2, 3))*1e6)
            eps, ep = np.unique(ids[:, 0], return_inverse=True)
            # Match original episode order even when numeric identifiers are not sorted.
            starts = np.r_[0, np.flatnonzero(np.diff(ids[:, 0]))+1]
            sizes = np.diff(np.r_[starts, len(ids)])
            require(len(sizes) == len(eps) == 10, "repeated episode group")
            rng = np.random.default_rng(1222)
            w = rng.multinomial(len(eps), np.ones(len(eps))/len(eps), size=10000)
            total = w@sizes
            sums = {k: np.add.reduceat(np.array(v).mean(0), starts) for k, v in data.items()}
            actual = {k: np.sqrt(v.sum()/sizes.sum()) for k, v in sums.items()}
            samples = {k: np.sqrt((w@v)/total) for k, v in sums.items()}
            for k in ("query_only", "direct_only"):
                gap = actual[k] - actual["native"]
                lo, hi = np.percentile(samples[k]-samples["native"], [2.5, 97.5])
                prior = methods["hybrid"][k]
                np.testing.assert_allclose([gap, lo, hi], [prior["delta"], *prior["interval"]],
                                           atol=1e-9, rtol=0)
                records.append(dict(task=task, cell=cell, route=k, native_mrad=actual["native"],
                                    change_mrad=gap, lo=lo, hi=hi, episodes=len(eps), windows=len(ids),
                                    val_sha256="|".join(refs)))
    return records


def fr3(docs, batch):
    ref = load(docs/"casr_studies/data/fr3.json")
    rows = []
    for task in ("draw", "dispense", "cap", "gauze"):
        m = load(batch/"shared"/task/"models.json")["models"]
        a = ref["tasks"][task]
        for mode in MODES:
            scores = [m[f"{mode}_s{s}"] for s in range(3)]
            require([v["completed"]["sha256"]["policy.pt"] for v in scores] == a["checkpoints"][mode],
                    f"wrong FR3 cohort {task}")
            values = np.array([[v["joint_mrad"], v["gripper"]] for v in scores])
            np.testing.assert_allclose(values, a["stats"][mode]["seed_rmse"], atol=1e-9, rtol=0)
        for k in ("query", "parallel"):
            for metric in ("joint", "gripper"):
                contrast = a["contrasts"][k+"_minus_hybrid"][metric]
                rows.append(dict(task=task, reference=k, minus="hybrid", metric=metric,
                                 mse_gap=contrast["mse_diff"], lo=contrast["ci95"][0],
                                 hi=contrast["ci95"][1], trajectories=contrast["episodes"]))
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", type=Path, required=True)
    p.add_argument("--batch", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    docs = args.repo/"docs/results"
    groups = dict(rollouts=rollouts(docs, args.batch), m04=sensor_history(args.repo, docs),
                  m02=crossed(args.repo, docs), fr3=fr3(docs, args.batch))
    for name, rows in groups.items():
        table(args.output/("history_"+name+".csv"), rows)
    sources = ("tacmind_pilot/m02.json", "tacmind_pilot/m02_content.json",
               "tacmind_pilot/extensions/comparisons.json", "casr_studies/data/fr3.json",
               "casr_development/generalization_episodes.csv", "casr_development/failure_analysis.csv",
               "casr_development/main_results.csv", "uni_20261225_083247/a/data/episodes.csv")
    save(args.output/"history_sources.json", {k: sha(docs/k) for k in sources})


if __name__ == "__main__":
    main()
