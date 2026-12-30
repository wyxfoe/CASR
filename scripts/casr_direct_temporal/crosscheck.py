"""Independent CPU check of released Table 3 without importing its analysis package.

Every resample below is computed by indexing the twenty per-scene values
directly. The production estimator instead uses the scene count matrix.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np

SCENES = [*range(9000, 9005), *range(9100, 9115)]
SEEDS = [0, 1, 2]
POLICIES = {"V":"vision", "D":"direct", "NF":"casr"}
SUFFIX = ["", "_SPAVG", "_SHORT", "_CUR"]
SAMPLES = 10_000
RNG_SEED = 20261229
FINGERPRINT = [a+"_"+b+"_sha256" for a in ("reset", "initial") for b in ("joints", "objects", "destination")]


def read(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def close(observed, expected, context):
    ok = observed == "N/A" if expected is None else math.isclose(float(observed), expected, abs_tol=1e-9, rel_tol=0)
    require(ok, f"{context}: {observed} rather than {expected}")


def limits(values, clusters):
    finite = values[np.isfinite(values)]
    if clusters < 2 or len(finite) == 0:
        return None, None, 0
    # Explicit sorted order statistics with fractional ranks.
    x = np.sort(finite)
    out = []
    for p in (.025, .975):
        rank = (len(x)-1)*p
        k = int(rank)
        out.append(x[k]+(rank-k)*(x[math.ceil(rank)]-x[k]))
    return out[0], out[1], len(x)


def contrast_arms(contrast):
    for policy in POLICIES:
        for name, left, right in [
            ("spatial_minus_long", "_SPAVG", ""), ("D_temporal", "_SHORT", ""),
            ("current_minus_long", "_CUR", ""), ("G_long", "", "_CUR"), ("G_short", "_SHORT", "_CUR")
        ]:
            if contrast == name+"_"+policy:
                return policy+left, policy+right
    for suffix in SUFFIX:
        if contrast == "CASR_minus_Direct_"+(suffix[1:] or "LONG"):
            return "NF"+suffix, "D"+suffix
    return {
        "I_long": ("NF","NF_CUR","D","D_CUR"),
        "I_short": ("NF_SHORT","NF_CUR","D_SHORT","D_CUR"),
        "I_sampling": ("NF_SHORT","NF","D_SHORT","D"),
    }[contrast]


def seed_filter(seed):
    return np.tile([seed=="all" or seed==str(s) for s in SEEDS], (len(SCENES),1))


def absolute(r, mask, arrays, draws):
    lift, success = arrays[r["mode"],"correct_lift"], arrays[r["mode"],"success"]
    for name, good, eligible in (("lift", lift, mask), ("sr", success, mask),
                                 ("placement", success, mask & lift.astype(bool))):
        a = (eligible * good).sum(axis=1)
        b = eligible.sum(axis=1)
        numerator, denominator = a.sum(), b.sum()
        close(r[name+"_num"], numerator, name)
        close(r[name+"_den"], denominator, name)
        point = 100*numerator/denominator if denominator else None
        close(r[name+"_pct"], point, name)
        with np.errstate(invalid="ignore"):
            v = 100*a[draws].sum(axis=1)/b[draws].sum(axis=1)
        lo, hi, _ = limits(v, np.count_nonzero(b))
        close(r[name+"_ci95_low"], lo, name)
        close(r[name+"_ci95_high"], hi, name)


def paired(r, arrays, poses, draws):
    arms = contrast_arms(r["contrast"])
    metric = r["metric"]
    require(r["arms"] == "|".join(arms), "contrast definition")
    delta = arrays[arms[0],metric]-arrays[arms[1],metric]
    if len(arms) == 4:
        delta = delta-arrays[arms[2],metric]+arrays[arms[3],metric]
    strict = np.logical_and.reduce([poses[arms[0]] == poses[m] for m in arms[1:]])
    mask = seed_filter(r["seed"])
    close(r["strict_pairs"], (strict & mask).sum(), "strict matches")
    if r["subset"] == "strict":
        mask &= strict
    require(int(r["pairs"]) == mask.sum(), "pair count")
    samples = delta[mask]
    for k, v in (("wins", (samples>0).sum()), ("ties", (samples==0).sum()), ("losses", (samples<0).sum()),
                  ("difference_n", samples.sum())):
        close(r[k], v if samples.size else None, k)
    per_scene = np.array([d[m].mean() if m.any() else np.nan for d,m in zip(delta,mask)])
    n = int(np.isfinite(per_scene).sum())
    close(r["clusters"], n, "clusters")
    close(r["delta_pp"], np.nanmean(per_scene)*100 if n else None, r["contrast"])
    sample = per_scene[draws]
    with np.errstate(invalid="ignore"):
        distribution = np.nansum(sample, axis=1)*100 / np.isfinite(sample).sum(axis=1)
    lo, hi, valid = limits(distribution, n)
    for key, value in (("ci95_low_pp",lo), ("ci95_high_pp",hi), ("valid_draws",valid)):
        close(r[key], value, r["contrast"]+" "+key)
    return distribution


def lift_cell(r, arrays, poses):
    a, b = contrast_arms(r["contrast"])
    mask = seed_filter(r["seed"])
    if r["subset"] == "strict":
        mask &= poses[a]==poses[b]
    cell = {"both":(1,1), "a_only":(1,0), "b_only":(0,1), "neither":(0,0)}[r["lift_cell"]]
    subset = mask & (arrays[a,"correct_lift"] == cell[0]) & (arrays[b,"correct_lift"] == cell[1])
    sa, sb = (int(arrays[m,"success"][subset].sum()) for m in (a,b))
    for k,v in (("cell_n",subset.sum()), ("a_success",sa), ("b_success",sb), ("success_difference_n",sa-sb)):
        close(r[k], v, k)


def stage(r, by_mode):
    block = [b for b in by_mode[r["mode"]] if r["seed"] in ("all", b["seed"])]
    name = r["metric"]
    if name == "arm_mae_mrad":
        close(r["median"], np.median([float(b[name]) for b in block]), name)
        close(r["den"], len(block), name)
        return
    fields = ("num","den","unknown","ineligible")
    if name in ("rejection","reexploration","repeated"):
        values = [sum(int(b[name+"_"+k]) for b in block) for k in fields]
    else:
        x = [b[name] for b in block]
        values = [x.count("1"), x.count("0")+x.count("1"), x.count("-1"), x.count("")]
    for k,v in zip(fields, values):
        close(r[k], v, name)
    close(r["pct"], 100*values[0]/values[1] if values[1] else None, name)


def analyse(episodes, tables, index_file, *, historical=False, save_distributions=None):
    modes = [m+s for m in POLICIES for s in SUFFIX if not (historical and m=="D" and s in SUFFIX[2:])]
    body = read(episodes)
    by_key = {(r["mode"], int(r["scene"]), int(r["seed"])):r for r in body}
    require(len(body) == len(by_key) == len(modes)*60, "matrix size")
    by_mode = {mode:[by_key[mode,t,s] for t in SCENES for s in SEEDS] for mode in modes}
    require(all(r["status"] in ("valid_success", "valid_failure", "valid_timeout")
                and int(r["success"]) == int(r["status"]=="valid_success") for r in body), "terminal type")
    arrays = {(m,name):np.array([int(r[name]) for r in rows]).reshape(20,3)
              for m,rows in by_mode.items() for name in ("success","correct_lift")}
    poses = {m:np.array(["".join(r[k] for k in FINGERPRINT) for r in rows]).reshape(20,3)
             for m,rows in by_mode.items()}
    draws = np.random.default_rng(RNG_SEED).choice(20, size=(SAMPLES,20), replace=True)
    if index_file:
        with np.load(index_file, allow_pickle=False) as saved:
            require(np.array_equal(draws, saved["indices"]) and np.array_equal(SCENES, saved["scene_ids"])
                    and np.array_equal(SEEDS, saved["seeds"]), "wrong bootstrap draw order")
    records = read(tables/"absolute_results.csv")+read(tables/"per_seed.csv")
    require(len(records) == len(modes)*4, "absolute rates")
    for row in records:
        absolute(row, seed_filter(row["seed"]), arrays, draws)
    stages = read(tables/"stage_metrics.csv")
    require(len(stages) == len(modes)*44, "incomplete stage table")
    for row in stages:
        stage(row, by_mode)
    effects = read(tables/"paired_effects.csv")
    if not historical:
        effects += read(tables/"interaction_effects.csv")
        require(len(effects) == 22*2*2*4, "missing contrasts")
    distributions = {}
    for r in effects:
        dist = paired(r, arrays, poses, draws)
        if r["seed"] == r["subset"] == "all":
            distributions[r["contrast"]+"__"+r["metric"]] = dist
    cells = read(tables/"paired_lifts.csv")
    for row in cells:
        lift_cell(row, arrays, poses)
    table = read(tables/"table3.csv")
    tex = (tables/"table3.tex").read_text().split(r"\midrule")[1].split(r"\bottomrule")[0].strip().splitlines()
    require(len(tex) == len(table) == 3, "LaTeX rows")
    for idx, suffix in enumerate(SUFFIX[1:]):
        numeric = []
        for m, label in POLICIES.items():
            for metric, token in (("correct_lift","lift"),("success","sr")):
                formatted = "N/A"
                if m+suffix in modes:
                    diff = int((arrays[m+suffix,metric]-arrays[m,metric]).sum())
                    formatted = f"{100*diff/60:+.1f}" if diff else "0.0"
                numeric.append(formatted)
                require(table[idx][label+"_delta_"+token+"_pp"] == formatted, "Table 3 sign/precision")
        vals = [item.strip().strip("$") for item in tex[idx].split(r"\\")[0].split("&")[1:]]
        require(numeric == vals, "LaTeX cells")
    if save_distributions:
        with save_distributions.open("xb") as f:
            np.savez_compressed(f, **distributions)
    return dict(episodes=len(body), distinct_models=len(modes)*3, stage_rows=len(stages), absolute_rows=len(records),
                paired_and_interaction_rows=len(effects), lift_strata_rows=len(cells), latex_numeric_cells=18,
                correct_lifts=sum(int(r["correct_lift"]) for r in body), successes=sum(int(r["success"]) for r in body),
                resampling="direct cluster index gather, independent fractional order statistics",
                seed=RNG_SEED, draws=SAMPLES, index_sha256=hashlib.sha256(draws.astype("<i8").tobytes()).hexdigest())


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--episodes", type=Path, required=True)
    cli.add_argument("--tables", type=Path, required=True)
    cli.add_argument("--indices", type=Path)
    cli.add_argument("--historical", action="store_true")
    cli.add_argument("--save-distributions", type=Path)
    args = cli.parse_args()
    print(json.dumps(analyse(args.episodes, args.tables, args.indices, historical=args.historical,
                             save_distributions=args.save_distributions), indent=2, sort_keys=True))
