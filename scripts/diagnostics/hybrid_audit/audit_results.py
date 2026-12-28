"""Independent reconstruction of native scores, route checks and cluster-balanced summaries."""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from functools import lru_cache
from pathlib import Path

import numpy as np

from archive import MODES, PRIMARY, SECONDARY, TAU, checksum, load, require, save, sha, table

GROUPS = {"primary": PRIMARY, "secondary": SECONDARY, "layouts": ("sim14", "m02"),
          "shared_sim": ("weight_classify", "hardness_classify", "pull_drawer")}
FVAL = ("fm_mse fm_joint_mse fm_grip_mse gate h_rms hn_rms t_rms t_over_hn cos_t_hn q_pre_over_hn "
        "t_share_q_pre q_over_q_pre cos_q_q_pre cos_q_hn q_vid_rms rv_rms gate_t_rms gate_t_over_rv "
        "cos_gate_t_rv gate_t_share_y rv_share_y y_rms yn_rms ff_rms ff_over_y evidence_rms "
        "evidence_over_h cos_evidence_h injected_rms vid_entropy_norm vid_eff_tokens vid_top1 "
        "vid_top4 vid_slot_tv vid_first_last_tv vid_head_js vid_cam0_mass vid_time0_mass "
        "vid_space_tv_across_time tac_entropy_norm tac_eff_tokens tac_top1 tac_slot_tv "
        "tac_finger0_mass tac_time_center").split()
FH = "fm_mse_h t_over_hn_h gate_t_over_rv_h gate_t_share_y_h vid_eff_tokens_h vid_time0_mass_h".split()
SPACES = ("t", "p", "q_act", "k_tac", "v_tac")
LOSSES = ("total", "joint", "grip")
CHECKS = ("check_t_route", "check_projection_route", "check_loss_mix", "check_h_mean")
GVAL = [f"{p}_{k}_{name}" for p in SPACES for k in LOSSES
        for name in ("query_l2", "direct_l2", "sum_l2", "dot", "cos", "ratio", "cancel")]
GVAL += [f"{p}_jg_{route}_cos" for p in SPACES for route in ("sum", "query", "direct")]
GVAL += ["fm_mse", "fm_joint_mse", "fm_grip_mse", "gate_total", "tac_gate", "query_active",
         "direct_active", *CHECKS]
GH = [f"t_total_{k}_{h}" for k in ("ratio", "cos") for h in ("slot", "h")]
REP = (("query", "hybrid"), ("hybrid", "parallel"), ("query", "parallel"),
       ("hybrid", "vision"), ("query", "vision"))


def readcsv(p):
    with p.open() as f:
        return list(csv.DictReader(f))


@lru_cache(maxsize=32)
def bootstrap(n):
    return np.random.default_rng(20261228).multinomial(n, np.ones(n)/n, size=10000)


def interval(v):
    if len(v) < 2 or not np.isfinite(v).all():
        return (np.nan, np.nan)
    return np.percentile(bootstrap(len(v))@v/len(v), [2.5, 97.5])


def group_by(ids):
    return [np.flatnonzero(ids == k) for k in np.unique(ids)]


def balance(x, groups, typical=False):
    """Input [seed, tau, window, ...]. Output [episode, seed, tau, ...]."""
    fn = np.median if typical else np.mean
    return np.stack([fn(x[:, :, ii], axis=2) for ii in groups])


def describe(row, name, series, groups, typical=False, detail=True):
    if np.isnan(series).all():
        for suffix in (("", "_lo", "_hi") if detail else ("",)):
            row[name+suffix] = np.nan
        return
    require(np.isfinite(series).all(), f"partial missingness {name}")
    per = balance(series, groups, typical)
    row[name] = float(per.mean())
    if detail:
        row[name+"_lo"], row[name+"_hi"] = interval(per.mean((1, 2)))


def safe_ratio(x, y):
    return np.divide(x, y, out=np.full_like(x, np.nan, dtype=np.float64), where=y > 0)


def gradient_metrics(a, space="p", loss="total"):
    def x(key):
        return a[f"{space}_{loss}_{key}"]
    q, d, z, dot = (x(k) for k in ("query_l2", "direct_l2", "sum_l2", "dot"))
    cos = safe_ratio(dot, q*d)
    valid = (q > 0) & (d > 0)
    def indicator(m):
        return np.where(valid, np.asarray(m, dtype="d"), np.nan)
    return dict(norm_q=q, norm_d=d, norm_sum=z, q_over_d=safe_ratio(q, d), d_over_q=safe_ratio(d, q),
                cos=cos, angle=np.degrees(np.arccos(np.clip(cos, -1, 1))),
                negative=indicator(dot < 0), direct_larger=indicator(q < d),
                against_q=indicator(dot + q*q < 0), against_d=indicator(dot + d*d < 0),
                shrink=x("cancel"), cross_fraction=safe_ratio(2*dot, d*d+q*q),
                gripper_joint_cos=a[space+"_jg_sum_cos"])


def native_scores(raw, ep, task, tables):
    groups = group_by(ep)
    counts = np.array([len(ix) for ix in groups])
    n = len(counts)
    w = bootstrap(n)
    estimates = {}
    for mode in MODES:
        for metric, scale, lab in (("joint", 1e3, "joint_mrad"), ("grip", 1., "grip_native")):
            x = np.array([raw[f"{mode}_s{s}_{metric}_mse"] for s in range(3)])*scale**2
            require(x.shape == (3, len(ep)) and np.isfinite(x).all(), "shape of per-window errors")
            sums = np.array([x[:, ix].sum(1) for ix in groups]).T
            series = np.sqrt(sums.sum(1)/counts.sum())
            samples = np.sqrt((w@sums.mean(0))/(w@counts))
            actual = float(np.sqrt(x.mean()))
            estimates[mode, lab] = actual, series, samples
            tables["scores"].append(dict(task=task, mode=mode, metric=lab, windows=len(ep),
                                         episodes=n, value=actual, s0=series[0], s1=series[1], s2=series[2]))
    for a, b in REP:
        for lab in ("joint_mrad", "grip_native"):
            x, seed, reps = estimates[a, lab]
            y, seed2, reps2 = estimates[b, lab]
            lo, hi = np.percentile(reps-reps2, [2.5, 97.5])
            tables["paired_errors"].append(dict(task=task, first=a, second=b, metric=lab, gap=x-y,
                                                 lo=lo, hi=hi, episodes=n, windows=len(ep),
                                                 s0=seed[0]-seed2[0], s1=seed[1]-seed2[1],
                                                 s2=seed[2]-seed2[2]))


def audit_pair(out, group, task, meta, record, names, grad, raw, key, seed, mode):
    f, g = (out/area/group/task/(key+".npz") for area in ("B_features", "C_gradients"))
    rec = [load(k.with_suffix(".json")) for k in (f, g)]
    m = record["manifest"]
    identity = record["completed"]["sha256"]["policy.pt"]
    for source, row, role in zip((f, g), rec, ("features", "gradients")):
        checksum(source, row["sha256"])
        require(row["role"] == role and row["task"] == task and row["key"] == key and
                row["weights"] == identity and row["ready"] == meta and row["tau"] == list(TAU)
                and row["precision"] == "highest" and not row["smoke"], "mixed execution")
    for k in ("catalog", "launch", "torch", "device", "native_noise_sha256"):
        require(rec[0].get(k) == rec[1].get(k), f"mismatched role metadata {key} {k}")
    require(rec[0]["n"] == len(names) and rec[1]["n"] == len(grad), "probe row counts")
    expected_q = mode in ("query", "hybrid")
    expected_d = mode in ("parallel", "hybrid")
    with np.load(f) as v, np.load(g) as t:
        np.testing.assert_array_equal(v["rows"], np.arange(len(names)))
        np.testing.assert_array_equal(t["rows"], grad)
        for a in (v, t):
            np.testing.assert_array_equal(a["tau"], TAU)
        fv = {k: v[k].astype("d") for k in FVAL+FH}
        gv = {k: t[k].astype("d") for k in GVAL+GH}
        for data, size in ((fv, len(names)), (gv, len(grad))):
            for name, col in data.items():
                require(col.shape[:2] == (5, size) and not np.isinf(col).any(), f"{key}: {name}")
        diff = np.abs(v["replay"].astype("d") - raw[key+"_ref"])
        np.testing.assert_equal(float(diff[..., :7].max()), rec[0]["midpoint"]["max_joint_rad"])
        require(rec[0]["midpoint"]["queries"] == 20 and
                rec[0]["midpoint"]["gap_half"] == rec[0]["midpoint"]["gap_end"] == 0,
                "invalid midpoint integration")
        if group in ("primary", "secondary"):
            require(not diff.any(), "native replay mismatch")
        for flags in (v["uses_tactile_query"], t["query_active"]):
            require(np.all(flags == expected_q), "query route")
        for flags in (v["uses_tactile_residual"], t["direct_active"]):
            require(np.all(flags == expected_d), "direct route")
        require(np.all(v["read_after_block1"] == 1), "wrong readout")
        gate = float(gv["tac_gate"][0, 0])
        require(np.all(gv["tac_gate"] == gate) and
                (np.all(fv["gate"] == gate) if expected_d else gate == 1 and np.isnan(fv["gate"]).all()),
                "unmatched tactile gate")
        if not expected_d:
            require(not gv["gate_total"].any(), "disconnected gate")
        for k in ("fm_mse", "fm_joint_mse", "fm_grip_mse"):
            np.testing.assert_allclose(fv[k][:, grad], gv[k], rtol=2e-4, atol=8e-6)
        for data in (fv, gv):
            np.testing.assert_allclose(data["fm_mse"], (7*data["fm_joint_mse"]+data["fm_grip_mse"])/8,
                                       rtol=2e-6, atol=1e-7)
        for space in ("t", "p"):
            for k in LOSSES:
                p = f"{space}_{k}_"
                q, d, comb, dot = [gv[p+j] for j in ("query_l2", "direct_l2", "sum_l2", "dot")]
                require(np.all(q > 0) if expected_q else not q.any(), "query VJP")
                require(np.all(d > 0) if expected_d else not d.any(), "direct VJP")
                err = safe_ratio(abs(comb**2-q**2-d**2-2*dot), (q+d)**2)
                if expected_q or expected_d:
                    require(np.max(err) < 0.001, "failed norm identity with interaction")
                else:
                    require(not comb.any(), "Vision tactile gradient")
    discrepancy = abs(fv["fm_mse"][:, grad]-gv["fm_mse"])
    summary = dict(task=task, mode=mode, seed=seed, train_git=m["git"], original=m["device"],
                   params=m["params"], last_step=record["step"], cond_dim=len(raw["cm"])+(3 if "dataset" in record else 0),
                   raw_gate=gate, learned_gate=int(expected_d), config=m["config_sha256"],
                   train_split=m["split_sha256"], order=record["completed"].get("order_sha256", "NA"),
                   catalog=rec[0]["catalog"], val_data=record["completed"]["sha256"].get("val.npz", "NA"),
                   cuda_noise=rec[0].get("native_noise_sha256", "NA"),
                   max_fm_delta=discrepancy.max(), mean_fm_delta=discrepancy.mean(),
                   max_joint_replay_mrad=1000*diff[..., :7].max(), max_grip_replay=diff[..., 7].max(),
                   **{k: float(gv[k].max()) for k in CHECKS},
                   checkpoint=record["root"]+"/policy.pt", sha256=identity, manifest=record["completed"]["sha256"]["manifest.json"],
                   input_receipt=meta, features=rec[0]["sha256"], gradients=rec[1]["sha256"],
                   features_gpu=rec[0]["uuid"], gradients_gpu=rec[1]["uuid"], torch=rec[0]["torch"],
                   feature_launch=rec[0]["launch"], gradient_launch=rec[1]["launch"],
                   feature_probe=rec[0]["probe"], gradient_probe=rec[1]["probe"])
    return summary, fv, gv

def read_data(out, group, task, tables):
    d = out/"shared"/task
    ready = load(d/"ready.json")
    checks = {}
    for k, h in ready["files"].items():
        if k == "features.npz" and not (d/k).exists():
            # TacMind cached tensors stay on the offline host. Both jobs checked their hashes.
            require(task.startswith("recog"), "unexpected missing video")
            checks[k] = "remote"
        else:
            checksum(d/k, h)
            checks[k] = "local"
    manifest = load(d/"models.json")
    checksum(d/"native.npz", manifest["native_sha"])
    records = manifest["models"]
    raw = {}
    for name in ("inputs.npz", "native.npz"):
        with np.load(d/name, allow_pickle=False) as x:
            for k, v in x.items():
                if k in raw:
                    np.testing.assert_array_equal(raw[k][:len(v)], v)
                else:
                    raw[k] = v
    n = int(raw["nval"])
    require(len(raw["target"]) == n == ready["nval"], "sample count")
    np.testing.assert_array_equal(raw["target"], raw["y"][:n])
    ids, phase, grad = raw["ids"], raw["phase"], np.flatnonzero(raw["grad"])
    validate = readcsv(d/"windows.csv")
    require(len(validate) == len(ids) and all(
        int(r["row"]) == i and r["phase"] == phase[i] and int(r["episode"]) == ids[i, 0] and
        int(r["t"]) == ids[i, 1] and int(r["gradient"]) == int(raw["grad"][i]) and
        r["split"] == ("val" if i < n else "train") for i, r in enumerate(validate)), "window keys")
    require(not set(ids[:n, 0]) & set(ids[n:, 0]), "partition overlap")
    require(sum(grad < n) == min(192, n) and sum(grad >= n) == (0 if task == "m02" else 128),
            "wrong gradient sample")
    tables["samples"].append(dict(task=task, group=group, val_windows=n, val_units=len(set(ids[:n, 0])),
                                  grad_val=int(sum(grad < n)), grad_val_units=len(set(ids[grad[grad<n], 0])),
                                  train_sample=int(sum(grad >= n)), train_units=len(set(ids[n:, 0])),
                                  metadata_sha=sha(d/"ready.json"), features_sha=ready["files"]["features.npz"],
                                  archive=checks["features.npz"]))
    native_scores(raw, ids[:n, 0], task, tables)
    bank = {}
    for mode in MODES:
        fv = []
        gv = []
        for seed in range(3):
            key = f"{mode}_s{seed}"
            row, f, g = audit_pair(out, group, task, sha(d/"ready.json"), records[key],
                                   ids, grad, raw, key, seed, mode)
            tables["checkpoints"].append(row)
            fv.append(f)
            gv.append(g)
        bank[mode] = ({k: np.stack([z[k] for z in fv]) for k in FVAL+FH},
                      {k: np.stack([z[k] for z in gv]) for k in GVAL+GH})
    checked = [r for r in tables["checkpoints"] if r["task"] == task]
    require(len({r["cuda_noise"] for r in checked}) == 1, "unequal CUDA noise")
    require(len({str(r["train_split"]) for r in checked}) == 1, "unequal cohort split")
    for seed in range(3):
        order = {r["order"] for r in checked if r["seed"] == seed}
        require(len(order) == 1 and (not task.startswith("recog") or "NA" not in order),
                "missing or conflicting native order")
    return ids[:, 0], phase, grad, n, bank


def tactile_pullback(g):
    """Relative lengths of the two derivatives from Y back to T for the actual dL/dY.

    At dropout=0 the direct VJP is exactly gate * dL/dY. The inferred query gain is
    a directional Jacobian norm, not the spectral norm and not a performance metric.
    """
    gate = np.abs(g["tac_gate"])
    require(np.all(gate > 0), "undefined pullback for zero direct gate")
    q, d = (g[f"t_total_{k}_l2"] for k in ("query", "direct"))
    require(np.all(d > 0), "undefined pullback for zero dL/dY")
    return dict(query_gain=gate*safe_ratio(q, d), direct_gain=gate)


def summarize_grads(tables, task, ep, g, split):
    groups = group_by(ep)
    gain = dict(task=task, split=split, episodes=len(groups), windows=len(ep))
    for k, val in tactile_pullback(g).items():
        describe(gain, k, val, groups, True)
        for i in range(3):
            describe(gain, k+f"_s{i}", val[i:i+1], groups, True, False)
    tables["pullback"].append(gain)
    for space in SPACES:
        for loss in LOSSES:
            row = dict(task=task, split=split, space=space, loss=loss, windows=len(ep), episodes=len(groups))
            metrics = gradient_metrics(g, space, loss)
            for k, val in metrics.items():
                describe(row, k, val, groups, k in ("q_over_d", "d_over_q", "norm_q", "norm_d", "norm_sum"),
                         detail=True)
            tables["gradient_routes"].append(row)
            if loss == "total":
                for seed in range(3):
                    per = dict(task=task, split=split, space=space, seed=seed)
                    for k, val in metrics.items():
                        describe(per, k, val[seed:seed+1], groups,
                                 k in ("q_over_d", "d_over_q", "norm_q", "norm_d", "norm_sum"), False)
                    tables["gradient_seeds"].append(per)
    for space in SPACES:
        attr = dict(task=task, split=split, space=space)
        s = g[f"{space}_total_sum_l2"]
        total = g["p_total_sum_l2"]
        for suffix in ("query", "direct", "sum"):
            j, v = (g[f"{space}_{k}_{suffix}_l2"] for k in ("joint", "grip"))
            describe(attr, f"grip_dominates_{suffix}", (v > 7*j).astype("d"), groups)
            describe(attr, f"grip_to_joint_{suffix}", safe_ratio(v, 7*j), groups, typical=True)
            describe(attr, f"cos_jg_{suffix}", g[f"{space}_jg_{suffix}_cos"], groups)
        if space != "t":
            describe(attr, "share_param_sq", safe_ratio(s, total)**2, groups)
        else:
            attr.update(share_param_sq=np.nan, share_param_sq_lo=np.nan, share_param_sq_hi=np.nan)
        tables["joint_gripper"].append(attr)


def stage_effects(tables, task, ep, phases, b, g, mask):
    """All validation features and only the matched subset for gradients."""
    view = {"features": (ep, phases, {k: b[k] for k in (
        "t_over_hn", "gate_t_over_rv", "gate_t_share_y", "cos_gate_t_rv", "evidence_over_h",
        "vid_eff_tokens", "vid_time0_mass", "vid_cam0_mass", "vid_slot_tv", "tac_eff_tokens")})}
    route = gradient_metrics(g)
    view["gradients"] = (ep[mask], phases[mask],
                         {k: route[k] for k in ("d_over_q", "cos", "negative", "against_q", "cross_fraction")})
    for source, (ids, phase, obj) in view.items():
        for k, val in obj.items():
            typical = k == "d_over_q"
            for stage in np.unique(phase):
                select = np.where(phase == stage)[0]
                groups = group_by(ids[select])
                curve = balance(val[:, :, select], groups, typical).mean((1, 2))
                lo, hi = interval(curve)
                tables["phase"].append(dict(task=task, metric=k, source=source, phase=stage, n=len(select),
                                            episodes=len(curve), mean=curve.mean(), lo=lo, hi=hi))
            transitions = {"draw": (("approach", "transfer"), ("transfer", "at_bottle")),
                           "dispense": (("withdraw", "over_to_release"),),
                           "recog07": (("before", "contact"), ("contact", "between"), ("contact", "after")),
                           "cap": (("approach", "grasp_to_release"),),
                           "gauze": (("approach", "grasp_to_release"), ("grasp_to_release", "released"))}
            for before, after in transitions.get(task, ()):
                diffs = []
                for ix in group_by(ids):
                    a = ix[phase[ix] == before]
                    z = ix[phase[ix] == after]
                    if not len(a) or not len(z):
                        continue
                    change = balance(val, [a, z], typical).mean((1, 2))
                    diffs.append(change[1]-change[0])
                if diffs:
                    lo, hi = interval(np.array(diffs))
                    tables["phase_pairs"].append(dict(task=task, metric=k, source=source,
                        before=before, after=after, episodes=len(diffs), up=int((np.array(diffs)>0).sum()),
                        mean=float(np.mean(diffs)), lo=lo, hi=hi))


def along_axes(tables, task, ep, grad, b, g):
    groups, samples = group_by(ep), group_by(ep[grad])
    for k in ("t_over_hn", "gate_t_over_rv", "gate_t_share_y", "vid_eff_tokens", "vid_slot_tv",
              "fm_mse", "fm_joint_mse", "fm_grip_mse", "cos_gate_t_rv"):
        curve(tables, task, k, balance(b[k], groups), "tau", len(ep))
    for k in ("t", "p", "q_act", "k_tac", "v_tac"):
        for m, val in gradient_metrics(g, k).items():
            if m not in ("d_over_q", "cos", "against_q", "direct_larger", "norm_q", "norm_d", "cross_fraction"):
                continue
            v = balance(val, samples, m in ("d_over_q", "norm_q", "norm_d"))
            curve(tables, task, k+"_"+m, v, "tau", len(grad))
    for k in FH:
        v = balance(b[k], groups).mean(2)
        curve(tables, task, k, v, "h", len(ep))
    for k in GH:
        v = 1/g[k] if "ratio" in k else g[k]
        v = balance(v, samples, "ratio" in k).mean(2)
        curve(tables, task, k.replace("_ratio", "_d_over_q"), v, "h", len(grad))


def curve(tables, task, key, values, axis, nw):
    """values is [independent unit, seed, tau or horizon]."""
    x = TAU if axis == "tau" else range(1, 17)
    require(values.shape == (len(values), 3, len(x)) and np.isfinite(values).all(), "curve")
    for tick, col in zip(x, values.transpose(2, 0, 1)):
        lo, hi = interval(col.mean(1))
        tables["curves"].append(dict(task=task, metric=key, axis=axis, x=tick, windows=nw,
                                     episodes=len(col), mean=col.mean(), lo=lo, hi=hi,
                                     s0=col[:, 0].mean(), s1=col[:, 1].mean(), s2=col[:, 2].mean()))


def analyze_task(out, group, task, tables):
    ep, phases, grad, n, bank = read_data(out, group, task, tables)
    vg = grad[grad < n]
    groups, samp = group_by(ep[:n]), group_by(ep[vg])
    metrics = {}
    for mode, (fv, gv) in bank.items():
        row = dict(task=task, mode=mode, val_windows=n, episodes=len(groups))
        for k in FVAL:
            describe(row, k, fv[k][:, :, :n], groups, detail=False)
        tables["activation"].append(row)
        for split, sel in (("val", grad < n), ("train", grad >= n)):
            if not sel.any():
                continue
            ids = ep[grad[sel]]
            g = {k: x[:, :, sel] for k, x in gv.items()}
            if mode == "hybrid":
                summarize_grads(tables, task, ids, g, split)
                if split == "val":
                    b = {k: x[:, :, :n] for k, x in fv.items()}
                    along_axes(tables, task, ep[:n], vg, b, g)
                    stage_effects(tables, task, ep[:n], phases[:n], b, g, vg)
            control = dict(task=task, mode=mode, split=split, windows=len(ids), episodes=len(set(ids)))
            for space in ("p", "t"):
                for route in ("query", "direct", "sum"):
                    name = space+"_total_"+route+"_l2"
                    describe(control, name, g[name], group_by(ids), typical=True, detail=False)
            tables["gradient_controls"].append(control)
        metrics[mode] = {}
        for k in ("fm_mse", "gate_t_over_rv", "t_over_hn", "vid_eff_tokens", "vid_slot_tv",
                  "gate_t_share_y", "cos_q_hn", "evidence_over_h", "vid_time0_mass", "tac_eff_tokens"):
            metrics[mode][k] = balance(fv[k][:, :, :n], groups).mean(2)
        for space in ("p", "t"):
            for route in ("query", "direct"):
                k = space+"_total_"+route+"_l2"
                metrics[mode][k] = balance(gv[k][:, :, grad < n], samp, True).mean(2)
    for a, b in REP:
        for k in metrics[a]:
            v = metrics[a][k]-metrics[b][k]
            inactive = (("_query_l2" in k and not {a, b}.issubset({"hybrid", "query"})) or
                        ("_direct_l2" in k and not {a, b}.issubset({"hybrid", "parallel"})))
            if inactive or np.isnan(v).any():
                continue
            lo, hi = interval(v.mean(1))
            tables["paired_features"].append(dict(task=task, first=a, second=b, metric=k,
                episodes=len(v), delta=v.mean(), lo=lo, hi=hi,
                s0=v[:, 0].mean(), s1=v[:, 1].mean(), s2=v[:, 2].mean()))
    f, g = bank["hybrid"]
    gr = gradient_metrics(g)
    for ix in groups:
        j = np.flatnonzero(ep[grad] == ep[ix[0]])
        row = dict(task=task, episode=int(ep[ix[0]]), windows=len(ix), grad_windows=len(j))
        for k in ("t_over_hn", "gate_t_over_rv", "gate_t_share_y", "vid_eff_tokens", "fm_mse"):
            row[k] = f[k][:, :, ix].mean()
        for k in ("d_over_q", "negative", "cos", "against_q", "against_d", "cross_fraction"):
            row[k] = balance(gr[k], [j], k == "d_over_q").mean() if len(j) else np.nan
        tables["validation_units"].append(row)
    print(task, "checked", n, "windows,", len(vg), "grad windows", flush=True)


def audit_batch(out, tables):
    src = out/"master/batch01"
    log = load(src/"receipt.json")
    checksum(src/"batch_vjp.csv", log["sha256"])
    for task in PRIMARY:
        root = out/"shared"/task
        for seed in range(3):
            tag = f"hybrid_s{seed}"
            record = load(root/"models.json")["models"][tag]
            require(log["files"][task+"/"+tag] == dict(
                weight=record["completed"]["sha256"]["policy.pt"], ready=sha(root/"ready.json")),
                "mismatched batch inputs")
    rows = readcsv(src/"batch_vjp.csv")
    require(len(rows) == len({(r["task"], r["seed"], r["split"], r["tau"], r["loss"], r["space"])
                              for r in rows}) == 1350, "batch VJP coverage")
    for task in PRIMARY:
        for split in ("train", "val"):
            for space in ("q_act", "k_tac", "v_tac", "p", "norm_z"):
                for loss in LOSSES:
                    values = [r for r in rows if (r["task"], r["split"], r["space"], r["loss"]) ==
                              (task, split, space, loss)]
                    require(len(values) == 15, "batch checks")
                    def col(k):
                        return np.array([float(r[k]) for r in values])
                    if space == "p" and loss == "total":
                        for entry in values:
                            seed = int(entry["seed"])
                            i = TAU.index(float(entry["tau"]))
                            source = out/f"C_gradients/primary/{task}/hybrid_s{seed}.npz"
                            with np.load(source) as g:
                                ref = g["fm_mse"][i, 192:] if split == "train" else g["fm_mse"][i, :192]
                            np.testing.assert_allclose(float(entry["fm"]), ref.mean(), rtol=2e-4, atol=8e-6)
                    tables["batch_gradients"].append(dict(task=task, split=split, loss=loss, space=space,
                        n=len(values), d_over_q=np.median(1/col("ratio")), lo_observed=np.min(1/col("ratio")),
                        hi_observed=np.max(1/col("ratio")), mean_cos=col("cos").mean(),
                        direct_larger=int(sum(col("ratio") < 1)), against_q=int(sum(col("versus_query") < 0)),
                        against_d=int(sum(col("versus_direct") < 0)), add_max=col("add_error").max(),
                        mix_max=col("mix_error").max()))


def verify_and_export(out, dest):
    tables = defaultdict(list)
    for group, tasks in GROUPS.items():
        for task in tasks:
            analyze_task(out, group, task, tables)
    audit_batch(out, tables)
    rows = tables["checkpoints"]
    require(len(rows) == 132 and len({r["sha256"] for r in rows}) == 96, "unexpected policy count")
    for a, b in [("sim14", "m02"), ("pull_drawer", "weight_classify"), ("pull_drawer", "hardness_classify")]:
        for col in ("sha256", "manifest"):
            require([r[col] for r in rows if r["task"] == a] == [r[col] for r in rows if r["task"] == b],
                    "different checkpoint identity")
    for name, data in tables.items():
        table(dest/(name+".csv"), [{k: ("NA" if isinstance(v, (np.floating, float)) and np.isnan(v)
                                        else v) for k, v in r.items()} for r in data])
    check = dict(checkpoints=len({r["sha256"] for r in rows}), task_models=len(rows),
                 max_errors={k: float(max(r[k] for r in rows)) for k in ("max_fm_delta", *CHECKS)},
                 input_sets={k: list(v) for k, v in GROUPS.items()}, n_bootstrap=10000,
                 fixed_seeds=[0, 1, 2], tau=list(TAU), source=sha(__file__))
    save(dest/"checks.json", check)
    print(check, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--dest", type=Path, required=True)
    args = p.parse_args()
    verify_and_export(args.out, args.dest)
