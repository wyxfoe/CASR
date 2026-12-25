"""Read-only S1 input audit. Compare actual conditions with signed, column-wise training ranges."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from campaign_shared import FINGER
from fm_boundary_audit import save_json, table
from fm_vision_probe import read, THRESHOLD
from tacmind_rollout import checksum, require
from uni_eval_compare import cohort, load_cohorts
from uni_eval_metrics import training_reference
from univtac_data import MODES, SEEDS, TASK, protocol

GROUPS = dict(arm_now=range(7), finger_now=(7,),
              arm_lags=tuple(j for j in range(8, 32) if j not in FINGER), finger_lags=FINGER)


def training(original):
    ref = training_reference(original)
    cache = original / "unidev01/cache" / TASK
    seal = read(cache / "complete.json")
    require(protocol(original) == seal["spec"], "different training data")
    arrays = []
    for key in seal["spec"]["train"]:
        f = cache / (key + ".npz")
        require(checksum(f) == seal["files"][f.name], "training cache changed")
        with np.load(f) as src:
            arrays.append(src["cond"])
    raw = np.concatenate(arrays)
    require(len(arrays) == 16 and raw.shape == (515, 32) and raw.dtype == np.float32, "training windows")
    mu, sd = [np.array(ref[k], "f") for k in ("cm", "cs")]
    z = (raw - mu) / sd
    for name, x in [("c_min", raw.min(0)), ("c_max", raw.max(0)), ("peak", abs(z).max(0))]:
        np.testing.assert_array_equal(x, ref[name])
    return mu, sd, raw.min(0), raw.max(0), z.min(0), z.max(0)


def columns(j):
    lag = (0, 1, 4, 8)[j//8]
    finger = j % 8 == 7
    kind = next(k for k, v in GROUPS.items() if j in v)
    return dict(col=j, group=kind, lag=lag, axis="F1" if finger else f"J{j%8+1}",
                unit="um" if finger else "mrad", factor=40000 if finger else 1000)


def limits(bounds):
    mu, sd, lo, hi, low_z, high_z = bounds
    for j in range(32):
        col = columns(j)
        k = col["factor"]
        yield dict(**col, low=float(lo[j])*k, high=float(hi[j])*k, low_z=low_z[j], high_z=high_z[j],
                   mean=float(mu[j])*k, denominator=float(sd[j])*k)


def phase(t, alarm):
    if alarm is None:
        return "no_alarm"
    if t == alarm:
        return "at"
    return "before" if t < alarm else "after"


def read_actual(original, root, mode, packet, bounds):
    mu, sd, *_ = bounds
    if mode == "vision":
        path = original.parent / "fm_boundary_20261225/fm_single01" / f'{packet["scene"]}_{packet["t"]}.npz'
    else:
        path = root / mode / "inputs" / packet["file"]
    require(checksum(path) == packet["sha256"], "different input packet")
    with np.load(path) as p:
        raw, native, x = (p[k][0] for k in ("condition", "x_native", "x"))
        np.testing.assert_array_equal((raw-mu)/sd, native)
        mask = np.isin(np.arange(32), FINGER) & (abs(native) > THRESHOLD)
        eff = np.where(mask, np.float32(0), raw)
        if mode != "vision":
            np.testing.assert_array_equal(eff, p["effective"][0])
        np.testing.assert_array_equal(x, (eff-mu)/sd)
        np.testing.assert_array_equal(x, np.array([packet[f"x_{j}"] for j in range(32)], "f"))
        require(mask.sum() == packet["edits"], "wrong edited channels")
    return raw, native, eff, x, mask


def signed_excess(value, low, high):
    # Zero includes a value exactly equal to a training extremum.
    return value.astype(float) - np.clip(value, low, high).astype(float)


def analyze(original, root, trial, bounds, ranges):
    row, m = trial.r, trial.m
    _, _, lo, hi, low_z, high_z = bounds
    keys = {k: row[k] for k in ("policy", "scene", "success", "strict_all", "first_alarm_t")}
    alarm = row["first_alarm_t"]
    cells, requests = [], []
    for p in trial.requests:
        t = p["t"]
        raw, native, eff, x, mask = read_actual(original, root, row["policy"], p, bounds)
        amount, excess_z = signed_excess(eff, lo, hi), signed_excess(x, low_z, high_z)
        np.testing.assert_array_equal(amount != 0, excess_z != 0)
        key = dict(**keys, t=t, phase=phase(t, alarm))
        record = dict(**key, edits=p["edits"], finger_now_um=float(eff[7])*40000, finger_now_z=x[7],
                      rewrite_mrad=m["rewrite_mrad"][t] if t else None,
                      jump_mrad=m["jump_mrad"][t] if t else None, post_mae_mrad=m["post_mae_mrad"][t],
                      alarm=int(m["alarm"][t]), input_sha256=p["sha256"])
        for j, col in enumerate(ranges):
            k = col["factor"]
            cells.append(dict(**key, **col, raw=float(raw[j])*k, native_z=native[j], edited=int(mask[j]),
                              actual=float(eff[j])*k, actual_z=x[j], excess=amount[j]*k, excess_z=excess_z[j]))
        for name, idx in GROUPS.items():
            ids = list(idx)
            outside = [j for j in ids if amount[j]]
            j = max(ids, key=lambda i: abs(excess_z[i])) if outside else None
            record.update({name+"_n": len(outside), name+"_cols": " ".join(map(str, outside)),
                           name+"_max_abs_z": abs(x[ids]).max(), name+"_most_outside": j,
                           name+"_excess_z": excess_z[j] if j is not None else 0.,
                           name+"_excess": amount[j]*ranges[j]["factor"] if j is not None else 0.})
        requests.append(record)
    episode = dict(**keys, n=len(requests), earliest_other_pose=row["first_other_pose_state"],
                   peak_rewrite_t=row["max_rewrite_t"], peak_rewrite_mrad=row["max_rewrite_mrad"])
    for name in GROUPS:
        crossed = [x for x in requests if x[name+"_n"]]
        worst = max(crossed, key=lambda x: abs(x[name+"_excess_z"]), default=None)
        episode.update({name+"_first_t": crossed[0]["t"] if crossed else None,
                        name+"_first_cols": crossed[0][name+"_cols"] if crossed else None,
                        name+"_n": len(crossed), name+"_peak_t": worst and worst["t"],
                        name+"_peak_col": worst and worst[name+"_most_outside"],
                        name+"_peak_excess_z": worst and worst[name+"_excess_z"]})
    for when in ("before", "at", "after", "no_alarm"):
        sub = [x for x in requests if x["phase"] == when]
        episode[when+"_requests"] = len(sub)
        for name in GROUPS:
            episode[when+"_"+name] = sum(x[name+"_n"] > 0 for x in sub)
    return episode, requests, cells


def run(original, root, out):
    data = load_cohorts(original, root)[0]
    bounds = training(original)
    ranges = list(limits(bounds))
    cases, packets, cells = [], [], []
    for mode in MODES:
        for scene in SEEDS:
            r = cohort(data, mode, "S1", scene)
            ep, requests, detail = analyze(original, root, r, bounds, ranges)
            cases.append(ep)
            packets.extend(requests)
            cells.extend(detail)
    require(len(cells) == len(packets)*32 and len(cases) == 20, "missing S1 input evidence")
    out.mkdir(parents=True, exist_ok=False)
    for name, rows in [("training", ranges), ("cells", cells), ("requests", packets), ("episodes", cases)]:
        table(out / (name+".csv"), rows)
    save_json(out / "manifest.json", dict(script=checksum(__file__), episodes=len(cases), requests=len(packets),
              windows=515, files={p.name: checksum(p) for p in sorted(out.glob("*.csv"))}))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("original", "root", "out"):
        p.add_argument("--"+key, type=Path, required=True)
    run(**vars(p.parse_args()))
