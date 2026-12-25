"""Reconstruct retained Vision conditions and relate them to the observed commands."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import h5py
import numpy as np

if __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from fm_boundary_audit import physical_condition
from uni_state_compare import (EXEC, check_independent, group_source, local_pose, predicate, read,
                               read_csv, read_episode, require, sha, shared, table, write)
from uni_state_load import CACHE_SHA, N_TRAIN, cache_rows, protocol, statistics


def prefix(q, item, correct, other, target=None):
    """Compare one measured state at each end of the first executed prefix."""
    axis = correct[:2].astype(float) - other[:2]
    axis /= np.linalg.norm(axis)
    delta = item[EXEC, :2].astype(float) - item[0, :2]
    result = dict(q0_j1_mrad=1e3*q[0, 0], q0_j7_mrad=1e3*q[0, 6], f1_um=1e6*q[0, 7],
                  f2_um=1e6*q[0, 8], item_y0_mm=1e3*item[0, 1], item_dy_mm=1e3*delta[1],
                  goal_projection_mm=1e3*(delta @ axis))
    for j in (0, 6):
        result[f"observed_dj{j+1}_mrad"] = 1e3*(float(q[EXEC, j])-q[0, j])
        if target is not None:
            result[f"command_dj{j+1}_mrad"] = 1e3*(float(target[EXEC-1, j])-q[0, j])
    return result


def train_prefixes(root, ids):
    """Only the original 16 training demonstrations, never validation for ranges."""
    spec = protocol(root)
    for name in spec["train"]:
        rec = spec["files"][name]
        path = root / "data" / rec["file"]
        require(sha(path) == rec["sha256"], "training trajectory changed")
        with h5py.File(path, "r") as f:
            q = f["embodiment/joint"][:].astype(float)
            items = {k: f["actor/"+k+"_prism"][:] for k in ("plain", "rough")}
            pads = {k: f["actor/"+k+"_pad"][0] for k in ("green", "orange")}
        choice, = [k for k, item in items.items() if abs(item[0, 1]) < .02]
        goal, other = ("orange", "green") if choice == "rough" else ("green", "orange")
        require(predicate(*local_pose(items[choice], pads[goal]))[-1], "unexpected training outcome")
        demo = int(name[-3:])
        ticks = ids[ids[:, 0] == demo, 1]
        np.testing.assert_array_equal(ticks, np.arange(len(q)-16))
        yield dict(demo=demo, choice=choice, goal=goal, states=len(q), origins=len(ticks),
                   last_origin=ticks[-1], **prefix(q, items[choice], pads[goal], pads[other]))


def channel(raw):
    part, j = divmod(raw, 8)
    name = f"J{j+1}" if j < 7 else "F1"
    return name if not part else name + "_lag" + str((0, 1, 4, 8)[part])


def excursion(x, train_max, schema):
    """Compare each *retained* coordinate to its training absolute z maximum."""
    cols = shared.indices(schema)
    require(schema in ("S2", "S3") and x.shape == train_max.shape == (len(cols),)
            and np.isfinite(x).all() and np.isfinite(train_max).all(), "invalid retained channels")
    excess = abs(x.astype(float)) - train_max
    peak, worst = abs(x).argmax(), excess.argmax()
    return dict(max_channel=channel(cols[peak]), signed_peak_z=x[peak], f1_z=x[7],
                current_max_abs_z=abs(x[:8]).max(), lag_max_abs_z=abs(x[8:]).max() if len(x) > 8 else None,
                outside_channels=int((excess > 1e-5).sum()), margin_channel=channel(cols[worst]),
                margin_input_z=x[worst], margin_train_abs_z=train_max[worst], margin_z=excess[worst])


def verify_packet(packet, job, scene, t, q, raw, plan, norm):
    """The simulator records metres. Scaling is applied only in the policy condition."""
    schema = job["schema"]
    np.testing.assert_array_equal(packet["key"], [0, scene, t])
    require(packet["job"].tobytes().hex() == shared.digest(job), "packet from a different job")
    np.testing.assert_array_equal(packet["state"], q[np.maximum(t+np.arange(-8, 1), 0), :8])
    np.testing.assert_array_equal(packet["condition"], raw)
    selected = shared.select_condition(raw, schema)
    np.testing.assert_array_equal(packet["effective"], selected)
    x = shared.standardize(raw, norm, schema)
    for key in ("x", "x_native"):
        np.testing.assert_allclose(packet[key], x, rtol=1e-6, atol=1e-6)
    np.testing.assert_array_equal(packet["physical"], plan)
    np.testing.assert_array_equal(packet["prefix"], plan[:EXEC])
    return packet["x"][0]


def pad_visits(positions, goal):
    """Count green-pad poses independently of whether green is the goal."""
    field = "success" if goal == "green" else "other_pose"
    green = [r["state"] for r in positions if r[field]]
    zero = [r["state"] for r in positions if r["left_mm"] == r["right_mm"] == 0]
    end = positions[-1]
    return dict(first_green_state=green[0] if green else None, green_states=len(green),
                green_through_end=int(bool(green) and len(green) == len(positions)-green[0]),
                first_no_press_state=zero[0] if zero else None, no_press_states=len(zero),
                projected_9_mm=positions[9]["projected_mm"], projected_16_mm=positions[16]["projected_mm"],
                end_green_mm=end["goal_mm" if goal == "green" else "other_mm"],
                **{"end_"+k: end[k] for k in ("dx_mm", "dy_mm", "dz_mm", "cosine")})


def inspect(batch, schema, train, tables):
    group = "b_" + schema.lower()
    run = batch / schema.lower()
    source, actual, ck, path = group_source(None, batch, group)
    job = shared.read_job(run / "job.json")
    seal = read(path.parent / "manifest.json")
    inputs = run / "inputs"
    meta = read(inputs / "inputs.json")
    require(actual == schema and meta["job"] == job and meta["archive"] == seal["archive"] and
            meta["weights"]["policy.pt"] == ck and meta["fusion"] == "vision" and
            meta["completed"] == sha(run / "train/completed.json") and
            meta["cond_dim"] == job["cond_dim"], "wrong inference record")
    for file in ("requests.csv", "validation.csv"):
        require(sha(path.parent / file) == seal["files"][file], "verified CSV changed")
    refs = list(read_csv(path.parent / "requests.csv"))
    require(len(refs) == len(meta["receipts"]) == seal["requests"] and
            {r["file"] for r in refs} == set(meta["receipts"]), "missing or duplicate packets")
    valid = list(read_csv(path.parent / "validation.csv"))
    require([r["t"] for r in valid] == [0, 8, 16] and all(
            r["job_id"] == group and r["schema"] == schema and r["calls"] == 20 and
            r["validation_scene"] == 83 for r in valid), "unexpected validation records")
    tables["online_validation"].extend(valid)
    raw_c, y, ids = (train[k] for k in ("cond", "target", "ids"))
    c = shared.select_condition(raw_c, schema)
    norm = statistics(c, y)
    for key, a in norm.items():
        np.testing.assert_array_equal(a, meta["norm"][key])
    train_max = abs((c-norm["cm"])/norm["cs"]).max(0)
    episodes = []
    for scene in shared.SCENES:
        ep, bounds, signed, steps, pos, z = read_episode(source, group, schema, ck, scene)
        episodes.append(ep)
        goal = ep["goal"]
        other = "orange" if goal == "green" else "green"
        info = dict(schema=schema, scene=scene, choice=ep["choice"], goal=goal)
        start = prefix(z["q"].astype(float), z["item"], z[goal][0], z[other][0], z["target"])
        np.testing.assert_allclose(start["goal_projection_mm"], ep["prefix_goal_projection_mm"])
        raw = physical_condition(z["q"], False)
        requests = [r for r in refs if r["scene"] == scene]
        require([r["t"] for r in requests] == list(range(0, ep["steps"], EXEC)), "request order")
        first_outside = None
        for i, ref in enumerate(requests):
            t = i*EXEC
            name = f"{group}_{scene}_vision_{t:03d}.npz"
            receipt = meta["receipts"][name]
            require(name == ref["file"] and ref["job_id"] == group and ref["schema"] == schema and
                    ref["edits"] == 0 and ref["calls"] == 20 and receipt["weights"] == ck and
                    receipt["sha256"] == ref["sha256"] == sha(inputs / name), "invalid input receipt")
            with np.load(inputs / name) as packet:
                x = verify_packet(packet, job, scene, t, z["q"], raw[t:t+1], z["predicted"][i], norm)
                np.testing.assert_allclose(float(packet["compute_ms"]), ref["compute_ms"])
                np.testing.assert_allclose(z["worker_ms"][i], ref["worker_ms"])
            np.testing.assert_array_equal(x, np.array([ref[f"x_{j}"] for j in range(len(x))], "f"))
            cond = excursion(x, train_max, schema)
            if first_outside is None and cond["outside_channels"]:
                first_outside = t
            bound = bounds[i-1] if t else {}
            row = dict(info, t=t, training_origins=int((ids[:, 1] == t).sum()), **cond,
                       projected_mm=pos[t]["projected_mm"], other_pose=pos[t]["other_pose"],
                       item_ee_drift_mm=pos[t]["item_ee_drift_mm"], goal_mm=pos[t]["goal_mm"],
                       other_mm=pos[t]["other_mm"], left_mm=pos[t]["left_mm"], right_mm=pos[t]["right_mm"],
                       rewrite_axis=bound.get("rewrite_axis"), jump_axis=bound.get("jump_axis"),
                       **{k: steps[t][k] for k in ("rewrite_mrad", "jump_mrad", "tracking_mae_mrad", "alarm")},
                       compute_ms=ref["compute_ms"], rtt_ms=ref["worker_ms"])
            if t:
                axis = "J"+str(bound["rewrite_axis"])
                action, = [a for a in signed if a["axis"] == axis and a["t"] == t]
            else:
                action = {}
            row.update({k+"_mrad": action.get(k) for k in ("old", "new", "prev", "sent", "pre", "post")})
            tables["conditions"].append(row)
        tables["direction"].append(dict(info, **start, **pad_visits(pos, goal), first_outside_t=first_outside,
            first_other_state=ep["other_pose_first"], first_alarm_t=ep["first_alarm_t"],
            first_nonbilateral=ep["first_nonbilateral"], success=ep["success"], steps=ep["steps"],
            compute_p50_ms=np.median([r["compute_ms"] for r in requests])))
    check_independent(path, episodes)
    return dict(verified=sha(path.parent / "manifest.json"), inputs=sha(inputs / "inputs.json"),
                checkpoint=ck, count=len(refs), calls=sum(r["calls"] for r in refs))


def audit(root, batch, out, schemas):
    train = {k: v[:N_TRAIN] for k, v in cache_rows(root).items() if k in ("ids", "cond", "target")}
    tables = dict(demonstrations=list(train_prefixes(root, train["ids"])), direction=[], conditions=[],
                  online_validation=[])
    sources = {schema: inspect(batch, schema, train, tables) for schema in schemas}
    tables["rough_boundaries"] = [r for r in tables["conditions"] if r["choice"] == "rough" and r["t"] <= 64]
    out.mkdir(parents=True, exist_ok=False)
    for name, rows in tables.items():
        table(out / (name+".csv"), rows)
    write(out / "manifest.json", dict(sources=sources, script=sha(__file__), cache=CACHE_SHA,
          files={p.name: sha(p) for p in sorted(out.glob("*.csv"))}))
    print(sources)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("root", "batch", "out"):
        p.add_argument("--"+field, type=Path, required=True)
    p.add_argument("--schema", choices=("S2", "S3"))
    args = p.parse_args()
    audit(args.root, args.batch, args.out, [args.schema] if args.schema else ["S2", "S3"])
