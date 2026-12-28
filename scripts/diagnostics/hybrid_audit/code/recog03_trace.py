"""Localize the largest recorded Recog03 archive discrepancy on its unchanged input.

Compare only normal CPU calls with their original checkpoint, seeds, and observations.
Re-read the same eight sensor rows for descriptive feature errors. Never run a policy
on a mixture of cached and re-encoded inputs.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

if __package__:
    from . import audit, native, records
else:
    import audit
    import native
    import records


def verified_rows(path):
    base = records.OUT / path
    records.require(base.resolve().parent == records.OUT, "input location")
    info = records.read(base / "summary.json")
    records.verify(base / "acceptance.json", info["files"]["acceptance.json"])
    values = records.read(base / "acceptance.json")["models"]
    audit.validate_matrix(["recog/03"], values)
    return {(m["arm"], m["seed"]): m for m in values}


def worst(rows):
    return max((d, arm, seed, r["draw"], i)
               for (arm, seed), m in rows.items() for r in m["samples"]
               for i, d in enumerate(r["joint_max_mrad"]))


def sensor_differences(e, raw):
    metadata = records.read(records.TM / "cache_v1/recog/03/complete.json")
    c, y = records.tm_windows(records.read(records.TM / "hdf5/recog/03/verified.json"),
                              e.task, "recog/03/20006", "val")
    v, z, _, h = records.sensor_input(e.task, e.ids[:, 1], metadata, c, y)
    records.require(raw["cache_sha256"] == h, "different validation recording")
    result = []
    for name, decoded, reference in (("video", v, e.video), ("touch", z, e.touch)):
        records.require(records.array_sha(decoded) == raw["input_hashes"][name],
                        "CPU features did not reproduce")
        for key, a, b in zip(e.ids.tolist(), decoded, reference):
            diff = a.astype("d") - b
            result.append(dict(t=key[1], modality=name, relative_l2=np.linalg.norm(diff) / np.linalg.norm(b.astype("d")),
                               max_absolute=np.abs(diff).max(), unequal=int((a != b).sum()), elements=a.size))
    return result


@torch.inference_mode()
def batch_call(model, norm, cached, idx, draw, pos):
    task, episode = "recog/03", 20006
    video, touch = [torch.from_numpy(cached[k][idx]).float() for k in ("full", "touch")]
    cond = (torch.from_numpy(cached["cond"][idx]) - norm["cm"]) / norm["cs"]
    noise = torch.stack([native.tm_noise(draw, task, episode, int(t)) for t in idx])
    _, flow = native.velocity(model, task, video, touch)
    trace = []

    def logged(x, t, global_cond):
        v = flow(x, t, global_cond=global_cond)
        trace.append((float(t[pos]), x[pos].clone(), v[pos].clone()))
        return v

    pred = native.sample(logged, cond, noise, 10)
    records.require(len(trace) == 20, "midpoint calls")
    return (pred * norm["ys"] + norm["ym"]).numpy(), trace


def trace_outlier(e, cached):
    maximum, arm, seed, draw, j = worst(cached)
    row = cached[arm, seed]
    episode, t = row["evidence"]["ids"][j]
    weights, norm, archive, info = records.checkpoint(e, arm, seed)
    model = native.strict_model(weights, info)
    records.require(episode == 20006 and t < 192, "case must be in first release batch")
    with np.load(e.details["cache"], allow_pickle=False) as a:
        common = {k: a[k] for k in ("full", "touch", "cond")}
    refs = archive[draw, j].astype("d")
    base_calls, base_pred, base_slot = None, None, None
    summary, steps, axes = [], [], []
    for idx, slot in ((e.ids[:, 1], j), (np.array([t]), 0), (np.arange(192), t)):
        raw, trace = batch_call(model, norm, common, idx, draw, slot)
        prediction = raw[slot].astype("d")
        if base_calls is None:
            records.require(records.array_sha(raw) == row["samples"][draw]["cpu_raw_sha256"],
                            "normal CPU batch hash changed")
            base_calls, base_pred, base_slot = trace, prediction, slot
        records.require(idx[slot] == t and base_slot == j, "row mismatch")
        diff = prediction - refs
        joint = np.abs(diff[:, :7]) * 1000
        horizon, axis = np.unravel_index(joint.argmax(), joint.shape)
        summary.append(dict(batch=len(idx), step=int(horizon + 1), joint=int(axis + 1),
                            max_mrad=float(joint.max()), prefix4_max_mrad=float(joint[:4].max()),
                            gripper_max=float(np.abs(diff[:, 7]).max()),
                            cpu_batch_delta_mrad=float(np.abs(prediction[:, :7] - base_pred[:, :7]).max() * 1000)))
        for i, ((time, x, v), (base_time, a, b)) in enumerate(zip(trace, base_calls)):
            records.require(time == base_time, "time mismatch")
            steps.append(dict(batch=len(idx), call=i + 1, tau=time, x_vs_8_max=native.maxerr(x, a),
                              velocity_vs_8_max=native.maxerr(v, b)))
        for i, (pred, ref) in enumerate(zip(prediction, refs)):
            for k, (p, r) in enumerate(zip(pred, ref)):
                axes.append(dict(batch=len(idx), step=i + 1, axis=f"J{k + 1}" if k < 7 else "gripper",
                                 cpu=float(p), archive=float(r), raw_difference=float(p - r)))
    native.verify_state(model, weights)
    records.require(maximum == summary[0]["max_mrad"], "reported discrepancy changed")
    return dict(arm=arm, seed=seed, episode=episode, t=t, draw=draw, batches=summary), steps, axes


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cached", default="recog03_cache_01")
    p.add_argument("--raw", default="recog03_01")
    p.add_argument("--name", required=True)
    args = p.parse_args()
    out = records.OUT / args.name
    records.require(out.resolve().parent == records.OUT and Path.cwd() == records.ROOT, "output location")
    out.mkdir(exist_ok=False)
    cached, raw = verified_rows(args.cached), verified_rows(args.raw)
    for key, m in cached.items():
        r = raw[key]
        records.require(m["asset_sha256"] == r["asset_sha256"] and m["evidence"]["ids"] == r["evidence"]["ids"]
                        and m["evidence"]["norm_hashes"] == r["evidence"]["norm_hashes"]
                        and all(m["evidence"]["input_hashes"][k] == r["evidence"]["input_hashes"][k]
                                for k in ("target", "cond"))
                        and [a["noise_sha256"] for a in m["samples"]] == [a["noise_sha256"] for a in r["samples"]],
                        "unpaired Recog03 evidence")
    e = records.tm_data("recog/03", records.BATCH / "shared/identity/20006.npz")
    records.require(e.details == cached["vision", 0]["evidence"], "cache input hash changed")
    result, steps, axes = trace_outlier(e, cached)
    print(json.dumps(result), flush=True)
    audit.table(out / "calls.csv", steps)
    audit.table(out / "axes.csv", axes)
    sensors = sensor_differences(e, raw["vision", 0]["evidence"])
    audit.table(out / "features.csv", sensors)
    records.require(not torch.cuda.is_initialized(), "unexpected device")
    audit.save(out / "trace.json", dict(**result, feature_stats=sensors,
                                      script_sha256=records.sha(Path(__file__)),
                                      files={p.name: records.sha(p) for p in out.iterdir()}))


if __name__ == "__main__":
    main()
