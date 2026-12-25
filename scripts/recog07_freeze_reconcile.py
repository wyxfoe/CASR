"""Controller-side checks against immutable payloads, independent of the reporting code.

Read-only. Loading a checkpoint or recomputing a noise digest does not construct
a policy. Missing official verdicts stay null, including incomplete terminal logs.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from recog07_freeze_common import PROJECT, TASK, OFFSETS, require, frames, history
from recog07_freeze_dispatch import (check_entry, expected, key, read, result_dir, sha,
                                     ticket_key, verify_fixed, valid_hash)


def digest(x):
    from hashlib import sha256
    return sha256(np.ascontiguousarray(x).view("u1")).hexdigest()


def verify_fit(run, folder, row, manifest):
    import torch

    def load(name):
        return torch.load(folder/name, map_location="cpu", weights_only=True)

    p, w = load("checkpoint.pt"), load("policy.pt")
    pre = read(run/"control/joined.json")
    cfg = manifest["config"]
    require(p["plan"] == w["plan"] == manifest and
            (cfg["window"], cfg["mode"], cfg["seed"]) == (row["window"], row["mode"], 0)
            and cfg["task"] == TASK and cfg["offsets"] == list(OFFSETS[row["window"]])
            and cfg["condition_dim"] == 9 and cfg["action_offset"] == 0 and cfg["batch"] == 128
            and cfg["execution"] == 4 and cfg["horizon"] == 16 and cfg["action_dim"] == 8
            and cfg["midpoint"] == 10 and cfg["validation"] == "native only" and cfg["site"] == "block1",
            "wrong terminal plan")
    require(p["step"] == w["step"] == cfg["steps"] == row["steps"] == row["optimizer_steps"] == 8000,
            "step count")
    require(manifest["params"] == 23137801 and manifest["train"] == 20933 and manifest["val"] == 2318
            and manifest["init_sha256"] == row["init_sha256"] == pre["paths"][0]["init_sha256"]
            and manifest["grant_id"] == row["grant_id"] and manifest["git"] == row["git"],
            "initialization or data mismatch")
    ref = read(run/"train/features/complete.json")
    require(row["stats_sha256"] == sha(folder/"stats.npz") == ref["stats_sha256"]
            and row["cache_sha256"] == ref["windows"][row["window"]]
            and manifest["features_sha256"] == sha(run/"train/features/complete.json")
            and set(w["normalization"]) == set(ref["stats"])
            and all(digest(t.numpy()) == ref["stats"][k] and torch.equal(t, p["normalization"][k])
                    for k, t in w["normalization"].items()), "normalization differs")
    require(w["state_dict"].keys() == p["state_dict"].keys() and
            all(torch.equal(value, p["state_dict"][name]) and torch.isfinite(value).all()
                for name, value in w["state_dict"].items()), "policy differs from final checkpoint")
    records = [json.loads(x) for x in (folder/"progress.jsonl").read_text().splitlines()]
    before = 0
    ix = p["indices"].numpy()
    require(ix.shape == (8000, 128) and ix.min() >= 0 and ix.max() < 20933, "sample range")
    for r in records:
        require(r["first_step"] == before+1 and r["step"] >= r["first_step"] and
                np.isfinite(r["loss"]) and r["streams"]["order_sha256"] == digest(ix[:r["step"]]),
                "progress gap or repeated window interval")
        before = r["step"]
    states = p["optimizer"]["state"]
    require(before == p["scheduler"]["step"] == 8000 and len(states) == row["active"] > 0
            and all(s["step"].item() == 8000 for s in states.values())
            and len(p["rng"]["independent"]) == 3 and p["rng"]["cuda"] is not None,
            "invalid optimizer or resume record")
    streams = p["streams"]
    require(records[-1]["streams"] == streams
            and set(streams) == {"order_sha256", "noise_sha256", "tau_sha256"}
            and all(row[k] == h and valid_hash(h) for k, h in streams.items()), "stream disagreement")
    with np.load(folder/"val.npz", allow_pickle=False) as z:
        require(set(z.files) == {"target", "ids", "native"} and z["native"].shape == (4, 2318, 16, 8)
                and np.isfinite(z["native"]).all() and digest(z["ids"]) == ref["val_ids"]
                and set(read(folder/"eval_val.json")) == set(read(folder/"metrics_dim.json")) == {"native"},
                "unexpected validation")
        target_hash = digest(z["target"])
    return dict(steps=before, counts=len(states), init=manifest["init_sha256"], val_target=target_hash,
                stats=row["stats_sha256"], stream=streams, total_samples=ix.size)


def verify_episode(run, folder, row):
    if not row.get("official_valid"):
        require(row.get("success") is None, "imputed official result")
        return dict(valid=False, success=None)
    raw = read(folder/"results.json")
    ep, = raw["episodes"]
    s, n, w = row["scene_seed"], ep["steps"], row["window"]
    require(raw["score_complete"] is True and raw["score_type"] == "nominal"
            and raw["seeds"] == [s] and raw["control_hz"] == 20 and raw["replan_every_steps"] == 4
            and ep["seed"] == s and not ep["perturbation"]["enabled"] and ep["status"] == "completed"
            and raw["max_steps"] == 552 and row["steps"] == n and 1 <= n <= 552
            and type(ep["success"]) is bool and ep["success"] is ep["goal_status"]["success"]
            and ep["success"] is row["success"] and int(ep["success"]) == raw["successes"],
            "invalid native verdict")
    detail = dict(valid=True, success=ep["success"], steps=n, reason=ep["reason"],
                  archive_complete=row["archive_complete"])
    if not row["archive_complete"]:
        return detail
    from train_tacmind import noise

    start = read(folder/"reset_entered.json")
    require(start["grant_id"] == row["grant_id"], "missing reset evidence")
    logs = read(folder/"requests.json")
    images = read(folder/"frames.json")
    goals = read(folder/"goals.json")
    require(len(images) == n+1 and len(goals) == n and len(logs) == (n+3)//4, "clock drift")
    shapes = {"agentview": (448,448,3), "wristview": (448,448,3),
              "gsmini_left": (240,320,3), "gsmini_right": (240,320,3)}
    for k, shape in shapes.items():
        f = folder/"raw"/(k+".rgb")
        require(f.stat().st_size == (n+1)*np.prod(shape), "truncated RGB")
        data = np.memmap(f, shape=(n+1,*shape), mode="r", dtype="u1")
        for i in (0, n//2, n):
            require(images[i]["t"] == i and digest(data[i]) == images[i]["sha256"][k],
                    "undecodable frame or bad index")
        del data
    with np.load(folder/"trajectory.npz", allow_pickle=False) as z:
        all_pred = z["predicted_chunks"]
        require(all_pred.shape == (len(logs), 16, 8) and np.isfinite(all_pred).all()
                and np.array_equal(all_pred[:, :4].reshape(-1,8)[:n], z["raw_targets"])
                and z["joints"].shape == (n+1, 9) and z["objects"].shape == (n+1, 3, 13)
                and z["gel_force_w"].shape == (n+1, 5, 2, 3, 3)
                and z["case_force_w"].shape == (n+1, 5, 2, 3, 3)
                and z["success"].tolist() == [g["success"] for g in goals]
                and bool(z["success"][-1]) == ep["success"], "unmatched trajectory")
        for i, request in enumerate(logs):
            t = 4*i
            require(request["t"] == t and request["executed"] == min(n-t,4)
                    and request["prediction_sha256"] == digest(all_pred[i])
                    and request["policy_sha256"] == row["policy_sha256"]
                    and request["rgb_indices"] == list(frames(t,w))
                    and request["touch_indices"] == list(history(t))
                    and request["noise_sha256"] == digest(noise(0,TASK,s,t).numpy()), "request mismatch")
        arm = z["arm_processed"].astype(float)
        q = z["joints"].astype(float)
        limits = read(run/"control/metrics.json")["continuity"]
        jumps = np.diff(np.vstack((q[0,:7],arm)),axis=0)*1000
        detail.update(arm_mae_mrad=float(1000*np.abs(arm-q[1:,:7]).mean()),
                      continuity=bool((np.abs(jumps) <= limits["axis_limit_mrad"]).all() and
                                      np.linalg.norm(jumps,axis=1).max() <= limits["l2_limit_mrad"]),
                      frames_per_stream=n+1, requests=len(logs),
                      initial_joints=q[0].tolist(), initial_objects=z["objects"][0].tolist(),
                      initial_destination=z["destination"][0].tolist())
    return detail

def audit(run, slot):
    """Rebind a local mirror to the grant, consumption record and original hashes."""
    k = ticket_key(slot)
    c = run/"control"
    claim_file = c/"claims"/(k+".json")
    g = read(claim_file)
    start = read(c/"starts"/(k+".json"))
    require(ticket_key(g) == k and sha(claim_file) == start["grant_sha256"]
            and g["fixed"] == verify_fixed(c) and g["preflight_sha256"] == sha(c/"preflight.json"),
            "changed evidence or budget")
    w, m, s = slot["window"], slot["mode"], slot["scene_seed"]
    directory = result_dir(run, w, m, s)
    receipts = [x for x in (directory/"completed.json", directory/"failed.json") if x.is_file()]
    require(len(receipts) == 1, "missing or conflicting receipt")
    p, = receipts
    row = check_entry(p, g, start)
    detail = dict(key=k, consumed=True, receipt=sha(p), grant_id=g["grant_id"], git=g["git"],
                  policy_sha256=row["policy_sha256"], failure=row.get("error"))
    if s is None:
        if p.name == "completed.json":
            detail.update(verify_fit(run, directory, row, read(directory/"manifest.json")))
    else:
        trained = read(result_dir(run,w,m)/"completed.json")
        require(trained["policy_sha256"] == row["policy_sha256"] ==
                read(c/"deployment"/(key(w,m)+".json"))["policy_sha256"], "wrong scene policy")
        detail.update(verify_episode(run, directory, row))
    return detail


def full(run):
    records, counts, gaps = {}, {}, []
    root = run/"control"
    for group in (False, True):
        for slot in expected(group):
            k = ticket_key(slot)
            if not (root/"receipts"/(k+".json")).is_file():
                gaps.append(dict(key=k, claimed=(root/"claims"/(k+".json")).exists(),
                                 consumed=(root/"starts"/(k+".json")).exists()))
                continue
            row = audit(run,slot)
            require(row["receipt"] == read(root/"receipts"/(k+".json"))["receipt_sha256"],
                    "changed receipt after acceptance")
            records[k] = row
    require(len({r["grant_id"] for r in records.values()}) == len(records), "duplicate grant id")
    fit = [r for r in records.values() if "stream" in r]
    for field in ("stream", "init", "stats", "val_target"):
        require(len({json.dumps(x[field],sort_keys=True) for x in fit}) <= 1, "mismatch "+field)
    for slot in expected(False):
        model = ticket_key(slot)
        cases = [r for k,r in records.items() if k.startswith(model+"-") and r["valid"]]
        count = len(cases)
        hits = sum(int(x["success"]) for x in cases)
        complete = [x for x in cases if x["archive_complete"]]
        counts[model] = dict(success=hits, valid=count, planned=5, pct=hits*20 if count==5 else None,
                             continuous=sum(x["continuity"] for x in complete), traces=len(complete),
                             median_mae_mrad=float(np.median([x["arm_mae_mrad"] for x in complete]))
                             if complete else None)
    return dict(models=len(fit), steps=sum(x["steps"] for x in fit), counts=counts,
                valid=sum(r.get("valid",False) for r in records.values()),
                accepted=len(records), gaps=gaps, records=records)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--window")
    p.add_argument("--mode")
    p.add_argument("--scene", type=int)
    a = p.parse_args()
    require(a.run.name == PROJECT, "wrong campaign")
    if a.window or a.mode or a.scene is not None:
        key(a.window,a.mode,a.scene)
        result = audit(a.run,dict(window=a.window,mode=a.mode,train_seed=0,scene_seed=a.scene))
    else:
        result = full(a.run)
    print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
