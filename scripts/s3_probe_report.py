"""CPU-only reconstruction of the sealed S3 first plans. Never builds or calls a policy."""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import torch

from campaign_shared import digest
from campaign_shared_plan import read, sha, write
from s3_campaign_contract import (CACHE, MODES, OLD_RUN, SCENES, read_job, require, train_spec,
                                  verify_receipt, vision_job)
from s3_probe_history import historical_tables
from s3_probe_inputs import INPUT_SHA, RUN_ID, original_inputs
from s3_probe_records import (PRIOR, STAGES, check_info, feature_evidence, key_path, keys, name,
                              stage_summary, verify_key)
from s3_probe_stats import action_row, initial_steps, summarize
from uni_state_compare import table
from univtac_data import TASK

SOURCE = "ad138fb28c6d6324abeab7033d8de4337576a9fe"
PROTOCOL = "ced16595bf9b145123ce0bc52fefc00526fd0bd01ce9910c84bc03bc997357e9"


def check_plan(run):
    require(sha(run / "protocol.json") == PROTOCOL, "wrong frozen protocol")
    protocol, plan = read(run / "protocol.json"), read(run / "plan.json")
    require(protocol["train_git"] == SOURCE and protocol["run_id"] == plan["run_id"] == RUN_ID
            and protocol["reference_job"] == vision_job() and protocol["reference_inputs"] == INPUT_SHA
            and protocol["plan_digest"] == digest(plan)
            and plan["probes"] == {s: list(map(list, keys(s))) for s in STAGES}, "changed prediction plan")
    return protocol


def check_training_identity(run, info, proof):
    """The GPU entry loads via load_s3. Here compare the saved gate and statistics to the weight file."""
    job = info["job"]
    if job["mode"] == "vision":
        require(info["train_receipt_sha256"] == proof["completed"] and info["tac_gate"] == [1.0],
                "unrecognized Vision receipt")
        return
    official = read_job(run / "orchestrator/jobs" / job["job_id"] / "01/job.json")
    require(job == official, "probe job differs from evaluation job")
    folder = run / "train" / job["mode"] / "01/train"
    verified = verify_receipt(folder, job)
    done = read(folder / "completed.json")
    train = train_spec(RUN_ID, job["job_id"], SOURCE)
    require(job["source_sha"] == job["train_sha"] == SOURCE and done["job"] == train
            and verified["sha256"] == done["sha256"] and verified["completed_sha256"] == sha(folder / "completed.json")
            and info["train_receipt_sha256"] == sha(folder / "train_verified.json"), "changed training receipt")
    ck = torch.load(folder / "policy.pt", weights_only=True, map_location="cpu")
    require(ck["spec"]["job"] == train and ck["step"] == 8000 and ck["spec"]["config"]["mode"] == job["mode"]
            and ck["state"]["net.cond_embed.weight"].shape == (512, 8), "unexpected checkpoint metadata")
    np.testing.assert_array_equal(ck["state"]["casr.tac_gate"].numpy(), info["tac_gate"])
    for k, ref in proof["norm"].items():
        np.testing.assert_array_equal(ck["norm"][k].numpy(), ref)


def route_row(record, result):
    row = {k: record[k] for k in ("mode", "scene", "draw", "result_sha256")}
    row.update(calls=len(result["casr_l2"]), tac_gate=float(result["tac_gate"].item()))
    for field in ("query_delta_l2", "direct_l2", "query_sum_error", "casr_l2"):
        row[field + "_min"] = float(result[field].min())
        row[field + "_max"] = float(result[field].max())
    return row


def route_summary(rows):
    for mode in MODES:
        group = [r for r in rows if r["mode"] == mode]
        if not group:
            continue
        item = dict(mode=mode, blocks=len(group), calls=sum(r["calls"] for r in group),
                    tac_gate=group[0]["tac_gate"])
        require(all(r["tac_gate"] == item["tac_gate"] for r in group), "gate changed")
        for k in group[0]:
            if k.endswith(("_min", "_max")):
                item[k] = (min if k.endswith("_min") else max)(r[k] for r in group)
        yield item


def inventory(records, stages):
    expected = {name(k) for s in stages for k in keys(s)}
    allowed = {name(k) for s in STAGES for k in keys(s)}
    present = {p.name for p in (records / "blocks").glob("*")}
    require(not present - allowed, f"unexpected records {present - allowed}")
    missing = {}
    for k in sorted(expected):
        absent = [f for f in ("claim.json", "receipt.json", "result.npz")
                  if not (records / "blocks" / k / f).is_file()]
        if absent:
            missing[k] = absent
    return missing


def verify_predictions(run, records, stages, data):
    proof, packets, obs = data
    path = run.parent / "univtac_20261223/unidev01/cache" / TASK / "complete.json"
    require(sha(path) == CACHE, "wrong encoder contract")
    features = feature_evidence(SOURCE, obs, read(path))
    require(read(records / "features.json") == features, "invalid encoder comparison")
    rows, steps, routes, replay = [], [], [], []
    counts, seals, eps, checkpoints = {}, {}, {}, {}
    for stage in stages:
        info = read(records / f"{stage}.start.json")
        check_info(info, stage, SOURCE, features)
        check_training_identity(run, info, proof)
        mode = info["job"]["mode"]
        weight = info["job"]["checkpoint_sha256"]
        require(checkpoints.setdefault(mode, weight) == weight, "weights changed within mode")
        receipts = {}
        for key in keys(stage):
            m, scene, draw = key
            result, rec = verify_key(records, key, info, data)
            receipts[name(key)] = rec
            if m == "vision":
                eps[scene, draw] = result["eps"]
            else:
                np.testing.assert_array_equal(eps[scene, draw], result["eps"])
            q0 = packets[scene]["state"][-1]
            row = action_row(rec, q0, result)
            row["result_file"] = (key_path(records, key) / "result.npz").relative_to(records).as_posix()
            rows.append(row)
            routes.append(route_row(rec, result))
            if draw == 0:
                steps.extend(initial_steps(row, q0, result))
                if m == "vision":
                    replay.append(dict(scene=scene, **rec["replay"], packet_sha256=rec["packet_sha256"],
                                       result_sha256=rec["result_sha256"]))
        complete = records / f"{stage}.complete.json"
        require(read(complete) == stage_summary(records, stage, info, receipts), "stage seal " + stage)
        counts[stage], seals[stage] = len(receipts), sha(complete)
    require(len(set(checkpoints.values())) == len(checkpoints), "duplicate mode weight")
    checks = dict(counts=counts, verified_keys=len(rows), paired_noise_keys=len(eps),
                  verified_velocity_calls=sum(r["calls"] for r in routes), stage_sha256=seals,
                  features_sha256=sha(records / "features.json"), weights_sha256=checkpoints,
                  replay_max=read(records / "vision0.complete.json")["replay_max"])
    rows.sort(key=lambda r: (MODES.index(r["mode"]), r["scene"], r["draw"]))
    tables = dict(vision_replay=replay, route_checks=routes, route_summary=list(route_summary(routes)),
                  initial_steps=steps)
    if stages == tuple(STAGES):
        tables.update(summarize(rows))
        require(len(tables["initial_actions"]) == 15 and len(steps) == 240
                and len(tables["noise_summary"]) == 15 and len(tables["noise_pairs"]) == 160
                and len(rows) == 480 and checks["verified_velocity_calls"] == 9600, "incomplete results")
    else:
        tables["stage_draws"] = rows
    return tables, checks


def report(repo, out, stage="all", records=None):
    run = repo / "runs" / RUN_ID
    history, original = run.parent / OLD_RUN / "b/s3", run.parent / "univtac_20261223"
    records = records or run / "probe/records"
    require(not out.exists(), "report destination already exists")
    protocol = check_plan(run)
    stages = tuple(STAGES) if stage == "all" else (*PRIOR[stage], stage)
    missing = inventory(records, stages)
    if missing:
        out.mkdir(parents=True, exist_ok=False)
        write(out / "incomplete.json", dict(run_id=RUN_ID, stages=stages, missing=missing,
              expected=sum(len(keys(s)) for s in stages), planned_total=protocol["budget"]["offline"]))
        raise ValueError(f"{len(missing)} incomplete keys. See {out / 'incomplete.json'}")
    tables, historical = historical_tables(history, original)
    data = original_inputs(history / "inputs")
    probe, checks = verify_predictions(run, records, stages, data)
    tables.update(probe)
    for s in SCENES:
        old, = [r for r in tables["historical_vision"] if r["scene"] == s]
        for k in (8, 16):
            new, = [r for r in tables["initial_steps"]
                    if r["mode"] == "vision" and r["scene"] == s and r["k"] == k]
            for field in ("dj1_mrad", "dj7_mrad", "df1_um"):
                require(old[f"plan_{field}_{k}"] == new[field], "historical initial plan mismatch")
    out.mkdir(parents=True, exist_ok=False)
    for key, values in tables.items():
        table(out / f"{key}.csv", values)
    checks.update(run_id=RUN_ID, stage=stage, protocol_sha256=PROTOCOL, source_sha=SOURCE,
                  inputs_sha256=INPUT_SHA, historical_vision=historical, missing=missing,
                  plan_digest=protocol["plan_digest"], cache_sha256=CACHE,
                  jobs_sha256={m: sha(run / "orchestrator/jobs" / ("s3_" + m) / "01/job.json")
                               for m in stages if m in ("parallel", "query")},
                  direction=protocol["direction"], quantile_method="linear",
                  rows={k: len(v) for k, v in tables.items()}, generated_predictions=0,
                  files={p.name: sha(p) for p in sorted(out.glob("*.csv"))})
    write(out / "checks.json", checks)
    print("PROBE_REPORT", checks["counts"], checks["rows"], checks["replay_max"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=os.environ.get("CASR_EVIDENCE_REPO"),
                        required="CASR_EVIDENCE_REPO" not in os.environ)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--stage", choices=["all", *STAGES], default="all",
                        help="check just that stage and its prerequisites or all 480")
    parser.add_argument("--records", type=Path, help="optional alternate copy of the returned probe directory")
    report(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
