"""CPU-only reconstruction of the fixed 30 historical records and the 3x3 original validation windows."""
from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
import subprocess

import numpy as np
import torch

from campaign_shared import FINGER, HISTORY, job_spec
from fm_boundary_audit import physical_condition, save_json, table
from fm_vision_probe import host, integrate, read, THRESHOLD
from openvitac_fm import condition
from openvitac_policy import sim_state
from tacmind_rollout import checksum, require
from train_openvitac_native import native_windows
from train_tacmind import noise, readout
from uni_eval_metrics import edit_counts, initial_comparison, LAGS, summarize_episode, training_reference
from uni_eval_protocol import CLEAN51
from uni_eval_verify import check_integrator
from uni_eval_worker import (check_checkpoint, check_model, conditions, original, reference_norm, Route,
                             validation_packet)
from univtac_data import aligned, episode, protocol, MODES, REV, SEEDS, TASK
from verify_fm_campaign import inspect_request, read_npz

GROUPS = {"control02": MODES, "fm_native01": ("vision",), "fm_single01": ("vision",)}
TOP = Path(__file__).resolve().parents[1]


def cached_validation(u):
    root = u / "unidev01"
    cache = root / "cache" / TASK
    record = read(cache / "complete.json")
    spec = protocol(u)
    require(record["spec"] == spec, "split mismatch")
    val = spec["files"][spec["val"][0]]
    q, rgb, pad = episode(u, val)
    c, y = native_windows(*aligned(q))
    f = cache / (spec["val"][0]+".npz")
    require(record["files"][f.name] == checksum(f), "changed validation features")
    bank = read_npz(f)
    np.testing.assert_array_equal(bank["cond"], c)
    np.testing.assert_array_equal(bank["target"], y)
    training = reference_norm(cache, record, "S1")
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=TOP, text=True).strip()
    for mode in HISTORY:
        job = job_spec("validation", "a_"+mode, revision)
        folder = root / "policy" / TASK / (mode+"_s0")
        check_checkpoint(folder, job)
        model, norm = original(root, folder, job, torch.device("cpu"))
        check_model(model, norm, job)
        for k, v in training.items():
            np.testing.assert_array_equal(host(norm[k]), v)
        ref = read_npz(folder / "val.npz")
        for t in (0, 8, 16):
            i, = np.flatnonzero((ref["ids"] == [val["seed"], t]).all(1))
            packet = validation_packet(q, rgb, pad, mode, t)
            np.testing.assert_array_equal(y[t], ref["target"][i])
            np.testing.assert_array_equal(c[t], condition(np.stack([sim_state(qi) for qi in packet["state"]])))
            x0, x, _ = conditions(torch.tensor(c[t:t+1]), norm, "S1", native=True)
            require(torch.equal(x0, x), "preflight altered the input")
            vis = torch.tensor(bank["video"][t:t+1])
            tact = torch.tensor(bank["touch"][t:t+1]).float()
            eps = noise(0, TASK, val["seed"], t)[None]
            with torch.inference_mode():
                flow = readout(model, tact, vis)
                plain = integrate(flow, x, eps, norm)
                with Route(model, x) as route:
                    a = integrate(flow, x, eps, norm, track=True)
                obs = route.record()
            check_integrator(dict(**a, eps=eps.numpy()))
            np.testing.assert_array_equal(plain["physical"], a["physical"])
            np.testing.assert_allclose(a["output"][0], ref["native"][0, i], atol=.005, rtol=.01)
            err = abs(a["output"][0] - ref["native"][0, i])
            yield dict(policy=mode, schema="S0", validation_scene=val["seed"], t=t,
                       calls=len(obs["casr_l2"]), query_l2=obs["query_delta_l2"].mean(),
                       direct_l2=obs["direct_l2"].mean(), gate=obs["tac_gate"].item(),
                       query_sum_max=obs["query_sum_error"].max(), hook_max_abs=abs(
                           plain["physical"]-a["physical"]).max(), arm_mrad=float(err[:, :7].max())*1000,
                       finger_um=float(err[:, 7].max())*40000, checkpoint=HISTORY[mode])


def historical_group(u, group, ref):
    sim = u / "output" / group
    d = u.parent / "fm_boundary_20261225"
    plan = read(sim / "plan.json")
    done = read(sim / "complete.json")
    keys = {f"{s}_{m}" for m in GROUPS[group] for s in SEEDS}
    require(plan["weights"] == ref["weights"] and plan["config"] == CLEAN51 and plan["upstream"] == REV
            and plan["task"] == TASK and plan["train_seed"] == 0 and plan["offset"] == 1
            and (plan["clock"], plan["decimation"], plan["step_lim"], plan["prefix"], plan["horizon"])
            == (60, 2, 300, 8, 16) and plan["seeds"] == list(SEEDS)
            and done["plan"] == checksum(sim / "plan.json") and set(done["results"]) == keys
            and [f"{s}_{m}" for s, m in plan["cases"]] == list(done["results"])
            and done["episodes"] == len(keys) and int((sim / "exit_code").read_text()) == 0, "historical contract")
    seal = sim.with_suffix(".sha256")
    subprocess.run(["sha256sum", "--quiet", "-c", str(seal.resolve())], cwd=sim, check=True)
    schema = "S1" if group == "fm_single01" else "S0"
    variant = "physical_zero" if schema == "S1" else "native"
    proof = None
    reused = {}
    if group == "control02":
        reused = read(sim / "reused.json")
        bridge = u / "logs/control02-bridge"
        require(len(reused) == 6 and int((bridge / "exit_code").read_text()) == 0
                and f'WORKER_COMPLETE {done["calls_this_run"]}' in (bridge / "log").read_text().splitlines(),
                "missing control02 inference receipt")
    else:
        proof = read(d / group / "inputs.json")
        require(proof["variant"] == plan["variant"] == variant and proof["threshold"] == THRESHOLD
                and proof["source"] == "lossless" and proof["archive"] == plan["archive"]
                and checksum(d / group / "inputs.json") == done["inputs"]
                and int((d / (group + ".exit")).read_text()) == 0
                and len(proof["receipts"]) == done["calls_this_run"], "Vision receipt mismatch")
    out = defaultdict(list)
    for m in GROUPS[group]:
        for s in SEEDS:
            chunk, z, info, _ = summarize_episode(sim, plan, done, s, m, group, ref, schema)
            r = chunk["episodes"][0]
            key = f"{s}_{m}"
            if key in reused:
                require(reused[key]["result"] == info["result_sha256"], "wrong reuse receipt")
            if proof:
                packets = inspect_request(sim/key, s, z, d/group, proof, ref, variant)
                for t in (0, 8, 16):
                    if t < r["steps"]:
                        check_integrator(read_npz(d/group/f"{s}_{t}.npz"))
                for other in (["control02", "fm_native01"] if schema == "S1" else ["control02"]):
                    chunk["comparison"].append(initial_comparison(u, z, r, other))
            else:
                raw = physical_condition(z["q"], False)
                x = (raw-np.array(ref["cm"], "f"))/np.array(ref["cs"], "f")
                packets = [dict(scene=s, t=t, edits=0, **{f"x_native_{j}": v for j, v in enumerate(x[t])})
                           for t in range(0, r["steps"], 8)]
            for j, p in enumerate(packets):
                p.update(worker_ms=z["worker_ms"][j], evidence="lossless" if proof else "state_projection")
                for col, lag in zip(FINGER, LAGS):
                    p[f"edit_lag{lag}"] = int(schema == "S1" and abs(p[f"x_native_{col}"]) > THRESHOLD)
                require(p["edits"] == sum(p[f"edit_lag{lag}"] for lag in LAGS), "wrong edit count")
            r.update(**edit_counts(packets), source_batch=reused.get(key, {}).get("source", group),
                     score_reproduced=True, checkpoint_sha256=ref["weights"][m], result_sha256=info["result_sha256"])
            chunk["requests"] = packets
            for name, values in chunk.items():
                out[name].extend(dict(group=group, policy=m, schema=schema, **{
                    k: v for k, v in v.items() if k not in ("group", "policy", "schema")}) for v in values)
    require(sum(r["requests"] for r in out["episodes"] if r["source_batch"] == group) == done["calls_this_run"]
            and sum(r["success"] for r in out["episodes"]) == done["successes"], "group total mismatch")
    return out


def run(original, out):
    u = original.resolve()
    ref = training_reference(u)
    out.mkdir(parents=True, exist_ok=False)
    table(out / "validation_cpu.csv", list(cached_validation(u)))
    sources = {}
    combined = defaultdict(list)
    for group in GROUPS:
        data = historical_group(u, group, ref)
        print(group, len(data["episodes"]), len(data["requests"]), sum(r["success"] for r in data["episodes"]), flush=True)
        for k, v in data.items():
            combined[k].extend(v)
        sources[group] = checksum(u / "output" / group / "complete.json")
    for k, v in combined.items():
        table(out / (k+".csv"), v)
    save_json(out / "manifest.json", dict(original=str(u), sources=sources,
              script=checksum(__file__), files={p.name: checksum(p) for p in sorted(out.glob("*.csv"))}))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--original", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    run(**vars(p.parse_args()))
