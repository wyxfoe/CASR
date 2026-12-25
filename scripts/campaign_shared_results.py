"""Independent acceptance of UniVTAC tasks and timing from immutable original trajectories.

Run on the local review host only. One row per configuration and scene, with the
two original Vision cohorts explicitly separated. Only the new jobs enter the ledger.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime
import json
from pathlib import Path
import subprocess

import numpy as np
import torch

from campaign_shared import FINGER, HISTORY, JOBS, SCENES, config, digest, indices, read_job, standardize
from campaign_shared_plan import missing, read, sha, validate_plan, write
from openvitac_fm import condition
from openvitac_policy import sim_state
from report_univtac import local_pose, predicate, validate
from train_tacmind import noise
from univtac_data import TASK
from verify_fm_campaign import qualify
from campaign_launch import check

VISION = "5382814f248568ff069d16586eb78ca80edec5e0bbb2c8c999d1a89474961d0d"
UPSTREAM = "d541e5568227ca3b66104d294f63c80acad7c52c"


def csv_file(path, rows):
    with Path(path).open("x", newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def sources(root, u, historical_only=False):
    """Source, schema, mode, sim output directory, lossless model records, policy folder."""
    for mode in ("vision", *HISTORY):
        folder = u/"unidev01/policy"/TASK/(mode+"_s0")
        yield "control02", "S0", mode, u/"output/control02", None, folder
    for group, schema in (("fm_native01","S0"), ("fm_single01","S1")):
        yield group, schema, "vision", u/"output"/group, u.parent/"fm_boundary_20261225"/group, (
            u/"unidev01/policy"/TASK/"vision_s0")
    if not historical_only:
        for job, (mode, schema) in JOBS.items():
            folder = root.joinpath(*job.split("_"))
            model = folder/"train" if schema != "S1" else u/"unidev01/policy"/TASK/(mode+"_s0")
            yield job, schema, mode, folder/"sim", folder/"inputs", model


def first(a):
    hits = np.flatnonzero(a)
    return int(hits[0]) if len(hits) else None


def at(x, t):
    return float(x[t]) if len(x)>t else None


def movement(z):
    """Seven arm joints, zero-based command indices. Compare before taking norms."""
    u, q, p = (z[k][..., :7].astype(float) for k in ("target", "q", "predicted"))
    n = len(u)
    check(n >= 16 and p.shape == ((n+7)//8,16,7), "insufficient boundary data")
    t = np.arange(8,n,8)
    rewrite = np.zeros((n,7))
    rewrite[t] = (p[1:,0]-p[:-1,8])*1000
    jump = np.zeros_like(rewrite)
    jump[1:] = np.diff(u,axis=0)*1000
    post = np.abs(q[1:]-u)*1000
    err = post.mean(1)
    rw, issued = (abs(x).max(1) for x in (rewrite, jump))
    nonboundary = np.arange(n)%8 != 0
    simple = dict(second_rewrite_mrad=rw[8], second_cmd_jump_mrad=issued[8],
                  second_block_mae_mrad=err[8:16].mean(), all_mae_mrad=err.mean(),
                  later_rewrite_gt50=int(sum(rw[9:]>50)), boundary_jump_max_mrad=max(issued[t]),
                  within_jump_max_mrad=max(issued[nonboundary]), peak_post_step_mae_mrad=max(err))
    # Independent screening against the preregistration, followed by legacy code comparison.
    second = bool(rw[8]<=20 and issued[8]<=25 and err[8:16].mean()<=1)
    warn = (rw>50) | (issued>50) | (err>5)
    flags = qualify(simple)
    check(flags["strict_second"] == second and
          flags["strict_all"] == (second and err.mean()<=1.1 and not warn.any()), "inconsistent gates")
    alarm, recovered = first(warn), None
    if alarm is not None:
        for k in range(alarm+1,n-7):
            if np.max(issued[k:k+8])<=50 and np.max(err[k:k+8])<=5:
                recovered=k
                break
    peak = int(t[np.argmax(rw[t])])
    return dict(**simple, **flags, first_alarm=alarm, first_recovery=recovered,
                first_rewrite_gt50=first(rw>50), first_jump_gt50=first(issued>50),
                first_post_gt5=first(err>5), first_mae_mrad=err[:8].mean(),
                worst_axis=int(post.mean(0).argmax()+1), worst_axis_mae_mrad=float(post.mean(0).max()),
                peak_rewrite=rw[peak], peak_rewrite_t=peak,
                peak_rewrite_axis=int(abs(rewrite[peak]).argmax()+1),
                peak_jump=max(issued), peak_jump_t=int(issued.argmax()),
                **{f"rewrite_{k}":at(rw,k) for k in (16,24,48)})


def path_metrics(z, goal):
    other = "orange" if goal=="green" else "green"
    g, o, obj = (z[k].astype(float) for k in (goal, other, "item"))
    along = g[0,:2] - o[0,:2]
    along /= np.linalg.norm(along)
    delta = (obj[:,:2]-obj[0,:2]) @ along * 1000.
    d, c = local_pose(obj,g[0])
    short = np.linalg.norm(d,axis=1).argmin()
    return dict(first_other=first(predicate(*local_pose(obj,o[0]))),
                min_goal_mm=float(np.linalg.norm(d[short])*1000), nearest_step=int(short),
                height_error_nearest_mm=float(d[short,2]*1000),
                **{f"axis_{k}_mm":at(delta,k) for k in (8,16,24,48)})


def check_packets(inputs, run, row, z, schema, mode, norm):
    """Rebuild the observation-side features from measured history, without editing a request."""
    fields = ["edited_requests","first_edit","lag1","lag4","lag8","peak_arm_z","peak_finger_diff_z",
              "max_arm_target_diff","max_finger_target_diff_um","mean_compute_ms","bilateral_fraction"]
    if inputs is None:
        return dict.fromkeys(fields)
    seed = row["scene"]
    sim = Path(row["raw_result"]).parent
    controller = np.load(sim/"controller.npz")
    sent = z["target"][:, [0,1,2,3,4,5,6,7,7]]
    for k in ("receiver","sim_buffer","adopted"):
        np.testing.assert_array_equal(controller[k][1:], sent)
    press = controller["press_mm"]
    receipt = read(inputs/"inputs.json")
    selected = np.array(indices(schema))
    raw_state = np.stack([sim_state(r[:8]) for r in z["q"]])
    edits, zs, latency = [], [], []
    for ix,t in enumerate(range(0, row["steps"],8)):
        name = (f"{seed}_{t}.npz" if run.startswith("fm_")
                else f"{run}_{seed}_{mode}_{t:03d}.npz")
        check(sha(inputs/name)==receipt["receipts"][name]["sha256"], "wrong input receipt")
        with np.load(inputs/name,allow_pickle=False) as x:
            c = condition(raw_state[max(0,t-8):t+1])[None]
            np.testing.assert_array_equal(c, x["condition"])
            before = (torch.from_numpy(c[:,selected])-norm["cm"])/norm["cs"]
            used = standardize(torch.from_numpy(c), norm, schema)
            # CPU and GPU division may differ by the last float32 bit.
            np.testing.assert_allclose(x["x_native"],before.numpy(),atol=1.e-6,rtol=2.e-7)
            np.testing.assert_allclose(x["x"],used.numpy(),atol=1.e-6,rtol=2.e-7)
            np.testing.assert_array_equal(x["eps"],noise(0,TASK,seed,t).numpy()[None])
            np.testing.assert_array_equal(x["physical"],z["predicted"][ix])
            changed = x["x"][0] != x["x_native"][0]
            expected = np.zeros_like(changed)
            if schema=="S1":
                expected[list(FINGER)] = abs(x["x_native"][0,list(FINGER)])>3.5
            np.testing.assert_array_equal(changed,expected)
            if t==0:
                check(not changed.any(),"first request was edited")
            edits.append(changed)
            zs.append(abs(x["x_native"][0]))
            if "compute_ms" in x:
                latency.append(float(x["compute_ms"]))
    edits, zs = np.stack(edits), np.stack(zs)
    is_finger_lag = np.isin(selected,FINGER)
    count = [int(edits[:,i].sum()) for i in FINGER] if schema=="S1" else [0]*3
    onset = first(edits.any(1))
    return dict(edited_requests=int(edits.any(1).sum()), first_edit=8*onset if onset is not None else None,
                lag1=count[0],lag4=count[1],lag8=count[2],peak_arm_z=zs[:,selected%8!=7].max(),
                peak_finger_diff_z=zs[:,is_finger_lag].max() if is_finger_lag.any() else None,
                max_arm_target_diff=0.,max_finger_target_diff_um=0.,
                mean_compute_ms=np.mean(latency) if latency else None,
                bilateral_fraction=float((press.min(1)>0).mean()))


def validate_transfer(root, job, kind):
    """Audit process, deployment and all downloaded bytes separately from policy scores."""
    folder = root.joinpath(*job.split("_"))
    item = read(folder/(kind+"_transfer.json"))
    work = item["job"]
    slot = Path(item["slot"])
    check(read(slot/"deployment.json")==work and read(slot/"returned.json")["ok"] and
          read(slot/"received.json")==item["receipts"], "incomplete transport")
    check(sha(slot/"job.json")==work["spec_sha256"] and read(slot/"job.json")["source_sha"]==work["revision"]
          and work["run"]==root.name and work["job"]==("train_" if kind=="train" else "")+job,
          "wrong revision in deployment")
    archive = root/"orchestrator"/"archives"/work["revision"]/"source.tar"
    check(sha(archive)==work["archive"],"mismatched source bundle")
    check(set(work["sides"])=={m["side"] for m in item["receipts"]},"missing endpoint")
    costs = []
    for proc in item["receipts"]:
        side = proc["side"]
        manifest = slot/(side+".sha256")
        check(sha(manifest)==proc["manifest"] and proc["exit_code"]==0 and
              proc["rev"]==work["revision"] and work["sides"][side]==proc["uuid"], "wrong GPU or status")
        hashes = {}
        for line in manifest.read_text().splitlines():
            h,p = line.split("  ./",1)
            check(p not in hashes and sha(slot/side/p)==h,"invalid transferred file "+line)
            hashes[p] = h
        secs = (datetime.fromisoformat(proc["end"].replace("Z","+00:00"))
                - datetime.fromisoformat(proc["start"])).total_seconds()
        check(secs>0, "invalid wall time")
        costs.append(dict(job_id=work["job"],role=side,attempt=work["attempt"],
                          source_sha=proc["rev"],archive=work["archive"],receipt=proc["manifest"],
                          start=proc["start"],end=proc["end"],process_seconds=round(secs,2),
                          gpu=proc["uuid"],host=proc["host"],pid=proc["pid"],exit_code=proc["exit_code"]))
    return costs


def read_group(run, schema, mode, sim, inputs, folder):
    plan, done = read(sim/"plan.json"),read(sim/"complete.json")
    ck = sha(folder/"policy.pt")
    spec = read(folder/"manifest.json")
    check(ck==read(folder/"completed.json")["sha256"]["policy.pt"]==plan["weights"][mode] and
          spec["config"]["mode"]==mode and spec["config"]["condition_dim"]==len(indices(schema)),
          "wrong policy")
    if schema in ("S0","S1"):
        check(ck==dict(HISTORY,vision=VISION)[mode],"changed original")
    check(plan["upstream"]==UPSTREAM and plan["clock"]==60 and plan["decimation"]==2 and
          plan["step_lim"]==300 and plan["horizon"]==16 and plan["prefix"]==8,"changed simulator")
    if run in JOBS:
        job = read_job(sim.parent/"job.json")
        check(job["job_id"]==run and job["checkpoint_sha256"]==ck and plan["job"]==job==done["job"]
              and plan["archive"]==read(sim.parent/"eval_transfer.json")["job"]["archive"] and
              plan["cases"]==[[s,mode] for s in SCENES] and done["episodes"]==5,"different job contract")
        check(done["inputs"]==sha(inputs/"inputs.json") and done["plan"]==sha(sim/"plan.json") and
              read(inputs/"inputs.json")["job"]==job,"inconsistent model and simulator receipts")
    norm = torch.load(folder/"policy.pt",map_location="cpu",weights_only=True)["norm"]
    rows = []
    for seed in SCENES:
        row, _ = validate(sim,plan,done,mode,seed)
        with np.load(sim/f"{seed}_{mode}"/"trajectory.npz") as file:
            z = dict(file)
        extra = check_packets(inputs,run,row,z,schema,mode,norm)
        times = z["worker_ms"]
        rows.append(dict(run=run,mode=mode,schema=schema,scene=seed,choice=row["choice"],goal=row["goal"],
                        success=int(row["success"]),steps=row["steps"],stage=row["stage"],requests=len(times),
                        job_ms_p50=np.median(times),job_ms_p95=np.percentile(times,95),
                        latency_first3_ms=np.median(times[:3]),
                        **movement(z),**path_metrics(z,row["goal"]),**extra,
                        start_q=z["q"][0].tolist(),start_item=z["item"][0].tolist(),
                        start_orange=z["orange"][0].tolist(),start_green=z["green"][0].tolist(),
                        params=spec["params"],checkpoint=ck,receipt=row["result_sha256"]))
    return rows


def summary(rows):
    check([x["scene"] for x in rows]==list(SCENES),"missing or duplicated scenes")
    item = rows[0]
    out = {k:item[k] for k in ("run","mode","schema","params")}
    for k in ("steps","requests","success","strict_second","strict_all","any_alarm","edited_requests",
              "lag1","lag4","lag8"):
        out[k] = sum(x[k] for x in rows) if item[k] is not None else None
    for k in ("second_rewrite_mrad","second_cmd_jump_mrad","second_block_mae_mrad","all_mae_mrad",
              "job_ms_p50","job_ms_p95","latency_first3_ms","peak_rewrite","peak_jump","worst_axis_mae_mrad"):
        out["median_"+k] = float(np.median([x[k] for x in rows]))
        out["worst_"+k] = float(max(x[k] for x in rows))
    out["passed_both"] = sum(x["success"]*x["strict_all"] for x in rows)
    out["per_scene"] = " ".join(f'{x["scene"]}={x["success"]}/{x["strict_all"]}' for x in rows)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--original",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--partial",action="store_true")
    a=p.parse_args()
    plan = validate_plan(a.root)
    costs, detail, summary_rows, sealed = [], [], [], []
    for key in ("b_s2","b_s3"):
        costs.extend(validate_transfer(a.root,key,"train"))
    for args in sources(a.root,a.original):
        run, schema, mode, sim, inputs, model = args
        if run in JOBS:
            if a.partial and not (sim.parent/"eval_transfer.json").exists():
                continue
            costs.extend(validate_transfer(a.root,run,"eval"))
        rows = read_group(*args)
        all_row = summary(rows)
        print(run,mode,"official",all_row["success"],"second",all_row["strict_second"],
              "all",all_row["strict_all"],"both",all_row["passed_both"],flush=True)
        detail.extend(rows)
        summary_rows.append(all_row)
        if run in JOBS:
            for r in rows:
                sealed.append(dict(**read_job(sim.parent/"job.json"),scene=r["scene"],
                                   output_dir=str(sim/f'{r["scene"]}_{mode}'),success=bool(r["success"]),
                                   receipt=r["receipt"],trajectory=sha(sim/f'{r["scene"]}_{mode}'/"trajectory.npz")))
    pending = missing(plan,sealed)
    check(a.partial or (not pending and len(detail)==55 and len(costs)==12),"incomplete campaign")
    # Reset differences are descriptive, not evidence of causal matching.
    for r in detail:
        reference = next(x for x in detail if (x["run"],x["mode"],x["scene"])==("control02",r["mode"],r["scene"]))
        check(r["choice"]==reference["choice"] and r["goal"]==reference["goal"],"changed scene class")
        diff = np.array(r["start_q"])-reference["start_q"]
        r["reset_arm_max_mrad"]=float(abs(diff[:7]).max()*1e3)
        r["reset_fingers_max_um"]=float(abs(diff[7:]).max()*1e6)
        for k in ["item","orange","green"]:
            d = np.array(r["start_"+k])-reference["start_"+k]
            r["reset_"+k+"_mm"]=float(np.linalg.norm(d[:3])*1000)
    check(len({r["receipt"] for r in detail})==len(detail),"duplicate receipt")
    a.out.mkdir(exist_ok=False,parents=True)
    csv_file(a.out/"episodes.csv",detail)
    csv_file(a.out/"methods.csv",summary_rows)
    csv_file(a.out/"jobs.csv",costs)
    write(a.out/"audit.json",dict(valid=len(sealed),successes=sum(x["success"] for x in sealed),
         pending=pending,receipts=sealed,plan=sha(a.root/"orchestrator/plan.json"),script=sha(__file__),
         implementation=subprocess.check_output(["git","rev-parse","HEAD"],cwd=Path(__file__).resolve().parents[1],
                                                 text=True).strip()))


if __name__=="__main__":
    main()
