"""CPU receipt replay. Validate and summarize one sealed single-device visual64 campaign."""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime
from itertools import combinations
import json
from pathlib import Path
import shutil

import numpy as np

from bench_visual64_telemetry import check_redaction, monitor
from bench_visual64_common import (BASE, CHECKPOINT, CONFIGS, KEYS, MATRIX, PACK_FILES, TICKS, atomic,
                                    dump, offsets, read, require, rows, schedule, seal, sha, table, verify)

CHECK = {"perf_env.json", "shape_checks.json"}
MEASURE = CHECK | {"latency_raw.csv", "latency_stages.csv", "memory.json"}
METRICS = ("encoder_ms", "spatial_ms", "temporal_ms", "projection_ms", "visual_ms", "tactile_ms",
           "fm_ms", "gpu_plan_ms")
IDS = ("run_id", "config", "round", "attempt", "position", "sequence", "repeat", "index",
       "episode", "t", "noise_sha256")
SCOPES = {"worker": ("worker_ms",), "stages": METRICS}
BUDGET = 200
PACK_SHA = "3b8e4196aaa099f25188b9c83714fffc1018d13a72905b647ef60f7bbc1cbca4"


def distribution(x):
    if not len(x):
        return dict(n=0, p50=None, p95=None, p99=None, maximum=None, mean=None)
    a = np.asarray(x, dtype=np.float64)
    require(np.isfinite(a).all(), "non-finite observations")
    q50,q95,q99 = np.percentile(a, [50,95,99], method="linear")
    return dict(n=len(x), p50=float(q50), p95=float(q95), p99=float(q99), maximum=float(a.max()),
                mean=float(a.mean()))


def describe_times(raw, stages):
    out = {}
    for data, fields in ((raw, SCOPES["worker"]), (stages, METRICS)):
        for m in fields:
            stats = distribution([float(r[m]) for r in data])
            label = m.removesuffix("_ms")
            out.update({f"{label}_{k}_ms":v for k,v in stats.items() if k != "n"})
    late = sum(float(r["worker_ms"]) > BUDGET for r in raw)
    out.update(worker_n=len(raw), stage_n=len(stages), over_200_n=late if raw else None,
               over_200_fraction=late/len(raw) if raw else None,
               slack_to_p95_ms=BUDGET-out["worker_p95_ms"] if raw else None)
    return out


def pair_differences(raw, stages):
    """Join on underlying input, repeat and round (not order position). No cross-round subtraction."""
    details, summaries = [], []
    for scope,data in (("worker",raw), ("stages",stages)):
        keyed = defaultdict(dict)
        for r in data:
            key = tuple(r[k] for k in ("round","repeat","index","episode","t","noise_sha256"))
            require(key not in keyed[r["config"]], "duplicate pair key")
            keyed[r["config"]][key] = r
        for a,b in combinations(CONFIGS, 2):
            shared = sorted(keyed[a].keys() & keyed[b].keys(), key=lambda k:tuple(map(int,k[:3])))
            for metric in SCOPES[scope]:
                values = []
                for k in shared:
                    delta = float(keyed[b][k][metric])-float(keyed[a][k][metric])
                    values.append(delta)
                    if metric == "worker_ms":
                        details.append(dict(base=a, candidate=b, round=k[0], repeat=k[1], index=k[2],
                                            episode=k[3], t=k[4], delta_ms=delta))
                summaries.append(dict(base=a, candidate=b, metric=metric, **distribution(values)))
    return details, summaries


def check_inputs(pack):
    require(sha(pack/"complete.json") == PACK_SHA, "wrong pack")
    manifest = verify(pack, PACK_FILES)
    require(manifest["sha256"]["configs.json"] == MATRIX and manifest["sha256"]["benchmark_keys.csv"] == KEYS
            and manifest["policy_sha256"] == CHECKPOINT, "pack agreement")
    keys = rows(pack/"benchmark_keys.csv")
    data = rows(pack/"input_manifest.csv")
    require(len(data) == 83 and len(keys) == 20 and len({r["episode"] for r in keys}) == 5, "inputs")
    index = {}
    for r in data:
        i, t, cfg = int(r["index"]), int(r["t"]), r["config"]
        name = r["split"],cfg,i
        require(name not in index, "duplicated manifest row")
        index[name] = r
        if r["split"] == "train":
            require((r["episode"], t) == (keys[i]["episode"], int(keys[i]["t"]))
                    and 31 <= t < int(keys[i]["frames"])-15 and t % 4 == 0, "training grid")
        else:
            require(r["split"] == "val" and cfg == "R4" and r["episode"] == "recog/07/1201007"
                    and t == TICKS[i], "validation grid")
        ix = [max(0,t+x) for x in offsets(cfg)]
        require(json.loads(r["rgb_frames"]) == ix and json.loads(r["touch_frames"]) ==
                [max(0,x) for x in range(t-31,t+1)] and json.loads(r["state_frames"]) ==
                [max(0,x) for x in range(t-8,t+1)], "sample index")
        require(int(r["rgb_bytes"]) == len(ix)*2*256*256*3 and
                int(r["packet_bytes"]) == int(r["rgb_bytes"])+32*2*28*16+9*9*4, "input size")
    for i in range(20):
        for name in ("noise_sha256","state_sha256","condition_sha256","touch_sha256","target_sha256"):
            require(len({index["train",cfg,i][name] for cfg in CONFIGS}) == 1, "unpaired "+name)
    return manifest, index


def check_shapes(record, expected, validation):
    cfg = expected["config"]
    n = CONFIGS[cfg][0]
    require(record["config"] == cfg and record["episode"] == expected["episode"]
            and record["t"] == int(expected["t"]) and record["frames"] == json.loads(expected["rgb_frames"])
            and record["encoder_shape"] == [1,2,n//2,16,16,1024] and record["action_shape"] == [16,8]
            and record["split_exact"] and record["repeated_exact"] and record["finite"], "shape agreement")
    for name in ("state_sha256","touch_sha256","rgb_sha256","condition_sha256"):
        require(record[name] == expected[name], "unexpected prefix "+name)
    tensors = record["tensors"]
    for key, size in dict(spatial=[1,n*16,1024],video=[1,64,1024],memory=[1,64,512],
                          tactile=[1,16,512],normalized=[1,36],noise=[1,16,8]).items():
        half = key in ("video","spatial")
        require(tensors[key]["shape"] == size and tensors[key]["bytes"] == np.prod(size)*(2 if half else 4)
                and tensors[key]["dtype"] == ("torch.float16" if half else "torch.float32"), key+" metadata")
    require(tensors["noise"]["sha256"] == expected["noise_sha256"] and record["sdpa_native_selector"],
            "noise or SDPA evidence missing")
    if n == 4:
        require(tensors["video"]["sha256"] == tensors["spatial"]["sha256"], "four-frame identity broken")
    require(record["calls"] == dict(encoder=1,tactile_cnn=1,tactile_ae=1,project=1,
                                    velocity=20,casr=20,block1=20,block2=20,block3=20,block4=20)
            and record["site"] == "block1 -> Query -> block2", "wrong call trace")
    if validation:
        require(record["native_exact"] and record["native_prefix_exact"] and record["native_features_exact"]
                and record["archive_passed"] and 0 <= record["max_arm_mrad"] <= 5
                and 0 <= record["max_gripper"] <= .05, "validation tolerance")


def receipt(folder, kind, run_id):
    header = verify(folder, CHECK if kind == "check" else MEASURE)
    entry = read(folder/"perf_env.json")
    job = entry["job"]
    require(job == {k:v for k,v in header.items() if k != "sha256"} and job["stage"] == kind and
            job["phase"] == "complete" and job["pack_sha256"] == PACK_SHA and job["run_id"] == run_id,
            "receipt/job mismatch")
    data = read(folder/"shape_checks.json")
    require(data["passed"] and len(data["rows"]) == (3 if kind == "check" else 1), "missing shape checks")
    return job, entry["environment"], data["rows"]


def check_sequences(data, job, scope, inputs):
    count = 40 if scope == "worker" else 20
    require(len(data) == job[scope] == count, f"incomplete {scope} batch")
    for i,row in enumerate(data):
        req = inputs["train",job["config"],i % 20]
        expected = dict(run_id=job["run_id"], config=job["config"], round=job["round"],
                        position=job["position"], attempt=job["attempt"], sequence=i, repeat=i//20+1,
                        index=i%20, episode=req["episode"], t=req["t"], noise_sha256=req["noise_sha256"])
        require(set(row) == set(IDS) | set(SCOPES[scope]) and all(row[k] == str(v) for k,v in expected.items()),
                f"sequence mismatch {scope} {i}")
        values = {m:float(row[m]) for m in SCOPES[scope]}
        require(all(np.isfinite(v) and (v > 0 or (m == "temporal_ms" and v == 0)) for m,v in values.items()),
                "invalid duration")
        if scope == "stages":
            require(values["gpu_plan_ms"] >= max(values.values()) and
                    values["visual_ms"] >= max(values[k] for k in METRICS[:4]), "event bounds")


def memory_row(path, job):
    memory = read(path)
    require(memory["units"] == "bytes" and len(memory["warm_ms"]) >= 10
            and all(0 < x < np.inf for x in [memory["cold_ms"], *memory["warm_ms"]]), "warmup")
    data = {k:job[k] for k in ("config","round","position","attempt","start","worker_start","worker_end",
                                "stages_start","stages_end","end","model_load_ms")}
    data.update(cold_ms=memory["cold_ms"], warm_n=len(memory["warm_ms"]),
                warm_p50_ms=float(np.median(memory["warm_ms"])), warm_ms=json.dumps(memory["warm_ms"]))
    for scope in SCOPES:
        x = memory[scope]
        for counter in ("allocated","reserved"):
            require(0 < x["resident"][counter] <= x["peak"][counter] and x["increase"][counter] ==
                    x["peak"][counter]-x["resident"][counter], "invalid allocator statistics")
            for label in ("resident","peak","increase"):
                data[f"{scope}_{label}_{counter}_bytes"] = x[label][counter]
        for label in ("resident","peak"):
            require(x[label]["reserved"] >= x[label]["allocated"], "allocator bounds")
    return data


def by_config(raw, stages, ledger, inputs, device):
    summary, per_round = [], []
    for cfg in CONFIGS:
        r = [x for x in raw if x["config"] == cfg]
        s = [x for x in stages if x["config"] == cfg]
        mem = [x for x in ledger if x["config"] == cfg]
        packet = inputs["train",cfg,0]
        row = dict(config=cfg, device=device, rounds=len(mem), episodes=len(set(x["episode"] for x in r)),
                   unique_keys=len(set((x["episode"], x["t"]) for x in r)), **describe_times(r,s))
        for field in ("rgb_bytes","touch_bytes","state_bytes","packet_bytes","native_wire_bytes"):
            row[field] = packet[field]
        row.update(feature_bytes=64*1024*2, temporal_identity=CONFIGS[cfg][0] == 4)
        for scope in SCOPES:
            for counter in ("allocated", "reserved"):
                for name in ("resident", "peak", "increase"):
                    k = f"{scope}_{name}_{counter}_bytes"
                    row[k+"_max"] = max((v[k] for v in mem), default=None)
        for m in mem:
            rr = [x for x in r if int(x["round"]) == m["round"]]
            ss = [x for x in s if int(x["round"]) == m["round"]]
            per_round.append(dict(config=cfg, round=m["round"], position=m["position"],
                                  attempt=m["attempt"], **describe_times(rr,ss)))
        for p in ("worker_p50_ms","worker_p95_ms"):
            nums = [v[p] for v in per_round if v["config"] == cfg]
            row[p+"_round_min"] = min(nums,default=None)
            row[p+"_round_max"] = max(nums,default=None)
        summary.append(row)
    return summary, per_round


def ordered_jobs(jobs):
    """First attempts must be serial and in the preregistered order. Never collapse duplicate attempts."""
    seen, order = set(), []
    prior = None
    for j in sorted(jobs, key=lambda j:datetime.fromisoformat(j["start"])):
        key = j["config"], j["round"], j["attempt"]
        require(key not in seen and j["attempt"] >= 1, "duplicate or invalid job key")
        seen.add(key)
        stamps = [datetime.fromisoformat(j[k]) for k in
                  ("start","worker_start","worker_end","stages_start","stages_end","end")]
        require(stamps == sorted(stamps) and (prior is None or stamps[0] >= prior), "overlapping processes")
        prior = stamps[-1]
        rank = schedule(j["round"], j["config"])
        require(j["position"] == rank, "wrong round position")
        if j["attempt"] == 1:
            order.append((j["round"],rank))
    require(order == sorted(order), "wrong launch order")
    return [(c,r) for r in range(1,5) for c in CONFIGS if (c,r,1) not in seen]


def collect(raw, run_id, inputs, provenance):
    check = raw/"check"
    first, env, native = receipt(check,"check",run_id)
    require(first["round"] == 0 and first["config"] == "R4" and env["policy"] == CHECKPOINT and
            env["pack_sha256"] == PACK_SHA and env["worker_sources"] == provenance["sources"]
            and env["normalized"] == provenance["normalization"] and env["jepa"] == provenance["jepa"]
            and env["ae"] == provenance["ae"] and "H200" in env["device"] and env["sdpa"] == "sdpa",
            "unmatched device/model/pack")
    for i,shape in enumerate(native):
        check_shapes(shape, inputs["val","R4",i], True)
    preflight_sha = sha(check/"complete.json")
    worker, stages, ledger, jobs, shapes, failures = [], [], [], [], [], []
    receipts = {"check":preflight_sha}
    for cfg in CONFIGS:
        for folder in sorted((raw/cfg).glob("r*/a*")):
            source = folder.relative_to(raw).as_posix()
            if (folder/"failure.json").exists():
                failure = read(folder/"failure.json")
                kind = "OOM" if failure["oom"] else failure["type"]
                receipts[source] = sha(folder/"failure.json")
                failures.append(dict(job=source, kind=kind, phase=failure["job"]["phase"],
                                     worker=len(failure["partial_raw"]), stages=len(failure["partial_stages"])))
                continue
            if not (folder/"complete.json").exists():
                failures.append(dict(job=source, kind="incomplete"))
                continue
            job, settings, checks = receipt(folder,"measure",run_id)
            require(cfg == job["config"] and source == f"{cfg}/r{job['round']}/a{job['attempt']}",
                    "misplaced receipt")
            require(job["attempt"] == 1, "unexpected retry needs an explicit contamination decision")
            require(settings == env and job["preflight_sha256"] == preflight_sha and
                    datetime.fromisoformat(job["start"]) >= datetime.fromisoformat(first["end"]),
                    "mixed environments, missing preflight or overlapping check")
            check_shapes(checks[0], inputs["train",cfg,0], False)
            shapes.append(dict(round=job["round"],attempt=job["attempt"],**checks[0]))
            r,s = rows(folder/"latency_raw.csv"), rows(folder/"latency_stages.csv")
            check_sequences(r,job,"worker",inputs)
            check_sequences(s,job,"stages",inputs)
            jobs.append(job)
            receipts[source] = sha(folder/"complete.json")
            worker.extend(r)
            stages.extend(s)
            ledger.append(memory_row(folder/"memory.json", job))
    missing = ordered_jobs(jobs)
    require(len({j["pid"] for j in [first,*jobs]}) == 1+len(jobs), "process identity not independent")
    # The same train observation and frozen model must be reproducible across fresh processes.
    for cfg in CONFIGS:
        matches = [x for x in shapes if x["config"] == cfg]
        if matches:
            require(all(x["tensors"] == matches[0]["tensors"] and
                        x["sdpa_native_selector"] == matches[0]["sdpa_native_selector"] for x in matches),
                    "cross-round feature or backend drift")
    env = {k:v for k,v in env.items() if k != "uuid"}
    return dict(env=env, native=native, shapes=shapes, raw=worker, stages=stages, ledger=ledger,
                failures=failures, missing=missing, receipts=receipts, jobs=jobs, check_job=first)


def distribution_plot(raw, summary, out):
    """Empirical CDF and round tail estimates, full range and planning deadline retained."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    colors = dict(R4="#174970", L4="#117A78", L16="#A05118", D32="#702A98")
    with plt.rc_context({"font.family":"sans-serif", "font.sans-serif":["DejaVu Sans"],
                         "text.usetex":False, "axes.edgecolor":"#364559", "axes.linewidth":1.,
                         "axes.labelsize":11, "xtick.labelsize":9, "ytick.labelsize":9}):
        fig,(ax,bx) = plt.subplots(1,2,figsize=(10.4,4.25), gridspec_kw={"width_ratios":[1.36,1]},
                                   constrained_layout=True)
        for j,cfg in enumerate(CONFIGS):
            values = np.sort([float(r["worker_ms"]) for r in raw if r["config"] == cfg])
            if not len(values):
                continue
            ax.step(np.r_[values[0],values], np.arange(len(values)+1)/len(values), where="post",
                    color=colors[cfg], label=f"{cfg}   n = {len(values)}", lw=1.8,
                    linestyle="--" if cfg == "L4" else "-")
            times = [r for r in summary if r["config"] == cfg]
            bx.plot([r["round"] for r in times],[r["worker_p95_ms"] for r in times], color=colors[cfg],
                    marker=("o","D","s","^")[j], markersize=5, lw=1.4, label=cfg)
        ax.set_xlabel("Complete Worker latency (ms)")
        ax.set_ylabel("Cumulative share of requests")
        ax.set_ylim(-.02,1.025)
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
        ax.set_title("A    All measured requests", loc="left", fontsize=12, fontweight="bold", pad=10)
        ax.legend(loc="center", bbox_to_anchor=(.58,.45), fontsize=9, frameon=True,
                  facecolor="white", edgecolor="#acb5c1", framealpha=1.)
        bx.set_xticks([1,2,3,4])
        bx.set_xlabel("Round")
        bx.set_ylabel("Worker P95 (ms)")
        bx.set_title("B    Variation across rounds", loc="left", fontsize=12, fontweight="bold", pad=10)
        late = sum(float(r["worker_ms"]) > BUDGET for r in raw)
        bx.text(.5, .60, f"{late} of {len(raw)} requests exceeded {BUDGET} ms",
                transform=bx.transAxes, fontsize=9, ha="center", va="center", color="#415575")
        bx.margins(y=.10)
        for axis in (ax,bx):
            axis.grid(False)
            axis.tick_params(direction="out", length=4, width=.8)
        with atomic(out) as tmp:
            fig.savefig(tmp, format="png", dpi=300, facecolor="white")
        plt.close(fig)


def summarize(pack, raw, out):
    manifest, inputs = check_inputs(pack)
    info = read(pack/"provenance.json")
    data = collect(raw, manifest["run_id"], inputs, info)
    primary, stages, ledger = data["raw"], data["stages"], data["ledger"]
    if not data["missing"] and not data["failures"]:
        reviewed, telemetry = monitor(raw, data)
    else:
        reviewed, telemetry = {"status":"incomplete campaign"}, []
    summary, individual = by_config(primary, stages, ledger, inputs, data["env"]["device"])
    deltas, pairs = pair_differences(primary, stages)
    complete = not data["missing"] and not data["failures"] and len(primary) == 640 and len(stages) == 320
    out.mkdir(exist_ok=False, parents=True)
    dump(out/"perf_env.json", data["env"])
    dump(out/"shape_checks.json", dict(validation=data["native"], train=data["shapes"]))
    shutil.copyfile(pack/"input_manifest.csv", out/"input_manifest.csv")
    table(out/"latency_raw.csv",primary,[*IDS,"worker_ms"])
    table(out/"latency_stages.csv",stages,[*IDS,*METRICS])
    table(out/"perf_summary.csv",summary)
    if telemetry:
        table(out/"telemetry.csv",telemetry)
    if ledger:
        table(out/"resource_ledger.csv",ledger)
        table(out/"round_summary.csv",individual)
        distribution_plot(primary,individual,out/"latency_distribution.png")
    table(out/"paired_summary.csv",pairs)
    table(out/"paired_deltas.csv",deltas,["base","candidate","round","repeat","index","episode","t","delta_ms"])
    status = dict(run_id=manifest["run_id"], base=BASE, source_sha256=sha(__file__),
                  deployment=data["env"]["revision"], pack_sha256=PACK_SHA, receipts=data["receipts"],
                  verified_batches=len(ledger), worker=len(primary), stages=len(stages), episodes=5, keys=20,
                  validation=3, missing=data["missing"], failures=data["failures"], complete=complete,
                  telemetry=reviewed,
                  percentile="NumPy linear, all samples, no trimming", pairing="round, repeat, index, episode, t, noise",
                  timing="CPU packet through complete CPU actions, 200 ms reference, no IPC or simulator",
                  gpu_plan="GPU inputs, normalized condition and noise resident through raw actions on device. "
                           "CUDA stream elapsed time includes host dispatch gaps. No partial synchronization.",
                  visual="RGB indexing and normalization through projection before touch in stage path",
                  temporal="FP16 spatial storage -> FP32 group mean -> FP16. T=4 identity intervals include events.")
    dump(out/"checks.json",status)
    check_redaction(raw,out)
    seal(out,[f.name for f in out.iterdir()], run_id=manifest["run_id"], complete=complete)
    return status


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("pack","raw","out"):
        parser.add_argument("--"+key, type=Path, required=True)
    result = summarize(**vars(parser.parse_args()))
    print(json.dumps(result,indent=2))
    if not result["complete"]:
        raise SystemExit(2)
