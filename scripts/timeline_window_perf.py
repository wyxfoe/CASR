"""Rebuild performance and lease tables directly from the 17 sealed processes, CPU only."""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from datetime import datetime
from itertools import combinations
from pathlib import Path

import numpy as np

from timeline_window_protocol import CONFIGS, KEYS, TM, WEIGHTS, config, read, require, rows, save_json, sha, table, verify

REV = "d287429d77c37c2c54c67bb9ab739163e0a6b76f"
PACK = "3b8e4196aaa099f25188b9c83714fffc1018d13a72905b647ef60f7bbc1cbca4"
STAGES = ("encoder", "spatial", "temporal", "projection", "visual", "tactile", "fm", "gpu_plan")
Q = ("p50", "p95", "p99", "maximum", "mean")
BASE = Path(__file__).resolve().parents[1]


def array_hash(x):
    return hashlib.sha256(x.tobytes(order="C")).hexdigest()


def stats(data):
    x = np.asarray(data, np.float64)
    require(x.size and np.isfinite(x).all(), "missing timing")
    return dict(zip(Q, [*np.quantile(x, [.50, .95, .99]), x.max(), x.mean()]))


def check_pack(path, run, evidence):
    matrix, meta = config(run), read(run/"protocol.json")
    verify(path/"complete.json", PACK)
    stamp = read(path/"complete.json")
    for name, h in stamp["sha256"].items():
        verify(path/name, h)
    verify(path/"benchmark_keys.csv", KEYS)
    keys, origin = rows(path/"benchmark_keys.csv"), read(path/"provenance.json")
    require(len(keys) == 20 and len({r["episode"] for r in keys}) == 5 and
            origin["camera_order"] == ["agentview", "wristview"] and
            origin["tactile_order"] == ["gsmini_left", "gsmini_right"], "unexpected pack")
    for k in ("plan_git", "config_sha256", "base", "jepa", "split_sha256", "run_id"):
        require(meta[k if k != "base" else "base_git"] == origin[k], k)
    for rel, h in origin["archive"].items():
        verify(evidence/TM/rel, h)
    verify(evidence/"runs/tactile_ae_v3.pt", origin["ae"])
    upstream = BASE if (BASE/"roboverse_learn").is_dir() else BASE.parent/"tac-loop/latent-A2A"
    for name, h in origin["sources"].items():
        root = BASE if name.startswith(("tacloop/", "scripts/")) else upstream/"roboverse_learn/il"
        verify(root/name, h)
    train = rows(path/"train_sources.csv")
    require(sorted(r["episode"] for r in train) == sorted(meta["allowed_recog"]["train"]) and
            sum(int(r["windows"]) for r in train) == origin["training_windows"] == 20933, "statistics split")
    files = {r["episode"]:r["sha256"] for r in train}
    inputs, gold = rows(path/"input_manifest.csv"), {}
    for split, expected in (("train", 80), ("val", 3)):
        with np.load(path/(split+".npz"), allow_pickle=False) as z:
            rgb, state, touch = z["rgb"], z["state"], z["touch"]
        require(rgb.dtype == touch.dtype == np.uint8 and state.dtype == np.float32, "dtype changed")
        packets = [r for r in inputs if r["split"] == split]
        require(len(packets) == expected, "packet count")
        for r in packets:
            c, i, t, ep = r["config"], int(r["index"]), int(r["t"]), r["episode"]
            off = matrix[c]["offsets"]
            if split == "train":
                require(ep == keys[i]["episode"] and r["t"] == keys[i]["t"] and
                        r["source_sha256"] == files[ep] and t >= 31 and t%4 == 0 and
                        t+15 < int(keys[i]["frames"]), "wrong timed observation")
                pixels = rgb[i, 31+np.array(off)]
            else:
                require(c == "R4" and ep == meta["allowed_recog"]["val"][0] and
                        t == (0, 31, 63)[i], "bad equivalence windows")
                pixels = rgb[i]
            native = [max(0, t+k) for k in off]
            require(json.loads(r["rgb_frames"]) == native and int(r["unique_rgb"]) == len(set(native))
                    and json.loads(r["touch_frames"]) == [max(0, k) for k in range(t-31,t+1)]
                    and json.loads(r["state_frames"]) == [max(0, k) for k in range(t-8,t+1)], "clock mismatch")
            s = state[i]
            cond = np.hstack((s[-1], s[-1]-s[-2], s[-1]-s[-5], s[-1]-s[0]))
            for name, value in dict(rgb=pixels, state=s, touch=touch[i], condition=cond).items():
                require(array_hash(value) == r[name+"_sha256"], ("pack array", name))
            require(pixels.shape == (len(off), 2, 256, 256, 3) and int(r["rgb_bytes"]) == pixels.nbytes
                    and int(r["packet_bytes"]) == pixels.nbytes+324+28672, "bytes")
            require((split, c, i) not in gold, "duplicate key")
            gold[split,c,i] = r
    for i in range(20):
        for field in ("episode","t","condition_sha256","touch_sha256","state_sha256","noise_sha256"):
            require(len({gold["train",c,i][field] for c in CONFIGS}) == 1, field)
    return gold, origin


def validate_shape(row, packet):
    n = len(row["frames"])
    require(row["frames"] == json.loads(packet["rgb_frames"]) and row["t"] == int(packet["t"]) and
            row["episode"] == packet["episode"] and row["config"] == packet["config"], "trace observation")
    require(row["encoder_shape"] == [1,2,n//2,16,16,1024] and row["action_shape"] == [16,8]
            and row["finite"] and row["split_exact"] and row["repeated_exact"], "trace failed")
    for k in ("state_sha256","condition_sha256","touch_sha256","rgb_sha256"):
        require(row[k] == packet[k], k)
    calls, tensors = row["calls"], row["tensors"]
    for k in ("encoder","tactile_cnn","tactile_ae","project"):
        require(calls[k] == 1, "encoder or projection count")
    for k in ("velocity","casr","block1","block2","block3","block4"):
        require(calls[k] == 20, "wrong iteration count")
    for name, shape in dict(video=[1,64,1024], spatial=[1,n*16,1024], memory=[1,64,512],
                            tactile=[1,16,512], noise=[1,16,8], normalized=[1,36]).items():
        size = 16 if name in ("spatial","video") else 32
        require(tensors[name]["shape"] == shape and tensors[name]["dtype"] == f"torch.float{size}"
                and tensors[name]["bytes"] == np.prod(shape)*size//8, name)
    require(tensors["noise"]["sha256"] == packet["noise_sha256"], "noise drift")
    if n == 4:
        require(tensors["video"] == tensors["spatial"], "not an identity")
    return tensors


def sealed(folder):
    stamp = read(folder/"complete.json")
    meta = read(folder/"perf_env.json")
    hashes = stamp.pop("sha256")
    names = {"perf_env.json","shape_checks.json"}
    if stamp["round"]:
        names |= {"memory.json","latency_raw.csv","latency_stages.csv"}
    require(set(hashes) == names and stamp == meta["job"] and stamp["phase"] == "complete", "bad receipt")
    for name, h in hashes.items():
        verify(folder/name, h)
    checks = read(folder/"shape_checks.json")
    require(checks["passed"], "failed check")
    return stamp, meta["environment"], checks["rows"]


def telemetry(lease, job, phase, tag):
    start, stop = job[phase+"_start"], job[phase+"_end"]
    inside = [s for s in lease["samples"] if start <= s["utc"] < stop]
    require(inside and all(s["compute"] == [job["pid"]] and not s["graphics"] for s in inside),
            "telemetry not exclusive")
    elapsed = (datetime.fromisoformat(stop)-datetime.fromisoformat(start)).total_seconds()
    data = dict(**tag, phase=phase, start_utc=start, end_utc=stop,
                elapsed_ms=elapsed*1000, samples=len(inside), foreign_processes=0)
    for k in ("temperature_c","power_mw","sm_mhz","mem_mhz","gpu_pct","used_bytes"):
        v = [s[k] for s in inside]
        data.update({k+"_min":min(v), k+"_median":float(np.median(v)), k+"_max":max(v)})
    return data


def matrix():
    return [(CONFIGS[(p+r-2)%4],r,p) for r in range(1,5) for p in range(1,5)]


def check_keys(records, size):
    require(len(records) == len(set(records)) == size*16, "missing or duplicate requests")
    require(set(records) == {(c,r,i) for c,r,_ in matrix() for i in range(size)}, "partial schedule")


def pooled(rows_by_key, c, m):
    return [v[m] for (cfg,_,_), v in rows_by_key.items() if cfg == c]


def reporting(raw, stages, ledgers, gold, device, out):
    check_keys(raw, 40)
    check_keys(stages, 20)
    summary, per_round, paired, shifts = [], [], [], []
    for c in CONFIGS:
        a = gold["train",c,0]
        item = dict(config=c, device=device, n=160, n_stages=80, episodes=5, unique_keys=20,
                    rounds=4, rgb_bytes=a["rgb_bytes"], packet_bytes=a["packet_bytes"],
                    serialized_bytes=a["native_wire_bytes"], visual_fp16_bytes=131072)
        for m in ("worker", *STAGES):
            records = raw if m == "worker" else stages
            data = stats(pooled(records,c,m))
            for q, v in data.items():
                item[f"{m}_{q}_ms"] = v
        count = sum(v > 200 for v in pooled(raw,c,"worker"))
        item.update(over_200=count, exceed_rate=count/160, margin_ms=200-item["worker_p95_ms"])
        for phase in ("worker","stages"):
            for metric in ("allocated","reserved"):
                for group in ("resident","peak","increase"):
                    name = group+"_"+metric
                    item[f"{phase}_{name}_bytes"] = max(row[name] for row in ledgers
                                                       if row["config"] == c and row["phase"] == phase)
        summary.append(item)
        for r in range(1,5):
            row = dict(config=c, round=r, position=1+(CONFIGS.index(c)+1-r)%4)
            for key in ("worker",*STAGES):
                v = [m[key] for (g,h,_),m in (raw if key=="worker" else stages).items() if (g,h)==(c,r)]
                row.update({f"{key}_{q}_ms":w for q,w in stats(v).items()})
            per_round.append(row)
    for left,right in combinations(CONFIGS,2):
        for m in ("worker", "visual", "encoder", "fm", "gpu_plan"):
            source = raw if m == "worker" else stages
            values = []
            for r in range(1,5):
                for j in range(40 if m=="worker" else 20):
                    diff = source[right,r,j][m]-source[left,r,j][m]
                    values.append(diff)
                    if m == "worker":
                        inp = gold["train",left,j%20]
                        paired.append(dict(reference=left, comparison=right, round=r, repeat=1+j//20,
                                           index=j%20, episode=inp["episode"], t=inp["t"], delta_ms=diff))
            shifts.append(dict(reference=left, comparison=right, segment=m, n=len(values),
                               **{k+"_ms":v for k,v in stats(values).items()}, minimum_ms=min(values)))
    table(out/"perf_summary.csv", summary)
    table(out/"round_summary.csv", per_round)
    table(out/"paired_summary.csv", shifts)
    table(out/"paired_worker.csv", paired)
    return summary


def audit(run, evidence, out):
    pack, remote = run/"perf/pack", run/"perf/remote"
    parent = remote/"receipts/lease01"
    fin = read(parent/"finished.json")
    require(fin["state"] == "done" and not fin["failed"] and
            fin["revision"] == REV and fin["run_id"] == run.name and
            (remote/"logs/lease01.exit").read_text().strip() == "0", "controller failed")
    gold, orig = check_pack(pack, run, evidence)
    board = fin["device"]
    traces, resources, loads, monitors, recorded = {}, [], [], [], []
    raw, stages = {}, {}
    last = fin["start"]["mono_ns"]
    schedule = [("R4",0,0), *matrix()]
    require([f"{c}_r{r}_a1" for c,r,_ in schedule] == fin["verified"], "launch order")
    env = read(remote/"check/perf_env.json")["environment"]
    require(env["uuid"] == board["gpu"] and env["device"] == board["name"] and
            env["policy"] == WEIGHTS and env["pack_sha256"] == PACK and env["revision"] == REV and
            env["normalized"] == orig["normalization"] and env["worker_sources"] == orig["sources"] and
            env["jepa"] == orig["jepa"] and env["ae"] == orig["ae"] and
            env["sensor_sha256"] == orig["archive"]["cache_v1/recog/07/sensor.npz"], "environment")
    for rel, h in env["source_sha256"].items():
        buf = subprocess.check_output(["git","show",REV+":scripts/"+rel], cwd=BASE)
        require(hashlib.sha256(buf).hexdigest() == h, "wrong deployed file "+rel)
    single = set()
    for c, r, pos in schedule:
        key = f"{c}_r{r}_a1"
        base = remote/c/f"r{r}"/"a1" if r else remote/"check"
        lease = read(parent/(key+".json"))
        require(lease["key"] == key and lease["exit_code"] == 0 and not lease["errors"] and
                not lease["foreign"] and lease["status"] == "verified" and
                last <= lease["start"]["mono_ns"] < lease["end"]["mono_ns"], "unverified, concurrent or out of order")
        last = lease["end"]["mono_ns"]
        verify(base/"complete.json",lease["receipt"])
        job, cur, probes = sealed(base)
        pid = job["pid"]
        tag = dict(config=c, round=r, position=pos, attempt=1)
        require(lease["pid"] == pid and cur == env and job["run_id"] == run.name and
                pid not in single and job["command"] == lease["command"][1:] and
                all(job.get(k,0) == v for k,v in tag.items()), "overlap, source or workload drift")
        single.add(pid)
        pre = lease["pre"][-1]
        require(not pre["compute"] and not pre["graphics"] and pre["gpu_pct"] == 0, "occupied before launch")
        require(all(not s["graphics"] and set(s["compute"]) <= {pid} for s in lease["samples"]),
                "foreign process during slot")
        for s in lease["samples"]:
            monitors.append(dict(**tag, **{k:v for k,v in s.items() if k not in ("graphics","compute")},
                                 own_compute=int(bool(s["compute"])), other_compute=0))
        recorded.append(dict(**tag, process=f"batch_{len(recorded):02d}", start=job["start"], end=job["end"],
                             code=lease["exit_code"], idle_before=1, foreign=0,
                             load_ms=job["model_load_ms"], sha256=lease["receipt"]))
        if not r:
            require(len(probes) == 3, "missing native checks")
            for i, trace in enumerate(probes):
                validate_shape(trace, gold["val", "R4", i])
                require(trace["native_exact"] and trace["native_features_exact"] and trace["native_prefix_exact"]
                        and trace["archive_passed"] and trace["max_arm_mrad"] <= 5 and
                        trace["max_gripper"] <= .05, "native R4 validation")
            traces["validation"] = probes
            continue
        require(job["preflight_sha256"] == recorded[0]["sha256"] and len(probes) == 1, "missing preflight")
        validate_shape(probes[0], gold["train", c, 0])
        require(traces.setdefault(c, probes[0]) == probes[0], "inter-round feature mismatch")
        mem = read(base/"memory.json")
        require(len(mem["warm_ms"]) >= 10, "insufficient warmup")
        loads.append(dict(**tag, model_load_ms=job["model_load_ms"], cold_ms=mem["cold_ms"],
                          warm_ms=json.dumps(mem["warm_ms"])))
        require(job["worker_end"] <= job["stages_start"], "stages during full planning")
        for phase, fn, count, cols, target in (
                ("worker","raw",40,("worker",),raw), ("stages","stages",20,STAGES,stages)):
            row = telemetry(lease, job, phase, tag)
            for kind in ("allocated", "reserved"):
                v = mem[phase]
                require(v["peak"][kind] == v["resident"][kind]+v["increase"][kind]
                        and v["increase"][kind] >= 0, "peak memory")
                for name, counts in v.items():
                    row[name+"_"+kind] = counts[kind]
            records = rows(base/("latency_"+fn+".csv"))
            require(len(records) == count == job[phase], "incomplete phase")
            for j, obs in enumerate(records):
                ref = gold["train",c,j%20]
                expected = dict(**tag, run_id=run.name, sequence=j, index=j%20, repeat=1+j//20,
                                **{n:ref[n] for n in ("episode","t","noise_sha256")})
                require(all(obs[k] == str(v) for k,v in expected.items()) and (c,r,j) not in target,
                        "request changed or duplicated")
                ms = {k:float(obs[k+"_ms"]) for k in cols}
                require(all(np.isfinite(v) and v >= 0 for v in ms.values()), "nonfinite or negative")
                if phase == "stages":
                    require(ms["gpu_plan"] >= max(ms[k] for k in STAGES)
                            and ms["visual"] >= ms["encoder"], "GPU event order")
                target[c,r,j] = ms
            resources.append(row)
    require(len(single) == 17 and last <= fin["end"]["mono_ns"], "job set")
    for k in ("noise","normalized","tactile"):
        require(len({traces[c]["tensors"][k]["sha256"] for c in CONFIGS}) == 1, k)
    out.mkdir(parents=True, exist_ok=False)
    summary = reporting(raw, stages, resources, gold, env["device"], out)
    for source, name in ((raw,"latency_raw"),(stages,"latency_stages")):
        table(out/(name+".csv"), (
            dict(run_id=run.name,config=c,round=r,position=pos,attempt=1,sequence=i,repeat=i//20+1,index=i%20,
                 **{k:gold["train",c,i%20][k] for k in ("episode","t","noise_sha256")},
                 **{k+"_ms":v for k,v in source[c,r,i].items()}) for c,r,pos in matrix()
            for i in range(40 if source is raw else 20)))
    table(out/"input_manifest.csv", rows(pack/"input_manifest.csv"))
    table(out/"processes.csv", recorded)
    table(out/"resource_ledger.csv", resources)
    table(out/"telemetry.csv", monitors)
    table(out/"warmup.csv", loads)
    save_json(out/"shape_checks.json", dict(checks=traces, exact_all_rounds=True,
              md="First frozen train request per shape checked before timing, full equivalent traces each round"))
    save_json(out/"perf_env.json", dict(**{k:v for k,v in env.items() if k != "uuid"},
              **{k:v for k,v in board.items() if k not in ("host","gpu","name")},
              controller="lease01", single_device=True, rotations=4, request_sequences=20,
              run_id=run.name, camera_order=orig["camera_order"], tactile_order=orig["tactile_order"],
              archive=orig["archive"], training=orig["plan_git"], shape_check_outside_measurement=True,
              poll_seconds=.25, raw_process_details="local only", swap_or_cache=False))
    for row in summary:
        print(row["config"], *(round(row[k+"_p50_ms"],3) for k in ("worker",*STAGES)),
              row["worker_peak_allocated_bytes"]/2**20)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("run","evidence","out"):
        p.add_argument("--"+arg, type=Path, required=True)
    args = p.parse_args()
    audit(args.run, args.evidence, args.out)
