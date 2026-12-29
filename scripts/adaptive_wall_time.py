"""Decompose already recorded wall time, without additional timing or model calls."""
from __future__ import annotations

import argparse
from collections import defaultdict
import math
from pathlib import Path

import numpy as np

from adaptive_audit.core import Evidence, TM, check, matches
from adaptive_first_packet import identity
from adaptive_live import rows, table, bit
from adaptive_publication import md

KEY = ("queue", "scene", "seed", "mode", "receipt_sha256")
SECONDS = ("wall_s", "control_s", "roundtrip_s", "worker_s")
COMPONENTS = ("worker", "roundtrip_other", "control_other", "outside_control")


def collect(root, r):
    _, scene, seed, mode = identity(r)
    tac = r["task"] == TM
    ev = Evidence(root/"rollout"/r["task"]/f"{mode}_s{seed}"/scene)
    log = ev.seal("sha256" if tac else "hashes")
    matches(log, dict(task=r["task"], mode=mode, seed=int(seed), scene=int(scene),
                      steps=int(r["steps"]), success=bool(bit(r["success"])),
                      checkpoint_sha256=r["checkpoint_sha256"]), "trial")
    check(ev.checked["completed.json"] == r["receipt_sha256"], "receipt hash")
    n = int(r["requests"])
    if tac:
        timing = log["timing"]
        w, c = timing["total_s"], timing["control_wall_s"]
        records = ev.json("requests.json")
        check(len(records)==n and [a["t"] for a in records]==list(range(0,int(r["steps"]),4)),
              "T command times")
        duration = [a["roundtrip_ms"] for a in records]
        compute = [a["latency_ms"] for a in records]
    else:
        w, c = log["elapsed_s"] + log["reset_s"], log["elapsed_s"]
        trace = ev.arrays("trajectory.npz")
        check(ev.checked["trajectory.npz"] == r["trajectory_sha256"] and log["replans"] == n,
              "U timing archive")
        # The U worker_ms is elapsed client time including packing, not server time.
        duration, compute = trace["worker_ms"], trace["compute_ms"]
    dur, comp = map(lambda x:np.asarray(x, dtype=np.float64), (duration, compute))
    check(dur.shape == comp.shape == (n,) and np.isfinite([dur,comp]).all()
          and np.all((dur>=comp)&(comp>0)), "plan timing")
    rnd, net = float(dur.sum()/1000), float(comp.sum()/1000)
    if tac:
        check(math.isclose(timing["nested_plan_roundtrip_s"],rnd,abs_tol=1e-7) and
              math.isclose(timing["nested_worker_s"],net,abs_tol=1e-7), "nested request times")
    return {k:r[k] for k in KEY} | dict(requests=n, steps=int(r["steps"]), wall_s=w, control_s=c,
                                      roundtrip_s=rnd, worker_s=net)


def split(record):
    wall, control, roundtrip, worker = (float(record[k]) for k in SECONDS)
    check(math.isfinite(wall) and wall>=control>=roundtrip>=worker>0, "durations must be nested")
    return np.array([worker, roundtrip-worker, control-roundtrip, wall-control])


def compile_costs(episodes, records):
    check(len(episodes) == len(records), "missing durations")
    groups = defaultdict(list)
    seen = set()
    for r, cost in zip(episodes,records,strict=True):
        k = identity(r)
        check(k not in seen and all(cost[f] == r[f] for f in KEY) and
              all(0<int(cost[f])==int(r[f]) for f in ("requests","steps")), "episode linkage")
        seen.add(k)
        split(cost)
        groups[k[0],"all"].append(cost)
        groups[k[0],k[-1]].append(cost)
    result = []
    for (q,mode), items in sorted(groups.items()):
        pieces = np.stack([split(r) for r in items]).sum(axis=0)
        seconds = float(pieces.sum())
        n = sum(int(r["requests"]) for r in items)
        steps = sum(int(r["steps"]) for r in items)
        output = dict(queue=q,mode=mode,episodes=len(items),requests=n,steps=steps,seconds=seconds,
                      simulated_control_s=steps/(60 if q=="U1" else 20),ms_per_request=seconds*1000/n,
                      roundtrip_ms=pieces[:2].sum()*1000/n)
        for name,t in zip(COMPONENTS,pieces,strict=True):
            output[name+"_ms"],output[name+"_pct"] = t*1000/n,100*t/seconds
        result.append(output)
    return result


def gpu_usage(leases):
    groups = defaultdict(list)
    for r in leases:
        if r["gpu_class"] == "CPU":
            continue
        check(r["status"] == "exit" and r["exit_code"] != "", "unsealed resource lease")
        check(0 <= int(r["start_epoch"]) <= int(r["end_epoch"]) and float(r["seconds"]) >= 0,
              "invalid GPU lease duration")
        groups[r["gpu_class"], r["role"]].append(r)
    result = []
    for (device, role), items in sorted(groups.items()):
        intervals = [(int(r[k]),sign) for r in items for k,sign in (("start_epoch",1),("end_epoch",-1))
                     if int(r["end_epoch"]) > int(r["start_epoch"])]
        count = peak = 0
        for _, step in sorted(intervals):
            count += step
            peak = max(count,peak)
        observed = [r for r in items if r["mean_util_percent"] != ""]
        times = [float(r["seconds"]) for r in observed]
        total = sum(float(r["seconds"]) for r in items)
        util = sum(t*float(r["mean_util_percent"]) for t,r in zip(times,observed,strict=True))
        result.append(dict(gpu=device,role=role,leases=len(items),failed=sum(r["exit_code"]!="0" for r in items),
                           devices=len({r["device_alias"] for r in items}),max_concurrent=peak,
                           start_epoch=min(int(r["start_epoch"]) for r in items),
                           end_epoch=max(int(r["end_epoch"]) for r in items),
                           gpu_hours=total/3600,leases_with_samples=len(times),seconds_with_samples=sum(times),
                           weighted_gpu_util_pct=(util/sum(times) if sum(times) else None)))
    return result


def render(aggregates, devices=()):
    items = []
    for row in aggregates:
        if row["mode"]!="all":
            continue
        items.append([row["queue"],row["episodes"],f"{row['requests']:,}",f"{row['seconds']/3600:.2f}",
                      f"{row['ms_per_request']:.1f}",
                      *(f"{row[k+'_ms']:.1f} ({row[k+'_pct']:.1f}%)" for k in COMPONENTS)])
    allocation = ""
    if devices:
        heading = ["GPU","职责","租约","失败","使用卡数","最大并发","卡时","采样利用率"]
        names = dict(native_renderer="仿真与渲染",inference_service="在线服务",training="训练",
                     cache="冻结特征",validation="校验",steady_timing="独占计时")
        lines = [[r["gpu"],names.get(r["role"],r["role"]),r["leases"],r["failed"],r["devices"],
                  r["max_concurrent"],f"{r['gpu_hours']:.2f}",
                  "N/A" if r["weighted_gpu_util_pct"] is None else f"{r['weighted_gpu_util_pct']:.1f}%"]
                 for r in devices]
        allocation = ("\n## 设备分工\n\n"+md(heading,lines)+
            "\n\n[已结束的租约汇总](gpu.csv)按同一职责统计。卡时含启动、等待和失败的租约。"
            "利用率为每份有采样的租约内 GPU 利用率均值，再按对应租约时长加权。"
            "约每 15 秒采样一次，短请求可能落在采样之间。仿真和推理并行，不能把卡时当成经过的墙钟时间。\n")
    return ("# 闭环等待时间在哪里\n\n"
            "每项取记录的累计墙钟时间除以实际规划请求数，单位为 ms/请求。括号是该组累计时间占比。"
            "这是开发仿真吞吐量的分解，不能当作控制延迟分位数。每个请求后必须推进仿真、再取得观测。\n\n"+
            md(["队列","回合","请求","小时","每次均摊","H200 工作端","其他往返","控制中其余","控制以外"],items)+
            "\n\n工作端含传感编码、20 次速度评估、反归一化和结果回读。其他往返是客户端总耗时扣除工作端，"
            "含打包、通信和等待，不能当成纯网络时间。控制中其余是控制段扣除整个往返，含物理推进、"
            "渲染、观测和记录，缺少互斥的物理与渲染子计时。各段互斥，不重复加总嵌套计时。\n\n"
            "Recog 07 从场景作业开始到原生归档校验结束。控制段从初态稳定后到末次评分。"
            "控制以外含冷加载、建场、稳定、清理和本地校验。UniVTAC 使用 reset_s + elapsed_s，"
            "后者含控制与图像记录，结束于轨迹落盘前，前者包括预抓持。两平台计时边界有差异。"
            "均不计排队间隙及异步异地存储时间。工作端占比与 GPU 采样利用率含义不同。\n\n"
            "[逐回合墙钟和签收摘要](trials.csv) · [逐队列和模式明细](summary.csv)\n"+allocation)


def run(data, out, root=None, source=None):
    episodes = rows(data/"episodes.csv")
    records = [collect(root.resolve(strict=True),r) for r in episodes] if root else rows(source)
    aggregates = compile_costs(episodes, records)
    devices = gpu_usage(rows(data/"leases.csv")) if (data/"leases.csv").is_file() else []
    out.mkdir(parents=True, exist_ok=False)
    table(out/"trials.csv", records)
    table(out/"summary.csv", aggregates)
    if devices:
        table(out/"gpu.csv", devices)
    (out/"README.md").write_text(render(aggregates,devices),encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    sources = parser.add_mutually_exclusive_group(required=True)
    sources.add_argument("--run",type=Path)
    sources.add_argument("--trials",type=Path)
    arg = parser.parse_args()
    run(arg.data,arg.out,arg.run,arg.trials)
