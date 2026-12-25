"""Validate the controller lease, sampled GPU activity and receipt chain. Emit public fields only."""
from datetime import datetime
from pathlib import Path
import re

from bench_visual64_common import read, require, sha

DEPLOYMENT = "d287429d77c37c2c54c67bb9ab739163e0a6b76f"
FIELDS = ("temperature_c", "power_mw", "sm_mhz", "mem_mhz", "gpu_pct", "memory_pct", "used_bytes", "load")


def check_activity(observations, process, *, active=False):
    require(observations, "telemetry gap")
    for obs in observations:
        require(not obs["graphics"] and set(obs["compute"]) <= {process}
                and (not active or obs["compute"] == [process]), "foreign or unmatched GPU process")
    return len(observations)


def sample_statistics(samples):
    stats = {"samples":len(samples)}
    for k in FIELDS:
        values = [x[k] for x in samples]
        stats.update({k+"_min":min(values), k+"_max":max(values)})
    return stats


def check_timeline(parent, child, previous):
    require(previous <= parent["start"]["mono_ns"] < parent["end"]["mono_ns"]
            and parent["pid"] == child["pid"] and parent["command"][1:] == child["command"]
            and datetime.fromisoformat(parent["start"]["utc"]) <= datetime.fromisoformat(child["start"])
            and datetime.fromisoformat(child["end"]) <= datetime.fromisoformat(parent["end"]["utc"]),
            "child not covered by matching lease interval")
    stamps = [row["mono_ns"] for row in [parent["start"], *parent["samples"], parent["end"]]]
    gaps = [b-a for a,b in zip(stamps,stamps[1:])]
    require(min(gaps) > 0, "nonmonotonic monitor")
    return max(gaps)/1e6


def monitor(raw, data):
    folder = raw/"receipts/lease01"
    lease = read(folder/"lease.json")
    final = read(folder/"finished.json")
    logs = (raw/"logs/lease01.log").read_text().splitlines()
    device = lease["device"]
    public = data["env"]
    settings = read(raw/"check/perf_env.json")["environment"]
    require(lease["revision"] == public["revision"] == DEPLOYMENT and device["gpu"] == settings["uuid"]
            and device["name"] == public["device"] and lease["run_id"] == data["check_job"]["run_id"]
            and all(final[k] == v for k,v in lease.items()) and final["state"] == "done"
            and not final["failed"] and not final["final"]["compute"] and not final["final"]["graphics"]
            and (raw/"logs/lease01.exit").read_text().strip() == "0" and logs[-1] == "lease released",
            "lease/device/exit mismatch")
    # The shell launch PID is distinct from the controller. Worker PIDs come from per-batch receipts.
    require((raw/"logs/lease01.pid").read_text().strip().isdecimal(), "missing launcher PID")
    code = Path(__file__).parent
    modules = {"bench_visual64_"+m+".py" for m in ("checks","common","model","pack","run")}
    require(public["source_sha256"] == {m:sha(code/m) for m in modules}, "deployed entry point drift")
    files = [p for p in raw.rglob("*") if p.is_file()]
    require(len(files) == 155, "incomplete campaign transfer")
    jobs = [data["check_job"], *sorted(data["jobs"], key=lambda j:(j["round"],j["position"]))]
    expected = [f"{j['config']}_r{j['round']}_a{j['attempt']}" for j in jobs]
    require(final["verified"] == expected and [line.split()[-2:] for line in logs[1:-1]] ==
            [[key,event] for key in expected for event in ("start","verified")], "controller order mismatch")
    public.update(driver=device["driver"], power_limit_mw=device["limit_mW"], max_sm_mhz=device["max_sm_mhz"])
    previous = lease["start"]["mono_ns"]
    all_samples, measured, counts, clearance = [], [], [], []
    telemetry = []
    for j,key in zip(jobs,expected):
        rec = read(folder/(key+".json"))
        claim = read(folder/(key+"_claim.json"))
        which = "check" if not j["round"] else f"{j['config']}/r{j['round']}/a{j['attempt']}"
        require(rec["key"] == key and rec["position"] == j.get("position",0)
                and all(claim[k] == rec[k] for k in claim) and rec["receipt"] == data["receipts"][which]
                and rec["status"] == "verified" and rec["exit_code"] == 0 and not rec["errors"]
                and not rec["foreign"], "controller/child receipt mismatch")
        banner = f"complete {j['stage']} {j['config']} {j['round']} {j['attempt']} {j['worker']} {j['stages']}"
        require((folder/(key+".log")).read_text().strip() == banner, "missing child completion")
        max_gap = check_timeline(rec,j,previous)
        previous = rec["end"]["mono_ns"]
        samples = rec["samples"]
        check_activity(samples, j["pid"])
        require(all(not x["compute"] and not x["graphics"] for x in [*rec["pre"], rec["post"]])
                and rec["pre"][-1]["gpu_pct"] == 0, "occupied card before launch")
        if len(rec["pre"]) > 1:
            clearance.append(dict(batch=key,pre_gpu_pct=[z["gpu_pct"] for z in rec["pre"]]))
        all_samples.extend(samples)
        counts.append(max_gap)
        if not j["round"]:
            continue
        row = next(x for x in data["ledger"] if x["round"] == j["round"] and x["config"] == j["config"])
        active = []
        for part in ("worker","stages"):
            points = [x for x in samples if j[part+"_start"] <= x["utc"] <= j[part+"_end"]]
            row[part+"_samples"] = check_activity(points,j["pid"],active=True)
            active.extend(points)
            for x in points:
                telemetry.append(dict(config=j["config"], round=j["round"], attempt=j["attempt"],
                                      phase=part, utc=x["utc"], **{k:x[k] for k in FIELDS}))
        measured.extend(active)
        row.update(**sample_statistics(active), pre_n=len(rec["pre"]), pre_gpu_pct=rec["pre"][-1]["gpu_pct"],
                   post_gpu_pct=rec["post"]["gpu_pct"], max_sample_gap_ms=max_gap, foreign_processes=0,
                   exit_code=rec["exit_code"], assessment="verified")
    require(previous <= final["end"]["mono_ns"], "lease ended before job")
    report = dict(campaign_files=len(files), verified_receipts=len(jobs), monitor_samples=len(all_samples),
                  timed=sample_statistics(measured), max_sample_gap_ms=max(counts), prelaunch_rechecks=clearance,
                  foreign_processes_observed=0, one_device=True, serial=True, exit_code=0, released=True,
                  measurement_note="Samples inside Worker and stage intervals, no continuous occupancy guarantee.",
                  controller_receipts={p.name:sha(p) for p in sorted(folder.glob("*.json"))})
    return report, telemetry


def check_redaction(raw, out):
    identity = read(raw/"receipts/lease01/lease.json")["device"]
    forbidden = [identity["host"],identity["gpu"],"/home/","/data/wyx/",'"pid"', '"controller"', '"uuid"']
    for path in out.iterdir():
        if path.suffix not in (".json",".md",".csv"):
            continue
        text = path.read_text()
        require(not any(k in text for k in forbidden) and not re.search(r"GPU-[0-9a-fA-F]{8}-", text),
                "private identifier found in "+path.name)
