"""Read-only same-space gradient contrasts on the preselected train windows.

A and projection gradients have different units. For independent projections
only their sizes are comparable. Angular statistics are confined to the same
upstream variable within one forward/backward. Each row comes from an existing
probe. Undefined angles are excluded and the denominator is retained.
"""
from __future__ import annotations
import argparse
from collections import defaultdict
import csv
import math
import struct
from pathlib import Path
from statistics import median

from adaptive_plan import TASKS, TM, emit, read, require, sha, tabulate

METRICS = "direct second base fixed gate full cos sum_cos_second full_cos_second add_error_l2 add_error_rel".split()
STEPS = (0, 250, 1000, 4000, 8000)


def ratio(a,b):
    return a/b if a is not None and b else None


def observation(base, values, j=None):
    raw = {k:(v[j] if j is not None else v) for k,v in values.items()}
    data = {k:raw.get(k) for k in METRICS}
    require(all(v is None or math.isfinite(v) for v in data.values()), "nonfinite probe")
    for k in ("cos","sum_cos_second","full_cos_second"):
        require(data[k] is None or abs(data[k]) <= 1.00000000001, "invalid cosine")
    require((data["direct"] is not None and data["second"] is not None)
            and math.isfinite(data["direct"]) and math.isfinite(data["second"]), "absent second path")
    d,s = data["direct"],data["second"]
    if d and s:
        require(math.isclose(raw["dot"]/(d*s), raw["cos"], abs_tol=2e-10), "gradient dot")
    else:
        require(raw.get("cos") is None, "zero angle denominator")
    require(data["add_error_rel"] <= .001, "reconstruction discrepancy")
    f = data["full_cos_second"]
    return dict(**base, **data, size_ratio=ratio(d,s), gate_norm_over_direct=ratio(data["gate"],d),
                near_residual_bound=None if f is None else abs(f*data["full"]) <= data["add_error_l2"])


def summarize(observations):
    summary = dict(n=len(observations))
    for k in ("direct","second","size_ratio","full","gate_norm_over_direct","cos","sum_cos_second","full_cos_second"):
        vals=[r[k] for r in observations if r.get(k) is not None]
        summary[k+"_median"]=median(vals) if vals else None
        summary[k+"_n"]=len(vals)
        if "cos" in k:
            summary[k+"_negative"]=sum(x<0 for x in vals)
    summary["negative_in_both"]=sum(a<0 and b<0 for a,b in
        ((r.get("sum_cos_second"),r.get("full_cos_second")) for r in observations) if a is not None and b is not None)
    summary["near_residual_bound_n"]=sum(r.get("near_residual_bound") is True for r in observations)
    return summary


def one(probe, label):
    b = probe["batch"]
    require(b==len(probe["ids"]) and b>0, "bad batch")
    g = probe["gradients"]
    for space in ("shared_a","z","h_read"):
        if space not in g:
            continue
        w = g[space]["window"]
        for k in ("full","direct","second","gate"):
            value = math.sqrt(math.fsum(v*v for v in w[k]))/b
            require(math.isclose(value,g[space]["batch"][k],rel_tol=1e-9,abs_tol=1e-26),
                    "window loss scale "+k)
        for j,(ep,t) in enumerate(probe["ids"]):
            yield observation(dict(**label, space=space, episode=ep, t=t),w,j)
    # For SS/SD the same QKV receives two different adjoints.
    if "shared_a" in g:
        yield observation(dict(**label,space="shared_qkv"), g["attn_f"]["qkv"])
    else:
        # For independent reads the vectors have different parameters. No dot product.
        d = g["attn_f"]["qkv"]["direct"]
        s = g["attn_q"]["qkv"]["second"]
        yield dict(**label, space="separate_qkv_norms",direct=d,second=s,size_ratio=ratio(d,s))


def export(run,audit,out):
    with (audit/"probe_coverage.csv").open() as f:
        grid = list(csv.DictReader(f))
    expected = {(t,m,s,k) for t,modes in TASKS.items() for m in modes for s in range(3) for k in STEPS}
    grouped, details = defaultdict(list),[]
    for row in grid:
        task,m,s,k = row["task"],row["mode"],int(row["seed"]),int(row["step"])
        expected.remove((task,m,s,k))
        path = run/"train"/task/f"{m}_s{s}"/"probes"/f"step{k}.json"
        require(row["status"]=="valid" and sha(path)==row["sha256"],"unverified probe")
        if m in ("V","D","NF"):
            continue
        records=read(path)
        require(len(records)==3,"flow-time count")
        for tau,r in zip((.1,.5,.9),records):
            tau32=struct.unpack("f",struct.pack("f",tau))[0]
            require(r["tau"]==[tau32]*r["batch"], "flow-time order")
            route = "extra_direct" if m=="DPX" else "query"
            require((r["second_route"],r["step"],r["mode"])==(route,k,m),"probe identity")
            label = dict(task=task,mode=m,step=k,seed=s,tau=tau,second_route=route)
            for d in one(r,label):
                grouped[task,m,k,route,d["space"]].append(d)
                if task==TM and k==8000:
                    details.append(d)
    require(not expected,"incomplete grid")
    table=[dict(task=t,mode=m,step=k,second_route=route,space=space,**summarize(records))
           for (t,m,k,route,space),records in sorted(grouped.items())]
    out.mkdir(parents=True,exist_ok=False)
    emit(out/"gradient_geometry.csv",tabulate(table))
    emit(out/"gradient_endpoint.csv",tabulate(details))
    print("Verified",len(grid),"probes",len(table),"groups",len(details),"endpoint observations")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("run","audit","out"):
        p.add_argument("--"+name,type=Path,required=True)
    a=p.parse_args()
    export(a.run,a.audit,a.out)
