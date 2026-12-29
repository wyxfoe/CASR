"""Supplemental Recog 07 clocks. One lease, one fresh process, original worker.

All policy code and the measurement harness come from the verified deployment.
Only component accounting and the list of permitted missing clocks are extended.
"""
from __future__ import annotations

import argparse
from functools import partial
import hashlib
import os
from pathlib import Path
import sys


REVISIONS = {
    "NF": ("adaptive_20261229_013742", "5dd196eb02bfe2a350563ba02daa27f597ebdcae",
           "d6f254104c84c627b86c030aa0ef6170233af0b7e0b51f07500778a44f2aeb89"),
    "NF_CUR": ("table3_20261230_020507", "1e4f1a84c12e04875e6d7d76fc7e97927d0b3d18",
               "ebe171699e224270dc1476c666b6d2d2c6536c247575354c3e3018f087cdb3a6"),
    "V_SHORT": ("st44_45_20261230_022604", "e19a2725718b39e9a030b7d0feda1262eeee7b20",
                "ad24c658f73f628c74b8d9dc796c0318f577f4eb6bf4436a6742afc178144f52"),
}
REVISIONS["NF_SHORT"] = REVISIONS["V_SHORT"]
TIMER = "e0d53699b91560372dd1dda5e3aff5a6aa5d97ca6fa5a56aa1c737d6ba9ce2fd"
DEVICE = "69e7b10601d997bb865472ef861ff6abbcdebe2a9622c2dc0500db131cdaf0ff"


def check(v, msg):
    if not v:
        raise ValueError(msg)


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def instruments(worker, api, mode, inputs, features):
    """Separate CUDA series only, after Worker.plan steady-state wall timing."""
    import torch
    rgb, touch, length = inputs
    check(mode in {"NF_CUR","V_SHORT","NF_SHORT"} and length.item()==31, "unexpected timer source")
    branches={"current":partial(api.visual_tokens,worker.vm,rgb[:,-1:].expand(-1,4,-1,-1,-1,-1))}
    if mode!="NF_CUR":
        branches["past"]=partial(api.visual_tokens,worker.vm,rgb[:,:-1])
    if mode!="V_SHORT":
        branches["touch"]=partial(api.tactile_tokens,worker.net,worker.rest,worker.scale,touch)
    check(set(features)=={"length",*branches},"unmatched sensor stages")
    for key, fn in branches.items():
        value=fn()
        if key=="touch":
            value=value[0]  # Encoder returns both. These models have no instantaneous residual.
        check(value.dtype==torch.float16 and torch.isfinite(value).all() and
              torch.equal(value,features[key]),"encoder output mismatch")
    return branches


def current_packets(packets):
    import numpy as np
    return [(ep,t,dict(data,rgb=np.repeat(data["rgb"][-1:],17,axis=0))) for ep,t,data in packets]


def execute(mode):
    run=Path(os.environ["CASR_RUN"])
    name,revision,package=REVISIONS[mode]
    original=run.parent/name
    src=original/"src"/revision
    check(run.name==REVISIONS["V_SHORT"][0] and os.environ.get("CASR_LEASE") and
          digest(src/"source.sha256")==package and digest(src/"scripts/adaptive_timing.py")==TIMER,
          "different source or lease")
    for line in (src/"source.sha256").read_text().splitlines():
        h,item=line.split("  ",1)
        check(digest(src/item)==h,"source mismatch "+item)
    sys.path[:0]=[str(src/"scripts"),str(src)]
    import adaptive_timing as timing
    check(Path(timing.__file__).resolve()==src/"scripts/adaptive_timing.py","wrong timing module")
    package_lease=dict(revision=os.environ["CASR_GIT_REVISION"],package=os.environ["CASR_PACKAGE_SHA256"],
                       controller=digest(Path(__file__)),lease=Path(os.environ["CASR_LEASE"]).name)
    os.environ.update(CASR_GIT_REVISION=revision,CASR_PACKAGE_SHA256=package)
    args=argparse.Namespace(run=original,cache=original/("short/cache" if mode.endswith("_SHORT") else "cache"),
                            out=run/"timing"/"recog07"/(mode+"_s0"),task="recog07",mode=mode,
                            seed=0,warmup=20,repeats=100)
    proof=timing.read(original/"control"/("deploy_recog07_"+mode+"_s0.json"))
    check(proof["valid"] and proof["mode"]==mode and proof["revision"]==revision and
          proof["bank_sha256"]==digest(args.cache/"recog07/complete.json"),"unreleased policy")
    if mode!="NF":
        timing.sensor_components=instruments
    if mode=="NF_CUR":
        load=timing.replay
        timing.replay=lambda path,task:current_packets(load(path,task))
    timing.execute(args)
    data=timing.read(args.out/"timing.json")
    env=data["environment"]
    check(data["input_sha256"]["model.pt"]==proof["checkpoint_sha256"] and env["uuid_sha256"]==DEVICE
          and env["device"]=="NVIDIA H200" and env["torch"]=="2.7.0+cu126" and env["threads"]==2
          and data["training"]["git"]==proof["train_revision"],"timing cohort")
    for k in ("adaptive_infer","adaptive_policy","adaptive_sensors","openvitac_fm"):
        check(Path(sys.modules[k].__file__).resolve()==src/"scripts"/(k+".py"),"mixed worker")
    check([(r["t"],r["noise_sha256"],r["target_sha256"]) for r in data["initial_plans"]] ==
          [(r["t"],r["noise"],r["target"]) for r in proof["rows"]],"deployment replay mismatch")
    timing.write(args.out/"cohort.json",dict(**package_lease,worker=revision,mode=mode,exact_replay=True,
                 raw_sha256=digest(args.out/"timing.json"),actual_device=env["uuid_sha256"]))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("mode",choices=REVISIONS)
    execute(cli.parse_args().mode)
