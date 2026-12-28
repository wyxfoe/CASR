"""Recover an r1 TacMind cache when the legacy NumPy calibration check sees CUDA.

This adapter runs against the immutable r1 encoding source. It changes only
the input device to the reference check. Record both revisions. All feature
checks, the original sample order and the original model remain in force.
"""
import os
from pathlib import Path
import sys

import tacmind_features
from adaptive_recog_cache import (build, code_hashes, data, read, require, publish, sha)


def main():
    root,cache=map(Path,sys.argv[1:3])
    folder=cache/"recog07"
    plan=read(folder/"plan.json")
    require(plan["code_sha256"]==code_hashes() and "adaptive-recog07-r1"==plan["format"],
            "source archive or protocol mismatch")
    current=os.environ["CASR_GIT_REVISION"]
    original=tacmind_features.calibrate
    def verify_host(ae,rest,scale):
        return original(ae,rest.detach().cpu().numpy(),scale)
    evidence=dict(executor=current,encoding_revision=plan["revision"],adapter_sha256=sha(__file__),
                  manifest_sha256=sha(folder/"plan.json"),action="CPU calibration check, CUDA encoding")
    publish(Path(os.environ["CASR_LEASE"])/"recovery.json",evidence)
    print("EXECUTOR",evidence,flush=True)
    tacmind_features.calibrate=verify_host
    # build() keys its shared plan on the exact encoding revision.
    try:
        os.environ["CASR_GIT_REVISION"]=plan["revision"]
        build(root,cache,root/"extras/runs/tactile_ae_v3.pt",0,plan["shards"],plan["batch"])
    finally:
        os.environ["CASR_GIT_REVISION"]=current
        tacmind_features.calibrate=original


if __name__=="__main__":
    main()
