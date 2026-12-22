"""M01 companion on FR3. Pool time within each camera and patch after frozen V-JEPA."""
from __future__ import annotations

import argparse
import gc
from pathlib import Path

import torch

import train_fr3_subtasks as base


def collapse_time(tokens):
    if tokens.ndim!=3 or tokens.shape[1]!=64:
        raise ValueError("expected 2 views x 2 slots x 16 patches")
    x = tokens.reshape(len(tokens),2,2,16,-1)
    return x.mean(2,keepdim=True).expand_as(x).reshape_as(tokens)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--rev",required=True)
    parser.add_argument("--name",required=True)
    a = parser.parse_args()
    if not a.name.replace("_","").isalnum():
        parser.error("choose a new job name")
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("high")
    dev = torch.device("cuda:0")
    torch.cuda.set_device(dev)
    index = base.read_index(a.root)
    base.verify_features(a.root,index)
    for task in base.TASKS:
        bank = base.load_task(a.root,index,task,dev)
        top = a.root/"models"/a.name/task
        ref = base.prepare_reference(top,bank)
        original = bank["video"]
        time_mean = collapse_time(original)
        for seed in base.SEEDS:
            for variant,memory in (("full",original),("time_mean",time_mean)):
                bank["video"] = memory
                for mode in ("query","parallel"):
                    plan = base.protocol(a.root,index,task,mode,seed,base.STEPS,a.rev,ref)
                    plan["config"]["video_features"] = variant
                    plan["config_sha256"] = base.digest(plan["config"])
                    plan["source_sha256"]["scripts/train_fr3_time.py"] = base.sha(Path(__file__))
                    base.run(top/variant/f"{mode}_s{seed}",plan,bank,dev)
                    gc.collect()
                    torch.cuda.empty_cache()
        del bank,original,time_mean,memory
        torch.cuda.empty_cache()
    print("COMPLETE",a.name,flush=True)


if __name__=="__main__":
    main()
