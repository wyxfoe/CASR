"""Complete the matched H20 Vision control and isolate spatial access at fixed slot count."""
import argparse
import gc
from pathlib import Path

import torch

import train_fr3_subtasks as base


def collapse_space(tokens):
    if tokens.ndim!=3 or tokens.shape[1]!=64:
        raise ValueError("expected 2 views x 2 slots x 16 patches")
    x = tokens.reshape(len(tokens),2,2,16,-1)
    return x.mean(3,keepdim=True).expand_as(x).reshape_as(tokens)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--name",required=True)
    p.add_argument("--rev",required=True)
    a = p.parse_args()
    if not a.name.replace("_","").isalnum():
        p.error("choose a new job name")
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("high")
    dev = torch.device("cuda:0")
    torch.cuda.set_device(dev)
    idx = base.read_index(a.root)
    base.verify_features(a.root,idx)
    for task in base.TASKS:
        data = base.load_task(a.root,idx,task,dev)
        top = a.root/"models"/a.name/task
        ref = base.prepare_reference(top,data)
        full = data["video"]
        for view,modes in (("full",("vision",)),("space_mean",("query","parallel"))):
            data["video"] = full if view=="full" else collapse_space(full)
            for seed in base.SEEDS:
                for mode in modes:
                    spec = base.protocol(a.root,idx,task,mode,seed,base.STEPS,a.rev,ref)
                    spec["config"]["video_features"] = view
                    spec["config_sha256"] = base.digest(spec["config"])
                    spec["source_sha256"]["scripts/train_fr3_space.py"] = base.sha(Path(__file__))
                    base.run(top/view/f"{mode}_s{seed}",spec,data,dev)
                    gc.collect()
                    torch.cuda.empty_cache()
        del data,full
        torch.cuda.empty_cache()
    print("COMPLETE",a.name,flush=True)


if __name__=="__main__":
    main()
