"""M01. Cache train-only input variants using the exact validation transformations."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import json
from pathlib import Path
import time

import numpy as np
import torch

from action_diagnostics import save_json
from tacmind_features import (CAMERAS, H, ROOT, TASKS, VIEWS, TacMindDataset,
                              check_catalog, frames, jepa_sha, read_sensors,
                              require, sha, stream, visual_tokens)
from tacloop.video_memory import VideoMemory


@torch.inference_mode()
def run(base,cache,task,shard):
    import cv2
    import hdf5plugin
    start = time.monotonic()
    torch.set_num_threads(3)
    cv2.setNumThreads(1)
    torch.manual_seed(0)
    table = check_catalog(base,task)
    full = json.loads((cache/task/"complete.json").read_text())
    expected = table["split"]["train"]
    require(full["names"][:full["ntrain"]] == expected and full["jepa"] == jepa_sha()
            and full["source"] == sha(ROOT/"scripts/tacmind_features.py"),"history source mismatch")
    ds = TacMindDataset(base/"hdf5"/task/"episodes",cam_size=None)
    names = expected[shard::2]
    d = base/"temporal_v1"/task/f"shard{shard}"
    d.mkdir(parents=True, exist_ok=True)
    plan = dict(names=names,task=task,shard=shard,version=sha(__file__),
                feature_sha256=sha(cache/task/"complete.json"))
    if (d/"plan.json").exists():
        require(json.loads((d/"plan.json").read_text()) == plan, "stale history")
    else:
        save_json(d/"plan.json",plan)
    if (d/"complete.json").exists():
        return
    vm = VideoMemory(t_slots=2).to("cuda").eval()
    sums = {}
    with ThreadPoolExecutor(max_workers=3) as pool:
        read = stream(pool,partial(read_sensors,ds,CAMERAS),names)
        for j,(cam,q,_) in enumerate(read):
            n = len(q)-H+1
            rgb = torch.as_tensor(cam,device="cuda").permute(0,1,4,2,3)
            groups = [np.arange(t,min(t+24,n)) for t in range(0,n,24)]
            for view in VIEWS[1:]:
                key = names[j].split('/')[-1]
                path = d/f"{key}_{view}.npy"
                if not path.exists():
                    x = np.concatenate([visual_tokens(vm,rgb,frames(t,view)).cpu().numpy() for t in groups])
                    require(x.shape==(n,32 if view=="single" else 64,1024) and np.isfinite(x).all(),
                            "invalid history features")
                    tmp = path.with_suffix(".pending.npy")
                    np.save(tmp,x)
                    tmp.replace(path)
                sums[path.name] = sha(path)
            if (j+1)%10==0:
                print(task,shard,j+1,round(time.monotonic()-start,1),flush=True)
    save_json(d/'complete.json',dict(**plan,files=sums))
    print("COMPLETE M01",task,shard,flush=True)


def training_view(base,task,view,bank,cache,dev):
    require(view in VIEWS[1:],"unrecognized matched view")
    d = base/"temporal_v1"/task
    full = json.loads((cache/task/"complete.json").read_text())
    names = full["names"][:full["ntrain"]]
    indices = []
    for j in range(2):
        part = d/f"shard{j}"
        meta = json.loads((part/'complete.json').read_text())
        require(meta["names"]==names[j::2] and meta["feature_sha256"]==sha(cache/task/"complete.json")
                and meta["version"]==sha(__file__), "wrong training split for temporal controls")
        indices.append((part,meta["files"]))
    result = torch.empty((bank["nt"],32 if view=="single" else 64,1024),device=dev,dtype=torch.float16)
    offset = 0
    for j,name in enumerate(names):
        part,checks = indices[j%2]
        filename = name.split("/")[-1]+"_"+view+".npy"
        path = part/filename
        require(sha(path)==checks[filename],"modified input cache")
        x = np.load(path,allow_pickle=False)
        with np.load(cache/task/(name.split("/")[-1]+".npz")) as reference:
            require(len(x)==len(reference["cond"]), "temporal input length mismatch")
        result[offset:offset+len(x)].copy_(torch.from_numpy(x))
        offset += len(x)
    require(offset==bank["nt"],"incomplete temporal control")
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--task",choices=TASKS,required=True)
    p.add_argument("--shard",type=int,choices=(0,1),required=True)
    args = p.parse_args()
    run(args.root,args.root/"cache_v1",args.task,args.shard)
