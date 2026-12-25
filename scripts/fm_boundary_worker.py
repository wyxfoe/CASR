"""Opt-in receiver for the five UniVTAC Vision boundary diagnostics. Never used by normal evaluations."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
import numpy as np
import torch

from casr_stdio import Channel
from fm_vision_probe import check, dump, request, save, sha, THRESHOLD
from openvitac_transfer import send, receive
from univtac_data import MODES, SEEDS, TASK, EXEC, H
from univtac_worker import Policies

ORIGINAL="5382814f248568ff069d16586eb78ca80edec5e0bbb2c8c999d1a89474961d0d"
VARIANTS=("native","physical_zero")


def accept(packet,last,next_t):
    packet=dict(packet)
    idx,seed,t=map(int,packet.pop("key"))
    check(set(packet)=={"state","rgb","touch"} and idx==MODES.index("vision") and seed in SEEDS
          and (last is None or seed>=last) and t==next_t.get(seed,0) and t<300,"invalid request")
    return seed,t,packet


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--variant",choices=VARIANTS,required=True)
    p.add_argument("--archive",required=True)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=False)
    model=Policies(a.root)
    ck=model.weights[0].tobytes().hex()
    check(ck==ORIGINAL and MODES[0]=="vision","incorrect Vision checkpoint")
    ch=Channel(timeout=2400)
    meta=dict(source="lossless",variant=a.variant,threshold=THRESHOLD,task=TASK,train_seed=0,argv=sys.argv,
              archive=a.archive,worker=sha(__file__),probe=sha(Path(__file__).with_name("fm_vision_probe.py")),
              device=torch.cuda.get_device_name(0),torch=torch.__version__,precision=torch.get_float32_matmul_precision(),
              preflight=np.asarray(model.errors).tolist(),receipts={})
    send(ch,weights=np.stack(model.weights),checks=np.asarray(model.errors),
         variant=np.int64(VARIANTS.index(a.variant)),archive=np.frombuffer(bytes.fromhex(a.archive),dtype="u1"))
    next_t,last={},None
    with torch.inference_mode():
        while True:
            pkt=receive(ch)
            if not pkt:
                break
            seed,t,state=accept(pkt,last,next_t)
            y=request(model,seed,t,state,a.variant,track=(t<=16))
            u=y["physical"]
            check(u.shape==(H,8) and np.isfinite(u).all() and u.dtype==np.float32,"bad command")
            if t==0:
                np.testing.assert_array_equal(y["x_native"],y["x"])
            f=a.out/f"{seed}_{t}.npz"
            dump(f,**y)
            meta["receipts"][f.name]=dict(sha256=sha(f),weights=ck)
            send(ch,target=u)
            last=seed
            next_t[seed]=t+EXEC
    count=len(meta["receipts"])
    save(a.out/"inputs.json",meta)
    send(ch,calls=count,packet_sha=np.frombuffer(bytes.fromhex(sha(a.out/"inputs.json")),dtype="u1"))
    print("WORKER_COMPLETE",count,sha(a.out/"inputs.json"),flush=True)


if __name__=="__main__":
    main()
