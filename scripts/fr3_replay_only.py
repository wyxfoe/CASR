"""FR3 replay-only inference. No robot client, command publisher, or live input mode.

The policy boundary consumes observations through t. Ground truth and cached
features are read separately by the replay checker, after generating commands.
"""
from __future__ import annotations

import argparse
import csv
from itertools import permutations
from pathlib import Path
import sys
import time
from zipfile import ZipFile

import numpy as np

from fr3_subtasks import (ROOT,HISTORY,HORIZON,VIDEO,TASKS,archive_signature,layout,
                          read_index,sha,write)
sys.path.insert(0,str(ROOT))
from tacmind_rollout import read,require

MODES=("vision","parallel","query")
SUBTASKS=("draw","dispense")


def trial_order():
    """Two complete six-order blocks. All three policies share each reset specification."""
    orders=list(permutations(MODES))
    rng=np.random.default_rng(0)
    for block in range(2):
        for i,j in enumerate(rng.permutation(len(orders))):
            for k,m in enumerate(orders[j]):
                yield dict(scenario=1+i+6*block,position=k+1,policy=m,task="draw",train_seed=0,
                           status="not_executed",reset_id="",operator="",calibration_id="",
                           limits_id="",intervention="",stop_reason="",score="",video="",trace_sha256="")


def observation(path,record,t):
    from tacloop.data import _FrameReader
    require(record["split"]=="val" and archive_signature(path)==record["archive"],"unexpected replay source")
    lo=t-HISTORY+1
    require(0<=lo<=t<record["frames"],"history")
    with np.load(path) as raw:
        state=raw["state"][lo:t+1].copy()
        ts=raw["timestamp"][lo:t+1].copy()
        require(raw["valid"][lo:t+1].all(),"invalid input")
    with ZipFile(path) as source,source.open("cams.npy") as video,source.open("tactile.npy") as tactile:
        return dict(state=state,ts=ts,cams=_FrameReader(video).read(lo,t+1).copy(),
                    pads=_FrameReader(tactile).read(lo,t+1).copy())


def verify_input(state,ts,cams,pads):
    require(state.shape==(32,8) and ts.shape==(32,) and np.isfinite(state).all() and np.isfinite(ts).all()
            and (np.diff(ts)>0).all() and ((state[:,7]>=0)&(state[:,7]<=1)).all(),"invalid state or time")
    require(cams.shape==(32,2,256,256,3) and pads.shape==(32,2,224,128)
            and cams.dtype==pads.dtype==np.uint8,"unexpected RGB / tactile history")


class Replay:
    def __init__(self,root,idx,dev):
        import torch
        from scripts.train_policy import FrozenTactileTokenizer
        from tacloop.video_memory import VideoMemory,JEPA_DIR
        from train_fr3_subtasks import build_model,protocol
        self.dev=dev
        self.rows={}
        self.hashes={}
        spec=read(root/"features/manifest.json")
        self.proof=read(root/"features/complete.json")
        ae=ROOT/"runs/tactile_ae_v3.pt"
        snapshot=next((Path(JEPA_DIR)/"snapshots").glob("*"))
        require(self.proof["manifest"]==sha(root/"features/manifest.json")
                and spec["index"]==sha(root/"index.json") and spec["ae"]==sha(ae)
                and spec["jepa"]==sha(snapshot/"model.safetensors")
                and all(sha(ROOT/k)==v for k,v in spec["scripts"].items()),"encoder source mismatch")
        self.ae=FrozenTactileTokenizer(torch.load(ae,map_location="cpu",weights_only=True)).to(dev).eval()
        require(self.ae.no_vq,"continuous checkpoint required")
        self.vm=VideoMemory(t_slots=2).to(dev).eval()
        for task in SUBTASKS:
            base=root/"models"/"dit02"/task
            ref=sha(base/"validation.npz")
            for mode in MODES:
                d=base/(mode+"_s0")
                files=read(d/"completed.json")["sha256"]
                require(all(sha(d/k)==v for k,v in files.items()),"invalid policy receipt")
                m=read(d/"manifest.json")
                expected=protocol(root,idx,task,mode,0,8000,m["git"],ref)
                require(all(m[k]==v for k,v in expected.items()),"changed training contract")
                ck=torch.load(d/"policy.pt",weights_only=True,map_location="cpu")
                require(ck["config"]==m["config"] and ck["index"]==m["index_sha256"] and
                        ck["features"]==m["feature_sha256"] and ck["code"]==m["source_sha256"],
                        "checkpoint does not match training inputs")
                net=build_model(mode,dev)
                net.load_state_dict(ck["state_dict"],strict=True)
                self.rows[task,mode]=(net.eval(),{k:v.to(dev) for k,v in ck["norm"].items()})
                self.hashes[task+"/"+mode]=dict(file=files["policy.pt"],manifest=files["manifest.json"],
                                               revision=m["git"],config=m["config_sha256"])
        self.hashes.update(ae=spec["ae"],jepa=spec["jepa"],split=expected["split_sha256"])

    def encode(self,state,ts,cams,pads):
        import torch
        from openvitac_fm import condition
        verify_input(state,ts,cams,pads)
        x=torch.as_tensor(cams[np.asarray(VIDEO)+31][None],device=self.dev)
        x=x.permute(0,2,1,5,3,4).float()/255
        with torch.autocast("cuda",dtype=torch.bfloat16):
            v=self.vm.encode_pooled(x).half()
        y=torch.as_tensor(pads[None],device=self.dev).transpose(1,2).contiguous().float()/255
        return v,self.ae.encode_tactile(y).half(),condition(state[None,-9:])

    def infer(self,task,mode,features,draw_seed):
        import torch
        from train_fr3_subtasks import velocity,MIDPOINT,sample
        model,norm=self.rows[task,mode]
        v,z,c=features
        state=(torch.as_tensor(c,device=self.dev)-norm["cm"])/norm["cs"]
        index=torch.zeros(1,dtype=torch.long,device=self.dev)
        flow=velocity(model,mode,dict(video=v,touch=z),index,case="native")
        eps=torch.randn(HORIZON,8,generator=torch.Generator().manual_seed(draw_seed)).to(self.dev)
        targets=sample(flow,state,eps[None],MIDPOINT)*norm["ys"]+norm["ym"]
        a=targets[0].cpu().numpy()
        require(a.shape==(16,8) and np.isfinite(a).all(),"non-finite output")
        return a


def check(root,cache,idx):
    import torch
    from train_fr3_subtasks import window_seed
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("high")
    dev=torch.device("cuda:0")
    runner=Replay(root,idx,dev)
    rows=[]
    for task in SUBTASKS:
        for ep in idx["split"]["val"][:3]:
            record=idx["records"][ep]
            grid=layout(record)
            which=np.flatnonzero(grid[:,0]==TASKS.index(task))
            pos=int(which[len(which)//2])
            t=int(grid[pos,1])
            seed=window_seed(0,(ep,t),"sample")
            obs=observation(cache/(ep+".npz"),record,t)
            torch.cuda.synchronize()
            start=time.perf_counter()
            encoded=runner.encode(**obs)
            torch.cuda.synchronize()
            elapsed=(time.perf_counter()-start)*1000
            predicted={}
            for mode in MODES:
                start=time.perf_counter()
                y=runner.infer(task,mode,encoded,seed)
                predicted[mode]=(y,(time.perf_counter()-start)*1000)
            # Held-out commands, poses and future observations never enter infer().
            bank=root/"features"/(ep+".npz")
            require(sha(bank)==runner.proof["files"][ep],"cached feature checksum")
            with np.load(bank) as f:
                np.testing.assert_array_equal(f["ids"][pos],grid[pos])
                np.testing.assert_array_equal(encoded[2][0],f["condition"][pos])
                cached=tuple(torch.as_tensor(f[k][pos:pos+1],device=dev) for k in ("video","touch"))+(encoded[2],)
            for mode in MODES:
                d=root/"models"/"dit02"/task/(mode+"_s0")
                with np.load(d/"val.npz") as f:
                    ix,=np.flatnonzero((f["ids"]==[int(ep[2:]),t]).all(1))
                    ref=f["native"][0,ix]
                y,ms=predicted[mode]
                archived=runner.infer(task,mode,cached,seed)
                error=abs(y-ref)
                r=dict(task=task,policy=mode,episode=ep,t=t,draw_seed=int(seed),
                       shared_encoder_ms=elapsed,action_decoder_ms=ms,
                       max_joint_difference_mrad=float(error[:,:7].max()*1000),
                       max_gripper_difference=float(error[:,7].max()),
                       cached_max_absolute=float(abs(archived-ref).max()),
                       video_offsets=list(VIDEO),gripper_outside=int(((y[:,7]<0)|(y[:,7]>1)).sum()),
                       predictions=y.tolist())
                print(task,mode,ep,t,"mrad",round(r["max_joint_difference_mrad"],4),
                      "max gripper diff",round(r["max_gripper_difference"],6),flush=True)
                rows.append(r)
    return dict(scope="offline replay only, no actuation",hardware=torch.cuda.get_device_name(dev),
                models=runner.hashes,windows=rows,output="unmodified t+1:t+16 arm rad and gripper open fraction")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=ROOT/"runs/fr3_subtasks_20261217")
    p.add_argument("--cache",type=Path,default=ROOT.parent/"tac-loop/work/d1/cache_all")
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    import torch
    idx=read_index(args.root)
    with torch.inference_mode():
        results=check(args.root,args.cache,idx)
    args.out.mkdir(parents=True,exist_ok=False)
    rows=list(trial_order())
    with (args.out/"paired_draw_template.csv").open("x",newline="") as stream:
        w=csv.DictWriter(stream,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    write(args.out/"replay.json",results)


if __name__=="__main__":
    main()
