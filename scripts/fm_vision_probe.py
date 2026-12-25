"""UniVTAC Vision, frozen inference on original requests. Does not launch a simulator.

prepare takes immutable JPEGs and measured state from archived transitions. run can instead
consume lossless request packets saved by the diagnostic-only worker on the inference machine.
"""
from __future__ import annotations

import argparse
from collections import deque
import hashlib
import json
from pathlib import Path
import sys
from zipfile import ZipFile
import numpy as np

SEEDS=tuple(range(8800,8805))
METHODS=("native","finger_cap","physical_zero")
DRAW_COUNT=8
THRESHOLD=3.5
FINGER=(15,23,31)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def read(p):
    return json.loads(Path(p).read_text())


def save(p,obj):
    with p.open("x") as f:
        json.dump(obj,f,indent=2,allow_nan=False)


def dump(p,**arrays):
    with p.open("xb") as f:
        np.savez_compressed(f,**arrays)


def check(ok,msg):
    if not ok:
        raise ValueError(msg)


def prepare(source,out):
    from univtac_data import CAMERAS,TACTILE,sensors,MODES
    from openvitac_transfer import pack_history
    import cv2
    proof=read(source/"complete.json")
    info=dict(source="jpeg96",archive=str(source),manifest=sha(source/"complete.json"),
              script=sha(__file__),cv2=cv2.__version__,receipts={})
    out.mkdir(exist_ok=False,parents=True)
    for seed in SEEDS:
        key=f"{seed}_vision"
        d=source/key
        r=read(d/"result.json")
        check(proof["results"][key]==r and all(sha(d/k)==v for k,v in r["files"].items()),"wrong trace")
        with np.load(d/"trajectory.npz") as f, ZipFile(d/"rgb.zip") as z:
            q,block=f["q"],f["predicted"]
            seq=deque(maxlen=32)
            for i in range(9):
                def decode(k):
                    buf=np.frombuffer(z.read(f"{i:04d}/{k}.jpg"),"u1")
                    return cv2.cvtColor(cv2.imdecode(buf,cv2.IMREAD_COLOR),cv2.COLOR_BGR2RGB)
                a=sensors(q[i],[decode(k) for k in CAMERAS],[decode(k) for k in TACTILE])
                seq.extend([a]*(1 if i else 32))
                if i in (0,8):
                    p=out/f"{seed}_{i}.npz"
                    dump(p,**pack_history(seq),logged=block[i//8])
                    info["receipts"][p.name]=dict(sha256=sha(p),result=sha(d/"result.json"),
                         weights=r["checkpoint"],archive_inputs=r["files"])
    save(out/"inputs.json",info)


def controlled(c,norm,variant):
    """c is the pre-standardization 32-vector. All non-finger-lags are invariant."""
    import torch
    check(c.shape==(1,32) and variant in METHODS,"unsupported diagnostic")
    x0=(c-norm["cm"])/norm["cs"]
    if variant=="native":
        return x0
    idx=list(FINGER)
    x=x0.clone()
    if variant=="finger_cap":
        x[:,idx]=x0[:,idx].clamp(-THRESHOLD,THRESHOLD)
    else:
        # A physical difference of 0 maps to -mean/std, not to normalized zero.
        adjusted=c.clone()
        adjusted[:,idx]=torch.where(x0[:,idx].abs()>THRESHOLD,0.,c[:,idx])
        x=(adjusted-norm["cm"])/norm["cs"]
    return x


def host(a):
    return a.detach().cpu().numpy()


def physical(y):
    a=y[0].copy()
    a[:,7]*=.04
    return a


def raw_inputs(model,packet):
    import torch
    from openvitac_native_worker import valid_history
    from openvitac_policy import sim_state
    from openvitac_fm import condition
    from tacmind_features import visual_tokens, tactile_tokens
    from train_tacmind import readout
    state,rgb,touch=(packet[k] for k in ("state","rgb","touch"))
    valid_history(state,rgb,touch)
    net,norm=model.models["vision"]
    c=condition(np.stack([sim_state(q) for q in state]))
    c=torch.as_tensor(c[None],device="cuda")
    images=torch.as_tensor(rgb,device="cuda").permute(0,1,4,2,3)
    vis=visual_tokens(model.vm,images,np.arange(4)[None])
    tact=tactile_tokens(model.ae,torch.as_tensor(touch,device="cuda"),np.arange(32)[None])
    flow=readout(net,tact.float(),vis)
    return c,norm,vis,tact,flow


def integrate(flow,x,z,norm,track=False):
    from openvitac_fm import sample
    from train_openvitac_native import NFE
    import torch
    check(NFE==10,"changed midpoint grid")
    calls=[]
    def record(a,t,global_cond):
        v=flow(a,t,global_cond=global_cond)
        calls.append((a,t,v))
        return v
    y=sample(record if track else flow,x,z,NFE)
    cmd=y*norm["ys"]+norm["ym"]
    payload={"output_z":host(y),"output":host(cmd),"physical":physical(host(cmd))}
    if track:
        check(len(calls)==20,"unexpected velocity call count")
        grid=torch.linspace(0,1,NFE+1,device=x.device)
        ends=[]
        for k in range(NFE):
            a,t,v=calls[2*k]
            half,th,vh=calls[2*k+1]
            dt=grid[k+1]-grid[k]
            torch.testing.assert_close(half,a+dt/2*v,atol=0,rtol=0)
            torch.testing.assert_close(t,grid[k].expand(len(x)),atol=0,rtol=0)
            torch.testing.assert_close(th,t+dt/2,atol=0,rtol=0)
            end=a+dt*vh
            torch.testing.assert_close(end,calls[2*k+2][0] if k<9 else y,atol=0,rtol=0)
            ends.append(end)
        payload.update(call_inputs=host(torch.cat([v[0] for v in calls])),
                       call_times=host(torch.cat([v[1] for v in calls])),
                       call_velocities=host(torch.cat([v[2] for v in calls])),
                       ends=host(torch.cat(ends)))
    return payload


def request(model,seed,t,packet,variant,draw=0,noise_t=None,track=False):
    from train_tacmind import noise
    from univtac_data import TASK
    c,norm,vis,tact,flow=raw_inputs(model,packet)
    x=controlled(c,norm,variant)
    eps=noise(draw,TASK,seed,t if noise_t is None else noise_t).to("cuda")[None]
    return dict(**packet,condition=host(c),x=host(x),x_native=host(controlled(c,norm,"native")),
                vis=host(vis),tact=host(tact),eps=host(eps),**integrate(flow,x,eps,norm,track))


def probe(root,source,out,lossless=False):
    import torch
    from univtac_worker import Policies
    from univtac_data import TASK
    from train_tacmind import noise
    model=Policies(root)
    out.mkdir(exist_ok=False,parents=True)
    ck=model.weights[0].tobytes().hex()
    meta=dict(script=sha(__file__),checkpoint=ck,torch=torch.__version__,device=torch.cuda.get_device_name(0),
              precision=torch.get_float32_matmul_precision(),cuda=torch.version.cuda,threshold=THRESHOLD,
              draws=DRAW_COUNT,lossless=lossless,source_manifest=sha(source/"inputs.json"),records={})
    src=read(source/"inputs.json")
    for seed in SEEDS:
        for t in (0,8):
            p=source/f"{seed}_{t}.npz"
            item=src["receipts"][p.name]
            check(item["sha256"]==sha(p) and item["weights"]==ck,"unexpected sensor packet")
            with np.load(p) as f:
                packet={k:f[k] for k in ("state","rgb","touch")}
                logged=f["physical"] if lossless else f["logged"]
                saved={k:f[k] for k in ("vis","tact","x","condition","eps","output_z")} if lossless else {}
            direct=physical(model.block("vision",seed,t,**packet)[None])
            c,norm,v,a,flow=raw_inputs(model,packet)
            base_x=controlled(c,norm,"native")
            original_eps=noise(0,TASK,seed,t).to("cuda")[None]
            for name,now in (("condition",c),("x",base_x),("vis",v),("tact",a),("eps",original_eps)):
                if lossless:
                    np.testing.assert_array_equal(host(now),saved[name],err_msg=name)
            cfile=out/f"{seed}_{t}_state.npz"
            dump(cfile,**packet,**{k:host(norm[k]) for k in ("cm","cs","ym","ys")},
                 vis=host(v),tact=host(a),condition=host(c),x=host(base_x),logged=logged)
            errors=[]
            for j in range(DRAW_COUNT+int(t==8)):
                dt=0 if j==DRAW_COUNT else t
                draw=0 if j==DRAW_COUNT else j
                eps=noise(draw,TASK,seed,dt).to("cuda")[None]
                for method in (METHODS if t==8 else METHODS[:1]):
                    x=controlled(c,norm,method)
                    y=integrate(flow,x,eps,norm,track=(j==0))
                    name=f"{seed}_{t}_{j}_{method}.npz"
                    dump(out/name,x=host(x),eps=host(eps),**y)
                    if method=="native" and j==0:
                        np.testing.assert_array_equal(direct,y["physical"])
                        if lossless:
                            np.testing.assert_array_equal(logged,direct)
                            np.testing.assert_array_equal(saved["output_z"],y["output_z"])
                        errors=[float(abs(logged[:,:7]-direct[:,:7]).max()*1e3),
                                float(abs(logged[:,7]-direct[:,7]).max()*1e6)]
            print("REPLAY",seed,t,"mrad and um",errors,flush=True)
            meta["records"][p.stem]=dict(input=sha(p),reproduction_max=errors)
    meta["files"]={f.name:sha(f) for f in sorted(out.glob("*.npz"))}
    save(out/"complete.json",meta)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("op",choices=("prepare","run"))
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--root",type=Path)
    p.add_argument("--lossless",action="store_true")
    a=p.parse_args()
    if a.op=="prepare":
        prepare(a.source,a.out)
    else:
        import torch
        with torch.inference_mode():
            probe(a.root,a.source,a.out,a.lossless)


if __name__=="__main__":
    main()
