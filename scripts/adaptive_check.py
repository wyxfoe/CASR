"""Check actual computational routes before granting optimization.

This runs only isolated synthetic copies or a forward/backward of real cached
train and validation inputs. No test payloads or simulator calls.
"""
import argparse
import json
from pathlib import Path
import torch

from adaptive_plan import TASKS, TM, encoded, emit, require, digest
from adaptive_policy import (make_policy, fields, check_backbone, tensor_hashes, velocity,
                             keyed_noise, physical, MODES)
import openvitac_fm as fm


def synthetic(device):
    gen=torch.Generator().manual_seed(83291)
    def x(*shape):
        return torch.randn(*shape,generator=gen).to(device)
    return (dict(current=x(3,64,1024).half(),past=x(3,64,1024).half(),length=torch.tensor([0,3,31],device=device),
                 touch=x(3,16,512).half(),instant=x(3,2,64).half()),
            x(3,9),x(3,16,8),x(3,16,8),torch.tensor([.1,.5,.9],device=device))


def active(model):
    seen=[(n,p) for n,p in model.named_parameters() if p.grad is not None]
    counts=torch.stack([p.grad.detach().abs().amax().float() for _,p in seen]).cpu()
    require(bool(torch.isfinite(counts).all()),"nonfinite gradient")
    live={n:p.numel() for (n,p),v in zip(seen,counts) if v>0}
    return dict(n_active=sum(live.values()),connected=sum(p.numel() for _,p in seen),
                no_signal=[n for n,_ in model.named_parameters() if n not in live])


def routes(mode,obs):
    from scripts.casr_st.spec import parent
    mode = parent(mode)
    names=set(obs)
    present=names.intersection({"a","u","f","gf","gq","gh","z"})
    expect={"gh"}
    if mode!="V":
        expect.add("z")
    if mode not in ("NF","V"):
        expect.update(("a","f","gf"))
    if mode not in ("V","D"):
        expect.update(("u","gq"))
    require(expect==present, (expect,present))
    require(obs["m0"].shape[1]==32 and obs["valid"].shape==(len(obs["m0"]),), "current tokens")
    if mode in ("SS","SD"):
        require(obs["a"] is obs["u"],"shared read")
    if mode in ("IS","Full","DPX","NH","POS"):
        require(obs["a"] is not obs["u"],"separate read")
    return sorted(present)


def check_modes(task, device, bank=None, *, casr_st=False, seed=0):
    from scripts.casr_st.spec import PARENT, current_only, parent
    if casr_st:
        require(task==TM, "Sections 4.4 and 4.5 is restricted to Recog 07")
    torch.set_float32_matmul_precision("high")
    torch.manual_seed(1)
    if bank is None:
        feats,c,x1,eps,t=synthetic(device)
    else:
        ids=torch.tensor([0,bank.nt//2,bank.nt,bank.n-1],device=device)
        feats={k:v[ids] for k,v in bank.features.items()}
        c,x1=bank.c[ids],bank.x1[ids]
        eps=torch.stack([keyed_noise(task,e,a) for e,a in bank.ids[ids.cpu().numpy()]]).to(device)
        t=torch.tensor([.1,.35,.6,.85],device=device)
        require(feats["touch"][...,:64].float().std()>0 and feats["instant"].float().std()>0,
                "degenerate sensor data")
    reference={}
    output={}
    for mode in ((PARENT if casr_st is True else casr_st) if casr_st else TASKS[task]):
        model=make_policy(mode,task,seed,device)
        check_backbone(model)
        shared=tensor_hashes(model.state_dict())
        for key,h in shared.items():
            require(reference.setdefault(key,h)==h, "initialization differs "+key)
        metrics=dict(n_total=sum(p.numel() for p in model.parameters()),
                     n_trainable=sum(p.numel() for p in model.parameters() if p.requires_grad),
                     init_sha=digest(shared))
        f={k:feats[k] for k in fields(mode)}
        obs={}
        read=model["casr"]
        count=[]
        hook=read.register_forward_hook(lambda m,inputs,delta: count.append(tuple(inputs[2][1].shape)))
        flow=velocity(model,f,obs)
        with torch.autocast("cuda",dtype=torch.bfloat16,enabled=device.type=="cuda"):
            value=fm.loss(flow,c,x1,eps,t)
        value.backward()
        hook.remove()
        require(count==[(len(c),64,512)] and not obs["delta"].detach().any(), "one initial identity")
        require(bool(torch.isfinite(value)) and read.out.weight.grad.norm()>0,"first-step gradient")
        require(all(bool((obs[k]==.5).all()) for k in ("gh","gq","gf") if k in obs),"gate init")
        metrics.update(routes=routes(mode,obs),initial_mse=value.item(),initial_active=active(model))
        model.zero_grad(set_to_none=True)
        # Two analytical warm-up transitions on the disposable software fixture.
        # No trained weights or optimizer are used in this check.
        with torch.no_grad():
            torch.nn.init.normal_(read.out.weight,std=.01)
        for stage in (1,2):
            if stage==2:
                for n,layer in read.named_modules():
                    if n.endswith("mlp.2"):
                        torch.nn.init.normal_(layer.weight,std=.01)
            f={k:(v.detach().clone().requires_grad_(True) if v.is_floating_point() else v) for k,v in f.items()}
            model.zero_grad(set_to_none=True)
            obs={}
            value=fm.loss(velocity(model,f,obs),c,x1,eps,t)
            if parent(mode) in ("D","DPX"):
                require(torch.autograd.grad(obs["q"].sum(),f["touch"],allow_unused=True,retain_graph=True)[0] is None,
                        "current-call query leak")
            if mode in ("D_SHORT", "D_CUR"):
                require(read.direct and not read.correction and not read.static
                        and not hasattr(read,"attn_q") and not hasattr(read,"gate_q")
                        and torch.equal(obs["valid"], f["length"] > 0),
                        "invalid Direct pathway or mask")
                require(torch.autograd.grad(obs["q"].sum(),f["instant"],allow_unused=True,
                                            retain_graph=True)[0] is None, "instantaneous query leak")
                require(torch.autograd.grad(obs["gh"].sum(),f["instant"],allow_unused=True,
                                            retain_graph=True)[0] is None, "instant reached history gate")
                obs["r"].retain_grad()
            if parent(mode)!="V":
                require(torch.autograd.grad(obs["gh"].sum(),f["touch"],allow_unused=True,retain_graph=True)[0] is None,
                        "touch reached history gate")
            value.backward()
            check_backbone(model)
            m=active(model)
            require(not m["no_signal"] if stage==2 else all("mlp.0." in k for k in m["no_signal"]),
                    f"{mode} inactive {m['no_signal']}")
            if mode in ("D_SHORT", "D_CUR"):
                valid=obs["valid"]
                require((obs["r"].grad[~valid]==0).all() and obs["r"].grad[valid].abs().sum()>0,
                        "invalid or inactive second read")
                require(all(f[k].grad is not None and f[k].grad.float().abs().sum()>0
                            for k in ("touch","instant")), "inactive Direct sensor")
            if not current_only(mode):
                invalid=~obs["valid"]
                require((f["past"].grad[invalid]==0).all(),"invalid history gradient")
            metrics[f"stage{stage}"]=m
        output[mode]=metrics
        print(task,mode,metrics["n_total"],m["n_active"],flush=True)
        del model,flow,read,obs,value
    require("DPX" not in output or output["DPX"]["init_sha"]==output["Full"]["init_sha"],"capacity match")
    return dict(task=task,device=str(device),torch=str(torch.__version__),modes=output,matched=digest(reference))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--task",default=TM)
    p.add_argument("--device",default="cpu")
    p.add_argument("--cache",type=Path)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    device=torch.device(a.device)
    bank=None
    if a.cache is not None:
        from adaptive_bank import Bank
        bank=Bank(a.cache,a.task,device)
    data=check_modes(a.task,device,bank)
    if bank is not None:
        data["cache_sha256"]=bank.cache_sha
    emit(a.out,encoded(data))

