"""M02. Frozen SIM-14 policies on new crossed development geometries only."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from action_diagnostics import save_arrays,save_json
from casr_crossed_data import STEPS,encode_video,load_group
from collect_casr_challenge import GROUPS,protocol
from openvitac_fm import ROOT,sample,sha
from openvitac_readout import build_readout
from report_casr_components import readout_summary,replay
from report_casr_crossed import combine,crossed_interval
from report_codes_crossed import check_structural_nulls,load_custom
from sim_touch_codes import make_model,latent,expand_tokens,token_positions
from tacloop.video_memory import VideoMemory
from train_casr_crossed import (CASES,DRAWS,MIDPOINT,SEEDS,conditioning,eval_noise)
from train_codes_crossed import crossed_data,feature_prefix,new_views,transfer_plan
from train_sim_paths import crossed_plan

MODES = ("vision","parallel","query","hybrid")
LOOPS = ("loop_fixed","loop_refresh")


def check(value,message):
    if not value:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text())


def source(root,mode,seed):
    base = root/"vq_multitask_v1"
    if mode in ("vision","hybrid"):
        return base/"paths/crossed"/f'{"vision" if mode=="vision" else "ae"}_s{seed}'
    name = mode+"_query" if mode in LOOPS else "block1_"+mode
    return base/"crossed/ae"/f"{name}_s{seed}"


class Frozen:
    """A shared frozen simulation AE and the original 24-geometry calibration."""
    def __init__(self,root,device):
        self.root = root
        self.folder = root/"vq_multitask_v1"
        self.device = device
        torch.set_float32_matmul_precision("high")
        self.cache,self.spec,self.bank,self.raw = crossed_data(root/"crossed/weight_v1")
        self.rest = torch.as_tensor(self.bank["rest"],device=device)
        self.scale = float(self.bank["scale"])
        self.vm = VideoMemory(t_slots=2).to(device).eval()
        self.pos = token_positions(device)
        self.seed = None

    def load_seed(self,seed):
        if self.seed==seed:
            return
        views,_ = new_views(self.folder,seed,self.bank,self.raw,self.spec,self.device)
        self.views = {"ae":views["ae"]}
        ck = torch.load(feature_prefix(self.folder,seed)/"ae.pt",weights_only=True,map_location="cpu")
        self.ae = make_model(self.device)
        for name,module in self.ae.items():
            module.load_state_dict(ck[name],strict=True)
        self.ae.eval().requires_grad_(False)
        self.seed = seed
        # Guard the exact continuous representation, including half-precision conversion and positions.
        np.testing.assert_array_equal(self.touch(self.raw[:96]).cpu().numpy(),self.views["ae"][:96])

    @torch.inference_mode()
    def touch(self,raw):
        check(raw.shape[1:]==(32,2,28,16) and raw.dtype==np.uint8,"bad tactile window")
        old = torch.get_float32_matmul_precision()
        torch.set_float32_matmul_precision("highest")
        try:
            x = (torch.as_tensor(raw,device=self.device).float()/255-self.rest)/self.scale
            x = x.transpose(1,2).reshape(-1,32,1,28,16)
            z = latent(self.ae,x).reshape(-1,16,64).half()
            return expand_tokens(z,self.pos).half()
        finally:
            torch.set_float32_matmul_precision(old)

    def policy(self,mode):
        check(mode in MODES+LOOPS and self.seed in SEEDS,"invalid model")
        path = source(self.root,mode,self.seed)
        common = (self.folder,self.cache,self.spec)
        site = mode if mode in LOOPS else "block1"
        if mode in ("vision","hybrid"):
            plan = crossed_plan(*common,"vision" if mode=="vision" else "ae",self.seed,self.views)
        else:
            plan = transfer_plan(*common,site,"query" if mode in LOOPS else mode,
                                 self.seed,"ae",self.views["ae"])
        _,manifest,h = load_custom(path,plan,self.bank["target"][self.spec["ntrain"]:])
        ck = torch.load(path/"policy.pt",map_location="cpu",weights_only=True)
        check(ck["config"]==manifest["config"] and ck["code"]==manifest["source_sha256"]
              and ck["feature_sha256"]==plan["feature_sha256"]
              and ck["split_sha256"]==plan["split_sha256"],"unmatched trained policy")
        model = build_readout("loop" if mode in LOOPS else mode,32,self.device)
        model.load_state_dict(ck["state_dict"],strict=True)
        if mode in LOOPS:
            model["net"].read_mode = ck["config"]["read_mode"]
        norm = {k:v.to(self.device) for k,v in ck["norm"].items()}
        return model.eval(),norm,h


def load_challenge(path):
    plan = read(path/"manifest.json")
    check({k:v for k,v in plan.items() if k!="openvitac"}==protocol()
          and plan["openvitac"]=="1bf4d29a91eb52406919f4f6cd1e54e4e379e441","unregistered scenes")
    logged = read(path/"complete.json")
    rows,visible,checks = [],{},{}
    for g in GROUPS:
        arrays,visible[g],sums = load_group(path,g)
        rows.append(arrays)
        checks.update(sums)
    check(len(checks)==4*len(GROUPS) and checks=={k:v["sha256"] for k,v in logged.items()},
          "changed or missing demonstration")
    clips,c,y,pads = (np.concatenate(k) for k in zip(*rows))
    return clips,c[::STEPS],y[::STEPS],pads[::STEPS],visible,checks


@torch.inference_mode()
def swaps(frozen,model,norm,mode,c,v,z):
    # Use only first-decision inputs. Restore the reference index spacing for the paired lookup.
    dev = frozen.device
    cond = (torch.as_tensor(c,device=dev)-norm["cm"])/norm["cs"]
    inputs = dict(video=v,touch=z.repeat_interleave(STEPS,0),cond=cond.repeat_interleave(STEPS,0))
    idx = torch.arange(len(c),device=dev)*STEPS
    site = mode if mode in LOOPS else "block1"
    outputs = {k:[] for k in CASES}
    for draw in range(DRAWS):
        eps = eval_noise(len(idx)*STEPS,dev,draw)[::STEPS]
        for case in CASES:
            x,velocity = conditioning(model,site,inputs,idx,case)
            y = sample(velocity,x,eps,MIDPOINT)*norm["ys"]+norm["ym"]
            outputs[case].append(y.cpu().numpy())
    values = {k:np.stack(v) for k,v in outputs.items()}
    check_structural_nulls(values,"query" if mode in LOOPS else mode)
    np.testing.assert_allclose(values["video"],values["native"][:,np.arange(len(c))^2],atol=1e-5,rtol=1e-5)
    probes = replay(model,site,inputs,0,norm,values,dev)
    return values,probes


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--cohort",type=Path,required=True)
    p.add_argument("--out",type=Path)
    p.add_argument("--check",action="store_true",help="Replay registered validation, no new scenes")
    a = p.parse_args()
    torch.set_num_threads(3)
    dev = torch.device("cuda:0")
    frozen = Frozen(a.root,dev)
    if a.check:
        from casr_crossed_data import load_groups
        spec = frozen.spec
        source_data = a.root/"crossed/weight_v1"
        (rgb,x,y,pads),_,_ = load_groups(source_data,spec["groups"])
        c = x[spec["ntrain"]::STEPS]
        clips = rgb[2*len(spec["train"]):]
        pads = pads[spec["ntrain"]::STEPS]
    else:
        clips,c,target,pads,visible,checks = load_challenge(a.cohort/"expert")
        a.out.mkdir(exist_ok=False,parents=True)
        save_json(a.out/"plan.json",dict(groups=list(GROUPS),visibility=visible,data=checks,
                  protocol=protocol(),analysis=sha(__file__),seeds=SEEDS,draws=DRAWS,
                  views="fixed precontact clip across masses and paired sensors across layouts"))
    v = torch.cat([encode_video(frozen.vm,x,dev) for x in np.array_split(clips,len(clips)//2)])
    models,diagnostics,hashes = {},{},{}
    for seed in SEEDS[:1] if a.check else SEEDS:
        frozen.load_seed(seed)
        z = frozen.touch(pads)
        for mode in MODES+LOOPS:
            model,norm,h = frozen.policy(mode)
            values,probes = swaps(frozen,model,norm,mode,c,v,z)
            key = f"{mode}_s{seed}"
            if a.check:
                with np.load(source(a.root,mode,seed)/"val.npz") as old:
                    maximum = max(np.max(np.abs(old[k]-values[k])) for k in CASES)
                    print("existing validation maximum difference",key,float(maximum),flush=True)
                    check(maximum<1e-4,"unmatched inference")
                continue
            hashes[key]=h
            models.setdefault(mode,[]).append(values)
            diagnostics.setdefault(mode,[]).append(probes)
            save_arrays(a.out/(key+".npz"),target=target,**values,
                        **{"probe_"+k:t for k,t in probes.items()})
            print("complete",key,flush=True)
    if a.check:
        return
    results,loss = {},{}
    total = len(GROUPS)*2*DRAWS*len(SEEDS)
    for mode,rows in models.items():
        stats,loss[mode] = combine(rows,target)
        probes = readout_summary(diagnostics[mode],target)
        results[mode] = dict(primary=stats,probes=probes)
        print(mode,"pairs of",total,{k:round(total*x["both_layouts"]) for k,x in stats.items()},
              flush=True)
    contrasts = {a+" minus "+b:crossed_interval(loss[a]-loss[b])
                 for a,b in (("query","vision"),("query","parallel"),("hybrid","parallel"),
                             ("loop_refresh","loop_fixed"),("loop_fixed","query"))}
    save_json(a.out/"complete.json",dict(results=results,contrasts_mrad2=contrasts,models=hashes,
              geometry_count=len(GROUPS),layout_pairs=total,plan=sha(a.out/"plan.json"),
              arrays={k:sha(a.out/(k+".npz")) for k in hashes}))


if __name__=="__main__":
    main()
