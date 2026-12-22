"""Native TacMind OpenPI training on the same 80 episodes and unpadded FM origins.

Uses a standalone OpenPI environment. The TacMind adapter sets the model transforms,
relative arm target, absolute gripper, tokenizer and optimizer. No tactile images.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import gc
import hashlib
import json
import logging
import os
from pathlib import Path
import random
import time

import numpy as np
import torch

from action_diagnostics import save_arrays,save_json
from openvitac_fm import digest,scores
from tacmind_features import CAMERAS,H,TASKS,TacMindDataset,check_catalog,stream,require
from tacmind_rollout import checksum,read
from tacloop.datasets.tacmind import _h264_rows

UPSTREAM = "c32136505ccd13ff919e7bb9623d27617e1466b2"
BASE = "b805edf528bcef5957cd637634a4861ea71a4afb1c16714907d26fc0c32270c5"
TOKENIZER = "8986bb4f423f07f8c7f70d0dbe3526fb2316056c17bae71b1ea975e77a168fc6"


def decode(dataset,name):
    from openpi_client.image_tools import resize_with_pad
    with dataset.open_episode(name) as ep:
        n = len(ep.demo["actions"])
        meta = json.loads(ep.demo.parent.attrs["env_args"])
        prompt = meta["task_definition"]["language_instruction"]
        views = {k:resize_with_pad(_h264_rows(ep.demo["obs"][k],slice(0,n-H+1)),224,224)
                 for k in CAMERAS}
        return dict(state=ep.proprio(slice(0,n)),action=ep.action(slice(0,n)),prompt=prompt,**views)


class Origins:
    """Expose full t..t+15 commands only. Preserve native 9-D measured joint state."""
    horizon = H

    def __init__(self,ds,names):
        self.arrays,self.index,self.ids = {},[],[]
        with ThreadPoolExecutor(max_workers=3) as pool:
            for i,row in enumerate(stream(pool,lambda key:decode(ds,key),names)):
                self.arrays[i] = row
                seed = int(names[i].split("/")[-1])
                for t in range(len(row["action"])-H+1):
                    self.index.append((i,t))
                    self.ids.append((seed,t))
                if (i+1)%20==0:
                    print("decoded",i+1,len(self.ids),flush=True)
        self.prompt = self.arrays[0]["prompt"]
        require(self.prompt.strip() and all(v["prompt"]==self.prompt for v in self.arrays.values()),
                "changing language instruction")

    def __len__(self):
        return len(self.index)

    def __getitem__(self,i):
        episode,t = self.index[i]
        row = self.arrays[episode]
        return dict(state=row["state"][t].copy(),actions=row["action"][t:t+H].copy(),
                    prompt=self.prompt,**{k:row[k][t] for k in CAMERAS})


def epsilon(draw,task,ids):
    # Reuse FM's first eight noise channels. PI's padded channels use an independent stream.
    def stream_for(episode,t,stream,d):
        key = json.dumps((draw,task,int(episode),int(t),stream),ensure_ascii=False).encode()
        seed = int.from_bytes(hashlib.sha256(key).digest()[:8],"big")
        return torch.randn(H,d,generator=torch.Generator().manual_seed(seed))
    return torch.stack([torch.cat([stream_for(e,t,"sample",8),stream_for(e,t,"pi_pad",24)],1)
                        for e,t in ids])


def restore(values,state,config,stats):
    from openpi import transforms
    data = config.data.create(config.assets_dirs,config.model)
    output = transforms.compose([*data.model_transforms.outputs,
                                 transforms.Unnormalize(stats,use_quantiles=data.use_quantile_norm),
                                 *data.data_transforms.outputs])
    return output(dict(state=state.copy(),actions=values.copy()))["actions"]


def verify_reference(root,task,val,smoke):
    tag = "caps01" if task.startswith("recog/") else "pilot01"
    with np.load(root/"policy"/tag/task/"vision_s0"/"val.npz") as ref:
        n = min(32,len(val)) if smoke else len(val)
        if not smoke:
            require(n==len(ref["ids"]),"incomplete validation")
        np.testing.assert_array_equal(ref["ids"][:n],val.ids[:n])
        targets = np.stack([val[i]["actions"] for i in range(n)])
        np.testing.assert_array_equal(ref["target"][:n],targets)
    return targets


def prepare_batch(val,config,i,j):
    from openpi.training.data_loader import transform_dataset
    data = config.data.create(config.assets_dirs,config.model)
    samples = transform_dataset(val,data)
    return torch.utils.data.default_collate([samples[k] for k in range(i,j)])


def check_inverse(val,cfg,stats,target):
    data = prepare_batch(val,cfg,0,min(8,len(target)))
    out = restore(data["actions"].numpy(),data["state"].numpy(),cfg,stats)
    np.testing.assert_allclose(out,target[:len(out)],atol=5e-6,rtol=0)
    require(data["state"].shape[-1]==32 and data["actions"].shape[1:]==(H,32)
            and data["tokenized_prompt_mask"].any(-1).all(),"invalid training inputs")
    print("verified transformed labels and inverse",len(out),flush=True)


@torch.inference_mode()
def validate(path,task,ckpt,cfg,stats,val,targets,smoke):
    from openpi.models.model import Observation
    from openpi.policies.policy_config import create_trained_policy
    import jax
    # Reload from the checkpoint through the official PyTorch inference path.
    model = create_trained_policy(cfg,ckpt,norm_stats=stats,pytorch_device="cuda:0")
    n = len(targets)
    per_draw = [[] for _ in range(1 if smoke else 4)]
    for i in range(0,n,32):
        j = min(i+32,n)
        batch = prepare_batch(val,cfg,i,j)
        state = batch["state"].numpy()
        batch.pop("actions")
        obs = Observation.from_dict(jax.tree.map(lambda t:t.cuda(),batch))
        for draw,preds in enumerate(per_draw):
            eps = epsilon(draw,task,val.ids[i:j])
            values = model._model.sample_actions("cuda:0",obs,noise=eps.cuda(),num_steps=10)
            values = restore(values.cpu().numpy(),state,cfg,stats)
            if i==0 and draw==0:
                row = val[0]
                row.pop("actions")
                single = model.infer(row,noise=eps[0].numpy())["actions"]
                print("batch vs native single max",np.abs(single-values[0]).max(),flush=True)
                require(np.allclose(single,values[0],rtol=.01,atol=.02),
                        "batched predictions disagree with native helper")
            preds.append(values)
        if i%512==0:
            print("validation",j,n,flush=True)
    preds = np.stack([np.concatenate(x) for x in per_draw])
    require(np.isfinite(preds).all(),"non-finite predictions")
    score = scores(preds,targets)
    save_arrays(path/"val.npz",ids=np.asarray(val.ids[:n]),native=preds,target=targets)
    save_json(path/"eval_val.json",{"native":score})
    save_json(path/"metrics_dim.json",{"native":score["per_dim"]})
    return 1000*score["joint"]["chunk"]

def main():
    from policy.adapters import openpi as adapter
    from safetensors import safe_open
    import train_pytorch
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--task",choices=TASKS,required=True)
    p.add_argument("--seed",type=int,choices=(0,1,2),required=True)
    p.add_argument("--steps",type=int,choices=(4,8000),default=8000)
    p.add_argument("--batch",type=int,choices=(8,16,32),default=32)
    p.add_argument("--verify-input",action="store_true")
    a = p.parse_args()
    torch.set_num_threads(3)
    torch.manual_seed(a.seed)
    random.seed(a.seed)
    np.random.seed(a.seed)
    smoke = a.steps==4 or a.verify_input
    root = a.root.resolve()
    env = root/"pi01"
    require((env/"bundle_pi01/UPSTREAM").read_text().strip()==UPSTREAM,"wrong release")
    weight = env/"weights/pi05_base_pytorch"
    require(checksum(weight/"model.safetensors")==BASE and
            checksum(env/"pi05cache/big_vision/paligemma_tokenizer.model")==TOKENIZER,
            "wrong starting point")
    with safe_open(weight/"model.safetensors",framework="pt",device="cpu") as f:
        params = sum(int(np.prod(f.get_slice(k).get_shape())) for k in f.keys())
    table = check_catalog(root,a.task)
    split = table["split"]
    ds = TacMindDataset(root/"hdf5"/a.task/"episodes",cam_size=None)
    require(ds.episode_splits()["train"]==tuple(split["train"]),"task split mismatch")
    train = Origins(ds,split["train"][:3] if smoke else split["train"])
    val = Origins(ds,split["val"][:1] if smoke else split["val"])
    require(train.prompt==val.prompt,"different validation instruction")
    target = verify_reference(root,a.task,val,smoke)
    output = a.out.resolve()/a.task/f"pi05_s{a.seed}"
    cfg = read(env/"TacMind/policy/configs/openpi.json")
    cfg.update(chunk_size=H,n_action_steps=4,steps=a.steps,save_freq=a.steps,seed=a.seed,
               gpus=1,batch_size=a.batch,num_workers=0,pretrained_path=str(weight),output_dir=str(output))
    stats = adapter.compute_statistics(train,cfg["joint_action_mode"])
    settings = adapter.make_config(cfg,stats)
    # Retain the benchmark warm-up fraction (10%) in the shorter development run.
    settings = replace(settings,lr_schedule=replace(settings.lr_schedule,warmup_steps=800),log_interval=50)
    check_inverse(val,settings,stats,target)
    if a.verify_input:
        return
    output.mkdir(exist_ok=False,parents=True)
    config = dict(seed=a.seed,task=a.task,steps=a.steps,batch=a.batch,warmup=800,
                  peak_lr=settings.lr_schedule.peak_lr,horizon=H,action_offset=0,executed=4,
                  joint_action_mode=cfg["joint_action_mode"],model=cfg["model"],draws=1 if smoke else 4,
                  arm="7 relative to current q, inverse after quantile normalization",
                  gripper="absolute",sampler="native Euler 10",pretrained_sha256=BASE,tokenizer=TOKENIZER,
                  prompt=train.prompt)
    plan = dict(config=config,config_sha256=digest(config),params=params,seed=a.seed,
                git=os.environ["CASR_GIT_REVISION"],upstream=UPSTREAM,source=checksum(__file__),
                split_sha256=table["split_sha256"],train=len(train),val=len(target),smoke=smoke,
                training="OpenPI train_pytorch.train_loop, unpadded windows, reshuffled every epoch",
                normalization="native train-only statistics with terminal clamping",
                unique_train=len(train.arrays),unique_val=len(val.arrays),device=torch.cuda.get_device_name(0))
    save_json(output/"manifest.json",plan)
    print("TRAIN",a.task,a.seed,config,flush=True)
    logging.basicConfig(level=logging.INFO,format="%(asctime)s %(message)s")
    start = time.monotonic()
    train_pytorch.train_loop(settings,dataset=train)
    elapsed = time.monotonic()-start
    ckpt = settings.checkpoint_dir/str(a.steps)
    require((ckpt/"model.safetensors").is_file() and (ckpt/"assets/tacmind/norm_stats.json").is_file(),
            "native checkpoint missing")
    del train
    gc.collect()
    torch.cuda.empty_cache()
    score = validate(output,a.task,ckpt,settings,stats,val,target,smoke)
    files = [output/k for k in ["manifest.json","val.npz","metrics_dim.json","eval_val.json"]]
    files.extend([ckpt/"model.safetensors",ckpt/"assets/tacmind/norm_stats.json"])
    save_json(output/"completed.json",dict(train_seconds=elapsed,seconds=time.monotonic()-start,
              peak_mib=torch.cuda.max_memory_allocated()/2**20,
              sha256={str(v.relative_to(output)):checksum(v) for v in files}))
    print("RESULT",output,score,flush=True)


if __name__=="__main__":
    main()
