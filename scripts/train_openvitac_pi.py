"""OpenViTac pi0.5 with original runtime and a command-labelled data adapter.

Only the dataset factory changes. Keep upstream SimVisionInputs, delta labels, image
and prompt handling, native optimizer, PyTorch trainer, checkpoint code and sampler.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import gc
import logging
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from action_diagnostics import save_arrays,save_json
from collect_openvitac_native import RELEASE,TASKS,protocol
from openvitac_fm import digest,scores
from tacmind_rollout import checksum,read,require
from train_openvitac_native import H,SEEDS,STEPS,native_windows
from train_tacmind_pi import BASE,TOKENIZER,epsilon,restore

BATCH = 32
PROMPTS = {
    "weight_classification":"Sort the block by weight onto the correct plate.",
    "hardness_classification":"Sort the block by hardness onto the correct plate.",
    "pull_drawer":"Grasp the upper drawer handle and pull the drawer open.",
}


def setup(root,task,output,steps,seed):
    from run import build_config
    base = build_config(SimpleNamespace(task=task,model="pi05",exp_name="run",num_workers=0,resume=False))
    cfg = replace(base,batch_size=BATCH,num_train_steps=steps,save_interval=steps,seed=seed,
            assets_base_dir=str(output/"assets"),checkpoint_base_dir=str(output/"checkpoints"),
            model=replace(base.model,action_horizon=H),exp_name="run",
            pytorch_weight_path=str(root/"pi01/weights/pi05_base_pytorch"),
            lr_schedule=replace(base.lr_schedule,warmup_steps=800),log_interval=50)
    require(cfg.model.pi05 and cfg.data.delta_joint_actions and not cfg.model.discrete_state_input and
            cfg.model.tactile_encoder_type=="siglip" and cfg.data.state_dim==8,"wrong native policy")
    return cfg


def image(x):
    from openpi_client.image_tools import resize_with_pad
    return resize_with_pad(x,224,224)


def obs(task,state,top,wrist):
    return {"observation/image":image(top),"observation/wrist_image":image(wrist),
            "observation/state":state.copy(),"prompt":PROMPTS[task]}


class Records:
    def __init__(self,folder,task,names,subset):
        self.task = task
        self.ids = []
        self.hashes = {}
        book = protocol(task)
        require(read(folder/"manifest.json")==book,"data protocol mismatch")
        completed = None if subset else read(folder/"complete.json")
        images,x,y = [],[],[]
        for name in names:
            meta = read(folder/(name+".json"))
            path = folder/(name+".npz")
            require(meta["sha256"]==checksum(path) and meta["success"] and meta["seed"]==book["seeds"][name]
                    and (subset or completed[name]==meta),"incomplete episode")
            self.hashes[name] = meta["sha256"]
            with np.load(path) as z:
                state,target = native_windows(z["state"],z["target"])
                np.testing.assert_array_equal(z["target"],z["commands"][z["ticks"][:,1]-1])
                n = len(target)
                images.append(image(z["video"][:n]))
            x.append(state[:,:8])
            y.append(target)
            self.ids.extend((meta["seed"],i) for i in range(n))
            print("decoded",name,n,flush=True)
        self.state,self.target,self.images = map(np.concatenate,(x,y,images))
        require(self.images.shape==(len(self.ids),2,224,224,3),"bad images")
        self.ids = np.asarray(self.ids)

    def __len__(self):
        return len(self.state)

    def __getitem__(self,key):
        return dict(image=self.images[key,0],wrist_image=self.images[key,1],state=self.state[key].copy(),
                    actions=self.target[key].copy(),prompt=PROMPTS[self.task])

    def stats(self):
        from openpi.shared.normalize import RunningStats
        a = self.target.copy()
        a[:,:,:7] -= self.state[:,None,:7]
        result = {}
        for name,x in (("state",self.state),("actions",a)):
            values = RunningStats()
            values.update(x.astype("d"))
            result[name] = values.get_statistics()
        return result


def loader(records,cfg):
    from openpi.training import data_loader as lib
    spec = cfg.data.create(cfg.assets_dirs,cfg.model)
    transformed = lib.transform_dataset(records,spec)
    batches = lib.TorchDataLoader(transformed,local_batch_size=cfg.batch_size,shuffle=True,
                                  num_workers=0,seed=cfg.seed,framework="pytorch")
    return lib.DataLoaderImpl(spec,batches),spec


@torch.inference_mode()
def evaluate(out,ckpt,cfg,ds,subset):
    import jax
    from openpi.models.model import Observation
    from openpi.policies.policy_config import create_trained_policy
    from openpi.training.data_loader import transform_dataset
    from openpi.shared import normalize
    spec = cfg.data.create(cfg.assets_dirs,cfg.model)
    stats = normalize.load(ckpt/"assets"/spec.asset_id)
    model = create_trained_policy(cfg,ckpt,norm_stats=stats,pytorch_device="cuda:0")
    source = transform_dataset(ds,spec)
    n = BATCH if subset else len(ds)
    predictions = [[] for _ in range(1 if subset else 4)]
    for i in range(0,n,BATCH):
        j = min(n,i+BATCH)
        batch = torch.utils.data.default_collate([source[k] for k in range(i,j)])
        state = batch["state"].numpy()
        y = batch.pop("actions").numpy()
        if i==0:
            np.testing.assert_allclose(restore(y,state,cfg,stats),ds.target[:j],atol=5e-6,rtol=0)
        tensors = Observation.from_dict(jax.tree.map(lambda x:x.cuda(),batch))
        for draw,values in enumerate(predictions):
            z = epsilon(draw,ds.task,ds.ids[i:j])
            output = model._model.sample_actions("cuda:0",tensors,noise=z.cuda(),num_steps=10)
            value = restore(output.cpu().numpy(),state,cfg,stats)
            if i==0 and draw==0:
                check = model.infer(obs(ds.task,ds.state[0],*ds.images[0]),noise=z[0].numpy())["actions"]
                print("batch vs native",np.abs(value[0]-check).max(),flush=True)
                np.testing.assert_allclose(value[0],check,atol=.02,rtol=.01)
            values.append(value)
        if i%512==0:
            print("validation",j,n,flush=True)
    pred = np.stack([np.concatenate(x) for x in predictions])
    result = scores(pred,ds.target[:n])
    save_arrays(out/"val.npz",ids=ds.ids[:n],target=ds.target[:n],native=pred)
    save_json(out/"eval_val.json",dict(native=result))
    save_json(out/"metrics_dim.json",dict(native=result["per_dim"]))
    return result["joint"]["chunk"]*1000


def main():
    from openpi.shared import normalize
    import train_pytorch
    import time
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--record",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--seed",type=int,choices=SEEDS,required=True)
    p.add_argument("--task",choices=TASKS,required=True)
    p.add_argument("--smoke",action="store_true")
    a = p.parse_args()
    torch.set_num_threads(3)
    logging.basicConfig(level=logging.INFO)
    root = a.root.resolve()
    steps = 4 if a.smoke else STEPS
    require(os.environ["OPENVITAC_REV"]==RELEASE and
            checksum(root/"pi01/weights/pi05_base_pytorch/model.safetensors")==BASE and
            checksum(root/"pi01/pi05cache/big_vision/paligemma_tokenizer.model")==TOKENIZER,
            "invalid runtime or weights")
    out = a.out.resolve()/a.task/f"pi05_s{a.seed}"
    cfg = setup(root,a.task,out,steps,a.seed)
    book = protocol(a.task)
    tr,va = book["split"]["train"],book["split"]["val"]
    if a.smoke:
        tr,va = tr[:2],tr[2:3]
    train = Records(a.record/a.task,a.task,tr,a.smoke)
    val = Records(a.record/a.task,a.task,va,a.smoke)
    out.mkdir(exist_ok=False,parents=True)
    stats = train.stats()
    normalize.save(cfg.assets_dirs/cfg.data.repo_id,stats)
    sample = train[0]
    from openpi.training.data_loader import transform_dataset
    spec = cfg.data.create(cfg.assets_dirs,cfg.model)
    require(spec.asset_id==cfg.data.repo_id and spec.norm_stats is not None,"missing train-only normalization")
    first = transform_dataset(train,spec)[0]
    np.testing.assert_allclose(restore(first["actions"],first["state"],cfg,spec.norm_stats),
                               sample["actions"],atol=5e-6,rtol=0)
    config = dict(task=a.task,seed=a.seed,model="pi05",steps=steps,batch=BATCH,horizon=H,prefix=8,
                  warmup=800,peak_lr=cfg.lr_schedule.peak_lr,delta_7=True,discrete_state=False,
                  draws=1 if a.smoke else 4,prompt=PROMPTS[a.task],action_offset=0)
    m = dict(config=config,config_sha256=digest(config),git=os.environ["CASR_GIT_REVISION"],
             release=RELEASE,source=checksum(__file__),train=len(train),val=len(val),smoke=a.smoke,
             split=digest(book),data={**train.hashes,**val.hashes},init=BASE,tokenizer=TOKENIZER,
             training="Native OpenViTac train_pytorch.train_loop with unpadded recorded command windows")
    save_json(out/"manifest.json",m)
    print("TRAIN",out,config,flush=True)
    start = time.monotonic()
    original = train_pytorch.build_datasets
    try:
        train_pytorch.build_datasets = lambda config:loader(train,config)
        train_pytorch.train_loop(cfg)
    finally:
        train_pytorch.build_datasets = original
    elapsed = time.monotonic()-start
    ckpt = cfg.checkpoint_dir/str(steps)
    del train
    gc.collect()
    torch.cuda.empty_cache()
    score = evaluate(out,ckpt,cfg,val,a.smoke)
    files = [out/k for k in ("manifest.json","val.npz","eval_val.json","metrics_dim.json")]
    files.extend([ckpt/"model.safetensors",ckpt/"assets"/spec.asset_id/"norm_stats.json"])
    save_json(out/"completed.json",dict(train_seconds=elapsed,seconds=time.monotonic()-start,
              peak_mib=torch.cuda.max_memory_allocated()/2**20,
              sha256={str(k.relative_to(out)):checksum(k) for k in files}))
    print("RESULT",out,score,flush=True)


if __name__=="__main__":
    main()
