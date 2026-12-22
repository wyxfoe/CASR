"""Native OpenPI inference on the offline H200. Only the two live views and state cross SSH."""
import argparse
from pathlib import Path

import numpy as np
import torch

from casr_stdio import Channel
from openvitac_fm import digest,ROOT
from tacmind_rollout import (CAMERAS,PREFIX,SEEDS,TASKS,checksum,read,receive,require,send,valid_request)
from train_tacmind_pi import BASE,TOKENIZER,UPSTREAM,epsilon

CKPT = "checkpoints/tacmind/run/8000"
WEIGHT = CKPT+"/model.safetensors"


def load(root,task):
    from policy.adapters.openpi import Inference
    env = root/"pi01"
    d = root/"policy/pi01dev"/task/"pi05_s0"
    m = read(d/"manifest.json")
    cfg = m["config"]
    hashes = read(d/"completed.json")["sha256"]
    require(digest(cfg)==m["config_sha256"] and cfg["task"]==task and cfg["steps"]==8000
            and cfg["horizon"]==16 and cfg["executed"]==PREFIX and cfg["action_offset"]==0
            and cfg["seed"]==0 and cfg["joint_action_mode"]=="relative" and not m["smoke"]
            and cfg["pretrained_sha256"]==BASE and cfg["tokenizer"]==TOKENIZER
            and m["upstream"]==(env/"bundle_pi01/UPSTREAM").read_text().strip()==UPSTREAM
            and m["source"]==checksum(ROOT/"scripts/train_tacmind_pi.py"),"wrong pi0.5 configuration")
    for k in (WEIGHT,CKPT+"/assets/tacmind/norm_stats.json","manifest.json","val.npz"):
        require(checksum(d/k)==hashes[k],"modified model or validation")
    setup = read(env/"TacMind/policy/configs/openpi.json")
    setup.update(chunk_size=16,n_action_steps=4,steps=8000,save_freq=8000,seed=0,gpus=1,
                 batch_size=32,num_workers=0,device="cuda:0",output_dir=str(d),
                 pretrained_path=str(env/"weights/pi05_base_pytorch"))
    policy = Inference(setup,d/CKPT).policy
    print("LOADED",task,hashes[WEIGHT],flush=True)
    return policy,cfg["prompt"],hashes[WEIGHT]


@torch.inference_mode()
def predict(model,task,prompt,seed,t,state,agentview,wristview):
    from openpi_client.image_tools import resize_with_pad
    require(state.shape==(9,) and np.isfinite(state).all() and state.dtype==np.float32,"bad state")
    sample = dict(state=state.copy(),prompt=prompt)
    for name,x in zip(CAMERAS,(agentview,wristview)):
        require(x.ndim==3 and x.shape[-1]==3 and x.dtype==np.uint8,"bad camera image")
        sample[name] = resize_with_pad(x,224,224)
    z = epsilon(0,task,[(seed,t)])[0].numpy()
    pred = model.infer(sample,noise=z)["actions"]
    require(pred.shape==(16,8) and np.isfinite(pred).all(),"bad inference")
    return pred.astype("f")


def serve(root,task):
    ch = Channel()
    model,prompt,weights = load(root,task)
    send(ch,digest=np.frombuffer(bytes.fromhex(weights),dtype="u1"),task=TASKS.index(task))
    # Roundtrip with observation 0 of the same validation episode used in native batching checks.
    first = receive(ch)
    folder = root/"policy/pi01dev"/task/"pi05_s0"
    with np.load(folder/"val.npz") as z:
        seed,t = map(int,z["ids"][0])
        ref = z["native"][0,0]
    require(first.pop("key").tolist()==[seed,t],"different reference episode")
    pred = predict(model,task,prompt,seed,t,**first)
    np.testing.assert_allclose(pred,ref,rtol=.01,atol=.02)
    send(ch,target=pred)
    last = None
    count = 0
    while True:
        packet = receive(ch)
        if not packet:
            break
        seed,t = map(int,packet.pop("key"))
        require(valid_request(root,task,seed,t),"not a development request")
        require((t==0 and seed==(SEEDS[0] if last is None else last[0]+1))
                or (last is not None and (seed,t)==(last[0],last[1]+PREFIX)),"nonsequential policy call")
        last = seed,t
        send(ch,target=predict(model,task,prompt,seed,t,**packet))
        count += 1
    send(ch,replans=count)
    print("COMPLETED",task,count,flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--task",choices=TASKS,required=True)
    a = p.parse_args()
    torch.set_num_threads(3)
    serve(a.root,a.task)
