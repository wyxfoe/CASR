"""Causal TacMind feature cache and the identical online preprocessing path."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

from action_diagnostics import save_json
from fetch_tacmind import digest as file_sha
from openvitac_fm import ROOT, condition, digest, sha

sys.path.insert(0, str(ROOT))
from tacloop.datasets.tacmind import CAMERAS, TACTILE, TacMindDataset
from tacloop.splits import split_names

TASKS = ("precision/04", "dynamic/00", "recog/03", "recog/07")
MODES = ("vision", "parallel", "query", "hybrid")
H = 16
HISTORY = 32
OFFSETS = (-6,-4,-2,0)
VIEWS = ("full", "single", "repeat", "shuffle")


def require(value, message):
    if not value:
        raise ValueError(message)


def frames(t, view="full"):
    """Single uses one distinct image as one tubelet. Shuffle preserves the current image."""
    offsets = {"full":OFFSETS, "single":(0,0), "repeat":(0,0,0,0), "shuffle":(-4,-2,-6,0)}
    return np.maximum(np.asarray(t)[...,None] + offsets[view], 0)


def history(t, count=HISTORY):
    return np.maximum(np.asarray(t)[...,None] + np.arange(1-count,1),0)


def windows(state, action):
    """The observation immediately precedes target[t]. Left padding uses observation 0."""
    n = len(state)
    require(state.shape == (n,9) and action.shape == (n,8) and n>=H, "invalid episode")
    t = np.arange(n-H+1)
    x = condition(state[history(t,9)])
    return x, action[t[:,None]+np.arange(H)]


def camera_image(x):
    import cv2
    return cv2.resize(x,(256,256),interpolation=cv2.INTER_AREA)


def tactile_image(x):
    import cv2
    return cv2.resize(cv2.cvtColor(x,cv2.COLOR_RGB2GRAY),(16,28),interpolation=cv2.INTER_AREA)


def check_catalog(root,task):
    folder = root/'hdf5'/task
    v = json.loads((folder/'verified.json').read_text())
    require(v['task']==task and v['action_offset']==0 and v['spec']['fps']==20
            and sha(folder/'collection.json') == v['catalog_sha256'], 'bad collection')
    names = [n for group in v['split'].values() for n in group]
    expected = dict(zip(('train','val','test'),map(sorted,split_names(names,seed=0))))
    require(len(set(names))==len(names)==100 and expected==v['split']
            and digest(expected)==v['split_sha256'], 'invalid split')
    return v


def jepa_sha():
    from tacloop.video_memory import JEPA_DIR
    snaps = list((Path(JEPA_DIR)/'snapshots').iterdir())
    require(len(snaps)==1, "expected one V-JEPA snapshot")
    return {key:file_sha(snaps[0]/key) for key in ('config.json','model.safetensors')}


def encoders(tok, dev):
    from scripts.train_policy import FrozenTactileTokenizer
    from tacloop.video_memory import VideoMemory
    torch.manual_seed(0)
    vm = VideoMemory(t_slots=2).to(dev).eval()
    ae = FrozenTactileTokenizer(torch.load(tok,map_location='cpu',weights_only=True)).to(dev)
    require(ae.no_vq,'expected continuous AE')
    return vm,ae


def calibrate(ae, rest, scale):
    require(np.isfinite(rest).all() and np.isfinite(scale) and scale>0, "bad tactile reference")
    ae.rest.copy_(torch.as_tensor(rest, device=ae.rest.device).reshape(1,2,1,1,28,16))
    ae.scale = float(scale)


def visual_tokens(vm, rgb, index):
    x = rgb[index].transpose(1,2).contiguous().float().div_(255)
    with torch.autocast('cuda',dtype=torch.bfloat16):
        return vm.encode_pooled(x).half()


def tactile_tokens(ae, touch, index):
    x = touch[index].transpose(1,2).contiguous()
    x = x.repeat_interleave(8,-1).repeat_interleave(8,-2).float().div_(255)
    return ae.encode_tactile(x).half()


def read_sensors(dataset, keys, name):
    process = camera_image if keys == CAMERAS else tactile_image
    from tacloop.datasets.tacmind import _h264_rows
    with dataset.open_episode(name) as ep:
        n = len(ep.demo['actions'])
        values = np.stack([np.stack([process(x) for x in _h264_rows(ep.demo['obs'][k],slice(0,n))])
                           for k in keys],axis=1)
        if keys == TACTILE:
            return values
        return values, ep.proprio(slice(0,n)), ep.action(slice(0,n))


def stream(pool, func, names):
    """Bound uncompressed frame residency even on long recordings."""
    queue = []
    for name in names:
        queue.append(pool.submit(func,name))
        if len(queue)==3:
            yield queue.pop(0).result()
    for f in queue:
        yield f.result()


def load_spec(cache,task):
    source = cache/task
    manifest = json.loads((source/'complete.json').read_text())
    require(manifest['task']==task and manifest['source']==sha(__file__), "incompatible feature source")
    for f,h in manifest["files"].items():
        require(file_sha(source/f)==h, f"modified {source/f}")
    return manifest


@torch.inference_mode()
def extract(root, task, cache, tok, batch, dev):
    start = time.monotonic()
    table = check_catalog(root,task)
    out = cache/task
    if (out/'complete.json').is_file():
        old = load_spec(cache,task)
        require(old['catalog']==sha(root/'hdf5'/task/'verified.json')
                and old['ae']==sha(tok) and old['jepa']==jepa_sha(), 'changed encoders or data')
        return
    ds = TacMindDataset(root/'hdf5'/task/'episodes',cam_size=None)
    splits = table['split']
    require(all(list(ds.episode_splits()[k])==v for k,v in splits.items()),'changed split')
    tr = splits['train']
    names = tr + splits['val']
    # Full video is dense. Diagnostic clips are needed only on validation.
    vm,ae = encoders(tok, dev)
    config = dict(task=task, source=sha(__file__), catalog=sha(root/'hdf5'/task/'verified.json'),
                  split_sha256=table['split_sha256'], jepa=jepa_sha(), ae=sha(tok),
                  spec=table['spec'], names=names, horizon=H, history=HISTORY,
                  ntrain=len(tr), offsets=list(OFFSETS), action_offset=0, views=list(VIEWS),
                  encoding={p:sha(ROOT/p) for p in ('scripts/train_policy.py','tacloop/video_memory.py',
                             'tacloop/datasets/tacmind.py','scripts/openvitac_fm.py')})
    out.mkdir(exist_ok=True,parents=True)
    if (out/'plan.json').exists():
        require(json.loads((out/'plan.json').read_text())==config, "stale partial cache")
    else:
        save_json(out/'plan.json',config)
    files = {}
    with ThreadPoolExecutor(max_workers=3) as pool:
        raw = list(stream(pool,partial(read_sensors,ds,TACTILE),names))
        train = np.concatenate(raw[:len(tr)]).astype('f')/255
        rest = train.mean(0,dtype='d').astype('f')
        scale = max(float((train-rest).std()),1e-5)
        calibrate(ae,rest,scale)
        if not (out/'sensor.npz').exists():
            np.savez(out/'sensor.npz',rest=rest,scale=scale)
        with np.load(out/'sensor.npz') as ref:
            np.testing.assert_array_equal(rest,ref['rest'])
            require(float(ref['scale'])==scale,"changed scale")
        files["sensor.npz"] = sha(out/'sensor.npz')
        print("calibrated",task,scale,flush=True)
        read = stream(pool,partial(read_sensors,ds,CAMERAS),names)
        for i,(cam,q,u) in enumerate(read):
            episode = names[i]
            dest = out/f"{int(episode.split('/')[-1])}.npz"
            if not dest.exists():
                c,y = windows(q,u)
                rgb = torch.as_tensor(cam,device=dev).permute(0,1,4,2,3)
                touch = torch.as_tensor(raw[i],device=dev)
                payload = dict(cond=c,y=y)
                groups = [np.arange(j,min(j+batch,len(c))) for j in range(0,len(c),batch)]
                for v in VIEWS if i>=len(tr) else ('full',):
                    payload[v] = np.concatenate([visual_tokens(vm,rgb,frames(t,v)).cpu().numpy()
                                                 for t in groups])
                payload['touch'] = np.concatenate([tactile_tokens(ae,touch,history(t)).cpu().numpy()
                                                   for t in groups])
                require(all(np.isfinite(x).all() for x in payload.values()),'non-finite feature')
                tmp = dest.with_suffix('.pending.npz')
                np.savez(tmp,**payload)
                tmp.replace(dest)
            files[dest.name] = file_sha(dest)
            if (i+1)%10==0 or i==0:
                print(task,i+1,"episodes in",round(time.monotonic()-start,1),"s",flush=True)
    save_json(out/'complete.json',dict(**config,files=files,seconds=time.monotonic()-start))
    print("COMPLETE",task,len(names),flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',required=True,type=Path)
    p.add_argument('--task',choices=TASKS,required=True)
    p.add_argument('--cache',required=True,type=Path)
    p.add_argument('--tok',type=Path,default=ROOT/'runs/tactile_ae_v3.pt')
    p.add_argument('--batch',type=int,default=24)
    p.add_argument('--deps',type=Path,nargs="*",default=[])
    args=p.parse_args()
    sys.path[:0] = [str(x.resolve()) for x in args.deps]
    import cv2
    import hdf5plugin
    torch.set_num_threads(3)
    cv2.setNumThreads(1)
    extract(args.root,args.task,args.cache,args.tok,args.batch,torch.device("cuda:0"))
