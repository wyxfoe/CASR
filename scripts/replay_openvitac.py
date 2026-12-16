"""Offline free-running trajectory rollout with no access to future sensor streams."""
import argparse
from pathlib import Path
import json

import numpy as np
import torch

from openvitac_fm import (TASKS, HORIZON, LAGS, build, condition, digest, load_data,
                          sample, sha, source_hashes, split_episodes)


def initial_windows(data, names, horizon, stride=8):
    starts, targets, ids = [], [], []
    for name in names:
        q = data[name]
        t = np.arange(0,len(q)-horizon,stride)
        h = q[np.maximum(t[:,None]+np.arange(-max(LAGS),1),0)]
        starts.append(h)
        targets.append(q[t[:,None]+np.arange(1,horizon+1)])
        ids.append(np.stack([np.full_like(t,int(name.split('_')[-1])),t],axis=1))
    return tuple(map(np.concatenate, (starts,targets,ids)))


def rollout(history, horizon, execute, predict):
    """Pass only initial measurements and generated states to the predictor."""
    if not 0 < execute <= HORIZON or horizon <= 0:
        raise ValueError("invalid replay timing")
    h = history.copy()
    chunks = []
    for t in range(0, horizon, execute):
        p = predict(condition(h))
        current = p[:,:min(execute,horizon-t)]
        if not np.isfinite(current).all():
            raise ValueError('non-finite rollout')
        h = np.concatenate((h,current),axis=1)[:,-max(LAGS)-1:]
        chunks.append(current)
    return np.concatenate(chunks,axis=1)


def summarize(preds, truth, group):
    report = {'windows':int(group.sum())}
    for k, p in preds.items():
        err = np.square(p[:,group].astype('d')-truth[None,group])
        stats = {}
        for j, part in [('joint', slice(0,7)), ('gripper',slice(7,8))]:
            curve = np.sqrt(err[...,part].mean((0,1,3)))
            stats[j] = dict(t8=float(curve[7]),t16=float(curve[15]),t32=float(curve[31]),
                            t48=float(curve[47]),chunk=float(np.sqrt(np.mean(curve**2))),
                            curve=curve.tolist())
        report[k] = stats
    return report


@torch.inference_mode()
def run(root, task, output, device, draws):
    code = dict(zip(TASKS, ('pd','hc','wc')))[task]
    d = root/f'{code}_full_abs'
    ck = torch.load(d/'policy.pt',map_location='cpu',weights_only=True)
    completed = json.loads((d/'completed.json').read_text())
    m = json.loads((d/'manifest.json').read_text())
    if sha(d/'policy.pt') != completed['checkpoint_sha256']:
        raise ValueError('checkpoint mismatch')
    if ck['config']['task'] != task or ck['input_dim'] != 32:
        raise ValueError('offline replay supports only matching state-only checkpoints')
    for path, hash_ in source_hashes().items():
        if hash_ != ck['code'][path]:
            raise ValueError('mismatched FM implementation')
    data, hashes = load_data(root/'data',task)
    split = split_episodes(data)
    if digest(split) != ck['split_sha256'] or digest(hashes) != m['data_sha256']:
        raise ValueError('dataset mismatch')
    net = build(ck['input_dim'],ck['config']['width'])
    net.load_state_dict(ck['state_dict'],strict=True)
    net.eval().to(device)
    ns = {k:v.to(device) for k,v in ck['norm'].items()}
    length = 48
    start, target, ids = initial_windows(data,split['val'],length)
    values = []
    for seed in range(draws):
        generator = torch.Generator(device=device).manual_seed(seed)
        def predict(c):
            z = torch.randn(len(c),HORIZON,8,device=device,generator=generator)
            x = (torch.as_tensor(c,device=device)-ns['cm'])/ns['cs']
            block = sample(net,x,z,ck['config']['nfe'])
            return (block*ns['ys']+ns['ym']).cpu().numpy()
        values.append(rollout(start,length,8,predict))
    preds = np.stack(values)
    first = start[:,-1:,:]
    velocity = (first-start[:,-5:-4,:])/4
    methods = dict(fm=preds, hold=np.repeat(first,length,axis=1)[None],
                   linear4=(first+velocity*np.arange(1,length+1)[None,:,None])[None])
    result = dict(task=task, checkpoint=completed['checkpoint_sha256'], draws=draws,
                  horizon=length, execute=8, anchor_stride=8, split='val',
                  episodes=len(split['val']), all=summarize(methods,target,np.ones(len(ids),bool)))
    if task=='pull_drawer':
        mask = (first[:,0,7] < .25) & (np.abs(velocity[:,0,7]*4) < .02)
        result['grasp_proxy'] = summarize(methods,target,mask)
    with (output/f'{code}.npz').open('xb') as f:
        np.savez_compressed(f,ids=ids,history=start,target=target,pred=preds)
    with (output/f'{code}.json').open('x') as f:
        json.dump(result,f,indent=2,allow_nan=False)
    for group in ['all','grasp_proxy']:
        if group in result:
            print(task,group,result[group]['windows'],{k: {t:round(result[group][k]['joint'][t],6)
                  for t in ['t16','t32','t48','chunk']} for k in methods},flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--draws',type=int,default=4)
    p.add_argument('--device',default='cuda:0')
    a = p.parse_args()
    a.out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('high')
    for name in TASKS:
        run(a.root,name,a.out,a.device,a.draws)
