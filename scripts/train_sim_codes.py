"""Task-balanced FM-DiT policies with different frozen tactile representations."""
import argparse
import gc
from itertools import combinations
import json
import math
from pathlib import Path
import random
import subprocess
import time

import numpy as np
import torch

from action_diagnostics import save_arrays, save_json
from openvitac_fm import (ROOT, TASKS, baselines, digest, load_data, loss, sample, scores,
                          sha, split_episodes, statistics, windows)
from openvitac_readout import build_readout, load_tokens
from sim_touch_codes import SEEDS, check, expand_tokens, source_lock, token_positions
from train_casr_crossed import bind, sources
from scripts.eval_policy import window_seed

DRAWS = 4
MIDPOINT = 10
PER_TASK = 48
STEPS = 8000
SERIES = ("joint", "single", "pairs", "controls", "direct", "separate")


def designs(series):
    """Order triples and endpoints first. Fully independent before task sharing."""
    for track in series:
        for seed in SEEDS:
            if track in ('single','pairs','joint','separate'):
                size = dict(single=1,pairs=2,joint=3,separate=1)[track]
                for tasks in combinations(TASKS, size):
                    enc = tasks[0] if track=='separate' else 'shared'
                    for view in ('ae','vq'):
                        yield tasks,enc,'query',view,seed
            elif track=='controls':
                for mode,view in [('vision','none'),('query','reference'),('query','post'),('query','pre')]:
                    yield TASKS,'shared',mode,view,seed
            elif track=='direct':
                for view in ('ae','vq','reference','pre','post'):
                    yield TASKS,'shared','parallel',view,seed
            else:
                raise ValueError(track)


def tag(tasks, enc, mode, view):
    return ''.join(str(TASKS.index(t)) for t in tasks)+'_'+enc+'_'+mode+'_'+view


def base_data(root, task):
    data, hashes = load_data(root/'data',task)
    split = split_episodes(data)
    cache = root/'cache_v1'/task
    meta = json.loads((cache/'complete.json').read_text())
    if (meta['split']!=digest(split) or meta['data']!=digest(hashes)
            or meta['ae']!=sha(ROOT/'runs/tactile_ae_v3.pt') or meta['stride']!=4):
        raise ValueError('unexpected reference cache')
    names = split['train']+split['val']
    cond,y,ids = windows(data,names)
    nt = sum(len(data[t])-16 for t in split['train'])
    features = digest([sha(cache/f'{n}.npz') for n in names])
    metadata = dict(data=meta['data'],split=meta['split'],cache=sha(cache/'complete.json'),
                    features=features,sensor=sha(cache/'sensor.npz'),ntrain=nt,nval=len(y)-nt)
    return dict(task=task, cache=cache, hashes=hashes, split=split, metadata=metadata,
                cond=cond,target=y,ids=ids,nt=nt,stats=statistics(cond[:nt],y[:nt]))


def augment(c, task):
    onehot = torch.eye(len(TASKS), device=c.device)[TASKS.index(task)]
    return torch.cat([c,onehot.expand(len(c),-1)],1)


def to_device(b, dev):
    task, nt = b['task'], b['nt']
    video,reference,locate = load_tokens(b['cache'],task,b['split'],b['hashes'],dev)
    norm = {k:torch.as_tensor(v,device=dev) for k,v in b['stats'].items()}
    c = (torch.as_tensor(b['cond'],device=dev)-norm['cm'])/norm['cs']
    y = (torch.as_tensor(b['target'][:nt],device=dev)-norm['ym'])/norm['ys']
    donor = torch.cat([torch.cdist(a,c[:nt],compute_mode='donot_use_mm_for_euclid_dist').argmin(1)
                       for a in c[nt:].split(256)])
    noise = torch.stack([torch.stack([torch.randn(16,8,generator=torch.Generator().manual_seed(
        window_seed(d,(task,int(e),int(t)),'sample'))) for e,t in b['ids'][nt:]]) for d in range(DRAWS)])
    b.update(video=video,reference=reference,lut=locate(b['ids']),norm=norm,
             c=augment(c,task),y=y,donor=donor,noise=noise.to(dev))


def ensure_validation(folder, b):
    nt = b['nt']
    arrays = dict(ids=b['ids'][nt:],target=b['target'][nt:],
                  donor=b['ids'][b['donor'].cpu().numpy()],**baselines(b['cond'][nt:]))
    folder.mkdir(parents=True,exist_ok=True)
    path = folder/(b['task']+'.npz')
    if path.exists():
        with np.load(path,allow_pickle=False) as ref:
            for k,a in arrays.items():
                np.testing.assert_array_equal(ref[k],a)
    else:
        save_arrays(path,**arrays)
    b['validation_sha256'] = sha(path)


def enc_folder(dir, enc, seed):
    return dir/'encoders'/enc/f's{seed}'


def load_view(dir, b, enc, seed, view, pos):
    if view=='reference':
        b['touch'] = b['reference'][b['lut'][:,1]]
    elif view=='none':
        b['touch'] = b['reference'].new_zeros(1,16,512).expand(len(b['c']),-1,-1)
    else:
        prefix = 'ae' if view in ('ae','post') else 'vq'
        path = enc_folder(dir,enc,seed)/f"{b['task']}_{prefix}.npz"
        with np.load(path,allow_pickle=False) as z:
            np.testing.assert_array_equal(z['ids'],b['ids'])
            b['touch'] = expand_tokens(torch.as_tensor(z[view],device=pos.device),pos).half()


def protocol(dir, banks, tasks, enc, mode, view, seed, lock):
    cfg = dict(tasks=list(tasks),encoder=enc,mode=mode,view=view,seed=seed,site='block1',
               per_task_batch=PER_TASK,steps=STEPS,midpoint=MIDPOINT,draws=DRAWS,lr=2e-4,
               target='future measured state +1..+16',dim=35)
    meta = {t:dict(**banks[t]['metadata'],validation=banks[t]['validation_sha256']) for t in tasks}
    enc_sha = None
    if view not in ('reference','none'):
        folder = enc_folder(dir,enc,seed)
        stamp = json.loads((folder/'completed.json').read_text())
        plan = stamp['plan']
        if plan['sources']!=source_lock() or plan['seed']!=seed:
            raise ValueError('unexpected encoder')
        for t,v in meta.items():
            if any(v[k]!=plan['data'][t][k] for k in ('data','split','sensor','ntrain','nval')):
                raise ValueError('unpaired encoder and policy')
        enc_sha = sha(folder/'completed.json')
    return dict(config=cfg,config_sha256=digest(cfg),source_sha256=lock,seed=seed,encoder_sha256=enc_sha,
                data=meta,split_sha256=digest({t:m['split'] for t,m in meta.items()}),
                sampling='seed + 100*task + 1000/2000/3000 for index/noise/time. Per task and seed paired.',
                inference='window_seed(draw,(task,episode,t),sample). Train donor nearest by same-task state history.')


def locks():
    return {**sources(),**source_lock(),**{k:sha(ROOT/k) for k in
            ['scripts/train_sim_codes.py','scripts/eval_policy.py','scripts/action_diagnostics.py']}}


def verify(out,plan):
    record = json.loads((out/'manifest.json').read_text())
    if any(record[k]!=v for k,v in plan.items()):
        raise ValueError(f'unexpected run at {out}')
    complete = json.loads((out/'completed.json').read_text())
    expected = {'manifest.json','policy.pt','progress.jsonl','eval_val.json','metrics_dim.json'}
    expected.update(t+'.npz' for t in plan['config']['tasks'])
    if set(complete['sha256']) != expected:
        raise ValueError('missing artifact')
    for f,h in complete['sha256'].items():
        if sha(out/f)!=h:
            raise ValueError(f'mutated {out/f}')
    if json.loads((out/'progress.jsonl').read_text().splitlines()[-1])['step']!=STEPS:
        raise ValueError('incomplete fit')
    return record,complete


def streams(task, seed,dev):
    return [torch.Generator(device=dev).manual_seed(seed+100*TASKS.index(task)+k)
            for k in (1000,2000,3000)]


def minibatch(b, rng, dev):
    i = torch.randint(b['nt'],(PER_TASK,),generator=rng[0],device=dev)
    z = torch.randn(PER_TASK,16,8,generator=rng[1],device=dev)
    t = torch.rand(PER_TASK,generator=rng[2],device=dev)
    return b['c'][i], b['y'][i], b['touch'][i], b['video'][b['lut'][i,0]], z, t


def cases(mode):
    return ['native','video'] + ([] if mode=='vision' else ['touch'])


@torch.inference_mode()
def evaluate(model, data, mode, out):
    model.eval()
    stats = {}
    for task,b in data.items():
        nt = b['nt']
        norm = b['norm']
        predictions = {}
        stats[task] = {}
        for case in cases(mode):
            chunks = []
            for i in torch.arange(nt,len(b['c']),device=b['c'].device).split(256):
                donor = b['donor'][i-nt]
                video = b['video'][b['lut'][donor if case=='video' else i,0]]
                z = b['touch'][donor if case=='touch' else i]
                velocity = bind(model,'block1',z.float(),model['memory'].project(video.float()))
                draws = torch.stack([sample(velocity,b['c'][i],eps[i-nt],MIDPOINT) for eps in b['noise']])
                chunks.append((draws*norm['ys']+norm['ym']).cpu().numpy())
            pred = np.concatenate(chunks,axis=1)
            stats[task][case] = scores(pred,b['target'][nt:])
            predictions[case] = pred
        save_arrays(out/(task+'.npz'),ids=b['ids'][nt:],**predictions)
    save_json(out/'eval_val.json',stats)
    save_json(out/'metrics_dim.json',{t:{k:v['per_dim'] for k,v in x.items()} for t,x in stats.items()})
    return stats


def train(out, plan, data, dev):
    cfg,seed = plan['config'],plan['seed']
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    model = build_readout(cfg['mode'],35,dev)
    streams_by_task = {t:streams(t,seed,dev) for t in data}
    opt = torch.optim.AdamW(model.parameters(),lr=cfg['lr'],weight_decay=.01,fused=True)
    start = time.monotonic()
    rev = subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    out.mkdir(parents=True,exist_ok=False)
    save_json(out/'manifest.json',dict(**plan,git=rev,torch=str(torch.__version__),
              params=sum(p.numel() for p in model.parameters()),device=torch.cuda.get_device_name(dev)))
    print('TRAIN',out.name,flush=True)
    model.train()
    acc = torch.zeros((),device=dev)
    with (out/'progress.jsonl').open('x') as f:
        for step in range(1,STEPS+1):
            frac = max(0,(step-250)/(STEPS-250))
            opt.param_groups[0]['lr'] = cfg['lr']*min(1,step/250)*(.05+.95*(1+math.cos(math.pi*frac))/2)
            batch = [minibatch(b,streams_by_task[t],dev) for t,b in data.items()]
            c,y,z,v,eps,tau = (torch.cat(items) for items in zip(*batch))
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                vel = bind(model,'block1',z.float(),model['memory'].project(v.float()))
                val = loss(vel,c,y,eps,tau)
            val.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            opt.step()
            acc += val.detach()
            if step%1000==0:
                r = dict(step=step,loss=acc.item()/1000,seconds=time.monotonic()-start)
                print(json.dumps(r,allow_nan=False),file=f,flush=True)
                acc.zero_()
    with (out/'policy.pt').open('xb') as f:
        torch.save(dict(state_dict=model.state_dict(),normalization={
            t:{k:v.cpu() for k,v in b['norm'].items()} for t,b in data.items()},plan=plan),f)
    m = evaluate(model,data,cfg['mode'],out)
    files = {p.name:sha(p) for p in out.iterdir() if p.is_file()}
    save_json(out/'completed.json',dict(sha256=files,seconds=time.monotonic()-start))
    print('RESULT',out.name,{t:round(1000*q['native']['joint']['chunk'],3) for t,q in m.items()},
          round(time.monotonic()-start,1),flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--name',required=True)
    parser.add_argument('--series',choices=SERIES,nargs='+',default=SERIES)
    parser.add_argument('--seeds',choices=SEEDS,type=int,nargs='+',default=SEEDS)
    a = parser.parse_args()
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision('high')
    dev = torch.device('cuda:0')
    dir = a.root/a.name
    pos = token_positions(dev)
    banks = {t:base_data(a.root,t) for t in TASKS}
    for b in banks.values():
        to_device(b,dev)
        ensure_validation(dir/'validation',b)
    lock = locks()
    checked = set()
    for tasks,enc,mode,view,seed in designs(a.series):
        if seed not in a.seeds:
            continue
        if (enc,seed) not in checked:
            check(enc_folder(dir,enc,seed))
            checked.add((enc,seed))
        out = dir/'policies'/(tag(tasks,enc,mode,view)+f'_s{seed}')
        plan = protocol(dir,banks,tasks,enc,mode,view,seed,lock)
        if out.exists():
            verify(out,plan)
            print('VERIFIED',out.name,flush=True)
            continue
        data = {t:banks[t] for t in tasks}
        for b in data.values():
            load_view(dir,b,enc,seed,view,pos)
        train(out,plan,data,dev)
        for b in data.values():
            del b['touch']
        gc.collect()
        torch.cuda.empty_cache()
    print('COMPLETE',a.series,a.seeds,flush=True)


if __name__ == '__main__':
    main()
