"""Matched, single-task TacMind development runs on the original four-block FM-DiT."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import random
import subprocess
import time

import numpy as np
import torch

from action_diagnostics import save_arrays, save_json
from openvitac_fm import ROOT, digest, loss, sample, scores, sha, statistics
from openvitac_readout import bind_velocity, build_readout
from tacmind_features import H, MODES, TASKS, VIEWS, check_catalog, load_spec, require
from train_casr_crossed import bind, sources
from scripts.eval_policy import window_seed

DRAWS = 4
MIDPOINT = 10
BATCH = 128


def versions():
    files = ['train_tacmind','tacmind_features','eval_policy','action_diagnostics','train_casr_crossed',
             'eval_openvitac_retrieval','openvitac_fm']
    return {**sources(), **{f'scripts/{k}.py':sha(ROOT/'scripts'/(k+'.py')) for k in files}}


def noise(draw, task, episode, t):
    seed = window_seed(draw, (task,int(episode),int(t)), 'sample')
    return torch.randn(H,8,generator=torch.Generator().manual_seed(seed))


def project(memory, v):
    """A single distinct image yields one temporal slot per camera, in the newest position."""
    if v.shape[1:] == (64,1024):
        return memory.project(v.float())
    require(v.shape[1:] == (32,1024), "unexpected token count")
    repeated = v.reshape(len(v),2,1,16,1024).expand(-1,-1,2,-1,-1).reshape(len(v),64,1024)
    return memory.project(repeated.float()).reshape(len(v),2,2,16,-1)[:,:,1].reshape(len(v),32,-1)


def controls(c,y,nt):
    """Same observed joint history as the policy, no contacts or expert commands."""
    state = c[nt:,:9]
    hold = np.column_stack((state[:,:7], np.clip(state[:,7:].mean(1)*50-1,-1,1)))
    norm = statistics(c[:nt],y[:nt])
    x = (c.astype('d')-norm["cm"])/norm["cs"]
    x = np.column_stack((x, np.ones(len(x))))
    reg = np.eye(x.shape[-1])
    reg[-1,-1] = 0
    coef = np.linalg.solve(x[:nt].T@x[:nt]+reg, x[:nt].T@y[:nt].reshape(nt,-1))
    return dict(hold_state=hold[:,None].repeat(H,axis=1), ridge=(x[nt:]@coef).reshape(-1,H,8).astype('f'))


def load_bank(cache,root,task,dev):
    v = check_catalog(root,task)
    d = cache/task
    spec = load_spec(cache,task)
    require(spec['catalog']==sha(root/'hdf5'/task/'verified.json') and spec['split_sha256']==v['split_sha256']
            and spec['names']==v['split']['train']+v['split']['val'] and spec['ntrain']==len(v['split']['train'])
            and spec['action_offset']==0 and spec['horizon']==H, 'data mismatch')
    for p,h in spec['encoding'].items():
        require(sha(ROOT/p)==h, f"encoder mismatch {p}")
    arrays = {k:[] for k in ['cond','y','touch',*VIEWS]}
    ids = []
    nt = 0
    for i,episode in enumerate(spec["names"]):
        seed = int(episode.split('/')[-1])
        with np.load(d/f'{seed}.npz') as a:
            count = len(a['cond'])
            if i<spec['ntrain']:
                nt += count
            ids.append(np.column_stack((np.full(count,seed),np.arange(count))))
            for key in arrays:
                if i < spec["ntrain"] and key in VIEWS[1:]:
                    continue
                raw = a[key]
                require(len(raw)==count and np.isfinite(raw).all(), "invalid cache file")
                arrays[key].append(raw)
    ids = np.concatenate(ids)
    cond,y = (np.concatenate(arrays.pop(k)) for k in ['cond','y'])
    norm = {k:torch.from_numpy(v).to(dev) for k,v in statistics(cond[:nt],y[:nt]).items()}
    data = {k:torch.from_numpy(np.concatenate(group)).to(dev) for k,group in arrays.items()}
    c = (torch.from_numpy(cond).to(dev)-norm['cm'])/norm['cs']
    target = (torch.as_tensor(y[:nt],device=dev)-norm['ym'])/norm['ys']
    # Nearest observed state-history donor in the training partition only.
    donors = torch.cat([torch.cdist(q,c[:nt]).argmin(1) for q in c[nt:].split(128)])
    z = torch.stack([torch.stack([noise(k,task,e,t) for e,t in ids[nt:]]) for k in range(DRAWS)]).to(dev)
    reference = dict(ids=ids[nt:], donors=ids[donors.cpu().numpy()], target=y[nt:], **controls(cond,y,nt))
    return dict(**data,c=c,target=target,nt=nt,donor=donors,ref=reference,norm=norm,z=z)


def cases(mode):
    common = ['native','single','repeat','shuffle','video']
    if mode != 'vision':
        common += ['touch']
    if mode == 'hybrid':
        common += ['query_only','direct_only']
    return common


def readout(model, touch, video, query=None):
    mem = project(model['memory'],video)
    if 'casr' not in model:
        require(query is None, "loop control only supports full tactile input")
        return bind_velocity(model,touch,mem)
    return bind(model,'block1',touch,mem,query=query)


def velocity(model, bank, ix, case):
    local = ix-bank['nt']
    matched = bank['donor'][local]
    v = (bank[case][local] if case in VIEWS[1:] else
         bank['full'][matched if case=='video' else ix])
    z = bank['touch']
    residual = z[matched if case in ('touch','direct_only') else ix].float()
    query = None
    if case in ('query_only','direct_only'):
        query = z[matched if case=='query_only' else ix].float()
    return readout(model,residual,v,query=query)


@torch.inference_mode()
def evaluate(model, mode, bank, out, view):
    model.eval()
    c,nt,norm = bank['c'],bank['nt'],bank['norm']
    target = bank['ref']['target']
    metrics = {k:scores(bank['ref'][k],target) for k in ('hold_state','ridge')}
    predictions = {}
    for case in cases(mode) if view == 'full' else [view]:
        chunks = []
        for ix in torch.arange(nt,len(c),device=c.device).split(192):
            flow = velocity(model,bank,ix,case)
            draws = torch.stack([sample(flow,c[ix],eps[ix-nt],MIDPOINT) for eps in bank['z']])
            chunks.append((draws*norm['ys']+norm['ym']).cpu().numpy())
        pred = predictions[case] = np.concatenate(chunks,axis=1)
        metrics[case] = scores(pred,target)
    save_arrays(out/'val.npz', **bank['ref'], **predictions)
    save_json(out/'eval_val.json',metrics)
    save_json(out/'metrics_dim.json',{k:v['per_dim'] for k,v in metrics.items()})
    return {k:round(v['joint']['chunk']*1000,3) for k,v in metrics.items()}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--cache',type=Path,required=True)
    p.add_argument('--task',choices=TASKS,required=True)
    p.add_argument('--mode',choices=(*MODES,"loop"),required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--seed',type=int,default=0)
    p.add_argument('--seeds',type=int,nargs='+')
    p.add_argument('--views',choices=VIEWS,nargs='+',default=['full'])
    p.add_argument('--steps',type=int,default=8000)
    a = p.parse_args()
    if a.steps < 500 or a.steps % 500:
        p.error('expected positive multiples of 500 steps')
    dev = torch.device('cuda:0')
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision('high')
    b = load_bank(a.cache,a.root,a.task,dev)
    for view in a.views:
        if view != 'full':
            from tacmind_history import training_view
            b['train_video'] = training_view(a.root,a.task,view,b,a.cache,dev)
        else:
            b['train_video'] = b['full']
        for seed in a.seeds or [a.seed]:
            a.seed = seed
            train_one(a,b,dev,view)
        del b['train_video']


def train_one(a,b,dev,view,*,tactile_ae=None):
    out = a.out/a.task/f"{a.mode}_s{a.seed}"
    if view != 'full':
        out = a.out/view/a.task/f"{a.mode}_s{a.seed}"
    require(not out.exists(),f"output exists {out}")
    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    model = build_readout(a.mode,36,dev)
    rev = os.environ.get("CASR_GIT_REVISION") or subprocess.check_output(
        ['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    cfg = dict(task=a.task,mode=a.mode,seed=a.seed,steps=a.steps,lr=2e-4,batch=BATCH,
               objective="flow matching", target="physical commands at t through t+15",
               condition_dim=36,site="block1",axis="7 arm joints and continuous gripper",
               horizon=H,action_offset=0,draws=DRAWS,midpoint=MIDPOINT,history=32,
               execution=4,clipping="official simulator only",train_view=view)
    if a.mode == 'loop':
        cfg['site'] = 'loop_fixed'
    if tactile_ae is not None:
        require(view=="full" and tactile_ae["fitted_on"]==a.task and tactile_ae["seed"]==a.seed,
                "unpaired M04 fit")
        cfg["tactile_ae"] = tactile_ae
    if view != 'full':
        cfg['history_sha256'] = [sha(a.root/'temporal_v1'/a.task/f'shard{i}'/'complete.json') for i in (0,1)]
    plan = dict(config=cfg,config_sha256=digest(cfg),git=rev,source_sha256=versions(),seed=a.seed,
                split_sha256=check_catalog(a.root,a.task)['split_sha256'],
                cache_sha256=sha(a.cache/a.task/'complete.json'),params=sum(p.numel() for p in model.parameters()),
                device=torch.cuda.get_device_name(dev),torch=str(torch.__version__),train=b['nt'],
                val=len(b['ref']['ids']),sampling="train indices, Gaussian noise, tau use seed + 1000,2000,3000",
                inference="window_seed(draw,(task,episode,t),sample); same 4 draws for all conditions")
    out.mkdir(exist_ok=False,parents=True)
    save_json(out/'manifest.json',plan)
    opt = torch.optim.AdamW(model.parameters(),lr=cfg['lr'],weight_decay=.01,fused=True)
    rg = [torch.Generator(device=dev).manual_seed(a.seed+j) for j in (1000,2000,3000)]
    steps = a.steps
    start = time.monotonic()
    order = hashlib.sha256()
    model.train()
    acc = torch.zeros((),device=dev)
    print('TRAIN',out,plan['train'],plan['val'],plan['params'],flush=True)
    with (out/'progress.jsonl').open('x') as f:
        for step in range(1,steps+1):
            frac = max(0,(step-250)/(steps-250))
            opt.param_groups[0]['lr'] = cfg['lr']*min(1,step/250)*(.05+.95*(1+math.cos(math.pi*frac))/2)
            i = torch.randint(b['nt'],(BATCH,),generator=rg[0],device=dev)
            eps = torch.randn(BATCH,H,8,generator=rg[1],device=dev)
            tau = torch.rand(BATCH,generator=rg[2],device=dev)
            order.update(i.cpu().numpy().astype('<i8').tobytes())
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                v = readout(model,b['touch'][i].float(),b['train_video'][i])
                value = loss(v,b['c'][i],b['target'][i],eps,tau)
            value.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            opt.step()
            acc += value.detach()
            if step%500 == 0:
                row = dict(step=step,loss=acc.item()/500,seconds=round(time.monotonic()-start,2))
                print(json.dumps(row,allow_nan=False),file=f,flush=True)
                print(row,flush=True)
                acc.zero_()
    with (out/'policy.pt').open('xb') as f:
        torch.save(dict(state_dict=model.state_dict(),plan=plan,
                        normalization={k:v.cpu() for k,v in b['norm'].items()}),f)
    result = evaluate(model,a.mode,b,out,view)
    sums = {f.name:sha(f) for f in out.iterdir() if f.is_file()}
    save_json(out/'completed.json',dict(sha256=sums,order_sha256=order.hexdigest(),
                                       seconds=time.monotonic()-start))
    print("RESULT",out,result,flush=True)


if __name__ == '__main__':
    main()
