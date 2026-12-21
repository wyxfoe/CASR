"""Recompute path interventions and compare against the paired Parallel policy."""
import argparse
from pathlib import Path

import numpy as np
import torch

from action_diagnostics import save_arrays,save_json
from casr_crossed_data import STEPS
from openvitac_fm import TASKS, sample
from openvitac_readout import build_readout
from report_casr_crossed import combine,crossed_interval
from report_codes_crossed import load_custom
from report_sim_codes import Paired,describe,errors,validate_refs
from sim_touch_codes import SEEDS,token_positions
from train_casr_crossed import bind
from train_codes_crossed import crossed_data,new_views,transfer_plan
from train_sim_codes import (MIDPOINT,base_data,load_view,locks,protocol,tag,to_device,verify)
from train_sim_paths import VIEWS,crossed_plan,joint_plan


@torch.inference_mode()
def replay(model,b,case):
    nt = b['nt']
    parts = []
    for i in torch.arange(nt,len(b['c']),device=b['c'].device).split(256):
        donor = b['donor'][i-nt]
        video = b['video'][b['lut'][i,0]]
        z = b['touch'][donor if case=='direct' else i].float()
        q = b['touch'][donor if case=='query' else i].float()
        v = bind(model,'block1',z,model['memory'].project(video.float()),query=q)
        draws = torch.stack([sample(v,b['c'][i],eps[i-nt],MIDPOINT) for eps in b['noise']])
        parts.append((draws*b['norm']['ys']+b['norm']['ym']).cpu().numpy())
    return np.concatenate(parts,axis=1)


def one_joint(dir,banks,view,seed,dev,out):
    pos = token_positions(dev)
    for b in banks.values():
        load_view(dir,b,'shared',seed,view,pos)
    path = dir/'paths'/'joint'/f'{view}_s{seed}'
    plan = joint_plan(dir,banks,view,seed)
    m,fit = verify(path,plan)
    ck = torch.load(path/'policy.pt',map_location='cpu',weights_only=True)
    if ck['plan']!=plan:
        raise ValueError('checkpoint mismatch')
    model = build_readout('hybrid',35,dev)
    model.load_state_dict(ck['state_dict'],strict=True)
    model.eval()
    torch.set_float32_matmul_precision('high')
    parallel = dir/'policies'/(tag(TASKS,'shared','parallel',view)+f'_s{seed}')
    ref,baseline = verify(parallel,protocol(dir,banks,TASKS,'shared','parallel',view,seed,locks()))
    if (ref['params'],ref['device'])!=(m['params'],m['device']):
        raise ValueError('capacity or device mismatch')
    values = {}
    for task,b in banks.items():
        for k,v in b['norm'].items():
            torch.testing.assert_close(ck['normalization'][task][k],v.cpu())
        with np.load(path/(task+'.npz')) as v, np.load(parallel/(task+'.npz')) as p:
            target = b['target'][b['nt']:]
            for f in (v,p):
                np.testing.assert_array_equal(f['ids'],b['ids'][b['nt']:])
            control = replay(model,b,'native')
            np.testing.assert_allclose(control,v['native'],atol=1e-6,rtol=1e-6)
            data = {'parallel':p['native'],'hybrid':v['native'],'both':v['touch'],'video':v['video']}
            changed = {k:replay(model,b,k) for k in ('query','direct')}
            save_arrays(out/f'{view}_{task}_s{seed}.npz',ids=v['ids'],**changed)
            for k,d in {**data,**changed}.items():
                values[task,k] = errors(d,target)
    return values,dict(parallel=baseline['sha256']['policy.pt'],hybrid=fit['sha256']['policy.pt'])


def joint(dir,banks,dev,out):
    pairs = Paired({t:b['ids'][b['nt']:,0] for t,b in banks.items()})
    results = {}
    for view in VIEWS:
        r = [one_joint(dir,banks,view,s,dev,out) for s in SEEDS]
        pooled = {(t,k):pairs.rmse(t,np.stack([v[t,k] for v,_ in r])) for t,k in r[0][0]}
        keys = ('parallel','hybrid','query','direct','both','video')
        for k in keys:
            pooled['macro',k] = np.mean([pooled[t,k] for t in TASKS],0)
        stats = {}
        for task in (*TASKS,'macro'):
            stats[task] = {k:describe(pooled[task,k]) for k in keys}
            stats[task]['hybrid_minus_parallel'] = describe(pooled[task,'hybrid']-pooled[task,'parallel'])
            for k in keys[2:]:
                stats[task][k+'_minus_hybrid'] = describe(pooled[task,k]-pooled[task,'hybrid'])
        results[view] = dict(scores=stats,weights=[w for _,w in r])
        print('JOINT',view,{k:round(x['joint_mrad']['mean'],4) for k,x in stats['macro'].items()},flush=True)
    return results


def crossed(root,dir,dev):
    cache,spec,bank,raw = crossed_data(root/'crossed/weight_v1')
    packs = {s:new_views(dir,s,bank,raw,spec,dev)[0] for s in SEEDS}
    target = bank['target'][spec['ntrain']:]
    result,err = {},{}
    for view in ('vision',*VIEWS):
        for mode in (('vision',) if view=='vision' else ('hybrid','parallel')):
            runs,models = [],[]
            for s in SEEDS:
                if mode=='parallel':
                    path = dir/'crossed'/view/f'block1_parallel_s{s}'
                    plan = transfer_plan(dir,cache,spec,'block1',mode,s,view,packs[s][view])
                else:
                    path = dir/'paths'/'crossed'/f'{view}_s{s}'
                    plan = crossed_plan(dir,cache,spec,view,s,packs[s])
                data,m,weight = load_custom(path,plan,target)
                if m['params']!=23149577:
                    raise ValueError('capacity mismatch')
                if mode=='vision':
                    for k in ('query','residual','touch'):
                        np.testing.assert_array_equal(data['native'],data[k])
                runs.append(data)
                models.append(weight)
            rec,err[view,mode] = combine(runs,target[::STEPS])
            result[view+'_'+mode] = dict(scores=rec,weights=models)
            print('CROSSED',view,mode,round(rec['native']['rmse_mrad'],4),
                  {k:round(x['both_layouts']*72) for k,x in rec.items()},flush=True)
        if view!='vision':
            result[view+'_hybrid_minus_parallel'] = crossed_interval(err[view,'hybrid']-err[view,'parallel'])
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--name',required=True)
    p.add_argument('--out',type=Path,required=True)
    a = p.parse_args()
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision('high')
    dev = torch.device('cuda:0')
    torch.cuda.set_device(dev)
    dir = a.root/a.name
    banks = {t:base_data(a.root,t) for t in TASKS}
    validate_refs(dir,banks)
    for b in banks.values():
        to_device(b,dev)
    cross = crossed(a.root,dir,dev)
    (a.out/'predictions').mkdir(parents=True,exist_ok=False)
    values = joint(dir,banks,dev,a.out/'predictions')
    save_json(a.out/'summary.json',dict(shared=values,crossed=cross,
        shared_units='RMSE and difference in RMSE, mrad and gripper fraction',
        crossed_units='first expert command chunk in mrad. Swap penalties in mrad^2.',
        bootstrap='paired seed x episode for released data, seed x geometry for crossed, descriptive only'))
    print('COMPLETE',a.out,flush=True)


if __name__=='__main__':
    main()
