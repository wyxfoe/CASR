"""Transfer frozen simulation encoders to the factorial action-retrieval task.

Uses the exact SIM-12 training loop. No crossed command, class or layout label
is passed to the tactile encoder. Only the original train calibration is used.
"""
import argparse
import gc
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from action_diagnostics import save_json
from casr_crossed_data import STEPS, calibrate, load_groups, read_features
from openvitac_fm import ROOT, TASKS, digest, sha
from sim_touch_codes import (SEEDS, VIEWS, check, code_stats, encode, expand_tokens,
                             make_model, source_lock, token_positions)
from train_casr_crossed import train, trial_plan

READOUTS = (('block1','query'),('block1','parallel'),('loop_refresh','query'),('loop_fixed','query'))


def crossed_data(root):
    cache = root/'models'/'factorial'/'cache'
    spec, bank = read_features(cache, False)
    (_, c, y, raw), status, checksums = load_groups(root,spec['groups'])
    if status!=spec['video'] or checksums!=spec['data']:
        raise ValueError('crossed raw observations differ from SIM-12')
    np.testing.assert_array_equal(c, bank['condition'])
    np.testing.assert_array_equal(y, bank['target'])
    rest,scale = calibrate(raw[:spec['ntrain']])
    np.testing.assert_array_equal(rest,bank['rest'])
    np.testing.assert_allclose(scale,bank['scale'],rtol=1e-7)
    return cache,spec,bank,raw


def collision(ids):
    """Only one handoff per mass and geometry. Layout copies are redundant."""
    a = ids[::STEPS].reshape(-1,2,2,16)
    np.testing.assert_array_equal(a[:,0],a[:,1])
    pair = a[:,0]
    same = (pair[:,0]==pair[:,1])
    return dict(geometries=len(a),identical=int(same.all(1).sum()),
                differing_tokens=(~same).sum(1).tolist(),
                usage=code_stats(np.bincount(pair.ravel(),minlength=64)))


def feature_prefix(dir, seed):
    return dir/'encoders'/'shared'/f's{seed}'


@torch.no_grad()
def new_views(dir, seed, bank, raw, spec, dev):
    folder = feature_prefix(dir,seed)
    stamp = check(folder)
    p = stamp['plan']
    if p['tasks']!=list(TASKS) or p['sources']!=source_lock() or p['seed']!=seed:
        raise ValueError('unexpected tactile checkpoint')
    pos = token_positions(dev)
    nt = spec['ntrain']
    prior = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision('highest')
    outputs,diag = {},{}
    try:
        for discrete in (False,True):
            label = 'vq' if discrete else 'ae'
            ck = torch.load(folder/(label+'.pt'),map_location='cpu',weights_only=True)
            if ck['no_vq']==discrete:
                raise ValueError(label)
            net = make_model(dev)
            for key,m in net.items():
                m.load_state_dict(ck[key],strict=True)
            net.eval().requires_grad_(False)
            ids = []
            for start in range(0,len(raw),96):
                a = torch.as_tensor(raw[start:start+96],device=dev).float()/255.
                x = (a-torch.as_tensor(bank['rest'],device=dev))/float(bank['scale'])
                x = x.transpose(1,2).reshape(-1,32,1,28,16)
                values, index = encode(net,x,discrete)
                ids.append(index.reshape(-1,16).cpu().numpy())
                for k,z in values.items():
                    h = z.reshape(-1,16,64).half()
                    outputs.setdefault(k,[]).append(expand_tokens(h,pos).half().cpu().numpy())
            ids = np.concatenate(ids)
            diag['vq' if discrete else 'post'] = dict(train=collision(ids[:nt]),val=collision(ids[nt:]))
    finally:
        torch.set_float32_matmul_precision(prior)
    views = {k:np.concatenate(v) for k,v in outputs.items()}
    for z in views.values():
        if z.shape!=bank['touch'].shape or not np.isfinite(z).all():
            raise ValueError('invalid transferred tokens')
        np.testing.assert_array_equal(z[::STEPS].reshape(-1,2,2,16,512)[:,0],
                                      z[::STEPS].reshape(-1,2,2,16,512)[:,1])
    return views,diag


def transfer_plan(dir, cache, spec, site, mode, seed, view, touch):
    plan = trial_plan(spec,cache,site,mode,seed,False,'factorial')
    plan['source_sha256'].update(source_lock())
    plan['source_sha256']['scripts/train_codes_crossed.py'] = sha(ROOT/'scripts/train_codes_crossed.py')
    plan['config'].update(representation=view, tactile_fit='shared simulation, frozen')
    plan['config_sha256'] = digest(plan['config'])
    plan['features'] = dict(origin=plan['feature_sha256'],
                  tokens=hashlib.sha256(np.ascontiguousarray(touch)).hexdigest(),
                  encoder=sha(feature_prefix(dir,seed)/'completed.json'))
    plan['feature_sha256'] = digest(plan['features'])
    return plan


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--name',required=True)
    p.add_argument('--seeds',type=int,nargs='+',choices=SEEDS,default=SEEDS)
    p.add_argument('--views',nargs='+',choices=VIEWS,default=VIEWS)
    a = p.parse_args()
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision('high')
    dev = torch.device('cuda:0')
    torch.cuda.set_device(dev)
    dir = a.root/a.name
    cache,spec,bank,raw = crossed_data(a.root/'crossed/weight_v1')
    dest = dir/'crossed'
    dest.mkdir(exist_ok=True,parents=True)
    for seed in a.seeds:
        views, diag = new_views(dir,seed,bank,raw,spec,dev)
        record = dest/f'codes_s{seed}.json'
        if record.exists():
            if json.loads(record.read_text())!=diag:
                raise ValueError('code diagnostics changed')
        else:
            save_json(record,diag)
        print('CODE DIFFERENCES',seed,{k:v['val']['differing_tokens'] for k,v in diag.items()},flush=True)
        for site,mode in READOUTS:
            for view in a.views:
                plan = transfer_plan(dir,cache,spec,site,mode,seed,view,views[view])
                out = dest/view/f'{site}_{mode}_s{seed}'
                print('TRANSFER',view,site,mode,seed,flush=True)
                train(out,plan,spec,{**bank,'touch':views[view]},dev)
                gc.collect()
                torch.cuda.empty_cache()
    print('COMPLETE',a.seeds,a.views,flush=True)


if __name__=='__main__':
    main()
