"""Does touch add to the video query once a direct residual is present?

Same networks and sampling protocols as the representation study. Only add
the missing Hybrid arms and the block-1 visual control on crossed layouts.
"""
import argparse
import gc
from pathlib import Path

import torch

from openvitac_fm import ROOT, TASKS, sha
from sim_touch_codes import SEEDS, token_positions
from train_casr_crossed import train as train_crossed, trial_plan
from train_codes_crossed import crossed_data, new_views, transfer_plan
from train_sim_codes import (base_data, ensure_validation, load_view, locks, protocol,
                             to_device, train, verify)

VIEWS = ('ae','vq')


def lock():
    return {'scripts/train_sim_paths.py':sha(ROOT/'scripts/train_sim_paths.py')}


def joint_plan(dir,banks,view,seed):
    return protocol(dir,banks,TASKS,'shared','hybrid',view,seed,{**locks(),**lock()})


def crossed_plan(dir,cache,spec,view,seed,views):
    if view=='vision':
        p = trial_plan(spec,cache,'block1','vision',seed,False,'factorial')
    else:
        p = transfer_plan(dir,cache,spec,'block1','hybrid',seed,view,views[view])
    p['source_sha256'].update(lock())
    return p


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--name',required=True)
    a = p.parse_args()
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision('high')
    dev = torch.device('cuda:0')
    torch.cuda.set_device(dev)
    dir = a.root/a.name
    pos = token_positions(dev)
    banks = {t:base_data(a.root,t) for t in TASKS}
    for b in banks.values():
        to_device(b,dev)
        ensure_validation(dir/'validation',b)
    cache,spec,bank,raw = crossed_data(a.root/'crossed/weight_v1')
    for seed in SEEDS:
        views,_ = new_views(dir,seed,bank,raw,spec,dev)
        for k in (*VIEWS,'vision'):
            plan = crossed_plan(dir,cache,spec,k,seed,views)
            out = dir/'paths'/'crossed'/f'{k}_s{seed}'
            trial = bank if k=='vision' else {**bank,'touch':views[k]}
            train_crossed(out,plan,spec,trial,dev)
            gc.collect()
            torch.cuda.empty_cache()
        for k in VIEWS:
            plan = joint_plan(dir,banks,k,seed)
            out = dir/'paths'/'joint'/f'{k}_s{seed}'
            if out.exists():
                verify(out,plan)
                continue
            for b in banks.values():
                load_view(dir,b,'shared',seed,k,pos)
            train(out,plan,banks,dev)
            for b in banks.values():
                del b['touch']
            gc.collect()
            torch.cuda.empty_cache()
    print('COMPLETE',dir/'paths',flush=True)


if __name__=='__main__':
    main()
