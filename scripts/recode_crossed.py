"""Exploratory target-domain recoding of frozen tactile vectors, without action labels."""
import argparse
import gc
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from action_diagnostics import save_json
from openvitac_fm import ROOT, digest, sha
from sim_touch_codes import (SEEDS, expand_tokens, init_dictionary, make_model,
                             token_positions)
from train_casr_crossed import train
from train_codes_crossed import collision, crossed_data, new_views, transfer_plan

ORIGIN = {'local_ae':'ae','local_vq':'pre'}
TARGET_READS = (('block1','query'), ('block1','parallel'), ('loop_refresh','query'))


@torch.no_grad()
def local_codes(z, ntrain, seed, dev):
    """Fit centroids on the first ntrain rows. Keep the learned CNN and all 16 positions."""
    if ntrain<=0 or ntrain>=len(z) or z.shape[1:]!=(16,512):
        raise ValueError('expected train followed by validation')
    prior = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision('highest')
    try:
        vectors = torch.as_tensor(z[:,:,:64], device=dev).float()
        # Fit and assign on CPU for repeatable reductions.
        torch.manual_seed(seed)
        vq = make_model('cpu')['vq'].eval()
        x = vectors.cpu()
        init_dictionary(vq,x[:ntrain],seed)
        centers = vq.codebook.clone()
        ids = (centers.square().sum(1)-2*x@centers.T).argmin(-1)
        q = expand_tokens(centers[ids],token_positions('cpu')).half().numpy()
        return q, ids.numpy(), centers.numpy()
    finally:
        torch.set_float32_matmul_precision(prior)


def calibrated_views(views, spec, seed, dev):
    codes,diag = {},{}
    n = spec['ntrain']
    for k,base in ORIGIN.items():
        z,ids,centers = local_codes(views[base],n,seed,dev)
        codes[k] = z
        diag[k] = dict(train=collision(ids[:n]),val=collision(ids[n:]),
                       centers_sha256=hashlib.sha256(centers).hexdigest())
    return codes,diag


def recode_plan(dir,cache,spec,site,mode,seed,view,touch):
    plan = transfer_plan(dir,cache,spec,site,mode,seed,view,touch)
    plan['config'].update(recode='Lloyd, train tactile vectors only',origin=ORIGIN[view])
    plan['config_sha256'] = digest(plan['config'])
    plan['source_sha256']['scripts/recode_crossed.py'] = sha(ROOT/'scripts/recode_crossed.py')
    return plan


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--name',required=True)
    args = p.parse_args()
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision('high')
    dev = torch.device('cuda:0')
    torch.cuda.set_device(dev)
    dir = args.root/args.name
    cache,spec,bank,raw = crossed_data(args.root/'crossed/weight_v1')
    dest = dir/'recode'
    dest.mkdir(parents=True,exist_ok=True)
    for seed in SEEDS:
        views,_ = new_views(dir,seed,bank,raw,spec,dev)
        codes,diag = calibrated_views(views,spec,seed,dev)
        record = dest/f'codes_s{seed}.json'
        if record.exists():
            if json.loads(record.read_text())!=diag:
                raise ValueError('recalibration changed')
        else:
            save_json(record,diag)
        print('RECODE',seed,{k:v['val']['differing_tokens'] for k,v in diag.items()},flush=True)
        for site,mode in TARGET_READS:
            for k,v in codes.items():
                plan = recode_plan(dir,cache,spec,site,mode,seed,k,v)
                out = dest/k/f'{site}_{mode}_s{seed}'
                train(out,plan,spec,{**bank,'touch':v},dev)
                gc.collect()
                torch.cuda.empty_cache()
    print('COMPLETE',dest,flush=True)


if __name__=='__main__':
    main()
