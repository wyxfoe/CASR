"""Exploratory fourth cell: task-specific frozen tactile encoders, one joint policy."""
import argparse
import gc
from pathlib import Path

import torch

from openvitac_fm import ROOT, TASKS, digest, sha
from sim_touch_codes import SEEDS, check, token_positions
from train_sim_codes import (base_data, enc_folder, ensure_validation, load_view, locks,
                             protocol, tag, to_device, train, verify)


def designs():
    for seed in SEEDS:
        for view in ('ae','vq'):
            yield TASKS,'specialist','query',view,seed


def plan(dir, banks, tasks, enc, mode, view, seed, lock):
    if tasks!=TASKS or enc!='specialist' or view not in ('ae','vq') or mode!='query':
        raise ValueError('joint query under per-task encoders only')
    lock = {**lock,'scripts/train_sim_specialists.py':sha(ROOT/'scripts/train_sim_specialists.py')}
    primary = protocol(dir,banks,tasks,'shared',mode,view,seed,lock)
    # Use the identical policy protocol, but check and identify each active encoder.
    primary['encoder_sha256'] = {t:protocol(dir,banks,(t,),t,mode,view,seed,lock)['encoder_sha256']
                                for t in tasks}
    primary['config']['encoder'] = enc
    primary['config_sha256'] = digest(primary['config'])
    return primary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--name',required=True)
    args = p.parse_args()
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision('high')
    dev = torch.device('cuda:0')
    dir = args.root/args.name
    pos = token_positions(dev)
    banks = {t:base_data(args.root,t) for t in TASKS}
    for b in banks.values():
        to_device(b,dev)
        ensure_validation(dir/'validation',b)
    for tasks,enc,mode,view,seed in designs():
        out = dir/'policies'/(tag(tasks,enc,mode,view)+f'_s{seed}')
        expected = plan(dir,banks,tasks,enc,mode,view,seed,locks())
        if out.exists():
            verify(out,expected)
            continue
        for t,b in banks.items():
            check(enc_folder(dir,t,seed))
            load_view(dir,b,t,seed,view,pos)
        train(out,expected,banks,dev)
        for b in banks.values():
            del b['touch']
        gc.collect()
        torch.cuda.empty_cache()
    print('COMPLETE',dir,flush=True)


if __name__=='__main__':
    main()
