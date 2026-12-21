"""Verify the transfer and label-free codebook experiments; replay the same policies."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from action_diagnostics import save_arrays, save_json
from casr_crossed_data import STEPS
from openvitac_fm import scores, sha
from recode_crossed import ORIGIN, TARGET_READS, calibrated_views, recode_plan
from report_casr_components import locations, probe_run, readout_summary
from report_casr_crossed import combine, crossed_interval, verified_run
from report_sim_codes import write_csv
from sim_touch_codes import SEEDS, VIEWS
from train_casr_crossed import CASES, DRAWS, first_score, verify_plan
from train_codes_crossed import (READOUTS, crossed_data, new_views, transfer_plan)


def check_structural_nulls(data, mode):
    """Assert only equalities implied by disabled paths at inference."""
    if mode not in ('hybrid','parallel','query','vision'):
        raise ValueError(mode)
    if mode in ('parallel','vision'):
        np.testing.assert_array_equal(data['native'],data['query'])
        np.testing.assert_array_equal(data['touch'],data['residual'])
    if mode in ('query','vision'):
        np.testing.assert_array_equal(data['native'],data['residual'])
        np.testing.assert_array_equal(data['touch'],data['query'])


def load_custom(folder,expected,target):
    m = json.loads((folder/'manifest.json').read_text())
    verify_plan(m,expected)
    complete = json.loads((folder/'completed.json').read_text())
    for k in ('manifest.json','policy.pt','eval_val.json','metrics_dim.json','val.npz'):
        if sha(folder/k)!=complete['sha256'][k]:
            raise ValueError(f'checksum {folder}/{k}')
    if json.loads((folder/'progress.jsonl').read_text().splitlines()[-1])['step']!=expected['config']['steps']:
        raise ValueError('incomplete run')
    with np.load(folder/'val.npz',allow_pickle=False) as z:
        data = dict(z)
    record = json.loads((folder/'eval_val.json').read_text())
    np.testing.assert_array_equal(data['future'],target)
    np.testing.assert_array_equal(data['target'],target[::STEPS])
    np.testing.assert_array_equal(data['native'],data['all_pred'][:,::STEPS])
    np.testing.assert_allclose(scores(data['all_pred'],target)['per_dim'],record['all']['per_dim'])
    for case in CASES:
        if data[case].shape!=(DRAWS,*data['target'].shape):
            raise ValueError('unexpected shape')
        for key,val in first_score(data[case],data['target']).items():
            np.testing.assert_allclose(record['first'][case][key],val,atol=1e-8,rtol=1e-8)
    check_structural_nulls(data,m['config']['mode'])
    np.testing.assert_allclose(data['video'],data['native'][:,np.arange(len(data['target']))^2],
                               rtol=1e-5,atol=1e-5)
    return data,m,complete['sha256']['policy.pt']


def evaluate(dir,base,out,with_recode):
    dev = torch.device('cuda:0')
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision('high')
    torch.cuda.set_device(dev)
    cache,spec,bank,raw = crossed_data(base)
    val = bank['target'][spec['ntrain']:]
    y = val[::STEPS]
    diag,views = {},{}
    for seed in SEEDS:
        v,d = new_views(dir,seed,bank,raw,spec,dev)
        if d!=json.loads((dir/'crossed'/f'codes_s{seed}.json').read_text()):
            raise ValueError('unexpected transferred codes')
        if with_recode:
            other,extra = calibrated_views(v,spec,seed,dev)
            if extra!=json.loads((dir/'recode'/f'codes_s{seed}.json').read_text()):
                raise ValueError('unexpected adapted codes')
            v.update(other)
            d.update(extra)
        diag[str(seed)] = d
        views[seed] = v
    out.mkdir(exist_ok=False,parents=True)
    (out/'probes').mkdir()
    rows,metrics,balances,checks,probes = [],{},{},{},{}
    devices = set()
    for site,mode in READOUTS:
        read = site+'_'+mode
        arms = ['reference',*VIEWS]
        if with_recode and (site,mode) in TARGET_READS:
            arms.extend(ORIGIN)
        metrics[read],probes[read],errs = {},{},{}
        for view in arms:
            runs,obs = [],[]
            for seed in SEEDS:
                if view=='reference':
                    loc = locations(base/'models/components_1217','factorial',site,mode,seed)
                    data,m,weight = verified_run(loc.parent,spec,bank,site,mode,seed,'factorial',cache)
                    b = bank
                else:
                    refit = view in ORIGIN
                    loc = dir/('recode' if refit else 'crossed')/view/f'{read}_s{seed}'
                    z = views[seed][view]
                    expect = (recode_plan if refit else transfer_plan)(dir,cache,spec,site,mode,seed,view,z)
                    data,m,weight = load_custom(loc,expect,val)
                    b = {**bank,'touch':z}
                devices.add(m['device'])
                if m['params']!=(23149577 if site=='block1' else 18042889):
                    raise ValueError('capacity changed')
                key = f'{view}_{read}_s{seed}'
                checks[key] = weight
                extra = probe_run(loc,m,data,b,spec['ntrain'],dev)
                save_arrays(out/'probes'/(key+'.npz'),**extra,target=y)
                obs.append(extra)
                runs.append(data)
            stats,errs[view] = combine(runs,y)
            metrics[read][view] = stats
            pr = probes[read][view] = readout_summary(obs,y)
            pairs = lambda k: round(72*stats[k]['both_layouts'])
            first = stats['native']
            row = dict(site=site,mode=mode,view=view,first_mrad=first['rmse_mrad'],
                       pairs=pairs('native'),touch_pairs=pairs('touch'),video_pairs=pairs('video'),
                       proprio_pairs=pairs('proprio'),
                       **{k+'_pairs':round(72*pr[k]['both_layouts']) for k in ('key','value','uniform')},
                       **{f's{s}_mrad':v for s,v in enumerate(first['by_seed_rmse'])},
                       **{f's{s}_pairs':round(24*first_score(d['native'],y)['both_layouts'])
                          for s,d in enumerate(runs)},
                       touch_delta_mrad2=stats['touch']['excess']['mean'],
                       all_mrad=scores(np.concatenate([r['all_pred'] for r in runs]),val)['joint']['chunk']*1000)
            rows.append(row)
            print(read,view,round(row['first_mrad'],3),row['pairs'],flush=True)
        comps = [('vq','ae'),('vq','pre'),('post','ae'),('pre','ae'),('vq','post'),('ae','reference')]
        if 'local_vq' in arms:
            comps += [('local_vq','vq'),('local_vq','pre'),('local_ae','post'),('local_ae','ae')]
        balances[read] = {a+'_minus_'+b:crossed_interval(errs[a]-errs[b]) for a,b in comps}
    if len(checks)!=(78 if with_recode else 60) or len(devices)!=1:
        raise ValueError('incomplete grid or mixed devices')
    write_csv(out/'results.csv',rows)
    save_json(out/'summary.json',dict(geometries=spec['split']['val'],seeds=SEEDS,draws=DRAWS,
        native_and_swaps=metrics,contrasts_mrad2=balances,probes=probes,code_usage=diag,
        checkpoints=checks,device=devices.pop(),notes='3 validation geometries. local views exploratory.'))
    print('COMPLETE',out,len(checks),flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--name',required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--with-recode',action='store_true')
    args = p.parse_args()
    evaluate(args.root/args.name,args.root/'crossed/weight_v1',args.out,args.with_recode)
