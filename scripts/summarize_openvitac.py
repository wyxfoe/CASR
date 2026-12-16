"""Verify artifacts and compare prespecified paired windows on OpenViTac validation."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from action_diagnostics import EpisodeBootstrap, window_errors
from openvitac_fm import (TASKS, baselines, digest, load_data, sha, split_episodes, windows)


def enum_versions(name):
    """Reconstruct the exact SIM-05 and SIM-06 source from the two enum edits."""
    templates = {
        'train_openvitac.py': b"choices=['vision','query','loop'%s]",
        'scripts/openvitac_readout.py': b"('vision','query'%s)",
    }
    if name not in templates:
        return set()
    src = Path(__file__).with_name(Path(name).name).read_bytes()
    versions = [templates[name] % s for s in (b"", b",'parallel'", b",'parallel','hybrid'")]
    if src.count(versions[-1]) != 1:
        return set()
    return {sha256(src.replace(versions[-1],v)).hexdigest() for v in versions}


def check_readouts(manifest, cache):
    """Require a matched comparison, allowing only the readout enum extensions."""
    modes = [k for k in ('vision','query','parallel','hybrid') if k in manifest]
    if not modes:
        return
    base = manifest[modes[0]]
    if sha(cache/'complete.json') != base['feature_sha256']:
        raise ValueError('wrong token cache')
    for mode in modes:
        run = manifest[mode]
        if run['config'] != dict(base['config'], readout=mode):
            raise ValueError(f'configuration differs for {mode}')
        for key in ('params','iterations','seed','train_used','feature_sha256','split_sha256',
                    'data_sha256','eval_seeds','device','torch','target','sampling'):
            if run[key] != base[key]:
                raise ValueError(f'{key} differs for {mode}')
        a, b = base['source_sha256'], run['source_sha256']
        for name in set(a) | set(b):
            if a.get(name) == b.get(name):
                continue
            if not {a.get(name), b.get(name)} <= enum_versions(name):
                raise ValueError(f'source differs for {mode} in {name}')


def read_run(path, data, hashes, part='val'):
    meta = json.loads((path/'manifest.json').read_text())
    done = json.loads((path/'completed.json').read_text())
    if sha(path/'policy.pt') != done['checkpoint_sha256'] or done['steps'] != meta['iterations']:
        raise ValueError(f'incomplete checkpoint {path}')
    split = split_episodes(data)
    if meta['split'] != split or meta['data_sha256'] != digest(hashes):
        raise ValueError(f'wrong split or data {path}')
    train_used = split['train'][:8] if meta['config']['stage']=='fit8' else split['train']
    if train_used != meta['train_used']:
        raise ValueError(f'wrong training data for {path}')
    c, y, ids = windows(data, train_used if part == 'train8' else split['val'])
    with np.load(path/f'{part}.npz') as z:
        for k, expected in [('cond',c),('target',y),('ids',ids)]:
            np.testing.assert_array_equal(z[k],expected,err_msg=f'{path} {k}')
        pred = z['pred']
    if pred.shape[0] != len(meta['eval_seeds']):
        raise ValueError(f'wrong number of draws {path}')
    stats = json.loads((path/f'eval_{part}.json').read_text())
    errors = window_errors(pred,y)
    for group, key in [('joints','joint'),('gripper','gripper')]:
        for h,k in [('1','t1'),('8','t8'),('16','t16'),('chunk','chunk')]:
            np.testing.assert_allclose(np.sqrt(errors[h][group].mean()),
                                       stats['all']['fm'][key][k],rtol=1e-7)
    return meta, pred


def compare(preds, y, ids):
    boot = EpisodeBootstrap(ids[:,0],n=2000,seed=0)
    errors = {k:window_errors(x,y) for k,x in preds.items()}
    # The first N slots collectively score what a plan would emit before replanning.
    # This is different from the error on slot N alone. Aggregate before the root.
    for name, p in preds.items():
        q = p if p.ndim == 4 else p[None]
        err = np.square(q.astype('d')-y[None]).mean(0)
        for n in (4,8):
            errors[name][f'first{n}'] = {
                'joints':err[:,:n,:7].mean((1,2)), 'gripper':err[:,:n,7].mean(1)}
    def metric(values):
        return float(np.sqrt(np.mean(values)))
    result = {'windows':len(y), 'episodes':len(np.unique(ids[:,0])), 'bootstrap':boot.metadata}
    pairs = [('hold','abs'),('linear4','abs'),('abs','v'),('v','vt'),
             ('abs','vt'),('vision','query'),('query','loop'),('vt','query'),
             ('vision','parallel'),('parallel','query'),('parallel','hybrid'),('query','hybrid')]
    for channel in ('joints','gripper'):
        m = {}
        for h in ('1','8','16','first4','first8','chunk'):
            sq = {k:v[h][channel] for k,v in errors.items()}
            rmse = {name:metric(v) for name,v in sq.items()}
            contrasts = {}
            for a,b in pairs:
                if not {a,b} <= sq.keys():
                    continue
                gain = boot.paired(sq[a],sq[b])
                gain['relative_rmse_reduction_pct'] = 100*(1-rmse[b]/rmse[a]) if rmse[a] else None
                gain['better_episodes'] = sum(int((sq[a][ids[:,0]==ep]-sq[b][ids[:,0]==ep]).mean()>0)
                                              for ep in np.unique(ids[:,0]))
                contrasts[a+'-to-'+b] = gain
            m[h] = dict(rmse=rmse, comparisons=contrasts)
        result[channel] = m
    return result


def summarize(root, task, modes):
    code = dict(zip(TASKS,('pd','hc','wc')))[task]
    data, hashes = load_data(root/'data',task)
    split = split_episodes(data)
    c,y,ids = windows(data,split['val'])
    pred = baselines(c)
    _, p = read_run(root/(code+'_fit8_abs'),data,hashes,'train8')
    c8, y8, _ = windows(data,split['train'][:8])
    first = window_errors(p[0],y8)['1']['joints']
    fit = dict(first_draw_t1=float(np.sqrt(first.mean())),
               hold_t1=float(np.sqrt(window_errors(baselines(c8)['hold'],y8)['1']['joints'].mean())))
    names = {'fit8':code+'_fit8_abs', **{k:code+'_full_'+k for k in modes}}
    manifest = {}
    cache = root/'cache_v1'/task
    for mode,run in names.items():
        m, pred[mode] = read_run(root/run,data,hashes)
        manifest[mode] = m
        if mode in ('v','vt') and sha(cache/(mode+'.npz'))!=m['feature_sha256']:
            raise ValueError(f'wrong feature file {run}')
        if m['config']['task']!=task or m['eval_seeds']!=manifest['fit8']['eval_seeds']:
            raise ValueError(f'wrong task or noise {run}')
    if {'v','vt'} <= manifest.keys():
        for key in ('params','source_sha256','iterations','seed','train_used'):
            if manifest['v'][key] != manifest['vt'][key]:
                raise ValueError(f'{key} differs between V and VT')
        with np.load(cache/'v.npz') as v, np.load(cache/'vt.npz') as vt:
            if set(v.files)!=set(split['train']+split['val']) or set(v.files)!=set(vt.files):
                raise ValueError('incorrect feature split')
            for n in v.files:
                np.testing.assert_array_equal(v[n][:,:8],vt[n][:,:8])
                if np.any(v[n][:,8:]):
                    raise ValueError('visual baseline has tactile input')
    check_readouts(manifest, cache)
    result = dict(fit8=fit, all=compare(pred,y,ids))
    if code=='pd':
        mask = (c[:,7]<.25) & (np.abs(c[:,23])<.02)
        for key, keep in [('grasp_proxy',mask),('other_windows',~mask)]:
            subset = {k:x[:,keep] if x.ndim==4 else x[keep] for k,x in pred.items()}
            result[key] = compare(subset,y[keep],ids[keep])
    return result


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',required=True,type=Path)
    parser.add_argument('--out',required=True,type=Path)
    parser.add_argument('--modes',nargs='+',default=['abs','v','vt'])
    parser.add_argument('--drawer-extra',nargs='*',default=[])
    parser.add_argument('--tasks',nargs='+',choices=TASKS,default=TASKS)
    args = parser.parse_args()
    results = {}
    for task in args.tasks:
        modes = args.modes + (args.drawer_extra if task == 'pull_drawer' else [])
        r = results[task] = summarize(args.root,task,modes)
        for group in ('all','grasp_proxy','other_windows'):
            if group in r:
                print(task,group,r[group]['joints']['chunk']['rmse'],flush=True)
    with args.out.open('x') as f:
        json.dump(results,f,indent=2,allow_nan=False)
