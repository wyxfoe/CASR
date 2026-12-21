"""Validate and summarize the paired OpenViTac policy and touch-code experiment."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from action_diagnostics import save_json
from openvitac_fm import TASKS, baselines, scores, sha
from sim_touch_codes import SEEDS, check, source_lock, code_stats
import train_sim_specialists as specialists
from train_sim_codes import (DRAWS, SERIES, STEPS, base_data, cases, designs, enc_folder,
                             locks, protocol, tag, verify)

FIELDS = ('joint_mrad','gripper_fraction')
N_BOOT = 2000


def write_csv(path, rows):
    with path.open('x',newline='') as f:
        w = csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def usage(counts):
    """Balanced task prior. Specialization is descriptive, not control evidence."""
    a = np.asarray(counts,dtype='d')
    if a.shape!=(len(TASKS),64) or np.any(a.sum(1)<=0):
        raise ValueError('incomplete counts')
    p = a/a.sum(1,keepdims=True)
    mean = p.mean(0)
    h = lambda x: -(x*np.log2(x.clip(min=1e-20))).sum(-1)
    return dict(active_union=int((mean>0).sum()),active_all=int((p>0).all(0).sum()),
                pooled_perplexity=float(2**h(mean)),task_information_bits=float(h(mean)-h(p).mean()),
                overlap={a+'-'+b:float(np.minimum(p[i],p[j]).sum())
                         for i,a in enumerate(TASKS) for j,b in enumerate(TASKS) if j>i})


def inspect_encoders(dir):
    rows,summary,artifacts = [],{},{}
    for enc in ('shared',*TASKS):
        for seed in SEEDS:
            folder = enc_folder(dir,enc,seed)
            stamp = check(folder)
            tasks = TASKS if enc=='shared' else [enc]
            if (stamp['plan']['sources']!=source_lock() or stamp['plan']['tasks']!=list(tasks)
                    or stamp['plan']['seed']!=seed):
                raise ValueError(f'changed plan {folder}')
            info = json.loads((folder/'metrics.json').read_text())
            artifacts[enc+f'_s{seed}'] = {k:v for k,v in stamp['artifacts'].items() if k.endswith('.pt')}
            for task in tasks:
                d = info[task]
                nt = stamp['plan']['data'][task]['ntrain']
                for name in ('ae','post','vq','pre'):
                    key = 'ae' if name in ('ae','post') else 'vq'
                    with np.load(folder/f'{task}_{key}.npz',allow_pickle=False) as raw:
                        for metric in ('pixel','temporal','null_pixel','null_temporal'):
                            k = name+'_'+metric
                            np.testing.assert_allclose(raw[k][nt:].mean(dtype='d'),d[k],rtol=1e-9)
                        code = d.get(name+'_val',{})
                        if code:
                            if code_stats(np.bincount(raw['codes'][nt:].ravel(),minlength=64))!=code:
                                raise ValueError('bad code counts')
                    rows.append(dict(encoder=enc,task=task,seed=seed,view=name,
                        pixel_mse=d[name+'_pixel'],temporal_mse=d[name+'_temporal'],
                        pixel_rel=d[name+'_pixel']/d[name+'_null_pixel'],
                        temporal_rel=d[name+'_temporal']/d[name+'_null_temporal'],
                        active=code.get('active'),perplexity=code.get('perplexity'),
                        dominant=code.get('dominant')))
            if enc=='shared':
                for view in ('post','vq'):
                    summary[view+f'_s{seed}'] = usage([info[t][view+'_val']['counts'] for t in tasks])
    return rows,summary,artifacts


def validate_refs(dir, banks):
    for t,b in banks.items():
        path = dir/'validation'/(t+'.npz')
        b['validation_sha256'] = sha(path)
        nt = b['nt']
        with np.load(path,allow_pickle=False) as ref:
            np.testing.assert_array_equal(ref['ids'],b['ids'][nt:])
            np.testing.assert_array_equal(ref['target'],b['target'][nt:])
            for k,v in baselines(b['cond'][nt:]).items():
                np.testing.assert_array_equal(ref[k],v)
            allowed = set(map(tuple,b['ids'][:nt]))
            if any(tuple(k) not in allowed for k in ref['donor']):
                raise ValueError('non-training substitution')


def errors(p,y):
    if p.ndim==3:
        p = p[None]
    if p.shape[1:]!=y.shape or not np.isfinite(p).all():
        raise ValueError('invalid prediction')
    e = (p.astype('d')-y[None])**2
    return np.stack([e[...,:7].mean((0,2,3))*1e6,e[...,7].mean((0,2))],axis=-1)


def grid(series, special):
    yield from designs(series)
    if special:
        yield from specialists.designs()


def verify_grid(dir, banks, series=SERIES, special=False):
    lock = locks()
    models,meta,rows,devices,params = {},{},[],set(),set()
    for tasks,enc,mode,view,seed in grid(series,special):
        key = tag(tasks,enc,mode,view)
        out = dir/'policies'/(key+f'_s{seed}')
        create = specialists.plan if enc=='specialist' else protocol
        plan = create(dir,banks,tasks,enc,mode,view,seed,lock)
        m,done = verify(out,plan)
        devices.add(m['device'])
        params.add(m['params'])
        meta[out.name] = done['sha256']['policy.pt']
        saved = json.loads((out/'eval_val.json').read_text())
        dims = json.loads((out/'metrics_dim.json').read_text())
        for t in tasks:
            b = banks[t]
            nt = b['nt']
            target = b['target'][nt:]
            with np.load(out/(t+'.npz'),allow_pickle=False) as f:
                np.testing.assert_array_equal(f['ids'],b['ids'][nt:])
                if set(f.files)!=set(cases(mode))|{'ids'}:
                    raise ValueError('unexpected interventions')
                for case in cases(mode):
                    p = f[case]
                    if p.shape!=(DRAWS,*target.shape):
                        raise ValueError('wrong noise count')
                    rec = scores(p,target)
                    np.testing.assert_allclose(rec['per_dim'],dims[t][case],rtol=1e-10)
                    for g in ('joint','gripper'):
                        for k,v in rec[g].items():
                            np.testing.assert_allclose(saved[t][case][g][k],v,rtol=1e-10)
                    stat = errors(p,target)
                    models.setdefault((key,t,case),[]).append(stat)
                    rows.append(dict(policy=key,task=t,seed=seed,case=case,
                        joint_mrad=1000*rec['joint']['chunk'],gripper_fraction=rec['gripper']['chunk'],
                        t1_mrad=1000*rec['joint']['t1'],t8_mrad=1000*rec['joint']['t8'],
                        t16_mrad=1000*rec['joint']['t16']))
    if len(devices)!=1 or len(params)!=1:
        raise ValueError('mixed device or model width')
    return {k:np.stack(v) for k,v in models.items()},rows,meta,devices.pop(),params.pop()


class Paired:
    """First two axes are seed and window. Every contrast uses the same draws."""
    def __init__(self, episodes, n=N_BOOT):
        rng = np.random.default_rng(20261217)
        self.seeds = rng.integers(len(SEEDS),size=(n,len(SEEDS),1))
        self.banks = {}
        for t,e in episodes.items():
            names,inv = np.unique(e,return_inverse=True)
            draw = rng.integers(len(names),size=(n,1,len(names)))
            self.banks[t] = inv,draw,np.bincount(inv)[draw[:,0]].sum(1)

    def rmse(self, t, a):
        inv,d,denom = self.banks[t]
        if a.shape!=(len(SEEDS),len(inv),2) or not np.isfinite(a).all():
            raise ValueError('bad seed pairing')
        sums = np.zeros((len(SEEDS),inv.max()+1,2))
        for i,values in enumerate(a):
            np.add.at(sums[i],inv,values)
        boot = sums[self.seeds,d].sum(2).mean(1)/denom[:,None]
        return np.sqrt(np.vstack([a.mean((0,1)),a.mean(1),boot]))


def describe(x):
    if len(x)<len(SEEDS)+2:
        raise ValueError('no bootstrap')
    return {k:dict(mean=float(x[0,i]),seeds=x[1:1+len(SEEDS),i].tolist(),
                   ci95=np.quantile(x[1+len(SEEDS):,i],[.025,.975]).tolist())
            for i,k in enumerate(FIELDS)}


def aggregate(banks,models,special=False):
    episodes = {t:b['ids'][b['nt']:,0] for t,b in banks.items()}
    paired = Paired(episodes)
    result = {k:paired.rmse(k[1],v) for k,v in models.items()}
    groups = {}
    for tasks,enc,mode,view,seed in grid(SERIES,special):
        if seed!=0:
            continue
        prefix = str(len(tasks)) if enc=='shared' else 'specialist' if enc=='specialist' else 'independent'
        name = prefix+'_'+mode+'_'+view
        for t in tasks:
            for case in cases(mode):
                key = tag(tasks,enc,mode,view)
                groups.setdefault((name,t,case),[]).append(result[(key,t,case)])
    for t,b in banks.items():
        nt = b['nt']
        for mode,pred in baselines(b['cond'][nt:]).items():
            a = errors(pred,b['target'][nt:])
            groups[(mode,t,'native')] = [paired.rmse(t,np.broadcast_to(a,(len(SEEDS),*a.shape)))]
    # Pair-policy errors are averaged after computing RMSE in each task & pair.
    groups = {k:np.mean(v,axis=0) for k,v in groups.items()}
    for name,case in sorted({(k,c) for k,t,c in groups}):
        groups[(name,'macro',case)] = np.mean([groups[name,t,case] for t in TASKS],0)
    names = sorted({k for k,_,_ in groups})
    contrasts = {}
    estimates,table = {},[]
    for t in (*TASKS,'macro'):
        estimates[t],contrasts[t] = {},{}
        d = {k:groups[k,t,'native'] for k in names}
        for k in names:
            rec = estimates[t][k] = {'rmse':describe(d[k])}
            for case in ('video','touch'):
                if (k,t,case) in groups:
                    rec[case+'_swap_minus_native'] = describe(groups[k,t,case]-d[k])
            table.append(dict(task=t,arm=k,joint_mrad=d[k][0,0],gripper_fraction=d[k][0,1],
                  **{f's{i}_mrad':d[k][i+1,0] for i in SEEDS},
                  **{case+'_swap_delta_mrad':rec.get(case+'_swap_minus_native',{}).get(
                      'joint_mrad',{}).get('mean') for case in ('video','touch')}))
        pairs = [(k+'_vq',k+'_ae') for k in
                 ('1_query','2_query','3_query','independent_query','3_parallel')]
        for mode in ('query','parallel'):
            p = '3_'+mode+'_'
            pairs.extend([(p+'post',p+'ae'),(p+'vq',p+'pre'),(p+'pre',p+'ae'),
                          (p+'vq',p+'post'),(p+'ae',p+'reference'),(p+'vq',p+'reference'),
                          (p+'ae','3_vision_none'),(p+'vq','3_vision_none')])
        for view in ('ae','vq'):
            pairs.extend([('3_query_'+view,'3_parallel_'+view),('3_query_'+view,'1_query_'+view),
                          ('1_query_'+view,'independent_query_'+view),
                          ('3_query_'+view,'independent_query_'+view)])
        if special:
            pairs += [('specialist_query_vq','specialist_query_ae')]
            for view in ('ae','vq'):
                pairs += [('3_query_'+view,'specialist_query_'+view),
                          ('specialist_query_'+view,'independent_query_'+view)]
            contrasts[t]['vq_gap_shared_minus_specialist'] = describe(
                d['3_query_vq']-d['3_query_ae']-d['specialist_query_vq']+d['specialist_query_ae'])
        for a,b in pairs:
            contrasts[t][a+'_minus_'+b] = describe(d[a]-d[b])
        gap = {k:d[k+'_query_vq']-d[k+'_query_ae'] for k in ('1','2','3','independent')}
        for k in ('1','2','independent'):
            contrasts[t]['vq_gap_3_minus_'+k] = describe(gap['3']-gap[k])
        contrasts[t]['vq_gap_1_minus_independent'] = describe(gap['1']-gap['independent'])
    return estimates,contrasts,table


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--name',required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--encoders-only',action='store_true')
    parser.add_argument('--specialists',action='store_true')
    a = parser.parse_args()
    dir = a.root/a.name
    rows,overlap,weights = inspect_encoders(dir)
    result = dict(usage=overlap,tokenizers=weights)
    if not a.encoders_only:
        banks = {t:base_data(a.root,t) for t in TASKS}
        validate_refs(dir,banks)
        models,seeds,meta,device,params = verify_grid(dir,banks,special=a.specialists)
        if len(meta)!=(93 if a.specialists else 87):
            raise ValueError('incomplete study')
        estimates,contrasts,table = aggregate(banks,models,a.specialists)
        result['exploratory_specialists'] = a.specialists
        result.update(training_seeds=SEEDS,draws=DRAWS,steps=STEPS,estimates=estimates,
                  contrasts=contrasts,weights=meta,device=device,params=params,
                  windows={t:b['metadata'] for t,b in banks.items()},
                  aggregation='RMSE per task and policy, equal across relevant pairs then tasks',
                  ci='2000 paired train seed x episode resamples. Tasks fixed. Descriptive intervals.',
                  gap='VQ minus continuous AE in RMSE. Positive values favor continuous AE.')
    a.out.mkdir(exist_ok=False,parents=True)
    write_csv(a.out/'encoders.csv',rows)
    save_json(a.out/'summary.json',result)
    if not a.encoders_only:
        write_csv(a.out/'per_seed.csv',seeds)
        write_csv(a.out/'results.csv',table)
        for x in table:
            if x['task']=='macro':
                print(x['arm'],round(x['joint_mrad'],4),round(x['gripper_fraction'],5))
        print(contrasts['macro']['vq_gap_3_minus_1'])
    print('COMPLETE',a.out)


if __name__=='__main__':
    main()
