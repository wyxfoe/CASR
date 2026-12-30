"""Reconcile all archived 07 rows and sealed checkpoint receipts before signing any new key."""
import argparse, csv, json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from adaptive_plan import read, require, digest, emit, sha, tabulate, encoded
from scripts.casr_st.spec import SCENES, TASK
from scripts.casr_direct_temporal.bank_audit import LONG, SHORT

NEW = ('D_SHORT','D_CUR')
OLD = ('V','D','NF','V_SPAVG','D_SPAVG','NF_SPAVG','V_SHORT','NF_SHORT','V_CUR','NF_CUR')
ST = 'st44_45_20261230_022604'
AD = 'adaptive_20261229_013742'
CUR = 'table3_20261230_020507'

def csvrows(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))

def key(m,s,t):
    parent=m.split('_')[0]
    return dict(task=TASK, mode=m, train_seed=s, scene_id=t, parent_mode=parent,
                kind='model' if t=='' else 'episode',
                visual_sampling=('current' if m.endswith('_CUR') else 'short' if m.endswith('_SHORT') else 'long'),
                spatial_rule='avg' if m.endswith('_SPAVG') else 'intact')

def root_for(m):
    return AD if m in ('V','D','NF') else CUR if m.endswith('_CUR') else ST

def reconcile(runs,prior,survey,out):
    out.mkdir(parents=True,exist_ok=True)
    weights=read(survey/'weights.json')
    old_models=csvrows(prior/'models.csv')
    old_ep=csvrows(prior/'per_episode.csv')
    w={(r['mode'],r['seed']):r for r in weights}
    models={(r['mode'],int(r['seed'])):r for r in old_models}
    episodes={(r['mode'],int(r['seed']),int(r['scene'])):r for r in old_ep}
    require(len(weights)==len(w)==len(old_models)==len(models)==30 and len(old_ep)==len(episodes)==600,'historical coverage')
    checked=[]
    excluded=[]
    for role in ('desktop','H200','L20','H20'):
        path=survey/(role+'.json')
        if not path.is_file():
            require(role=='H20', 'required archive not inventoried')
            path=runs/ST/'control/inbox/h20.json'
            x=read(path)
            checked.append(dict(role=role,source='prior_inventory_only',records=len(x['files']),candidates=0,sha256=sha(path)))
            continue
        x=read(path)
        require(x['host']==role and not x['errors'], 'incomplete survey '+role)
        for name in x['candidates']:
            if name.endswith('/boost/iostreams/detail/current_directory.hpp'):
                why='unrelated library header'
            elif '/pytest_' in name and name.endswith('D_SHORT_s2_9001.json') and (runs/name).read_bytes()==b'{}':
                why='two-byte empty unit test fixture, no native terminal or weights'
            else:
                raise ValueError('inspect new potential match: '+name)
            excluded.append(dict(host=role,asset=name.split('/')[-1],source_key=digest(name),reason=why))
        checked.append(dict(role=role,source='scanned',records=len(x['files']),candidates=len(x['candidates']),sha256=sha(path)))
    for m in OLD:
        for seed in range(3):
            meta=w[m,seed]
            entry=models[m,seed]
            require(all(meta[k]==entry[k] for k in ('checkpoint_sha256','manifest_sha256','receipt_sha256','cache_sha256',
                   'init_sha256','split_sha256','config_hash','git')) and meta['batch']==128 and
                   meta['steps']==meta['optimizer_steps']==8000 and meta['rng']==[seed+i for i in (1000,2000,3000)]
                   and meta['train']==20933 and meta['val']==2318 and meta['sensor']==entry['sensor_sha256']
                   and meta['parent']==m.split('_')[0] and meta['order']==entry['order_sha256']
                   and meta['cache_sha256']==(SHORT if m.endswith('_SHORT') else LONG)
                   and meta['streams']==w['D',seed]['streams'] and meta['stats']==w['D',seed]['stats'],
                   f'bad historical model: {m} {seed}')
            if m.startswith('D'):
                require(meta['init_sha256']==w['D',seed]['init_sha256'] and meta['params']==24190218,'Direct parent mismatch')
    def validate(kv):
        (m,s,t),row=kv
        folder=runs/root_for(m)/'rollout'/TASK/f'{m}_s{s}'/str(t)
        data=read(folder/'completed.json')
        require(data['official_valid'] and data['checkpoint_sha256']==row['checkpoint_sha256']==models[m,s]['checkpoint_sha256']
                and (data['task'],data['mode'],data['seed'],data['scene'])==(TASK,m,s,t)
                and int(data['success'])==int(row['success']) and data['steps']==int(row['steps'])
                and data['split_sha256']==models[m,s]['split_sha256']
                and all(sha(folder/name)==row[field+'_sha256'] for name,field in (
                    ('results.json','results'),('goals.json','goals'),('completed.json','receipt'),
                    ('trajectory.npz','trajectory'),('requests.json','requests'),('plans.npz','plans'))),
                 f'invalid archived row {m} {s} {t}')
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(validate,episodes.items()))
    inventory=[]
    for m in (*OLD,*NEW):
        for s in range(3):
            for t in ('',*SCENES):
                prior_row={} if m in NEW else (models[m,s] if t=='' else episodes[m,s,t])
                inventory.append(dict(**key(m,s,t),status='missing' if m in NEW else 'reused',
                                      evidence='no_matching_native_receipt' if m in NEW else root_for(m),
                                      checkpoint_sha256=prior_row.get('checkpoint_sha256',''),
                                      receipt_sha256=prior_row.get('receipt_sha256','')))
    for name,rows in [('inventory',inventory),('reuse_plan',inventory),('survey_receipts',checked),
                      ('rejected_assets',excluded+[
                       dict(host='archive',asset=m,source_key=digest([models[m,s]['checkpoint_sha256'] for s in range(3)]),
                            reason='historical baseline only, incompatible with Direct temporal supplement')
                       for m in OLD])]:
        emit(out/(name+'.csv'),tabulate(rows))
    for kind in ('model','episode'):
        rows=[r for r in inventory if r['kind']==kind and r['mode'] in NEW]
        for prefix in ('expected','missing'):
            emit(out/f'{prefix}_{kind}s.csv',tabulate(rows))
    emit(out/'bank_readback.json',encoded(read(survey/'bank.json')))
    emit(out/'weight_readback.csv',tabulate([dict(mode=m,seed=s,steps=r['optimizer_steps'],
         revision=r['git'],checkpoint=r['checkpoint_sha256'],receipt=r['receipt_sha256'],config=r['config_hash'],
         manifest=r['manifest_sha256'],init=r['init_sha256'],norm=digest(r['stats']),streams=digest(r['streams']))
         for (m,s),r in sorted(w.items())]))
    print('Verified 30 historical models, 600 native terminals, 6 absent fits and 120 absent rollouts.')

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for p in ('runs','prior','survey','out'):
        parser.add_argument(p,type=Path)
    reconcile(**vars(parser.parse_args()))
