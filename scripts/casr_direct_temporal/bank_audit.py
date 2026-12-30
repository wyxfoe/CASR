"""Verify both archives, including every copied nonvisual field, without loading models."""
import argparse, json, hashlib
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np

LONG='9d56c76fe47561df98f6d7191a0d6ad7599e9efa4bbef39c75dc72d3fe34a5bc'
SHORT='0196220ad68d81dcd8db22391ba11c5ec2b9305d7878f93d44ce779e5ca6fe06'

def inspect(long,short):
    paths=(long,short)
    ms=[]
    for root,digest in zip(paths,(LONG,SHORT)):
        b=(root/'complete.json').read_bytes()
        assert hashlib.sha256(b).hexdigest()==digest
        m=json.loads(b)
        assert (m['task'],m['ntrain'],m['nval'])==('recog07',20933,2318)
        ms.append(m)
    assert ms[0]['split_sha256']==ms[1]['split_sha256']
    for k in ['ae','jepa']:
        assert ms[0]['metadata'][k]==ms[1]['metadata'][k]
    assert ms[0]['metadata']['action_offset']==0 and ms[0]['metadata']['horizon']==16
    assert len(ms[0]['shards'])==len(ms[1]['shards'])
    def part(pair):
        a,b=pair
        assert [a[k] for k in ('file','n','split')]==[b[k] for k in ('file','n','split')]
        n=a['n']
        assert a['split'] in ('train','val')
        records=[]
        for directory,record in zip(paths,pair):
            p=directory/record['file']
            assert hashlib.sha256(p.read_bytes()).hexdigest()==record['sha256']
            with np.load(p,allow_pickle=False) as z:
                records.append({k:z[k] for k in z.files})
        u,v=records
        assert set(u)==set(v)
        digests={}
        for k,shape in [('touch',(16,512)),('instant',(2,64)),('state',(9,)),('target',(16,8)),('current',(64,1024)),('ids',(2,)),('length',())]:
            assert u[k].shape==(n,*shape) and np.array_equal(u[k],v[k]) and u[k].dtype==v[k].dtype
            assert np.isfinite(u[k]).all()
            digests[k]=hashlib.sha256(np.ascontiguousarray(u[k])).hexdigest()
        for row in records:
            assert row['past'].shape==(n,64,1024) and np.isfinite(row['past']).all()
        return dict(part=a['file'],split=a['split'],windows=n,common_sha256=digests,long=a['sha256'],short=b['sha256'],
                    history_different=not np.array_equal(u['past'],v['past']),
                    instant_std=float(u['instant'].astype('f').std()),touch_std=float(u['touch'].astype('f').std()))
    with ThreadPoolExecutor(max_workers=4) as pool:
        rows=list(pool.map(part,zip(*[x['shards'] for x in ms])))
    assert sum(x['windows'] for x in rows if x['split']=='train')==20933
    assert sum(x['windows'] for x in rows if x['split']=='val')==2318
    return dict(status='verified',long=LONG,short=SHORT,splits=ms[0]['split_sha256'],shards=rows,
        ae=ms[0]['metadata']['ae'],jepa=ms[0]['metadata']['jepa'],offset=0,horizon=16)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('long', type=Path)
    p.add_argument('short', type=Path)
    a=p.parse_args()
    print(json.dumps(inspect(a.long,a.short),sort_keys=True))
