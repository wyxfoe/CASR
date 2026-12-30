"""Read only Recog 07 trained checkpoints, never inference. Run from authorized archive root."""
import json,hashlib
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(4<<20),b''):
            h.update(b)
    return h.hexdigest()

def audit(p):
    d=json.loads(p.read_text())
    folder=p.parent
    md=folder/'manifest.json'
    info=json.loads(md.read_text())
    fields=('task','mode','seed','params','steps','train','val','git','config_hash','init_sha256','cache_sha256','split_sha256','stats_sha256','optimizer_steps')
    assert info['task']==d['task']=='recog07'
    expected=d['sha256']
    assert all(sha(folder/key)==expected[key] for key in ('manifest.json','model.pt','order.npy','train.jsonl','eval_val.json'))
    assert info['init_sha256']==hashlib.sha256((json.dumps(info['init_tensors'],sort_keys=True,indent=2)+'\n').encode()).hexdigest()
    assert all(d[k]==info[k] for k in fields[:-1])
    return dict(location=str(folder),**{k:d[k] for k in fields},streams=d['streams'],
                manifest_sha256=expected['manifest.json'],receipt_sha256=sha(p),checkpoint_sha256=expected['model.pt'],
                parent=info.get('parent_mode',info['mode']),readout=info.get('readout'),rng=info['rng'],
                sensor=info['sensor_sha256'],batch=info['batch'],stats=info['stats_sha256'],
                source_sha256=info['source_sha256'],order=expected['order.npy'])

if __name__=='__main__':
    roots=['adaptive_20261229_013742','table3_20261230_020507','st44_45_20261230_022604']
    def wanted(path):
        return path.parent.name.split('_s')[0] in ('V','NF','D','V_CUR','NF_CUR','V_SHORT','NF_SHORT','V_SPAVG','D_SPAVG','NF_SPAVG','D_SHORT','D_CUR')
    endpoints=[p for name in roots for p in sorted(Path(name).glob('train/recog07/*/completed.json')) if wanted(p)]
    with ThreadPoolExecutor(max_workers=4) as pool:
        rows=list(pool.map(audit,endpoints))
    print(json.dumps(rows,sort_keys=True))
