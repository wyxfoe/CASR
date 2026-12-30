"""Read-only, scoped discovery. Only sanitized aggregates enter the public release."""
from pathlib import Path
import os, re, datetime, shutil, sys, hashlib, json, subprocess
import argparse

MATCH = re.compile(r"(?:\b|_)(?:d|direct)[ _-]?(?:recent|short|cur(?:rent)?(?:[ _-]?only)?|present|dense|now)(?:\b|_)|(?:short|current|recent)[ _-]?direct", re.I)
SKIP = set("test heldout formal_test samples raw raw_data raw_frames IsaacLab .git .cache hdf5 kit stubs conda tmp assets lib third_party __pycache__ datasets site-packages .venv env jepa venv packages snapshots cuda package_cache isaac-sim-5.1.0".split())
ANCHOR = set('manifest.json complete.json completed.json config.json checkpoint.json plan.json frozen_plan.json metadata.json deployment.json receipt.json model.pt train.jsonl protocol.json models.csv train_plan.csv inventory.csv results.json requests.json trajectory.npz plans.npz video.mp4'.split())

def sha(p):
    h = hashlib.sha256()
    with p.open('rb') as fp:
        for b in iter(lambda:fp.read(4<<20),b''):
            h.update(b)
    return h.hexdigest()

def survey(root, host, skip):
    findings=dict(host=host, time=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                  free=shutil.disk_usage(root).free, roots=[], candidates=[], files=[], metadata=[], errors=[])
    def failed(x):
        findings['errors'].append(str(x))
    for r in sorted(root.iterdir()):
        if (not r.is_dir() or r.name==skip or r.name in SKIP or
                not re.search("2026|adaptive|recog|run|tacloop|research|archive|bench_dev|policy|model|train|checkpoint|casr|table|direct|evidence|project|tempora|^code|^cache|^src|ablation", r.name, re.I)):
            continue
        findings["roots"].append(r.name)
        for d,dirs,files in os.walk(r,onerror=failed):
            rel=str(Path(d).relative_to(root))
            dirs[:]=[n for n in dirs if n not in SKIP and not (n.isdigit() and 'cache/' in rel)]
            if MATCH.search(rel) and 'worktrees' not in rel:
                findings['candidates'].append(rel)
            for name in files:
                ident=rel+'/'+name
                checkname=bool(MATCH.search(ident))
                if not (name in ANCHOR or checkname or re.search(r"(?i)(\.pt|\.pth|\.ckpt|\.safetensors)$",name)):
                    continue
                if 'worktrees' in rel or '/.git/' in rel or 'fr3/' in rel:
                    continue
                path=Path(d)/name
                try:
                    stat=path.stat()
                    digest=''
                    if checkname or (name in ANCHOR and stat.st_size<3000000 and re.search(r"(?i)recog07|adaptive|nf_|ablat|table3|st44|direct",rel) and not name.endswith(('mp4','npz'))):
                        digest=sha(path)
                    if name.endswith(('.json','.csv')) and stat.st_size<3000000 and name not in ('requests.json','results.json'):
                        txt=path.read_text(errors='replace')
                        if MATCH.search(txt):
                            checkname=True
                        if name.endswith('.json') and 'recog' in txt.lower():
                            data=json.loads(txt)
                            if isinstance(data,dict) and ('mode' in data or 'parent_mode' in data or 'architecture' in data):
                                entry={k:data.get(k) for k in ('task','mode','ablation_id','parent_mode','visual_sampling','spatial_rule','architecture','seed','steps','params','cache_sha256','split_sha256','init_sha256','stats_sha256','config_hash','optimizer_steps','horizon','train','val','sensor_sha256','git','readout')}
                                findings['metadata'].append([ident,entry])
                                if entry['parent_mode']=='D' and entry['visual_sampling'] not in (None,'long','original'):
                                    checkname=True
                    if checkname:
                        findings['candidates'].append(ident)
                    findings['files'].append([ident,stat.st_size,int(stat.st_mtime),digest])
                except (OSError,ValueError) as err:
                    failed(err)
    return findings

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('host')
    p.add_argument('skip')
    a=p.parse_args()
    print(json.dumps(survey(Path.cwd(),a.host,a.skip)))
