"""Two-store, lossless CPU collection. A completed native outcome is never reissued."""
from __future__ import annotations
import argparse, fcntl, os, shutil, time, tempfile, subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from adaptive_plan import sha, read, require, emit
from adaptive_preserve import verify_tar
from scripts.casr_st.controller.collect import Destination, migrate
from scripts.casr_st.controller.issue import key
from scripts.casr_direct_temporal.inventory import NEW, csvrows
from scripts.casr_direct_temporal.sim.score import media, archive
from scripts.casr_direct_temporal.sim.verify import verify
from recog07_freeze_rollout_io import publish

def durable(src,dst):
    """Copy only immutable light records. Never change an existing, mismatched file."""
    dst.parent.mkdir(parents=True,exist_ok=True)
    if not dst.exists():
        emit(dst,src.read_bytes())
    require(sha(src)==sha(dst), 'changed light evidence '+str(src))

def wait_for(root, node, terminal, stop_after=2100):
    deadline=time.monotonic()+stop_after
    while time.monotonic()<deadline:
        if node and not (root/terminal).exists():
            if node.command(f'test -s {node.path/terminal}',attempt=True)==0:
                node.fetch(terminal,root/terminal)
        if (root/terminal).is_file():
            return read(root/terminal)
        time.sleep(3)
    raise TimeoutError('missing terminal, inspect renderer, never reissue automatically')

def compressed_fetch(root, node, rel, package, digest):
    """Compress only a complete native directory, then verify every member after transfer."""
    path=node.path/rel
    dest=node.path/package
    tmp=str(dest)+'.buffer'
    node.command(f'test "$(realpath {path})" = "{path}"; test ! -L {dest}; '
                 f'echo "{digest}  {path}/completed.json"|sha256sum --quiet -c -; '
                 f'mkdir -p {dest.parent}; if ! test -e {dest}; then '
                 f'set -o pipefail; tar -C {path} --sort=name --mtime=@0 --owner=0 --group=0 --numeric-owner -cf - . '
                 f'| zstd -q -3 -T2 -o {tmp}; ln {tmp} {dest}; unlink {tmp}; fi')
    node.fetch(package,root/package)
    h=sha(root/package)
    node.command(f'echo "{h}  {dest}"|sha256sum --quiet -c -')
    if not (root/rel).exists():
        (root/rel).parent.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(dir=(root/rel).parent) as t:
            # Created above from our own sealed receipt folder. Reject links, unknown paths and duplicates.
            expected=read_from_renderer(root,node,rel,digest)
            verify_tar(root/package,dict(expected['sha256'],**{'completed.json':digest}))
            subprocess.run(['tar','--no-same-owner','--zstd','-xf',str(root/package),'-C',t],check=True)
            Path(t).rename(root/rel)
    return h

def read_from_renderer(root,node,rel,digest):
    path=root/'control'/'remote_headers'/digest
    if not path.is_file():
        node.fetch(rel/'completed.json',path)
    require(sha(path)==digest,'remote native digest')
    result=read(path)
    require(all(not Path(n).is_absolute() and '..' not in Path(n).parts for n in result['sha256']), 'archive path')
    return result

def process(root,local,mode,row,primary,backup):
    s,t=int(row['train_seed']),int(row['scene_id'])
    name=f'{mode}_s{s}'
    token=key(mode,s,t)
    render=primary if mode=='D_CUR' else None
    term=Path('control/finals')/(token+'.json')
    manifest=Path('control/collected')/(token+'.json')
    mark=root/manifest
    if (local/manifest).is_file():
        signed=read(local/manifest)
        require(signed['mirrors']==2 and signed['verified'] and signed['key']==token,'existing collection')
        if render:
            primary.backup(manifest,local/manifest,sha(local/manifest))
        return
    final=wait_for(root,render,term)
    job=final['job']
    rel=Path('rollout/recog07')/name/str(t)
    p=Path('media/recog07')/name/str(t)
    pack=Path('evidence/recog07')/name/(str(t)+'.tar.zst')
    require(job['config_hash']==row['config_hash'] and job['mode']==mode and job['seed']==s and job['scene']==t
            and job['out']==str((render.path if render else root)/rel)
            and job['run_id']==root.name==local.name,'dispatch identity')
    require(shutil.disk_usage(root).free > 7<<30 and shutil.disk_usage(local).free > 240<<20, 'free space')
    print('RECEIVED',token,time.time(),flush=True)
    if render:
        compressed_fetch(root,render,rel,pack,final["receipt"])
    folder=root/rel
    require(sha(folder/'completed.json')==final['receipt'] and sha(folder/'results.json')==final['native'],'invalid terminal')
    with ThreadPoolExecutor(max_workers=2) as pool:
        a=pool.submit(archive,folder,root/pack)
        result=media(folder,root/p)
        info=a.result()
    ep=result['episode']
    require(ep['success']==final['success'] and int(ep['steps'])==final['steps']
            and job['checkpoint_sha256']==ep['checkpoint_sha256'] and job['config_hash']==ep['config_hash']
            and ep['correct_lift'] in (0,1) and not any(result['checks']['official_recheck_disagreements'].values()),
            'score discrepancy')
    with ThreadPoolExecutor(max_workers=3) as pool:
        copies=[pool.submit(node.backup,pack,root/pack,info['sha256']) for node in ((backup,) if render else (primary,backup))]
        reviewed=verify(folder,root/p,root/pack,info['sha256'])
        for task in copies:
            task.result()
    require(reviewed['archive_members_verified']==info['members'] and reviewed['receipt_sha256']==final['receipt']
            and reviewed['correct_lift']==ep['correct_lift'] and reviewed['requests']==result['checks']['verified_input_packets'],
            'independent media review')
    record=dict(key=token,mode=mode,seed=s,scene=t,success=ep['success'],steps=ep['steps'],
                correct_lift=ep['correct_lift'],receipt_sha256=final['receipt'],
                score_sha256=sha(root/p/'score.json'),movie_sha256=sha(root/p/'video.mp4'),archive=str(pack),
                archive_sha256=info['sha256'],members_verified=info['members'],bytes=info['bytes'],
                verified=info['verified'],mirrors=2,frames=ep['steps']+1)
    for sub in (rel,p):
        for src in (root/sub).iterdir():
            if src.is_file():
                durable(src,local/sub/src.name)
    durable(root/term,local/term)
    for base in (root,local):
        (base/manifest.parent).mkdir(parents=True,exist_ok=True)
        (base/'control/decoded').mkdir(parents=True,exist_ok=True)
        emit(base/'control/decoded'/(token+'.json'),(str_json(reviewed)+'\n').encode())
    emit(mark,(str_json(record)+'\n').encode())
    durable(mark,local/manifest)
    if render:
        primary.backup(manifest,mark,sha(mark))
    print('VERIFIED',token,ep['success'],ep['correct_lift'],ep['steps'],info['bytes'],time.time(),flush=True)
    # Original byte streams are durable on two independent stores. Free only our redundant staging copies.
    if not (s==0 and t==9000):
        migrate(root,render,rel,record)
        publish(root/manifest.parent/(token+'.migrated.json'),dict(sha256=sha(mark),time=time.time()))

def str_json(d):
    import json
    return json.dumps(d,sort_keys=True,allow_nan=False)

def main(root,local,mode,start,end):
    import cv2
    cv2.setNumThreads(1)
    require(os.environ['CUDA_VISIBLE_DEVICES']=='' and root!=local and root==root.resolve() and local==local.resolve()
            and root.name==local.name and root.name.startswith('table3_direct_temporal_'),'workspace')
    lock=(root/'control/locks'/('collect_'+mode+'.lock')).open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    primary=Destination('RENDER',root.name)
    backup=Destination('ARCHIVE',root.name)
    require(primary.host!=backup.host,'not two stores')
    jobs=[r for r in csvrows(root/'control/rollout_plan.csv') if r['mode']==mode]
    require(len(jobs)==60 and 0<=start<end<=len(jobs),'range')
    for row in jobs[start:end]:
        process(root,local,mode,row,primary,backup)

if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('root',type=Path)
    cli.add_argument('local',type=Path)
    cli.add_argument('mode',choices=NEW)
    cli.add_argument('start',type=int)
    cli.add_argument('end',type=int)
    main(**vars(cli.parse_args()))
