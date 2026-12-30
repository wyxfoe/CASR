"""Issue a finite scene-ordered lane to one renderer, with immutable per-model acceptance."""
from pathlib import Path
import argparse, os, fcntl, time, socket, shutil
from adaptive_plan import sha, emit, encoded, read, require, authorize
from scripts.casr_st.controller.issue import alive, acknowledge, read_pid, key, room_for_next
from scripts.casr_st.spec import TASK, config, SAMPLING
from scripts.casr_direct_temporal.gates import check_release
from scripts.casr_direct_temporal.inventory import NEW,csvrows
from recog07_freeze_rollout_io import publish

def bind(run,mode,seed):
    name=f'{mode}_s{seed}'
    c=run/'control'
    plan=authorize(run,TASK,mode,seed)
    p=read(c/'protocol.json')
    snap=run/'train'/TASK/name
    proof=read(c/f'deploy_{TASK}_{name}.json')
    done=read(snap/'completed.json')
    passed=read(c/f'accepted_{name}.json')
    check_release(run,mode,seed,proof)
    require(passed['receipt']==sha(snap/'completed.json') and passed['engineering_accepted']
            and passed['protocol_sha256']==sha(c/'protocol.json') and done['steps']==done['optimizer_steps']==8000
            and done['git']==proof['train_revision']==p['training_revision']
            and done['config_hash']==plan['config_hash'] and done['split_sha256']==p['split_sha256']
            and done['cache_sha256']==proof['bank_sha256']==p['banks'][SAMPLING[mode]]
            and done['sha256']['model.pt']==proof['checkpoint_sha256']==sha(snap/'model.pt')
            and all(sha(snap/f)==h for f,h in done['sha256'].items() if f!='resume.pt'), 'endpoint identity')
    info=dict(checkpoint_sha256=proof['checkpoint_sha256'],revision=proof['revision'],cache_sha256=done['cache_sha256'],
              train_revision=done['git'],**config(mode),train_hash=done['config_hash'],
              protocol_sha256=sha(c/'protocol.json'),split_sha256=done['split_sha256'])
    dest=c/'registry'/(name+'.json')
    dest.parent.mkdir(exist_ok=True)
    emit(dest,encoded(info))
    print(name,sha(dest),flush=True)

def schedule(run,mode,pins):
    c=run/'control'
    grid=csvrows(c/'rollout_plan.csv')
    require(len(grid)==120 and [int(r['order']) for r in grid]==list(range(120)),'grid order')
    rows=[r for r in grid if r['mode']==mode]
    require(len(rows)==60 and len({(r['train_seed'],r['scene_id']) for r in rows})==60,'duplicate job')
    jobs=[]
    for row in rows:
        seed,scene=int(row['train_seed']),int(row['scene_id'])
        name=f'{mode}_s{seed}'
        path=c/'registry'/(name+'.json')
        if name not in pins:
            jobs.append(None)
            continue
        require(sha(path)==pins[name],'changed deployment record')
        ref=read(path)
        require(ref['train_hash']==row['train_hash'] and ref['protocol_sha256']==sha(c/'protocol.json') and
                ref['revision']==ref['train_revision']==read(c/'protocol.json')['training_revision'] and
                all(ref[k]==v for k,v in config(mode).items()) and row['run_id']==run.name,'changed dispatch')
        jobs.append(dict(task=TASK,run_id=run.name,mode=mode,seed=seed,scene=scene,train_seed=seed,
                         scene_seed=scene,group=row['queue'],attempt=1,order=int(row['order']),config_hash=row['config_hash'],
                         out=str(run/'rollout'/TASK/name/str(scene)),**ref))
    return jobs

def issue(run,session,mode,signature,start,end):
    c=run/'control'
    (c/'locks').mkdir(exist_ok=True)
    lock=(c/'locks'/('dispatch_'+mode+'.lock')).open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    release=c/'registry'/(signature+'.json')
    require(sha(release)==signature and 0<=start<end<=60,'unsigned range')
    jobs=schedule(run,mode,read(release))
    require(all(jobs[:end]), 'unregistered key')
    directory=run/f'queue_{session}'
    require(directory.resolve(strict=True).parent==run and (run/(session+'.sock')).is_socket(),'wrong session')
    lease=c/'leases'/session
    desktop=(lease/'kit.sha256').is_file()
    require((mode=='D_SHORT')==desktop and os.environ['CASR_DIRECT_TEMPORAL']=='1','wrong renderer')
    for d in ('finals','collected','claims'):
        (c/d).mkdir(exist_ok=True)
    for job in jobs[:start]:
        token=key(mode,job['seed'],job['scene'])
        require(read(c/'finals'/(token+'.json'))['job']==job,'unconfirmed earlier terminal')
    if start:
        first=key(mode,jobs[0]['seed'],jobs[0]['scene'])
        require(read(c/'collected'/(first+'.json'))['verified'],'first archive unverified')
    else:
        require(end==1,'inspect first native record before continuing')
    for i in range(start,end):
        job=jobs[i]
        while not room_for_next(run,jobs,i):
            alive(c,session)
            time.sleep(3)
        device=alive(c,session)
        token=key(mode,job['seed'],job['scene'])
        claim=c/'claims'/token
        require(not any(os.path.lexists(directory/x) for x in ('ready.json','active.json','done.json','STOP'))
                and not os.path.lexists(job['out']) and not (c/'finals'/(token+'.json')).exists(),'existing grant or terminal')
        authorize(run,TASK,mode,job['seed'],job['scene'])
        claim.mkdir()
        issued=dict(session=session,renderer_gpu=device,host=socket.gethostname(),pid=os.getpid(),lease=session,
                    dispatch=signature,issuer='master',time=time.time(),dispatch_sha256=sha(Path(__file__)))
        publish(claim/'claimed.json',dict(job=job,**issued))
        publish(directory/'ready.json',job)
        print('CLAIM',token,issued['time'],flush=True)
        deadline=time.monotonic()+1800
        running=False
        while True:
            active=(directory/'active.json').exists()
            if active and not running:
                publish(claim/'running.json',dict(renderer=read_pid(c,session),time=time.time()))
                running=True
            if (directory/'done.json').is_file():
                require(read(directory/'done.json').get('ok') is True,'fault, reconcile before reissue')
                if not active:
                    break
            require(time.monotonic()<deadline,'timeout, do not reissue')
            alive(c,session)
            time.sleep(.2)
        acknowledge(run,job,directory,claim,issued)
    if end==60:
        (directory/'STOP').touch(exist_ok=False)

if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('run',type=Path)
    a.add_argument('mode',choices=NEW)
    sub=a.add_subparsers(dest='op',required=True)
    b=sub.add_parser('bind')
    b.add_argument('seed',type=int)
    i=sub.add_parser('issue')
    i.add_argument('session')
    i.add_argument('signature')
    i.add_argument('start',type=int)
    i.add_argument('end',type=int)
    kw=vars(a.parse_args())
    (bind if kw.pop('op')=='bind' else issue)(**kw)
