"""Freeze only the two Direct variants. No historical run is mutable from this module."""
from __future__ import annotations

import argparse
import re
from pathlib import Path

from adaptive_plan import digest, emit, encoded, read, require, sha, tabulate
from scripts.casr_st.protocol import (CACHE, CACHE_PLAN, LAYOUT, OLD_PROTOCOL, grid, verify_short)
from scripts.casr_st.spec import DIRECT_TEMPORAL, PARENT, SAMPLING, SCENES, TASK, config
from scripts.casr_direct_temporal.bank_audit import SHORT
from scripts.casr_direct_temporal.inventory import AD, ST, NEW, csvrows

ROOT=Path(__file__).resolve().parents[2]
REVISIONS=dict(adaptive_evidence="c9a37c55810116ac5284dec0be8b436d319578cc",
               current="1be564b6d3731a90cca03d1879436ecc857aa7a0",
               spatial_short="1ab5b29a2397063ed349577bdf742a09dd9d4676")
FILES=("protocol.json","parents.json","scenes.json","train_plan.csv","rollout_plan.csv","inventory.csv")
BOOT=dict(clusters="scene",n_bootstrap=10000,seed=20261229,quantiles=[.025,.975])
NATIVE=dict(physics_hz=100,control_hz=20,prefix=[0,4],max_steps=552,nominal=True,
            scorer="TaskSuccessMonitor",arm_max_rad=.005,gripper_max=.05,draw=0,
            action_offset=0,horizon=16,action_dim=8,proprio=9,midpoint_steps=10,calls=20)

def scope(run):
    require(DIRECT_TEMPORAL and PARENT=={m:"D" for m in NEW}
            and SAMPLING==dict(D_SHORT="short",D_CUR="current")
            and re.fullmatch(r"table3_direct_temporal_\d{8}_\d{6}",run.name), "outside supplement")

def parent_proofs(runs,audit):
    old=read(runs/ST/'control/parents.json')
    weights={(r['mode'],int(r['seed'])):r for r in csvrows(audit/'weight_readback.csv')}
    require(len(weights)==30, "incomplete readback")
    proofs={}
    for s in range(3):
        key=f'D_s{s}'
        p=old[key]
        for m,root in [('D',AD),('D_SPAVG',ST)]:
            folder=runs/root/'train'/TASK/f'{m}_s{s}'
            a,b=read(folder/'manifest.json'),read(folder/'completed.json')
            w=weights[m,s]
            require((a['mode'],a['task'],a['seed'])==(m,TASK,s) and a['rng']==[s+v for v in (1000,2000,3000)]
                    and a['init_tensors']==p['init_tensors'] and a['init_sha256']==digest(p['init_tensors'])==w['init']
                    and b['streams']==p['streams'] and a['stats_sha256']==p['stats_sha256']
                    and b['optimizer_steps']==8000 and a['batch']==128 and a['params']==24190218
                    and a['cache_sha256']==CACHE and a['architecture']=='adaptive_v1'
                    and b['sha256']['model.pt']==w['checkpoint'] and b['sha256']['manifest.json']==w['manifest']==sha(folder/'manifest.json')
                    and sha(folder/'completed.json')==w['receipt'] and sha(folder/'train.jsonl')==b['sha256']['train.jsonl'],
                    "unverified parent "+m)
            if m=='D':
                require(w['checkpoint']==p['checkpoint_sha256'] and w['receipt']==p['completed_sha256'], "wrong D origin")
        proofs[key]=dict(p,spatial_match=weights['D_SPAVG',s])
    return proofs

def freeze(run,runs,audit,revision,package):
    scope(run)
    c=run/'control'
    require(re.fullmatch('[0-9a-f]{40}',revision) and re.fullmatch('[0-9a-f]{64}',package), 'package identity')
    prior=runs/AD
    bank=prior/'cache'/TASK
    short=runs/ST/'short/cache'/TASK
    base=read(bank/'complete.json')
    bp=read(bank/'plan.json')
    require(sha(prior/'control/scenes.json')==LAYOUT and sha(prior/'control/protocol.json')==OLD_PROTOCOL
            and sha(bank/'complete.json')==CACHE and sha(bank/'plan.json')==CACHE_PLAN
            and bp['action_offset']==0 and bp['horizon']==16 and bp['hz']==20 and bp['state_dim']==9 and bp['no_vq']
            and bp['current_offsets']==[0]*4 and bp['past_offsets']==list(range(-31,0,2))
            and bp['touch_offsets']==list(range(-31,1)) and verify_short(short,base)==SHORT, "unverified bank")
    evidence=read(audit/'bank_readback.json')
    require(evidence['long']==CACHE and evidence['short']==SHORT and len(evidence['shards'])==90
            and all(r['history_different'] and r['instant_std']>0 and r['touch_std']>0 for r in evidence['shards'])
            and evidence['splits']==base['split_sha256'], "failed tactile or feature readback")
    parents=parent_proofs(runs,audit)
    original=read(prior/'control/protocol.json')
    params={k:original[k] for k in ("architecture","steps","batch","lr","optimizer","weight_decay","warmup",
            "clip","cosine_floor","precision","checkpoint","seeds","randomness","probes","present_offsets",
            "touch_offsets","model_init","midpoint_steps","horizon")}
    inv=audit/'inventory.csv'
    rows=csvrows(inv)
    require(len(rows)==756 and len({(r['mode'],r['train_seed'],r['scene_id']) for r in rows})==756
            and all(r['status']==('missing' if r['mode'] in NEW else 'reused') for r in rows), 'inventory')
    p=dict(run_id=run.name,base=REVISIONS,training_revision=revision,source_manifest=package,
           task=TASK,native_task='recog/07',parent_protocol_sha256=OLD_PROTOCOL,registry_sha256=LAYOUT,
           cache_sha256=CACHE,cache_plan_sha256=CACHE_PLAN,split_sha256=base['split_sha256'],sensor_sha256=base['sensor_sha256'],
           short_plan_sha256=sha(short/'plan.json'),short_replay_sha256=sha(short/'replay.npz'),
           banks=dict(current=CACHE,short=SHORT),past_offsets=dict(short=list(range(-16,0)),current=[]),
           second_read=dict(current='same present 64 preprojection tokens',short='strict past 64 tokens'),
           current_pool="float32 mean of paired current slots before projection, 32 tokens",
           history_mask='min(t,31)>0, real tactile history 32',train=[80,20933],val=[10,2318],
           appendix={f.name:sha(f) for f in audit.iterdir() if f.is_file()},parent_sha256=digest(parents),
           inventory_sha256=sha(inv),arms={m:config(m) for m in NEW},params=params,scenes=list(SCENES),
           official=NATIVE,pairing=BOOT,delta='variant minus long in percentage points',updates_limit=48000,
           terminal_limit=120,schedule='fixed scene rotation and cyclic seed order within each variant',
           equipment=dict(D_SHORT='RTX 5090',D_CUR='L20',training='H200',worker='H200'),
           analysis='all valid native terminals, paired by scene and seed; no outcome-dependent retries')
    train,rollout=grid(p)
    for name,data,ids in [('models',train,['mode','train_seed']),('episodes',rollout,['mode','train_seed','scene_id'])]:
        def keys(records):
            return {tuple(str(r[k]) for k in ids) for r in records}
        for status in ('expected','missing'):
            expected=csvrows(audit/f'{status}_{name}.csv')
            require(len(data)==len(keys(data))==len(expected) and keys(expected)==keys(data), 'incorrect target set')
    for name,data in zip(FILES,(encoded(p),encoded(parents),(prior/'control/scenes.json').read_bytes(),
                                tabulate(train),tabulate(rollout),inv.read_bytes())):
        emit(c/name,data)
    emit(c/'frozen.json',encoded({name:sha(c/name) for name in FILES}))
    emit(c/'frozen_manifest.json',encoded(dict(files=read(c/'frozen.json'),frozen_sha256=sha(c/'frozen.json'),
             source_revision=revision,source_sha256=package,inventory=p['appendix'])))
    check(c,TASK,'D_CUR',0)
    print('FROZEN',sha(c/'frozen.json'),digest(p),len(train),len(rollout))

def check(c,task,mode,seed,scene=None):
    scope(c.parent)
    require(task==TASK and mode in NEW and type(seed) is int and seed in range(3)
            and (scene is None or type(scene) is int and scene in SCENES),'invalid supplement key')
    signed=read(c/'frozen.json')
    p=read(c/'protocol.json')
    require(set(signed)==set(FILES) and signed['scenes.json']==LAYOUT and p['registry_sha256']==LAYOUT
            and p['base']==REVISIONS and p['parent_protocol_sha256']==OLD_PROTOCOL
            and p['arms']=={m:config(m) for m in NEW} and p['task']==TASK and p['scenes']==list(SCENES)
            and p['inventory_sha256']==signed['inventory.csv'] and p['parent_sha256']==signed['parents.json']
            and p['banks']==dict(current=CACHE,short=SHORT) and p['updates_limit']==48000 and p['terminal_limit']==120
            and p['official']==NATIVE and p['pairing']==BOOT and p['params']['steps']==8000 and p['params']['batch']==128
            and p['past_offsets']==dict(short=list(range(-16,0)),current=[]),'protocol mismatch')
    for name,rows in zip(('train_plan.csv','rollout_plan.csv'),grid(p)):
        require((c/name).read_bytes()==tabulate(rows),'unsigned extra key')
    return p

if __name__=='__main__':
    cli=argparse.ArgumentParser()
    for k in ('run','runs','audit'):
        cli.add_argument(k,type=Path)
    cli.add_argument('revision')
    cli.add_argument('package')
    freeze(**vars(cli.parse_args()))
