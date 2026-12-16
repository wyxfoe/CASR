"""Path-specific tactile substitution and label-defined visual masking.

Only the query branch or the direct residual is changed. The native model
and checkpoint are immutable. Conditions in a comparison share sampler noise.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from action_diagnostics import save_arrays, save_json
from openvitac_fm import (ROOT, TASKS, condition, digest, load_data, sample, sha,
                          split_episodes, statistics, windows)
from openvitac_readout import bind_velocity, build_readout, load_tokens
from openvitac_retrieval import CODES, MODES, SEEDS, load_pair

PLATES = {'soft':1, 'light':1, 'hard':0, 'heavy':0}
# Head camera, last spatial row of a 4x4 token grid, zero-based.
YELLOW, BLUE = 13, 14


def labels_for(root, task, ids):
    if task == 'pull_drawer':
        return np.full(len(ids),-1,dtype=int)
    p = root/'data/Simulation/GelSight_mini'/task/'meta/conversion_manifest.jsonl'
    labels = {r['episode_index']:PLATES[r['source_task']]
              for r in map(json.loads,p.read_text().splitlines())}
    return np.asarray([labels[int(k)] for k in ids[:,0]])


def matched_donors(data, names, conditions, ids, labels, train_labels, scale):
    """Match training episodes by the current and past state at the same frame.

    No outcome or future target is read. Class labels define contrasts only.
    """
    train_ids = np.asarray([int(n.split('_')[-1]) for n in names])
    if (set(ids[:,0]) & set(train_ids) or len(train_ids)!=len(train_labels)
            or len(conditions)!=len(ids) or (scale<=0).any()):
        raise ValueError('invalid train/validation separation or scale')
    roles = ['other'] if (labels < 0).all() else ['same','other']
    donors = {k:np.full_like(ids,-1) for k in roles}
    distances = {k:np.full(len(ids),np.inf) for k in roles}
    for t in np.unique(ids[:,1]):
        dest = np.flatnonzero(ids[:,1] == t)
        use = np.asarray([len(data[n]) > t for n in names])
        if not use.any():
            raise ValueError('no eligible training donor at frame '+str(t))
        histories = np.stack([data[n][max(0,t-8):t+1] for n,ok in zip(names,use) if ok])
        cond = condition(histories)
        dist = np.sqrt(np.square((conditions[dest,None] - cond[None]) / scale).mean(-1))
        for k in roles:
            d = dist.copy()
            if len(roles)>1:
                same = labels[dest,None] == train_labels[None,use]
                d[same if k=='other' else ~same] = np.inf
            index = d.argmin(axis=1)
            distances[k][dest] = d[np.arange(len(index)),index]
            donors[k][dest] = np.stack([train_ids[use][index],ids[dest,1]],axis=1)
    if any(not np.isfinite(d).all() for d in distances.values()):
        raise ValueError('no eligible matched donors')
    return donors,distances


def keep_mask(labels, target=True):
    """Remove only the two head tokens corresponding to one physical plate."""
    if not torch.all((labels==0)|(labels==1)):
        raise ValueError('unknown plate label')
    which = labels if target else 1-labels
    slots = YELLOW + which[:,None] + torch.tensor([0,16],device=labels.device)
    keep = torch.ones((len(labels),64),dtype=torch.bool,device=labels.device)
    return keep.scatter_(1,slots,False)


def path_readout(casr,h,z_residual,mem,*,z_query=None,mask=None,attn=False):
    """Run the trained CASR unchanged, substituting only the input to norm_q."""
    if casr.training:
        raise RuntimeError('interventions require eval mode')
    if z_query is None or not casr.uses_tactile_query:
        return casr(h,z_residual,mem,mem_mask=mask,return_attn=attn)
    def replace(module, inputs):
        hn = casr.norm_h(h)
        zn = casr.norm_z(z_query)
        ch = casr._mha(casr.q_act(hn),casr.k_tac(zn),casr.v_tac(zn))
        return (hn+casr.drop(ch),)
    hook = casr.norm_q.register_forward_pre_hook(replace)
    try:
        return casr(h,z_residual,mem,mem_mask=mask,return_attn=attn)
    finally:
        hook.remove()


def selection(a,b,labels):
    """Fixed hidden state, native vs donor. Average the per-head/slot TV."""
    delta = a-b
    grid = delta.reshape(*delta.shape[:-1],2,2,16)
    out = dict(video_tv=0.5*delta.abs().sum(-1).mean((1,2)),
               head_change=grid[:,:,:,0].sum((-1,-2)).mean((1,2)),
               latest_change=grid[:,:,:,:,1].sum((-1,-2)).mean((1,2)))
    if labels is not None:
        mass = grid[:,:,:,0].sum(-2).mean((1,2))
        out['target_minus_other_change'] = (mass[:,BLUE]-mass[:,YELLOW])*(2*labels-1)
    return out


def specifications(has_labels):
    # Each entry names the query source, residual source and removed plate.
    cases = {'native':('true','true',None),'q_other':('other','true',None),
             'r_other':('true','other',None)}
    if has_labels:
        cases.update(q_same=('same','true',None), r_same=('true','same',None))
        for region in ('target','foil'):
            cases[region] = ('true','true',region)
            cases['q_other_'+region] = ('other','true',region)
    return cases


@torch.inference_mode()
def run_case(model, c, noise, mem, zs, labels, spec, nfe, observe=False):
    q,r,region = spec
    mask = None if region is None else keep_mask(labels,region=='target')
    casr = model['casr']
    stats = {}
    step = 0
    def read(h,z,m):
        nonlocal step
        capture = observe and step==nfe  # call 10/20 starts at flow time .5
        step += 1
        value = path_readout(casr,h,z,m,z_query=zs[q] if q!=r else None,
                             mask=mask,attn=capture)
        if capture:
            value, native = value
            for key in zs:
                if key=='true':
                    continue
                _, other = path_readout(casr,h,z,m,z_query=zs[key],attn=True)
                change = selection(native['video'],other['video'],labels)
                stats.update({key+'_'+k:v for k,v in change.items()})
        return value
    fn = bind_velocity({'net':model['net'],'casr':read},zs[r],mem)
    pred = sample(fn,c,noise,nfe)
    if step != 2*nfe or (observe and not stats):
        raise AssertionError('velocity call count mismatch')
    return pred, stats


def plate_coverage(root,task,ids):
    """Check the two head-camera cells from decoded RGB, independently of policy."""
    import cv2
    path = root/'data/Simulation/GelSight_mini'/task/'videos/chunk-000/observation.images.head'
    scores = []
    for eid in np.unique(ids[:,0]):
        video = cv2.VideoCapture(str(path / f'episode_{eid:06d}.mp4'))
        # Every source frame used by the causal four-frame clips.
        end = (ids[ids[:,0]==eid,1]//4)*4
        frame_ids = set(np.maximum(0,end[:,None]+np.array([-6,-4,-2,0])).ravel())
        try:
            for i in range(max(frame_ids)+1):
                ok,bgr = video.read()
                if not ok:
                    raise ValueError('short head camera recording')
                if i not in frame_ids:
                    continue
                h,w = bgr.shape[:2]
                hue,sat,val = cv2.split(cv2.cvtColor(bgr[3*h//4:],cv2.COLOR_BGR2HSV))
                color = (sat>100) & (val>90)
                yellow = color & (hue>=17) & (hue<=40)
                blue = color & (hue>=76) & (hue<=110)
                scores.append([yellow[:,w//4:w//2].mean(),blue[:,w//2:3*w//4].mean(),
                               yellow[:,w//2:3*w//4].mean(),blue[:,w//4:w//2].mean()])
        finally:
            video.release()
    values = np.array(scores)
    return dict(frames=len(values), min_color_fraction=.02,
                yellow_visible=float((values[:,0]>.02).mean()),
                blue_visible=float((values[:,1]>.02).mean()),
                mean_fraction_yellow_blue_and_off_cells=values.mean(0).tolist())


def experiment_inputs(root,task,device):
    data,hashes = load_data(root/'data',task)
    split = split_episodes(data)
    c,y,ids = windows(data,split['val'])
    tr,ty,_ = windows(data,split['train'])
    train_ids = np.asarray([[int(n.split('_')[-1]),0] for n in split['train']])
    labels = labels_for(root,task,ids)
    donors,dist = matched_donors(data,split['train'],c,ids,labels,
                        labels_for(root,task,train_ids),statistics(tr,ty)['cs'])
    bank = load_tokens(root/'cache_v1'/task,task,split,hashes,device)
    keys = {k:bank[2](v) for k,v in dict(true=ids,**donors).items()}
    return data,hashes,c,y,ids,labels,donors,dist,bank,keys

@torch.inference_mode()
def evaluate_arm(model, ck, bundle, original, device):
    _,_,c,y,ids,labels,donors,dist,bank,keys = bundle
    cfg = ck['config']
    model.load_state_dict(ck['state_dict'],strict=True)
    model.eval()
    norm = {k:v.to(device) for k,v in ck['norm'].items()}
    cond = (torch.as_tensor(c,device=device)-norm['cm'])/norm['cs']
    has_labels = bool((labels>=0).all())
    label = torch.as_tensor(labels,device=device) if has_labels else None
    cases = specifications(has_labels)
    results = {k:[] for k in cases}
    diag = {}
    for draw in range(cfg['draws']):
        z = torch.randn(y.shape,device=device,generator=torch.Generator(device=device).manual_seed(draw))
        preds = {k:[] for k in cases}
        obs = {}
        for start in range(0,len(ids),512):
            sl = slice(start,start+512)
            mem = model['memory'].project(bank[0][keys['true'][sl,0]].float())
            zs = {k:bank[1][v[sl,1]].float() for k,v in keys.items()}
            for key,spec in cases.items():
                value, stats = run_case(model,cond[sl],z[sl],mem,zs,
                                    label[sl] if has_labels else None,spec,cfg['nfe'],key=='native')
                preds[key].append(value)
                for name,vec in stats.items():
                    obs.setdefault(name,[]).append(vec)
        for name,v in preds.items():
            results[name].append((torch.cat(v)*norm['ys']+norm['ym']).cpu().numpy())
        for name,v in obs.items():
            diag.setdefault(name,[]).append(torch.cat(v).cpu().numpy())
    arrays = {k:np.stack(v) for k,v in {**results,**diag}.items()}
    if not all(np.isfinite(v).all() for v in arrays.values()):
        raise ValueError('nonfinite intervention')
    if cfg['readout']=='parallel':
        for case in cases:
            if case.startswith('q_'):
                ref = cases[case][2] or 'native'
                np.testing.assert_array_equal(arrays[case],arrays[ref])
        np.testing.assert_array_equal(arrays['other_video_tv'],0)
    native = arrays['native']
    delta = float(np.abs(native-original).max())
    def joint(p):
        return float(np.sqrt(np.square(p[:,:,:,:7].astype('d')-y[None,:,:,:7]).mean())*1000)
    check = dict(replay_native_rmse=joint(native), recorded_native_rmse=joint(original),
                 max_abs_difference=delta, same_prediction=bool(np.array_equal(native,original)),
                 gate=float(model['casr'].tac_gate.item()))
    # All contrasts are within a common replay device, including H20 exports.
    return arrays,check


def evaluate_task(root,task,out,device,seeds):
    bundle = experiment_inputs(root,task,device)
    data,hashes,c,y,ids,labels,donors,dist,_,_ = bundle
    folder = out/CODES[task]
    folder.mkdir(exist_ok=True)
    if not (folder/'windows.npz').exists():
        save_arrays(folder/'windows.npz',ids=ids,labels=labels,target=y,
                 **{'donor_'+k:v for k,v in donors.items()},**{'distance_'+k:v for k,v in dist.items()})
    with np.load(folder/'windows.npz') as old:
        for key,value in dict(ids=ids,target=y,labels=labels,
                              **{'donor_'+k:v for k,v in donors.items()}).items():
            np.testing.assert_array_equal(old[key],value)
    if not (folder/'design.json').exists():
        extra = {} if task=='pull_drawer' else dict(visibility=plate_coverage(root,task,ids))
        save_json(folder/'design.json',dict(task=task,windows=len(y),trajectories=len(set(ids[:,0])),
                        cases=specifications(task!='pull_drawer'), data_sha256=digest(hashes),
                        assignment_sha256=sha(folder/'windows.npz'), **extra))
    models = {mode:build_readout(mode,32,device) for mode in MODES}
    for seed in seeds:
        meta,preds,paths = load_pair(root,task,seed,data,hashes)
        for mode in MODES:
            start = time.monotonic()
            name = folder / f'{mode}_s{seed}'
            path = paths[mode] / 'policy.pt'
            script_hash = sha(__file__)
            if name.with_suffix('.json').exists():
                recorded = json.loads(name.with_suffix('.json').read_text())
                if (recorded['weights']!=sha(path) or recorded['code']!=script_hash
                        or recorded['arrays']!=sha(name.with_suffix('.npz'))):
                    raise ValueError('existing intervention record mismatch')
                print(name,'already verified',flush=True)
                continue
            ck = torch.load(path,map_location='cpu',weights_only=True)
            if (ck['config']!=meta[mode]['config'] or ck['split_sha256']!=meta[mode]['split_sha256']
                    or ck['code']!=meta[mode]['source_sha256'] or ck['steps']!=10000):
                raise ValueError('checkpoint and manifest differ')
            for src in ('tacloop/casr.py','tacloop/video_memory.py','openvitac_fm.py'):
                file = ROOT/src if '/' in src else ROOT/'scripts'/src
                if sha(file)!=ck['code'][src]:
                    raise ValueError('changed model source '+src)
            arrays,check = evaluate_arm(models[mode],ck,bundle,preds[mode],device)
            save_arrays(name.with_suffix('.npz'),**arrays)
            save_json(name.with_suffix('.json'),dict(task=task,mode=mode,seed=seed,
                      runtime_device=torch.cuda.get_device_name(device) if device.type=='cuda' else 'cpu',
                      original_device=meta[mode]['device'],weights=sha(path),code=script_hash,
                      arrays=sha(name.with_suffix('.npz')),seconds=time.monotonic()-start,**check))
            print(name, check, round(time.monotonic()-start,1),'seconds',flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--tasks',nargs='+',choices=TASKS,default=TASKS)
    parser.add_argument('--seeds',nargs='+',type=int,choices=SEEDS,default=SEEDS)
    parser.add_argument('--device',default='cuda:0')
    args=parser.parse_args()
    torch.set_num_threads(3)
    device=torch.device(args.device)
    if device.type=='cuda':
        torch.cuda.set_device(device)
        torch.set_float32_matmul_precision('high')
    args.out.mkdir(parents=True,exist_ok=True)
    for task in args.tasks:
        evaluate_task(args.root,task,args.out,device,args.seeds)


if __name__ == '__main__':
    main()
