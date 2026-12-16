"""A physical test of the lift-to-carry decision on OpenViTac Weight.

One official expert prefix, then 48 live 60 Hz setpoints from each policy.
The test uses a 2 x 2 factorial of mass and plate position. Simulation labels,
privileged poses and the scripted controller never cross the policy boundary.
"""
from __future__ import annotations

import argparse
from collections import deque
from dataclasses import replace
import hashlib
import io
import json
import os
from pathlib import Path
import socket
import struct
import subprocess
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PREFIX = 510  # pregrasp (180), descend (120), close (60), lift (150)
EXEC = 8
REPLANS = 6
MODES = ('parallel','hybrid')


def change_layout(task, swap):
    """Exchange only the two goal positions, including their support geometry."""
    if not swap:
        return task
    plates = {a.id:a.pos for a in task.actors if a.id in ('blue_plate','yellow_plate')}
    if set(plates)!={'blue_plate','yellow_plate'}:
        raise ValueError('unexpected plate geometry')
    other = {'blue_plate':'yellow_plate','yellow_plate':'blue_plate'}
    actors = tuple(replace(a,pos=plates[other[a.id]]) if a.id in plates else a for a in task.actors)
    return replace(task,actors=actors)


def observe(obs):
    import cv2
    cams = np.stack([cv2.resize(obs.images[k][:,:,:3], (256,256), interpolation=cv2.INTER_AREA)
                     for k in ('head','wrist')])
    if obs.tactile is None or not obs.tactile.tactile_marker_rgb:
        raise ValueError('GSmini tactile marker stream required')
    pads = np.stack([cv2.resize(cv2.cvtColor(obs.tactile.tactile_marker_rgb[side][:,:,:3],
                                   cv2.COLOR_RGB2GRAY),(16,28),interpolation=cv2.INTER_AREA)
                     for side in ('left','right')])
    if cams.dtype!=np.uint8 or pads.dtype!=np.uint8:
        raise ValueError('unrecognized observation dtype')
    return np.asarray(obs.state,dtype=np.float32).copy(),cams,pads


def pack_history(history):
    if len(history)!=32:
        raise ValueError('incomplete sensor history')
    state,images,pads=zip(*history)
    return dict(state=np.stack(state[-9:]),
                rgb=np.stack([images[i] for i in (-7,-5,-3,-1)]),
                touch=np.stack(pads))


def send(sock,**arrays):
    # Local inherited socket only. The payload contains plain numeric arrays.
    buf=io.BytesIO()
    np.savez(buf,**arrays)
    packet=buf.getvalue()
    sock.sendall(struct.pack('!I',len(packet))+packet)


def receive(sock):
    def read(n):
        data=bytearray()
        while len(data)<n:
            chunk=sock.recv(n-len(data))
            if not chunk:
                raise EOFError('inference connection closed')
            data.extend(chunk)
        return data
    length=struct.unpack('!I',read(4))[0]
    if length>16*1024*1024:
        raise ValueError('unexpected inference packet')
    with np.load(io.BytesIO(read(length)),allow_pickle=False) as archive:
        return dict(archive)


class SensorPolicy:
    """Reuse the training encoders, simulator calibration and original FM inference."""
    def __init__(self,root):
        import torch
        from openvitac_fm import sha,source_hashes
        from openvitac_readout import build_readout
        from openvitac_retrieval import run_directory
        sys.path.insert(0,str(ROOT))
        from scripts.train_policy import FrozenTactileTokenizer
        from tacloop.video_memory import VideoMemory
        torch.set_num_threads(3)
        torch.set_float32_matmul_precision('high')
        self.dev=torch.device('cuda:0')
        self.rng=torch.Generator(device=self.dev)
        self.nets={}
        task='weight_classify'
        cache=root/'cache_v1'/task
        meta=json.loads((cache/'complete.json').read_text())
        tok=ROOT/'runs/tactile_ae_v3.pt'
        if sha(tok)!=meta['ae'] or sha(cache/'sensor.npz')!=meta['checksums']['sensor.npz']:
            raise ValueError('unexpected tactile calibration')
        self.tokenizer=FrozenTactileTokenizer(torch.load(tok,map_location='cpu',weights_only=True))
        if not self.tokenizer.no_vq:
            raise ValueError('continuous tokenizer required')
        with np.load(cache/'sensor.npz') as z:
            self.tokenizer.rest.copy_(torch.from_numpy(z['rest']).reshape(1,2,1,1,28,16))
            self.tokenizer.scale=float(z['scale'])
        self.tokenizer.to(self.dev).eval()
        for mode in MODES:
            path=run_directory(root,task,mode,0)
            cfg=json.loads((path/'manifest.json').read_text())
            done=json.loads((path/'completed.json').read_text())
            if (cfg['feature_sha256']!=sha(cache/'complete.json') or
                    sha(path/'policy.pt')!=done['checkpoint_sha256']):
                raise ValueError('unpaired or incomplete run')
            ck=torch.load(path/'policy.pt',map_location='cpu',weights_only=True)
            if (ck['config']['readout']!=mode or ck['config']['task']!=task or
                    ck['config']['seed']!=0 or ck['steps']!=10000 or
                    any(ck['code'][k]!=v for k,v in source_hashes().items())):
                raise ValueError('unexpected model')
            model=build_readout(mode,32,self.dev)
            model.load_state_dict(ck['state_dict'],strict=True)
            self.nets[mode]=(model.eval(),{k:v.to(self.dev) for k,v in ck['norm'].items()},
                             ck['config']['nfe'])
        self.vm=VideoMemory(t_slots=2).to(self.dev).eval()

    def predict(self,state,rgb,touch,mode,iteration):
        import torch
        from openvitac_fm import condition, sample
        from openvitac_policy import sim_state,sim_targets
        from openvitac_readout import bind_velocity
        if state.shape!=(9,8) or rgb.shape!=(4,2,256,256,3) or touch.shape!=(32,2,28,16):
            raise ValueError('unexpected model inputs')
        net,norm,nfe=self.nets[MODES[int(mode)]]
        if int(iteration)==0:
            self.rng.manual_seed(0)
        with torch.inference_mode():
            c=condition(np.stack([sim_state(q) for q in state]))[None]
            c=(torch.as_tensor(c,device=self.dev)-norm['cm'])/norm['cs']
            v=torch.as_tensor(rgb,device=self.dev).permute(1,0,4,2,3)[None].contiguous().float()/255
            with torch.autocast('cuda',dtype=torch.bfloat16):
                pooled=self.vm.encode_pooled(v)
            mem=net['memory'].project(pooled.half().float())
            x=torch.as_tensor(touch,device=self.dev).transpose(0,1)[None]
            x=x.repeat_interleave(8,-1).repeat_interleave(8,-2).float()/255
            tac=self.tokenizer.encode_tactile(x).half().float()
            z=torch.randn((1,16,8),device=self.dev,generator=self.rng)
            velocity=bind_velocity(net,tac,mem)
            block=(sample(velocity,c,z,nfe)*norm['ys']+norm['ym'])[0].cpu().numpy()
        return dict(targets=sim_targets(block[:EXEC]),block=block)


def serve(fd,root):
    with socket.socket(fileno=fd) as sock:
        policy=SensorPolicy(root)
        send(sock,ready=True)
        while True:
            packet=receive(sock)
            if 'stop' in packet:
                return
            send(sock,**policy.predict(**packet))


def block_pose(env,obs):
    """Measurement available only to the scorer. Prefer the deformable body."""
    prim=env.randomization.contact_object
    name=prim.rsplit('/',1)[-1]
    if obs.tactile is not None:
        obj=obs.tactile.objects.get(name)
        if obj is not None and obj.valid:
            return np.asarray(obj.pose_xyzw[:3],dtype='f').copy(),'tactile_object'
    return np.asarray(env.scene.object_pose(prim)[0],dtype='f'),'scene'


def result_metrics(obj,ee,goal):
    sign=np.sign(goal[1]-obj[0,1])
    lateral=sign*(obj[-1,1]-obj[0,1])
    delta_xy=(np.linalg.norm(goal[:2]-obj[0,:2])-np.linalg.norm(goal[:2]-obj[-1,:2]))
    return dict(start_object_z_mm=float(obj[0,2]*1000),end_object_z_mm=float(obj[-1,2]*1000),
                signed_object_y_mm=float(1000*lateral),signed_hand_y_mm=float(1000*sign*(ee[-1,1]-ee[0,1])),
                distance_reduction_mm=float(1000*delta_xy),
                start_object_xyz=obj[0].tolist(),end_object_xyz=obj[-1].tolist(),
                start_hand_xyz=ee[0].tolist(),end_hand_xyz=ee[-1].tolist())


def trial(env,task,seed,swap,mode,sock,folder):
    t0=time.monotonic()
    obs=env.reset(seed=seed)
    expert=task.expert(task)
    hist=deque(maxlen=32)
    for tick in range(1,PREFIX+1):
        action=expert.step(env.scene)
        if action is None or expert.steps.index>=4:
            raise ValueError('the expert must stop before the first carry command')
        obs=env.step(action).obs
        if tick>=PREFIX-62 and (tick-PREFIX)%2==0:
            hist.append(observe(obs))
    if expert.steps.index!=3:
        raise ValueError('expected lift phase')
    del expert
    poses,ee,states,commands,inputs,preds,sources=[],[],[],[],[],[],[]
    def log(obs):
        pos,src=block_pose(env,obs)
        poses.append(pos)
        sources.append(src)
        ee.append(np.asarray(obs.ee_pos).copy())
        states.append(np.array(obs.state,copy=True))
    log(obs)
    for step in range(REPLANS):
        packet=pack_history(hist)
        inputs.append(packet)
        send(sock,**packet,mode=MODES.index(mode),iteration=step)
        result=receive(sock)
        preds.append(result['block'])
        for cmd in result['targets']:
            for _ in range(2):
                obs=env.step(cmd).obs
                commands.append(cmd)
                log(obs)
            hist.append(observe(obs))
    label=env.randomization.metadata['weight_label']
    plate=env.randomization.metadata['target_plate']
    goal=np.asarray(env.scene.object_pose(plate)[0])
    record=dict(mode=mode,scene_seed=seed,swapped=swap,weight=label,target=plate,
                goal=goal.tolist(),prefix_ticks=PREFIX,learned_ticks=len(commands),
                pose_source=sorted(set(sources)),seconds=time.monotonic()-t0,
                **result_metrics(np.stack(poses),np.stack(ee),goal))
    if len(commands)!=REPLANS*EXEC*2:
        raise ValueError('unexpected learned horizon')
    with (folder/'trace.npz').open('xb') as f:
        np.savez_compressed(f,object_xyz=poses,ee=ee,measured=states,commands=commands,
                            predictions=preds,**{k:np.stack([p[k] for p in inputs]) for k in inputs[0]})
    with (folder/'result.json').open('x') as f:
        json.dump(record,f,indent=2,allow_nan=False)
    print('TRANSFER',record,flush=True)
    return record


def simulate(args,sock):
    import openvitac_sim as sim
    from openvitac_cli.runner import resolve_task
    base=resolve_task('weight_classification',sensor='gsmini')
    sim.require_tactile_worker(base.actors,tactile_worker=True)
    records=[]
    with sim.launch(dt=1/120) as sim_cfg:
        for swap in (False,True):
            task=change_layout(base,swap)
            with sim.Env(task,sim_cfg,evaluate_success=False) as env:
                for seed in (0,1):
                    # Balance ordering. Both arms get the same expert reset and flow seed.
                    modes=MODES if seed!=int(swap) else MODES[::-1]
                    for mode in modes:
                        name=f'layout{int(swap)}_scene{seed}_{mode}'
                        folder=args.out/name
                        folder.mkdir()
                        print('START',name,flush=True)
                        records.append(trial(env,task,seed,swap,mode,sock,folder))
        # Kit can exit the interpreter during launcher shutdown.
        send(sock,stop=True)
        with (args.out/'summary.json').open('x') as f:
            json.dump(records,f,indent=2,allow_nan=False)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--out',type=Path)
    p.add_argument('--worker-python')
    p.add_argument('--serve',type=int)
    a=p.parse_args()
    a.root=a.root.resolve()
    if a.serve is not None:
        serve(a.serve,a.root)
        return
    if a.out is None or not a.worker_python:
        p.error('expected a new output path and the training Python executable')
    a.out=a.out.resolve()
    a.out.mkdir(parents=True,exist_ok=False)
    def sha(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()
    sources = {p.name:sha(p) for p in (Path(__file__),ROOT/'scripts/openvitac_readout.py',
              ROOT/'scripts/openvitac_policy.py',ROOT/'scripts/openvitac_fm.py')}
    with (a.out/'manifest.json').open('x') as f:
        json.dump(dict(protocol='closed-loop transfer only, no release or success score',
            simulation_seeds=[0,1],train_seed=0,draw=0,layouts=['original','swap'],
            camera_history=[-6,-4,-2,0],tactile_history=32,source_sha256=sources,
            openvitac_revision=subprocess.check_output(['git','rev-parse','HEAD'],
                                      cwd=a.root/'OpenViTac',text=True).strip(),
            checkpoint_sha256={k:sha(a.root/f'wc_full_{k}'/'policy.pt') for k in MODES}),f,indent=2)
    sock,child=socket.socketpair()
    worker=subprocess.Popen([a.worker_python,'-u',str(Path(__file__).resolve()),
                             '--root',str(a.root),'--serve',str(child.fileno())],
                  pass_fds=(child.fileno(),),cwd=ROOT)
    child.close()
    try:
        assert receive(sock)['ready']
        print('Model worker ready',flush=True)
        simulate(a,sock)
    finally:
        if worker.poll() is None:
            try:
                send(sock,stop=True)
            except OSError:
                pass
        sock.close()
        worker.wait(timeout=60)


if __name__=='__main__':
    main()
