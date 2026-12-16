"""Offline adapter using the repository's CASR and video projection without changing either backbone."""
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn

from openvitac_fm import ROOT, build, digest, sha


def load_tokens(directory, task, splits, hashes, device):
    directory = Path(directory)
    info = json.loads((directory / 'complete.json').read_text())
    names = splits['train'] + splits['val']
    if (info['split'] != digest(splits) or info['data'] != digest(hashes)
            or info['names'] != names or info['task'] != task):
        raise ValueError('mismatched video and state set')
    max_length = 0
    groups = []
    for name in names:
        with np.load(directory / f'{name}.npz') as z:
            h, t, lut = z['video'], z['touch'], z['lookup']
        if h.shape[1:] != (2,2,16,1024) or t.shape != (len(lut),16,512):
            raise ValueError(f'invalid sensor shape for {name}')
        np.testing.assert_array_equal(lut, np.arange(len(lut)) // info['stride'])
        max_length = max(max_length,len(t))
        groups.append((int(name.split('_')[-1]),h,t,lut))
    mapping = np.full((max(g[0] for g in groups)+1,max_length,2),-1,dtype='i8')
    video_offset = touch_offset = 0
    for eid,h,t,lut in groups:
        mapping[eid,:len(t),0] = video_offset + lut
        mapping[eid,:len(t),1] = touch_offset + np.arange(len(t))
        video_offset += len(h)
        touch_offset += len(t)
    v = torch.from_numpy(np.concatenate([g[1] for g in groups])).to(device).reshape(-1,64,1024)
    z = torch.from_numpy(np.concatenate([g[2] for g in groups])).to(device)
    def locate(ids):
        ix = mapping[ids[:,0],ids[:,1]]
        if (ix<0).any():
            raise ValueError('missing input feature')
        return torch.as_tensor(ix,device=device)
    return v,z,locate


def build_readout(mode, dim, device):
    if str(ROOT) not in sys.path:
        sys.path.insert(0,str(ROOT))
    from tacloop.casr import CASR
    from tacloop.video_memory import VideoMemory
    if mode == 'loop':
        from scripts.train_policy import build_policy
        from tacloop.normalization import PROPRIO_DIM
        # Reuse only the velocity network, via the project's single factory.
        # The FR3 raw-observation transform is never called. The common simulation
        # trainer feeds pre-standardized conditions and applies its saved statistics.
        unit = {f'{key}_{stat}':factory(width)
                for key,width in [('proprio',PROPRIO_DIM),('action',8)]
                for stat,factory in [('mean',torch.zeros),('std',torch.ones)]}
        net = build_policy(unit, dict(action_dim=8, cond_dim=dim, horizon=16, dim=512,
                                     n_loops=4, fusion='query', read_mode='fixed')).model
        items = {'net':net}
    else:
        if mode not in ('vision','query','parallel','hybrid'):
            raise ValueError(mode)
        items = {'net':build(dim), 'casr':CASR(fusion=mode)}
    # Use the original camera, time and space embeddings and video projection.
    # Frozen encoder outputs were cached. Do not retain or checkpoint a second encoder.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(491)
        memory = VideoMemory(t_slots=2)
    del memory.jepa
    items['memory'] = memory
    return nn.ModuleDict(items).to(device)


def bind_velocity(parts, z, mem):
    net = parts['net']
    if 'casr' not in parts:
        def velocity(x,tau,global_cond):
            return net(x,tau,z,mem,global_cond)
        return velocity

    def add_evidence(module, inputs, h):
        return h + parts['casr'](h,z,mem)

    def velocity(x,tau,global_cond):
        # Scope the residual to this call. Keep the original forward, including RoPE.
        handle = net.input_proj.register_forward_hook(add_evidence)
        try:
            return net(x,tau,global_cond=global_cond)
        finally:
            handle.remove()
    return velocity


def bind_tokens(model, bank, keys):
    v, z, _ = bank
    mem = model['memory'].project(v[keys[:,0]].float())
    return bind_velocity(model,z[keys[:,1]].float(),mem)


def hashes_for_readout():
    return {k:sha(ROOT / k) for k in ('scripts/openvitac_readout.py','scripts/train_policy.py',
            'tacloop/policy.py','tacloop/looped_dit.py','tacloop/casr.py','tacloop/video_memory.py')}
