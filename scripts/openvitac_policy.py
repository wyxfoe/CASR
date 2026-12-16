"""OpenViTac Python policy for 60 Hz state targets inside the 120 Hz simulator.

Configure with OVT_CHECKPOINT (path), OVT_TRACE (new directory), OVT_EXEC
(number of 60 Hz targets consumed from a prediction) and OVT_DRAW (noise seed).
This wrapper never reads future states, the task label, or the expert.
"""
from collections import deque
import os
from pathlib import Path

import numpy as np
import torch

from openvitac_fm import HORIZON, LAGS, build, condition, sample, source_hashes

TASK_NAMES = {'hardness_classify':'hardness_classification',
              'weight_classify':'weight_classification', 'pull_drawer':'pull_drawer'}


def sim_state(q):
    """Panda gripper_joint_pos() averages both fingers in metres."""
    x = np.array(q, dtype=np.float32, copy=True)
    if x.shape != (8,) or not np.isfinite(x).all():
        raise ValueError('expected eight finite joint observations')
    x[7] = np.clip(x[7] / .04, 0., 1.)
    return x


def sim_targets(a):
    x = np.array(a, dtype=np.float32, copy=True)
    if x.shape[-1] != 8 or not np.isfinite(x).all():
        raise ValueError('invalid predicted targets')
    x[..., 7] = np.clip(x[..., 7] * .04, 0., .039)
    return x


class FMPolicy:
    def __init__(self):
        self.device = torch.device(os.environ.get('OVT_DEVICE', 'cuda:0'))
        self.take = int(os.environ.get('OVT_EXEC', 8))
        if not 1 <= self.take <= HORIZON:
            raise ValueError('invalid number of actions per replan')
        ck = torch.load(os.environ['OVT_CHECKPOINT'], map_location='cpu', weights_only=True)
        for path, h in source_hashes().items():
            if h != ck['code'][path]:
                raise ValueError('mismatched FM implementation')
        self.cfg = ck['config']
        if ck['input_dim'] != 32:
            raise ValueError('state-only checkpoint required')
        self.net = build(ck['input_dim'], self.cfg['width']).eval()
        self.net.load_state_dict(ck['state_dict'], strict=True)
        self.net.to(self.device)
        self.norm = {k:v.to(self.device) for k,v in ck['norm'].items()}
        self.log = Path(os.environ['OVT_TRACE'])
        self.log.mkdir(parents=True, exist_ok=False)
        self.episode = -1
        self.trace = []

    def reset(self, task, obs, *, world=None):
        if task.name != TASK_NAMES[self.cfg['task']]:
            raise ValueError(f"unexpected task {task.name}")
        self.close()
        self.episode += 1
        self.gen = torch.Generator(device=self.device).manual_seed(int(os.environ.get('OVT_DRAW', 0)))
        self.hist = deque(maxlen=max(LAGS)+1)
        self.queue = deque()
        self.step = 0
        self.predictions = []

    @torch.inference_mode()
    def act(self, obs):
        if self.step % 2 == 0:
            self.hist.append(sim_state(obs.state))
            if not self.queue:
                c = torch.as_tensor(condition(np.stack(self.hist))[None], device=self.device)
                c = (c - self.norm['cm']) / self.norm['cs']
                z = torch.randn((1, HORIZON, 8), generator=self.gen, device=self.device)
                pred = sample(self.net, c, z, self.cfg['nfe']) * self.norm['ys'] + self.norm['ym']
                block = pred[0].cpu().numpy()
                self.predictions.append(block)
                self.queue.extend(sim_targets(block[:self.take]))
            self.target = self.queue.popleft()
        self.trace.append(np.stack((obs.state, self.target)))
        self.step += 1
        return self.target.copy()

    def close(self):
        if self.trace:
            a = np.stack(self.trace)
            np.savez_compressed(self.log / f'rollout_{self.episode:03d}.npz',
                                actual=a[:,0], commanded=a[:,1],
                                predicted_fraction=np.stack(self.predictions))
            self.trace.clear()
