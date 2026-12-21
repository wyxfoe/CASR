"""Paired continuous / discrete tactile pretraining on OpenViTac simulation only.

No policy supervision. Warm start and subsequent sampled windows are common.
The post-hoc and pre-quantization views are controls, never additional optimizers.
"""
import argparse
import copy
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F

from action_diagnostics import save_json
from openvitac_features import video
from openvitac_fm import ROOT, TASKS, digest, load_data, sha, split_episodes, windows

sys.path.insert(0, str(ROOT))
from scripts.train_tactile_vqvae import TactileEncoder, TactileDecoder
from tacloop.tactile_tokenizer import TemporalVQVAE

SEEDS = (0, 1, 2)
VIEWS = ("ae", "vq", "post", "pre")
K = 64
BS = 12  # per task, also in the single-task controls
WARM = 800
STEPS = 3000


def source_lock():
    return {s: sha(ROOT/s) for s in [
        'scripts/sim_touch_codes.py', 'scripts/train_tactile_vqvae.py',
        'tacloop/tactile_tokenizer.py', 'scripts/openvitac_fm.py',
        'scripts/openvitac_features.py', 'tacloop/splits.py']}


def history_index(length, offset=0):
    return offset + np.maximum(np.arange(length - 16)[:, None] + np.arange(-31, 1), 0)


def sensor(root, task, device):
    states, hashes = load_data(root/'data', task)
    split = split_episodes(states)
    folder = root/'cache_v1'/task
    spec = json.loads((folder/'complete.json').read_text())
    names = split['train'] + split['val']
    if spec['split'] != digest(split) or spec['data'] != digest(hashes) or spec['names'] != names:
        raise ValueError("wrong feature bank")
    directory = root/'data'/'Simulation'/'GelSight_mini'/task
    pads, idx = [], []
    size = 0
    for n in names:
        raw = np.stack([video(directory, n, 'tactile_'+side, len(states[n]), touch=True)
                        for side in ('left', 'right')], axis=1)
        pads.append(raw)
        idx.append(history_index(len(raw), size))
        size += len(raw)
    frames = np.concatenate(pads)
    train = frames[:sum(len(states[n]) for n in split['train'])].astype('f') / 255.
    with np.load(folder/'sensor.npz') as a:
        rest, scale = a['rest'], float(a['scale'])
    np.testing.assert_allclose(rest, train.mean(0, dtype='d').astype('f'), atol=1e-7)
    np.testing.assert_allclose(scale, max(float((train-rest).std()), 1e-5), rtol=1e-5)
    ids = windows(states, names)[2]
    ntrain = sum(len(states[n])-16 for n in split['train'])
    import hashlib
    info = dict(data=spec['data'], split=spec['split'], sensor=sha(folder/'sensor.npz'),
                frames=hashlib.sha256(frames).hexdigest(), ntrain=ntrain, nval=len(ids)-ntrain)
    print(task, info, flush=True)
    x = torch.as_tensor(frames, device=device).float() / 255.
    x = (x-torch.as_tensor(rest, device=device)) / scale
    return dict(x=x, idx=torch.as_tensor(np.concatenate(idx), device=device),
                ids=ids, ntrain=ntrain, info=info, rest=torch.from_numpy(rest), scale=scale)


def tactile_batch(frames, idx):
    # CNN expects [two fingers per window, 32, 1, 28, 16].
    return frames[idx].transpose(1, 2).reshape(-1, 32, 1, 28, 16)


def make_model(dev):
    return torch.nn.ModuleDict(dict(enc=TactileEncoder(), dec=TactileDecoder(),
        vq=TemporalVQVAE(k=4, n_codes=K))).to(dev)


def latent(net, x):
    return net['vq'].encoder(net['enc'](x).transpose(1, 2)).transpose(1, 2)


def render(net, z):
    return net['dec'](net['vq'].decode(z))


def token_positions(dev):
    from tacloop.looped_dit import timestep_embedding
    tp = F.pad(timestep_embedding(torch.arange(8), 224)*.02, (64,224))
    fp = F.pad(timestep_embedding(torch.arange(2), 224)*.02, (288,0))
    return (fp[:, None]+tp[None]).flatten(0, 1).to(dev)


def expand_tokens(z, pos):
    if z.shape[1:] != (16,64):
        raise ValueError('expect finger-major 2 x 8')
    return F.pad(z.float(), (0,448)) + pos[None]


def code_stats(hist):
    counts = np.asarray(hist, dtype='d')
    p = counts[counts > 0] / counts.sum()
    return dict(active=int(len(p)), perplexity=float(np.exp(-(p*np.log(p)).sum())),
                dominant=float(p.max()), counts=counts.astype(int).tolist())


@torch.no_grad()
def init_dictionary(vq, z, seed):
    # Lloyd updates from a reproducible train-only sample. Initialize EMA sums
    # consistently with centers and counts, including empty Voronoi cells.
    x = z.reshape(-1, z.size(-1)).float()
    rng = torch.Generator(device=x.device).manual_seed(seed+195)
    k = len(vq.codebook)
    centers = x[torch.randperm(len(x), device=x.device, generator=rng)[:k]]
    for _ in range(20):
        d = centers.square().sum(1) - 2*x@centers.T
        a = d.argmin(1)
        n = torch.bincount(a, minlength=k)
        sums = torch.zeros_like(centers).index_add_(0, a, x)
        other = x[torch.randint(len(x), (k,), device=x.device, generator=rng)]
        centers = torch.where(n[:, None] > 0, sums/n[:,None].clamp_min(1), other)
    vq.codebook.copy_(centers)
    vq.ema_count.fill_(1)
    vq.ema_sum.copy_(centers)


def draws(data, seed, start, stop, batch=BS):
    # Per-task streams are identical in separate/joint and continuous/discrete fits.
    rng = {t: np.random.default_rng(seed*31 + TASKS.index(t) + 500) for t in data}
    for step in range(stop):
        rows = {t: r.integers(0, data[t]['ntrain'], batch) for t, r in rng.items()}
        if step >= start:
            yield step, torch.cat([tactile_batch(b['x'], b['idx'][rows[t]])
                                   for t, b in data.items()])


@torch.no_grad()
def initialize(net, data, seed):
    z = torch.cat([latent(net, x) for _,x in draws(data, seed+37, 0, 12, 24)])
    init_dictionary(net['vq'], z, seed)


def learn(net, opt, data, seed, start, stop, kind):
    start_time = time.monotonic()
    net.train()
    total = 0
    for i, x in draws(data, seed, start, stop):
        z = latent(net, x)
        commit = 0
        if kind == 'vq':
            _, q = net['vq']._quantize(z)
            commit = net['vq'].commitment * F.mse_loss(z, q.detach())
            h = q + (z - z.detach())
        else:
            h = z
        rec = render(net, h)
        loss = F.mse_loss(rec,x) + F.mse_loss(rec.diff(dim=1),x.diff(dim=1)) + commit
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
        opt.step()
        total = total + loss.detach()
        if (i+1-start) % 200 == 0:
            if not torch.isfinite(total):
                raise FloatingPointError(kind)
            print(kind, seed, i+1, round(total.item()/200,6),
                  round(time.monotonic()-start_time,1), flush=True)
            total = 0
    return net.eval()


@torch.no_grad()
def encode(net, x, discrete):
    if net.training:
        raise ValueError('never update the codebook at inference')
    z = latent(net, x)
    ids, q = net['vq']._quantize(z)
    return ({'vq':q, 'pre':z} if discrete else {'ae':z, 'post':q}), ids


@torch.no_grad()
def export_task(out, net, bank, discrete):
    result = {}
    label = 'vq' if discrete else 'post'
    for ix in bank['idx'].split(96):
        x = tactile_batch(bank['x'], ix)
        views, ids = encode(net, x, discrete)
        result.setdefault('codes', []).append(ids.reshape(-1,16).byte().cpu().numpy())
        for name, z in views.items():
            result.setdefault(name, []).append(z.reshape(-1,16,64).half().cpu().numpy())
            y = render(net, z)
            for stat, x0, y0 in (('pixel',x,y), ('temporal',x.diff(dim=1),y.diff(dim=1))):
                for field, value in [(name+'_'+stat,(x0-y0).square()), (name+'_null_'+stat,x0.square())]:
                    err = value.reshape(len(ix), -1).mean(1)
                    result.setdefault(field, []).append(err.cpu().numpy())
    result = {k:np.concatenate(v) for k,v in result.items()}
    if not all(np.isfinite(a).all() for a in result.values()):
        raise FloatingPointError(out)
    with out.open('xb') as f:
        np.savez(f, ids=bank['ids'], **result)
    n = bank['ntrain']
    val = {k:float(v[n:].mean(dtype='d')) for k,v in result.items() if v.ndim == 1}
    for stage, sl in [('train',slice(0,n)), ('val',slice(n,None))]:
        codes = result['codes'][sl]
        val[label+'_'+stage] = code_stats(np.bincount(codes.ravel(), minlength=K))
    return val


def check(folder, expected=None):
    stamp = json.loads((folder/'completed.json').read_text())
    if expected is not None and stamp['plan'] != expected:
        raise ValueError(f'changed inputs {folder}')
    for k,v in stamp['artifacts'].items():
        if sha(folder/k) != v:
            raise ValueError(f'corrupted {folder/k}')
    return stamp


def trial(out, data, seed, dev):
    tasks = list(data)
    plan = dict(sources=source_lock(), data={k:b['info'] for k,b in data.items()},
                seed=seed, steps=STEPS, warm=WARM, per_task=BS, codes=K, tasks=tasks)
    if (out/'completed.json').exists():
        check(out, plan)
        return
    out.mkdir(parents=True, exist_ok=False)
    save_json(out/'plan.json', plan)
    print('START',out, flush=True)
    torch.manual_seed(seed)
    net = make_model(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=3e-4, weight_decay=.01)
    learn(net, opt, data, seed, 0, WARM, 'warm')
    other, second = copy.deepcopy((net,opt))
    if next(other.parameters()) is not second.param_groups[0]['params'][0]:
        raise AssertionError("unpaired optimizer")
    initialize(other, data, seed)
    metrics = {}
    for label, model, optimizer in [('ae',net,opt), ('vq',other,second)]:
        discrete = label == 'vq'
        learn(model, optimizer, data, seed, WARM, STEPS, label)
        if not discrete:
            initialize(model, data, seed)  # only affects the frozen post-hoc view
        weights = {k:m.state_dict() for k,m in model.items()}
        with (out/(label+'.pt')).open('xb') as f:
            torch.save(dict(**weights, no_vq=not discrete,
                            calibration={k:(b['rest'],b['scale']) for k,b in data.items()}), f)
        for task,b in data.items():
            metrics.setdefault(task, {}).update(export_task(out/f'{task}_{label}.npz', model,b,discrete))
            stats = metrics[task]
            print('VAL',task,seed,label,stats[label+'_pixel'],
                  stats[('vq' if discrete else 'post')+'_val']['perplexity'], flush=True)
    save_json(out/'metrics.json', metrics)
    artifacts = {p.name:sha(p) for p in sorted(out.iterdir()) if p.is_file()}
    save_json(out/'completed.json', dict(plan=plan, artifacts=artifacts))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root', type=Path, required=True)
    ap.add_argument('--name', required=True)
    ap.add_argument('--groups', nargs='+', choices=['shared', *TASKS], default=['shared',*TASKS])
    ap.add_argument('--seeds', nargs='+', choices=SEEDS, type=int, default=SEEDS)
    args = ap.parse_args()
    torch.set_num_threads(3)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    dev = torch.device('cuda')
    required = TASKS if 'shared' in args.groups else args.groups
    data = {t:sensor(args.root,t,dev) for t in required}
    for group in args.groups:
        subset = data if group == 'shared' else {group:data[group]}
        for seed in args.seeds:
            trial(args.root/args.name/'encoders'/group/f's{seed}',subset,seed,dev)


if __name__ == "__main__":
    main()
