"""Causal OpenViTac windows and an adapter to the original RoboVerse FlowTransformer.

The simulated release has observations but no recorded commands. A window at t
predicts the next 16 measured states. No data are shifted before windowing.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import runpy
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
ORIG = ROOT if (ROOT / 'roboverse_learn').is_dir() else ROOT.parent / 'tac-loop/latent-A2A'
HORIZON = 16
LAGS = (1, 4, 8)
TASKS = ("pull_drawer", "hardness_classify", "weight_classify")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def split_episodes(names):
    # Keep the repository splitter, without importing unrelated encoders.
    split = runpy.run_path(str(ROOT / 'tacloop/splits.py'))['split_names']
    return dict(zip(('train', 'val', 'test'), split(names, seed=0)))


def load_data(root, task):
    import pyarrow.parquet as pq
    d = Path(root) / 'Simulation' / 'GelSight_mini' / task
    info = json.loads((d / 'meta/info.json').read_text())
    meta = json.loads((d / 'meta/dataset_metadata.json').read_text())
    if (info['fps'] != 60 or meta['domain'] != 'simulation' or meta['action'] is not None
            or info['features']['observation.state']['names'] !=
            [f'q{i}' for i in range(7)] + ['gripper_open_fraction']):
        raise ValueError('unexpected observation, action or rate contract')
    conv = (d / 'meta/conversion_manifest.jsonl').read_text().splitlines()
    if any(json.loads(row)['source_step_gaps'] for row in conv):
        raise ValueError("source timestamp discontinuities")
    lengths = {r['episode_index']: r['length'] for r in map(
        json.loads, (d / 'meta/episodes.jsonl').read_text().splitlines())}
    paths = sorted(d.glob('data/chunk-*/*.parquet'))
    if len(paths) != info['total_episodes'] or len(paths) != len(lengths):
        raise ValueError(f'{d} incomplete')
    data, hashes = {}, {}
    for path in paths:
        tab = pq.read_table(path, columns=['observation.state', 'episode_index',
                                           'frame_index', 'timestamp'])
        eid = int(path.stem.split('_')[-1])
        state = np.array(tab['observation.state'].to_pylist(), dtype=np.float32)
        count = lengths[eid]
        if (state.shape != (count, 8) or not np.isfinite(state).all()
                or np.any((state[:, 7] < 0) | (state[:, 7] > 1))
                or not np.all(np.asarray(tab['episode_index']) == eid)
                or not np.array_equal(tab['frame_index'].to_numpy(), np.arange(count))
                or not np.allclose(tab['timestamp'].to_numpy(), np.arange(count) / 60, atol=1e-6)):
            raise ValueError(f'invalid trajectory {path}')
        data[path.stem] = state
        hashes[path.stem] = sha(path)
    if sum(map(len, data.values())) != info['total_frames']:
        raise ValueError("frame count mismatch")
    return data, hashes


def condition(history):
    """Last state plus differences from lagged measurements. Repeat reset at start."""
    q = history[..., -1, :]
    return np.concatenate([q] + [q - history[..., max(0, history.shape[-2]-1-k), :]
                                 for k in LAGS], axis=-1)


def windows(data, names, features=None):
    batches = []
    for name in names:
        x = data[name]
        t = np.arange(len(x) - HORIZON)
        history = x[np.maximum(t[:, None] + np.arange(-max(LAGS), 1), 0)]
        cond = condition(history)
        if features is not None:
            f = features[name]
            if f.shape[0] != len(x) or not np.isfinite(f).all():
                raise ValueError(f'bad conditioning features for {name}')
            cond = np.concatenate([cond, f[t].astype(np.float32)], axis=1)
        ids = np.stack([np.full_like(t, int(name.split('_')[-1])), t], axis=1)
        future = x[t[:, None] + np.arange(1, HORIZON + 1)]
        batches.append((cond, future, ids))
    return tuple(np.concatenate(part) for part in zip(*batches))


def build(dim, width=512):
    if str(ORIG) not in sys.path:
        sys.path.insert(0, str(ORIG))
    from roboverse_learn.il.utils.models.flow_net import FlowTransformer
    return FlowTransformer(input_dim=8, condition_dim=dim, hidden_dim=width, output_dim=8,
                           num_layers=4, num_heads=8, mlp_ratio=4., dropout=0.,
                           time_embed_dim=256)


def source_hashes():
    paths = ['utils/models/flow_net.py', 'utils/models/layers.py',
             'policies/dp/models/diffusion/positional_embedding.py']
    return {p: sha(ORIG / 'roboverse_learn/il' / p) for p in paths}


def statistics(cond, target):
    def fit(x):
        return x.mean(0, dtype=np.float64).astype('f'), x.std(0, dtype=np.float64).clip(1e-5).astype('f')
    cm, cs = fit(cond)
    ym, ys = fit(target.reshape(-1, 8))
    return dict(cm=cm, cs=cs, ym=ym, ys=ys)


def loss(model, c, x1, noise, tau):
    # Global observations leave all 16 target tokens unmasked, matching
    # FlowMatchingDiTImagePolicy.compute_loss.
    xt = torch.lerp(noise, x1, tau[:, None, None])
    v = model(xt, tau, global_cond=c)
    return (v.float() - (x1 - noise)).square().mean()


@torch.inference_mode()
def sample(model, c, z, nfe):
    """Midpoint, matching the original policy. Two model calls per step."""
    x = z
    grid = torch.linspace(0, 1, nfe + 1, device=c.device)
    for i in range(nfe):
        t = grid[i].expand(len(z))
        dt = grid[i + 1] - grid[i]
        half = x + dt / 2 * model(x, t, global_cond=c)
        x = x + dt * model(half, t + dt / 2, global_cond=c)
    return x


def baselines(c):
    now = c[:, None, :8]
    # Match the same state history, with a four-frame secant slope.
    vel = c[:, None, 16:24] / 4
    return dict(hold=np.repeat(now, HORIZON, axis=1),
                linear4=now + vel * np.arange(1, HORIZON+1, dtype='f')[None, :, None])


def scores(pred, target):
    # Per-draw errors are averaged before the square root. Never average predictions.
    if pred.ndim == 3:
        pred = pred[None]
    if pred.shape[1:] != target.shape or target.shape[1:] != (HORIZON, 8):
        raise ValueError("invalid action shapes")
    err = np.square(pred.astype('d') - target[None])
    if not np.isfinite(err).all():
        raise ValueError("nonfinite predictions")
    mse = err.mean((0, 1))
    def group(a):
        return dict(t1=float(np.sqrt(a[0].mean())), t8=float(np.sqrt(a[7].mean())),
                    t16=float(np.sqrt(a[-1].mean())), chunk=float(np.sqrt(a.mean())))
    return dict(joint=group(mse[:, :7]), gripper=group(mse[:, 7:]),
                per_dim=np.sqrt(mse).tolist())


def report(c, y, ids, preds, task):
    methods = dict(**baselines(c), fm=preds)
    groups = {'all': np.ones(len(ids), bool)}
    if task == 'pull_drawer':
        # A causal proxy for the middle segment, not a contact sensor or success label.
        groups['grasp_proxy'] = (c[:, 7] < .25) & (np.abs(c[:, 23]) < .02)
    out = {}
    for label, mask in groups.items():
        if not mask.any():
            continue
        out[label] = dict(windows=int(mask.sum()), episodes=int(len(np.unique(ids[mask, 0]))))
        for method, p in methods.items():
            out[label][method] = scores(p[:, mask] if p.ndim == 4 else p[mask], y[mask])
    return out
