"""Paired query/residual comparison for the OpenViTac validation split.

The sampling unit is an episode. Training seeds are crossed with episodes and
never treated as additional validation trajectories.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from action_diagnostics import EpisodeBootstrap, percentile, save_json
from openvitac_fm import TASKS, digest, load_data, sha, split_episodes, windows
from summarize_openvitac import check_readouts, read_run

CODES = dict(zip(TASKS, ('pd', 'hc', 'wc')))
MODES = ('parallel', 'hybrid')
SEEDS = (0, 1, 2)


def run_directory(root, task, mode, seed):
    base = root / f'{CODES[task]}_full_{mode}'
    if seed:
        return base.with_name(base.name + f'_s{seed}')
    # The first HC job lost the execution channel at 8000 before any checkpoint.
    # Do not replace it, or silently choose between two completed runs.
    choices = [p for p in (base, base.with_name(base.name + '_s0'))
               if (p / 'completed.json').is_file()]
    if len(choices) != 1:
        raise ValueError(f'expected exactly one completed seed 0 for {base}, got {choices}')
    return choices[0]


def load_pair(root, task, seed, data, hashes):
    records, predictions, paths = {}, {}, {}
    for mode in MODES:
        loc = run_directory(root, task, mode, seed)
        m, pred = read_run(loc, data, hashes)
        cfg = m['config']
        expected = dict(task=task, stage='full', seed=seed, readout=mode, steps=10000,
                        nfe=10, batch=128, lr=2e-4, draws=4, width=512, features=None)
        if (any(cfg[k] != v for k,v in expected.items()) or m['seed'] != seed
                or m['iterations'] != 10000 or m['eval_seeds'] != [0,1,2,3]
                or m['config_sha256'] != digest(cfg) or m['split_sha256'] != digest(m['split'])):
            raise ValueError(f'unexpected protocol at {loc}')
        records[mode], predictions[mode], paths[mode] = m, pred, loc
    check_readouts(records, root/'cache_v1'/task)
    return records, predictions, paths


def screen_effect(effect, episode):
    """Summarize paired [seed, window] effects with a fixed and resampled seed set."""
    effect = np.asarray(effect, dtype='d')
    if effect.ndim != 2 or effect.shape[1] != len(episode) or not np.isfinite(effect).all():
        raise ValueError('expected finite seed x window effects')
    episode = np.asarray(episode)
    boot = EpisodeBootstrap(episode, n=2000, seed=0)
    means = np.stack([boot.means(row) for row in effect])
    draws = np.random.default_rng(13).integers(len(effect), size=(len(effect), means.shape[1]))
    crossed = np.take_along_axis(means, draws, axis=0).mean(0)
    within = effect.mean(0)
    eps = {str(int(e)):float(within[episode == e].mean()) for e in np.unique(episode)}
    return dict(mean=float(within.mean()), by_seed=effect.mean(1).tolist(),
                positive_episodes=sum(x>0 for x in eps.values()), episodes=eps,
                episode_ci95=percentile(means.mean(0)), crossed_ci95=percentile(crossed))


def metrics(pred, y):
    if pred.ndim != 4 or pred.shape[1:] != y.shape or not np.isfinite(pred).all():
        raise ValueError('expected finite [draw, window, horizon, action] predictions')
    sq = np.square(pred.astype('d') - y[None]).mean(0)
    return {'joint16':sq[:,:,:7].mean((1,2))*1e6, 'joint8':sq[:,:8,:7].mean((1,2))*1e6,
            'joint1':sq[:,0,:7].mean(1)*1e6, 'gripper16':sq[:,:,7].mean(1)}


def summary_pair(errors, ids):
    rows = {}
    for key in errors[0]['parallel']:
        arrays = {m:np.stack([e[m][key] for e in errors]) for m in MODES}
        rmse = {m:float(np.sqrt(v.mean())) for m,v in arrays.items()}
        per_seed = {m:np.sqrt(v.mean(1)).tolist() for m,v in arrays.items()}
        rows[key] = dict(rmse=rmse, per_seed_rmse=per_seed,
                         error_reduction_pct=100*(1-rmse['hybrid']/rmse['parallel']),
                         gain_mse=screen_effect(arrays['parallel'] - arrays['hybrid'], ids[:,0]))
    return rows


def summarize_task(root, task, seeds=SEEDS):
    data, hashes = load_data(root/'data',task)
    split = split_episodes(data)
    _, y, ids = windows(data,split['val'])
    records, errors = [], []
    for seed in seeds:
        meta, preds, paths = load_pair(root,task,seed,data,hashes)
        record = dict(seed=seed,device=meta['parallel']['device'],params=meta['parallel']['params'],
                      paths={m:p.name for m,p in paths.items()},
                      hashes={m:sha(p/'policy.pt') for m,p in paths.items()})
        records.append(record)
        errors.append({m:metrics(p,y) for m,p in preds.items()})
    out = dict(task=task, windows=len(y), episodes=len(np.unique(ids[:,0])),
               split_sha256=digest(split), runs=records, summary=summary_pair(errors,ids))
    print(task, out['summary']['joint16']['per_seed_rmse'], flush=True)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    rows = {task:summarize_task(args.root,task) for task in TASKS}
    save_json(args.out,dict(tasks=rows, protocol=dict(seeds=SEEDS,draws=[0,1,2,3],
             units='joint mrad, gripper open fraction', gain='parallel MSE minus hybrid MSE',
             reduction='100 * (1 - hybrid RMSE / parallel RMSE)',
             aggregation='equal mean squared error over draws, windows and seeds before root',
             uncertainty='2000 paired episode resamples, pooled windows per draw. Crossed interval also resamples paired training seeds.')))


if __name__ == '__main__':
    main()
