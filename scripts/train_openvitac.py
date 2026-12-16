"""Train and continuously evaluate a single OpenViTac task with the original FM-DiT."""
import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import random
import subprocess
import time

import numpy as np
import torch

from openvitac_fm import (ROOT, HORIZON, TASKS, build, digest, load_data, loss, report, sample,
                          sha, source_hashes, split_episodes, statistics, windows)


def write(path, payload):
    with path.open('x') as f:
        json.dump(payload, f, indent=2, allow_nan=False)


def args_for_run():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--task', choices=TASKS, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--stage', choices=['fit8', 'full'], required=True)
    p.add_argument('--steps', type=int, required=True)
    p.add_argument('--batch', type=int, default=128)
    p.add_argument('--lr', type=float, default=0.0002)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--nfe', type=int, default=10)
    p.add_argument('--draws', type=int, default=4)
    p.add_argument('--width', type=int, default=512)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--features', type=Path)
    p.add_argument('--readout', choices=['vision','query','loop','parallel','hybrid'])
    p.add_argument('--cache', type=Path)
    p.add_argument('--rev', default=None, help="source git revision if using a remote snapshot")
    a = p.parse_args()
    if min(a.steps, a.batch, a.lr, a.nfe, a.draws) <= 0 or a.width % 16:
        p.error("invalid configuration")
    if bool(a.readout) != bool(a.cache) or (a.features and a.readout):
        p.error("provide either --features or the --readout / --cache pair")
    if (a.readout or a.features) and a.stage != 'full':
        p.error("cached features use the 80-episode training split")
    if a.readout and a.width != 512:
        p.error("CASR requires a 512-dimensional hidden state")
    return a


def main(a):
    start = time.monotonic()
    torch.set_num_threads(3)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    random.seed(a.seed)
    dev = torch.device(a.device)
    cuda = dev.type == 'cuda'
    if cuda:
        torch.cuda.set_device(dev)
        torch.set_float32_matmul_precision('high')
    data, hashes = load_data(a.data, a.task)
    splits = split_episodes(data)
    fit = a.stage == 'fit8'
    train_names = splits['train'][:8] if fit else splits['train']
    features = np.load(a.features, allow_pickle=False) if a.features else None
    train = windows(data, train_names, features)
    val = windows(data, splits['val'], features)
    c, y, ids = train
    stats = statistics(c, y)
    def tensor(x):
        return torch.as_tensor(x, dtype=torch.float32, device=dev)
    def normalize(x):
        return (tensor(x) - ns['cm']) / ns['cs']
    ns = {k: tensor(v) for k, v in stats.items()}
    cond = normalize(c)
    x1 = (tensor(y) - ns['ym']) / ns['ys']
    if a.readout:
        from openvitac_readout import bind_tokens, build_readout, hashes_for_readout, load_tokens
        bank = load_tokens(a.cache, a.task, splits, hashes, dev)
        train_keys = bank[2](ids)
        model = build_readout(a.readout, c.shape[1], dev)
    else:
        model = build(c.shape[1], a.width).to(dev)
    cfg = {k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items() if k != 'out'}
    revision = a.rev or subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    sources = source_hashes()
    if a.readout:
        sources.update(hashes_for_readout())
    for p in [ROOT/'scripts/openvitac_fm.py', Path(__file__), ROOT/'tacloop/splits.py']:
        sources[p.name] = sha(p)
    manifest = dict(config=cfg, config_sha256=digest(cfg), split=splits, train_used=train_names,
                    split_sha256=digest(splits), data_sha256=digest(hashes), source_sha256=sources,
                    feature_sha256=sha(a.features) if a.features else (
                        sha(a.cache/'complete.json') if a.readout else None),
                    git=revision, seed=a.seed, torch=str(torch.__version__),
                    device=torch.cuda.get_device_name(dev) if cuda else 'cpu',
                    input_dim=c.shape[1], params=sum(p.numel() for p in model.parameters()),
                    train_windows=len(c), val_windows=len(val[0]), horizon=HORIZON, fps=60,
                    target='measured state[t+1:t+17], 7 radians + gripper open fraction',
                    sampling='uniform train windows with replacement, separate seeded streams for index, noise, tau and eval',
                    eval_seeds=list(range(a.draws)), iterations=a.steps,
                    start=datetime.now(timezone.utc).isoformat())
    a.out.mkdir(exist_ok=False, parents=True)
    write(a.out/'manifest.json', manifest)
    print(a.task, a.stage, manifest['device'], 'steps', a.steps, 'samples', len(c), 'val', len(val[0]),
          'input', c.shape[1], 'params', manifest['params'], flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01, fused=cuda)
    rng, rng_z, rng_t = [torch.Generator(device=dev).manual_seed(a.seed + k)
                          for k in (1000, 2000, 3000)]
    monitor = train if fit else val
    idx = np.random.default_rng(47).choice(len(monitor[0]), min(256,len(monitor[0])), replace=False)
    small = tuple(v[idx] for v in monitor)
    @torch.inference_mode()
    def evaluate(part, draws):
        model.eval()
        c0, y0, ids0 = part
        inp = normalize(c0)
        if a.readout:
            keys = bank[2](ids0)
        preds = []
        for seed in range(draws):
            z = torch.randn((len(inp), HORIZON, 8), device=dev,
                            generator=torch.Generator(device=dev).manual_seed(seed))
            outputs = []
            for i in range(0,len(inp),512):
                sl = slice(i,i+512)
                velocity = bind_tokens(model,bank,keys[sl]) if a.readout else model
                outputs.append(sample(velocity,inp[sl],z[sl],a.nfe))
            pred = torch.cat(outputs) * ns['ys'] + ns['ym']
            preds.append(pred.cpu().numpy())
        model.train()
        p = np.stack(preds)
        return report(c0, y0, ids0, p, a.task), p
    check_every = max(1, a.steps // 10)
    warm = max(1, min(250, a.steps // 10))
    rolling = torch.zeros((), device=dev)
    last = 0
    for step in range(1, a.steps + 1):
        frac = max(0, (step - warm) / max(1, a.steps - warm))
        lr = a.lr * min(1, step/warm) * (.05 + .95 * (1 + math.cos(math.pi * frac)) / 2)
        for group in opt.param_groups:
            group['lr'] = lr
        b = torch.randint(len(c), (a.batch,), generator=rng, device=dev)
        eps = torch.randn((a.batch, HORIZON, 8), device=dev, generator=rng_z)
        t = torch.rand(a.batch, device=dev, generator=rng_t)
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=cuda):
            velocity = bind_tokens(model,bank,train_keys[b]) if a.readout else model
            value = loss(velocity, cond[b], x1[b], eps, t)
        value.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        opt.step()
        rolling += value.detach()
        if step == 1 or step % check_every == 0 or step == a.steps:
            metric, _ = evaluate(small, 1)
            rec = dict(step=step, seconds=round(time.monotonic()-start, 2),
                       loss=rolling.item() / (step - last), lr=lr,
                       split='train8' if fit else 'val',
                       **{m:metric['all'][m]['joint'] for m in ('fm','hold','linear4')})
            with (a.out/'progress.jsonl').open('a') as fp:
                print(json.dumps(rec, allow_nan=False), file=fp)
            print('step', step, 'sec', rec['seconds'], 'loss %.5f' % rec['loss'],
                  rec['split'], 'joint t1/chunk %.6f %.6f' % (rec['fm']['t1'],rec['fm']['chunk']),
                  'hold %.6f %.6f' % (rec['hold']['t1'],rec['hold']['chunk']), flush=True)
            rolling.zero_()
            last = step
    torch.save(dict(state_dict=model.state_dict(), norm={k:v.cpu() for k,v in ns.items()},
                    config=cfg, input_dim=c.shape[1], steps=a.steps,
                    split_sha256=manifest['split_sha256'], code=manifest['source_sha256']),
               a.out/'policy.pt')
    parts = {'train8':train, 'val':val} if fit else {'val':val}
    for label, part in parts.items():
        metric, p = evaluate(part, a.draws)
        np.savez_compressed(a.out/f'{label}.npz', ids=part[2], target=part[1],
                            cond=part[0][:,:32], pred=p)
        write(a.out/f'eval_{label}.json', metric)
        print(label, 'final', {m:metric['all'][m]['joint'] for m in ('fm','hold','linear4')}, flush=True)
    write(a.out/'metrics_dim.json', {k:metric['all'][k]['per_dim'] for k in ('fm','hold','linear4')})
    write(a.out/'completed.json', dict(steps=a.steps,seconds=time.monotonic()-start,
                                       checkpoint_sha256=sha(a.out/'policy.pt')))


if __name__ == '__main__':
    main(args_for_run())
