"""Cache causal two-camera V-JEPA 2 and two-finger continuous AE observations.

All fitting, including sensor centering and PCA, is confined to train episodes.
Only the train/validation partitions are decoded. No CASR weights are used here.
"""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch

from openvitac_fm import ROOT, TASKS, HORIZON, digest, load_data, sha, split_episodes


def video_index(n, stride):
    # Each four-frame clip ends on the current or an earlier observation.
    stamps = np.arange(0, n, stride)
    return np.maximum(stamps[:, None] + [-6, -4, -2, 0], 0), np.arange(n) // stride


def video(d, name, key, count, *, touch=False):
    import cv2
    path = d / 'videos' / 'chunk-000' / f'observation.images.{key}' / f'{name}.mp4'
    cap = cv2.VideoCapture(str(path))
    frames = []
    try:
        while True:
            ok, x = cap.read()
            if not ok:
                break
            if touch:
                x = cv2.cvtColor(x, cv2.COLOR_BGR2GRAY)
                frames.append(cv2.resize(x, (16,28), interpolation=cv2.INTER_AREA))
            else:
                x = cv2.resize(x, (256,256), interpolation=cv2.INTER_AREA)
                frames.append(cv2.cvtColor(x, cv2.COLOR_BGR2RGB))
    finally:
        cap.release()
    if len(frames) != count:
        raise ValueError(f'{path} has {len(frames)} frames, expected {count}')
    return np.stack(frames)


def fit_pca(x, k):
    x = x.astype('d')
    mu = x.mean(0)
    y = x - mu
    e, v = np.linalg.eigh(y.T @ y)
    v = v[:, -k:][:, ::-1].copy()
    v *= np.sign(v[np.abs(v).argmax(0), np.arange(k)])
    return mu.astype('f'), v.astype('f'), float(e[-k:].sum() / e.sum())


def transform(data, split, output, k):
    # Pool over space and time inside each stream, never across streams.
    keys = list(data)
    params, streams = {}, []
    for j in range(4):
        train = np.concatenate([data[n][j][:-HORIZON] for n in split['train']])
        mean, proj, variance = fit_pca(train, k)
        params.update({f'mean{j}':mean, f'proj{j}':proj, f'var{j}':variance})
        streams.append({name:(data[name][j]-mean) @ proj for name in keys})
    encoded = {name:np.concatenate([s[name] for s in streams], axis=1) for name in keys}
    if not all(np.isfinite(x).all() for x in encoded.values()):
        raise ValueError('PCA produced nonfinite features')
    np.savez(output/'pca.npz', **params)
    np.savez(output/'vt.npz', **encoded)
    # Zero padding holds the number of weights and the initial parameters fixed.
    np.savez(output/'v.npz', **{name:np.concatenate(
        [x[:,:2*k], np.zeros_like(x[:,2*k:])], axis=1) for name,x in encoded.items()})
    return [params[f'var{j}'] for j in range(4)]


@torch.inference_mode()
def extract(a, task, vm, tokenizer):
    start = time.monotonic()
    states, hashes = load_data(a.data, task)
    split = split_episodes(states)
    names = split['train'] + split['val']
    out = a.out / task
    out.mkdir(parents=True, exist_ok=True)
    if (out/'complete.json').exists():
        print(task, 'already cached', flush=True)
        return
    directory = a.data / 'Simulation' / 'GelSight_mini' / task
    spec = dict(task=task, data=digest(hashes), split=digest(split), stride=a.stride,
                camera_offsets=[-6,-4,-2,0], tactile_history=32, dim=a.k,
                video_weights=os.environ.get('TACLOOP_JEPA_DIR','video_memory default'),
                ae=sha(a.tok), script=sha(__file__), memory=sha(ROOT/'tacloop/video_memory.py'),
                tokenizer=sha(ROOT/'scripts/train_policy.py'), names=names)
    if (out/'spec.json').exists():
        if json.loads((out/'spec.json').read_text()) != spec:
            raise RuntimeError('different encoder cache settings, use a new output directory')
    else:
        (out/'spec.json').write_text(json.dumps(spec,indent=2))
    # Per-task train-only calibration of the old encoder's rest image and scale.
    raw = {n:np.stack([video(directory, n, 'tactile_'+side, len(states[n]), touch=True)
                       for side in ('left','right')], axis=1) for n in names}
    pixels = np.concatenate([raw[n] for n in split['train']]).astype('f') / 255.
    ref = pixels.mean(0, dtype='d').astype('f')
    scale = max(float((pixels-ref).std()), 1e-5)
    tokenizer.rest.copy_(torch.from_numpy(ref).reshape(1,2,1,1,28,16))
    tokenizer.scale = scale
    np.savez(out/'sensor.npz', rest=ref, scale=scale)
    print('start', task, len(names), 'tactile scale', scale, 'seconds', time.monotonic()-start, flush=True)
    data = {}
    for i, n in enumerate(names):
        count = len(states[n])
        indices, lookup = video_index(count, a.stride)
        save = out/f'{n}.npz'
        if not save.exists():
            camera = np.stack([video(directory, n, key, count) for key in ('head','wrist')], axis=1)
            rgb = torch.as_tensor(camera, device='cuda').permute(0,1,4,2,3)
            pooled = []
            for j in range(0,len(indices),a.batch):
                x = rgb[indices[j:j+a.batch]].transpose(1,2).contiguous().float().div_(255.)
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    h = vm.encode_pooled(x)
                pooled.append(h.reshape(len(x),2,2,16,1024).half().cpu().numpy())
            cam = np.concatenate(pooled)
            del rgb
            # A 28x16 sensor image is repeated into the exact pooling cells of the AE.
            # The AE's own average pooling recovers that calibrated image.
            frames = torch.as_tensor(raw[n], device='cuda')
            history = np.maximum(np.arange(count)[:,None] + np.arange(-31,1),0)
            encoded = []
            for j in range(0,count,a.batch):
                x = frames[history[j:j+a.batch]].transpose(1,2).contiguous()
                x = x.repeat_interleave(8,-1).repeat_interleave(8,-2).float().div_(255.)
                encoded.append(tokenizer.encode_tactile(x).half().cpu().numpy())
            touch = np.concatenate(encoded)
            if not np.isfinite(cam).all() or not np.isfinite(touch).all():
                raise RuntimeError('invalid features')
            tmp = out/f'{n}.tmp.npz'
            np.savez(tmp, video=cam, touch=touch, lookup=lookup)
            tmp.replace(save)
        else:
            with np.load(save, allow_pickle=False) as h:
                cam, touch = h['video'], h['touch']
                np.testing.assert_array_equal(h['lookup'],lookup)
        vis = cam.mean((2,3), dtype='f')[lookup]
        tac = touch.reshape(count,2,8,512).mean(2, dtype='f')
        data[n] = [vis[:,0],vis[:,1],tac[:,0],tac[:,1]]
        if i == 0 or (i+1) % 10 == 0:
            print(task, i+1, 'of',len(names), 'seconds',round(time.monotonic()-start,1), flush=True)
    ratio = transform(data, split, out, a.k)
    result = dict(**spec, retained_variance=ratio, seconds=time.monotonic()-start,
                  checksums={f:sha(out/f) for f in ('v.npz','vt.npz','pca.npz','sensor.npz')})
    (out/'complete.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    print('finished',task,'seconds',result['seconds'],'variance',ratio,flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--tok', type=Path, default=ROOT/'runs/tactile_ae_v3.pt')
    p.add_argument('--tasks', nargs='+', choices=TASKS, default=TASKS)
    p.add_argument('--batch', type=int, default=12)
    p.add_argument('--stride', type=int, default=4)
    p.add_argument('--k', type=int, default=4)
    a = p.parse_args()
    if min(a.batch,a.stride,a.k) < 1:
        p.error('positive sizes required')
    sys.path.insert(0, str(ROOT))
    import cv2
    from scripts.train_policy import FrozenTactileTokenizer
    from tacloop.video_memory import VideoMemory
    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    torch.manual_seed(0)
    torch.cuda.set_per_process_memory_fraction(.32)
    vm = VideoMemory(t_slots=2).cuda().eval()
    ae = FrozenTactileTokenizer(torch.load(a.tok,map_location='cpu',weights_only=True)).cuda()
    if not ae.no_vq:
        raise ValueError('expected the continuous AE, not a codebook')
    for task in a.tasks:
        extract(a,task,vm,ae)
