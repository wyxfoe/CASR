"""Explicit visual64 adapter. The policy, its block-one hook and all weights are native."""
from __future__ import annotations

import numpy as np
import torch

from bench_visual64_common import TASK, require
from tacmind_worker import MIDPOINT, condition, noise, readout, sample, tactile_tokens, visual_tokens
from train_casr_crossed import bind
from train_tacmind import project


def temporal_pool(spatial, frames):
    """Input is the original Worker FP16 storage. Average adjacent slots in FP32."""
    require(frames in (4, 16, 32) and spatial.shape == (1, 2*(frames//2)*16, 1024)
            and spatial.dtype == torch.float16, "unexpected spatial token layout")
    if frames == 4:
        return spatial
    grouped = spatial.reshape(1, 2, 2, frames//4, 4, 4, 1024)
    return grouped.mean(dim=3, dtype=torch.float32).reshape(1, 64, 1024).half()


def conditions(worker, episode, t, state):
    n = worker.norm
    c = (torch.as_tensor(condition(state[None]), device=worker.device)-n["cm"])/n["cs"]
    eps = noise(0, TASK, episode, t).unsqueeze(0).to(worker.device)
    return c, eps


@torch.inference_mode()
def predict(worker, episode, t, state, rgb, touch):
    """Wall-clock endpoint. No probes, events, file IO or inter-request cache."""
    frames = len(rgb)
    require(state.shape == (9,9) and rgb.shape == (frames,2,256,256,3) and touch.shape == (32,2,28,16)
            and rgb.dtype == touch.dtype == np.uint8 and state.dtype == np.float32
            and np.isfinite(state).all(), "invalid observation")
    c, eps = conditions(worker, episode, t, state)
    pixels = torch.as_tensor(rgb, device=worker.device).permute(0,1,4,2,3)
    spatial = visual_tokens(worker.vm, pixels, np.arange(frames)[None])
    video = temporal_pool(spatial, frames)
    pads = torch.as_tensor(touch, device=worker.device)
    z = tactile_tokens(worker.ae, pads, np.arange(32)[None]).float()
    flow = readout(worker.net, z, video)
    action = sample(flow, c, eps, MIDPOINT)*worker.norm["ys"] + worker.norm["ym"]
    return action[0].cpu().numpy()


# Direct event intervals, with GPU-resident normalized condition, noise, uint8 inputs and indices.
# An identity temporal interval records just the two event boundaries and host dispatch gap.
INTERVALS = {
    "encoder_ms": ("encoder", "spatial"), "spatial_ms": ("spatial", "temporal"),
    "temporal_ms": ("temporal", "project"), "projection_ms": ("project", "touch"),
    "visual_ms": ("start", "touch"), "tactile_ms": ("touch", "fm"),
    "fm_ms": ("fm", "denorm"), "gpu_plan_ms": ("start", "end"),
}


class StageEvents:
    def __init__(self):
        self.stream = torch.cuda.current_stream()
        self.events = {k:torch.cuda.Event(enable_timing=True) for k in
                       ("start", "encoder", "spatial", "temporal", "project", "touch", "fm", "denorm", "end")}
        for event in self.events.values():
            event.record(self.stream)
        self.stream.synchronize()

    def mark(self, name):
        self.events[name].record(self.stream)

    def elapsed(self):
        self.stream.synchronize()
        return {k:self.events[a].elapsed_time(self.events[b]) for k,(a,b) in INTERVALS.items()}


@torch.inference_mode()
def split_forward(worker, episode, t, packet, mark, capture=None):
    """Stage-only implementation. Verify exactly against encode_pooled and predict before use."""
    n, vm, dev = worker.norm, worker.vm, worker.device
    c, eps = conditions(worker, episode, t, packet["state"])
    pixels = torch.as_tensor(packet["rgb"], device=dev).permute(0,1,4,2,3)
    pads = torch.as_tensor(packet["touch"], device=dev)
    frames = len(pixels)
    rgb_ix = torch.as_tensor(np.arange(frames)[None], device=dev)
    pad_ix = torch.as_tensor(np.arange(32)[None], device=dev)
    mark("start")
    x = pixels[rgb_ix].transpose(1,2).contiguous().float().div_(255)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        x = (x.reshape(2,frames,3,256,256) - vm.mean) / vm.std
        mark("encoder")
        hidden = vm.jepa.encoder(x).last_hidden_state
        mark("spatial")
        h = hidden.reshape(1,2,frames//2,16,16,1024)
        h = h.reshape(1,2,frames//2,vm.sp,vm.pool,vm.sp,vm.pool,1024).mean((4,6))
        spatial = h.reshape(1,2*(frames//2)*16,1024).half()
    del hidden, x, h
    mark("temporal")
    video = temporal_pool(spatial, frames)
    mark("project")
    # This stage moves the independent projection before touch for a contiguous visual interval.
    mem = project(worker.net["memory"], video)
    mark("touch")
    z = tactile_tokens(worker.ae, pads, pad_ix).float()
    flow = bind(worker.net, "block1", z, mem)
    mark("fm")
    y = sample(flow, c, eps, MIDPOINT)
    mark("denorm")
    action = y*n["ys"] + n["ym"]
    mark("end")
    if capture is not None:
        capture.update(spatial=spatial, video=video, memory=mem, tactile=z, normalized=c, noise=eps)
    return action[0]
