"""S3 adapter for one ordinary four-block FlowTransformer and one adaptive read.

Only scripts.train_policy.build_policy dispatches construction. The two projected
visual memories share the linear projection, camera ids and grid, with distinct
positions for the two past slots and for the independent present.
"""
from __future__ import annotations

import hashlib

import torch
from torch import nn

import openvitac_fm as fm
from scripts.casr_st.spec import PARENT, SPATIAL, config, current_only, parent

TM = "recog07"
UNI = "univtac_grasp_classify"
FR3 = ("cap", "draw", "dispense", "gauze")
MODES = ("V", "D", "SS", "SD", "IS", "Full", "NF", "NH", "DPX", "POS")
TASK_MODES = {TM: MODES, UNI: ("V", "D", "Full", "NF"),
              **{t: ("V", "D", "IS", "Full") for t in FR3}}


class Projector(nn.Module):
    """Camera-major tokens, then temporal slot, then row-major grid."""
    def __init__(self, spatial_rule="intact"):
        super().__init__()
        if spatial_rule not in ("avg", "intact"):
            raise ValueError("unregistered spatial input")
        self.spatial_rule = spatial_rule
        self.proj = nn.Linear(1024, 512)
        self.cam_emb = nn.Parameter(torch.zeros(2, 512))
        self.time_emb = nn.Parameter(torch.zeros(3, 512))
        self.pos_emb = nn.Parameter(torch.zeros(16, 512))
        for p in (self.cam_emb, self.time_emb, self.pos_emb):
            nn.init.normal_(p, std=.02)

    def forward(self, current, past):
        if current.ndim != 3 or current.shape[1:] != (64, 1024) or past.shape != current.shape:
            raise ValueError("two independently encoded camera streams required")
        n = len(current)
        now = current.reshape(n, 2, 2, 16, 1024).mean(dim=2, dtype=torch.float32, keepdim=True)
        if self.spatial_rule == "avg":
            from scripts.casr_st.features import spatial_average
            past = spatial_average(past)
        clips = torch.cat((past.float().reshape(n, 2, 2, 16, 1024), now), dim=2)
        m = (self.proj(clips) + self.cam_emb[None, :, None, None]
             + self.time_emb[None, None, :, None] + self.pos_emb[None, None, None])
        return m[:, :, 2].reshape(n, 32, 512), m[:, :, :2].reshape(n, 64, 512)


def _assemble(task, mode, seed, *, ablation=None):
    # Called only from the existing policy factory. All random module initialization
    # is local to CPU; a canonical Full state fixes *named* shared parameters.
    from tacloop.adaptive_readout import AdaptiveReadout
    if task not in TASK_MODES or mode not in MODES or type(seed) is not int or seed not in (0, 1, 2):
        raise ValueError((task, mode, seed))
    if ablation is not None and (task != TM or PARENT.get(ablation) != mode):
        raise ValueError("mismatched task or ablation parent")
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        net = fm.build(9 if task == TM else 8)
        memory = Projector(SPATIAL[ablation]) if ablation else Projector()
        template = AdaptiveReadout("Full")
        if mode == "Full":
            read = template
        else:
            read = AdaptiveReadout(mode)
            canonical = template.state_dict()
            own = read.state_dict()
            for k, p in own.items():
                if k in canonical and canonical[k].shape == p.shape:
                    own[k] = canonical[k]
            read.load_state_dict(own, strict=True)
        parts = nn.ModuleDict({"net": net, "casr": read, "memory": memory})
    parts.mode, parts.task, parts.train_seed = ablation or mode, task, seed
    parts.parent_mode, parts.ablation = mode, ablation
    parts.input_spec = config(ablation) if ablation else None
    return parts


def make_policy(mode, task, seed, device):
    from scripts.train_policy import build_policy
    cfg = dict(architecture="adaptive_v1", mode=parent(mode), task=task, seed=seed)
    if mode in PARENT:
        cfg["ablation"] = mode
    return build_policy(None, cfg).to(device)


def fields(mode):
    names = ["current", "length"]
    if not current_only(mode):
        names.append("past")
    mode = parent(mode)
    if mode != "V":
        names.append("touch")
        if mode != "NF":
            names.append("instant")
    return tuple(names)


def velocity(model, features, observer=None):
    """Build memory once per plan. Every call retains the native RoPE and one addition."""
    from train_casr_crossed import bind
    mode = model.mode
    if current_only(mode) and "past" in features:
        raise ValueError(f"{mode} accepts only the current-frame clip")
    if mode in PARENT and (set(features) != set(fields(mode)) or model["casr"].mode != PARENT[mode]
                           or model.input_spec != config(mode) or model["memory"].spatial_rule != SPATIAL[mode]):
        raise ValueError("wrong ablation or input channels")
    present = features["current"]
    now, past = model["memory"](present, present if current_only(mode) else features["past"])
    mode = parent(mode)
    valid = features["length"].gt(0)
    if valid.shape != (len(present),):
        raise ValueError("expected per-window history length")
    touch = None if mode == "V" else features["touch"].float()
    instant = None if mode in ("V", "NF") else features["instant"].float()
    read = model["casr"]
    flow = bind(model, "block1", (touch, instant), (now, past, valid))
    if observer is None:
        return flow

    def record(x, tau, global_cond):
        previous = read.observer
        capture = {} if callable(observer) else observer
        read.observer = capture
        try:
            out = flow(x, tau, global_cond)
            if callable(observer):
                observer(capture)
            return out
        finally:
            read.observer = previous
    return record


def physical(model, norm, features, state, noise, observer=None):
    cond = (state.float() - norm["cm"]) / norm["cs"]
    flow = velocity(model, features, observer)
    return fm.sample(flow, cond, noise, 10) * norm["ys"] + norm["ym"]


def keyed_noise(task, scene, t, draw=0):
    from scripts.eval_policy import window_seed
    if task in FR3:
        key = (f"ep{int(scene):03d}", int(t))
    elif task in (TM, UNI):
        key = ("recog/07" if task == TM else "grasp_classify", int(scene), int(t))
    else:
        raise ValueError(task)
    gen = torch.Generator().manual_seed(window_seed(draw, key, "sample"))
    return torch.randn(16, 8, generator=gen)


def tensor_hashes(named):
    return {k: hashlib.sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
            for k, t in named.items()}


def check_backbone(parts):
    net = parts["net"]
    if (len(net.transformer_blocks) != 4 or net.input_proj.in_features != 8
            or net.cond_embed.in_features != (9 if parts.task == TM else 8)
            or not all(hasattr(b.attn, "rope") for b in net.transformer_blocks)
            or net.transformer_blocks[0]._forward_hooks):
        raise ValueError("expected unwrapped four-block native RoPE network")
