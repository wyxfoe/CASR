"""Untimed equivalence and path probes, scoped to one observation per call."""
from __future__ import annotations

from collections import Counter
from contextlib import ExitStack
import json
from unittest.mock import patch

import numpy as np
import torch
import torch.nn.functional as F

from bench_visual64_common import TASK, MODE, offsets, require, tensor_sha
from bench_visual64_model import predict, split_forward
from tacmind_worker import checkpoint, condition


def check_model(w, info):
    net, casr, memory = (w.net[k] for k in ("net", "casr", "memory"))
    require(w.key == (TASK, MODE) and casr.fusion == MODE and casr.uses_tactile_query
            and not casr.uses_tactile_residual and len(net.transformer_blocks) == 4
            and net.cond_embed.in_features == 36 and net.out_proj.out_features == 8
            and memory.n_tok == 64 and memory.t_slots == 2 and w.ae.no_vq
            and sum(p.numel() for p in w.net.parameters()) == info["params"] == 23151625,
            "not the Recog seed-zero Query model")
    for module in (w.vm, w.net, w.ae):
        require(all(not sub.training for sub in module.modules()), "module still in train mode")
    require({k:tensor_sha(v.cpu().numpy()) for k,v in w.norm.items()} == info["normalization"],
            "incorrect policy normalization")
    require(tensor_sha(w.ae.rest.cpu().numpy()) == info["rest_sha256"] and w.ae.scale == info["scale"],
            "incorrect tactile calibration")


def validate_indices(row, p, config):
    t = int(row["t"])
    rgb = [max(0, t+o) for o in offsets(config)]
    require(json.loads(row["rgb_frames"]) == rgb and len(rgb) == len(p["rgb"])
            and json.loads(row["state_frames"]) == [max(0,i) for i in range(t-8,t+1)]
            and json.loads(row["touch_frames"]) == [max(0,i) for i in range(t-31,t+1)]
            and row["condition_sha256"] == tensor_sha(condition(p["state"])), "frame/condition mismatch")
    if row["split"] == "train":
        require(t >= 31 and t % 4 == 0 and t+15 < int(row["frames"]), "timing window outside legal grid")
    return rgb


def describe(x):
    return dict(shape=list(x.shape), dtype=str(x.dtype), bytes=x.numel()*x.element_size(),
                sha256=tensor_sha(x.cpu().numpy()))


def traced(w, e, t, p, *, original=False):
    """Record exact tensors entering the model and actual residual site without changing values."""
    features, order, counts, dispatch = {}, [], Counter(), Counter()
    net = w.net["net"]
    native_sdpa = F.scaled_dot_product_attention

    def trace_attention(q, k, v, *args, **kwargs):
        if q.is_cuda:
            # Query the same native selector on the actual SDPA tensors. No kernel is forced.
            # SDPA autocasts eligible inputs before dispatch. RoPE can promote queries and keys.
            dtype = torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled("cuda") else q.dtype
            which = torch._fused_sdp_choice(q.to(dtype), k.to(dtype), v.to(dtype), *args, **kwargs)
            key = (f"{str(dtype)} q={list(q.shape)} k={list(k.shape)} "
                   + torch.nn.attention.SDPBackend(which).name)
            dispatch[key] += 1
        return native_sdpa(q, k, v, *args, **kwargs)

    def counted(name):
        def observe(module, args, output):
            counts[name] += 1
            if name == "encoder":
                h = output.last_hidden_state
                require(h.shape == (2, len(p["rgb"])//2*256, 1024) and torch.isfinite(h).all(),
                        "bad encoder output")
                features["encoder_dtype"] = str(h.dtype)
            if name.startswith("block") or name == "casr":
                order.append(name)
            if name == "casr" and counts[name] == 1:
                features["tactile"], features["memory"] = args[1:3]
            if name == "project":
                features["video"] = args[0].half()
                require(args[0].dtype == torch.float32, "wrong projection precision")
        return observe

    def velocity(module, args, kwargs):
        counts["velocity"] += 1
        if counts["velocity"] == 1:
            features["noise"] = args[0]
            features["normalized"] = kwargs["global_cond"]

    encode = w.vm.encode_pooled
    def capture_spatial(x):
        result = encode(x)
        features["spatial"] = result.half()
        return result

    modules = dict(encoder=w.vm.jepa.encoder, tactile_cnn=w.ae.enc, tactile_ae=w.ae.vq.encoder,
                   project=w.net["memory"].proj, casr=w.net["casr"])
    modules.update({f"block{i+1}":layer for i,layer in enumerate(net.transformer_blocks)})
    with ExitStack() as stack:
        stack.enter_context(patch.object(w.vm, "encode_pooled", capture_spatial))
        stack.enter_context(patch.object(F, "scaled_dot_product_attention", trace_attention))
        stack.enter_context(net.register_forward_pre_hook(velocity, with_kwargs=True))
        for k,module in modules.items():
            stack.enter_context(module.register_forward_hook(counted(k)))
        result = w.predict(e,t,**p) if original else predict(w,e,t,**p)
    require(order == ["block1","casr","block2","block3","block4"]*20 and counts["velocity"] == 20
            and all(counts[k] == 1 for k in ("encoder","tactile_cnn","tactile_ae","project")),
            f"wrong Query call sequence: {counts}")
    require(all(not m._forward_hooks and not m._forward_pre_hooks for m in modules.values())
            and not net._forward_pre_hooks and F.scaled_dot_product_attention is native_sdpa,
            "diagnostic probes still installed")
    return result, features, dict(counts), dict(dispatch)


@torch.inference_mode()
def verify_path(w, request, config, reference=None):
    e,t,p,row = request
    indices = validate_indices(row,p,config)
    y, trace, counts, dispatch = traced(w,e,t,p)
    encoder_dtype = trace.pop("encoder_dtype")
    split = {}
    staged = split_forward(w, e, t, p, lambda _: None, split).cpu().numpy()
    require(y.shape == (16,8) and np.isfinite(y).all(), "bad actions")
    np.testing.assert_array_equal(y, staged)
    np.testing.assert_array_equal(y, predict(w,e,t,**p))
    shapes = {"spatial":(1,len(indices)*16,1024), "video":(1,64,1024), "memory":(1,64,512),
              "tactile":(1,16,512), "noise":(1,16,8), "normalized":(1,36)}
    for k,shape in shapes.items():
        x = trace[k]
        dtype = torch.float16 if k in ("spatial","video") else torch.float32
        require(x.shape == shape and x.dtype == dtype and torch.isfinite(x).all() and torch.equal(x,split[k]),
                "non-finite or unequal split path: "+k)
    if len(indices) == 4:
        require(torch.equal(trace["video"],trace["spatial"]), "four-frame path is not identity")
    require(tensor_sha(trace["noise"].cpu().numpy()) == row["noise_sha256"], "wrong noise")
    result = dict(config=config, episode=row["episode"], t=t, frames=indices, state_sha256=row["state_sha256"],
                  condition_sha256=row["condition_sha256"], touch_sha256=row["touch_sha256"],
                  rgb_sha256=row["rgb_sha256"], tensors={k:describe(v) for k,v in trace.items()},
                  encoder_shape=[1,2,len(indices)//2,16,16,1024], encoder_dtype=encoder_dtype,
                  calls=counts, site="block1 -> Query -> block2", sdpa_native_selector=dispatch,
                  action_shape=list(y.shape), repeated_exact=True, split_exact=True, finite=True)
    if reference is not None:
        require(config == "R4", "archive comparisons only for native validation")
        native, saved, old_counts, old_dispatch = traced(w,e,t,p,original=True)
        require(saved.pop("encoder_dtype") == encoder_dtype and counts == old_counts and old_dispatch == dispatch
                and all(torch.equal(saved[k],x) for k,x in trace.items()), "native intermediate mismatch")
        np.testing.assert_array_equal(w.predict(e,t,**p), native)
        np.testing.assert_array_equal(native, y)
        np.testing.assert_array_equal(native[:4], y[:4])
        error = np.abs(native-reference)
        arm, grip = float(error[:,:7].max()*1000), float(error[:,7].max())
        result.update(native_exact=True, native_prefix_exact=True, native_features_exact=True,
                      native_sha256=tensor_sha(native), native_prefix_sha256=tensor_sha(native[:4]),
                      archive_sha256=tensor_sha(reference), max_arm_mrad=arm, max_gripper=grip,
                      arm_rms_mrad=float(np.sqrt(np.mean(error[:,:7]**2))*1000),
                      prefix_arm_mrad=float(error[:4,:7].max()*1000), prefix_gripper=float(error[:4,7].max()),
                      archive_passed=arm <= 5 and grip <= .05)
    return result


def native_check(w, requests):
    root = checkpoint(w.root,TASK,MODE)
    with np.load(root/"val.npz") as f:
        ids, y, archive = f["ids"], f["target"], f["native"][0]
    results = []
    for request in requests:
        e,t,_,row = request
        (index,) = np.flatnonzero((ids == [e,t]).all(axis=1))
        require(tensor_sha(y[index]) == row["target_sha256"], "validation label misalignment")
        results.append(verify_path(w, request, "R4", archive[index]))
    return dict(rows=results, tolerance=dict(max_arm_mrad=5, max_gripper=.05),
                passed=all(r["archive_passed"] for r in results))
