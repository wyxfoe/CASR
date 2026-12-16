"""Group-balanced, pre-contact memory and decision windows for SIM-10."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import torch

from action_diagnostics import save_arrays, save_json
from collect_casr_crossed import HISTORY, PREFIX, TRANSFER, VIDEO_TICKS, design, geometry
from openvitac_fm import ROOT, HORIZON, condition, digest, sha

# A row index is (geometry, layout, mass, decision). Never expose it to the policy.
STEPS = TRANSFER - HORIZON + 1
LAYOUT = 2 * STEPS
PER_GROUP = 4 * STEPS
FIRST = HISTORY - 1


def paired_indices(idx):
    """XOR the layout or mass of complete groups, preserving time and geometry."""
    scene = idx // STEPS
    offset = idx % STEPS
    return ((scene ^ 2)*STEPS + offset, (scene ^ 1)*STEPS + offset)


def visible(rgb, layout):
    """Validate that both plates rendered in all four frames. No action labels."""
    if rgb.shape != (4, 2, 256, 256, 3) or rgb.dtype != np.uint8:
        raise ValueError("invalid camera clip")
    r, g, b = rgb.astype(np.int16).transpose(4,0,1,2,3)
    yellow = (r-b > 70) & (g-b > 60)
    blue = (b-r > 60) & (g-r > 60)
    halves = (slice(0,128), slice(128,None))
    for i, mask in enumerate((yellow, blue)):
        head = mask[:,0,190:,halves[layout ^ i]]
        wrist = mask[:,1,:128,halves[1 ^ layout ^ i]]
        if head.sum((1,2)).min() < 200 or wrist.sum((1,2)).min() < 500:
            return False
    return True


def windows(state, target, touch):
    if (state.shape != (HISTORY+TRANSFER, 8) or target.shape != state.shape or
            touch.shape != (HISTORY+TRANSFER, 2, 28, 16)):
        raise ValueError("unexpected episode dimensions")
    q = state.astype("f", copy=True)
    u = target.astype("f", copy=True)
    for a in (q, u):
        if not np.isfinite(a).all() or np.any((a[:,7]<0) | (a[:,7]>.04)):
            raise ValueError("invalid command or measurement")
        a[:,7] /= .04
    t = FIRST + np.arange(STEPS)[:,None]
    c = condition(q[t + np.arange(-8, 1)])
    y = u[t + np.arange(1, HORIZON+1)]
    pads = touch[t + np.arange(1-HISTORY, 1)]
    return c, y, pads


def load_group(root, group):
    raw, status, checks, videos = {}, {}, {}, []
    for l in (0,1):
        clips = []
        for m in (0,1):
            path = root/group/f"l{l}_m{m}.npz"
            rec = json.loads(path.with_suffix(".json").read_text())
            checks[str(path.relative_to(root))] = sha(path)
            if (checks[str(path.relative_to(root))] != rec["sha256"] or
                    min(rec["height_mm"],rec["final_height_mm"]) < 20 or rec["signed_carry_mm"] < 10):
                raise ValueError(f"damaged expert trial {path}")
            with np.load(path, allow_pickle=False) as f:
                if (int(f["mass"]) != m or int(f["layout"]) != l or
                        not np.array_equal(f["video_ticks"], VIDEO_TICKS) or
                        not np.array_equal(f["ticks"], PREFIX + 2*np.arange(-FIRST, TRANSFER+1)) or
                        np.sign(f["goal"][1]) != (1 if m != l else -1)):
                    raise ValueError(f"unexpected episode identity {path}")
                raw[l,m] = windows(f["state"],f["target"],f["touch"])
                clip = f["video"]
                if visible(clip,l):
                    clips.append((m,clip))
        if not clips:
            raise ValueError(f"both recordings of {group} layout {l} lack visible targets")
        # Hold the entire pre-contact memory constant across both masses.
        # The choice uses only the clip and layout, never the expert outcome.
        status[str(l)] = dict(visible=[m for m,_ in clips], source=clips[0][0])
        videos.append(clips[0][1])
    for m in (0,1):
        c0, y0, t0 = raw[0,m]
        c1, y1, t1 = raw[1,m]
        np.testing.assert_allclose(c0[0], c1[0], rtol=0, atol=1e-5)
        delta = float(np.sqrt(np.square(y0[0,:,:7]-y1[0,:,:7]).mean()))
        if delta < .001:
            raise ValueError("expert pair does not separate at first decision")
        # Common pre-carry observation for both layouts. Later histories are
        # always those of the episode being predicted, including its motion.
        c1[0] = c0[0]
        t1[0] = t0[0]
    cond, y, touch = [np.concatenate(x) for x in zip(*raw.values())]
    return (np.stack(videos),cond,y,touch),status,checks


def load_groups(root, groups):
    plan = json.loads((root/"manifest.json").read_text())
    expected = design()
    if (plan["splits"] != expected or not set(groups) <= set(expected["train"]+expected["val"])
            or not groups or len(set(groups)) != len(groups)):
        raise ValueError("group isolation violated")
    status, rows, sums = {}, [], {}
    for g in groups:
        if plan["geometry"][g] != geometry(g):
            raise ValueError("unpaired scene")
        x, status[g], checks = load_group(root, g)
        rows.append(x)
        sums.update(checks)
    return [np.concatenate(x) for x in zip(*rows)], status, sums


def calibrate(pads):
    # Statistics from training histories only. Count overlapping samples in
    # exactly the same way as the train window bank. Exclude later targets.
    x = pads.reshape(-1,2,28,16).astype("f")/255
    rest = x.mean(0, dtype="d").astype("f")
    scale = max(1e-5,float((x-rest).std()))
    return rest,scale


def tokenizer_for(rest, scale, device):
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from scripts.train_policy import FrozenTactileTokenizer
    tokenizer = FrozenTactileTokenizer(torch.load(ROOT/"runs/tactile_ae_v3.pt",
                                                  weights_only=True,map_location="cpu"))
    if not tokenizer.no_vq:
        raise ValueError("continuous tactile encoder required")
    tokenizer.rest.copy_(torch.as_tensor(rest).reshape(1,2,1,1,28,16))
    tokenizer.scale = float(scale)
    return tokenizer.to(device).eval()


@torch.inference_mode()
def encode_video(vm, clips, dev):
    camera = torch.as_tensor(clips,device=dev).permute(0,2,1,5,3,4).contiguous().float()/255
    with torch.autocast("cuda",dtype=torch.bfloat16):
        return vm.encode_pooled(camera).half()


@torch.inference_mode()
def encode_touch(tokenizer, pads, dev):
    raw = torch.as_tensor(pads,device=dev).transpose(1,2).contiguous()
    x = raw.repeat_interleave(8,-1).repeat_interleave(8,-2).float()/255
    return tokenizer.encode_tactile(x).half()


def prepare(root, out, pilot, dev):
    splits = design()
    train = splits["train"][:8] if pilot else splits["train"]
    groups = train if pilot else train + splits["val"]
    (clips, cond, y, pads), status, sums = load_groups(root, groups)
    ntrain = len(train)*PER_GROUP
    rest,scale = calibrate(pads[:ntrain])
    tok = tokenizer_for(rest,scale,dev)
    from tacloop.video_memory import VideoMemory
    vm = VideoMemory(t_slots=2).to(dev).eval()
    def batches(x,batch,func,model):
        return np.concatenate([func(model,x[i:i+batch],dev).cpu().numpy()
                               for i in range(0,len(x),batch)])
    vid = batches(clips,4,encode_video,vm)
    tac = batches(pads,32,encode_touch,tok)
    if (vid.shape != (2*len(groups),64,1024) or tac.shape != (len(cond),16,512)
            or not np.isfinite(tac).all() or not np.isfinite(vid).all()):
        raise ValueError("invalid frozen features")
    out.mkdir(parents=True,exist_ok=False)
    data = out/"features.npz"
    save_arrays(data,video=vid,touch=tac,condition=cond,target=y,rest=rest,scale=scale)
    save_json(out/"complete.json",dict(split=splits, split_sha256=digest(splits), train=train,
              pilot=pilot, groups=groups, ntrain=ntrain, video=status, data=sums, data_sha256=digest(sums),
              recording=sha(root/"manifest.json"), tokenizer=sha(ROOT/"runs/tactile_ae_v3.pt"),
              encoder=sha(ROOT/"tacloop/video_memory.py"), builder=sha(__file__), features=sha(data)))
    print("Prepared",len(train),"training groups,",len(groups)-len(train),
          "validation groups, tactile scale",scale,flush=True)


def read_features(path, pilot):
    spec = json.loads((path/"complete.json").read_text())
    expected = design()
    train = expected["train"][:8] if pilot else expected["train"]
    groups = train if pilot else train + expected["val"]
    if (spec["split"] != expected or spec["split_sha256"] != digest(expected)
            or spec["groups"] != groups or spec["train"] != train or spec["pilot"] != pilot
            or spec["ntrain"] != PER_GROUP*len(train) or spec["builder"] != sha(__file__)
            or spec["features"] != sha(path/"features.npz")
            or spec["tokenizer"] != sha(ROOT/"runs/tactile_ae_v3.pt")
            or spec["encoder"] != sha(ROOT/"tacloop/video_memory.py")
            or spec["data_sha256"] != digest(spec["data"])):
        raise ValueError("unexpected group split, source or feature cache")
    with np.load(path/"features.npz",allow_pickle=False) as data:
        bank = dict(data)
    return spec,bank
