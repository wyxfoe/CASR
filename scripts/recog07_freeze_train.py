"""Native-only Recog 07 training entry, fixed validation sampler and strict policy reader."""
from __future__ import annotations

import argparse
import hashlib
import inspect
import os
from pathlib import Path
import random

import numpy as np
import torch

import openvitac_fm as fm
from openvitac_readout import build_readout
import recog07_freeze_common as common
import recog07_freeze_dispatch as dispatch
import recog07_freeze_train_cache as cache
import recog07_freeze_train_data as data
from recog07_freeze_common import MODES, PROJECT, TASK, WINDOWS, require
from recog07_freeze_train_data import NTRAIN, NVAL, array_sha, atomic, publish, read, sha
from train_tacmind import BATCH, DRAWS, MIDPOINT, noise, readout, versions

STEPS = 8000
STREAMS = (1000, 2000, 3000)
PARAMS = 23_137_801
# Pinned original seed-zero sample stream and physical labels, checked independently.
INIT_SHA = "0272c2b6e6e57f15c2e2de656ee7f007ac2f38d22ce19984e05ddb6567a015fa"
FEATURE_SHA = "2edac1c75cb74924180d52fc1915e3839a387b249bd66ce973f1902aef868941"
ORDER_SHA = "90539fcd0ea4b08de7062087e5e5f21a3a1e3aceea12f37cfb16b8396dba3627"
VAL_IDS = "e3bf7468ffa2e924964d8053e2d4ac37302e44f0f4614220ea1fbb2d85d89006"
VAL_TARGET = "7b5d195fe701f472a356f8c82cc52642ec732a4e4be26864185f827ed87829f5"
# Independent cross-check only. The actual arrays always come from the newly sealed training windows.
REFERENCE_STATS = {
    "cm": "295058cdb486467b9db3448a4fdedaab1b1c389c0e96b7a1a2f80976ef46d39f",
    "cs": "13265e52f4301051506ef4f7605c15f97f52ed4301448904c51b567e2b023bcc",
    "ym": "015e6293eeeabea7f83727f02e7c4dd6add4fbaad500643004e4d7649d231670",
    "ys": "c01cacdcb8b8df289b86feab61779878cc90c4f0f65f6a6d37f3a6ed040c37df",
}


def config(window, mode):
    dispatch.key(window, mode)
    return dict(project=PROJECT, task=TASK, window=window, mode=mode, seed=0, steps=STEPS,
                offsets=list(common.OFFSETS[window]), condition_dim=9, condition="S3 q_t only",
                site="block1", blocks=4, horizon=16, action_dim=8, action_offset=0, history=32,
                execution=4, fps=20, axis="7 arm joints and continuous gripper",
                target="physical commands at t through t+15", objective="flow matching",
                visual=[64,1024], projected=[64,512], tactile=[16,512], no_vq=True,
                optimizer="AdamW", fused=True, lr=2e-4, weight_decay=.01, warmup=250,
                clip_grad=1., cosine_floor=.05, autocast="bfloat16", batch=BATCH, rng=list(STREAMS),
                midpoint=MIDPOINT, draws=DRAWS, observations="native", validation="native only",
                clipping="official simulator only")


def source_hashes():
    files = ["recog07_freeze_train", "recog07_freeze_train_run", "recog07_freeze_train_resume",
             "recog07_freeze_train_data", "recog07_freeze_train_cache", "recog07_freeze_common",
             "recog07_freeze_dispatch", "tacmind_rollout"]
    paths = {f"scripts/{k}.py":fm.ROOT/"scripts"/(k+".py") for k in files}
    # The controller supplies the shared modules on PYTHONPATH in isolated worktrees.
    paths["scripts/recog07_freeze_common.py"] = Path(common.__file__)
    paths["scripts/recog07_freeze_dispatch.py"] = Path(dispatch.__file__)
    return {**versions(), **{name:sha(path) for name,path in paths.items()}}


def tensor_hashes(tensors):
    return {k:array_sha(x.detach().cpu().contiguous().numpy()) for k,x in tensors.items()}


def state_hash(model):
    """Same complete initial-state fingerprint as the controller preflight."""
    h = hashlib.sha256()
    for name,x in sorted(model.state_dict().items()):
        h.update(name.encode())
        h.update(x.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def check_model(model, mode):
    net, head, reader = model["net"], model["memory"], model["casr"]
    require(mode in MODES and reader.fusion == mode
            and reader.uses_tactile_query == (mode == "query")
            and reader.uses_tactile_residual == (mode == "parallel")
            and len(net.transformer_blocks) == 4 and net.cond_embed.in_features == 9
            and head.n_tok == 64 and head.proj.in_features == 1024 and head.proj.out_features == 512
            and not hasattr(head,"jepa") and all(p.requires_grad for p in head.trainable_parameters())
            and sum(p.numel() for p in model.parameters()) == PARAMS, "wrong native policy structure")
    require(Path(inspect.getfile(type(net))).resolve() ==
            (fm.ORIG/"roboverse_learn/il/utils/models/flow_net.py").resolve(), "unexpected FM import")


def initialized(mode, device):
    require(mode in MODES, "unsupported fusion")
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    model = build_readout(mode,9,device)
    check_model(model,mode)
    return model


def feature_identity(folder, window):
    p,m,v = cache.manifests(folder,window)
    require(sha(folder/"complete.json") == FEATURE_SHA
            and m["stats"] == REFERENCE_STATS and m["val_ids"] == VAL_IDS
            and (p["action_offset"],p["horizon"],p["history"],p["no_vq"]) == (0,16,32,True)
            and p["cameras"] == list(data.CAMERAS) and p["pads"] == list(data.TACTILE),
            "different S3 statistics or sensor identity")
    return dict(cache_sha256=m["windows"][window], features_sha256=sha(folder/"complete.json"),
                cache_plan_sha256=m["plan_sha256"], stats_sha256=m["stats_sha256"],
                stats=m["stats"], train_ids=m["train_ids"], val_ids=m["val_ids"],
                split_sha256=p["split_sha256"], verified=p["verified"], legacy=p["legacy"],
                ae=p["ae"], jepa=p["jepa"], sensor=p["sensor"], preprocessing=v["preprocessing"],
                train=NTRAIN, val=NVAL, cache_git=p["git"])


def check_plan(plan, window, mode, features):
    cfg = config(window,mode)
    require(plan["config"] == cfg and plan["config_sha256"] == fm.digest(cfg)
            and plan["seed"] == 0 and plan["params"] == PARAMS and plan["init_sha256"] == INIT_SHA
            and dispatch.valid_hash(plan["git"],40)
            and plan["git"] == os.environ.get("CASR_GIT_REVISION",plan["git"])
            and dispatch.valid_hash(plan["grant_id"],32)
            and plan["source_sha256"] == source_hashes()
            and all(plan[k] == h for k,h in features.items()), "unapproved policy identity")


def write_tensor_file(path, payload, *, replace=False):
    with atomic(path,replace=replace) as f:
        torch.save(payload,f)


def file_hashes(directory, *, exclude=None):
    out = {}
    for p in sorted(directory.rglob("*")):
        require(not p.is_symlink(), "no symlinks in a policy receipt")
        if p.is_file() and p != exclude:
            out[p.relative_to(directory).as_posix()] = sha(p)
    return out


def validate_receipt(directory, window, mode, policy_sha256):
    dispatch.key(window,mode)
    require(directory.parts[-4:] == ("train",window,mode,"s0")
            and dispatch.valid_hash(policy_sha256) and not (directory/"failed.json").exists(),
            "wrong directory or requested digest")
    dest = directory/"completed.json"
    done = read(dest)
    require(done["project"] == PROJECT and done["task"] == TASK and done["consumed"] is True
            and (done["window"],done["mode"],done["train_seed"],done["scene_seed"]) == (window,mode,0,None)
            and done["steps"] == done["optimizer_steps"] == STEPS and done["order_sha256"] == ORDER_SHA
            and done["init_sha256"] == INIT_SHA
            and done["policy_sha256"] == done["sha256"]["policy.pt"] == policy_sha256
            and {"manifest.json","policy.pt","progress.jsonl","checkpoint.pt","checkpoint.json",
                 "val.npz","eval_val.json","metrics_dim.json","stats.npz"} <= done["sha256"].keys()
            and file_hashes(directory,exclude=dest) == done["sha256"], "incomplete or mismatched receipt")
    return done


def load_policy(directory, window, mode, device, *, policy_sha256):
    """Load only a controller-approved terminal policy. Stateless fusion is checked separately."""
    directory = Path(directory)
    done = validate_receipt(directory,window,mode,policy_sha256)
    plan = read(directory/"manifest.json")
    feature_dir = directory.parents[2]/"features"
    feature = feature_identity(feature_dir,window)
    check_plan(plan,window,mode,feature)
    require((done["git"],done["grant_id"]) == (plan["git"],plan["grant_id"])
            and done["sha256"]["stats.npz"] == feature["stats_sha256"], "manifest mismatch")
    state = torch.load(directory/"policy.pt",map_location="cpu",weights_only=True)
    require(state["plan"] == plan and state["step"] == STEPS
            and state["state_dict"]["net.cond_embed.weight"].shape == (512,9)
            and tensor_hashes(state["normalization"]) == REFERENCE_STATS
            and all(x.dtype == torch.float32 and x.shape == (cache.STATS[k],)
                    for k,x in state["normalization"].items())
            and all(torch.isfinite(x).all() for x in state["state_dict"].values()), "bad terminal weights")
    # Construct outside inference mode, as in the original trainer.
    with torch.inference_mode(False):
        model = build_readout(mode,9,device)
        model.load_state_dict(state["state_dict"],strict=True)
        check_model(model,mode)
    norm = {k:x.to(device) for k,x in state["normalization"].items()}
    return model.eval(), norm, plan


@torch.inference_mode()
def predict_native(model, norm, q, video, touch, eps):
    """Single native draw, batched. Return physical 16x8 commands with no clipping."""
    n = len(q)
    require(not model.training and n > 0 and video.shape == (n,64,1024)
            and touch.shape == (n,16,512) and eps.shape == (n,16,8)
            and video.dtype == touch.dtype == torch.float16 and eps.dtype == torch.float32,
            "unexpected native inputs")
    cond = common.normalize(q,norm)
    flow = readout(model,touch.float(),video)
    return common.denormalize(fm.sample(flow,cond,eps,MIDPOINT),norm)


@torch.inference_mode()
def validate_native(model, bank, out):
    """Exactly the four original paired noise draws. No alternate observations or controls."""
    model.eval()
    ids, target = bank["ids"][NTRAIN:], bank["y"][NTRAIN:]
    require(ids.shape == (NVAL,2) and target.shape == (NVAL,16,8)
            and array_sha(ids) == VAL_IDS and array_sha(target) == VAL_TARGET, "validation labels")
    slices = []
    for i in range(0,len(ids),192):
        sl = slice(NTRAIN+i,NTRAIN+i+192)
        q,v,z = (bank[k][sl] for k in ("q","video","touch"))
        draws = []
        for draw in range(DRAWS):
            eps = torch.stack([noise(draw,TASK,e,t) for e,t in ids[i:i+192]]).to(q.device)
            draws.append(predict_native(model,bank["norm"],q,v,z,eps))
        slices.append(torch.stack(draws).cpu().numpy())
    native = np.concatenate(slices,axis=1)
    require(native.shape == (DRAWS,NVAL,16,8) and native.dtype == np.float32, "validation output")
    scores = fm.scores(native,target)
    with atomic(out/"val.npz") as f:
        np.savez(f,ids=ids,target=target,native=native)
    publish(out/"eval_val.json",{"native":scores})
    publish(out/"metrics_dim.json",{"native":scores["per_dim"]})
    return scores


def main():
    p = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument("--run",type=Path,required=True)
    p.add_argument("--window",choices=WINDOWS,required=True)
    p.add_argument("--mode",choices=MODES,required=True)
    p.add_argument("--grant",type=Path,required=True)
    p.add_argument("--resume",type=Path,help="controller-issued continuation of the same consumed grant")
    args = p.parse_args()
    from recog07_freeze_train_run import execute
    execute(**vars(args))


if __name__ == "__main__":
    main()
