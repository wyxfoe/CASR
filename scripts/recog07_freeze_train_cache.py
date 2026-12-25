"""Build one shared R4/L16 native bank. One invocation owns one explicit shard."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import re
import time

import numpy as np
import torch

import recog07_freeze_common as common
import recog07_freeze_train_data as data
from openvitac_fm import ROOT, digest
from recog07_freeze_train_data import (NTRAIN, NVAL, PROBE, TASK, TICKS, array_sha, atomic,
                                      publish, read, read_observation, require, sha)
from tacmind_features import frames as old_frames, history as old_history, jepa_sha

__all__ = ["load_sample", "read_observation", "manifests", "read_episode", "load_stats"]
FORMAT = "recog07-s3-native-v1"
STATS = {"cm":9, "cs":9, "ym":8, "ys":8}


def sources():
    paths = [Path(__file__), Path(common.__file__), Path(data.__file__)]
    return {p.name:sha(p) for p in paths}


def make_plan(root, shards, batch, tok):
    require(1 <= shards <= 90 and 1 <= batch <= 128, "shard count or batch")
    git = os.environ["CASR_GIT_REVISION"]
    require(re.fullmatch("[0-9a-f]{40}",git), "missing execution SHA")
    table, rows = data.catalog(root)
    spec = data.legacy(root,rows)
    require(sha(tok) == spec["ae"] and jepa_sha() == spec["jepa"], "wrong frozen encoder")
    for row in rows:
        row["native_sha256"] = spec["files"][str(row["seed"])+".npz"]
    return dict(format=FORMAT, task=TASK, git=git, verified=data.VERIFIED, legacy=data.LEGACY,
                collection=table["catalog_sha256"], split_sha256=data.SPLIT, rows=rows,
                ntrain=80, train=NTRAIN, val=NVAL, shards=shards, batch=batch,
                source_sha256=sources(), encoding=spec["encoding"], preprocess=spec["source"],
                sensor=spec["files"]["sensor.npz"], ae=spec["ae"], jepa=spec["jepa"],
                cameras=list(data.CAMERAS), pads=list(data.TACTILE), no_vq=True, history=32,
                offsets={k:list(v) for k,v in common.OFFSETS.items()}, condition_dim=9,
                horizon=16, action_offset=0, spatial="16x16 to 4x4", temporal="FP16 -> FP32 mean -> FP16",
                storage="R4=legacy.full, touch=legacy.touch, L16=real RGB BF16 V-JEPA 2")


def share_plan(cache, plan):
    try:
        publish(cache/"plan.json", plan)
    except FileExistsError:
        require(read(cache/"plan.json") == plan, "different shard plan")


def indices(n):
    t = np.arange(n)
    r4, long = (common.frames(t,w) for w in ("R4","L16"))
    pad = common.history(t)
    require(np.array_equal(r4,old_frames(t)) and np.array_equal(pad,old_history(t))
            and np.array_equal(long,np.maximum(t[:,None]-np.arange(30,-1,-2),0))
            and np.array_equal(r4,long[:,-4:]), "sampling drift")
    return r4, long, pad


def shard_rows(plan, shard):
    require(0 <= shard < plan["shards"], "invalid shard")
    return plan["rows"][shard::plan["shards"]]


def paths(row):
    seed = str(row["seed"])
    return {"shared":"shared/"+seed+".npz", "R4":"R4/"+seed+".npy", "L16":"L16/"+seed+".npy"}


@torch.inference_mode()
def encode_long(vm, rgb, ix, batch, device):
    require(rgb.shape == (len(ix),2,256,256,3) and rgb.dtype == np.uint8, "unprocessed RGB")
    pixels = torch.as_tensor(rgb,device=device).permute(0,1,4,2,3)
    chunks = []
    for start in range(0,len(ix),batch):
        clips = ix[start:start+batch]
        out = common.visual_tokens(vm,pixels,clips,"L16")
        require(out.shape == (len(clips),64,1024) and out.dtype == torch.float16, "bad temporal pooling")
        chunks.append(out.cpu().numpy())
    return np.concatenate(chunks)


def materialize(root, cache, plan, row, spec, vm, device):
    # Strip the extra legacy digest before looking up a recording in the whitelist.
    source = {k:v for k,v in row.items() if k != "native_sha256"}
    with data.recording(root, source) as ep:
        q,y = data.labels(ep)
        r4,touch = data.native_arrays(root,spec,row,q,y)
        data.check_arrays(row,q,y,r4,touch)
        short,long,pad = indices(len(q))
        rgb = data.sensors(ep,data.CAMERAS,0,len(q))
    # Immutable before the only JEPA call sequence. An interrupted extraction
    # cannot automatically run a second time, even if its final receipt is absent.
    seed = str(row["seed"])
    claim = dict(plan=digest(plan), seed=row["seed"], ordinal=row["ordinal"],
                 input_sha256=array_sha(rgb), R4=array_sha(short), L16=array_sha(long),
                 history=array_sha(pad), native_sha256=row["native_sha256"])
    if row["seed"] == PROBE:
        claim["probe_rgb"] = {w:{str(t):array_sha(rgb[ix[t]]) for t in TICKS}
                              for w,ix in (("R4",short),("L16",long))}
    publish(cache/"claims"/(seed+".json"),claim)
    l16 = encode_long(vm,rgb,long,plan["batch"],device)
    data.check_arrays(row,q,y,l16,touch)
    dest = paths(row)
    with atomic(cache/dest["shared"]) as f:
        np.savez(f,q=q,y=y,touch=touch)
    for window,video in (("R4",r4),("L16",l16)):
        with atomic(cache/dest[window]) as f:
            np.save(f,video,allow_pickle=False)
    return dict(**claim, files={k:sha(cache/v) for k,v in dest.items()},
                raw_q=array_sha(q), commands=array_sha(y), touch=array_sha(touch),
                native_full=array_sha(r4), pooled=array_sha(l16))


def build(root, cache, shard, shards, batch, tok):
    import cv2
    from tacloop.video_memory import VideoMemory
    cv2.setNumThreads(1)
    require(0 <= shard < shards <= 90 and not (cache/"complete.json").exists(), "closed or invalid shard")
    plan = make_plan(root,shards,batch,tok)
    share_plan(cache,plan)
    wanted = shard_rows(plan,shard)
    stamp = cache/"shards"/f"{shard}.json"
    require(not stamp.exists(), "shard already complete")
    spec = data.legacy(root,plan["rows"])
    device = torch.device("cuda:0")
    require(torch.cuda.device_count() == 1 and torch.cuda.is_bf16_supported(), "need one leased BF16 GPU")
    torch.manual_seed(0)
    vm = VideoMemory(t_slots=2).eval().requires_grad_(False).to(device)
    info = dict(plan=digest(plan),shard=shard,git=plan["git"],device=torch.cuda.get_device_name(device),
                gpu=os.environ.get("CASR_GPU_UUID",os.environ.get("CUDA_VISIBLE_DEVICES")),
                torch=str(torch.__version__), python=os.sys.executable, pid=os.getpid(), rows=[])
    print("BUILD",info,flush=True)
    start = time.monotonic()
    for row in wanted:
        receipt = cache/"episodes"/f"{row['seed']}.json"
        if receipt.exists():
            require(read(receipt)["plan"] == digest(plan), "different previous episode")
        else:
            require(not (cache/"claims"/receipt.name).exists(), "unfinished extraction, inspect before continuing")
            report = materialize(root,cache,plan,row,spec,vm,device)
            publish(receipt,report)
        info["rows"].append([row["seed"],sha(receipt)])
        print("READY",shard,row["seed"],row["count"],round(time.monotonic()-start,2),flush=True)
    publish(stamp,info)
    print("SHARD COMPLETE",shard,sha(stamp),flush=True)


def read_episode(cache, window, row, hashes):
    require(window in common.WINDOWS, "window")
    names = paths(row)
    shared, video = (Path(cache)/names[k] for k in ("shared", window))
    require(sha(shared) == hashes["shared"] and sha(video) == hashes[window], "episode digest mismatch")
    with np.load(shared,allow_pickle=False) as a:
        require(set(a.files) == {"q","y","touch"}, "bad shared arrays")
        q,y,touch = a["q"],a["y"],a["touch"]
    v = np.load(video,allow_pickle=False)
    data.check_arrays(row,q,y,v,touch)
    return dict(q=q,y=y,video=v,touch=touch)


def checked_records(cache, plan):
    records = {}
    for i in range(plan["shards"]):
        done = read(cache/"shards"/f"{i}.json")
        rows = shard_rows(plan,i)
        require(done["plan"] == digest(plan) and done["shard"] == i and done["git"] == plan["git"]
                and [p[0] for p in done["rows"]] == [r["seed"] for r in rows], "shard coverage")
        for row, (seed,h) in zip(rows,done["rows"]):
            path = cache/"episodes"/f"{seed}.json"
            require(sha(path) == h and seed not in records, "duplicate or changed episode")
            rec = read(path)
            claim = read(cache/"claims"/path.name)
            short,long,pad = indices(row["count"])
            require(all(rec[k] == v for k,v in claim.items()) and rec["plan"] == digest(plan)
                    and rec["seed"] == seed and rec["ordinal"] == row["ordinal"]
                    and rec["native_sha256"] == row["native_sha256"] and rec["R4"] == array_sha(short)
                    and rec["L16"] == array_sha(long) and rec["history"] == array_sha(pad), "input identity")
            require(all(sha(cache/v) == rec["files"][k] for k,v in paths(row).items()),"feature corruption")
            require(rec["files"]["R4"] != rec["files"]["L16"], "identical video caches")
            records[seed] = rec
    require(len(records) == len(plan["rows"]) == 90, "incomplete episode coverage")
    return records


def load_stats(cache):
    with np.load(Path(cache)/"stats.npz",allow_pickle=False) as a:
        norm = {k:a[k] for k in a.files}
    require(norm.keys() == STATS.keys() and all(x.shape == (STATS[k],) and x.dtype == np.float32
            and np.isfinite(x).all() for k,x in norm.items())
            and all((norm[k] >= np.float32(1e-5)).all() for k in ("cs","ys")), "S3 statistics")
    return norm


def window_spec(plan, window):
    return dict(window=window, offsets=plan["offsets"][window], slots=len(plan["offsets"][window])//2,
                pooling="identity" if window == "R4" else "mean FP32 slots 0:4,4:8 per camera and cell",
                dtype="float16", shape=[64,1024], preprocessing=digest({k:plan[k] for k in
                ("source_sha256","preprocess","encoding","jepa","sensor","ae","cameras","pads","spatial")}))


def seal(root, cache):
    require(not (cache/"complete.json").exists(), "already sealed")
    p = read(cache/"plan.json")
    _,rows = data.catalog(root)
    spec = data.legacy(root,rows)
    require(p["source_sha256"] == sources() and p["legacy"] == data.LEGACY
            and p["rows"] == [dict(r,native_sha256=spec["files"][str(r["seed"])+".npz"]) for r in rows]
            and (p["jepa"],p["ae"],p["sensor"]) == (spec["jepa"],spec["ae"],spec["files"]["sensor.npz"]),
            "plan drift")
    records = checked_records(cache,p)
    q,y,ids = [],[],[]
    for row in rows:
        rec = records[row["seed"]]
        with np.load(cache/paths(row)["shared"],allow_pickle=False) as a:
            state,target = a["q"],a["y"]
            require(array_sha(state) == rec["raw_q"] and array_sha(target) == rec["commands"]
                    and array_sha(a["touch"]) == rec["touch"],"changed shared contents")
        if row["split"] == "train":
            q.append(state)
            y.append(target)
        ids.append(np.column_stack((np.full(row["count"],row["seed"]),np.arange(row["count"]))))
    ids = np.concatenate(ids).astype("<i8")
    require(len(ids) == NTRAIN+NVAL and sum(map(len,q)) == NTRAIN, "row count")
    with atomic(cache/"seal.lock") as f:
        f.write(digest(p).encode())
    stats = common.statistics(np.concatenate(q),np.concatenate(y))
    with atomic(cache/"stats.npz") as f:
        np.savez(f,**stats)
    common_fields = dict(format=FORMAT,plan_sha256=sha(cache/"plan.json"),stats_sha256=sha(cache/"stats.npz"),
                         stats={k:array_sha(v) for k,v in load_stats(cache).items()},
                         train=NTRAIN,val=NVAL,train_ids=array_sha(ids[:NTRAIN]),val_ids=array_sha(ids[NTRAIN:]),
                         shared={str(k):v["files"]["shared"] for k,v in records.items()})
    windows = {}
    for w in common.WINDOWS:
        path = cache/w/"complete.json"
        publish(path,dict(**common_fields,**window_spec(p,w),
                          video={str(k):v["files"][w] for k,v in records.items()}))
        windows[w] = sha(path)
    publish(cache/"complete.json",dict(**common_fields,windows=windows,probe_rgb=records[PROBE]["probe_rgb"],
                                       episodes={str(k):digest(v) for k,v in records.items()}))
    print("SEALED",sha(cache/"complete.json"),windows,common_fields["stats_sha256"],flush=True)


def manifests(cache, window):
    """Verify the portable metadata only. Payload verification occurs on each read."""
    cache = Path(cache)
    require(window in common.WINDOWS,"wrong window")
    p,m = read(cache/"plan.json"),read(cache/"complete.json")
    require(p["format"] == m["format"] == FORMAT and p["task"] == TASK and p["split_sha256"] == data.SPLIT
            and p["legacy"] == data.LEGACY and p["verified"] == data.VERIFIED
            and p["offsets"] == {k:list(v) for k,v in common.OFFSETS.items()}
            and p["condition_dim"] == 9 and p["ntrain"] == 80 and len(p["rows"]) == 90
            and p["train"] == m["train"] == NTRAIN and p["val"] == m["val"] == NVAL
            and sha(cache/"plan.json") == m["plan_sha256"] and sha(cache/"stats.npz") == m["stats_sha256"]
            and m["stats"] == {k:array_sha(v) for k,v in load_stats(cache).items()}, "metadata identity")
    require(p["source_sha256"] == sources(), "encoding implementation changed")
    path = cache/window/"complete.json"
    v = read(path)
    require(sha(path) == m["windows"][window] and all(v[k] == h for k,h in window_spec(p,window).items())
            and all(v[k] == m[k] for k in ("plan_sha256","stats_sha256","train_ids","val_ids","shared"))
            and set(v["video"]) == set(m["shared"]) == {str(r["seed"]) for r in p["rows"]}, "wrong cache")
    return p,m,v


def load_sample(cache, window, episode, t):
    """Read one sealed (episode, t) as unbatched q, y, video and touch NumPy arrays."""
    p,m,v = manifests(cache,window)
    row = data.find_row(p["rows"],episode,t)
    k = str(row["seed"])
    a = read_episode(cache,window,row,{"shared":m["shared"][k],window:v["video"][k]})
    return {name:x[t].copy() for name,x in a.items()}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    ops = p.add_subparsers(dest="op",required=True)
    b,s = ops.add_parser("build"),ops.add_parser("seal")
    for cmd in (b,s):
        cmd.add_argument("--root",type=Path,required=True)
        cmd.add_argument("--cache",type=Path,required=True)
    b.add_argument("--shard",type=int,required=True)
    b.add_argument("--shards",type=int,required=True)
    b.add_argument("--batch",type=int,default=24)
    b.add_argument("--tok",type=Path,default=ROOT/"runs/tactile_ae_v3.pt")
    args = vars(p.parse_args())
    op = args.pop("op")
    (build if op == "build" else seal)(**args)


if __name__ == "__main__":
    main()
