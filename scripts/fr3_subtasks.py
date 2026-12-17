"""FR3 subtask boundaries and frozen features, restricted to training and validation.

The archived decision grid (31 + 8k) is kept intact. The segmenter may look
ahead for labelling. The model inputs stop at t for every emitted window.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import runpy
import sys
import time
from pathlib import Path
from zipfile import ZipFile

import numpy as np

def smooth(a):
    """Width-nine median on observations for offline labelling only."""
    padded = np.pad(a, ((4,4),) + ((0,0),)*(a.ndim-1), mode="symmetric")
    return np.median(np.lib.stride_tricks.sliding_window_view(padded,9,axis=0),axis=-1)

ROOT = Path(__file__).resolve().parents[1]
HISTORY, HORIZON, STRIDE = 32, 16, 8
VIDEO = (-30,-20,-10,0)
TASKS = ("cap", "draw", "dispense", "gauze")
def starts(mask, minimum=8):
    edges = np.flatnonzero(np.diff(np.r_[False,mask,False].astype(np.int8)))
    return [int(a) for a,b in edges.reshape(-1,2) if b-a >= minimum]

def segment(pose, state):
    """Thresholds are specific to the original FR3 workcell (metres, open fraction)."""
    x,y,z = smooth(pose[:,:3]).T
    g = smooth(state[:,7])
    n = len(g)
    if len(pose) != n or not np.isfinite(state).all() or not np.isfinite(pose).all():
        raise ValueError("invalid pose or state for segmentation")
    k = np.arange(n)
    events = {}
    def first(label,mask,span=8):
        matches = starts(mask,span)
        if not matches:
            raise LookupError(label)
        events[label] = matches[0]
        return matches[0]
    cuts = [0]
    try:
        cap = first("cap_grasp", (x<.59)&(z<.29)&(g<.47),12)
        pick = first("dropper_grasp", (k>cap+45)&(x>.60)&(y>.01)&(z>.29)&(z<.46)&(g<.39),12)
        opens = starts(g>.48,9)
        releases = [i for i in opens if cap<i<pick-45 and x[i]<.619]
        if not releases:
            raise LookupError("cap_release")
        events["cap_release"] = releases[-1]
        cuts.append(releases[-1]+12)
        dip = first("bottle_arrival",(k>pick+30)&(x<.59)&(z>.30)&(z<.427)&(g<.43),12)
        dispense = first("over_gauze",(k>dip+30)&(x>.585)&(y<.045)&(z>.27)&(z<.48)&(g<.38),8)
        # Last low, in-bottle visit, including regrasp/retry before transfer.
        cx,cy = np.median(x[dip:dip+60]),np.median(y[dip:dip+60])
        near = (x<.588)&(np.hypot(x-cx, y-cy)<.085)
        low = (k>=dip)&(k<dispense)&(near|((g>.39)&(x<.61)))&(z>.30)&(z<.40)
        a = np.flatnonzero(low)
        if not len(a):
            raise LookupError("bottle_depth")
        departure = int(a[-1])+1
        if dispense-departure < 42:
            # Lowering over gauze can also cross 40 cm. Use the last lift
            # out of the bottle region before the low descent over gauze.
            high = np.flatnonzero((k>dip+60)&(k<dispense)&(z>.43))
            if len(high):
                a = a[a<high[-1]]
                if len(a):
                    departure = int(a[-1])+1
        if dispense-departure < 20 or departure-dip<60:
            raise LookupError("ambiguous_withdrawal")
        events["withdrawal"] = departure
        cuts.append(departure)
        back = next((i for i in starts(g>.50,12) if i>dispense+20 and x[i]>.575 and .265<z[i]<.46),None)
        if back is None:
            raise LookupError("stand_release")
        events["stand_release"] = back
        cuts.append(back+12)
        gauze = first("gauze_grasp",(k>back+36)&(x>.55)&(z<.221)&(g<.38),6)
        box = next((i for i in starts(g>.50,6) if i>gauze+18 and x[i]>.675 and z[i]>.18),None)
        if box is None:
            raise LookupError("box_release")
        events["box_release"] = box
        cuts.append(n)
        reason="ok"
    except LookupError as error:
        reason=str(error)
    if any(b-a < 48 for a,b in zip(cuts,cuts[1:])):
        raise ValueError("unexpectedly short task")
    return cuts,events,reason


def source_check(source, name, vectors):
    """Check nominal frame numbering against the original LeRobot numeric fields."""
    import pyarrow.parquet as pq
    eid = int(name[2:])
    batch = "lt" if eid<20 else "long"
    row = eid if eid<20 else eid-20
    path = Path(source)/(batch+"_lerobot_v21")/"data/chunk-000"/f"episode_{row:06d}.parquet"
    columns = ["frame_index", "source_timestamp", "timestamp", "observation.state", "action","observation.pose"]
    tab = pq.ParquetFile(path).read(columns=columns)
    np.testing.assert_array_equal(tab["frame_index"].to_numpy(), np.arange(len(vectors["state"])))
    for key in ("state","action","pose","timestamp"):
        col = tab[("observation." if key in ("state","pose") else "") + key].combine_chunks()
        a = col.to_numpy(zero_copy_only=False) if key=="timestamp" else col.values.to_numpy().reshape(len(tab),-1)
        np.testing.assert_array_equal(np.asarray(a,dtype="f"),vectors[key])
    dt = np.diff(tab["source_timestamp"].to_numpy())
    if not np.isfinite(dt).all():
        raise ValueError(f"invalid acquisition clock at {name}")
    return {"hz":float(1/dt.mean()),"min_dt":float(dt.min()),"max_dt":float(dt.max()),
            "nonpositive":int((dt<=0).sum()),"gaps_100ms":int((dt>.1).sum())}


def sha(path):
    h = hashlib.sha256()
    with open(path,"rb") as f:
        for block in iter(lambda: f.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


def write(path, obj):
    with path.open("x") as f:
        json.dump(obj,f,indent=2,allow_nan=False)
        f.write("\n")


def partitions():
    names = [f"ep{i:03d}" for i in range(218)]
    split_names = runpy.run_path(str(ROOT/"tacloop/splits.py"))["split_names"]
    return dict(zip(("train","val","test"),split_names(names)))


def frame_ids(lo, hi):
    """Intersect with the original decision grid without clamping or padding."""
    first = HISTORY-1 + ((lo+STRIDE-1)//STRIDE)*STRIDE
    return np.arange(first,hi-HORIZON,STRIDE,dtype=np.int64)


def archive_signature(path):
    with ZipFile(path) as f:
        return {v.filename:[v.CRC,v.file_size] for v in f.infolist()}


def vectors(path):
    with np.load(path,allow_pickle=False) as a:
        q = {k:a[k] for k in ("pose","action","state","timestamp","valid")}
    n = len(q["timestamp"])
    if (q["state"].shape != (n,8) or q["action"].shape != (n,8) or q["pose"].shape != (n,6)
            or not np.isfinite(q["action"]).all() or not (q["valid"]==1).all()
            or np.max(np.abs(q["timestamp"] - np.arange(n)/30)) > 1e-4):
        raise ValueError(f"invalid FR3 arrays {path}")
    return q


def index(cache, source, out):
    split = partitions()
    if set(p.stem for p in cache.glob("ep*.npz")) != set(sum(split.values(),[])):
        raise ValueError("expected the 218 original episode names")
    rows, files, totals = [],{},{}
    for subset in ("train","val"):
        counts = {key:dict(episodes=0,windows=0,frames=0) for key in TASKS}
        totals[subset] = counts
        for name in split[subset]:
            path = cache/(name+".npz")
            q = vectors(path)
            bounds, events, missing = segment(q["pose"],q["state"])
            clock = source_check(source,name,q)
            if clock["nonpositive"]:
                raise ValueError(f"non-monotonic acquisition clock {name}")
            files[name] = dict(split=subset,frames=len(q["state"]),bounds=bounds,
                               events=events,first_missing=missing,clock=clock,
                               archive=archive_signature(path))
            for i,task in enumerate(TASKS):
                ok = i+1 < len(bounds)
                lo,hi = bounds[i:i+2] if ok else (None,None)
                n = len(frame_ids(lo,hi)) if ok else 0
                rows.append(dict(episode=name,split=subset,task=task,start=lo,stop=hi,
                                 windows=n,reason="included" if ok else missing))
                if ok:
                    counts[task]["episodes"] += 1
                    counts[task]["frames"] += hi-lo
                    counts[task]["windows"] += n
    out.mkdir(parents=True,exist_ok=True)
    with (out/"segments.csv").open("x", newline="") as f:
        writer = csv.DictWriter(f,fieldnames=rows[0].keys(),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    write(out/"index.json",dict(split=split,totals=totals,records=files,script=sha(__file__),
                               csv=sha(out/"segments.csv"),start_inclusive_stop_exclusive=True,
                               history=HISTORY,horizon=HORIZON,stride=STRIDE,video_offsets=VIDEO))
    print(json.dumps(totals),flush=True)


def read_index(root):
    idx = json.loads((root/"index.json").read_text())
    parts = partitions()
    if (idx["script"]!=sha(__file__) or idx["csv"]!=sha(root/"segments.csv") or
            idx["split"]!=parts or set(idx["records"])!=set(parts["train"]+parts["val"])):
        raise ValueError("unmatched segmentation source, rows or held-out episode split")
    for sub in ("train","val"):
        for name in parts[sub]:
            r = idx["records"][name]
            bounds = r["bounds"]
            if (r["split"]!=sub or bounds[0]!=0 or len(bounds)>5 or bounds[-1]>r["frames"]
                    or any(not len(frame_ids(i,j)) for i,j in zip(bounds,bounds[1:]))):
                raise ValueError(f"unusable boundaries for {name}")
    return idx


def layout(record):
    result = []
    ends = record["bounds"]
    for j,(lo,hi) in enumerate(zip(ends,ends[1:])):
        result.extend((j,int(t)) for t in frame_ids(lo,hi))
    return np.asarray(result,dtype="i8").reshape(-1,2)


def numeric(q, times):
    from openvitac_fm import condition
    return dict(condition=condition(q["state"][times[:,None]+np.arange(-8,1)]),
                target=q["action"][times[:,None]+np.arange(1,HORIZON+1)],anchor=q["action"][times])


def encode_episode(path, stamps, model, tok, batch, dev):
    import torch
    from tacloop.data import _FrameReader
    q = vectors(path)
    times = stamps[:,1]
    v,z = [],[]
    with ZipFile(path) as source, source.open("cams.npy") as cam, source.open("tactile.npy") as tac:
        rgb,pads = _FrameReader(cam), _FrameReader(tac)
        if rgb.frame_shape!=(2,256,256,3) or pads.frame_shape!=(2,224,128):
            raise ValueError(f"unexpected cameras or pads in {path}")
        for start in range(0,len(times),batch):
            t = times[start:start+batch]
            lo,hi = int(t[0])-HISTORY+1,int(t[-1])+1
            # The reader may span a boundary for I/O. Indexing is strictly per decision.
            obs = rgb.read(lo,hi)[t[:,None]+np.asarray(VIDEO)-lo]
            touch = pads.read(lo,hi)[t[:,None]+np.arange(1-HISTORY,1)-lo]
            x = torch.as_tensor(obs,device=dev).permute(0,2,1,5,3,4).float()/255
            with torch.autocast("cuda",dtype=torch.bfloat16):
                v.append(model.encode_pooled(x).half().cpu().numpy())
            y = torch.as_tensor(touch,device=dev).transpose(1,2).contiguous().float()/255
            z.append(tok.encode_tactile(y).half().cpu().numpy())
    items = dict(ids=stamps,video=np.concatenate(v),touch=np.concatenate(z),**numeric(q,times))
    if (items["video"].shape!=(len(times),64,1024) or items["touch"].shape!=(len(times),16,512)
            or not all(np.isfinite(a).all() for a in items.values())):
        raise ValueError("invalid FR3 feature bank")
    return items


def extract(cache, root, dev, batch):
    import torch
    sys.path.insert(0,str(ROOT))
    from scripts.train_policy import FrozenTactileTokenizer
    from tacloop.video_memory import VideoMemory, JEPA_DIR
    idx = read_index(root)
    out = root/"features"
    out.mkdir(exist_ok=True)
    torch.cuda.set_device(dev)
    torch.set_num_threads(3)
    tokpath = ROOT/"runs/tactile_ae_v3.pt"
    snapshot = next((Path(JEPA_DIR)/"snapshots").glob("*"))
    plan = dict(index=sha(root/"index.json"),ae=sha(tokpath),jepa=sha(snapshot/"model.safetensors"),
                builder=sha(__file__),scripts={p:sha(ROOT/p) for p in [
                    "tacloop/data.py","scripts/train_policy.py","scripts/train_tactile_vqvae.py",
                    "tacloop/tactile_tokenizer.py","tacloop/video_memory.py","scripts/openvitac_fm.py"]},
                batch=batch,torch=str(torch.__version__),device=torch.cuda.get_device_name(dev))
    if (out/"manifest.json").exists():
        if json.loads((out/"manifest.json").read_text())!=plan:
            raise ValueError("cannot mix feature protocols")
    else:
        write(out/"manifest.json",plan)
    tok = FrozenTactileTokenizer(torch.load(tokpath,map_location="cpu",weights_only=True)).to(dev).eval()
    if not tok.no_vq:
        raise ValueError("expected the frozen continuous tokenizer")
    vm = VideoMemory(t_slots=2).to(dev).eval()
    start = time.monotonic()
    hashes = {}
    with torch.inference_mode():
        for name,r in idx["records"].items():
            stamps = layout(r)
            if not len(stamps):
                continue
            path = cache/(name+".npz")
            if archive_signature(path)!=r["archive"]:
                raise ValueError(f"cache components differ at {name}")
            dst = out/(name+".npz")
            rec = out/(name+".json")
            if rec.exists():
                if sha(dst)!=json.loads(rec.read_text())["sha256"]:
                    raise ValueError(f"invalid prior output {dst}")
            else:
                payload = encode_episode(path,stamps,vm,tok,batch,dev)
                with dst.open("xb") as f:
                    np.savez(f,**payload)
                del payload
                write(rec,dict(sha256=sha(dst),windows=len(stamps)))
            hashes[name] = json.loads(rec.read_text())["sha256"]
            print("FEATURES",name,len(hashes),len(stamps),round(time.monotonic()-start,1),flush=True)
    summary = dict(manifest=sha(out/"manifest.json"),files=hashes)
    if not (out/"complete.json").exists():
        write(out/"complete.json",summary)
    elif json.loads((out/"complete.json").read_text())!=summary:
        raise ValueError("feature hashes changed")
    print("COMPLETE",len(hashes),flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job",choices=["index","extract"])
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--cache",type=Path,default=ROOT.parent/"tac-loop/work/d1/cache_all")
    parser.add_argument("--source",type=Path,default=ROOT.parent)
    parser.add_argument("--device",default="cuda:0")
    parser.add_argument("--batch",type=int,default=32)
    a = parser.parse_args()
    if a.job=="index":
        index(a.cache,a.source,a.out)
    else:
        extract(a.cache,a.out,a.device,a.batch)
