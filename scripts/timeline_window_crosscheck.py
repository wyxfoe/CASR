"""Verify primary clocks, legal image identity and all host packet bytes independently."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import fcntl
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

import av
import cv2
import h5py
import numpy as np
from PIL import Image

from timeline_window_clock import fr3_times, indices, phase
from timeline_window_protocol import KEYS, TM, config, read, rows, require, save_json, sha, verify

CHANNELS = ("agentview","wristview","gsmini_left","gsmini_right")
cv2.setNumThreads(1)


def tac_indices(root, clocks):
    old, a = rows(clocks/"dev_index.csv"), rows(root/"proxy_windows.csv")
    names = dict(onset="first_tick", confirmation="confirm_tick", bilateral="bilateral_tick",
                 bilateral_confirmation="bilateral_confirm_tick")
    def key(r):
        return (r["mode"],r["scene"],r["config"],r["clock"])
    lookup = {key(j):j for j in old}
    require(len(old)==len(lookup)==624 and len(a)==640,"proxy denominators")
    missing, checked = 0, set()
    for row in a:
        k = (row["policy"], row["scene"], row["config"],names[row["anchor"]])
        if row["valid"]=="0":
            require(k not in lookup and k[3].startswith("bilateral"), "missing contact discrepancy")
            missing += 1
            continue
        require(k not in checked, "duplicate sample")
        checked.add(k)
        q = lookup[k]
        require(q["t"] == row["t"] and q["tick"]==row["anchor_tick"], "clock discrepancy")
        for left,right in (("frames","frames"),("early","first_half"),("late","second_half")):
            require(json.loads(row[left])==[int(v) for v in q[right].split()],"temporal group error")
        for left,right in (("span_approach","spans"), ("sample_approach","exact"),
                           ("approach_to_anchor","near"), ("two_post","post2"), ("pre","pre")):
            require((row[left]=="1")== (q[right]=="True"),(k,left))
    require(checked==set(lookup) and missing==16,"window set")
    return dict(n=len(checked), known_bilateral_missing_cells=missing)


def fr3_indices(root, x, p, cfg):
    sources, props, seen = {}, {}, set()
    for r in p["allowed_fr3"]:
        if r["reason"]=="included":
            ep, a, b = r["episode"],int(r["start"]),int(r["stop"])
            sources[ep] = fr3_times(x,ep,a,b)
            props[ep] = r
    anchors = {r["episode"]:r for r in rows(root/"inventory.csv")}
    with (root/"frames.csv").open() as buf:
        frames, duplicates = set(), Counter()
        for row in csv.DictReader(buf):
            ep, f = row["episode"], int(row["frame"])
            r = props[ep]
            lo = int(r["start"])
            require((ep,f) not in frames and lo<=f<int(r["stop"]) and int(row["frame_index"]) == f and
                    float(row["source_timestamp"])==sources[ep][f-lo], "unmatched frame clock")
            frames.add((ep,f))
            for ch in ("cam_front","cam_high","tactile_left","tactile_right"):
                duplicates[ch] += int(row[ch+"_same"]=="1")
    require(len(frames)==sum(map(len,sources.values())), "incomplete clock")
    with (root/"windows.csv").open() as f:
        for row in csv.DictReader(f):
            c, ep, t = row["config"],row["episode"],int(row["t"])
            entry, spec = props[ep], cfg[c]
            lo, hi = int(entry["start"]),int(entry["stop"])
            require(spec["fr3"] and (ep,t,c) not in seen and t-31 >= lo and t+16 < hi
                    and t%8 == 7 and row["split"]==entry["split"], "invalid decision")
            seen.add((ep,t,c))
            ix = indices(t,spec,lo,hi)
            h = len(ix)//2
            require(json.loads(row["indices"]) == list(ix) and json.loads(row["first_half"]) == list(ix[:h])
                    and json.loads(row["second_half"]) == list(ix[h:]) and
                    json.loads(row["phases_mod8"]) == phase(spec,8), "FR3 temporal grouping")
            times = sources[ep][np.array(ix)-lo].tolist()
            require(json.loads(row["source_times"]) == times and
                    abs(float(row["span_s"])-(times[-1]-times[0])) < 1e-9, "clock or span")
            require(int(row["tactile_start"])==t-31 and int(row["tactile_stop"])==t+1
                    and int(row["target_start"])==t+1 and int(row["target_stop"])==t+17 and
                    int(row["before_withdrawal"])==0 and int(row["padding"])==0,"cross-boundary")
            for label in ("over_gauze","stand_release"):
                idx = int(anchors[ep][label])
                require(int(row[label+"_exact"])==(idx in ix) and int(row[label+"_target"])==(t<idx<=t+16)
                        and int(row[label+"_tactile"])==(t-31<=idx<=t), "target versus evidence")
    require(len(seen)==6*14936, "missing Dispense decisions")
    return dict(segment_rows=len(frames), grid_windows=len(seen)//6, windows_checked=len(seen),
                repeated_neighbor_jpeg=dict(duplicates))


def camera_samples(stream, positions):
    samples = {}
    for start, n, offset, size in stream["index"][:].astype(np.int64):
        if not set(range(start,start+n)).intersection(positions):
            continue
        b = stream["encoded"][offset:offset+size].tobytes()
        with av.open(BytesIO(b),format="h264") as container:
            container.streams.video[0].thread_count=1
            for j, frame in enumerate(container.decode(video=0)):
                if start+j in positions:
                    samples[start+j] = frame.to_ndarray(format="rgb24",threads=1)
    require(set(samples)==positions, "camera payload missing")
    return samples


def images(audit, root, x, record, positions, packet=None):
    ep = record["episode"]
    path = x/record["source"]
    verify(path,record["sha256"])
    if record["split"] == "dev":
        require(record["scene"]=="9000" and record["has_rgb"]=="1", "not an imaged scene")
        observations = {}
        with ZipFile(path.parent/"rgb.zip") as z:
            for name in CHANNELS[:2]:
                for i in positions:
                    arr = np.frombuffer(z.read(f"{name}/{i:05}.jpg"),np.uint8)
                    observations[name,i] = cv2.cvtColor(cv2.imdecode(arr,1),cv2.COLOR_BGR2RGB)
    else:
        with h5py.File(path,"r") as f:
            demo = f["data/demo_0"]
            require(int(demo.attrs["seed"])==int(ep.split("/")[-1]) and
                    int(demo.attrs["num_samples"])==int(record["n_frames"]), "source identification")
            obs = demo["obs"]
            observations = {}
            if packet is not None:
                q = obs["joint_pos"][:].astype(np.float32)
                for t, item in packet.items():
                    np.testing.assert_array_equal(item["state"], q[[max(0,i) for i in range(t-8,t+1)]])
            for name in CHANNELS if packet is not None else CHANNELS[:2]:
                for i, sample in camera_samples(obs[name],positions).items():
                    observations[name,i] = sample
    if packet is not None:
        for t, item in packet.items():
            for ch, k in enumerate(CHANNELS):
                for j in range(32):
                    frame = max(0,t+j-31)
                    in_rgb = observations[k,frame]
                    if ch in (0,1):
                        expected = cv2.resize(in_rgb,(256,256),interpolation=cv2.INTER_AREA)
                        np.testing.assert_array_equal(expected,item["rgb"][j,ch])
                    else:
                        g = cv2.cvtColor(in_rgb,cv2.COLOR_RGB2GRAY)
                        expected = cv2.resize(g,(16,28),interpolation=cv2.INTER_AREA)
                        np.testing.assert_array_equal(expected,item["touch"][j,ch-2])
    for alias, t in audit.get(ep,[]):
        for delta in (-31,-13,0):
            for ch, k in enumerate(CHANNELS[:2]):
                p = root/"images"/f"{alias}_{delta}_{ch}.png"
                with Image.open(p) as im:
                    np.testing.assert_array_equal(np.asarray(im),observations[k,t+delta])


def audit_recog(run,x,independent,p):
    import os
    require(os.environ.get("CUDA_VISIBLE_DEVICES")=="","CPU only")
    pack = run/"perf/pack"
    verify(pack/"benchmark_keys.csv",KEYS)
    index = {r["episode"]:r for r in rows(run/"recog/inventory.csv")}
    clips = rows(independent/"recog/private_link.csv")
    wanted, packets, labels = defaultdict(set), defaultdict(dict), defaultdict(list)
    for r in clips:
        ep, t = r["episode"],int(r["t"])
        labels[ep].append((r["alias"], t))
        wanted[ep].update([t-31,t-13,t])
    with np.load(pack/"train.npz",allow_pickle=False) as fields:
        data = {k:fields[k] for k in fields.files}
    for i, r in enumerate(rows(pack/"benchmark_keys.csv")):
        ep, t = r["episode"], int(r["t"])
        wanted[ep].update(range(t-31,t+1))
        packets[ep][t] = {k:v[i] for k,v in data.items()}
    for ep, positions in wanted.items():
        r = index[ep]
        if r["split"]!="dev":
            require(r["split"] in ("train","val") and ep in p["allowed_recog"][r["split"]], "bad allowance")
        with (run/"integration/recog_read.lock").open("a") as lease:
            fcntl.flock(lease,fcntl.LOCK_EX)
            images(labels,independent/"recog",x,r,positions,packets.get(ep))
    return dict(episodes_read=len(wanted), audited_clips=len(clips), exact_native_review_images=len(clips)*6,
                verified_dense_windows=sum(map(len,packets.values())),
                rgb_and_touch_order=list(CHANNELS), verified_arrays=["rgb","touch","state"])


def review_fr3(root, independent):
    cases = rows(independent/"fr3/private_link.csv")
    links = {(r["episode"], int(r["t"])+delta, view):(r["alias"],delta,j) for r in cases
             for delta in (-31,-13,0) for j,view in enumerate(("cam_front","cam_high"))}
    checked = set()
    for row in rows(root/"review_frames.csv"):
        tag = row["episode"],int(row["frame"]),row["view"]
        if tag not in links:
            continue
        alias, d, j = links[tag]
        with Image.open(independent/"fr3/images"/f"{alias}_{d}_{j}.png") as im:
            small = im.resize((256,256), Image.Resampling.BILINEAR)
            require(sha256(im.tobytes()).hexdigest() == row["raw_sha256"] and
                    sha256(small.tobytes()).hexdigest() == row["policy_sha256"],"FR3 sensor mismatch")
        checked.add(tag)
    require(set(links)==checked, "missing FR3 evidence")
    return dict(audited_clips=len(cases), exact_review_images=len(links))


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for k in ("run","evidence","clocks","independent","out"):
        ap.add_argument("--"+k,required=True,type=Path)
    a=ap.parse_args()
    root, x = a.run, a.evidence
    import os
    os.environ.setdefault("HDF5_PLUGIN_PATH",str(x/TM/"deps/hdf5plugin/plugins"))
    p = read(root/"protocol.json")
    result = dict(dev=tac_indices(root/"recog",a.clocks),
                  fr3=fr3_indices(root/"fr3",x,p,config(root)),
                  fr3_images=review_fr3(root/"fr3",a.independent),
                  recog_images=audit_recog(root,x,a.independent,p))
    save_json(a.out,result)
    print(result)


if __name__=="__main__":
    main()
