"""Independent CPU-only audit of the 90 whitelisted recordings and archived labels."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

import cv2
import numpy as np
import torch

import recog07_freeze_common as common
import recog07_freeze_train_data as data
from recog07_freeze_train_data import TASK, TICKS, PROBE, array_sha, read, require, sha
from tacmind_features import frames, history, windows


def audit(root, archive, tok, out):
    from benchmark.contracts import ObservationActionSpec, GRIPPER_REPRESENTATION, STATE_NAMES
    from benchmark.io.image_storage import RGBSequence
    table, rows = data.catalog(root)
    spec = data.legacy(root, rows)
    require(all(sha(root/"TacMind/benchmark"/p) == h for p,h in table["reference"].items()),
            "official spec changed")
    require(sha(tok) == spec["ae"] and torch.load(tok, map_location="cpu", weights_only=True)["no_vq"],
            "continuous encoder identity")
    with (archive/"inventory.csv").open() as f:
        by_name = {r["episode"]:r for r in csv.DictReader(f) if r["split"] in ("train","val")}
    require(set(by_name) == {r["name"] for r in rows}, "old numeric index")
    old = root/"cache_v1"/TASK
    report, pads, labels, val_ids, independent = [], [], [], [], []
    for row in rows:
        name, n, count = row["name"], row["frames"], row["count"]
        entry = by_name[name]
        p = archive/"numeric"/f"recog_07_{row['seed']}.npz"
        require(entry["sha256"] == row["sha256"] and entry["split"] == row["split"]
                and sha(p) == entry["numeric_sha256"], "old numeric archive mismatch")
        with data.recording(root, row) as ep, np.load(p) as ref:
            meta = json.loads(ep.demo.parent.attrs["env_args"])
            official = ObservationActionSpec.from_env_args(meta)
            require(official == ObservationActionSpec.from_dict(table["spec"])
                    and official.state_names == STATE_NAMES
                    and meta["gripper_action"]["representation"] == GRIPPER_REPRESENTATION,
                    "controller units")
            u, measured = official.read_joint_trajectory(ep.demo)
            state = ep.proprio(slice(0,n))
            q, y = data.labels(ep)
            clock = ep.demo["obs/gsmini_contact_time"][:]
            require(clock.shape == (n,5) and np.allclose(np.diff(clock.ravel()),.01,atol=1e-9,rtol=0)
                    and np.max(np.abs(u[:,7])) <= 1.00001, "100 Hz clock or gripper range")
            for a,b in ((u,ref["raw"]), (u,ref["sent"]), (state,ref["q"]), (measured,state[:,:7]),
                        (q,state[:count]), (clock,ref["clock"]), (u,ep.action(slice(0,n)))):
                np.testing.assert_array_equal(a,b)
            np.testing.assert_array_equal(y, np.lib.stride_tricks.sliding_window_view(u,16,axis=0).transpose(0,2,1))
            c0,y0 = windows(state,u)
            np.testing.assert_array_equal(q,c0[:,:9])
            np.testing.assert_array_equal(y,y0)
            t = np.arange(count)
            np.testing.assert_array_equal(common.frames(t,"R4"),frames(t))
            np.testing.assert_array_equal(common.history(t),history(t))
            np.testing.assert_array_equal(common.frames(t,"L16"),np.maximum(t[:,None]-np.arange(30,-1,-2),0))
            touch = data.sensors(ep, data.TACTILE, 0, n)
            np.testing.assert_array_equal(touch,ref["touch"])
            if row["split"] == "train":
                pads.append(touch)
            else:
                val_ids.append(np.column_stack((np.full(count,row["seed"]),t)))
            labels.append(y)
            if row["seed"] == PROBE:
                full, z = data.native_arrays(root,spec,row,q,y)
                data.check_arrays(row,q,y,full,z)
                streams = {k:RGBSequence(ep.demo["obs"][k])[:max(TICKS)+1]
                           for k in data.CAMERAS+data.TACTILE}
                for window in common.WINDOWS:
                    for tick in TICKS:
                        packet = data.read_observation(root,window,PROBE,tick)
                        np.testing.assert_array_equal(packet["state"],q[tick])
                        for i,key in enumerate(data.CAMERAS):
                            pixels = np.stack([cv2.resize(streams[key][max(0,tick+d)],(256,256),
                                                         interpolation=cv2.INTER_AREA) for d in common.OFFSETS[window]])
                            np.testing.assert_array_equal(packet["rgb"][:,i],pixels)
                        for i,key in enumerate(data.TACTILE):
                            pixels = np.stack([data.tactile_image(streams[key][max(0,tick+d)]) for d in range(-31,1)])
                            np.testing.assert_array_equal(packet["touch"][:,i],pixels)
                        independent.append(dict(window=window,t=tick,
                                                **{k:array_sha(v) for k,v in packet.items()}))
            report.append(dict(name=name,split=row["split"],frames=n,windows=count,sha256=row["sha256"],
                               q=array_sha(q),y=array_sha(y),pads=array_sha(touch),
                               changed_pad_rows=np.any(touch[1:]!=touch[:-1],axis=(2,3)).sum(0).tolist()))
            print("checked",len(report),name,n,count,flush=True)
    train = np.concatenate(pads).astype("f")/255
    rest = train.mean(0,dtype="d").astype("f")
    scale = max(float((train-rest).std()),1e-5)
    with np.load(old/"sensor.npz") as cal:
        np.testing.assert_array_equal(rest,cal["rest"])
        require(scale == float(cal["scale"]), "calibration scale mismatch")
    ids, target = np.concatenate(val_ids), np.concatenate(labels[80:])
    orders = {}
    for mode in common.MODES:
        d = root/"policy/caps01"/TASK/(mode+"_s0")
        done, plan = read(d/"completed.json"), read(d/"manifest.json")
        require(all(sha(d/k) == h for k,h in done["sha256"].items())
                and plan["split_sha256"] == data.SPLIT and plan["cache_sha256"] == data.LEGACY
                and plan["config"]["condition_dim"] == 36 and plan["config"]["mode"] == mode
                and (plan["train"],plan["val"]) == (data.NTRAIN,data.NVAL), "archived manifest")
        with np.load(d/"val.npz") as val:
            np.testing.assert_array_equal(ids,val["ids"])
            np.testing.assert_array_equal(target,val["target"])
        orders[mode] = done["order_sha256"]
    require(len(set(orders.values())) == 1, "historical sampler order changed")
    result = dict(verified=data.VERIFIED,legacy=data.LEGACY,split=data.SPLIT,
                  episodes=report,train_frames=len(train),val_frames=table["frames"]["val"],
                  test_manifest=len(table["split"]["test"]),test_payloads=0,official_commands=sum(x["frames"] for x in report),
                  windows=[sum(map(len,labels[:80])),len(ids)],old_validation_ids=array_sha(ids),
                  old_validation_target=array_sha(target),old_order_sha256=orders,
                  train_calibration=dict(rest=array_sha(rest),scale=scale,sha256=spec["files"]["sensor.npz"]),
                  ae=spec["ae"],no_vq=True,packets=independent,
                  clock="20 Hz pre-action control rows, 100 Hz force, no separate image exposure timestamps")
    data.publish(out,result)
    print(json.dumps({k:v for k,v in result.items() if k not in ("episodes","packets")}),flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for key in ("root","archive","tok","out"):
        ap.add_argument("--"+key,required=True,type=Path)
    args = ap.parse_args()
    sys.path.insert(0,str(args.root/"TacMind"))
    cv2.setNumThreads(1)
    audit(**vars(args))
