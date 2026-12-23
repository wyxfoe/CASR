"""UniVTAC Isaac 5.1 clean51 control and sensor contract, with no simulator imports."""
from __future__ import annotations

from pathlib import Path
import json

import numpy as np

from tacmind_rollout import read, checksum, require

TASK = "grasp_classify"
REV = "d541e5568227ca3b66104d294f63c80acad7c52c"
DATA = "e1aee7b0c95543b535e0146b2de3ee1bc6ddaabd"
SEEDS = (8800, 8801, 8802, 8803, 8804)
CAMERAS = ("head","wrist")
TACTILE = ("left_tactile","right_tactile")
N, H, EXEC = 16, 16, 8
MODES = ("vision", "parallel", "query", "hybrid")


def protocol(root):
    from tacloop.splits import split_names
    path = Path(root)/"data"/"isaac51"/TASK
    manifest = read(path/f"verified_{N}.json")
    names = [f"episode_{i:03d}" for i in range(100)]
    train, val, test = split_names(names, seed=0)
    require(manifest["version"]==DATA and manifest["task"]==TASK and
            manifest["train"]==train[:N] and manifest["val"]==val[:2] and
            len(test)==manifest["excluded_test"]==10, "unexpected split")
    keys = manifest["train"]+manifest["val"]
    meta = read(path/"metadata.json")
    require(set(manifest["files"])==set(keys) and checksum(path/"metadata.json")==manifest["metadata"]
            and not set(SEEDS).intersection(row["seed"] for row in meta.values()),"overlapping scene seeds")
    for k in keys:
        rid = str(int(k[-3:]))
        row = manifest["files"][k]
        require(row["file"]==f"isaac51/{TASK}/hdf5/{rid}.hdf5" and
                meta[rid]["seed"]==row["seed"] and meta[rid]["result"]=="success","episode identity")
    return manifest


def decode(value):
    import cv2
    # Upstream img_to_stream uses imencode on the unpermuted RGB tensor and
    # stream_to_img calls imdecode. The two OpenCV calls preserve channel order.
    raw = cv2.imdecode(np.frombuffer(value,dtype=np.uint8), cv2.IMREAD_COLOR)
    require(raw is not None, "invalid jpeg")
    return raw


def sensors(q, views, fingers):
    import cv2
    require(q.shape==(9,) and np.isfinite(q).all() and len(views)==len(fingers)==2,
            "expected Franka joints and two RGB pairs")
    require(all(x.dtype==np.uint8 and x.shape==(270,480,3) for x in views) and
            all(x.dtype==np.uint8 and x.shape==(240,320,3) for x in fingers), "camera contract")
    rgb = np.stack([cv2.resize(x,(256,256),interpolation=cv2.INTER_AREA) for x in views])
    pad = np.stack([cv2.resize(cv2.cvtColor(x,cv2.COLOR_RGB2GRAY),(16,28),interpolation=cv2.INTER_AREA)
                    for x in fingers])
    # Same representation as official replay: first finger, not the sum of the two.
    return np.array(q[:8],dtype="f",copy=True),rgb,pad


def episode(root, row):
    import h5py
    path = Path(root)/"data"/row["file"]
    require(checksum(path)==row["sha256"],"invalid UniVTAC HDF5")
    with h5py.File(path,"r") as f:
        q = f["embodiment/joint"][:]
        t = f["step"][:]
        require(len(q)==len(t)>H and (np.diff(t)==2).all(),"invalid save rate")
        views = [f["observation/"+k+"/rgb"][:] for k in CAMERAS]
        pads = [f["tactile/"+k+"/rgb_marker"][:] for k in TACTILE]
        require(all(len(x)==len(q) for x in views+pads),"unsynchronized streams")
        rows = [sensors(x,[decode(v[i]) for v in views],[decode(v[i]) for v in pads]) for i,x in enumerate(q)]
    return tuple(map(np.stack,zip(*rows)))


def aligned(q):
    """Official training labels q[t+1], with a complete future action chunk per observation."""
    require(q.shape==(len(q),8) and len(q)>H and np.isfinite(q).all(),"misaligned episode")
    return q[:-1].copy(), q[1:].copy()


def check(root):
    meta=protocol(root)
    status={}
    for k,row in meta["files"].items():
        q,v,p=episode(root,row)
        state,label=aligned(q)
        np.testing.assert_array_equal(state[1:],label[:-1])
        require(v.std()>1 and p.std()>1,"blank stream")
        status[k]=dict(frames=len(q),windows=len(q)-H,seed=row["seed"],sha256=row["sha256"])
    print(json.dumps(dict(task=TASK,episodes=len(status),frames=sum(v["frames"] for v in status.values()),
          windows={k:sum(status[s]["windows"] for s in meta[k]) for k in ("train","val")},
          source="official observation pair at t and qpos at t+1",dev_seeds=SEEDS),indent=2))


if __name__ == "__main__":
    import sys
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
    check(sys.argv[1])
