"""Numerical observation/packet contract shared between Kit and the separate policy process."""
from __future__ import annotations

from collections import deque
import hashlib
import json
from pathlib import Path
import re

import numpy as np

from openvitac_transfer import pack_history, receive, send


INSERTION = ("precision/04","dynamic/00")
RECOG = ("recog/03","recog/07")
TASKS = INSERTION + RECOG
MODES = ("vision","parallel","query","hybrid")
SEEDS = tuple(range(9000,9005))
CAMERAS = ("agentview","wristview")
PADS = ("gsmini_left","gsmini_right")
PREFIX = 4


def internal_run(task):
    require(task in TASKS, "unknown development task")
    return "caps01" if task in RECOG else "pilot01"


def valid_request(root, task, seed, step):
    """No common insertion horizon. The simulator checks the same field against evaluation_schedule."""
    if task not in TASKS or seed not in SEEDS or step < 0 or step % PREFIX:
        return False
    spec = read(root/"hdf5"/task/"verified.json")
    return spec["task"] == task and step < spec["max_steps"]


def require(value, message):
    if not value:
        raise ValueError(message)


def checksum(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda:stream.read(2**20),b""):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def selected(folder,task):
    v = read(folder/"verified.json")
    col = read(folder/"collection.json")
    require(v["task"]==task and checksum(folder/"collection.json")==v["catalog_sha256"],
            "invalid task manifest")
    rows = {f'{task}/{r["seed"]}':r for r in col["episodes"]}
    split = v["split"]
    require(len(rows)==len(col["episodes"])==100 and set(rows)==set(sum(split.values(),[]))
            and [len(split[k]) for k in ("train","val","test")]==[80,10,10]
            and not set(SEEDS).intersection(r["seed"] for r in rows.values()),"episode overlap")
    names = split["train"]+split["val"][:1]
    result = [rows[n] for n in names]
    require(all(re.fullmatch(r"episodes/[a-z0-9_]+\.hdf5",r["file"]) for r in result)
            and len({r["file"] for r in result})==len(result),"bad path")
    return result


def preprocess(observation):
    import cv2
    def image(k):
        x = observation["observation.images."+k].detach().cpu().numpy()
        require(x.dtype==np.uint8 and x.ndim==3 and x.shape[-1]==3,"expected HWC RGB uint8")
        return x
    state = observation["observation.state"].detach().cpu().numpy().astype("f",copy=True)
    require(state.shape==(9,) and np.isfinite(state).all(),"bad proprioception")
    rgb = np.stack([cv2.resize(image(k),(256,256),interpolation=cv2.INTER_AREA) for k in CAMERAS])
    touch = np.stack([cv2.resize(cv2.cvtColor(image(k),cv2.COLOR_RGB2GRAY),
                                 (16,28),interpolation=cv2.INTER_AREA) for k in PADS])
    return state,rgb,touch


class Runner:
    """Receive raw RGB, retain *every* observation, replan at 0, 4, ..."""
    views = ()
    # Upstream uses this attribute for unnormalized raw HWC observations of any sensor.
    tactile_views = CAMERAS+PADS
    needs_observation = True

    def __init__(self, sock, task, mode, seeds):
        self.sock = sock
        self.indices = TASKS.index(task),MODES.index(mode)
        self.seeds = iter(seeds)
        self.latencies = []

    def reset(self):
        self.seed = next(self.seeds)
        self.step = 0
        self.history = deque(maxlen=32)
        self.pending = deque()

    def select_action(self,observation):
        import time
        import torch
        row = preprocess(observation)
        self.history.extend([row]*(32 if self.step==0 else 1))
        if not self.pending:
            start = time.perf_counter()
            send(self.sock,**pack_history(self.history),key=np.asarray((*self.indices,self.seed,self.step)))
            target = receive(self.sock)["target"]
            require(target.shape==(16,8) and np.isfinite(target).all(),"bad policy reply")
            self.latencies.append((time.perf_counter()-start)*1000)
            self.pending.extend(target[:PREFIX])
        self.step += 1
        return torch.from_numpy(self.pending.popleft().copy()[None])


class CurrentFrameRunner(Runner):
    """Feed native, unscaled byte images to the external baseline on each replan."""
    def __init__(self,sock,task,mode,seeds):
        require(mode=="act_tactile","unknown current-frame policy")
        self.sock,self.task,self.seeds = sock,TASKS.index(task),iter(seeds)
        self.latencies = []

    def select_action(self,observation):
        import time
        import torch
        if not self.pending:
            start = time.perf_counter()
            images = {k:observation["observation.images."+k].detach().cpu().numpy()
                      for k in CAMERAS+PADS}
            state = observation["observation.state"].detach().cpu().numpy().astype("f")
            send(self.sock,key=np.array([self.task,self.seed,self.step]),state=state,**images)
            target = receive(self.sock)["target"]
            require(target.shape==(16,8) and np.isfinite(target).all(),"invalid external command")
            self.pending.extend(target[:PREFIX])
            self.latencies.append((time.perf_counter()-start)*1000)
        self.step += 1
        return torch.from_numpy(self.pending.popleft().copy()[None])


if __name__=="__main__":
    import sys
    for item in selected(Path(sys.argv[1]),sys.argv[2]):
        print(item["file"])
