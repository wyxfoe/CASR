"""Array-only local or SSH-forwarded Unix transport. No hidden model state.

Each session has an explicit raw-frame transfer dictionary for the previous
packet only. Every decoded RGB window is checked against its sender's hash.
No previous actions, visual features, attention keys or values are transferred.
NH never transfers past frames and V never transfers tactile observations.
"""
from __future__ import annotations

import hashlib
import io
import json
import socket
import struct
import time

import numpy as np
from scripts.casr_st.spec import PARENT, config, current_only, parent


def fingerprint(a):
    return hashlib.sha256(np.ascontiguousarray(a)).hexdigest()


def write(sock, meta, **arrays):
    raw=io.BytesIO()
    if arrays:
        np.savez(raw,**arrays)
    msg=json.dumps(meta,allow_nan=False,separators=(",",":")).encode()
    body=raw.getbuffer()
    sock.sendall(struct.pack("!II",len(msg),len(body))+msg)
    if body:
        sock.sendall(body)


def receive(sock,n):
    b=bytearray(n)
    v=memoryview(b)
    while v:
        m=sock.recv_into(v)
        if not m:
            raise EOFError("peer closed")
        v=v[m:]
    return b


def read(sock):
    a,n=struct.unpack("!II",receive(sock,8))
    if not 0<a<65536 or n>10*1024**2:
        raise ValueError("unexpected packet size")
    meta=json.loads(receive(sock,a))
    if "error" in meta:
        raise RuntimeError(meta["error"])
    if not n:
        return meta,{}
    with np.load(io.BytesIO(receive(sock,n)),allow_pickle=False) as arrays:
        return meta,dict(arrays)


def encode_packet(packed, mode, previous):
    rgb=packed["rgb"][-1:] if current_only(mode) else packed["rgb"]
    frames=[fingerprint(x) for x in rgb]
    fresh={h:v for h,v in zip(frames,rgb) if h not in previous}
    data=dict(rgb=np.stack(list(fresh.values())) if fresh else rgb[:0],
              state=packed["state"],length=np.asarray(packed["length"]))
    if parent(mode)!="V":
        data["touch"]=packed["touch"]
    meta=dict(frames=frames,new=list(fresh),check={k:fingerprint(v) for k,v in data.items()})
    if mode in PARENT:
        meta["input_spec"] = config(mode)
    return meta,data,set(frames)


def decode_packet(meta,data,mode,previous):
    if mode in PARENT and meta.get("input_spec") != config(mode):
        raise ValueError("input specification mismatch")
    if set(data)!=(set(["rgb","state","length"]) if parent(mode)=="V" else set(["rgb","state","length","touch"])):
        raise ValueError("unexpected request schema")
    if meta["check"]!={k:fingerprint(v) for k,v in data.items()}:
        raise ValueError("request integrity error")
    fresh=data.pop("rgb")
    if fresh.shape!=(len(meta["new"]),2,256,256,3) or fresh.dtype!=np.uint8:
        raise ValueError("invalid raw frame shape")
    by=dict(previous)
    for h,frame in zip(meta["new"],fresh):
        if h!=fingerprint(frame):
            raise ValueError("invalid camera pair")
        by[h]=frame.copy()
    keys=meta["frames"]
    if len(keys)!=(1 if current_only(mode) else 17):
        raise ValueError("invalid number of input images")
    rgb=np.stack([by[h] for h in keys])
    data["rgb"]=np.repeat(rgb,17,axis=0) if current_only(mode) else rgb
    return data,{k:by[k] for k in keys}


class Client:
    def __init__(self,path):
        self.sock=socket.socket(socket.AF_UNIX,socket.SOCK_STREAM)
        self.sock.settimeout(480)
        self.sock.connect(str(path))
        self.prior=set()
        self.mode=None

    def reset(self,task,mode,seed,scene):
        write(self.sock,dict(op="select",task=task,mode=mode,seed=seed,scene=scene))
        reply,_=read(self.sock)
        self.prior=set()
        self.mode=mode
        return reply

    def plan(self,t,packed):
        start=time.perf_counter()
        meta,arrays,new=encode_packet(packed,self.mode,self.prior)
        write(self.sock,dict(op="plan",t=int(t),**meta),**arrays)
        sent=time.perf_counter()
        response,result=read(self.sock)
        if response["t"]!=t or response["checksum"]!={k:fingerprint(v) for k,v in result.items()}:
            raise ValueError("response identity mismatch")
        self.prior=new
        return dict(**result,latency_ms=response["latency_ms"],send_ms=1000*(sent-start))

    def close(self):
        self.sock.close()

    def __enter__(self):
        return self

    def __exit__(self,*args):
        self.close()
