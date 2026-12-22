"""Encode recorded RGB at the simulation clock and decode every frame for delivery QC."""
from __future__ import annotations
from contextlib import contextmanager
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import subprocess
import cv2
import numpy as np
from PIL import Image,ImageDraw,ImageFont

cv2.setNumThreads(1)
BG = (15,24,37)
TEXT = (239,243,247)
AQUA = (104,218,211)
AMBER = (255,192,96)
GREEN = (131,222,167)
RED = (255,133,121)
GREY = (179,197,214)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text())


def write(path,data):
    with Path(path).open("x") as f:
        json.dump(data,f,indent=2,allow_nan=False,ensure_ascii=False,default=lambda x:x.tolist())
        f.write("\n")


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda:f.read(1<<20),b""):
            h.update(chunk)
    return h.hexdigest()


@lru_cache(maxsize=64)
def font(size,bold):
    suffix = "-Bold" if bold else ""
    return ImageFont.truetype(f"/usr/share/fonts/truetype/dejavu/DejaVuSans{suffix}.ttf",size)


def lines(width, height, rows, size=17, background=BG, inset=12):
    panel = Image.new("RGB",(width,height),background)
    d = ImageDraw.Draw(panel)
    for i,row in enumerate(rows):
        txt,color = row if isinstance(row,tuple) else (row,TEXT)
        s = size
        while s>8 and d.textlength(txt,font=font(s,i==0))>width-2*inset:
            s -= 1
        y = round((i+.5)*height/len(rows))
        d.text((inset,y),txt,anchor="lm",fill=color,font=font(s,i==0))
    return np.asarray(panel)


def fit(rgb,w,h):
    a,b = rgb.shape[:2]
    if (b,a)==(w,h):
        return rgb
    scale = min(w/b,h/a)
    x,y = round(b*scale),round(a*scale)
    v = cv2.resize(rgb,(x,y),interpolation=cv2.INTER_AREA if scale<1 else cv2.INTER_LINEAR)
    if (x,y)==(w,h):
        return v
    out = np.full((h,w,3),BG,dtype=np.uint8)
    out[(h-y)//2:(h-y)//2+y,(w-x)//2:(w-x)//2+x] = v
    return out


def tile(rgb,w,h,title,color=AQUA):
    return np.vstack([lines(w,32,[(title,color)],16),fit(rgb,w,h-32)])


class Movie:
    def __init__(self,path,fps=20,crf=16,threads=2):
        self.path = Path(path)
        self.fps,self.crf,self.threads = fps,crf,threads
        self.n,self.proc = 0,None
        self.pending = self.path.with_suffix(".part.mp4")
        require(not self.path.exists() and not self.pending.exists(),f"reserved {self.path}")

    def frame(self,x):
        h,w,c = x.shape
        require(x.dtype==np.uint8 and c==3 and w%2==0 and h%2==0,"RGB24, even resolution required")
        if not self.proc:
            self.size = w,h
            self.proc = subprocess.Popen(["ffmpeg","-hide_banner","-loglevel","error","-nostdin","-n",
                "-f","rawvideo","-pixel_format","rgb24","-s",f"{w}x{h}","-r",str(self.fps),
                "-i","-","-an","-c:v","libx264","-pix_fmt","yuv420p","-preset","veryfast",
                "-crf",str(self.crf),"-threads",str(self.threads),"-filter_threads","1",
                "-movflags","+faststart",str(self.pending)],stdin=subprocess.PIPE)
        require(self.size==(w,h),"resolution changed")
        self.proc.stdin.write(np.ascontiguousarray(x).data)
        self.n += 1

    def __enter__(self):
        return self

    def __exit__(self,exc_type,*rest):
        if self.proc:
            self.proc.stdin.close()
            rc = self.proc.wait()
            if exc_type is None:
                require(rc==0 and self.n>0,"encoder failure")
                self.pending.rename(self.path)


def verify(path,expected=None,fps=None,skip_top=0):
    path = Path(path)
    info = json.loads(subprocess.check_output(["ffprobe","-v","error","-select_streams","v:0",
        "-show_entries","stream=width,height,codec_name,pix_fmt,duration,nb_frames,avg_frame_rate",
        "-of","json",str(path)]))["streams"][0]
    from fractions import Fraction
    rate = float(Fraction(info["avg_frame_rate"]))
    total = int(info["nb_frames"])
    require(info["codec_name"]=="h264" and info["pix_fmt"]=="yuv420p" and total>0 and
            (expected is None or expected==total) and (fps is None or abs(fps-rate)<.001) and
            abs(total/rate-float(info["duration"]))<.002,f"wrong timing {path} {info}")
    w,h = info["width"],info["height"]
    cmd = ["ffmpeg","-v","error","-xerror","-threads","2","-i",str(path),"-an","-filter_threads","1",
           "-vf",f"crop={w}:{h-skip_top}:0:{skip_top},scale=128:80:flags=area,format=gray","-f","rawvideo","-"]
    proc = subprocess.Popen(cmd,stdout=subprocess.PIPE)
    last = None
    still = longest = frames = 0
    max_delta = 0.
    black = []
    low = []
    while True:
        buf = proc.stdout.read(128*80)
        if not buf:
            break
        require(len(buf)==128*80,"partial frame")
        a = np.frombuffer(buf,dtype=np.uint8)
        if a.max()<10 or a.mean()<3:
            black.append(frames)
        if a.std()<1:
            low.append(frames)
        if last is not None:
            delta = float(cv2.absdiff(a,last).mean())
            max_delta = max(delta,max_delta)
            still = still+1 if delta<.015 else 0
            longest = max(longest,still)
        frames += 1
        last = a
    require(proc.wait()==0 and frames==total,f"decode failed {path} {frames}/{total}")
    require(not black and max_delta>0,f"black or static {path}, frames {black[:6]}")
    return dict(**info,decoded=frames,sha256=sha(path),black=black,flat_count=len(low),
                longest_near_still_s=longest/rate,peak_mean_delta=max_delta,quality_crop_top=skip_top)


def save_preview(path,frames):
    require(bool(frames),"empty preview")
    Image.fromarray(np.vstack(frames)).save(path,quality=95)
