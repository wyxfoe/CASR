"""Render annotated P0 RGB and tactile streams at the simulated clock and cross-check the raw states."""
from __future__ import annotations
import argparse
from contextlib import ExitStack
from functools import lru_cache
from pathlib import Path
import zipfile

import cv2
import numpy as np

from casr_movie import Movie,fit,lines,read,write,sha,verify,save_preview,require,AMBER,TEXT,AQUA,GREEN,RED,GREY
from casr_physical_record import CASES,GROUP
from report_physical import classify,native_events
from tacmind_rollout import MODES

TITLES = dict(vision="FM-DiT Vision",parallel="FM-DiT Parallel",query="CASR Query",hybrid="CASR Hybrid",
              query_other_touch="Query / swapped touch",query_other_layout="Query / swapped video",
              pi05="Pi 0.5",expert="Official expert",act="ACT",diffusion="Diffusion Policy")
VIEWS = ("head","wrist","left","right")


class Recording:
    def __init__(self,file,stack):
        self.file = file
        self.meta = m = read(file.with_suffix(".json"))
        for suffix,key in ((".npz","trace_sha256"),(".zip","frames_sha256")):
            require(sha(file.with_suffix(suffix))==m[key],"modified raw recording")
        with np.load(file.with_suffix(".npz")) as a:
            self.data = dict(a)
        self.zip = stack.enter_context(zipfile.ZipFile(file.with_suffix(".zip")))
        self.m03 = "prefix" in m
        self.ticks = ticks = self.data["frame_ticks"]
        self.dt = m["dt"]
        require(self.dt==1/120 and ticks[0]==0 and ticks[-1]==m["n"] and
                np.array_equal(np.diff(ticks)[:-1],np.full(len(ticks)-2,2)) and
                ticks[-1]-ticks[-2] in (1,2) and len(ticks)==m["frames"] and
                len(self.zip.namelist())==len(ticks)*4,"unexpected camera cadence")
        self.title = TITLES[m["arm"]]
        self.start = m.get("prefix",0)
        self.sign = 1 if m["goal"][1]>self.data["xyz"][self.start,1] else -1
        self.target = m["target_plate"].split("_")[0].upper()+("  +Y" if self.sign>0 else "  -Y")
        self.hue = AMBER if self.target.startswith("YELLOW") else AQUA
        if self.m03:
            self.title += "   |   L"+str(m["layout"])
            source = Path(m["source"])
            require(m["reference_sha256"]==sha(source/"trace.npz"),"different source setpoints")
            with np.load(source/"trace.npz") as z:
                drift = np.linalg.norm(self.data["xyz"][self.start:]-z["objects"],axis=1)
                np.testing.assert_allclose(1000*drift.max(),m["replay_max_position_error_mm"],atol=1e-6)
                require(drift.max()<=.0001,"re-recording did not reproduce physical motion")
                np.testing.assert_allclose(z["goal"],m["goal"],atol=1e-6,rtol=0)
        else:
            self.stages = native_events(self.data,m)

    @lru_cache(maxsize=28)
    def get(self,view,t):
        key = f"{view}/{t:05}.jpg"
        img = cv2.imdecode(np.frombuffer(self.zip.read(key),dtype=np.uint8),cv2.IMREAD_COLOR)
        require(img is not None and img.max()>10 and img.std()>1,f"missing or blank sensor {key}")
        return cv2.cvtColor(img,cv2.COLOR_BGR2RGB)

    def details(self,t):
        if self.m03:
            if t<self.start:
                return ("Expert prefix   |   handoff at 4.25 s",GREY)
            y = self.data["xyz"][:,1]
            displacement = self.sign*(y[t]-y[self.start])*1000
            key = classify(displacement)
            what,col = {0:("Within 10 mm",TEXT),1:("Toward goal",GREEN),-1:("Away from goal",RED)}[key]
            return f"{what}    {displacement:+.1f} mm    |    z {self.data['xyz'][t,2]*1000:.1f} mm",col
        if t>=self.ticks[-1]:
            return ("Success   |   official monitor",GREEN) if self.meta["success"] else ("Timeout",RED)
        z = self.data["xyz"][t,2]*1000
        pads = int((self.data["contact_vertices"][t]>0).sum())
        return f"Block height {z:.1f} mm    |    Pads in contact {pads}/2",TEXT

    def cell(self,i):
        j = min(i,len(self.ticks)-1)
        t = self.ticks[j]
        prefix = self.title
        if i>j:
            prefix += "   /   ended"
        label = lines(480,58,[(prefix+"    /    "+self.target,self.hue),self.details(t)],16)
        return np.vstack([label,fit(self.get("head",t),480,270)])

    def overview(self,t):
        label = self.title+f"    /    {t/120:.3f} s    /    tick {t}"
        trial = ("M03    /    "+self.meta["group"]+"    /    recorded replay") if self.m03 else (
                  self.meta.get("task","Weight").replace("_"," ")+f"    /    seed {self.meta['seed']}")
        head = lines(960,62,[(trial+"    /    "+label,AQUA),
                     (self.meta["label"].upper()+"    /    target "+self.target+"     /     "+self.details(t)[0],
                      self.details(t)[1])],18)
        top = np.hstack([fit(self.get(k,t),480,270) for k in VIEWS[:2]])
        txt = np.hstack([lines(480,32,[(k,AQUA)],15) for k in ("Agent view","Wrist view")])
        middle = lines(320,240,[("GSmini   /   gel vertices",AQUA),"Left   /   right",
                  "   /   ".join(map(str,self.data["contact_vertices"][t])),
                  ("Mean finger position",AQUA),f'{self.data["state"][t,7]*1000:.2f} mm',
                  ("Observer data only",GREY)],17)
        bottom = np.hstack([fit(self.get("left",t),320,240),middle,fit(self.get("right",t),320,240)])
        foot = np.hstack([lines(320,32,[(k,GREY)],16) for k in ("Left tactile","Physical state","Right tactile")])
        return np.vstack([head,txt,top,foot,bottom])


def delivery(movie,artifact,top):
    return verify(artifact,movie.n,movie.fps,top)


def render_one(r,out):
    path = out/(r.file.name+".mp4")
    proof = path.with_suffix(".json")
    if proof.is_file():
        known = read(proof)
        require(known["metadata"]==sha(r.file.with_suffix(".json")) and
                sha(path)==known["video"]["sha256"],"changed video source")
        return
    with Movie(path,60) as movie:
        preview = []
        contact = np.flatnonzero((r.data["contact_vertices"]>0).all(1))
        sample = int(contact[0]) if len(contact) else r.ticks[len(r.ticks)//2]
        for t in r.ticks:
            frame = r.overview(t)
            movie.frame(frame)
            if t in (0,r.ticks[np.argmin(abs(r.ticks-sample))],r.ticks[len(r.ticks)//2],r.ticks[-1]):
                preview.append(fit(frame,768,508))
    save_preview(path.with_suffix(".jpg"),preview)
    record = dict(source=str(r.file),metadata=sha(r.file.with_suffix(".json")),video=delivery(movie,path,62))
    if r.m03:
        record.update(max_position_error_mm=r.meta["replay_max_position_error_mm"])
    else:
        record["events"] = r.stages
    write(proof,record)
    print("ENCODED",path,record["video"]["nb_frames"],flush=True)


def compare(cases,out,tag,slow=False):
    path = out/("handoff_quarter.mp4" if slow else "comparison.mp4")
    if len(cases)==8:
        path=out/"comparison_eight.mp4"
    stamp = path.with_suffix(".json")
    hashes = [sha(r.file.with_suffix(".json")) for r in cases]
    if stamp.exists():
        require(read(stamp)["source"]==hashes and sha(path)==read(stamp)["video"]["sha256"],"changed group")
        return
    m03 = cases[0].m03
    require(len(cases) in (6,8),"incomplete comparison")
    width=len(cases)//2
    if not m03:
        key = ("state","xyz","quat","ee","other_xyz")
        for r in cases:
            require(r.meta["seed"]==cases[0].meta["seed"],"different scenes")
            for k in key:
                np.testing.assert_allclose(cases[0].data[k][0],r.data[k][0],rtol=0,atol=1e-6)
    start = cases[0].start//2 if slow else 0
    last = max(len(r.ticks) for r in cases)
    selected = sorted(set((start,(start+last)//2,last-1,255)))
    if m03:
        title = "M03    /    g100    /    Heavy block    /    setpoint replay"
        note = "Signed displacement from takeover toward the physical goal.   All six replays match the archived positions to 0.1 mm."
    else:
        title = "OpenViTac    /    "+tag.capitalize()+f" classification    /    seed {cases[0].meta['seed']}"
        note = "Real-time simulation clock.   An ended episode holds its final state.   Each policy starts from reset."
    previews = []
    with Movie(path,15 if slow else 60,threads=4) as movie:
        for j in range(start,last):
            header = title+f"    /    {j/60:05.2f} s    /    "+("0.25x" if slow else "1x")
            panel = lines(480*width,62,[(header,AQUA),(note,GREY)],18)
            cols = [r.cell(j) for r in cases]
            grid = np.vstack([panel,np.hstack(cols[:width]),np.hstack(cols[width:])])
            movie.frame(grid)
            if j in selected:
                previews.append(fit(grid,1000,500))
    save_preview(path.with_suffix(".jpg"),previews)
    write(stamp,dict(source=hashes,video=delivery(movie,path,62)))
    print("SYNC",path,movie.n,flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("case",choices=("m03","weight","hardness"))
    p.add_argument("--ov",type=Path,default=Path("runs/openvitac_20261215"))
    p.add_argument("--main",type=Path,default=Path("runs/casr_main_experiments"))
    p.add_argument("--fm",default="stage01")
    p.add_argument("--pi",default="ovpi01")
    p.add_argument("--rgb")
    p.add_argument("--run",default="control01")
    p.add_argument("--available",action="store_true")
    p.add_argument("--seed",type=int,default=7800)
    a = p.parse_args()
    group = "m03_crossed" if a.case=="m03" else "openvitac_"+a.case
    out = a.main/"videos"/group
    if a.case=="m03":
        raw = a.main/group/"playback"
        sources = [raw/f"l{l}_m0_{arm}" for l,arm in CASES]
        sources = [sources[j] for j in [0,1,2,4,5,3]]
    else:
        out = out/f"seed_{a.seed}"
        raw = a.ov/"native01"/a.run/(a.case+"_classification")
        sources = [a.main/group/"expert/expert"] if a.seed==7800 else []
        sources += [raw/(a.pi if arm=="pi05" else a.fm)/"physical"/f"{a.seed}_{arm}" for arm in (*MODES,"pi05")]
        if a.rgb:
            sources += [raw/a.rgb/"physical"/f"{a.seed}_{arm}" for arm in ("act","diffusion")]
        if a.available:
            sources = [s for s in sources if s.with_suffix(".json").is_file()]
    out.mkdir(exist_ok=True,parents=True)
    with ExitStack() as stack:
        recordings = [Recording(file,stack) for file in sources]
        for recording in recordings:
            render_one(recording,out)
        if len(recordings)==(8 if a.rgb else 6):
            compare(recordings,out,a.case)
            if a.case=="m03":
                compare(recordings,out,a.case,True)


if __name__=="__main__":
    main()
