"""Independently decode each archived movie on the CPU with FFmpeg.

Only post-collection records are eligible. Incomplete snapshots can be
checked incrementally but the consolidated output requires all 120.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
from pathlib import Path
import subprocess

from scripts.casr_direct_temporal.evidence import load, read, require, sha, write


def inspect(run, path, out):
    row = load(path)
    name = row["key"]
    mode, seed, scene = row["mode"], row["seed"], row["scene"]
    require(mode in ("D_CUR","D_SHORT") and seed in range(3) and
            name == f"{mode}_s{seed}_{scene}" == path.stem, "key")
    path = run / "media/recog07" / f"{mode}_s{seed}" / str(scene) / "video.mp4"
    count = row["steps"] + 1
    require(sha(path) == row["movie_sha256"], "changed local MP4")
    previous = out / (name+".json")
    framefile = out / (name+".sha256")
    if previous.exists():
        proof = load(previous)
        require(proof["video_sha256"] == row["movie_sha256"] and proof["frames"] == count
                and proof["framefile_sha256"]==sha(framefile), "audit changed")
        return proof
    meta = json.loads(subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v", "-show_entries",
        "stream=codec_name,nb_frames,width,height,avg_frame_rate,duration", "-of", "json", str(path)]))
    stream, = meta["streams"]
    require(stream["codec_name"] == "h264" and stream["avg_frame_rate"] == "20/1"
            and int(stream["nb_frames"]) == count and abs(float(stream["duration"])-count/20) < 1e-5,
            "movie header")
    data = subprocess.check_output([
        "ffmpeg", "-nostdin", "-v", "error", "-xerror", "-hwaccel", "none", "-threads", "1",
        "-i", str(path), "-map", "0:v:0", "-threads", "1", "-an", "-vsync", "0", "-f", "framehash", "-"])
    lines = data.decode("ascii").splitlines()
    require("#tb 0: 1/20" in lines and "#hash: SHA256" in lines, "unexpected decoded clock")
    hashes = []
    for idx, values in enumerate(csv.reader((line for line in lines if not line.startswith("#")),
                                            skipinitialspace=True)):
        channel, dts, pts, duration, size, h = values
        require([int(channel),int(dts),int(pts),int(duration)] == [0,idx,idx,1]
                and int(size)>0 and len(bytes.fromhex(h))==32, "frame gap or corruption")
        hashes.append(h)
    require(len(hashes)==count and len(set(hashes))>1, "invalid decoded record")
    digest = hashlib.sha256(data).hexdigest()
    if not framefile.exists():
        with framefile.open("xb") as f:
            f.write(data)
    require(digest==sha(framefile), "changed decoded frames")
    result = dict(mode=mode, seed=seed, scene=scene, frames=count, width=stream["width"], height=stream["height"],
                  codec=stream["codec_name"], duration_s=stream["duration"], fps=20, pts="0..N-1",
                  consecutive_repeats=sum(a==b for a,b in zip(hashes,hashes[1:])), unique_frames=len(set(hashes)),
                  framefile_sha256=digest, video_sha256=row["movie_sha256"])
    with previous.open("x") as f:
        json.dump(result, f, indent=2)
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("run", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("--final", action="store_true")
    args = cli.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    receipts = sorted((args.run/"control/collected").glob("*.json"))
    plan = {f"{r['mode']}_s{r['train_seed']}_{r['scene_id']}" for r in read(args.run/"control/rollout_plan.csv")}
    seen = {p.stem for p in receipts}
    require(len(plan)==120 and seen<=plan and (not args.final or seen==plan), "incomplete or unplanned key")
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda p: inspect(args.run,p,args.out), receipts))
    if args.final:
        write(args.out/"ffmpeg_checks.csv", results)
    print("MP4s",len(results),"decoded frames",sum(r["frames"] for r in results),
          "consecutive exact frame repeats",sum(r["consecutive_repeats"] for r in results))
