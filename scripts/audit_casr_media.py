"""Verify the signed-off frame metadata against locally archived, separately playable movies."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from fractions import Fraction
import json
import os
from pathlib import Path
import subprocess
from zipfile import ZipFile

from casr_movie import read, require, sha, write, verify

VIS=Path("runs/isaac_visual_diagnosis")
MAIN=Path("runs/casr_main_experiments")


def proof(path):
    if path.name.startswith(("comparison","expert_vs_query")) and VIS in path.parents:
        summary=path.with_name(path.name.replace("expert_vs_query","comparison")).with_suffix(".json")
        return read(summary)[path.name]
    if path.with_suffix(".json").exists():
        return read(path.with_suffix(".json"))["video"]
    return read(path.parent/"metrics.json")["video_qc"][path.stem]


def inspect(path,decode=False):
    rec=proof(path)
    current=json.loads(subprocess.check_output(["ffprobe","-v","error","-select_streams","v:0",
             "-show_entries","stream=width,height,codec_name,pix_fmt,duration,nb_frames,avg_frame_rate",
             "-of","json",str(path)]))["streams"][0]
    require(all(rec[k]==v for k,v in current.items()) and current["codec_name"]=="h264"
            and current["pix_fmt"]=="yuv420p" and not rec["black"] and rec["peak_mean_delta"]>0 and
            int(rec["nb_frames"])==rec["decoded"] and sha(path)==rec["sha256"],f"media audit failed {path}")
    if decode:
        new=verify(path,rec["decoded"],float(Fraction(rec["avg_frame_rate"])),rec["quality_crop_top"])
        require(new["sha256"]==rec["sha256"] and new["decoded"]==rec["decoded"],"decode mismatch")
    details={}
    if path.name=="tactile.mp4" and VIS in path.parents:
        folder=Path(read(path.parent/"metrics.json")["source"])
        with ZipFile(folder/"rgb.zip") as z:
            keys=z.namelist()
            for role in ("gsmini_left","gsmini_right"):
                frames=[k for k in keys if k.startswith(role+"/")]
                require(len(frames)>=rec["decoded"],"missing tactile images")
                details[role+"_unique_crc"]=len({z.getinfo(k).CRC for k in frames})
    return dict(path=str(path),**current,decoded=rec["decoded"],sha256=rec["sha256"],
                black_count=len(rec["black"]),longest_near_still_s=rec["longest_near_still_s"],
                **details)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--decode",action="store_true")
    a=p.parse_args()
    a.out.mkdir(exist_ok=True,parents=True)
    allpaths=sorted(f for d in (VIS,MAIN/"videos") for f in d.rglob("*.mp4") if not f.name.endswith(".part.mp4"))
    rows=[inspect(f,a.decode) for f in allpaths]
    require(rows,"no media")
    with (a.out/"media_checks.csv").open("x",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in rows for k in row)),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    flags=[r for r in rows if r["longest_near_still_s"]>=1]
    write(a.out/"media_checks.json",dict(count=len(rows),decoded_frames=sum(r["decoded"] for r in rows),
          new_decode=a.decode,near_still_one_second=flags,records=rows))
    with (a.out/"video_index.md").open("x") as f:
        print("# 本地视频目录\n",file=f)
        print(f"共 {len(rows)} 条 H.264。逐文件对照 SHA-256、ffprobe 和完整解码回执。"
              "局部慢放与专家示范回放的首帧按原始记录计算。优先查看 comparison_eight、comparison 和 expert_vs_query。"
              "终止后保留末帧。近静止时间超过一秒的文件见 media_checks.csv，须结合相机与传感器原始记录判断。\n",file=f)
        print("每个相对链接从本文件出发。TacMind 插入的旧回合仅有稀疏命令，"
              "专家和非 π0.5 插入视频均为单独诊断复现。M03 是历史 0.8 秒接管，单独保留。\n",file=f)
        current=None
        for row in rows:
            path=Path(row["path"])
            title=path.parent
            if title!=current:
                print(f"\n## `{title}`\n",file=f)
                current=title
            link=os.path.relpath(path,a.out)
            print(f"- [{path.name}]({link}) · {row['width']}×{row['height']} · "
                  f"{row['decoded']} 帧 · {float(row['duration']):.2f} s",file=f)
    print("LOCAL",len(rows),"H.264",sum(r["decoded"] for r in rows),"frames")
    print("NEAR STILL >= 1s",Counter(Path(r["path"]).name for r in flags))


if __name__=="__main__":
    main()
