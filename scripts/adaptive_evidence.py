"""Independent evidence inventory, measured scene uniqueness and lossless vault verification.

The authoritative archive for a sealed episode is a tar.zst in its designated
evidence store. Never copy a second set of raw camera streams into the repo.
"""
from __future__ import annotations
import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
import re

import numpy as np

from adaptive_dispatch import Node
from adaptive_plan import TM, UNI, encoded, emit, read, require, sha, tabulate


def catalog(root):
    c=root/"control"
    stamp=read(c/"frozen.json")
    require(all(sha(c/k)==v for k,v in stamp.items()), "invalid frozen inputs")
    with (c/"rollout_plan.csv").open() as f:
        rows=list(csv.DictReader(f))
    require(len(rows)==660 and [int(d["order"]) for d in rows]==list(range(660)), "bad manifest")
    return rows,read(c/"scenes.json")


def check_archive(root, row, name, marker):
    """Reconcile controller key, signed deployment and local files before remote checks."""
    m=read(marker)
    rel=f'{row["task"]}/{row["mode"]}_s{row["train_seed"]}/{row["scene_id"]}'
    require(m["name"]==name and m["logical_path"]==rel and m["archive"]==f"evidence/{rel}.tar.zst"
            and re.fullmatch("[a-zA-Z0-9_/]+",rel), "bad object name")
    record=read(root/"control/receipts"/(name+".json"))
    local=root/"rollout"/rel
    media=root/"media"/rel
    require(m["receipt_sha256"]==sha(local/"completed.json"),"changed terminal receipt")
    done=read(local/"completed.json")
    require(all(record[k]==v for k,v in done.items()),"native and controller disagree")
    checkpoint=read(root/"train"/row["task"]/f'{row["mode"]}_s{row["train_seed"]}'/"completed.json")
    require(checkpoint["config_hash"]==row["train_hash"] and
            checkpoint["sha256"]["model.pt"]==done["checkpoint_sha256"], "policy mismatch")
    require(done["task"]==row["task"] and done["mode"]==row["mode"] and
            done["scene"]==int(row["scene_id"]) and done["seed"]==int(row["train_seed"]),
            "wrong evidence key")
    remote=done["sha256" if row["task"]==TM else "hashes"]
    require(len(remote)+1==m["member_count"] and re.fullmatch("[a-f0-9]{64}",m["archive_sha256"])
            and m["bytes"]>0, "incomplete evidence index")
    for path,h in remote.items():
        f=local/path
        if f.is_file():
            require(sha(f)==h, "mismatched member "+path)
        else:
            require(path=="rgb.zip" or path.startswith("raw/") and path.endswith(".rgb"),
                    "missing local trace "+path)
    v=m["video"]
    require(sha(media/"score.json")==m["score_sha256"] and sha(media/"video.mp4")==v["sha256"]
            and v["codec_name"]=="h264" and int(v["nb_read_frames"])==done["steps"]+1
            and v["avg_frame_rate"]==("20/1" if row["task"]==TM else "60/1"), "video or score changed")
    return dict(order=int(row["order"]),key=name,group=row["queue"],task=row["task"],mode=row["mode"],
                seed=int(row["train_seed"]),scene=int(row["scene_id"]),success=done["success"],
                steps=done["steps"],termination=done["reason"],checkpoint_sha256=done["checkpoint_sha256"],
                native=f"rollout/{rel}",receipt_sha256=m["receipt_sha256"],
                score=f"media/{rel}/score.json",score_sha256=m["score_sha256"],
                video=f"media/{rel}/video.mp4",video_sha256=v["sha256"],frames=v["nb_read_frames"],
                width=v["width"],height=v["height"],fps=v["avg_frame_rate"],
                store=m["storage"],archive=m["archive"],archive_sha256=m["archive_sha256"],
                member_count=m["member_count"],source_bytes=m["source_bytes"],bytes=m["bytes"])


def measured_geometry(root, rows, book):
    """Audit the first assigned native reset against every earlier physical scene."""
    by_scene=defaultdict(list)
    for row in rows:
        if row["task"]==TM:
            by_scene[row["scene"]].append(row)
    prior={}
    measured=[]
    for src in book["scenes"]:
        s=src["scene"]
        group=by_scene[s]
        if not group:
            continue
        poses=np.array([src["poses"][k]["position"][:2] for k in book["object_order"]],float)
        require(poses.shape==(4,2) and book["duplicate_linf_m"]==1e-4, "geometry protocol")
        samples=[]
        for row in group:
            folder=root/row["native"]
            reset=read(folder/"reset.json")["reset"]
            physical=np.vstack([np.array(reset["objects"])[:,:2],reset["destination"][:2]])
            manifest=read(folder/"completed.json")["geometry"]
            require(np.array_equal(np.asarray(manifest["reset_xy_m"]),physical), "incorrect reset")
            require(np.isfinite(physical).all() and np.max(abs(physical-poses)) <= 1e-4 and manifest["matches"],
                    "physical layout differs from plan")
            samples.append(physical)
        initial=samples[0]
        nearest=min(((float(np.max(abs(v-initial))),i) for i,v in prior.items()), default=(None,None))
        matched=[str(i) for i,v in prior.items() if np.max(abs(v-initial))<=1e-4]
        prior[s]=initial
        measured.append(dict(group=src["group"],scene=s,first_key=group[0]["key"],n=len(group),
            permutation=src["permutation"],target_slot=src["target_slot"],earlier_within_point1_mm=" ".join(matched),
            nearest_preceding_scene=nearest[1],nearest_linf_mm=1000*nearest[0] if prior and nearest[0] is not None else None,
            max_plan_error_mm=1000*float(np.max(abs(np.array(samples)-poses))),
            max_within_scene_mm=1000*float(np.max(abs(np.array(samples)-initial))),
            **{f"{obj}_{axis}_m":initial[i,j] for i,obj in enumerate(book["object_order"])
               for j,axis in enumerate("xy")}))
    return measured


def rehash(root, rows):
    """Re-read completed immutable vault records only. At most one reader on a host."""
    vault=root/"control/vault_check"
    vault.mkdir(exist_ok=True)
    by_host=defaultdict(list)
    for row in rows:
        by_host[row["store"]].append(row)
    for host, items in by_host.items():
        node=Node(root,host)
        for row in items:
            dest=vault/(row["key"]+".json")
            proof=dict(archive=row["archive"], sha256=row["archive_sha256"],bytes=row["bytes"])
            if dest.is_file():
                require(read(dest)==proof,"prior rehash differs")
                continue
            file=node.r+"/"+row["archive"]
            actual=node.sh(f"""test -f {file} && test ! -L {file} || exit 80
test $(stat -c %s {file}) -eq {row['bytes']}
nice -n 15 sha256sum {file}""").split()[0]
            require(actual==row["archive_sha256"], "stored object mismatch "+row["key"])
            emit(dest,encoded(proof))
            print("RECHECKED",row["key"],actual[:12],flush=True)


def export(run, out, require_complete=False, verify_remote=False):
    plan,scenes=catalog(run)
    seen=Counter()
    rows=[]
    for row in plan:
        tag={TM:"T",UNI:"U"}[row["task"]]
        key=f"{tag}_{seen[tag]:03d}"
        seen[tag]+=1
        marker=run/"control/media"/(key+".json")
        if marker.exists():
            rows.append(check_archive(run,row,key,marker))
    require(rows and len({r["archive"] for r in rows})==len(rows),"empty or reused archives")
    if verify_remote:
        rehash(run,rows)
    layout=measured_geometry(run,rows,scenes)
    verified=0
    for row in rows:
        p=run/"control/vault_check"/(row["key"]+".json")
        if p.is_file():
            require(read(p)==dict(archive=row["archive"],sha256=row["archive_sha256"],bytes=row["bytes"]),
                    "readback mismatch")
            verified+=1
    report=dict(cases=len(rows),rehash=verified,frames=sum(int(r["frames"]) for r in rows),
                total_source_bytes=sum(r["source_bytes"] for r in rows),
                total_archive_bytes=sum(r["bytes"] for r in rows),
                scenes=len(layout),duplicate_scenes=[r["scene"] for r in layout if r["earlier_within_point1_mm"]],
                t2_slots=dict(Counter(r["target_slot"] for r in layout if r["group"]=="T2")),
                t2_permutations=dict(Counter(r["permutation"] for r in layout if r["group"]=="T2")))
    if require_complete:
        require(len(rows)==verified==660 and len(layout)==20,"unchecked evidence")
    out.mkdir(parents=True,exist_ok=False)
    emit(out/"archive_index.csv",tabulate(rows))
    if layout:
        emit(out/"scene_geometry.csv",tabulate(layout))
    emit(out/"storage.json",encoded(report))
    print(json.dumps(report),flush=True)
    return report


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--verify-remote",action="store_true")
    parser.add_argument("--require-complete",action="store_true")
    a=parser.parse_args()
    export(a.run.resolve(),a.out.resolve(),a.require_complete,a.verify_remote)
