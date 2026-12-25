"""Outcome-blind, per-stratum review of archived sensor images.

No candidate, team annotation or policy metadata is shown in the sheets. Run
'prepare' before reviewing. Score sheets in anonymized order before 'compare'.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import cv2
import h5py
import numpy as np
from PIL import Image, ImageDraw
from timeline_window_protocol import read, require, rows, save_json, sha, table, verify

VIEWS = {"recog": ("agentview", "wristview"), "fr3": ("cam_front", "cam_high")}
OFFSETS = [-31, -13, 0]
cv2.setNumThreads(1)


def sealed(folder, stage):
    doc = read(folder/("READY_"+stage+".json" if stage else "READY.json"))
    require(doc["protocol_sha256"] == sha(folder.parent/"protocol.json"), "wrong run")
    sig = doc.get("artifacts", doc.get("files", {}))
    require(sig, "no inventory")
    for f, checksum in sig.items():
        require((folder/f).resolve().is_relative_to(folder.resolve()), f)
        verify(folder/f, checksum)
    return doc


def index(run, domain, secondary=False):
    root = run/domain
    sealed(root, "events")
    if domain == "recog":
        sealed(root, "blind")
        link = {r["blind_id"]:r for r in rows(root/"event_map.csv") if r["blind_id"]}
        for r in rows(root/"blind/sampling.csv"):
            event = link[r["blind_id"]]
            if (secondary or r["primary"] == "1") and r["eligible_time"] == "1":
                require(event["t"] == r["t"] and event["split"] == r["split"], "wrong match")
                yield dict(r, event_id=event["event_id"], family="caps", episode=event["episode"])
    else:
        key = {r["event_id"]:r for r in rows(root/"blind/index.csv")}
        for e in rows(root/"event_candidates.csv"):
            if (secondary or e["primary"] == "1") and e["qualified"] == "1":
                r = key[e["event_id"]]
                require(r["t"] == e["t"] and r["episode"] == e["episode"], "different decision")
                yield dict(r, family=e["cue"].split("_")[0])


def allow(run, domain, rec):
    split, ep = rec["split"], rec["episode"]
    p = read(run/"protocol.json")
    require(split in ("train", "val", "dev"), "unregistered split")
    if domain == "recog":
        if split != "dev":
            require(ep in p["allowed_recog"][split], "not an allowed expert")
        else:
            require(ep in {r["episode"] for r in rows(run/"recog/event_map.csv")
                           if r["split"] == "dev" and r["blind_id"]}, "missing dev packet")
    else:
        require(split in ("train", "val"), "no FR3 development trajectories")
        s = read(run/"fr3/sensors"/(ep+".json"))["segment"]
        require(s["task"] == "dispense" and s["split"] == split and
                all(str(s[k]) == rec[k] for k in ["start", "stop", "episode", "hdf5_path"]),
                "segment map changed")


def frames(run, domain, rec, positions, tactile=False):
    allow(run, domain, rec)
    t = int(rec["t"])
    rel = [max(0, t+j) if domain == "recog" else t+j for j in positions]
    require(int(rec["start"]) <= min(rel) <= max(rel) <= t < int(rec["stop"]), "review crossed bounds")
    names = VIEWS[domain]
    data = {}
    if domain == "recog":
        root = run/"recog"
        cache = root/rec["cache"]
        require(cache.resolve().is_relative_to((root/"blind").resolve()), "cache escaped")
        verify(cache, {r["file"]:r["sha256"] for r in rows(root/"blind_manifest.csv")}[rec["cache"]])
        if tactile:
            names += ("gsmini_left", "gsmini_right")
        ix = np.array(rel)-int(rec["start"])
        with np.load(cache, allow_pickle=False) as f:
            require(list(f["frame"][ix]) == rel, "blind timing")
            for view in names:
                data[view] = [Image.fromarray(img) for img in f[view][ix]]
    else:
        if tactile:
            names += ("tactile_left", "tactile_right")
        with h5py.File(rec["hdf5_path"], "r") as f:
            for view in names:
                d = f["observations/images/"+view]
                data[view] = []
                for frame in rel:
                    with Image.open(BytesIO(bytes(d[frame]))) as im:
                        data[view].append(im.convert("RGB"))
    return data


def actual(img, task):
    if task == "fr3":
        return img.resize((256, 256), Image.Resampling.BILINEAR)
    return Image.fromarray(cv2.resize(np.asarray(img), (256, 256), interpolation=cv2.INTER_AREA))


def sheet(folder, alias, task, rec, images, offsets):
    # Native originals are preserved as lossless decodes for separate high-magnification review.
    views = VIEWS[task]
    fullw, fullh = (320, 240) if task == "fr3" else (300, 300)
    h = max(fullh, 256) + 22
    w = (fullw+256+8)*2
    dst = Image.new("RGB", (w, h*len(offsets)), "#252525")
    draw = ImageDraw.Draw(dst)
    for j, rel in enumerate(offsets):
        draw.text((6, j*h+3), f"{alias}    {rec['family']}    t{rel:+d}    original preview | 256    x2 views",
                  fill="white")
        for i, view in enumerate(views):
            at = (fullw+256+8)*i
            im = images[view][j]
            im.save(folder/(f"{alias}_{rel}_{i}.png"))
            dst.paste(im.resize((fullw, fullh), Image.Resampling.LANCZOS), (at, j*h+18))
            dst.paste(actual(im, task), (at+fullw+2, j*h+18))
    dst.save(folder/(alias+".png"))


def sample(run, domain, extra=None):
    groups = defaultdict(list)
    salt = read(run/"protocol.json")["run_id"]+"|review|"
    for r in index(run, domain):
        k = sha256((salt+r["event_id"]).encode()).hexdigest()
        groups[r["split"],r["family"]].append((k, r))
    chosen = []
    for key, group in sorted(groups.items()):
        n = min(len(group), max(3, (len(group)+9)//10+1))
        chosen.extend(sorted(group)[:n] if extra is None else
                      [item for item in group if item[1]["event_id"] in extra])
    return sorted(chosen)


def prepare(run, task, out, extra=None):
    out.mkdir(exist_ok=False, parents=True)
    (out/"images").mkdir()
    links = []
    for key, rec in sample(run, task, extra):
        alias = task[0]+key[:6]
        ims = frames(run, task, rec, OFFSETS)
        sheet(out/"images", alias, task, rec, ims, OFFSETS)
        links.append(dict(alias=alias, domain=task, split=rec["split"], event_id=rec["event_id"],
                          episode=rec["episode"], t=rec["t"], family=rec["family"],
                          digest=sha(out/"images"/(alias+".png"))))
    require(len({r["alias"] for r in links}) == len(links), "duplicate review key")
    table(out/"private_link.csv", links)
    print("blind sample", len(links), Counter((r["split"], r["family"]) for r in links))


def parse_code(text, width):
    """3 instants, per view, one character per physical cue. Optional raw|256."""
    sets = text.split("|")
    if len(sets) == 1:
        sets *= 2
    require(len(sets) == 2, "expected raw | policy")
    for level in sets:
        blocks = level.strip().split()
        require(len(blocks) == len(OFFSETS) and all(
            len(s) == 2*width and set(s) <= set("10?") for s in blocks), text)
        yield blocks


def assessments(out, answers):
    cases = rows(out/"private_link.csv")
    require(len(cases) == len(answers) and {r["alias"] for r in cases} == set(answers), "incomplete review")
    for item in cases:
        alias, task = item["alias"], item["domain"]
        verify(out/"images"/(alias+".png"), item["digest"])
        cues = ["position_s"+str(i) for i in range(3)] if task == "recog" else [item["family"]+"_position"]
        for level, series in zip(("raw_visible", "visible"), parse_code(answers[alias], len(cues))):
            for delta, s in zip(OFFSETS, series):
                for v, name in enumerate(VIEWS[task]):
                    for i, cue in enumerate(cues):
                        yield dict(**{k:item[k] for k in ("domain","alias","split","event_id","episode")},
                                   view=name, cue=cue, level=level, offset=delta,
                                   frame=max(0, int(item["t"])+delta), independent=s[v*len(cues)+i])


def compare(out, labels, answers):
    reviews = list(assessments(out, answers))
    def key(r):
        return (r["episode"], int(r["frame"]), r["view"], r["cue"])
    keys = {key(r) for r in reviews}
    import csv
    reference = {}
    with labels.open() as f:
        for r in csv.DictReader(f):
            k = key(r)
            if k in keys:
                value = {level: parse(r[level]) for level in ("raw_visible","visible")}
                require(k not in reference or reference[k] == value, "conflicting team labels")
                reference[k] = value
    for item in reviews:
        team = reference[key(item)][item["level"]]
        own = item["independent"]
        yield dict(item, team=team, comparison=("agree" if team == own else "disagree")
                   if "?" not in [own, team] else "unresolved")


def parse(v):
    return v if v in ("0", "1") else "?"


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--task", choices=VIEWS, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--extra", type=Path)
    p.add_argument("--answers", type=Path)
    p.add_argument("--labels", type=Path)
    p.add_argument("--review", type=Path)
    a = p.parse_args()
    if a.answers:
        table(a.review, compare(a.out, a.labels, read(a.answers)))
    else:
        prepare(a.run, a.task, a.out, set(read(a.extra)) if a.extra else None)
