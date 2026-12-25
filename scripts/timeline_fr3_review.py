"""Render consecutive dual-camera inspection strips, never sample by configuration.

The left and right pairs show the two ends of each clip (source crop and
policy crop). The middle contains all 32 rows, left to right in two lines,
front then high. Reopen a full clip at native size for ambiguous boundaries.
"""
from __future__ import annotations

import argparse
import collections
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
from pathlib import Path

import h5py
import numpy as np
from PIL import Image, ImageDraw

from scripts.timeline_fr3_archive import (Archive, STREAMS, atomic, check_slice, images, policy_image,
                                         require, rows, table)
from scripts.timeline_fr3_events import verified


def review_list(a):
    counts = collections.Counter()
    chosen = []
    for e in rows(a.out / "event_candidates.csv"):
        if not e["audit_t"]:
            continue
        family = e["phase"] if e["phase"] in ("stand", "gauze") else "gauze"
        category = ("m" if e["qualified"] == e["primary"] == "1" else
                    "e" if e["qualified"] == "1" else "u" if e["primary"] == "1" else "d")
        key = category + family[0]
        tag = key + f"{counts[key]:03d}"
        counts[key] += 1
        t = int(e["audit_t"])
        chosen.append(dict(tag=tag, event_id=e["event_id"], episode=e["episode"], family=family,
                           start=t-31, stop=t+1))
    return chosen


def roi(family, cam, original):
    left, top, width, height = {
        ("gauze", 0): (81, 144, 148, 112), ("gauze", 1): (40, 128, 176, 128),
        ("stand", 0): (70, 49, 160, 136), ("stand", 1): (52, 88, 180, 168)
    }[family, cam]
    sx, sy = (2.5, 1.875) if original else (1., 1.)
    return tuple(int(round(r)) for r in (left*sx, top*sy, (left+width)*sx, (top+height)*sy))


def decode(buf):
    with Image.open(io.BytesIO(buf)) as im:
        raw = im.convert("RGB")
    small = raw.resize((256, 256), Image.Resampling.BILINEAR)
    return raw, small


def load_clip(h, row, entry, evidence, cam, pool):
    name = STREAMS[cam]
    lo, hi = entry["start"], entry["stop"]
    frames = images(h, row, lo, hi, name)
    for i, buf in enumerate(frames):
        digest = hashlib.sha256(buf).hexdigest()
        require(digest.encode() == evidence[name][lo-row["start"]+i], "changed raw frame")
    return list(pool.map(decode, frames))


def png(p, image):
    atomic(p, lambda f: image.save(f, format="PNG", compress_level=1))


def strip(items, entry, cam):
    """Context crops only, use detail mode for ambiguous/clipped regions."""
    family = entry["family"]
    s = Image.new("RGB", (1792, 136), (26, 34, 43))
    draw = ImageDraw.Draw(s)
    draw.text((2, 2), entry["tag"], fill="white")
    draw.text((2, 50), ("F", "H")[cam], fill="white")
    for j, (raw, small) in enumerate(items):
        thumb = small.crop(roi(family, cam, False))
        s.paste(thumb.resize((64, 63), Image.Resampling.LANCZOS), (392+65*(j%16), 3+66*(j//16)))
        if j in (0, 31):
            xl = 49 if j == 0 else 1440
            s.paste(raw.crop(roi(family, cam, True)).resize((177, 128), Image.Resampling.LANCZOS), (xl, 3))
            s.paste(thumb.resize((157, 128), Image.Resampling.LANCZOS), (xl+180, 3))
    return s


def detail(a, wanted, out):
    """All exact pixels at requested sizes, with optional index caption."""
    out.mkdir(parents=True, exist_ok=False)
    with ThreadPoolExecutor(max_workers=2) as pool:
        for clip in review_list(a):
            if clip["tag"] not in wanted:
                continue
            ep = clip["episode"]
            row = a.allowed[ep]
            d = verified(a, ep)
            with h5py.File(row["hdf5_path"], "r") as h:
                for c in (0, 1):
                    pairs = load_clip(h, row, clip, d, c, pool)
                    for j, (raw, small) in enumerate(pairs):
                        for key, frame in (("raw", raw), ("policy", small)):
                            png(out / f"{clip['tag']}_{j:02d}_{c}_{key}.png", frame)


def review(a):
    cache = a.out / "cache" / "review"
    cache.mkdir(exist_ok=False, parents=True)
    entries = review_list(a)
    table(a.out / "review_map.csv", entries)
    by_ep = collections.defaultdict(list)
    for entry in entries:
        by_ep[entry["episode"]].append(entry)
    review = []
    with ThreadPoolExecutor(max_workers=2) as pool:
        for num, (ep, clips) in enumerate(by_ep.items(), 1):
            row = a.allowed[ep]
            d = verified(a, ep)
            with h5py.File(row["hdf5_path"], "r") as h:
                entry_img = Image.new("RGB", (512, 256))
                for c, key in enumerate(STREAMS[:2]):
                    first = images(h, row, row["start"], row["start"]+1, key)[0]
                    entry_img.paste(Image.fromarray(policy_image(first)), (256*c, 0))
                png(cache / (ep + ".png"), entry_img)
                for clip in clips:
                    both = Image.new("RGB", (1792, 274))
                    for c in (0, 1):
                        pairs = load_clip(h, row, clip, d, c, pool)
                        both.paste(strip(pairs, clip, c), (0, c*137))
                        prev = None
                        for j, (raw, small) in enumerate(pairs):
                            pixels = np.asarray(small)
                            grey = np.asarray(raw.convert("L"))
                            motion = None if prev is None else float(np.abs(prev-grey.astype("i2")).mean())
                            review.append(dict(tag=clip["tag"], episode=ep, frame=clip["start"]+j,
                                               view=STREAMS[c], raw_sha256=hashlib.sha256(raw.tobytes()).hexdigest(),
                                               policy_sha256=hashlib.sha256(pixels.tobytes()).hexdigest(),
                                               raw_abs_delta=motion, raw_sd=float(grey.std())))
                            prev = grey.astype("i2")
                    png(cache / (clip["tag"] + ".png"), both)
            print(num, ep, len(review), flush=True)
    table(a.out / "review_frames.csv", review)


def page(a, key, begin, length, dst):
    cache = a.out / "cache" / "review"
    names = ([ep for ep in a.allowed] if key == "entry" else
             [e["tag"] for e in review_list(a) if e["tag"].startswith(key)])
    names = names[begin:begin+length]
    require(names, "empty page")
    if key == "entry":
        result = Image.new("RGB", (3*512, ((len(names)+2)//3)*174))
        for i, n in enumerate(names):
            where = ((i % 3)*512, (i // 3)*174)
            with Image.open(cache / (n + ".png")) as im:
                result.paste(im.crop((0, 0, 512, 170)), where)
            ImageDraw.Draw(result).text(where, n, fill="yellow")
    else:
        result = Image.new("RGB", (1792, len(names)*274))
        for i, n in enumerate(names):
            with Image.open(cache / (n + ".png")) as im:
                result.paste(im, (0, i*274))
    png(dst, result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--detail", nargs="+")
    parser.add_argument("--dest", type=Path)
    parser.add_argument("--page", nargs=3)
    args = parser.parse_args()
    a = Archive(args.out)
    if args.page or args.detail:
        require(args.dest.resolve().is_relative_to(a.out), "stay in role output directory")
    if args.page:
        page(a, args.page[0], int(args.page[1]), int(args.page[2]), args.dest)
    elif args.detail:
        detail(a, args.detail, args.dest)
    else:
        review(a)
