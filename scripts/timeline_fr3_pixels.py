"""Replay local, legal camera clips against the archived source and review hashes."""
from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
from zipfile import ZIP_STORED, ZipFile

from scripts.timeline_fr3_archive import Archive, STREAMS, check_slice, load, require, rows, sha, table
from scripts.timeline_fr3_events import verified
from scripts.timeline_fr3_review import decode, review_list


def digest(buf):
    return hashlib.sha256(buf).hexdigest()


def pixels(payload):
    raw, policy = decode(payload)
    require(raw.size == (640, 480) and policy.size == (256, 256), "bad frame size")
    return digest(raw.tobytes()), digest(policy.tobytes())


def member(row, rec):
    """Validate address and the original legal range before the first payload read."""
    i, view = int(rec["frame"]), rec["view"]
    check_slice(row["start"], row["stop"], i, i+1)
    require(view in STREAMS[:2] and row["episode"] == rec["episode"] and rec["split"] == row["split"]
            and rec["archive"] == "cache/legal/" + row["episode"] + ".zip"
            and rec["member"] == f"{view}/{i}.jpg", "wrong JPEG address")
    return row["episode"], i, view


def verify(a):
    for stage, filename in (("local", "legal_jpeg_index.csv"), ("review", "review_frames.csv"),
                            ("events", "event_candidates.csv")):
        rec = json.loads(load(a.out / f"READY_{stage}.json"))
        require(sha(a.out / filename) == rec["artifacts"][filename], "changed " + filename)
    expected = {(c["tag"], c["episode"], i, v) for c in review_list(a)
                for i in range(c["start"], c["stop"]) for v in STREAMS[:2]}
    checks, counts = {}, defaultdict(int)
    review = rows(a.out / "review_frames.csv")
    for r in review:
        key = (r["episode"], int(r["frame"]), r["view"])
        require((r["tag"], *key) in expected, "unknown or duplicated clip row")
        expected.remove((r["tag"], *key))
        hashes = (r["raw_sha256"], r["policy_sha256"])
        require(checks.setdefault(key, hashes) == hashes, "same image has two review digests")
        counts[key[0]] += 1
    require(not expected, "incomplete review frames")
    groups = defaultdict(list)
    for item in rows(a.out / "legal_jpeg_index.csv"):
        groups[item["episode"]].append(item)
    require(set(groups) == set(a.allowed), "JPEG episode mismatch")
    results = []
    with ThreadPoolExecutor(max_workers=2) as pool:
        for ep, group in groups.items():
            row, data = a.allowed[ep], verified(a, ep)
            keys = [member(row, r) for r in group]
            require(len(set(keys)) == len(keys) and set(keys) <= checks.keys(), "duplicate or unreviewed JPEG")
            path = a.out / "cache" / "legal" / (ep + ".zip")
            with ZipFile(path) as z:
                require(z.namelist() == [r["member"] for r in group]
                        and all(e.compress_type == ZIP_STORED for e in z.infolist()), "unexpected cache layout")
                for j in range(0, len(keys), 32):
                    batch = keys[j:j+32]
                    payloads = []
                    for r, (_, frame, view) in zip(group[j:j+32], batch):
                        buf = z.read(r["member"])
                        require(digest(buf) == r["jpeg_sha256"] == data[view][frame-row["start"]].decode(),
                                "JPEG source mismatch")
                        payloads.append(buf)
                    for key, pair in zip(batch, pool.map(pixels, payloads)):
                        require(pair == checks.pop(key), "raw or policy pixels changed")
            results.append(dict(split=row["split"], episode=ep, reviewed=counts[ep], unique_views=len(group),
                                raw_digest_matches=len(group), policy_digest_matches=len(group),
                                jpeg_matches=len(group), repeat_views=counts[ep]-len(group)))
            print(ep, len(group), flush=True)
    require(not checks, "reviewed images missing from local cache")
    return results


def main(a):
    result = verify(a)
    path = a.out / "pixel_checks.csv"
    table(path, result)
    totals = {k: sum(d[k] for d in result) for k in list(result[0])[2:]}
    a.receipt("pixels", [path], dict(episodes=len(result), **totals),
              ["Byte and decoded image integrity only. These checks do not establish visibility."])
    print(totals)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    main(Archive(p.parse_args().out))
