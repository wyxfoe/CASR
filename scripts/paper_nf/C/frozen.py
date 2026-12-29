"""Read the final Recog 07 tables and verify the issued request clocks, without a model."""
from __future__ import annotations

import csv
import gzip
import hashlib
import io
import json
from collections import defaultdict

MANIFEST = "8133c5839913ea72c7b93d7fb17df68a816496ba06b3aa7baac86c381188275b"
SOURCES = (
    "checks/snapshot.json", "data/protocol.json", "data/episodes.csv", "data/archive_index.csv",
    "data/contacts.csv.gz", "data/visibility.csv.gz", "initial/pairs.csv", "requests_9106.csv.gz",
    "history_case.json", "data/scene_geometry.csv",
)
MODES = ("V", "D", "NF", "Full", "DPX", "NH", "IS", "SS", "SD", "POS")
SCENES = {"T1": range(9000, 9005), "T2": range(9100, 9115)}
TARGET = "cap_horizontal"


def check(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for part in iter(lambda: f.read(1 << 20), b""):
            h.update(part)
    return h.hexdigest()


def verified(path, expected):
    data = path.read_bytes()
    check(hashlib.sha256(data).hexdigest() == expected, f"checksum mismatch: {path.name}")
    return json.loads(data)


def rows(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", newline="", encoding="utf-8") as f:
        yield from csv.DictReader(f)


def write(path, records):
    records = iter(records)
    first = next(records)
    with path.open("xb") as raw:
        out = gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) if path.suffix == ".gz" else raw
        with io.TextIOWrapper(out, encoding="utf-8", newline="") as text:
            w = csv.DictWriter(text, fieldnames=first, lineterminator="\n")
            w.writeheader()
            w.writerow(first)
            w.writerows(records)


def checksums(path):
    return {name.removeprefix("./"): sha for sha, name in
            (line.split("  ", 1) for line in path.read_text().splitlines())}


def read_inputs(folder, files):
    manifest = folder / "SHA256SUMS"
    check(checksums(folder / "READY") == {"SHA256SUMS": digest(manifest)}, "unsealed inputs")
    sums = checksums(manifest)
    check(set(sums) == files, "wrong evidence set")
    for name, sha in sums.items():
        check(digest(folder / name) == sha, f"changed {name}")
    return sums


def seal(folder):
    manifest = folder / "SHA256SUMS"
    items = sorted(p for p in folder.rglob("*") if p.is_file())
    manifest.write_text("".join(f"{digest(p)}  {p.relative_to(folder)}\n" for p in items))
    (folder / "READY").write_text(f"{digest(manifest)}  SHA256SUMS\n")


def unique(records, key):
    index = {}
    for row in records:
        k = key(row)
        check(k not in index, f"duplicate key {k}")
        index[k] = row
    return index


def group_by(records, key):
    grouped = defaultdict(list)
    for r in records:
        grouped[key(r)].append(r)
    return grouped


def identity(r):
    return int(r["scene"]), int(r["seed"]), r["mode"]


def number(s):
    return int(s) if s not in ("", None) else None


def joined(values):
    return "|".join(map(str, values))


def binocular(a, b):
    check(a in (-1, 0, 1) and b in (-1, 0, 1), "invalid view")
    return 1 if 1 in (a, b) else 0 if a == b == 0 else -1


class Final:
    def __init__(self, source):
        manifest = source / "SHA256SUMS"
        check(digest(manifest) == MANIFEST, "expected the sealed Adaptive release")
        sums = checksums(manifest)
        self.sources = {name: sums[name] for name in SOURCES}
        for name, sha in self.sources.items():
            check(digest(source / name) == sha, f"changed {name}")
        self.snapshot = json.loads((source / "checks/snapshot.json").read_text())
        protocol = json.loads((source / "data/protocol.json").read_text())
        check(protocol["architecture"] == "adaptive_v1" and protocol["past_offsets"] == list(range(-31, 0, 2))
              and protocol["present_offsets"] == [0] * 4, "unexpected visual clock")
        data = source / "data"
        all_rows = list(rows(data / "episodes.csv"))
        check(len(all_rows) == 660 and sum(e["success"] == "True" for e in all_rows) == 243,
              "incomplete final results")
        self.episodes = unique((e for e in all_rows if e["task"] == "recog07"), identity)
        self.archive = unique((r for r in rows(data / "archive_index.csv") if r["task"] == "recog07"), identity)
        self.contacts = group_by(rows(data / "contacts.csv.gz"), identity)
        self.annotations = group_by(rows(data / "visibility.csv.gz"), identity)
        self.scenes = unique(rows(data / "scene_geometry.csv"), lambda r: int(r["scene"]))
        self.pairs = unique((r for r in rows(source / "initial/pairs.csv") if r["queue"] in SCENES),
                            lambda r: (int(r["scene"]), int(r["seed"]), tuple(sorted((r["a"], r["b"])))))
        self.review = group_by(rows(source / "requests_9106.csv.gz"), lambda r: r["id"])
        self.case = json.loads((source / "history_case.json").read_text())
        expected = {(s, i, m) for scenes in SCENES.values() for s in scenes for i in range(3) for m in MODES}
        check(set(self.episodes) == set(self.archive) == expected and set(self.contacts) <= expected
              and set(self.annotations) <= expected and len({a["key"] for a in self.archive.values()}) == 600,
              "unexpected episode grid")
        for k, e in self.episodes.items():
            a = self.archive[k]
            check(k[0] in SCENES[e["queue"]] and e["queue"] == a["group"]
                  and e["target_slot"] == self.scenes[k[0]]["target_slot"]
                  and all(e[n] == a[n] for n in ("success", "steps", "receipt_sha256", "score_sha256",
                                                 "checkpoint_sha256", "video_sha256")), f"identity mismatch {k}")
            check(len(self.contacts[k]) == int(e["probes"]) and len(self.annotations[k]) ==
                  (int(e["selection_request_t"]) // 4 + 1 if e["selection_request_t"] else 0),
                  f"incomplete events {k}")


def clock(mode, steps):
    """Exact 20 Hz records. NH reuses four copies of the present in the history projection."""
    for t in range(0, steps, 4):
        touch = [max(0, j) for j in range(t - 31, t + 1)]
        rgb = touch[::2] + [t]
        yield dict(t=t, executed=min(steps - t, 4), length=min(t, 31), current_indices=[t] * 4,
                   history_source_indices=[t] * 4 if mode == "NH" else rgb[:-1],
                   rgb_indices=rgb, touch_indices=touch, uses_touch=mode != "V")


def verify_requests(e, requests):
    k = identity(e)
    expected = list(clock(e["mode"], int(e["steps"])))
    check(len(requests) == len(expected) == int(e["requests"]), f"request count {k}")
    for r, q in zip(requests, expected):
        check(all(r[n] == v for n, v in q.items()) and identity(r) == k and r["group"] == e["queue"]
              and r["time_s"] == q["t"] * .05 and r["train_seed"] == k[1] and r["scene_seed"] == k[0]
              and all(r[n] == e[n] for n in ("task", "checkpoint_sha256", "revision")),
              f"request identity or clock {k}, t={q['t']}")


def verified_archive(run, final):
    """Stream receipt and score metadata only. The control wrapper adds paths to the original receipt."""
    live = run / "control/live_final"
    snapshot = json.loads((live / "snapshot.json").read_bytes())
    check(snapshot == final.snapshot and digest(live / "ledger.jsonl") == snapshot["sha256"],
          "wrong control snapshot")
    sums = checksums(live / "SHA256SUMS")
    for k, e in sorted(final.episodes.items()):
        a = final.archive[k]
        key = a["key"]
        files = [f"{sub}/{key}.json" for sub in ("receipts", "media")]
        wrapper, media = (verified(live / name, sums[name]) for name in files)
        native = run / a["native"]
        rec = verified(native / "completed.json", e["receipt_sha256"])
        check(wrapper["ok"] and all(wrapper[n] == v for n, v in rec.items())
              and all(rec[n] for n in ("official_valid", "archive_complete", "consumed"))
              and not rec["gaps"] and identity(rec) == k and rec["group"] == e["queue"]
              and all(media[n] == a[n] for n in ("score_sha256", "receipt_sha256", "archive_sha256")),
              f"bad receipt {key}")
        hashes = rec["sha256"]
        score = verified(run / a["score"], a["score_sha256"])
        episode = score["episode"]
        check(score["official_valid"] and score["receipt_sha256"] == e["receipt_sha256"]
              and score["native_sha256"] == hashes["results.json"] and identity(episode) == k
              and score["checks"]["verified_input_packets"] == int(e["requests"])
              and all(str(episode[n]) == e[n] == str(rec[n]) for n in
                      ("success", "reason", "steps", "checkpoint_sha256")), f"unverified score {key}")
        requests = verified(native / "requests.json", hashes["requests.json"])
        verify_requests(e, requests)
        vis = score["visibility"]
        if e["selection_request_t"]:
            check(vis["status"] == "measured" and vis["registration_valid"] == 1
                  and vis["target_slot"] == int(e["target_slot"]), f"missing registration {key}")
        else:
            check(vis["status"] == "no_clear_selection", f"missing choice status {key}")
        views = {}
        for frame, item in vis.get("evidence", {}).items():
            pair = (item["agentview"]["visible"], item["wristview"]["visible"])
            check(binocular(*pair) == item["either"], f"view mismatch {key}/{frame}")
            views[int(frame)] = pair
        yield k, hashes, requests, views
