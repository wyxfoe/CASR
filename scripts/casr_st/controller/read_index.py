"""Bridge sealed replay receipts into the independent event reduction. CPU only."""
import argparse
from collections import Counter
import csv
import gzip
import hashlib
import json
from pathlib import Path


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(valid, reason):
    if not valid:
        raise ValueError(reason)


def load(folder):
    path = folder / "manifest.json"
    require(digest(path) == (folder/"READY").read_text().strip(), "unsigned artifact")
    data = json.loads(path.read_text())
    for name, value in data["files"].items():
        require(Path(name).name == name and digest(folder/name) == value, "artifact changed")
    return data


def link(schedule, verified, tables, out):
    proof = load(tables)
    schedule_id = digest(schedule/"SHA256SUMS")
    with (schedule/"replay_requests.csv").open() as f:
        wanted = list(csv.DictReader(f))
    with gzip.open(tables/"attention_audit.csv.gz", "rt") as f:
        audits = list(csv.DictReader(f))
    key = lambda row: (row["key"], int(row["t"]))
    by_key = {key(r): r for r in audits}
    require(len(wanted) == len(audits) == len(by_key) == proof["exported"] == 876
            and {key(r) for r in wanted} == set(by_key), "incomplete replay")
    rows = []
    for r in wanted:
        ident, t = key(r)
        a = by_key[key(r)]
        require(a["source"] == r["source"] and a["status"] == "exact", "unverified read")
        if r["source"] != "natural_replay":
            continue
        folder = verified / ident / f"t{t:03d}"
        info = load(folder)
        req = info["request"]
        require(info["kind"] == "natural_verified" and info["status"] == "exact"
                and info["schedule_sha256"] == schedule_id
                and digest(folder/"manifest.json") == a["audit_sha256"]
                and info["packet_sha256"] == a["packet_sha256"]
                and info["key"] == ident and req["t"] == t and req["executed"] == int(r["executed"])
                and all(str(info[s]) == r[s] for s in ("seed","scene","mode","checkpoint_sha256",
                                                         "receipt_sha256","task","queue","source")),
                "replay provenance")
        keys = {"rgb","state","length"} if r["mode"] == "V" else {"rgb","state","length","touch"}
        channels = {"history","current"} | ({"touch"} & keys)
        checks = dict(input_verified=set(req["inputs"]) == keys and all(
                            len(d)==64 for d in req["inputs"].values()),
                      qkv_verified=set(info["checks"]) == channels and all(
                            v["max_bound_fraction"] <= 1 and v["max_weight_error"] <= 1e-12
                            for v in info["checks"].values()))
        for channel, label in (("target","action"), ("noise","noise"), ("gates","gates")):
            checks[label+"_verified"] = (a[channel+"_exact"] == "True" and
                info["actual_sha256"][channel] == req["outputs"][channel])
        require(all(checks.values()), "unverified component")
        fields = ("mode","seed","scene","t","executed","checkpoint_sha256","receipt_sha256")
        rows.append(dict({k:r[k] for k in fields}, **checks,
                         path=(folder/"attention.npz").resolve().relative_to(out.parent.resolve()).as_posix(),
                         sha256=info["files"]["attention.npz"]))
    counts = Counter(r["mode"] for r in rows)
    require(counts == {"NF":272,"V":317,"D":281}, "expected 870 new + 6 reused")
    with out.open("x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(counts, digest(out))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("schedule", "verified", "tables", "out"):
        cli.add_argument(key, type=Path)
    link(**vars(cli.parse_args()))
