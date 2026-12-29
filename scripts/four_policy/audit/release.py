"""Read-only verification of independently regenerated tables and public/private separation."""

import argparse
from decimal import Decimal
import json
from pathlib import Path
import re
from stat import S_IMODE

from .common import NA, PAPER, SCENES, digest, expect, flag, index, read, require
from .fr3 import GRID, PENDING
from .receipts import key

PRIVATE = {"weight_path", "config_path", "manifest_path", "receipt_path", "validation_path",
           "model_log", "storage_issues"}
UNSAFE = re.compile(r"(?<![\w.-])/(?:data|home|mnt|tmp|opt|root|srv|etc)/|file://|ssh://|"
                    r"\b(?:\d{1,3}\.){3}\d{1,3}\b|PRIVATE KEY|(?:token|password)=|\w+@\w+\.", re.I)


def sealed(folder, prefix):
    name = prefix+"_SHA256SUMS"
    entries = {}
    for line in (folder/name).read_text(encoding="ascii").splitlines():
        value, f = line.split("  ")
        require(re.fullmatch("[a-z0-9_]+[.](csv|tex|json)", f) and f not in entries,
                "unexpected file name in audit checksums")
        require((folder/f).is_file() and not (folder/f).is_symlink() and digest(folder/f) == value,
                "invalid audit checksum")
        entries[f] = value
    entries[name] = digest(folder/name)
    return entries


def private_values(path, public):
    require(S_IMODE(path.stat().st_mode) & 0o077 == 0 and not path.is_symlink(), "private file permissions")
    identity = lambda r: (r["method"], r["subtask"], r["train_seed"])
    actual = index(read(path), identity)
    safe = index(read(public), identity)
    require(actual.keys() == safe.keys() and len(actual) == 40, "different FR3 handoff keys")
    values = set()
    for k, row in actual.items():
        require(not PRIVATE.intersection(safe[k]) and row.keys() == safe[k].keys() | PRIVATE,
                "private/public column mismatch")
        expect(row, **safe[k])
        values.update(row[f] for f in PRIVATE if row[f].startswith("/"))
    return values


def inspect(path, private):
    text = path.read_text(encoding="utf-8")
    require(not UNSAFE.search(text) and not any(s in text for s in private),
            f"unsafe content in {path.name}")
    if path.suffix == ".csv":
        require(not PRIVATE.intersection(text.splitlines()[0].split(",")), "private header in public file")
        for r in read(path):
            require(all(not x.startswith(("/", "~", "..", "file:", "ssh:")) for x in r.values()),
                    f"non-public path in {path.name}")
            for f in ("method", "control"):
                require(f not in r or r[f] in PAPER.values(), f"unexpected policy in {path.name}")
    if path.suffix == ".tex":
        require(text.isascii() and text.count("{") == text.count("}")
                and all(text.count("\\"+rule) == 1 for rule in ("toprule", "midrule", "bottomrule")),
                "invalid booktabs table")
        body = text.split(r"\midrule")[1].split(r"\bottomrule")[0].strip().splitlines()
        width = {"sim_main": 4, "sim_stages": 7, "sim_paired": 7, "fr3_offline": 10}[path.stem]
        require(all(s.count("&") == width-1 and s.endswith(r"\\") for s in body), "wrong TeX columns")
        if path.stem == "sim_paired":
            require(len(body) == 9 and [r.split(" & ")[1] for r in body] == ["Vision", "ACT-VT", "DP-VT"]*3,
                    "wrong TeX contrasts")
        else:
            require([r.split(" & ")[0] for r in body] == list(PAPER.values()), "wrong TeX methods")


def denominators(tables):
    episodes = index(read(tables/"sim_per_episode.csv"), key)
    videos = index(read(tables/"video_index.csv"), key)
    require(episodes.keys() == videos.keys(), "video key set")
    for k, r in videos.items():
        expect(episodes[k], **r)
    per_seed = index(read(tables/"sim_per_seed.csv"), lambda r: (r["method"], r["queue"], int(r["train_seed"])))
    main = index(read(tables/"sim_main.csv"), lambda r: r["method"])
    require(len(per_seed) == 36 and list(main) == list(PAPER.values()), "sim table coverage")
    for name, r in main.items():
        for q in SCENES:
            group = [v for v in episodes.values() if v["queue"] == q and v["method"] == name]
            for seed in (None, 0, 1, 2):
                rows = group if seed is None else [v for v in group if int(v["train_seed"]) == seed]
                summary = r if seed is None else per_seed[name, q, seed]
                prefix = q+"_" if seed is None else ""
                expect(summary, **{prefix+"successes": str(sum(flag(v["success"]) for v in rows)) if rows else NA,
                                   prefix+"valid": str(len(rows)) if rows else NA})
    seeds = read(tables/"fr3_per_seed.csv")
    offline = index(read(tables/"fr3_offline.csv"), lambda r: r["method"])
    require(len(seeds) == 36 and list(offline) == list(PAPER.values()), "FR3 table coverage")
    expect(offline["CASR"], status=PENDING)
    for t in GRID:
        for label in PAPER.values():
            data = [r for r in seeds if r["method"] == label and r["subtask"] == t.title()]
            for metric, sse, n, scale in (("joint_rmse_mrad", "joint_sse_rad2", "joint_n", 1000),
                                          ("gripper_rmse", "gripper_sse", "gripper_n", 1)):
                value = offline[label][t+"_"+metric]
                if label == "CASR":
                    require(not data and value == NA, "unexpected user results")
                    continue
                require(sorted(x["train_seed"] for x in data) == ["0", "1", "2"], "wrong FR3 seeds")
                pooled = sum(Decimal(x[sse]) for x in data) / sum(int(x[n]) for x in data)
                require(abs(pooled.sqrt()*scale-Decimal(value)) < Decimal("1e-12"), "FR3 pooled result")
    return len(episodes)


def verify(tables, *, against=None, archive=None, storage=None, private=None):
    hashes = sealed(tables, "audit")
    if against:
        require(tables.resolve() != against.resolve() and hashes == sealed(against, "audit"),
                "rebuilds must match in two separate directories")
    inputs = [tables/f for f in hashes]
    if archive:
        inputs.extend(archive/f for f in sealed(archive, "archive"))
    if storage:
        inputs.append(storage)
    secrets = private_values(private, tables/"fr3_handoff_public.csv") if private else set()
    for path in inputs:
        inspect(path, secrets)
    return dict(episodes=denominators(tables), tables_and_checksums=len(hashes), public_files_checked=len(inputs),
                private_paths_checked=len(secrets), compared_rebuilds=bool(against),
                tex_check="structure only", fr3_pool="decimal")


def main():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--tables", type=Path, required=True)
    p.add_argument("--against", type=Path)
    p.add_argument("--archive", type=Path)
    p.add_argument("--storage-index", type=Path)
    p.add_argument("--private-handoff", type=Path, help="local-only optional leak check")
    args = p.parse_args()
    print(json.dumps(verify(args.tables, against=args.against, archive=args.archive, storage=args.storage_index,
                            private=args.private_handoff), sort_keys=True))


if __name__ == "__main__":
    main()
