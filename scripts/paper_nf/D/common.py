"""Small deterministic, write-once tables and sealed handoffs."""
import csv
import json
from pathlib import Path

from adaptive_audit.core import check, sha


def checked(path, expected):
    check(sha(path) == expected, f"SHA-256 mismatch: {path.name}")
    return path


def hashes(path):
    rows = [line.split("  ", 1) for line in path.read_text().splitlines()]
    by_name = {name.removeprefix("./"): digest for digest, name in rows}
    check(len(rows) == len(by_name), "duplicate file in checksum manifest")
    return by_name


def table(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def keyed(rows, *fields):
    result = {}
    for row in rows:
        key = tuple(row[k] for k in fields)
        check(key not in result, f"duplicate key: {key}")
        result[key] = row
    return result


def write_csv(path, rows):
    fields = dict.fromkeys(k for row in rows for k in row)
    with path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, obj):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(obj, stream, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def seal(folder: Path):
    manifest = folder / "SHA256SUMS"
    paths = sorted(p for p in folder.rglob("*") if p.is_file())
    with manifest.open("x", encoding="utf-8") as stream:
        for path in paths:
            stream.write(f"{sha(path)}  {path.relative_to(folder)}\n")
    for name, expected in hashes(manifest).items():
        checked(folder / name, expected)
    with (folder / "READY").open("x", encoding="utf-8") as stream:
        stream.write(f"{sha(manifest)}  SHA256SUMS\n")
