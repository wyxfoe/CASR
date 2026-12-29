"""Shared input checks for the independent CPU audit."""

import csv
import hashlib
import json
import re
from typing import NamedTuple

ADAPTIVE = "adaptive_20261229_013742"
VT = "vt_baselines_20261228_173154"
TAC, UNI = "recog07", "univtac_grasp_classify"
ACT, DP = "ACT-Tactile", "DP-Tactile"
SCENES = {"T1": range(9000, 9005), "T2": range(9100, 9115), "U1": range(8800, 8805)}
MODES = {TAC: "V D NF Full DPX IS POS NH SD SS".split(), UNI: "V D NF Full".split()}
SEEDS = ("0", "1", "2")


class Key(NamedTuple):
    queue: str
    task: str
    mode: str
    seed: str
    scene: str

    @property
    def model(self):
        return self.task, self.mode, self.seed

    @property
    def identity(self):
        return dict(task=self.task, mode=self.mode, seed=int(self.seed), scene=int(self.scene))

    @property
    def path(self):
        return f"{self.task}/{self.mode}_s{self.seed}/{self.scene}"

    @property
    def book(self):
        arm = {ACT: "act", DP: "dp"}[self.mode]
        return f"{self.queue}_{arm}_s{self.seed}_{self.scene}"


def grid(external=False):
    for queue, scenes in SCENES.items():
        task = UNI if queue == "U1" else TAC
        for mode in (ACT, DP) if external else MODES[task]:
            for seed in SEEDS:
                for scene in scenes:
                    yield Key(queue, task, mode, seed, str(scene))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def check(record, context, **expected):
    """Check scalar type too. JSON true and 1 carry different meanings."""
    for name, value in expected.items():
        actual = record.get(name)
        require(name in record and type(actual) is type(value) and actual == value,
                f"{context} mismatch in {name}")


def index(items, key, label):
    result = {}
    for item in items:
        k = key(item)
        require(k not in result, f"{label} duplicate {k}")
        result[k] = item
    return result


def keys_equal(actual, expected, label):
    actual, expected = set(actual), set(expected)
    missing = expected - actual
    extra = actual - expected
    require(not missing and not extra,
            f"{label} missing {len(missing)} {sorted(missing)[:2]}, "
            f"extra {len(extra)} {sorted(extra)[:2]}")


def key_for(row, mode="mode"):
    return Key(row["queue"], row["task"], row[mode], row["seed"], row["scene"])


def unique_fields(rows, fields):
    for name in fields:
        index(rows, lambda row: row[name], name)


def valid_digest(value):
    return isinstance(value, str) and re.fullmatch("[a-f0-9]{64}", value) is not None


def digest(path, expected=None):
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(chunk)
    value = hasher.hexdigest()
    if expected is not None:
        require(value == expected, f"{path.name} SHA-256 mismatch")
    return value


def parse_json(data):
    def no_duplicates(pairs):
        obj = dict(pairs)
        require(len(obj) == len(pairs), "duplicate JSON member")
        return obj

    def invalid(number):
        raise ValueError(f"invalid JSON number {number}")

    return json.loads(data, object_pairs_hook=no_duplicates, parse_constant=invalid)


def read_json(path, expected=None):
    data = path.read_bytes()
    if expected is not None:
        require(hashlib.sha256(data).hexdigest() == expected, f"{path.name} SHA-256 mismatch")
    return parse_json(data)


def read_csv(path, required=()):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        names = reader.fieldnames or []
        require(names and all(names) and len(set(names)) == len(names)
                and set(required) <= set(names), f"{path.name} invalid header")
        rows = list(reader)
        for i, row in enumerate(rows, 2):
            require(None not in row and None not in row.values(), f"{path.name} row {i} width")
    return rows


def write_csv(path, rows, fields=None):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields or list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def checked_sums(root, pinned, names):
    manifest = root / "SHA256SUMS"
    digest(manifest, pinned)
    sums = dict(line.split("  ./", 1)[::-1] for line in manifest.read_text().splitlines())
    for name in names:
        digest(root / name, sums[name])
    return sums


def verdict(ok, steps, reason, task):
    require(type(ok) is bool and type(steps) is int, "invalid terminal types")
    if task == TAC:
        limit, yes, no = 552, "shared task success monitor", "policy time limit"
    else:
        limit, yes, no = 300, "success", "step_limit"
    require(0 < steps <= limit and reason == (yes if ok else no)
            and (ok or steps == limit), "invalid official terminal")


def episode(key, source, evidence, success, steps, reason, lift=None):
    verdict(success, steps, reason, key.task)
    hashes = {f"{name}_sha256": evidence[f"{name}_sha256"]
              for name in ("checkpoint", "receipt", "trajectory", "score", "reset")}
    require(all(map(valid_digest, hashes.values())), f"{key} bad evidence digest")
    return dict(key._asdict(), source=source, success=int(success), steps=steps, reason=reason,
                correct_lift=lift, **hashes)
