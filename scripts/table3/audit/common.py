"""Fixed experimental design and read-only evidence helpers."""
import csv
import hashlib
import json
import re
from itertools import product
from pathlib import Path

TASK = "recog07"
NAMES = {
    "V_CUR": "Vision-Current",
    "V": "Vision",
    "NF_CUR": "CASR-Current",
    "NF_SHARED": "CASR w/ Shared Query",
    "NF_POST": "CASR w/ Post-Retrieval Fusion",
    "NF": "CASR (Ours)",
}
OLD = ("V", "NF")
SEEDS = (0, 1, 2)
SCENES = (*range(9000, 9005), *range(9100, 9115))
MODELS = tuple(product(NAMES, SEEDS))
KEYS = tuple(product(NAMES, SEEDS, SCENES))
METRICS = ("correct_lift", "success")
HISTORICAL = "adaptive_20261229_013742"
PAPER = "paper_nf_20261229_210100"
RESULTS = Path(__file__).resolve().parents[3] / "docs/results"
TRAIN_REV = "44fef51c16a0753d9e8ed9154fb02f2c0fae1c47"
INFER_REV = "5dd196eb02bfe2a350563ba02daa27f597ebdcae"
BENCHMARK = "c73561bd1078e192697218385eac81e6319a4b05750f8aa3e4cb0c93ed344e62"


def parent(mode):
    return "V" if mode in ("V", "V_CUR") else "NF"


def group(scene):
    return "T1" if scene < 9100 else "T2"


def suffix(mode, seed, scene=None):
    root = Path(TASK) / f"{mode}_s{seed}"
    return root if scene is None else root / str(scene)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def match(row, **expected):
    for field, value in expected.items():
        require(field in row and type(row[field]) is type(value) and row[field] == value,
                f"inconsistent {field}")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def hex_id(value, size=64):
    require(isinstance(value, str) and re.fullmatch(f"[0-9a-f]{{{size}}}", value),
            "invalid digest")
    return value


def encoded(data):
    return (json.dumps(data, sort_keys=True, ensure_ascii=False, allow_nan=False, indent=2) + "\n").encode()


def read(path, expected=None):
    data = path.read_bytes()
    if expected is not None:
        require(digest(data) == expected, f"hash mismatch for {path.name}")
    return json.loads(data)


def rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def index(items, fields):
    result = {}
    for row in items:
        key = tuple(row[k] for k in fields)
        require(key not in result, f"duplicate key {key}")
        result[key] = row
    return result


def write_csv(path, records, fields=None):
    records = list(records)
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields or tuple(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
