"""Strict readers and study constants. No simulator, training or policy imports."""

from __future__ import annotations

import csv
import hashlib
import json
import re
from pathlib import Path

NF = "paper_nf_20261229_210100"
ADAPT = "adaptive_20261229_013742"
VT = "vt_baselines_20261228_173154"
ROOT = Path(__file__).resolve().parents[3] / "docs/results"
U, T = "grasp_classify", "recog07"
OLD_U = "univtac_grasp_classify"
PAPER = {"act": "ACT-VT", "diffusion": "DP-VT", "V": "Vision", "NF": "CASR"}
MODES = {"ACT-Tactile": "act", "DP-Tactile": "diffusion", "V": "V", "NF": "NF"}
SEEDS = (0, 1, 2)
SCENES = {"U1": range(8800, 8805), "T1": range(9000, 9005), "T2": range(9100, 9115)}
TASK = {"U1": U, "T1": T, "T2": T}
QUEUE = {scene: q for q, scenes in SCENES.items() for scene in scenes}
ALL = {(TASK[q], method, seed, scene) for q in SCENES for scene in SCENES[q]
       for method in PAPER for seed in SEEDS}
NEW_MODELS = {(T, "diffusion", s) for s in SEEDS} | {
    (U, method, s) for method in ("act", "diffusion") for s in (1, 2)}
NEW = {k for k in ALL if k[:3] in NEW_MODELS}
HISTORY = ALL - NEW
NA = "N/A"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as src:
        for chunk in iter(lambda: src.read(2**20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha(value):
    require(isinstance(value, str) and re.fullmatch("[a-f0-9]{64}", value), "expected SHA256")
    return value


def flag(value):
    if str(value) in {"1", "True", "true"}:
        return 1
    require(str(value) in {"0", "False", "false"}, f"invalid binary value {value!r}")
    return 0


def read(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as src:
        reader = csv.DictReader(src, strict=True)
        fields = reader.fieldnames
        require(fields and len(set(fields)) == len(fields) and all(fields), f"bad header {path}")
        rows = list(reader)
        require(all(None not in r and None not in r.values() for r in rows), f"ragged CSV {path}")
        return rows


def index(rows, key):
    result = {}
    for row in rows:
        k = key(row)
        require(k not in result, f"duplicate key {k}")
        result[k] = row
    return result


def expect(row, **items):
    for name, value in items.items():
        require(row[name] == value, f"mismatch in {name}, expected {value!r}, got {row[name]!r}")


def write(path, rows, fields=None):
    rows = list(rows)
    with Path(path).open("x", newline="", encoding="utf-8") as dest:
        writer = csv.DictWriter(dest, fields or list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def save_json(path, data):
    with Path(path).open("x", encoding="utf-8") as dst:
        json.dump(data, dst, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        dst.write("\n")


def dp_noise(task, scene, step=0):
    native = {T: "recog/07", U: U}[task]
    stream = f"0/{native}/{scene}/{step}/rgb_dev"
    return int.from_bytes(hashlib.sha256(stream.encode()).digest()[:4], "little")


def material(scene):
    require(scene in SCENES["U1"], f"not a U1 scene {scene}")
    return "rough" if scene in (8800, 8801, 8803) else "plain"


def identity(key):
    task, method, seed, scene = key
    require(key in ALL, f"out-of-scope episode {key}")
    return dict(task=task, method=method, seed=seed, scene=scene, queue=QUEUE[scene],
                policy=PAPER[method], scene_seed=scene)
