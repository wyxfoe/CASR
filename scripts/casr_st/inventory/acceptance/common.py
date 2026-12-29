"""Closed design and local evidence checks. No controller or analysis imports."""
from functools import lru_cache
from itertools import product
import json
from pathlib import Path
import re
import subprocess

from scripts.paper_nf.F.common import digest as file_sha, parse_json

from ..identity import CURRENT, NEW, OLD, ROUTES, SCENES, TASK, check, digest, require, sha

ROOT = Path(__file__).resolve().parents[4]
SEEDS = (0, 1, 2)
SCENE = tuple(map(int, SCENES))
MODES = (*OLD, *NEW, *CURRENT)
MODELS = tuple(product(MODES, SEEDS))
EPISODES = tuple(product(MODES, SEEDS, SCENE))
METRICS = ("success", "correct_lift")
POSE = tuple(f"{stage}_{field}_sha256" for stage, field in
             product(("reset", "initial"), ("joints", "objects", "destination")))
RUN = "st44_45_20261230_022604"
# Canonical rows from the independent 15-endpoint audit. Includes original deployment
# receipts and the SHA-256 of the H200-accepted resume, but no location or device IDs.
FIT_PIN = "59c882da34022479eeefd28440307bae0ed8127a22f45d1444e0b40b8a3a55f5"
SEAL = "a58cfd8c901765b1ffb84b430e66c5418b2c799f084e37c6af847bdfb19b43c5"
TABLE = "table3_20261230_020507"
TABLE_SEAL = "9d86539ab4875edc15636d6ff182fa0a87a4f2b5c3f4b66458f17a4a1b1f641e"
REGISTRIES = {
    RUN: dict(frozen_sha256=SEAL,
              protocol_sha256="058d945a416a9bf5d0823e1f844cd930974203639cf1eb51bce006fb5620a2ca",
              training_revision="e19a2725718b39e9a030b7d0feda1262eeee7b20",
              short_sha256="0196220ad68d81dcd8db22391ba11c5ec2b9305d7878f93d44ce779e5ca6fe06"),
    TABLE: dict(frozen_sha256=TABLE_SEAL,
                protocol_sha256="0a2dcb6683c3f16ae08bee5da426b0984dfbbbd7d7ecefc67b6884db64ed0241",
                training_revision="1e4f1a84c12e04875e6d7d76fc7e97927d0b3d18", short_sha256=None),
}
ANALYSIS = "b868138741295f3e1f07952d6ebe36442bfea8a90d5dc0e47e258016a157416a"
PROMPT = "c17e81603b06b24eaf34262b38a070a7ab029751d54092a0d9038ef47c928c4f"
SHORT_REPLAY = "737f8c8184f4b65fb1eebe7ebc6b767ce0758b545951dc9a4009ce550e6962a3"
BOOT_SEED, DRAWS = 20261229, 10000


def encoded(obj):
    return (json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()


def match(row, **fields):
    # Enforce JSON scalar types even in nested arrays and protocol dictionaries.
    check(row, **fields)
    require(encoded({k: row[k] for k in fields}) == encoded(fields), "nested field types")


def hex_id(value, width=64):
    require(isinstance(value, str) and re.fullmatch(f"[0-9a-f]{{{width}}}", value), "invalid digest")
    return value


def present(path):
    require(not path.is_symlink(), f"linked evidence {path.name}")
    if not path.exists():
        return False
    require(path.is_file() and path.absolute() == path.resolve(), f"invalid evidence {path.name}")
    return True


def checksum(path, expected=None):
    if not present(path):
        raise FileNotFoundError(path)
    return file_sha(path, hex_id(expected) if expected is not None else None)


def read(path, expected=None):
    if not present(path):
        raise FileNotFoundError(path)
    raw = path.read_bytes()
    if expected is not None:
        require(sha(raw) == hex_id(expected), f"changed {path.name}")
    return parse_json(raw)


@lru_cache(maxsize=512)
def source_hash(revision, name):
    """Read immutable objects only, even in a partial clone."""
    import os

    hex_id(revision, 40)
    require(re.fullmatch(r"(scripts|tacloop)/(?:[a-zA-Z0-9_]+/)*[a-zA-Z0-9_]+[.](py|sh)", name),
            "unknown source path")
    return sha(subprocess.check_output(["git", "cat-file", "blob", f"{revision}:{name}"], cwd=ROOT,
                                       env=dict(os.environ, GIT_NO_LAZY_FETCH="1", GIT_OPTIONAL_LOCKS="0")))


def keyed(rows, fields):
    result = {}
    for row in rows:
        k = tuple(row[f] for f in fields)
        require(k not in result, f"duplicate {fields} {k}")
        result[k] = row
    return result


def model_spec(mode):
    if mode in CURRENT:
        return dict(parent_mode=mode.removesuffix("_CUR"), visual_sampling="current", spatial_rule="intact")
    return vars(ROUTES[mode]).copy()


def variant(mode):
    return dict(ablation_id=mode, **model_spec(mode))


def train_hash(mode, seed):
    current = mode in CURRENT
    run = TABLE if current else RUN
    key = dict(run_id=run, task=TASK, mode=mode, train_seed=seed)
    spec = variant(mode)
    if current:
        vision = mode == "V_CUR"
        spec = dict(ablation=mode, parent_mode=spec["parent_mode"], read_second="present",
                    instant=False, direct=False, invalid="masked_before_norm_and_after_gate",
                    injection="none" if vision else "in_query", tactile="none" if vision else "per_position")
    return digest([REGISTRIES[run]["protocol_sha256"], key, spec])


def route(mode, seed, scene=None):
    require(type(seed) is int and (mode, seed) in MODELS, "outside authorized model keys")
    row = dict(task=TASK, mode=mode, seed=seed, **model_spec(mode))
    if scene is not None:
        require(type(scene) is int and scene in SCENE, "outside authorized scenes")
        row.update(scene=scene, queue=SCENES[str(scene)])
    return row


def suffix(mode, seed, scene=None):
    route(mode, seed, scene)
    path = Path(TASK) / f"{mode}_s{seed}"
    return path if scene is None else path / str(scene)


def token(mode, seed, scene):
    return f"{mode}_s{seed}_{scene}"
