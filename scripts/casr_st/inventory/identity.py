"""Frozen semantic keys. Only the controller may create or authorize training jobs."""

from dataclasses import asdict, dataclass
from hashlib import sha256
from itertools import product
import json

from scripts.paper_nf.F.common import check as check_fields, require

ADAPTIVE = "adaptive_20261229_013742"
PAPER = "paper_nf_20261229_210100"
BASE = "c9a37c55810116ac5284dec0be8b436d319578cc"
INVENTORY_SOURCE = "1e4f1a84c12e04875e6d7d76fc7e97927d0b3d18"
TASK = "recog07"
SEEDS = ("0", "1", "2")
SCENES = {**{str(i): "T1" for i in range(9000, 9005)},
          **{str(i): "T2" for i in range(9100, 9115)}}
OLD = ("V", "D", "NF")
PARAMS = {"V": 23203977, "D": 24190218, "NF": 24124170}
PATHWAYS = {"V": "gh", "D": "a f gf gh z", "NF": "gh gq u z"}
LEGACY = (*OLD, "SS", "SD", "IS", "Full", "NH", "DPX", "POS")
CURRENT = ("V_CUR", "NF_CUR")
PAST = {"long": list(range(-31, 0, 2)), "short": list(range(-16, 0))}
TOUCH = list(range(-31, 1))
# scripts/recog07_freeze_train.py::REFERENCE_STATS, enforced by adaptive_bank.Bank.
NATIVE_STATS = {
    "cm": "295058cdb486467b9db3448a4fdedaab1b1c389c0e96b7a1a2f80976ef46d39f",
    "cs": "13265e52f4301051506ef4f7605c15f97f52ed4301448904c51b567e2b023bcc",
    "ym": "015e6293eeeabea7f83727f02e7c4dd6add4fbaad500643004e4d7649d231670",
    "ys": "c01cacdcb8b8df289b86feab61779878cc90c4f0f65f6a6d37f3a6ed040c37df",
}


def check(row, **expected):
    check_fields(row, tuple(row.get(k) for k in ("mode", "seed", "scene")), **expected)


def sha(data):
    return sha256(data).hexdigest()


def digest(data):
    """Canonical encoding used by the Adaptive training registration."""
    return sha((json.dumps(data, sort_keys=True, ensure_ascii=False,
                           indent=2, allow_nan=False) + "\n").encode())


@dataclass(frozen=True)
class Route:
    parent_mode: str
    visual_sampling: str
    spatial_rule: str


NEW = {
    "V_SPAVG": Route("V", "long", "avg"),
    "D_SPAVG": Route("D", "long", "avg"),
    "NF_SPAVG": Route("NF", "long", "avg"),
    "V_SHORT": Route("V", "short", "intact"),
    "NF_SHORT": Route("NF", "short", "intact"),
}
ROUTES = {**NEW, **{m: Route(m, "long", "intact") for m in OLD}}
MODEL_COLUMNS = ("task", "mode", "parent_mode", "visual_sampling", "spatial_rule", "train_seed")
EPISODE_COLUMNS = (*MODEL_COLUMNS, "scene_id", "queue")


def identity(mode, seed, scene=""):
    require(seed in SEEDS and mode in ROUTES and (scene == "" or scene in SCENES), "unknown key")
    row = dict(task=TASK, mode=mode, **asdict(ROUTES[mode]), train_seed=seed)
    if scene:
        row.update(scene_id=scene, queue=SCENES[scene])
    return row


def index(rows, fields, expected):
    by_key = {}
    for row in rows:
        key = tuple(row[f] for f in fields)
        require(key not in by_key, f"duplicate {fields} {key}")
        by_key[key] = row
    require(by_key.keys() == set(expected), f"missing or unexpected {fields}")
    return by_key


def expected():
    models = [identity(m, s) for s, m in product(SEEDS, NEW)]
    episodes = [identity(m, s, i) for i, s, m in product(SCENES, SEEDS, NEW)]
    require(len(set(ROUTES.values())) == 8 and len(models) == 15 and len(episodes) == 300,
            "invalid experiment grid")
    return {"expected_models.csv": models, "expected_episodes.csv": episodes}


def table3_pending():
    """Current re-reads present visual slots. It has no Long or Short identity."""
    for mode, seed, scene in product(CURRENT, SEEDS, ("", *SCENES)):
        yield dict(kind="episode" if scene else "model", task=TASK, mode=mode,
                   parent_mode=mode.removesuffix("_CUR"), train_seed=seed, scene_id=scene,
                   queue=SCENES.get(scene, ""), status="pending_table3")
