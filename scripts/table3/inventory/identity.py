"""Semantic keys from the audited adaptive_v1 factory, readout and input paths."""

import hashlib
import json
from dataclasses import dataclass

ADAPTIVE = "adaptive_20261229_013742"
PAPER = "paper_nf_20261229_210100"
BASE = "c9a37c55810116ac5284dec0be8b436d319578cc"
TASK = "recog07"
SEEDS = ("0", "1", "2")
SCENES = {**{str(i): "T1" for i in range(9000, 9005)},
          **{str(i): "T2" for i in range(9100, 9115)}}
OLD = ("V", "NF")
PARAMS = {"V": 23203977, "NF": 24124170}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check(row, **expected):
    """Compare without coercing missing fields, unknown outcomes or booleans."""
    for field, value in expected.items():
        got = row.get(field)
        if type(got) is not type(value) or got != value:
            raise ValueError(f"inconsistent {field} for {row.get('mode', '')} "
                             f"{row.get('seed', '')} {row.get('scene', '')}")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def digest(data):
    # Same canonical JSON as the sealed training manifest.
    return sha((json.dumps(data, sort_keys=True, ensure_ascii=False,
                           indent=2, allow_nan=False) + "\n").encode())


@dataclass(frozen=True)
class Route:
    parent: str
    second_visual: str
    touch_read: str
    fusion: str
    direct: bool = False
    gates: str = "dynamic_per_action"


PAST, CURRENT = "strict_past_64", "present_before_pool_64"
SLOT, SHARED = "attention(X_i,Z)", "broadcast(attention(mean_i(X_i),Z))"
PRE, POST = "R(X+gq*U)", "R(X)+gq*U"
ROUTES = {
    "V_CUR": Route("V", CURRENT, "none", "R(X)"),
    "V": Route("V", PAST, "none", "R(X)"),
    "NF_CUR": Route("NF", CURRENT, SLOT, PRE),
    "NF_SHARED": Route("NF", PAST, SHARED, PRE),
    "NF_POST": Route("NF", PAST, SLOT, POST),
    "NF": Route("NF", PAST, SLOT, PRE),
}
# SS/SD share a projection across paths at each position. NH and DPX retain F.
# See 44fef51 scripts/adaptive_policy.py::velocity and AdaptiveReadout.forward.
LEGACY = {
    "V": ROUTES["V"], "NF": ROUTES["NF"],
    "D": Route("D", PAST, "none", "R(X)", True),
    "SS": Route("Full", PAST, "U_i=A_i", PRE, True, "static"),
    "SD": Route("Full", PAST, "U_i=A_i", PRE, True),
    "IS": Route("Full", PAST, SLOT, PRE, True, "static"),
    "Full": Route("Full", PAST, SLOT, PRE, True),
    "NH": Route("Full", CURRENT, SLOT, PRE, True),
    "DPX": Route("Full", PAST, SLOT, POST, True),
    "POS": Route("Full", PAST, SLOT, PRE, True, "fixed_position"),
}


def canonical(route):
    """Only a reviewed execution path may supply a row, regardless of its ID."""
    return next((key for key, definition in ROUTES.items() if route == definition), None)


def index(rows, fields, expected):
    result = {}
    for row in rows:
        key = tuple(row[f] for f in fields)
        require(key not in result, f"duplicate {fields} {key}")
        result[key] = row
    require(result.keys() == set(expected), f"missing or unexpected {fields}")
    return result
