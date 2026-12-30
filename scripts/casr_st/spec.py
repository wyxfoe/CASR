"""Batch-local optical contracts. Never registers a new adaptive readout."""
import os
from pathlib import Path

TASK = "recog07"
DIRECT_TEMPORAL = os.environ.get("CASR_DIRECT_TEMPORAL") == "1"
if DIRECT_TEMPORAL:
    # Supplement jobs are authorized by their own signed plan. Keep legacy
    # ablations out of that plan and exclude these two from all older plans.
    PARENT = {"D_SHORT": "D", "D_CUR": "D"}
    SAMPLING = {"D_SHORT": "short", "D_CUR": "current"}
else:
    PARENT = {"V_SPAVG": "V", "D_SPAVG": "D", "NF_SPAVG": "NF", "V_SHORT": "V", "NF_SHORT": "NF"}
    SAMPLING = {m: ("short" if m.endswith("_SHORT") else "long") for m in PARENT}
SPATIAL = {m: ("avg" if m.endswith("_SPAVG") else "intact") for m in PARENT}
PARAMETERS = {"V": 23203977, "D": 24190218, "NF": 24124170}
SCENES = (*range(9000, 9005), *range(9100, 9115))
ORDER = (*PARAMETERS, *PARENT)


def parent(mode):
    return PARENT.get(mode, mode)


def current_only(mode):
    return mode == "NH" or SAMPLING.get(mode) == "current"


def cache_root(run, mode):
    return Path(run) / ("short/cache" if SAMPLING.get(mode) == "short" else "cache")


def config(mode):
    return dict(ablation_id=mode, parent_mode=PARENT[mode], visual_sampling=SAMPLING[mode],
                spatial_rule=SPATIAL[mode])


def check_identity(mode, item):
    if mode not in PARENT or not isinstance(item, dict) or config(mode) != item:
        raise ValueError(f"wrong input contract for {mode}")
    return item
