"""Frozen UniVTAC development campaign contract. Never changes legacy defaults."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re

SCENES = (8800, 8801, 8802, 8803, 8804)
FINGER = (15, 23, 31)
ORDER = "9bea9bed4bcd1526bf3c736377a5d40ebf546b751edf6ca5285201d0ec781acf"
HISTORY = {
    "parallel": "3c1921004648fcc567474b0240e692dd7ec6530e3dc2ae3fb51a6b0003d54a3d",
    "query": "83689bb8500fb675cbe0524cdbc1713286a0826df55ae079eefa4a1a298d57f4",
    "hybrid": "654bf88fc605d74a50f314265b5311e1e099094b6741684f0614e944e5922243",
}
JOBS = {**{"a_" + mode: (mode, "S1") for mode in HISTORY},
        "b_s2": ("vision", "S2"), "b_s3": ("vision", "S3")}


def indices(schema):
    """Ordered zero-based columns of the raw current + lag 1/4/8 vector."""
    if schema in ("S0", "S1"):
        return tuple(range(32))
    if schema == "S2":
        return tuple(i for i in range(32) if i not in FINGER)
    if schema == "S3":
        return tuple(range(8))
    raise ValueError(f"unsupported state schema {schema}")


def select_condition(raw, schema):
    """Select BEFORE fitting or applying statistics. Accept ndarray or torch.Tensor."""
    if not raw.ndim or raw.shape[-1] != 32:
        raise ValueError("expected raw 32-dimensional conditions")
    columns = indices(schema)
    return raw if len(columns) == 32 else raw[..., list(columns)]


def standardize(raw, norm, schema):
    """Model-side torch path for a single request. Only S1 uses the original rule."""
    c = select_condition(raw, schema)
    if c.ndim != 2 or c.shape[0] != 1 or any(norm[k].shape != (c.shape[1],) for k in ("cm", "cs")):
        raise ValueError("request/normalization width mismatch")
    if schema == "S1":
        from fm_vision_probe import controlled
        return controlled(c, norm, "physical_zero")
    return (c - norm["cm"]) / norm["cs"]


def config(job_id):
    mode, schema = JOBS[job_id]
    cols = list(indices(schema))
    return dict(job_id=job_id, task="grasp_classify", mode=mode, schema=schema,
                variant="physical_zero" if schema == "S1" else "native",
                indices=cols, cond_dim=len(cols), train_seed=0, scenes=list(SCENES),
                horizon=16, prefix=8, control_hz=60, midpoint=10, limit=300,
                steps=8000, batch=128, order=ORDER)


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def job_spec(run_id, job_id, source_sha, checkpoint_sha256=None):
    """Source is the deployed git commit. Config hash excludes revision and weight."""
    cfg = config(job_id)
    if not re.fullmatch(r"[a-z0-9_]+", run_id) or not re.fullmatch("[0-9a-f]{40}", source_sha):
        raise ValueError("invalid batch or source revision")
    if cfg["schema"] == "S1":
        expected = HISTORY[cfg["mode"]]
        if checkpoint_sha256 not in (None, expected):
            raise ValueError("unexpected historical checkpoint")
        checkpoint_sha256 = expected
    if not re.fullmatch("[0-9a-f]{64}", checkpoint_sha256 or ""):
        raise ValueError("validated checkpoint hash required for evaluation")
    return dict(**cfg, run_id=run_id, source_sha=source_sha, config_sha256=digest(cfg),
                checkpoint_sha256=checkpoint_sha256)


def read_job(path):
    spec = json.loads(Path(path).read_text())
    expected = job_spec(spec["run_id"], spec["job_id"], spec["source_sha"], spec["checkpoint_sha256"])
    if digest(spec) != digest(expected):
        raise ValueError("job does not match the frozen campaign contract")
    return expected
