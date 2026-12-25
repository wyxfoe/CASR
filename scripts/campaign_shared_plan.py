"""UniVTAC development ledger. Historical records are never launchable keys."""
from __future__ import annotations

from pathlib import Path
import hashlib
import json
import re

from campaign_shared import HISTORY, JOBS, SCENES, config, digest, job_spec


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def write(path, data):
    with Path(path).open('x') as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.write('\n')


def read(path):
    return json.loads(Path(path).read_text())


def key(row):
    return tuple(row[k] for k in ("job_id", "mode", "schema", "train_seed", "scene"))


def jobs(root, revision):
    root = Path(root).resolve()
    if not re.fullmatch("uni_[0-9]{8}_[0-9]{6}", root.name):
        raise ValueError("unexpected run identifier")
    if not re.fullmatch("[0-9a-f]{40}", revision):
        raise ValueError("expected full git revision")
    train, evaluate = [], []
    for job, (mode, schema) in JOBS.items():
        cfg = config(job)
        template = dict(run_id=root.name, job_id=job, mode=mode, schema=schema,
                        indices=cfg["indices"], cond_dim=cfg["cond_dim"], variant=cfg["variant"],
                        train_seed=0, source_sha=revision, config_sha256=digest(cfg),
                        checkpoint_sha256=HISTORY.get(mode), status="pending")
        folder = root.joinpath(*job.split("_"))
        if schema in ("S2", "S3"):
            train.append(dict(template, scene=None, output_dir=str(folder/"train")))
        for scene in SCENES:
            evaluate.append(dict(template, scene=scene, output_dir=str(folder/"sim"/f"{scene}_{mode}")))
    return {"planning_revision":revision, "train":train, "evaluate":evaluate}


def validate_plan(root):
    previous = read(Path(root)/"orchestrator"/"plan.json")
    if digest(previous) != digest(jobs(root, previous["planning_revision"])):
        raise ValueError("changed campaign plan")
    return previous


def missing(plan, sealed):
    """Accept each complete outcome once, including failures. Return only pending jobs."""
    rows = {key(row): row for row in plan["evaluate"]}
    for item in sealed:
        row = rows.pop(key(item), None)
        if row is None or any(item[k] != row[k] for k in ("run_id", "config_sha256", "output_dir")):
            raise ValueError("duplicate or unplanned result")
        if type(item["success"]) is not bool or not re.fullmatch("[0-9a-f]{64}", item["receipt"]):
            raise ValueError("unsealed trial")
    return list(rows.values())


def spec_for(root, job, kind, revision):
    """Training does not require a checkpoint. Evaluations require an audited one."""
    plan = validate_plan(root)
    cfg = config(job)
    if not any(row["job_id"] == job for row in plan[kind]):
        raise ValueError("not a planned job")
    if kind == "train":
        return dict(cfg, run_id=root.name, source_sha=revision, config_sha256=digest(cfg),
                    checkpoint_sha256=None)
    ck = HISTORY.get(cfg["mode"])
    if ck is None:
        folder = root.joinpath(*job.split("_"))
        ck = read(folder/"train_verified.json")["checkpoint_sha256"]
        if sha(folder/"train"/"policy.pt") != ck:
            raise ValueError("changed checkpoint after verification")
    return job_spec(root.name, job, revision, ck)
