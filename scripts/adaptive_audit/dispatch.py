"""Cross-check coordinator books without following any path named in a dispatch."""
from __future__ import annotations

import hashlib

from .core import TM, check, is_hash, local, matches, parse


def control_file(path):
    data = local(path).read_bytes()
    return parse(data), hashlib.sha256(data).hexdigest()


def verify_control(control, row, index, folder):
    """Keep grants, receipts, reviewed retries and local archive completion separate."""
    label = "T" if row["task"] == TM else "U"
    book = f"{label}_{index:03d}"
    row.update(book=book, control_received=False, grants=0, infrastructure_reviews=[])
    expected = {k: row[k] for k in ("task", "mode", "seed", "scene")}
    grant = None
    for attempt in range(1, 4):
        path = control/"grants"/f"{book}_{attempt}.json"
        if not path.is_file():
            continue
        check(attempt == row["grants"]+1, "nonconsecutive attempts")
        if attempt > 1:
            review, h = control_file(control/"infra"/f"{book}_{attempt-1}.json")
            check(review["no_official_outcome"] is True and review["archive"] and review["cause"],
                  "retry without reviewed infrastructure evidence")
            row["infrastructure_reviews"].append(h)
        grant, row["grant_sha256"] = control_file(path)
        matches(grant, dict(**expected, attempt=attempt, run_id=control.parent.name,
                            config_hash=row["config_hash"]), "control grant")
        check(is_hash(grant["checkpoint_sha256"]) and grant["revision"], "missing dispatch identity")
        row["grants"] = attempt
    receipt = control/"receipts"/f"{book}.json"
    data = None
    if receipt.is_file():
        data, row["control_sha256"] = control_file(receipt)
        matches(data, expected, "coordinator key")
        check(data.get("ok", True) is True and type(data["success"]) is bool
              and type(data["steps"]) is int and data["steps"] > 0, "missing coordinator verdict")
        row.update(control_received=True, executed=True, control_success=data["success"],
                   control_steps=data["steps"], control_reason=data["reason"])
        if row["task"] == TM:
            matches(data, dict(archive_complete=True, official_valid=True), "coordinator seal")
        if grant:
            matches(data, {k: grant[k] for k in ("revision", "checkpoint_sha256", "out")}, "control receipt")
        if row.get("official_success") is not None:
            matches(data, dict(success=row["official_success"], steps=row["steps"], reason=row["reason"]),
                    "coordinator vs native")
        else:
            row.update(official_success=data["success"], steps=data["steps"], reason=data["reason"])
        if not row["completed"]:
            row.update(status="partial", issue="awaiting local completion receipt")
    if not row["completed"]:
        if grant and not row["executed"] and row["status"] == "missing":
            row.update(status="partial", issue="granted, no local execution evidence")
        return
    done, receipt_hash = control_file(folder/"completed.json")
    if data:
        matches(data, done, "control vs local receipt")
        if "completed_sha256" in data:
            check(data["completed_sha256"] == receipt_hash, "central archive digest")
    if grant:
        matches(done, {k: grant[k] for k in ("revision", "checkpoint_sha256")}, "grant vs completion")
    dispatched = done.get("dispatched")
    if dispatched:
        matches(dispatched, dict(attempt=row["grants"] or 1, config_hash=row["config_hash"],
                                 run_id=control.parent.name), "attempt identity")
