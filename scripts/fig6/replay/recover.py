"""Review the frozen ledger on CPU. Execution is explicit and requires an existing exclusive grant."""
from __future__ import annotations

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import subprocess
import time

from scripts.adaptive_plan import authorize, read, require, sha
from .common import (BANK, FROZEN_PLAN, REVISION, RUN, TASK, checked_output, cpu_only, csv_rows, frozen,
                     identity, match, sealed, verify_code)
from .journal import ingest, permit, prior, put
from .lease import card_hash, grant_ok, lock, probe6_card, reserve
from .queue import read_audit, select, source_id


def review(args):
    """Revalidate packets and all cache entries. Only allow monotonic completion since the ledger."""
    cpu_only()
    fixed = frozen(args.reference)
    jobs = {r["job_id"]: identity(r) for r in fixed["replay_jobs"]}
    status = sealed(args.ledger, "metadata.json")
    rows = csv_rows(args.ledger / "jobs.csv")
    require(status["audit_sha256"] == sha(args.root / "06_data/replay_audit/metadata.json")
            and len(rows) == len(jobs) == 78, "ledger or audit mismatch")
    actual, _ = select(args.root, args.inputs, args.reference)
    for old, row in zip(rows, actual, strict=True):
        jid = row["job_id"]
        require(all(old[k] == str(v) for k, v in jobs[jid].items()) and
                all(old[k] == str(row[k]) for k in ("source_job_id", "input_ready", "missing_input",
                    "packet_sha256", "source_receipt_sha256", "input_manifest_sha256")) and
                (old["status"] == row["status"] or row["status"] == "complete" or
                 (old["status"] == "awaiting_source" and row["status"] == "awaiting_h200")) and
                (not old["stored_full_metadata_sha256"] or
                 old["stored_full_metadata_sha256"] == row["stored_full_metadata_sha256"]), "stale ledger " + jid)
    return actual, jobs


def summary(args, entries, jobs):
    tally, states = Counter(), {}
    for row in entries:
        jid = row["job_id"]
        _, state = prior(args.journal, jobs[jid], row["packet_sha256"])
        if state == "unattempted":
            state = row["status"]
        elif state == "complete" and row["status"] != "complete":
            state = "ready_for_cpu_import"
        tally[state] += 1
        states[jid] = state
    print(json.dumps(dict(counts=tally, jobs=states), indent=2))


def choose(args, entries, jobs, grant):
    """The grant is an allowlist. Order comes from frozen identities and dependencies."""
    assigned, retries = grant["jobs"], grant.get("retry", {})
    require(isinstance(assigned, list) and assigned and len(set(assigned)) == len(assigned)
            and set(assigned) <= jobs.keys() and retries.keys() <= set(assigned), "invalid job allowlist")
    by_id = {r["job_id"]: r for r in entries}
    selected, completed = [], []
    original = None
    for row in entries:
        jid = row["job_id"]
        if jid not in assigned:
            continue
        job = jobs[jid]
        require(row["input_ready"] and row["status"] != "complete", "blocked or already complete " + jid)
        permit(args.journal, job, row["packet_sha256"], retries.get(jid))
        if job["role"] == "cross":
            sid = source_id(job)
            if by_id[sid]["status"] == "complete":
                source = checked_output(args.root / "03_attention" / sid, jobs[sid])
                if source["origin"] == "cache":
                    original = probe6_card(args.run.parent)
                    expected = original
                else:
                    expected = source["provenance"]["card_sha256"]
                require(expected == card_hash(grant["uuid"]), "cross requires the source H200 " + jid)
                completed.append(sid)
            else:
                require(sid in assigned, "source must validate first " + jid)
        selected.append(dict(job_id=jid, packet_sha256=row["packet_sha256"]))
    require(len(selected) == len(assigned), "missing job")
    return dict(selected=selected, sources=completed, probe6_card_sha256=original)


def verify_files(args, selected, jobs):
    """Before acquiring the physical lock, rehash each selected original model file once."""
    run = args.run
    require(run.name == RUN and sha(run / "control/frozen.json") == FROZEN_PLAN, "deployment plan")
    verify_code(run / "src" / REVISION)
    cache = run / "cache" / TASK
    bank = read(cache / "complete.json")
    require(sha(cache / "complete.json") == BANK and sha(cache / "sensor.pt") == bank["sensor_sha256"],
            "deployment bank")
    _, models = read_audit(args.root)
    digests = {}
    for row in selected:
        job = jobs[row["job_id"]]
        mode, seed = job["replay_mode"], job["train_seed"]
        authorize(run, TASK, mode, seed, job["scene"])
        name = f"{mode}_s{seed}"
        if name in digests:
            continue
        model = match(models, mode=mode, seed=seed)
        folder = run / "train" / TASK / name
        digest = sha(folder / "model.pt")
        require(model["config_hash"] == authorize(run, TASK, mode, seed)["config_hash"] and
                model["checkpoint_sha256"] == job["replay_checkpoint_sha256"] == digest and
                model["training_receipt_sha256"] == sha(folder / "completed.json") and
                model["manifest_sha256"] == sha(folder / "manifest.json") and
                model["deploy_sha256"] == sha(run / "control" / f"deploy_{TASK}_{name}.json"),
                "wrong physical model or receipt " + name)
        digests[name] = digest
    return digests


def launch(args, entries, jobs):
    require(args.run and args.grant, "execution requires the original run and an exclusive allocation")
    digest = sha(args.ledger / "metadata.json")
    grant = read(args.grant)
    grant_ok(grant, digest)
    prepared = choose(args, entries, jobs, grant)
    models = verify_files(args, prepared["selected"], jobs)
    base = args.run.parent
    interpreter = base / "worker/bin/python"
    src = args.run / "src" / REVISION
    app = Path(__file__).resolve().parents[3]
    require(interpreter.is_file() and (base / "jepa").is_dir(), "missing original worker environment")
    batch = args.journal / "batches" / str(time.time_ns())
    batch.mkdir(mode=0o700, parents=True)
    paths = {k: str(getattr(args, k)) for k in ("grant", "journal", "inputs", "root", "reference", "run")}
    path = batch / "plan.json"
    put(path, dict(paths, **prepared, models=models, grant_sha256=sha(args.grant), ledger_sha256=digest))
    cache = batch / "cache"
    cache.mkdir()
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(map(str, (src / "scripts", src, app))),
               PYTHONDONTWRITEBYTECODE="1", PYTHONNOUSERSITE="1", PIP_NO_INDEX="1", HF_HUB_OFFLINE="1",
               TRANSFORMERS_OFFLINE="1", CUDA_VISIBLE_DEVICES=grant["uuid"], CASR_GIT_REVISION=REVISION,
               TACLOOP_JEPA_DIR=str(base / "jepa"), TMPDIR=str(batch), XDG_CACHE_HOME=str(cache),
               TRITON_CACHE_DIR=str(cache / "triton"), CUDA_CACHE_PATH=str(cache / "cuda"),
               OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1",
               FIG6_PRIVATE_PLAN=str(path), FIG6_PLAN_SHA256=sha(path))
    with reserve(base, grant, digest) as (fd, used):
        env["FIG6_LOCK_FD"] = str(fd)
        put(batch / "start.json", dict(epoch_ns=time.time_ns(), memory_mib=used, plan_sha256=sha(path)))
        with (batch / "worker.log").open("xb") as log:
            child = subprocess.run([str(interpreter), "-m", "scripts.fig6.replay.capture"],
                                   cwd=src, env=env, pass_fds=(fd,), stdout=log, stderr=subprocess.STDOUT)
    put(batch / "exit.json", dict(epoch_ns=time.time_ns(), returncode=child.returncode,
                                   log_sha256=sha(batch / "worker.log"), worker_exited=True))
    ingest(args, entries, jobs)
    require(child.returncode == 0, "worker stopped, check private batch and per-job records")


def main():
    cpu_only()
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "reference", "inputs", "ledger", "journal", "run", "grant"):
        parser.add_argument("--" + arg, type=lambda p: Path(p).resolve(), required=arg not in ("run", "grant"))
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--execute", action="store_true")
    actions.add_argument("--import-completed", action="store_true")
    args = parser.parse_args()
    if not args.execute and not args.import_completed:
        summary(args, *review(args))
        return
    os.umask(0o077)
    require(all(not args.journal.is_relative_to(p) for p in
                (args.root, args.reference, args.inputs, args.run) if p), "use a separate private journal")
    args.journal.mkdir(parents=True, exist_ok=True)
    with lock(args.journal / "session.lock"):
        entries, jobs = review(args)
        if args.execute:
            launch(args, entries, jobs)
        else:
            ingest(args, entries, jobs)
        summary(args, *review(args))


if __name__ == "__main__":
    main()
