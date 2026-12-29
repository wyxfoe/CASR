"""Per-key records for interrupted work, quarantined replies, validated captures and explicit retries."""
from __future__ import annotations

from scripts.adaptive_plan import encoded, read, require, sha
from .common import ENVIRONMENT, REVISION, arrays, checked_output, compare, fingerprint, match, publish, sealed, write_rows
from .queue import check_request, read_audit, source_id
from .trace import export, reconstruct


def put(path, obj):
    with path.open("xb") as f:
        f.write(encoded(obj))


def prior(journal, job, packet):
    parent = journal / "jobs" / job["job_id"]
    if not parent.exists():
        return None, "unattempted"
    attempts = sorted(parent.iterdir())
    require([d.name for d in attempts] == [f"{i+1:04d}" for i in range(len(attempts))], "attempt sequence")
    for i, folder in enumerate(attempts):
        start = read(folder / "start.json")
        require(start["job"] == job and start["packet_sha256"] == packet, "attempt identity mismatch")
        status = "interrupted"
        if (folder / "result.json").exists():
            result = read(folder / "result.json")
            require(result["start_sha256"] == sha(folder / "start.json"), "changed attempt provenance")
            status = result["status"]
            require(status in ("complete", "infrastructure", "failed_validation"), "unexpected status")
            if status == "complete":
                require(sha(folder / "raw.npz") == result["raw_sha256"] and
                        result["response"]["exact"] is True, "invalid successful attempt")
        require(i == len(attempts) - 1 or status in ("infrastructure", "interrupted"), "retry violation")
    return (attempts[-1], status) if attempts else (None, "unattempted")


def permit(journal, job, packet, retry_reason=None):
    folder, status = prior(journal, job, packet)
    require(status in ("unattempted", "interrupted", "infrastructure"), "completed or quarantined job")
    if status == "unattempted":
        require(retry_reason is None, "retry applies only to failed keys")
    else:
        require(isinstance(retry_reason, str) and retry_reason.strip() and not (folder / "raw.npz").exists(),
                "inspect interruption or saved data before any explicit infrastructure retry")
    return 1 if folder is None else int(folder.name) + 1


def validate(raw, job, packed):
    response = compare(raw, packed, job)
    require(response["exact"], "native reply mismatch")
    _, checks = reconstruct(raw, job["replay_mode"], 16)
    return response, {k: max(row[k] for row in checks) for k in ("max_abs", "max_bound_fraction")}


def write_prediction(root, job, raw, packet, digest):
    import numpy as np

    target = root / "02_inputs/cross" / job["job_id"]
    if target.exists():
        meta = sealed(target, "metadata.json")
        require(meta["attention_sha256"] == digest and meta["packet_sha256"] == packet
                and meta["job"] == job, "different stored cross prediction")
        return
    with publish(target, dict(job=job, packet_sha256=packet, attention_sha256=digest, executed=False)) as work:
        np.savez(work / "prediction.npz", target=raw["target"], noise=raw["noise"], gates=raw["gates"])
        write_rows(work / "prediction.csv", [dict(position=p, channel=c, prediction=float(x))
                                            for (p, c), x in np.ndenumerate(raw["target"])])


def ingest(args, entries, jobs):
    """Import after worker exit. Resume after an interrupted CPU export without another model call."""
    sources, _ = read_audit(args.root)
    for entry in entries:
        jid, packet = entry["job_id"], entry["packet_sha256"]
        job = jobs[jid]
        attempt, state = prior(args.journal, job, packet)
        interrupted = state == "interrupted" and (attempt / "raw.npz").is_file()
        if state != "complete" and not interrupted:
            continue
        require(entry["input_ready"], "completed without original input")
        start = read(attempt / "start.json")
        require(start["revision"] == REVISION and start["environment"] == ENVIRONMENT and
                start["model_sha256"] == job["replay_checkpoint_sha256"], "different capture environment")
        key, t = job["archive_key"], job["request_t"]
        packed, info = check_request(args.inputs, job, match(sources, archive_key=key, request_t=t))
        raw = arrays(attempt / "raw.npz")
        reply = arrays(attempt / "response.npz")
        require(set(reply) == {"noise", "target", "gates"} and
                all(fingerprint(raw[k]) == fingerprint(v) for k, v in reply.items()) and
                read(attempt / "invoked.json")["job_id"] == jid, "recorded call or response mismatch")
        response, sdpa = validate(raw, job, packed)
        if interrupted:
            put(attempt / "result.json", dict(status="complete", response=response, sdpa=sdpa,
                start_sha256=sha(attempt / "start.json"), raw_sha256=sha(attempt / "raw.npz"),
                invocation_recorded=True, recovered_from_saved_raw=True))
        result = read(attempt / "result.json")
        require(response == result["response"], "stale response audit")
        source = None
        if job["role"] == "cross":
            sid = source_id(job)
            source = checked_output(args.root / "03_attention" / sid, jobs[sid])
            expected = (start["probe6_card_sha256"] if source["origin"] == "cache"
                        else source["provenance"]["card_sha256"])
            require(expected and expected == start["card_sha256"], "different source device")
        target = args.root / "03_attention" / jid
        provenance = dict(source="native.Worker.plan", attempt=int(attempt.name),
                          result_sha256=sha(attempt / "result.json"), packet_sha256=packet,
                          card_sha256=start["card_sha256"], capture_sha256=start["capture_sha256"],
                          raw_sha256=result["raw_sha256"], probe6_card_sha256=start["probe6_card_sha256"])
        if target.exists():
            meta = checked_output(target, job)
            require(meta["origin"] == "forward" and meta["provenance"] == provenance,
                    "conflicting completed result")
        else:
            export(target, job, raw, packed, info["input_sha256"], provenance, origin="forward", n=16,
                   self_metadata=source, originals={"capture_result.json": attempt / "result.json"})
        if job["role"] == "cross":
            write_prediction(args.root, job, raw, packet, sha(target / "metadata.json"))
