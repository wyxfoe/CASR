"""Import two full E traces and independently audit the available natural-prefix captures."""
from __future__ import annotations

import argparse
import csv
import gzip
import json
from pathlib import Path

import numpy as np

from scripts.adaptive_plan import require, sha
from scripts.paper_nf.E import attention as legacy
from scripts.paper_nf.E.evidence import verified, SELECTION
from .common import (BANK, ENVIRONMENT, OUTPUTS, REVISION, RUN, TASK, arrays, checked_output, cpu_only,
                     csv_rows, fingerprint, frozen, identity, match, packet_for, sealed, sha_list,
                     validate_reply)
from .trace import export, SHORT, reconstruct

PROBE = "01fe40b2ee3a5a5fed5da35889aac0814b135b1b139946e5406f0528e78f3089"
CAPTURE = "355f73b829e6a357745e7e06cd52e4d9e684f49f15b9b097077bcd8632697829"
TRACE = "773eb144be48ee94376bab657d33a5cea38ed25b9bf3f4b80561c0ac85ba1efe"
SCHEDULE = "a055fc97db0b9ed81b9a31c8d935a883f3a103a14b29aca4a6fea7b1b3fb5912"
TRANSFER = "d295e675ed4bab4a3c43ee1f2afa2af1319fa85c"
FULL = {("T_353", 52), ("T_285", 52)}


def check_source(job, src, model, packet, capture, record, file):
    t = job["request_t"]
    common = dict(task=TASK, mode=job["source_mode"], seed=job["train_seed"], scene=job["scene"],
                  key=job["archive_key"], run=RUN, revision=REVISION, steps=int(src["steps"]),
                  archive_sha256=src["archive_sha256"], receipt_sha256=src["receipt_sha256"],
                  checkpoint_sha256=src["checkpoint_sha256"], config_hash=src["config_hash"],
                  deploy_sha256=model["deploy_sha256"], train_receipt_sha256=model["training_receipt_sha256"],
                  cache_sha256=BANK)
    require(job["role"] == "self" and job["replay_checkpoint_sha256"] == model["checkpoint_sha256"]
            == common["checkpoint_sha256"] and all(m[k] == v for m in (packet, capture) for k, v in common.items())
            and all(capture[k] == v for k, v in ENVIRONMENT.items()), "incompatible model or request")
    require(file.name == f"t{t:03d}.npz" and sha(file) == packet["files"][file.name] and
            record["executed"] == 4 and record["history"] == list(range(t - 31, t, 2)) and
            record["touch"] == list(range(t - 31, t + 1)) and record["t"] == t, "incorrect request window")
    data = arrays(file)
    packet_for(job["replay_mode"], data, record["inputs"])
    validate_reply(data, job["source_mode"])
    require(set(data) == set(record["inputs"]) | set(OUTPUTS) and
            set(record["inputs"]) == {"rgb", "state", "length"} | ({"touch"} if job["source_mode"] == "NF" else set())
            and all(fingerprint(data[k]) == v == src[k + "_sha256"]
                    for k, v in {**record["inputs"], **record["outputs"]}.items())
            and set(record["outputs"]) == set(OUTPUTS), "cache input/response does not match plans")
    return {k: data[k] for k in OUTPUTS}


def original_manifests(packets, trace):
    return {"packet_manifest.json": packets / "manifest.json", "capture_manifest.json": trace / "manifest.json"}


def compare_heads(root, job, raw, weights):
    path = root / "E/heads"
    meta = sealed(path)
    require(sha(path / "manifest.json") == "4d850c1579d0e6ebba060aeea76f2aac97919cfdbb54302508319c4064fb889d"
            and meta["selection_sha256"] == SELECTION, "original per-head cache manifest")
    values = {k: np.empty_like(v) for k, v in weights.items()}
    seen = set()
    with gzip.open(path / "heads.csv.gz", "rt") as stream:
        for row in csv.DictReader(stream):
            if row["key"] != job["archive_key"] or int(row["request_t"]) != job["request_t"]:
                continue
            index = tuple(int(row[k]) for k in ("call", "head", "action"))
            require(index not in seen and min(index) >= 0 and raw["tau"][index[0]] == float(row["tau"]),
                    "duplicate or wrong per-head call")
            seen.add(index)
            for name, v in values.items():
                v[index] = [float(row[f"{name}_{j}"]) for j in range(v.shape[-1])]
    require(len(seen) == 20 * 8 * 16, "missing per-head cache rows")
    delta = max(float(abs(values[k] - w).max()) for k, w in weights.items())
    require(delta < 1e-12, "archived per-head cache mismatch")
    return delta


def full_case(args, job, src, model):
    root = args.paper
    name = "t052.npz"
    packets = root / "E/probe/packets" / str(job["scene"])
    trace = root / "M/projections" / str(job["scene"])
    require((trace.parent / "READY").is_file() and
            sha(root / "E/probe/scripts/paper_nf/E/probe.py") == PROBE and
            sha(Path(legacy.__file__).with_name("probe.py")) == PROBE, "original probe revision")
    packet = verified(packets, "NF packets")
    cap = verified(trace, "NF projections")
    require(cap["packets_sha256"] == sha(packets / "manifest.json") and cap["probe_sha256"] == PROBE
            and all(cap[k] == v for k, v in packet.items() if k not in ("kind", "files")), "packet linkage")
    sources = root / "E/tables/sources.csv"
    require(sha(sources) == "4bc9be55bdf34c7ce700a347a0500485e56b03f5b4095765dc89913fcc2325a7",
            "frozen projection sources")
    row = match(csv_rows(sources), key=job["archive_key"], request_t=job["request_t"])
    (record,) = (r for r in cap["requests"] if r["t"] == job["request_t"])
    require(row["projection_sha256"] == cap["files"][name] and
            row["packet_manifest_sha256"] == cap["packets_sha256"] and
            all(row[k + "_sha256"] == v for k, v in {**record["inputs"], **record["outputs"]}.items()),
            "different E projection or evidence hash")
    expected = check_source(job, src, model, packet, cap, record, packets / name)
    raw = arrays(trace / name)
    # Preserve E's original validation, including all observer wiring checks.
    w, _ = legacy.reconstruct(raw, record, expected)
    delta = compare_heads(root, job, raw, w)
    # E kept exact byte-checked noise and predictions in the packet, not the trace.
    raw.update(noise=expected["noise"], target=expected["target"])
    again, _ = reconstruct(raw, "NF", 16)
    require(all(np.array_equal(w[k], again[v]) for k, v in SHORT.items()), "different E reconstruction")
    provenance = dict(source="paper_nf/E", probe_sha256=PROBE, selection_sha256=SELECTION,
                      projection_sha256=sha(trace / name), packet_sha256=sha(packets / name),
                      prior_response_check="probe.required_bitwise_before_publish",
                      noise_target_storage="archived packet", prior_head_max_error=delta)
    original = original_manifests(packets, trace)
    original["projections.npz"] = trace / name
    return raw, expected, record["inputs"], provenance, original, None


def compact_case(args, job, src, model, schedule):
    root = args.compact
    key, t = job["archive_key"], job["request_t"]
    path = root / "M/nat_transfer" / key
    trace = root / "M/captured" / key / f"t{t:03d}"
    packet, cap = sealed(path), sealed(trace)
    r = match(schedule, key=key, t=t)
    (record,) = (row for row in packet["requests"] if row["t"] == t)
    require(packet["kind"] == "natural_packets" and cap["kind"] == "natural_capture"
            and cap["packets_sha256"] == sha(path / "manifest.json") and cap["request"] == record
            and cap["capture_sha256"] == CAPTURE and cap["trace_sha256"] == TRACE
            and cap["status"] == "exact" and cap["actual_sha256"] == record["outputs"]
            and all(cap["differences"][k]["exact"] and cap["differences"][k]["max_abs"] == 0
                    for k in OUTPUTS)
            and all(cap[k] == packet[k] == v for k, v in
                    dict(schedule_sha256=SCHEDULE, queue=src["queue"], trajectory_sha256=src["trajectory_sha256"],
                         train_config_hash=model["config_hash"]).items())
            and r["source"] == "natural_replay" and r["events"] == record["events"]
            and r["archive_sha256"] == src["archive_sha256"] and r["receipt_sha256"] == src["receipt_sha256"]
            and r["checkpoint_sha256"] == job["replay_checkpoint_sha256"]
            and r["history_source_indices"] == "|".join(map(str, record["history"]))
            and set(cap["files"]) == {"trace.npz", "attention.npz"}, "natural capture provenance")
    expected = check_source(job, src, model, packet, cap, record, path / f"t{t:03d}.npz")
    raw = arrays(trace / "trace.npz")
    maps = arrays(trace / "attention.npz")
    provenance = dict(source="casr_st/natural", schedule_sha256=SCHEDULE, capture_sha256=CAPTURE,
                      collector_revision=TRANSFER, trace_code_sha256=TRACE,
                      packet_sha256=packet["files"][f"t{t:03d}.npz"], kv_storage="broadcast identical calls",
                      noise_target_storage="native response")
    originals = original_manifests(path, trace)
    originals.update({name: trace / name for name in cap["files"]})
    return raw, expected, record["inputs"], provenance, originals, maps


def verify_schedule(root):
    d = root / "D/schedule01"
    for name, digest in sha_list(d / "SHA256SUMS", SCHEDULE).items():
        require(sha(d / name) == digest, "partial capture schedule " + name)
    code = root / "control/packages" / TRANSFER / "scripts/casr_st/features/natural"
    require((d / "READY").read_text().strip() == SCHEDULE + "  SHA256SUMS"
            and sha(code / "capture.py") == CAPTURE and sha(code / "trace.py") == TRACE, "capture code")
    return csv_rows(d / "replay_requests.csv")


def collect(args):
    cpu_only()
    folder = args.out / "06_data/replay_audit"
    sealed(folder, "metadata.json")
    models = csv_rows(folder / "models.csv")
    records = csv_rows(folder / "source_requests.csv")
    fixed = frozen(args.reference)
    jobs = [identity(r) for r in fixed["replay_jobs"] if r["role"] == "self"]
    jobs.sort(key=lambda x: ((x["archive_key"], x["request_t"]) not in FULL, x["archive_key"], x["request_t"]))
    schedule = verify_schedule(args.compact) if args.compact else None
    failures = []
    for job in jobs:
        key, t = job["archive_key"], job["request_t"]
        full = (key, t) in FULL
        if not full and (not schedule or not (args.compact / "M/captured" / key / f"t{t:03d}/READY").is_file()):
            continue
        if full and not args.paper:
            continue
        destination = args.out / "03_attention"
        if not full:
            destination /= "partial"
        destination /= job["job_id"]
        try:
            if destination.exists():
                checked_output(destination, job, complete=full)
                continue
            src = match(records, archive_key=key, request_t=t)
            model = match(models, mode=job["replay_mode"], seed=job["train_seed"])
            case = full_case(args, job, src, model) if full else compact_case(args, job, src, model, schedule)
            raw, expected, hashes, provenance, originals, maps = case
            result = export(destination, job, raw, expected, hashes, provenance, origin="cache",
                            n=16 if full else 4, originals=originals, compact=maps)
            print(json.dumps(dict(job_id=job["job_id"], n=result["n_positions"], **result["sdpa"])), flush=True)
        except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
            failures.append((job["job_id"], str(exc)))
            print("REJECTED", job["job_id"], str(exc), flush=True)
    require(not failures, f"unverified cache entries {failures}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("reference", "out", "paper", "compact"):
        parser.add_argument("--" + option, type=Path, required=option in ("reference", "out"))
    collect(parser.parse_args())
