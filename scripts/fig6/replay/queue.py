"""Resolve every frozen job from verified files, without importing the policy or touching a GPU."""
from __future__ import annotations

import argparse
import csv
import gzip
import io
import json
from pathlib import Path

import numpy as np

from scripts.adaptive_plan import read, require, sha
from .common import (BANK, ENVIRONMENT, INPUTS, OUTPUTS, REVISION, arrays, check_array, checked_output,
                     cpu_only, csv_rows, fingerprint, frozen, identity, match, packet_for, publish, sealed,
                     validate_reply, write_rows)
from .trace import gate_arrays, reconstruct, reduce_means


def source_id(job):
    return f"{job['archive_key']}_t{job['request_t']}_{job['source_mode']}_s{job['train_seed']}"


def ordered(jobs):
    return sorted(jobs, key=lambda j: (j["train_seed"], j["archive_key"], j["request_t"], j["role"] != "self"))


def read_audit(root):
    folder = root / "06_data/replay_audit"
    meta = sealed(folder, "metadata.json")
    require(meta["package_sha256"] == ENVIRONMENT["package_sha256"] and meta["revision"] == REVISION and
            meta["native_plans"] == 39 and meta["model_receipts"] == 6, "unverified input audit")
    return csv_rows(folder / "source_requests.csv"), csv_rows(folder / "models.csv")


def check_request(inputs, job, src):
    """Available fields are authenticated even when one or both forwards are blocked."""
    key, t = job["archive_key"], job["request_t"]
    folder = inputs / key
    require(sha(folder / "manifest.json") == (folder / "READY").read_text().strip(), "unsealed inputs " + key)
    manifest = read(folder / "manifest.json")
    name = f"t{t:03d}"
    for file in (name + ".npz", name + ".json"):
        require(sha(folder / file) == manifest["files"][file], "packet bytes " + file)
    info = read(folder / (name + ".json"))
    packed = arrays(folder / (name + ".npz"))
    require(all(str(job[k]) == str(src[k]) == str(info[k]) for k in
                ("archive_key", "request_t", "source_mode", "scene", "train_seed"))
            and manifest["key"] == key and manifest["receipt_sha256"] == info["receipt_sha256"] == src["receipt_sha256"]
            and manifest["checkpoint_sha256"] == info["checkpoint_sha256"] == src["checkpoint_sha256"]
            and manifest["cache_sha256"] == BANK and info["revision"] == REVISION
            and manifest["config_hash"] == info["config_hash"] == src["config_hash"]
            and manifest["archive_sha256"] == src["archive_sha256"]
            and info["gate_order"] == ["gf", "gq", "gh"]
            and manifest["trajectory_sha256"] == src["trajectory_sha256"]
            and info["packet_sha256"] == manifest["files"][name + ".npz"]
            and info["noise_id"] == 0 and info["rgb_indices"] == list(range(t - 31, t, 2)) + [t]
            and info["touch_indices"] == list(range(t - 31, t + 1)) and info["length"] == 31
            and info["mask"] == 1 and info["executed"] == 4, "input provenance")
    require(set(OUTPUTS) | {"length", "state"} <= set(packed) <= set(OUTPUTS) | set(INPUTS), "packet fields")
    expected = {k: src[k + "_sha256"] for k in INPUTS}
    wire = {k: h for k, h in expected.items() if k != "touch" or job["source_mode"] == "NF"}
    require(expected == info["input_sha256"] and wire == info["wire_input_sha256"], "input digest mismatch")
    for name in set(INPUTS) & set(packed):
        check_array(packed[name], *INPUTS[name], name)
        require(fingerprint(packed[name]) == expected[name], "wrong source field " + name)
    require("touch" not in packed or (info["touch_source"] and info["touch_sha256"] == expected["touch"]),
            "unverified source touch")
    validate_reply(packed, job["source_mode"])
    require(all(fingerprint(packed[k]) == src[k + "_sha256"] ==
                info[("prediction" if k == "target" else k) + "_sha256"] for k in OUTPUTS),
            "changed native plan")
    ready = "rgb" in packed and (job["source_mode"] == "V" or "touch" in packed)
    require(info["self_ready"] is ready and info["cross_ready"] is (ready and "touch" in packed)
            and (t in manifest["self_ready"]) is ready
            and (t in manifest["cross_ready"]) is info["cross_ready"],
            "packet status disagreement")
    common = {k: fingerprint(packed[k]) for k in ("state", "length", "noise", "rgb") if k in packed}
    require(info["common_sha256"] == common, "different common input")
    return packed, info


def review_cached(folder, job, info, complete):
    data = checked_output(folder, job, complete=complete)
    require(all(data[k] == v for k, v in ENVIRONMENT.items()) and data["common_sha256"] == info["common_sha256"]
            and data["touch_sha256"] == (info["touch_sha256"] if job["replay_mode"] == "NF" else None),
            "cached observation/environment mismatch")
    raw = arrays(folder / data["trace_file"])
    fields = OUTPUTS if job["role"] == "self" else ["noise"]
    require({k: fingerprint(raw[k]) for k in OUTPUTS} == data["outputs_sha256"] and
            all(fingerprint(raw[k]) == info[("prediction" if k == "target" else k) + "_sha256"]
                for k in fields),
            "cached response mismatch")
    w, _ = reconstruct(raw, job["replay_mode"], data["n_positions"])
    cached = arrays(folder / "weights.npz")
    derived = reduce_means(w, data["n_positions"])
    w.update(gate_arrays(raw, job["replay_mode"]))
    for values, expected in ((cached, w), (arrays(folder / "means.npz"), derived)):
        require(values.keys() == expected.keys() and all(
            v.dtype == values[k].dtype and v.shape == values[k].shape
            and np.max(abs(v - values[k])) < 1e-12 for k, v in expected.items()), "cached weight mismatch")
    return data, raw["tau"]


def select(root, inputs, reference):
    fixed = frozen(reference)
    records, models = read_audit(root)
    results, gates, previous = [], [], None
    full = {}
    for job in ordered([identity(r) for r in fixed["replay_jobs"]]):
        key, t, jid = job["archive_key"], job["request_t"], job["job_id"]
        source = match(records, archive_key=key, request_t=t)
        model = match(models, mode=job["replay_mode"], seed=job["train_seed"])
        require(model["checkpoint_sha256"] == job["replay_checkpoint_sha256"]
                and model["cache_sha256"] == BANK, "unexpected checkpoint")
        if job["role"] == "self":
            packed, info = check_request(inputs, job, source)
            previous = (jid, packed, info)
        else:
            require(previous and previous[0] == source_id(job), "expected source first")
            _, packed, info = previous
            previous = None
        ready = info[job["role"] + "_ready"]
        if ready:
            packet_for(job["replay_mode"], packed, info["input_sha256"])
        direct = root / "03_attention" / jid
        partial = root / "03_attention/partial" / jid
        item = tau = None
        if direct.exists():
            require(ready, "cache without authenticated input")
            item, tau = review_cached(direct, job, info, True)
            if job["role"] == "cross":
                source_meta = full.get(source_id(job))
                require(source_meta and source_meta["common_sha256"] == item["common_sha256"],
                        "cross without identical verified source")
                device = (item["provenance"]["probe6_card_sha256"] if source_meta["origin"] == "cache"
                          else source_meta["provenance"]["card_sha256"])
                require(device and device == item["provenance"]["card_sha256"], "different H200")
            full[jid] = item
        elif partial.exists():
            require(job["role"] == "self" and ready, "invalid prefix-only source")
            item, tau = review_cached(partial, job, info, False)
        if job["role"] == "self":
            gates.append((job, packed["gates"], tau))
        missing = []
        if "rgb" not in info["common_sha256"]:
            missing.append("rgb")
        if not info["touch_sha256"] and (job["source_mode"] == "NF" or job["replay_mode"] == "NF"):
            missing.append("touch")
        require(bool(missing) == (not ready), "availability mismatch")
        probe_card = (job["role"] == "cross" and jid not in full
                      and full.get(source_id(job), {}).get("origin") == "cache")
        status = ("complete" if jid in full else
                  "missing_input" if missing else
                  "awaiting_source" if job["role"] == "cross" and source_id(job) not in full else
                  "awaiting_original_h200" if probe_card else "awaiting_h200")
        results.append(dict(job, source_job_id=source_id(job), status=status,
                            input_ready=ready, missing_input="|".join(missing),
                            original_probe6_card_required=probe_card,
                            available_positions=item["n_positions"] if item else 0,
                            full_reuse=jid in full and item["origin"] == "cache",
                            prefix_preview_only=item is not None and not item["complete"],
                            source_response_exact=(item["response"]["exact"] if item and job["role"] == "self" else ""),
                            sdpa_max_abs=(item["sdpa"]["max_abs"] if item else ""),
                            sdpa_max_fraction=(item["sdpa"]["max_bound_fraction"] if item else ""),
                            packet_sha256=info["packet_sha256"], input_manifest_sha256=sha(inputs / key / "manifest.json"),
                            source_receipt_sha256=source["receipt_sha256"],
                            stored_full_metadata_sha256=sha(direct / "metadata.json") if jid in full else ""))
    require(len(results) == 78 and len(gates) == 39, "bad ledger multiplicity")
    return results, gates


def write_gates(path, gate_records):
    with gzip.GzipFile(str(path), mode="xb", mtime=0) as gz:
        with io.TextIOWrapper(gz, encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(["job_id", "call", "step", "substep", "measured_tau", "position", "g_q", "g_h"])
            for job, values, tau in gate_records:
                for i, j in np.ndindex(20, 16):
                    writer.writerow([job["job_id"], i, i // 2, ("start", "midpoint")[i % 2],
                                     float(tau[i]) if tau is not None else "", j,
                                     float(values[i, j, 1]) if job["source_mode"] == "NF" else "N/A",
                                     float(values[i, j, 2])])


def status(args):
    cpu_only()
    rows, gates = select(args.root, args.inputs, args.reference)
    missing = [r for r in rows if r["status"] != "complete"]
    ready = [r for r in missing if r["input_ready"]]
    meta = dict(unique_jobs=len(rows), complete=len(rows) - len(missing), missing=len(missing),
                complete_cache=sum(r["full_reuse"] for r in rows),
                prefix_only=sum(r["prefix_preview_only"] for r in rows),
                archived_plans=len(gates),
                complete_forward=sum(r["status"] == "complete" and not r["full_reuse"] for r in rows),
                source_inputs=sum(r["input_ready"] and r["role"] == "self" for r in rows),
                common_inputs=sum(r["input_ready"] and r["role"] == "cross" for r in rows),
                awaiting_original_h200=sum(r["status"] == "awaiting_original_h200" for r in missing),
                awaiting_source=sum(r["status"] == "awaiting_source" for r in missing),
                awaiting_h200_including_dependencies=len(ready),
                missing_input=len(missing) - len(ready),
                complete_pairs=sum(r["status"] == "complete" and r["role"] == "cross" for r in rows),
                native_inputs_root="02_inputs", trace_root="03_attention",
                audit_sha256=sha(args.root / "06_data/replay_audit/metadata.json"))
    with publish(args.out, meta) as work:
        write_rows(work / "jobs.csv", rows)
        # A finished batch still publishes an unambiguous, zero-row restart list.
        write_rows(work / "missing.csv", missing, columns=list(rows[0]))
        write_rows(work / "resume.csv", ready, columns=list(rows[0]))
        write_gates(work / "archived_gates.csv.gz", gates)
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "inputs", "reference", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    status(p.parse_args())
