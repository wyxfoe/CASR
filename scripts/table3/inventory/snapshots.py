"""Reconcile controller-provided file surveys, without connecting to any host.

A name hit is a reason to investigate. Only an exact, signed copy of reviewed
evidence is deduplicated. Unknown hits, incomplete surveys or conflicts abort
the stronger check, leaving the public-only audit available separately.
"""

import json
import re
from collections import Counter
from itertools import product

from .identity import ADAPTIVE, LEGACY, SCENES, SEEDS, TASK, require, sha

HOSTS = ("local", "h200", "h20", "l20")
PREFIX = f"{ADAPTIVE}/train/{TASK}/"
ROLLOUT = f"{ADAPTIVE}/rollout/{TASK}/"
CANDIDATE = re.compile(
    r"(?<![a-z0-9])(?:table[-_ ]?3|ablati\w*|"
    r"(?:v|vision|nf|casr)[-_ ]?(?:cur(?:rent)?|only[-_ ]?current|no[-_ ]?(?:past|history)|"
    r"shar(?:e|ed)?(?:[-_ ]?(?:query|read))?|post(?:[-_ ]?(?:retrieval|fusion))?)|"
    r"(?:shared|pooled|mean)[-_ ]?(?:query|read|touch)|post[-_ ]?(?:retrieval|fusion)|"
    r"current[-_ ]?only|no[-_ ]?(?:past|history))(?![a-z0-9])", re.I)


def exclusion(path):
    """Reviewed false positives in this historical survey, never evidence of reuse."""
    if "openvitac_20261215/vq_multitask_v1/policies/" in path and "_shared_query_" in path:
        return "openvitac_multitask"
    if path.startswith(f"{ADAPTIVE}/") and path.endswith("/protocol.json") and not CANDIDATE.search(path):
        return "legacy_protocol_or_copy"
    if path.startswith("timeline64_20261225_111130/integration/portable/") and path.endswith("/protocol.json"):
        return "timeline_protocol"
    if path.startswith("univtac_20261223/UniVTAC/policy/Ablation"):
        return "other_benchmark"
    if ("argtable3" in path or "link_lavcurrent.h" in path or "prettytable-3." in path or
            path.startswith("bench_dev_20261221/portable311") and not CANDIDATE.search(path)):
        return "package_name"
    return None


def parse(raw, name):
    data = json.loads(raw)
    require(data["host"] == name and data["time"] and data["roots"], "wrong or empty survey")
    for field in ("files", "matches", "jobs", "locks", "read_errors", "roots"):
        require(isinstance(data[field], list), f"incomplete survey: {field}")
    require(not data["read_errors"], "survey read errors require review")
    hits = Counter()
    for path in data["matches"]:
        reason = exclusion(path)
        require(reason, "unreviewed survey match")
        hits[reason] += 1
    files = {}
    for path, size, _, checksum in data["files"]:
        require(path not in files, "duplicate file within a survey")
        if CANDIDATE.search(path):
            require(exclusion(path), "candidate file or lock requires review")
        files[path] = (size, checksum)
    for value in (*data["jobs"], *data["locks"], *data["roots"]):
        require(not CANDIDATE.search(str(value)), "candidate process, lease or root requires review")
    return files, hits


def compare(files, expected, *, required):
    """Only exact canonical relative names count. Check any visible additional copy."""
    copies = 0
    for path, (size, checksum) in files.items():
        native = ADAPTIVE + "/" + path.rsplit(ADAPTIVE + "/", 1)[-1]
        if ADAPTIVE + "/" not in path or native not in expected:
            continue
        if path == native or checksum:
            require(size > 0 and checksum == expected[native], f"conflicting survey evidence: {native}")
            copies += int(path != native)
    require(set(required) <= files.keys(), "unavailable surveyed asset")
    return copies


def verify(inbox, models, episodes, summary, manifests, proofs):
    snapshots, hits, hashes = {}, Counter(), []
    for name in HOSTS:
        raw = (inbox / f"{name}.json").read_bytes()
        snapshots[name], excluded = parse(raw, name)
        hits.update(excluded)
        hashes.append(sha(raw))
    common = {f"{ADAPTIVE}/control/{file}": h for file, h in summary["adaptive_plan"].items()}
    common[f"{ADAPTIVE}/cache/{TASK}/plan.json"] = summary["split"]["cache_plan_sha256"]
    weights, terminals = {}, {}
    for key, row in models.items():
        base = row["source"].removesuffix("model.pt")
        common[base + "manifest.json"] = manifests[key]
        common[base + "completed.json"] = row["receipt_sha256"]
        weights[row["source"]] = row["checkpoint_sha256"]
        require(snapshots["h200"][base + "resume.pt"][0] > 0, "missing resume state")
    for proof in proofs:
        e = episodes[proof["variant"], str(proof["seed"]), str(proof["scene"])]
        terminals[e["source"]] = e["receipt_sha256"]
        terminals[e["source"].removesuffix("completed.json") + "results.json"] = proof["official_sha256"]
    expected = {**common, **weights, **terminals}
    required = {"local": {**common, **terminals}, "h200": {**common, **weights}}
    copies = 0
    model_dirs = {f"{mode}_s{seed}" for mode, seed in product(LEGACY, SEEDS)}
    terminal_dirs = {f"{m}/{s}" for m, s in product(model_dirs, SCENES)}
    for name, files in snapshots.items():
        copies += compare(files, expected, required=required.get(name, {}))
        for prefix, allowed in ((PREFIX, model_dirs), (ROLLOUT, terminal_dirs)):
            dirs = {p[len(prefix):].rsplit("/", 1)[0] for p in files if p.startswith(prefix)}
            require(dirs <= allowed, "unrecognized historical run directory")
    for root, prefix, dirs, file in (("local", ROLLOUT, terminal_dirs, "completed.json"),
                                     ("h200", PREFIX, model_dirs, "model.pt")):
        require(all(prefix + d + "/" + file in snapshots[root] for d in dirs), "partial survey grid")
    summary["survey"] = dict(snapshot_sha256=sorted(hashes), surveyed_files=sum(map(len, snapshots.values())),
                             excluded_hits=dict(hits), verified_model_files=len(weights),
                             verified_native_terminals=len(terminals)//2, additional_signed_copies=copies,
                             scope="Controller survey only. No matching additional run or active lease identified. "
                                   "Unlisted files and truncated process arguments cannot be ruled out.")
