"""Read controller snapshots only. The absence of a file is scoped to these surveys."""

from collections import Counter
from datetime import datetime
from itertools import product
from pathlib import PurePosixPath
import re

from scripts.paper_nf.F.common import parse_json, valid_digest

from .identity import ADAPTIVE, LEGACY, PAPER, SCENES, SEEDS, TASK, require, sha

HOSTS = ("local", "h200", "h20", "l20")
PREFIX = f"{ADAPTIVE}/train/{TASK}/"
ROLLOUT = f"{ADAPTIVE}/rollout/{TASK}/"
CANDIDATE = re.compile(
    r"st44|44[-_]45|casr[-_]st(?![a-z])|sp[-_ ]?avg|spati(?:al|o)[-_ ]?(?:aver|pool|avg|mean)|"
    r"(?<![a-z0-9])(?:v|d|nf|vision|direct|casr)[-_ ]?short|short[-_ ]?(?:context|window|casr|vision|recog07|past)|"
    r"(?:recent|dense|consecutive)[-_ ]?16|(?:past|rgb|visual)[-_ ]?stride[-_ ]?1(?![0-9])|"
    r"(?:avg|mean|pool)[-_ ]?spatial|visual_sampling|spatial_rule", re.I)


def exclusion(path):
    """Known non-candidate hits from the controller's broader substring search."""
    if CANDIDATE.search(path):
        return None
    if path.endswith(("/scripts/casr_stdio.py", "/scripts/export_casr_studies.py", "/docs/CASR_STUDIES.md")):
        return "legacy_script_or_document"
    if path in (f"{PAPER}/B/final/manifest.json", f"{PAPER}/M/core/manifest.json"):
        return "paper_tables_linking_casr_studies"
    if re.fullmatch(ADAPTIVE + r"/(?:cache|control/tmp/[^/]+/.+)/(?:cap|draw|dispense|gauze|"
                    r"univtac_grasp_classify)/plan.json", path):
        return "other_task_cache"
    if path.startswith("univtac_20261223/vcpkg/buildtrees/zstd/") and path.endswith("/dev-short-tests.yml"):
        return "third_party_workflow"
    return None


def parse(raw, name):
    survey = parse_json(raw)
    require(survey["host"] == name and survey["roots"] and
            datetime.fromisoformat(survey["time"]).tzinfo is not None, "unidentified snapshot")
    for key in ("files", "matches", "read_errors", "jobs", "locks", "roots"):
        require(isinstance(survey[key], list), f"invalid snapshot {key}")
    require(not survey["read_errors"], "read errors require review")
    hits = Counter()
    for path in survey["matches"]:
        reason = exclusion(path)
        require(reason, "unreviewed manifest or name hit")
        hits[reason] += 1
    files = {}
    for path, size, stamp, checksum in survey["files"]:
        require(isinstance(path, str) and not path.startswith("/") and ".." not in PurePosixPath(path).parts
                and str(PurePosixPath(path)) == path and path not in files, "invalid or duplicate survey path")
        require(type(size) is int and size >= 0 and type(stamp) is int
                and (checksum == "" or valid_digest(checksum)), "invalid surveyed file")
        require(not CANDIDATE.search(path), "candidate asset requires review")
        files[path] = size, checksum
    for entry in (*survey["jobs"], *survey["locks"], *survey["roots"]):
        require(not CANDIDATE.search(str(entry)), "candidate process, lock or project requires review")
    return files, hits


def compare(files, expected, required):
    """Check every visible signed copy. No substitute for a missing original."""
    require(set(required) <= files.keys(), "unavailable surveyed asset")
    copies = 0
    for path, (size, checksum) in files.items():
        if ADAPTIVE + "/" not in path:
            continue
        native = ADAPTIVE + "/" + path.rsplit(ADAPTIVE + "/", 1)[-1]
        if native in expected:
            require(size > 0 and checksum == expected[native], f"conflicting evidence for {native}")
            copies += int(path != native)
    return copies


def check_directories(snapshots):
    model_dirs = {f"{mode}_s{seed}" for mode, seed in product(LEGACY, SEEDS)}
    terminal_dirs = {f"{k}/{scene}" for k, scene in product(model_dirs, SCENES)}
    for dirs, prefix, name, host in ((model_dirs, PREFIX, "model.pt", "h200"),
                                      (terminal_dirs, ROLLOUT, "completed.json", "local")):
        for files in snapshots.values():
            observed = {p[len(prefix):].rsplit("/", 1)[0] for p in files if p.startswith(prefix)}
            require(observed <= dirs, "unrecognized Adaptive directory")
        require(all(prefix + d + "/" + name in snapshots[host] for d in dirs), "partial survey grid")
    for files in snapshots.values():
        for path in files:
            if re.search(r"(?:^|/)recog/07/.*[.](?:pt|ckpt|safetensors)$", path):
                require(re.search(r"/(?:act_tactile|act|pi05|diffusion)_s[012]/", path),
                        "unreviewed Recog 07 checkpoint")
            if not re.search(r"(?:^|/)recog07/", path):
                continue
            if path.startswith((PREFIX, ROLLOUT, f"{ADAPTIVE}/cache/recog07/")):
                continue
            if path.startswith(f"{ADAPTIVE}/timing/recog07/") and re.fullmatch(
                    r"(?:DPX|D|Full|IS|V)_s0/completed[.]json", path.split("/recog07/")[1]):
                continue
            if path in ("hybrid_audit_20261228_230819/shared/recog07/ready.json",
                        "four_policy_20261230_012340/tmp/recog07/hub-ubuntu.lock"):
                continue
            # Archived mirrors and synthetic CPU test trees are not independent jobs.
            if re.fullmatch(ADAPTIVE + r"/control/tmp/C/cli[.]9wcLvo/rollout/recog07/(?:D|Full)_s0/"
                            r"9000/(?:results|completed)[.]json", path):
                continue
            if path.startswith(f"{ADAPTIVE}/control/agents/V/tmp/synthetic/fixture/rollout/recog07/"):
                continue
            if path.startswith(f"{ADAPTIVE}/") and ("/pytest" in path or f"/{ADAPTIVE}/" in path):
                continue
            if path.startswith("table3_20261230_020507/") and re.search(
                    r"/(?:NF_POST|NF_SHARED|V_CUR|NF_CUR)_s[012]/", path):
                continue
            if path.startswith("four_policy_20261230_012340/") and (
                    "/cache/recog07/" in path or re.search(r"/\.?diffusion_s[012][/.]", path)):
                continue
            if path.startswith(f"{PAPER}/") and "/rollout/recog07/act_tactile_s" in path:
                continue
            raise ValueError("unreviewed Recog 07 training, cache or rollout directory")


def verify(inbox, models, episodes, summary, manifests, proofs):
    snapshots, hits, hashes = {}, Counter(), []
    for name in HOSTS:
        raw = (inbox / f"{name}.json").read_bytes()
        snapshots[name], excluded = parse(raw, name)
        require(snapshots[name], "empty survey requires review")
        hits.update(excluded)
        hashes.append(sha(raw))
    check_directories(snapshots)
    # The frozen snapshot binds the last event in both local copies.
    ledger = "ef3ecb23fffa08102d5f00232fd4546abe204911c58fe42c4eb860fd0a34aff9"
    for suffix in ("ledger.jsonl", "live_final/ledger.jsonl"):
        require(snapshots["local"].get(f"{ADAPTIVE}/control/{suffix}") == (2144390, ledger),
                "different or missing final ledger")
    common = {f"{ADAPTIVE}/control/{file}": h for file, h in summary["adaptive_plan"].items()}
    for name, field in (("plan.json", "cache_plan_sha256"), ("complete.json", "index_sha256")):
        common[f"{ADAPTIVE}/cache/{TASK}/{name}"] = summary["split"][field]
    weights, terminals = {}, {}
    for key, row in models.items():
        base = row["source"].removesuffix("model.pt")
        common.update({base + name: h for name, h in manifests[key].items()})
        common[base + "completed.json"] = row["receipt_sha256"]
        weights[row["source"]] = row["checkpoint_sha256"]
        size, resume = snapshots["h200"].get(base + "resume.pt", (0, ""))
        require(size > 0 and (not resume or resume == row["resume_recorded_sha256"]), "resume state")
    for proof in proofs:
        e = episodes[proof["mode"], proof["train_seed"], proof["scene_id"]]
        terminals[e["source"]] = e["receipt_sha256"]
        terminals[e["source"].removesuffix("completed.json") + "results.json"] = proof["official_sha256"]
    expected = {**common, **weights, **terminals}
    required = {"local": {**common, **terminals}, "h200": {**common, **weights}}
    copies = sum(compare(files, expected, required.get(name, {})) for name, files in snapshots.items())
    summary["survey"] = dict(snapshot_sha256=sorted(hashes), surveyed_files=sum(map(len, snapshots.values())),
                             excluded_hits=dict(hits), verified_model_files=len(weights),
                             verified_native_terminals=len(terminals)//2, additional_signed_copies=copies,
                             scope="Controller surveys only. Unlisted files, unaudited bytes and truncated "
                                   "process arguments cannot be ruled out. No new-arm match in scope.")
