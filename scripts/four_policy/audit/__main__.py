"""Rebuild the four-policy report in a new directory from public evidence."""

import argparse
import json
from pathlib import Path

from . import fr3, handoff, review, sim
from .common import ALL, HISTORY, NA, NEW, ROOT, digest, read, require, save_json, write
from .receipts import combine, key, records, weights


def rebuild(out, *, root=ROOT, supplements=(), manifest=None, storage=None, strict=False,
            archive=None, coverage=None, master=None):
    require(not out.exists(), "choose a fresh output directory")
    if archive is not None:
        require(not supplements, "choose --archive or --new")
        supplements, checks, pairs = review.snapshot(archive)
    rows = combine(root, supplements, manifest)
    if archive is not None:
        review.attach(rows, checks, manifest, strict)
        resets = review.reset_summary(rows, pairs)
    if coverage is not None:
        review.match_master(root, rows, coverage, coverage=True)
    if master is not None:
        review.match_master(root, rows, master, coverage=False)
    new = [r for r in rows if key(r) in NEW]
    manifest_bound = manifest is not None
    missing_media = [r["source_id"] for r in new if r["archive_ok"] != 1 or r["video_decodable"] != 1
                     or any(r[f] == NA for f in ("video", "video_sha256", "trajectory_sha256", "reset_sha256"))]
    registry, seeds, pooled = fr3.aggregate(root)
    fr3_verified = NA
    if storage is not None:
        validation = handoff.handoff(registry, storage)
        fr3_verified = sum(r["storage_status"] == "verified" for r in validation.values())
    summary = dict(registered_sim_weights=len(weights(rows)), episodes=len(rows), prior=len(HISTORY),
                   supplement=len(new), missing=len(ALL)-len(rows), manifest_checked=manifest_bound,
                   supplemental_archive_gaps=missing_media, bootstrap_seed=sim.STAT_SEED,
                   bootstrap_replicates=sim.REPETITIONS, fr3_registered=len(registry),
                   fr3_storage_verified=fr3_verified, fr3_casr=fr3.PENDING)
    if archive is not None:
        summary.update(terminal_rechecks=sum(int(r["terminal_recomputed"]) for r in rows),
                       measured_reset_pairs=len(pairs), independently_decoded=sum(r["decoded_frames"] != NA for r in rows))
    if strict:
        require(len(rows) == 300 and len(weights(rows)) == 24, "incomplete simulation matrix")
        require(manifest_bound and len(manifest) == 24, "expected 24 registered simulation weights")
        require(not missing_media, "unresolved supplemental archive gaps")
        require(fr3_verified == 36, "FR3 storage evidence incomplete")
    out.mkdir(parents=True)
    sim.export(out, rows)
    if archive is not None:
        write(out/"sim_reset_summary.csv", resets)
        review.failures(out, rows)
    fr3.export(out, seeds, pooled)
    if storage is not None:
        handoff.export_public(out, registry, storage)
    save_json(out / "audit_summary.json", summary)
    files = sorted(out.iterdir())
    with (out / "audit_SHA256SUMS").open("x", encoding="ascii") as dest:
        for path in files:
            dest.write(f"{digest(path)}  {path.name}\n")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT, help="historical docs/results root")
    parser.add_argument("--out", type=Path, required=True, help="must not exist")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--archive", type=Path, help="sanitized output of four_policy.audit.archive")
    parser.add_argument("--coverage", type=Path, help="master coverage_after.csv (all 300 keys)")
    parser.add_argument("--master-native", type=Path, help="master native_check.csv (all observed keys)")
    source.add_argument("--new", type=Path, action="append", default=[],
                        help="supplemental terminal CSV, JSON or JSONL (repeatable)")
    parser.add_argument("--checkpoints", type=Path, help="master checkpoint_manifest.csv")
    parser.add_argument("--storage-index", type=Path, help="sanitized fr3_storage.csv")
    parser.add_argument("--require-complete", action="store_true", help="enforce final evidence coverage")
    args = parser.parse_args()
    summary = rebuild(args.out, root=args.results, supplements=[r for path in args.new for r in records(path)],
                      manifest=read(args.checkpoints) if args.checkpoints else None,
                      storage=read(args.storage_index) if args.storage_index else None,
                      archive=args.archive, coverage=read(args.coverage) if args.coverage else None,
                      master=read(args.master_native) if args.master_native else None,
                      strict=args.require_complete)
    print(json.dumps(summary, sort_keys=True))


if __name__ == "__main__":
    main()
