"""Reconcile sealed Recog 07 evidence and optional controller surveys in a new directory."""

import argparse
from collections import Counter
from dataclasses import asdict
from itertools import product
import json
from pathlib import Path

from scripts.paper_nf.F.common import write_csv

from .identity import (NEW, PARAMS, PAST, PATHWAYS, ROUTES, SCENES,
                       SEEDS, TASK, TOUCH, digest, expected, identity, index, require, sha,
                       table3_pending)
from .sealed import RESULTS, build


def routes():
    for mode, route in ROUTES.items():
        definition = dict(**asdict(route), pathways=PATHWAYS[route.parent_mode],
                          params=PARAMS[route.parent_mode], past_offsets=PAST[route.visual_sampling],
                          current_offsets=[0]*4, touch_offsets=TOUCH, prefix=4, action_offset=0,
                          spatial_operation="fp32_per_camera_slot_pre_projection" if
                          route.spatial_rule == "avg" else "none")
        yield dict(task=TASK, mode=mode, **definition, route_sha256=digest(definition))


def matrix(models, episodes, surveyed):
    hashes = {r["mode"]: r["route_sha256"] for r in routes()}
    for mode, seed, scene in product(ROUTES, SEEDS, ("", *SCENES)):
        key = identity(mode, seed, scene)
        if not scene:
            key.update(scene_id="", queue="")
        kind = "episode" if scene else "model"
        asset = episodes.get((mode, seed, scene)) if scene else models.get((mode, seed))
        require((asset is None) == (mode in NEW), "unresolved source or unexpected reuse")
        if asset is not None:
            status, action, reason = "reused", "reuse", "sealed_adaptive_reference"
        elif surveyed:
            status, action = "planned", "rollout" if scene else "train"
            reason = "no_equivalent_in_reviewed_snapshots"
        else:
            status, action, reason = "blocked", "review", "pending_node_snapshots"
        yield dict(kind=kind, **key, scope="new" if mode in NEW else "reference",
                   status=status, action=action, reason=reason,
                   **{k: asset[k] if asset else "" for k in
                      ("checkpoint_sha256", "config_hash", "receipt_sha256", "source")},
                   route_sha256=hashes[mode],
                   evidence="sealed_reuse" if asset else "absent_from_sealed_exports")


def emit(out, models, episodes, summary, extra=None):
    rows = list(matrix(models, episodes, "survey" in summary))
    index(rows, ("mode", "train_seed", "scene_id"), product(ROUTES, SEEDS, ("", *SCENES)))
    semantic = ("task", "parent_mode", "visual_sampling", "spatial_rule", "train_seed", "scene_id")
    require(len({tuple(r[k] for k in semantic) for r in rows}) == len(rows) == 504, "semantic duplicate")
    plans = [dict(r, budget_updates=8000 if r["scope"] == "new" and r["kind"] == "model" else 0,
                  budget_episodes=int(r["scope"] == "new" and r["kind"] == "episode")) for r in rows]
    tables = {
        **expected(),
        "inventory.csv": rows,
        "reuse_plan.csv": plans,
        "reuse_models.csv": list(models.values()),
        "reuse_episodes.csv": list(episodes.values()),
        "routes.csv": list(routes()),
        "pending_table3.csv": list(table3_pending()),
    }
    tables.update(extra or {})
    summary = dict(summary, table3=dict(status="pending_table3", models=6, episodes=120),
                   inventory_rows=len(rows), authorization=False,
                   by_mode={mode: dict(Counter(r["status"] + "_" + r["kind"] for r in rows
                                               if r["mode"] == mode)) for mode in ROUTES})
    out.mkdir(parents=True, exist_ok=False)
    for name, records in tables.items():
        write_csv(out / name, records)
    summary["outputs"] = {name: sha((out / name).read_bytes()) for name in tables}
    with (out / "audit.json").open("x", encoding="utf-8") as stream:
        json.dump(summary, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=RESULTS, help="frozen docs/results directory")
    parser.add_argument("--archive", type=Path, help="local Adaptive run root. Requires original Git objects")
    parser.add_argument("--inbox", type=Path, help="four controller surveys. Requires --archive")
    parser.add_argument("--decode-videos", action="store_true",
                        help="also decode all 180 videos with single-threaded ffprobe. Requires --archive")
    parser.add_argument("--out", type=Path, required=True, help="new output directory, never overwritten")
    args = parser.parse_args()
    if (args.inbox or args.decode_videos) and not args.archive:
        parser.error("--inbox and --decode-videos require --archive")
    for root in (args.archive, args.inbox, args.results):
        if root and args.out.resolve().is_relative_to(root.resolve()):
            parser.error("--out must be outside input directories")
    if args.out.exists():
        raise FileExistsError(args.out)
    models, episodes, summary = build(args.results)
    extra = {}
    if args.archive:
        from . import archive
        manifests, proofs = archive.verify(args.archive, models, episodes, summary)
        extra["native_evidence.csv"] = proofs
        if args.inbox:
            from . import snapshots
            snapshots.verify(args.inbox, models, episodes, summary, manifests, proofs)
        if args.decode_videos:
            extra["video_decode.csv"] = list(archive.decode_videos(args.archive, episodes))
    audit = emit(args.out, models, episodes, summary, extra)
    print(json.dumps(audit["by_mode"], sort_keys=True))


if __name__ == "__main__":
    main()
