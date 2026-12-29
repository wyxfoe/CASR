"""Regenerate the de-identified Section 4 tables on CPU, with no model imports."""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from paper_nf.B.build import build as original, scene_results
from paper_nf.B.common import (ADAPTIVE, BOOT_SEED, PENDING, REPS, bit, by,
                               check, digest, index, read, release, write)
from paper_nf.D.efficiency import build as timing

from . import act_clocks, external, ledger, media, motion

PRESERVE = ("fr3_results", "fr3_axes", "fr3_effects", "historical_index", "legacy_auxiliary",
            "internal_scope", "nf_user_import_template", "nf_user_status", "paired_scenes", "paired_lifts")


def rgb_table(records):
    check(len(index(records, "queue", "mode", "seed", "scene")) == 20, "historical RGB coverage")
    for (q, mode), group in by(records, "queue", "mode").items():
        check(q in ("T1", "U1") and mode in ("ACT-RGB", "DP-RGB") and
              {e["seed"] for e in group} == {"0"} and len(group) == 5, "RGB cohort")
        yield dict(queue=q, mode=mode, seed=0, success_num=sum(bit(e["success"]) for e in group),
                   success_den=len(group), cohort="RGB_only", included_in_VT=0)


def review(episodes, main, stages, scenes, coverage, partial):
    check(len(episodes) == len(index(episodes, "task", "mode", "seed", "scene")), "repeat terminal")
    cov = index(coverage, "queue", "mode", "seed")
    scene_counts = by(scenes, "queue", "mode")
    totals = index(stages, "queue", "mode", "seed", "stratum", "metric")
    summary = index(main, "queue", "mode", "seed")
    check(set(summary) == {k for k, c in cov.items() if c["valid"]}, "missing method")
    for key, m in summary.items():
        q, mode, seed = key
        stage = totals[key + ("all", "success")]
        n, d = int(m["success_num"]), int(m["success_den"])
        c = cov[key]
        check((n, d) == (c["success"], c["valid"]) == (int(stage["num"]), int(stage["den"])) and
              abs(n/d-float(m["success_rate"])) < 1e-12 and d-n == int(m["failures"]), key)
        check(partial or d == int(m["planned"]), "unresolved terminal")
        if seed == "all":
            groups = scene_counts[q, mode]
            check(sum(int(x["success_num"]) for x in groups) == n and
                  sum(int(x["success_den"]) for x in groups) == d and len(groups) == int(m["scenes"]), key)
    check(sum(bit(str(e["success"])) for e in episodes if e["protocol_id"] == ADAPTIVE) == 243,
          "changed original outcome")
    if not partial:
        check(len(episodes) == 730 and len(summary) == 108, "release matrix")
        check(sum(r["new"] for r in coverage if r["seed"] == "all") == 55, "wrong increment")


def compose(frozen, core, clocks, sealed, partial=False):
    orig = read(core / "per_episode.csv")
    for e in orig:
        e["source"] = "reuse"
    raw = read(frozen / "external_episodes.csv")
    episodes = orig + raw
    controls = list(motion.commands(episodes, sealed))
    jobs, models = ledger.join(frozen, episodes, allow_partial=partial)
    cov = list(ledger.coverage(jobs))
    # Use the same conditional denominators, stage code and scene-unit resampling.
    rows = [external.coerce(e) for e in raw]
    main, stages = external.summaries(rows)
    main = read(core / "main_results.csv") + main
    stages = read(core / "stage_metrics.csv") + stages
    scenes = read(core / "scene_results.csv") + list(scene_results(rows))
    review(episodes, main, stages, scenes, cov, partial)
    effects = read(core / "paired_effects.csv") + list(
        external.paired(rows, orig, read(frozen / "external_resets.csv")))
    index(effects, "queue", "contrast", "seed", "subset", "metric")
    videos = list(media.external_index(frozen, jobs))
    lookup = index(jobs, "book")
    for e in episodes:
        r = lookup[e["book"],]
        e.update(reset_sha256=r["reset_sha256"], video_sha256=r.get("video_sha256"))
    views, packets = act_clocks.audit(frozen, raw)
    results = dict(
        per_episode=episodes, recog_tracking=controls, main_results=main, stage_metrics=stages, scene_results=scenes,
        paired_effects=effects, single_seed_reference=list(external.single_seed(main, stages)),
        compact_results=list(external.compact(main, stages)),
        lift_without_success=[e for e in episodes if e["correct_lift_without_success"] == "1"],
        rgb_summary=list(rgb_table(read(frozen / "rgb_reference.csv"))),
        job_ledger=jobs, coverage=cov, inventory=list(ledger.assets(jobs, models)),
        efficiency=read(clocks / "efficiency.csv") + list(act_clocks.clocks(packets)),
        act_current_coverage=list(act_clocks.visibility(views, raw)), external_media=videos)
    return results


def build(results, frozen, out, partial=False):
    with TemporaryDirectory() as tmp:
        core, clocks = (Path(tmp) / name for name in ("core", "clocks"))
        original(results, frozen / "object_lifts.csv", core, include_vt=True)
        timing(results, clocks)
        tables = compose(frozen, core, clocks, results / ADAPTIVE / "data/episodes.csv", partial)
        out.mkdir(parents=True, exist_ok=False)
        for name, rows in tables.items():
            write(out / f"{name}.csv", rows)
        for name in PRESERVE:
            (out / f"{name}.csv").write_bytes((core / f"{name}.csv").read_bytes())
        for src, name in ((frozen, "checkpoint_manifest.csv"), (frozen, "frozen_plan.json"),
                          (core, "manifest.json"), (clocks, "timing_sources.csv")):
            (out / ("internal_"+name if name == "manifest.json" else name)).write_bytes((src/name).read_bytes())
        counts = Counter(r["status"] for r in tables["job_ledger"])
        release(out, dict(status="partial_audit_only" if partial else "terminal", rows={k: len(v) for k, v in tables.items()},
                          episodes=counts, user_offline=PENDING, no_new_training=True, internal_new=0,
                          input_index_sha256=digest(frozen / "inputs.json"), resamples=REPS,
                          scene_seed=BOOT_SEED, base=ledger.BASE, plan_sha256=ledger.PLAN))
        print("Rebuilt", len(tables["per_episode"]), "terminals.", dict(counts))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, default=Path("docs/results"))
    p.add_argument("--frozen", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--partial", action="store_true", help="Private integration checks only")
    build(**vars(p.parse_args()))
