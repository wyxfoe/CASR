"""Build the B tables from final public records and a digest-pinned clock supplement."""

import argparse
from pathlib import Path

from .common import (ADAPTIVE, BOOT_SEED, MODES, PENDING, REPS, TASKS, VT, by, check, digest,
                     read, release, verify_inputs, write)
from .episodes import episodes
from .fr3 import f1, historical, legacy_controls
from .import_nf import TEMPLATE
from .paired import paired
from .stages import summarize


def scene_results(rows):
    for (queue, mode, scene), group in by(rows, "queue", "mode", "scene").items():
        outcomes = {f"success_s{e['seed']}": e["success"] for e in group}
        yield dict(queue=queue, mode=mode, scene=scene, choice=group[0].get("choice"),
                   target_slot=group[0].get("target_slot"), success_num=sum(outcomes.values()),
                   success_den=len(group), **outcomes)


def internal_scope(main, fr3):
    for q, task in [("T1", "recog07"), ("T2", "recog07"), ("U1", "univtac_grasp_classify"),
                    *(("F1", task) for task in TASKS)]:
        for mode in MODES:
            if q == "F1":
                selected = [r for r in fr3 if r["subtask"] == task and r["mode"] == mode and r["seed"] == "all"]
                unit, field = "validation_trajectories", "episodes"
            else:
                selected = [r for r in main if r["queue"] == q and r["mode"] == mode and r["seed"] == "all"]
                unit, field = "development_episodes", "success_den"
            yield dict(queue=q, task=task, mode=mode, unit=unit, valid=selected[0][field] if selected else None,
                       status="verified" if selected else "outside_original_matrix")


def historical_index():
    for version, study, source in (
        ("dit02", "FR3 ordinary, including Query and Hybrid", "casr_studies/data/fr3.json"),
        ("loops01", "FR3 repeated reads", "casr_studies/data/fr3_loop.json"),
        ("time01", "FR3 full and averaged time slots", "tacmind_pilot/fr3_time.json"),
        ("space01", "FR3 Vision reference", f"{VT}/fr3_trajectory.csv"),
        ("SIM-13a", "multi-task tactile AE and VQ", "casr_studies/data/policies.csv"),
        ("SIM-13b", "crossed layouts and tactile representations", "casr_studies/data/transfer.csv"),
    ):
        yield dict(version=version, study=study, source=source, usable_as_nf=0)


def auxiliary(results):
    """Keep native old AE scores apart from the new development and FR3 endpoints."""
    base = results / "casr_studies/data"
    for r in read(base / "policies.csv"):
        yield dict(version="SIM-13a", task=r["task"], mode=r["arm"], label="future_measured_state",
                   joint_rmse_mrad=r["joint_mrad"], gripper_rmse=r["gripper_fraction"])
    for r in read(base / "transfer.csv"):
        check(int(r["pairs"]) == sum(int(r[f"s{k}_pairs"]) for k in range(3)), "legacy pair count")
        yield dict(version="SIM-13b", task="crossed_layout", mode=r["mode"], label="expert_command",
                   site=r["site"], representation=r["view"], first_rmse_mrad=r["first_mrad"],
                   joint_rmse_mrad=r["all_mrad"], directional_hits=r["pairs"], directional_pairs=72)


def build(results, lifts, out, include_vt=False):
    sources = verify_inputs(results)
    packet = results / ADAPTIVE
    rows, models, splits = episodes(packet, lifts)
    main, stages = summarize(rows, packet)
    effects, breakdown, scenes = paired(rows, packet)
    fr3, fr3_effects, axes = f1(results, models, splits)
    history = historical(results, splits, include_vt)
    controls = legacy_controls(results, splits, history)
    # These empty cells describe only the original F1 design. The user's scope remains unknown.
    not_in_f1 = [dict(task="FR3", subtask=t, mode="NF", model_version="adaptive_v1", cohort="F1",
                      source=f"{ADAPTIVE}/data/models.csv", status="not_evaluated_in_F1") for t in TASKS]
    tables = {
        "per_episode": rows, "main_results": main, "paired_effects": effects, "stage_metrics": stages,
        "scene_results": list(scene_results(rows)), "paired_scenes": scenes, "paired_lifts": breakdown,
        "lift_without_success": [r for r in rows if r.get("correct_lift_without_success") == "1"],
        "fr3_results": fr3 + not_in_f1 + history + controls, "fr3_effects": fr3_effects, "fr3_axes": axes,
        "historical_index": list(historical_index()), "legacy_auxiliary": list(auxiliary(results)),
        "internal_scope": list(internal_scope(main, fr3)),
        "nf_user_status": [dict(mode="NF", status=PENDING, imported_rows=0, coverage="unknown")],
    }
    check(sum(r["primary"] for r in effects) == 1, "unexpected primary contrasts")
    out.mkdir(parents=True, exist_ok=False)
    for name, records in tables.items():
        write(out / f"{name}.csv", records)
    write(out / "nf_user_import_template.csv", [], TEMPLATE)
    release(out, dict(sources=sources, object_lifts_sha256=digest(lifts), include_vt_fr3=include_vt,
                      scene_resamples=REPS, bootstrap_seed=BOOT_SEED, user_status=PENDING,
                      rows={k: len(v) for k, v in tables.items()}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("docs/results"))
    parser.add_argument("--lifts", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--include-vt-fr3", action="store_true", help="also include the archived H200 VT baselines")
    args = parser.parse_args()
    build(args.results, args.lifts, args.out, args.include_vt_fr3)
