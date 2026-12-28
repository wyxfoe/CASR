"""Offline TacMind Recog 07 development registry. No Kit, environment or policy.

Only the official metadata schedule and the pure-Python layout sampler run
here. Poses describe the authored reset, never the measured settled state.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np

from recog07_freeze_rollout_io import MAX_STEPS, VERIFIED, check_catalog, publish
from recog07_freeze_rollout_static import official_source
from tacmind_rollout import checksum, read, require

TASK = "recog07"
NATIVE_TASK = "recog/07"
T1 = tuple(range(9000, 9005))
T2 = tuple(range(9100, 9115))
SCENES = T1 + T2
MODES = ("V", "D", "SS", "SD", "IS", "Full", "NF", "NH", "DPX", "POS")
OBJECTS = ("cap_smooth", "cap_horizontal", "cap_crosshatch", "bowl")
DUPLICATE_M = 1e-4


def key(mode, seed, scene):
    require(mode in MODES and type(seed) is int and seed in (0, 1, 2)
            and type(scene) is int and scene in SCENES, "outside Recog 07 development plan")
    return dict(task=TASK, mode=mode, seed=seed, scene=scene)


def layout(xy, base):
    """Assign each named cap to one base slot after removing the common shift."""
    xy, base = np.asarray(xy, float), np.asarray(base, float)
    require(xy.shape == base.shape == (4, 2) and np.isfinite(xy).all(), "invalid reset XY")
    shift = xy[3] - base[3]
    diff = xy[:3, None, :] - shift - base[None, :3, :]
    distance = np.linalg.norm(diff, axis=-1)
    slots = distance.argmin(axis=1).tolist()
    require(sorted(slots) == [0, 1, 2] and distance.min(axis=1).max() <= DUPLICATE_M,
            "not a nominal exchange_layout")
    return dict(slots=slots, target_slot=slots[1], translation_m=shift.tolist(),
                permutation="".join(map(str, slots)))


def xy(poses):
    return np.array([poses[name]["position"][:2] for name in OBJECTS])


def schedule(rows, seeds):
    """Resolve the native limit against the 80 training rows, not the full split."""
    from benchmark.learning.evaluation import evaluation_schedule

    task = dict(suite="tac_recog", task_id=7, collection_index=0)
    episodes = [dict(seed=r["seed"], frames=r["frames"]) for r in rows]
    metadata = dict(**task, episodes=episodes)
    training = {"training_provenance": {"dataset": {"metadata": metadata}}}
    ids, steps, catalog = evaluation_schedule(training, task, seeds[0], len(seeds))
    require(ids == list(seeds) and steps == catalog == MAX_STEPS, "changed evaluation schedule")
    return dict(**task, seeds=ids, seed_start=ids[0], max_steps=steps, catalog_max_steps=catalog)


def registry(root):
    source = official_source(root)
    sys.path.insert(0, str(root / "TacMind"))
    import benchmark
    from benchmark.catalog import get_task
    from benchmark.scene.reset import sample_reset

    require(Path(benchmark.__file__).resolve().parent == root / "TacMind/benchmark",
            "unexpected TacMind import root")
    rows = check_catalog(root)
    folder = root / "hdf5" / NATIVE_TASK
    split = read(folder / "verified.json")
    ids = {int(name.split("/")[-1]) for group in split["split"].values() for name in group}
    require(len(ids) == 100 and ids.isdisjoint(SCENES) and len(set(SCENES)) == 20
            and set(SCENES).isdisjoint(range(10000, 10020)), "scene ID collision")
    schedules = {k: schedule(rows[:80], group) for k, group in (("T1", T1), ("T2", T2))}
    task = get_task("tac_recog", 7)
    contract = task["reset_contract"]
    require(contract["mode"] == "exchange_layout" and contract["objects"] == list(OBJECTS)
            and task["obj_of_interest"][0] == OBJECTS[1], "different task layout")
    base = xy(contract["base_poses"])
    records = []
    for scene in SCENES:
        poses = sample_reset(task, scene)
        coords = xy(poses)
        geometry = layout(coords, base)
        distances = [(float(abs(coords - xy(r["poses"])).max()), r["scene"]) for r in records]
        duplicates = [s for d, s in distances if d <= DUPLICATE_M]
        records.append(dict(scene=scene, group="T1" if scene in T1 else "T2", **geometry,
                            poses=poses, duplicate_of=duplicates,
                            nearest_prior_linf_m=min(distances)[0] if distances else None))
    return dict(task=TASK, nominal=True, source=source, verified_sha256=VERIFIED,
                split_sha256=split["split_sha256"], indexed_demonstrations=len(ids),
                generator_sha256=checksum(root / "TacMind/benchmark/scene/reset.py"),
                generator="benchmark.scene.reset.sample_reset(get_task('tac_recog',7), scene)",
                schedules=schedules, object_order=OBJECTS, base_xy_m=base.tolist(), scenes=records,
                duplicate_linf_m=DUPLICATE_M, duplicate_policy="flag and retain, no replacements",
                t2_permutations=dict(Counter(r["permutation"] for r in records if r["group"] == "T2")),
                t2_target_slots=[sum(r["target_slot"] == i and r["group"] == "T2" for r in records)
                                 for i in range(3)],
                measured=False, environment_resets=0)


def compare_reset(record, reset):
    """Check pre-settle world XY against the seed, with the single environment at origin."""
    measured = np.vstack((np.asarray(reset["objects"])[:, :2], reset["destination"][:2]))
    delta = float(abs(measured - xy(record["poses"])).max())
    return dict(permutation=record["permutation"], target_slot=record["target_slot"],
                reset_xy_m=measured.tolist(), reset_linf_m=delta, matches=delta <= DUPLICATE_M)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    data = registry(args.root.resolve(strict=True))
    if args.out:
        publish(args.out, data)
    print(json.dumps(data, sort_keys=True))


if __name__ == "__main__":
    main()
