"""Cross-check historical *individual* records after native extraction. Never read a summary."""
import json
import struct

from .common import HISTORICAL, OLD, PAPER, RESULTS, SCENES, SEEDS, TASK, digest, index, require, rows, sha


def check_old(models, episodes, results=RESULTS):
    old, paper = results / HISTORICAL, results / PAPER
    files = [old / "data/models.csv", old / "data/episodes.csv", old / "data/scene_geometry.csv",
             old / "data/archive_index.csv", old / "checks/snapshot.json",
             paper / "tables/checkpoint_manifest.csv", paper / "tables/per_episode.csv"]
    require(sha(files[4]) == "63762af565f8e7c3496900bc349adbed9b69a38a69dc6c250cfb24ec87ca35b8",
            "historical snapshot changed")

    def refs(path, by_scene):
        data = [v for v in rows(path) if v["task"] == TASK and v["mode"] in OLD]
        for row in data:
            row["seed"] = int(row["seed"])
            if by_scene:
                row["scene"] = int(row["scene"])
        fields = ("mode", "seed", "scene") if by_scene else ("mode", "seed")
        result = index(data, fields)
        planned = {(m, s, i) if by_scene else (m, s) for m in OLD for s in SEEDS for i in SCENES}
        require(set(result) == planned, f"incomplete {path.name}")
        return result

    adaptive_models, paper_models = (refs(files[i], False) for i in (0, 5))
    adaptive, archives, paper_rows = (refs(files[i], True) for i in (1, 3, 6))
    layouts = index(rows(files[2]), ["scene"])
    require({int(k[0]) for k in layouts} == set(SCENES), "scene geometry keys")

    def equal(row, ref, keys):
        for name in keys.split():
            require(str(row[name]) == str(ref[name]), f"historical discrepancy {name}")

    for key, ref in adaptive_models.items():
        require(key in models, f"missing old checkpoint {key}")
        value, other = models[key], paper_models[key]
        fields = "git config_hash checkpoint_sha256 split_sha256 batch params"
        equal(value, ref, fields + " receipt_sha256 cache_sha256 order_sha256 order_digest noise_digest tau_digest")
        equal(value, other, fields + " steps sensor_sha256")
        require(value["inference_git"] == other["inference_version"]
                and value["receipt_sha256"] == other["training_receipt_sha256"], "old model identity")
        require({k: value["stats_" + k] for k in ("cm", "cs", "ym", "ys")} == json.loads(other["norm"]),
                "training normalizer mismatch")

    for key, ref in adaptive.items():
        require(key in episodes, f"missing old terminal {key}")
        value, other, archive = episodes[key], paper_rows[key], archives[key]
        fields = "queue steps reason revision checkpoint_sha256 receipt_sha256 trajectory_sha256 correct_lift"
        equal(value, ref, fields + " requests")
        equal(value, other, fields + " success reset_sha256")
        equal(value, archive, "steps checkpoint_sha256 receipt_sha256")
        for field in ("score_sha256", "video_sha256"):
            if value.get(field) and (field != "video_sha256" or value["video_status"] == "decoded"):
                for evidence in (ref, other, archive):
                    equal(value, evidence, field)
        require(archive["key"] == other["book"] and ref["success"] == str(bool(value["success"]))
                and archive["success"] == ref["success"] and value["queue"] == archive["group"]
                and value["queue"] == layouts[str(key[-1]),]["group"], f"historical terminal {key}")
        layout = layouts[str(key[-1]),]
        measured = [float(layout[f"{name}_{axis}_m"])
                    for name in ("cap_smooth", "cap_horizontal", "cap_crosshatch", "bowl") for axis in "xy"]
        if "reset_xy_sha256" in value:
            require(value["reset_xy_sha256"] == digest(struct.pack("<8d", *measured))
                    and abs(value["reset_linf_m"] - float(ref["reset_linf_m"])) < 1e-14,
                    f"historical reset {key}")
        for evidence in (ref, other):
            event = evidence["target_lift_i"]
            require((None if event in ("", "N/A") else int(event)) == value["target_lift_i"],
                    f"historical target event {key}")
            require(evidence["config_hash"] == value["rollout_config_sha256"], f"rollout identity {key}")
    return {str(path.relative_to(results)): sha(path) for path in files}
