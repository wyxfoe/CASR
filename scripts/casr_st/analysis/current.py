"""Read only the two approved Current rows of a pinned Table 3 release.

The public Table 3 episode export contains terminal and lift evidence. It
does not export the contact events, full timing streams or tracking errors.
"""
from __future__ import annotations

import re

from scripts.adaptive_audit.rollouts import noise_digest

from .core import (CURRENT, SCENES, SEEDS, TASK, check, ident, key, read_json, rows, sha, unique,
                   verify_sums)

SCOPE = "table3_terminal_lift"
POSE = tuple(f"{state}_{field}_sha256" for state in ("reset", "initial")
             for field in ("joints", "objects", "destination"))
DIGESTS = (*POSE, "receipt_sha256", "score_sha256", "scorer_sha256", "rollout_config_sha256",
           "results_sha256", "requests_sha256", "trajectory_sha256", "plans_sha256", "goals_sha256",
           "frames_sha256", "first_rgb_sha256", "first_noise_sha256")
BENCHMARK = "c73561bd1078e192697218385eac81e6319a4b05750f8aa3e4cb0c93ed344e62"
REASONS = {"shared task success monitor": "valid_success", "policy time limit": "valid_timeout",
           "552-step evaluation limit": "valid_timeout", "environment termination": "valid_failure"}


def verified_rows(release, expected, trained):
    """Validate the release manifest, six local training endpoints and 120 sealed rows."""
    check(sha(expected), "Table 3 requires an approved release digest")
    verify_sums(release, expected, ("evidence.json", "models.csv", "per_episode.csv", "video_index.csv"))
    evidence = read_json(release / "evidence.json")
    check(evidence["schema"] == 1 and re.fullmatch(r"table3_[0-9]{8}_[0-9]{6}", evidence["run_id"]),
          "unrecognized Table 3 release")

    def select(items, index):
        return unique((r for r in items if r["mode"] in CURRENT), index)

    def model_key(row):
        return row["mode"], int(row["seed"])

    models = select(rows(release / "models.csv"), model_key)
    exported = select(evidence["models"], model_key)
    episodes = select(rows(release / "per_episode.csv"), key)
    videos = select(rows(release / "video_index.csv"), key)
    trials = select(evidence["episodes"], key)
    check(trained.keys() == models.keys() == exported.keys() == {(m, s) for m in CURRENT for s in SEEDS}
          and episodes.keys() == trials.keys() == videos.keys() ==
          {(m, s, c) for m in CURRENT for s in SEEDS for c in SCENES}, "incomplete Table 3 release")
    for k, m in trained.items():
        expected_fields = set(m) - {"source", "visual_sampling", "spatial_rule", "arm_max_mrad", "grip_max"}
        check(models[k]["source"] == evidence["run_id"] and models[k]["status"] == "completed"
              and all(str(m[f]) == models[k][f] == str(exported[k][f]) for f in expected_fields),
              f"Table 3 trained model differs {k}")
    for k, r in episodes.items():
        check(r["status"] == "completed" and r["source"] == evidence["run_id"]
              and all(r[f] == ("" if trials[k][f] is None else str(trials[k][f]))
                      for f in (*DIGESTS, *ident(k), "success", "correct_lift", "target_lift_i", "steps",
                                "requests", "reason", "revision", "checkpoint_sha256", "benchmark_sha256",
                                "lift_source", "attempt")), f"Table 3 episode differs {k}")
        image = videos[k]
        check(image["video_status"] == trials[k]["video_status"], "Table 3 video status mismatch")
        if image["video_status"] == "decoded":
            check(sha(image["video_sha256"]) and image["video_sha256"] == trials[k]["video_sha256"]
                  and int(image["frames"]) == int(r["steps"]) + 1, "Table 3 movie mismatch")
        yield terminal(r, trained[k[:2]], image["video_sha256"] if image["video_status"] == "decoded" else None)


def terminal(row, trained, video):
    k = key(row)
    n, i = int(row["steps"]), int(row["target_lift_i"] or 0)
    check(k[0] in CURRENT and all(row[f] == str(v) for f, v in ident(k).items())
          and (row["mode"], int(row["seed"])) == (trained["mode"], trained["seed"])
          and row["checkpoint_sha256"] == trained["checkpoint_sha256"]
          and row["revision"] == trained["inference_git"] and row["benchmark_sha256"] == BENCHMARK
          and all(sha(row[f]) for f in DIGESTS) and row["first_noise_sha256"] == noise_digest(TASK, k[2], 0),
          f"bad Current identity {k}")
    check(1 <= n <= 552 and int(row["requests"]) == (n+3)//4 and row["reason"] in REASONS
          and (row["reason"] != "552-step evaluation limit" or n == 552)
          and row["success"] in ("0", "1") and int(row["success"]) == int(row["reason"] == "shared task success monitor")
          and row["lift_source"] == "trajectory+score" and int(row["correct_lift"]) == int(i > 0)
          and int(row["success"]) <= int(row["correct_lift"]) and (i == 0 or 1 <= i <= n-2),
          f"bad Current terminal or lift {k}")
    fields = (*DIGESTS, "steps", "attempt", "requests", "checkpoint_sha256", "reason",
              "success", "correct_lift", "target_lift_i", "revision")
    return dict(**ident(k), parent_mode=trained["parent_mode"], visual_sampling="current",
                spatial_rule="intact", source="table3", stage=SCOPE, status=REASONS[row["reason"]],
                video_sha256=video, **{f: row[f] for f in fields})
