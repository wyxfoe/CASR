"""Extract a whitelisted public record from the original, privately retained files."""
import re

import numpy as np

from .common import (
    BENCHMARK, HISTORICAL, KEYS, MODELS, OLD, TASK, digest, encoded, group,
    hex_id, match, read, require, sha, suffix,
)
from .media import check_video
from .trace import CAPS, geometry, lift_time, verify_plans
from .training import training, check_training

SUCCESS = "shared task success monitor"
TIMEOUT = "policy time limit"
LIMIT = "552-step evaluation limit"
END = "environment termination"
CONTRACT = "19fb7759009b36b78d574223fb13735341c152c05fa25cbf8b07b3ba2e6db737"


def terminal(report, mode, seed, scene, checkpoint):
    """Only the first satisfied official control step determines task success."""
    match(report, suite="tac_recog", task_id=7, backend="gsmini", seeds=[scene], seed_start=scene,
          status="completed", episodes_completed=1, episodes_requested=1, score_complete=True,
          score_type="nominal", scene_reset="fresh_per_seed", train_seed=seed,
          replan_every_steps=4, max_steps=552, model=mode, checkpoint_sha256=checkpoint)
    require(digest(encoded(report["success_contract"])) == CONTRACT, "wrong success contract")
    result, = report["episodes"]
    match(result, seed=scene, status="completed")
    match(result["perturbation"], enabled=False)
    success, steps = result["success"], result["steps"]
    require(type(steps) is int and 1 <= steps <= 552 and
            all(type(result[k]) is bool for k in ("success", "terminated", "truncated")),
            "malformed terminal")
    match(result["goal_status"], success=success)
    match(report, successes=int(success))
    reason = SUCCESS if success else END if result["terminated"] else TIMEOUT if result["truncated"] else LIMIT
    require(reason != LIMIT or steps == 552, "unfinished trial")
    match(result, reason=reason)
    return result


def score_lift(score, identity, row):
    match(score, official_valid=True, receipt_sha256=row["receipt_sha256"],
          native_sha256=row["results_sha256"])
    by_cap = {v["cap"]: v["lift_i"] for v in score["objects"]}
    require(len(score["objects"]) == 3 and set(by_cap) == set(CAPS), "ambiguous target")
    event = by_cap["cap_horizontal"]
    require(event is None or (type(event) is int and 1 <= event <= row["steps"] - 2),
            "invalid lift clock")
    match(score["episode"], **identity, correct_lift=int(event is not None),
          target_lift_i=event, success=bool(row["success"]), steps=row["steps"])
    return event


def trace_evidence(folder, row, identity, result, hashes):
    """Recover physical event and strict-pair evidence even when media scoring is late."""
    def available(filename):
        file = folder / filename
        if not file.is_file():
            return False
        actual = sha(file)
        if hashes is not None:
            require(hashes[filename] == actual, f"changed {filename}")
        row[file.stem + "_sha256"] = actual
        return True

    reset = None
    if available("reset.json"):
        reset = read(folder / "reset.json")
        match(reset, **identity, scene_seed=row["scene"], train_seed=row["seed"])
        row.update(geometry(reset))
    if available("frames.json"):
        frames = read(folder / "frames.json")
        require(len(frames) == row["steps"] + 1, "frame count")
        first = frames[0]["sha256"]
        row["first_cameras_sha256"] = digest(encoded([hex_id(first[k]) for k in ("agentview", "wristview")]))
    if not available("trajectory.npz"):
        return None
    n = row["steps"]
    with np.load(folder / "trajectory.npz", allow_pickle=False) as f:
        z = dict(f)
    seq = np.zeros(n, dtype=bool)
    seq[-1] = result["success"]
    require(z["success"].dtype == np.bool_ and np.array_equal(seq, z["success"]), "goal clock")
    require(np.array_equal(z["time"], np.arange(n + 1) * .05), "control clock")
    if available("goals.json"):
        goals = read(folder / "goals.json")
        require(len(goals) == n and goals[-1] == result["goal_status"]
                and all(v["success"] is False for v in goals[:-1]), "goal records")
    if reset is not None:
        for field in ("joints", "objects", "destination"):
            require(np.array_equal(z[field][0], reset["initial"][field]), f"initial {field}")
    if available("requests.json") and available("plans.npz"):
        with np.load(folder / "plans.npz", allow_pickle=False) as f:
            plans = dict(f)
        row.update(verify_plans(read(folder / "requests.json"), plans, z, identity, n))
    return lift_time(z, n)


def episode(root, model, scene, video_cache=None):
    mode, seed = model["mode"], model["seed"]
    key = suffix(mode, seed, scene)
    folder, media = root / "rollout" / key, root / "media" / key
    evidence = folder / "completed.json"
    native = folder / "results.json"
    if not native.is_file():
        require(not evidence.is_file(), "terminal receipt without official results")
        return None
    receipt = read(evidence) if evidence.is_file() else None
    hashes = receipt["sha256"] if receipt else None
    report = read(native, hashes["results.json"] if hashes else None)
    result = terminal(report, mode, seed, scene, model["checkpoint_sha256"])
    identity = dict(task=TASK, mode=mode, seed=seed, scene=scene,
                    checkpoint_sha256=model["checkpoint_sha256"], revision=hex_id(report["revision"], 40))
    if "inference_git" in model:
        require(identity["revision"] == model["inference_git"], "wrong inference revision")
    row = dict(**identity, queue=group(scene), reason=result["reason"], steps=result["steps"],
               success=int(result["success"]), results_sha256=sha(native),
               receipt_sha256=sha(evidence) if receipt else None)
    if receipt:
        match(receipt, **identity, consumed=True, official_valid=True, group=group(scene),
              scene_seed=scene, train_seed=seed, steps=result["steps"], reason=result["reason"],
              success=result["success"], split_sha256=model["split_sha256"])
        match(receipt["upstream"], benchmark_sha256=BENCHMARK)
        match(receipt["dispatched"], run_id=root.name)
        row.update(benchmark_sha256=BENCHMARK, upstream_git=hex_id(receipt["upstream"]["upstream"], 40),
                   rollout_config_sha256=hex_id(receipt["dispatched"]["config_hash"]),
                   attempt=receipt["dispatched"]["attempt"])
        require(type(row["attempt"]) is int and row["attempt"] > 0, "invalid attempt")
    lift = trace_evidence(folder, row, identity, result, hashes)
    has_trace = "trajectory_sha256" in row
    if receipt and "geometry" in receipt and "reset_linf_m" in row:
        recorded = receipt["geometry"]
        require(abs(row["reset_linf_m"] - recorded["reset_linf_m"]) <= 1e-14
                and recorded["matches"] == (row["reset_linf_m"] <= 1e-4), "reset audit")
    score_file = media / "score.json"
    score = None
    if receipt and score_file.is_file():
        candidate = read(score_file)
        match(candidate, receipt_sha256=row["receipt_sha256"], native_sha256=row["results_sha256"])
        if ({"correct_lift", "target_lift_i"} <= candidate.get("episode", {}).keys()
                and candidate.get("objects")):
            score = candidate
    if score:
        event = score_lift(score, identity, row)
        require(not has_trace or event == lift, "score and trajectory disagree about target lift")
        lift = event
        row["score_sha256"] = sha(score_file)
        row["scorer_sha256"] = hex_id(score["source_sha256"])
    source = ("trajectory+score" if score and has_trace else "trajectory" if has_trace else
              "score" if score else "unknown")
    row.update(lift_source=source, target_lift_i=lift,
               correct_lift=int(lift is not None) if source != "unknown" else None)
    row.update(check_video(media / "video.mp4", row["steps"], score and score.get("video"), video_cache))
    return row


def collect(old, run, video_cache=None):
    require(re.fullmatch(r"table3_[0-9]{8}_[0-9]{6}", run.name), "invalid run id")
    require(old.name == HISTORICAL and old.is_dir() and run.is_dir(), "invalid run roots")
    models, episodes = {}, []
    unavailable = []
    for mode, seed in MODELS:
        root = old if mode in OLD else run
        folder = root / "train" / suffix(mode, seed)
        if (folder / "completed.json").is_file() and not (folder / "manifest.json").is_file():
            unavailable.append(dict(mode=mode, seed=seed, scene=None, reason="manifest_not_local"))
            continue
        try:
            item = training(root, mode, seed)
        except (KeyError, ValueError, OSError) as exc:
            raise ValueError(f"{mode} s{seed}: {exc}") from exc
        if item is not None:
            models[mode, seed] = item
    check_training(models)
    for mode, seed, scene in KEYS:
        root = old if mode in OLD else run
        try:
            path = root / "rollout" / suffix(mode, seed, scene)
            has_result = (path / "results.json").is_file()
            if (path / "completed.json").is_file() and not has_result:
                unavailable.append(dict(mode=mode, seed=seed, scene=scene, reason="results_not_local"))
                continue
            if (mode, seed) not in models:
                if has_result:
                    unavailable.append(dict(mode=mode, seed=seed, scene=scene, reason="unidentified_checkpoint"))
                continue
            item = episode(root, models[mode, seed], scene, video_cache)
            if item is not None:
                episodes.append(item)
        except (KeyError, ValueError, OSError) as exc:
            raise ValueError(f"{mode} s{seed} scene {scene}: {exc}") from exc
    data = dict(schema=1, run_id=run.name, models=list(models.values()), episodes=episodes)
    if unavailable:
        data["unavailable"] = unavailable
    return data
