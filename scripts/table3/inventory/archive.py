"""Optional stronger evidence from the existing local archive and original Git blobs."""

import json
import re
import subprocess
from functools import lru_cache
from pathlib import Path

from .identity import ADAPTIVE, PARAMS, TASK, check, digest, require, sha

ROOT = Path(__file__).resolve().parents[3]
CORE = ("scripts/train_policy.py", "scripts/adaptive_policy.py", "scripts/adaptive_sensors.py",
        "scripts/openvitac_fm.py", "scripts/train_casr_crossed.py", "tacloop/adaptive_readout.py")


@lru_cache(maxsize=64)
def blob(revision, name):
    require(re.fullmatch(r"[0-9a-f]{40}", revision) and
            re.fullmatch(r"(scripts|tacloop)/[a-zA-Z_0-9]+\.py", name), "source identity")
    return sha(subprocess.check_output(["git", "cat-file", "blob", f"{revision}:{name}"], cwd=ROOT))


def verified(path, expected):
    data = path.read_bytes()
    require(sha(data) == expected, f"evidence hash mismatch: {path.name}")
    return data


def signed(path, expected):
    return json.loads(verified(path, expected))


def read(path):
    return json.loads(path.read_bytes())


def check_bank(root, split):
    folder = root / "cache" / TASK
    plan = signed(folder / "plan.json", split["cache_plan_sha256"])
    bank = signed(folder / "complete.json", split["index_sha256"])
    for obj in plan, bank:
        check(obj, task=TASK, ntrain=20933, nval=2318, split_sha256=split["split_sha256"])
    check(bank, sensor_sha256=split["sensor_sha256"], plan_sha256=split["cache_plan_sha256"],
          replay_sha256=split["replay_sha256"])
    check(plan, state_dim=9, action_offset=0, no_vq=True, horizon=16, hz=20,
          current_offsets=[0]*4, past_offsets=list(range(-31, 0, 2)), touch_offsets=list(range(-31, 1)))
    rows = plan["rows"]
    require(len(rows) == len({r["name"] for r in rows}) == len(bank["shards"]) == 90, "cache coverage")
    for row, shard in zip(rows, bank["shards"]):
        check(shard, split=row["split"], n=row["count"])
        require(row["count"] == row["frames"] - 15, "cache action horizon")
    for subset, demos, windows in (("train", 80, 20933), ("val", 10, 2318)):
        counts = [r["count"] for r in rows if r["split"] == subset]
        require(len(counts) == demos and sum(counts) == windows, "cache split")


def verify_model(root, model, versions):
    mode, seed = model["variant"], int(model["seed"])
    folder = root / "train" / TASK / f"{mode}_s{seed}"
    done = signed(folder / "completed.json", model["receipt_sha256"])
    hashes = done["sha256"]
    manifest = signed(folder / "manifest.json", hashes["manifest.json"])
    check(hashes, **{"model.pt": model["checkpoint_sha256"], "order.npy": model["order_sha256"],
                     "resume.pt": model["resume_recorded_sha256"]})
    for name in ("order.npy", "train.jsonl", "eval_val.json", "predictions.npz"):
        verified(folder / name, hashes[name])
    for obj in done, manifest:
        check(obj, task=TASK, mode=mode, seed=seed, steps=8000, git=model["train_revision"],
              train=20933, val=2318, params=PARAMS[mode], trainable=PARAMS[mode],
              stats_sha256={k: model["stats_" + k] for k in ("cm", "cs", "ym", "ys")},
              **{k: model[k] for k in ("config_hash", "init_sha256", "split_sha256", "cache_sha256")})
    check(done, optimizer_steps=8000, windows=1024000,
          streams={k: model[k + "_digest"] for k in ("order", "noise", "tau")})
    check(manifest, run_id=ADAPTIVE, architecture="adaptive_v1", batch=128, cond_dim=9, horizon=16,
          midpoint=10, draws=4, site="block1", rng=[seed+n for n in (1000, 2000, 3000)],
          protocol_sha256=model["protocol_sha256"], sensor_sha256=model["sensor_sha256"],
          source_manifest=versions["train"]["package_sha256"])
    sources = manifest["source_sha256"]
    require(digest(sources) == model["source_digest"], "training source manifest")
    for name, expected in sources.items():
        require(blob(model["train_revision"], name) == expected, f"training source: {name}")
    for name in CORE:
        require(blob(model["inference_revision"], name) == sources[name], f"deployment source: {name}")
    require(digest(manifest["init_tensors"]) == model["init_sha256"], "initial tensors")
    deploy = signed(root / "control" / f"deploy_{TASK}_{mode}_s{seed}.json", model["deployment_sha256"])
    check(deploy, task=TASK, mode=mode, seed=seed, valid=True, revision=model["inference_revision"],
          train_revision=model["train_revision"], bank_sha256=model["cache_sha256"],
          checkpoint_sha256=model["checkpoint_sha256"])
    require(sorted(r["t"] for r in deploy["rows"]) == [0, 4, 52], "replay windows")
    for replay in deploy["rows"]:
        check(replay, episode=1201007, valid=True, exact_singleton=True)
        require(replay["arm_max_mrad"] <= 5 and replay["grip_max"] <= .05, "deployment mismatch")
    return manifest["init_tensors"], hashes["manifest.json"]


def verify_requests(requests, ident, steps, noises):
    require(len(requests) == (steps + 3)//4, "request coverage")
    for t, request in zip(range(0, steps, 4), requests):
        past = [max(0, t+i) for i in range(-31, 0, 2)]
        check(request, **ident, train_seed=ident["seed"], scene_seed=ident["scene"], t=t,
              current_indices=[t]*4, rgb_indices=past+[t], history_source_indices=past,
              touch_indices=[max(0, t+i) for i in range(-31, 1)], uses_touch=ident["mode"] == "NF",
              length=min(31, t), executed=min(4, steps-t))
        key = (ident["scene"], t)
        require(noises.setdefault(key, request["noise_sha256"]) == request["noise_sha256"],
                "mismatched noise at same scene and control step")


def verify_episode(root, e, summary, noises):
    mode, seed, scene = e["variant"], int(e["seed"]), int(e["scene"])
    sim = summary["versions"]["sim2"]["revision"]
    folder = root / "rollout" / TASK / f"{mode}_s{seed}" / str(scene)
    media = root / "media" / TASK / f"{mode}_s{seed}" / str(scene)
    book = e["book"]
    done = signed(folder / "completed.json", e["receipt_sha256"])
    ident = dict(task=TASK, mode=mode, seed=seed, scene=scene, revision=e["inference_revision"],
                 checkpoint_sha256=e["checkpoint_sha256"])
    check(read(root / "control/grants" / f"{book}_1.json"), **ident, config_hash=e["config_hash"],
          attempt=1, run_id=ADAPTIVE)
    check(read(root / "control/receipts" / f"{book}.json"), **done, ok=True)
    check(read(root / "control/media" / f"{book}.json"), receipt_sha256=e["receipt_sha256"],
          score_sha256=e["score_sha256"], archive_sha256=e["archive_sha256"])
    success, steps = e["success"] == "1", int(e["steps"])
    end = dict(**ident, group=e["queue"], success=success, steps=steps, reason=e["reason"])
    check(done, **end, official_valid=True, archive_complete=True, consumed=True, train_seed=seed,
          scene_seed=scene, requests=(steps + 3)//4, frames=steps+1,
          split_sha256=summary["split"]["split_sha256"],
          scenes_sha256=summary["adaptive_plan"]["scenes.json"])
    check(done["dispatched"], attempt=1, config_hash=e["config_hash"], run_id=ADAPTIVE)
    code = done["code_sha256"]
    require(len(code) == 15 and "adaptive_tac_rollout" in code and "eval_tacmind" in code, "renderer")
    for name, expected in code.items():
        require(blob(sim, f"scripts/{name}.py") == expected, f"renderer source: {name}")
    hashes = done["sha256"]
    check(hashes, **{"reset.json": e["reset_sha256"], "trajectory.npz": e["trajectory_sha256"]})
    for filename in ("trajectory.npz", "reset.json", "plans.npz", "events.jsonl", "trace.json",
                     "frames.json", "reset_entered.json", f"seed{scene:05d}_clipped_actions.npz"):
        verified(folder / filename, hashes[filename])
    report = signed(folder / "results.json", hashes["results.json"])
    check(report, status="completed", score_complete=True, suite="tac_recog", task_id=7, backend="gsmini",
          seeds=[scene], episodes_completed=1, episodes_requested=1, successes=int(success), model=mode,
          checkpoint_sha256=e["checkpoint_sha256"], train_seed=seed, revision=e["inference_revision"],
          max_steps=552, replan_every_steps=4, control_hz=20.0, score_type="nominal", development_only=True)
    terminal, = report["episodes"]
    check(terminal, seed=scene, status="completed", success=success, steps=steps,
          truncated=not success, reason=e["reason"])
    goals = signed(folder / "goals.json", hashes["goals.json"])
    require(len(goals) == steps and goals[-1]["success"] is success, "terminal goal")
    requests = signed(folder / "requests.json", hashes["requests.json"])
    verify_requests(requests, dict(**ident, group=e["queue"]), steps, noises)
    score = signed(media / "score.json", e["score_sha256"])
    check(score, official_valid=True, native_sha256=hashes["results.json"],
          receipt_sha256=e["receipt_sha256"], source_sha256=blob(sim, "scripts/adaptive_tac_score.py"))
    target, = (obj for obj in score["objects"] if obj["cap"] == "cap_horizontal")
    check(score["episode"], **end, correct_lift=int(e["correct_lift"]), target_lift_i=target["lift_i"])
    require(int(e["correct_lift"]) == int(target["lift_i"] is not None), "target lift")
    check(score["video"], sha256=e["video_sha256"], decoded_frames=steps+1)
    verified(media / "video.mp4", e["video_sha256"])
    return dict(task=TASK, variant=mode, seed=seed, scene=scene, book=book,
                simulator_revision=sim, simulator_source_sha256=digest(code),
                upstream_revision=done["upstream"]["upstream"],
                benchmark_sha256=done["upstream"]["benchmark_sha256"],
                success_contract_sha256=digest(report["success_contract"]),
                scorer_sha256=score["source_sha256"], official_sha256=hashes["results.json"],
                requests=len(requests), requests_sha256=hashes["requests.json"],
                noise_sha256=digest([r["noise_sha256"] for r in requests]))


def verify(root, models, episodes, summary):
    for name, expected in summary["adaptive_plan"].items():
        verified(root / "control" / name, expected)
    check_bank(root, summary["split"])
    init, manifests = {}, {}
    for key, m in models.items():
        init[key], manifests[key] = verify_model(root, m, summary["versions"])
    for seed in {s for _, s in models}:
        require(init["V", seed].items() <= init["NF", seed].items(), "shared parameter mismatch")
    noises = {}
    proofs = [verify_episode(root, e, summary, noises) for e in episodes.values()]
    for field in ("simulator_source_sha256", "upstream_revision", "benchmark_sha256",
                  "success_contract_sha256", "scorer_sha256"):
        require(len({p[field] for p in proofs}) == 1, f"mixed {field}")
    summary["archive"] = dict(training_records=len(manifests), matched_media_and_receipts=len(proofs),
                              requests=sum(p["requests"] for p in proofs), scene_time_keys=len(noises),
                              limits="Archived hashes for raw sensor streams, cache shards and optimizer states. "
                                     "Video bytes checked against the sealed decode record.")
    return manifests, proofs
