"""Bind read-only episode evidence to the approved key, training stamp and raw trajectory."""

from pathlib import Path
import re

import numpy as np

from . import native, packets
from .common import (ADAPT, NA, NEW, NF, OLD_U, QUEUE, T, U, VT, digest, expect, require, sha)
from .packets import checked, load


def prior_path(runs, k):
    task, method, seed, scene = k
    if method in ("V", "NF"):
        return runs/ADAPT/"rollout"/(OLD_U if task == U else T)/f"{method}_s{seed}"/str(scene)
    if task == U:
        return runs/VT/"uni/sim"/f"{scene}_{method}_tactile"
    if native.legacy(k):
        return runs/"bench_dev_20261221/l20/devrecog07acta/recog/07/act_tactile"/f"scene_{scene}"
    return runs/NF/"M/external/rollout/recog07"/f"act_tactile_s{seed}"/str(scene)


def relative(k):
    task, method, seed, scene = k
    require(k in NEW, "unexpected rollout identity")
    return Path(task)/f"{method}_s{seed}"/str(scene)


def ids(k, record):
    task, method, seed, scene = k
    names = dict(task=task, method=method, mode=method, seed=seed, train_seed=seed, group=QUEUE[scene],
                 scene=scene, scene_id=scene, scene_seed=scene)
    expect(record, **names)
    require(all(type(record[f]) is type(v) for f, v in names.items()), "wrong identity types")
    require(re.fullmatch(r"[a-f0-9]{40}", record["revision"]), "invalid revision")
    names.update(revision=record["revision"])
    for field in ("checkpoint_sha256", "job_sha256", "manifest_sha256", "completed_sha256"):
        names[field] = sha(record[field])
    return names


def bind_training(run, k, identity):
    """Only read the stamp and manifest. The master checks the actual simulation weights."""
    task, method, seed, _ = k
    folder = run/"train"/relative(k).parent
    stamp = load(folder/"completed.json", identity["completed_sha256"])
    meta = load(folder/"manifest.json", identity["manifest_sha256"])
    expect(stamp, steps=8000)
    expect(stamp["sha256"], **{"model.safetensors": identity["checkpoint_sha256"],
                              "manifest.json": identity["manifest_sha256"]})
    uni, dp = task == U, method == "diffusion"
    expect(meta, task=task, policy=method, seed=seed, sampler_seed=1000+seed,
           train=515 if uni else 20933, val=65 if uni else 2318)
    for name in ("order_sha256", "split_sha256", "stats_sha256", "config_sha256", "initialization_sha256"):
        sha(meta[name])
    offset = int(uni)-int(dp)
    config = meta["config"]
    expect(config, task=task, arm=method, steps=8000, batch=128, horizon=16, prefix=8 if uni else 4,
           prefix_start=int(dp), label_offsets=list(range(offset, offset+16)), state_dim=8 if uni else 9,
           keys=["observation.images."+k for k in ("front", "wrist", "left", "right")],
           n_obs_steps=1+int(dp), draw_count=1,
           sampling="DDIM 20, train T=100, clip_sample=False" if dp else "zero latent")
    if uni:
        expect(config, seed=seed)
        expect(meta, final_weights="ema" if dp else "model")
    else:
        expect(config, native_task="recog/07", noise_key="0/recog/07/{scene}/{t}/rgb_dev")
        expect(meta, weights="final_ema")


def prior_receipt(path, k, row):
    task, method, seed, scene = k
    if native.legacy(k):
        return {}, load(path/"trace.json", row["receipt_sha256"])["files"]
    if task == U and method in {"act", "diffusion"}:
        return {}, load(path/"result.json", row["receipt_sha256"])["files"]
    receipt = load(path/"completed.json", row["receipt_sha256"])
    expect(receipt, task=OLD_U if task == U else T, mode="act_tactile" if method == "act" else method,
           seed=seed, scene=scene, checkpoint_sha256=row["checkpoint_sha256"])
    return receipt, receipt["hashes" if task == U else "sha256"]


def arrays(path):
    with np.load(path, allow_pickle=False) as store:
        return dict(store)


def verify_trajectory(path, k, weight, evidence, receipt, identity, reference, run, book, deep):
    """Read official records first. Check all steps, independent of the media score."""
    task, method, _, scene = k
    uni, fresh = task == U, k in NEW
    native_name = "result.json" if uni else "results.json"
    report_file = (path.parent if native.legacy(k) else path)/native_name
    native_hash = digest(report_file)
    if native_name in evidence:
        expect(evidence, **{native_name: native_hash})
    report = load(report_file)
    if uni:
        end = native.uni_report(k, report, weight)
    else:
        end, episode = native.recog_report(k, report, weight)
    if receipt:
        expect(receipt, **end)
    traj_hash = checked(path/"trajectory.npz", evidence["trajectory.npz"])
    reset = load(path/"reset.json", evidence["reset.json"])
    z = arrays(path/"trajectory.npz")
    clock = native.prefix(z, task, method, end["steps"], end["success"])
    initial_hash, initial = native.pose(z, task)
    if fresh:
        terminal = load(path/"terminal.json", evidence["terminal.json"])
        expect(terminal, **identity, official_valid=True, **{f: end[f] for f in ("success", "steps", "reason")})
        expect(receipt, frames=clock["frames"], requests=clock["requests"])
        worker = load(path/"worker.json", evidence["worker.json"])
        expect(worker, **{f: identity[f] for f in ("checkpoint_sha256", "completed_sha256",
                                                  "manifest_sha256", "train_seed")})
        expect(worker["preflight"], passed=True)
    sensors = "historical_index"
    packet = dict(requests_checked=NA, **packets.noise_record([]))
    if uni:
        for name in ("trajectory.npz", "reset.json", "claimed.json"):
            expect(report["files"], **{name: evidence[name]})
        claim = load(path/"claimed.json", evidence["claimed.json"])
        metadata = load(path/"native/metadata.json", evidence.get("native/metadata.json"))
        log = load(path/"controller.json", evidence.get("controller.json"))
        expect(log, result=native_hash, file=digest(path/"controller.npz"))
        controller = arrays(path/"controller.npz")
        stage = native.uni_states(z, reset, end, metadata[str(scene)], controller, log)
        if method in {"act", "diffusion"}:
            expect(report["files"], **{"requests.json": evidence["requests.json"]})
            packet = packets.uni_requests(k, path, evidence, z, weight, fresh)
        if fresh:
            expect(report, **identity, official_valid=True)
            expect(claim, **identity, consumed=True, no_retry=True)
            expect(evidence, **report["files"], **{"controller.npz": log["file"]})
            sensors = packets.uni_images(path, evidence, end["steps"])
            name = f'native/video/{scene}_{"success" if end["success"] else "failed"}.mp4'
            checked(path/name, evidence[name])
    else:
        trace = load(path/"trace.json", evidence.get("trace.json"))
        goals = load(path/"goals.json", evidence["goals.json"])
        stage = native.recog_states(k, z, reset, trace, report, episode, goals, reference)
        clipped = native.controller(z, trace, episode)
        clipping = report_file.parent/f"seed{scene:05d}_clipped_actions.npz"
        if len(clipped):
            if not native.legacy(k):
                checked(clipping, evidence[clipping.name])
            saved = arrays(clipping)
            require(np.array_equal(saved["steps"], clipped+1) and
                    all(np.array_equal(saved[f], z[f][clipped]) for f in ("raw_targets", "applied_targets")),
                    "Recog clipping report")
        else:
            require(not clipping.exists(), "unexpected clipping report")
        if not native.legacy(k):
            expect(receipt["geometry"], matches=True, target_slot=int(stage["target_slot"]),
                   permutation=stage["permutation"])
            packet, requests = packets.recog_requests(k, path, evidence, z, weight, identity)
        if fresh:
            expect(report, revision=identity["revision"])
            expect(trace, **identity, layout=receipt["layout"])
            expect(reset, **identity)
            expect(receipt["layout"], scene=scene, group=QUEUE[scene], permutation=stage["permutation"],
                   target_slot=int(stage["target_slot"]))
            sensors = packets.recog_images(path, run/"packed"/(book+".tar.zst"), evidence, z, requests, scene, deep)
    details = dict(native_sha256=native_hash, trajectory_sha256=traj_hash, reset_sha256=evidence["reset.json"],
                   initial_pose_sha256=initial_hash, sensor_evidence=sensors, **clock, **stage, **packet, **end)
    return details, initial


def prior(runs, k, row, reference, frozen):
    path = prior_path(runs, k)
    receipt, evidence = prior_receipt(path, k, row)
    verified, initial = verify_trajectory(path, k, row["checkpoint_sha256"], evidence, receipt, {},
                                          reference, None, row["source_id"], False)
    if native.legacy(k) or k[0] == U and k[1] in {"act", "diffusion"}:
        expect(row, score_sha256=verified["native_sha256"])
    else:
        score = load((runs/row["video"]).parent/"score.json", row["score_sha256"])
        if k[0] == T:
            expect(score, native_sha256=verified["native_sha256"], receipt_sha256=row["receipt_sha256"])
            expect(score["episode"], seed=k[2], scene=k[3], success=verified["success"],
                   steps=verified["steps"], reason=verified["reason"], correct_lift=verified["correct_lift"])
    if k[0] == T:
        expect(frozen, target_lift_i=str(verified["target_lift_i"]))
    expect(row, **{f: v for f, v in verified.items() if f in row})
    if row["video"] != NA:
        checked(runs/row["video"], row["video_sha256"])
    else:
        require(native.legacy(k) and k[3] != 9000, "unexpected historical video gap")
    return verified, initial
