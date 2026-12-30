"""Read-only, controller-side reconstruction of Table 3 from native records.

Run in the research checkout with scripts/ on PYTHONPATH. This path does
not import a training or inference worker. The independent audit in
statistics/audit.py also recomputes the physical lift criterion directly.
"""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from scripts.adaptive_audit.core import array_sha, matches
from scripts.adaptive_audit.rollouts import noise_digest
from scripts.adaptive_audit.stages import stages
from scripts.casr_st.analysis import native as frozen
from scripts.casr_st.analysis.core import (
    CURRENT, NEW, OLD, SCENES, SEEDS, TASK, check, digest, key, queue, read_json, rows,
    sha, short_indices, unique, verified, write, write_json,
)

ADDED = ("D_SHORT", "D_CUR")
STREAMS = ("agentview", "wristview", "gsmini_left", "gsmini_right")


def histories(mode, t):
    check(mode in ADDED and t >= 0 and t % 4 == 0, "invalid plan")
    current = [t] * 4
    used = current if mode == "D_CUR" else short_indices(t)
    rgb = [t] * 17 if mode == "D_CUR" else used + [t]
    touch = [max(0, i) for i in range(t - 31, t + 1)]
    return dict(current_indices=current, history_source_indices=used, rgb_indices=rgb,
                wire_rgb_indices=[t] if mode == "D_CUR" else rgb, uses_touch=True,
                touch_indices=touch, wire_touch_indices=touch, length=min(t, 31))


def clocks_and_packets(folder, z, packets, frames, identity, n):
    mode, scene = identity["mode"], identity["scene"]
    check(len(frames) == n+1 and len(packets) == (n+3)//4, "incomplete observations or plans")
    for t, f in enumerate(frames):
        matches(f, dict(t=t, time_s=t*.05, scene_seed=scene,
                        sim_step=frames[0]["sim_step"]+t, request_t=t-t%4 if t<n else None), "camera clock")
        check(set(f["sha256"]) == set(STREAMS) and all(sha(v) for v in f["sha256"].values()), "sensor digest")
    with np.load(folder / "plans.npz", allow_pickle=False) as stored:
        check(len(stored.files) == len(set(stored.files)), "duplicate array names")
        p = dict(stored)
    check(np.array_equal(p["t"], np.arange(0, n, 4)) and p["target"].shape == (len(packets), 16, 8)
          and np.array_equal(p["target"], z["predicted_chunks"]), "unaligned chunks")
    g = p["gates"]
    check(g.shape == (len(packets), 20, 16, 3) and p["noise"].shape == p["target"].shape,
          "evaluation or horizon mismatch")
    check((g[..., 1] == -1).all() and all(((v >= 0) & (v <= 1)).all()
          for v in (g[..., 0], g[..., 2])), "non-Direct gate routing")
    for i, r in enumerate(packets):
        t = 4*i
        noise = noise_digest(TASK, scene, t)
        check(noise == array_sha(p["noise"][i]), "noise different from keyed draw zero")
        matches(r, dict(**identity, **histories(mode, t), valid=(t > 0), t=t, executed=min(n-t, 4),
                        time_s=t*.05, noise_key=[0, "recog/07", scene, t, "sample"], noise_sha256=noise,
                        prediction_sha256=array_sha(p["target"][i]), gates_sha256=array_sha(g[i])),
                "identity or request mismatch")
        matches(r["input_sha256"], dict(state=array_sha(z["joints"][t]),
                                        length=array_sha(np.int64(min(t, 31)))), "request state")
        check(all(sha(v) for v in r["input_sha256"].values()), "input digest")
        times = {name: r[name] for name in ("latency_ms", "roundtrip_ms", "pack_ms", "client_ms")}
        check(all(np.isfinite(v) and 0 <= v == p[name][i] for name, v in times.items()), "clock mismatch")
        yield dict(mode=mode, seed=identity["seed"], scene=scene, t=t, executed=r["executed"], **times)


def direct_episode(root, model, scene):
    from adaptive_tac_archive import official
    from recog07_freeze_report_trace import arrays, trace_checks

    mode, seed = model["mode"], int(model["seed"])
    check(mode in ADDED and seed in SEEDS and scene in SCENES, "off-grid key")
    rel = Path(TASK) / f"{mode}_s{seed}" / str(scene)
    prefix = f"{mode}_s{seed}_{scene}"
    folder, media = root / "rollout" / rel, root / "media" / rel
    path = folder / "completed.json"
    done = read_json(path)
    controls = root / "control"
    archive = read_json(controls / "collected" / f"{prefix}.json")
    verified_video = read_json(controls / "decoded" / f"{prefix}.json")
    check(not (folder / "failed.json").exists(), "ambiguous terminal")
    common = dict(task=TASK, mode=mode, seed=seed, scene=scene, revision=model["inference_git"],
                  checkpoint_sha256=model["checkpoint_sha256"])
    variant = dict(parent_mode="D", ablation_id=mode, spatial_rule="intact",
                   visual_sampling="current" if mode == "D_CUR" else "short")
    identity = dict(**common, **variant, group=queue(scene), train_hash=model["config_hash"],
                    train_revision=model["git"], split_sha256=model["split_sha256"],
                    protocol_sha256=model["protocol_sha256"], cache_sha256=model["cache_sha256"])
    matches(done, dict(**identity, consumed=True, official_valid=True, archive_complete=True,
                       gaps=[], gate_order=["gf", "gq", "gh"]), "endpoint linkage")
    hashes = done["sha256"]
    raw = {f"raw/{c}.rgb" for c in STREAMS}
    check(raw <= hashes.keys() and all(sha(hashes[k]) for k in raw), "raw streams")
    for k in hashes.keys() - raw:
        check(Path(k).name == k and digest(folder / k) == hashes[k], "changed evidence "+k)
    results, tr, goals, packets, frames = (verified(folder / k, hashes[k]) for k in
                                          ("results.json", "trace.json", "goals.json", "requests.json", "frames.json"))
    row = official(results, done)
    n, ok = row["steps"], row["success"]
    matches(tr, dict(**common, goal=row["goal_status"], score=results["success_contract"], dt=.05,
                     physics_dt=.01, decimation=5, steps=n, destination="bowl", quaternion="wxyz"), "trace")
    matches(done, dict(steps=n, frames=n+1, requests=(n+3)//4, success=ok, reason=row["reason"]), "official")
    score_file = media / "score.json"
    score = read_json(score_file)
    matches(score, dict(pixels_verified=True, official_valid=True, receipt_sha256=digest(path),
                        native_sha256=hashes["results.json"], reset=tr["reset"], initial=tr["initial"],
                        geometry=done["geometry"]), "native score")
    matches(score["episode"], dict(**identity, steps=n, success=ok, reason=row["reason"]), "score linkage")
    matches(score["checks"], dict(verified_input_packets=len(packets), frames=n+1, decoded_per_stream=n+1),
            "per-sensor count")
    check(done["geometry"]["matches"] and score["first"]["noise_sha256"] == packets[0]["noise_sha256"]
          and score["first"]["input"] == packets[0]["input_sha256"], "first request")
    z = arrays(folder / "trajectory.npz", n)
    trace_checks(z, tr, goals)
    clocks = list(clocks_and_packets(folder, z, packets, frames, identity, n))
    issued = {r["t"]: (dict(r, rgb_indices=r["current_indices"]) if mode == "D_CUR" else r) for r in packets}
    stats, events = stages(z, goals, issued, score, "D")
    check(stats["correct_lift"] == int(stats["target_lift_i"] is not None)
          and stats["placement"] == (int(ok) if stats["correct_lift"] else None)
          and bool(stats["stable_i"]) == ok, "lift or placement")
    counts = {}
    for name in frozen.CATEGORIES:
        freq = Counter(e[name] for e in events)
        check(set(freq) <= {0, 1, -1, None}, "unknown eligibility")
        for suffix, count in zip(("num", "den", "unknown", "ineligible"),
                                 (freq[1], freq[0]+freq[1], freq[-1], freq[None]), strict=True):
            check(stats[f"{name}_{suffix}"] == count, "recomputed event totals")
            counts[f"{name}_{suffix}"] = count
    movie_sha = digest(media / "video.mp4")
    evidence = dict(receipt_sha256=digest(path), score_sha256=digest(score_file), movie_sha256=movie_sha)
    matches(archive, dict(**evidence, key=prefix, verified=True, mirrors=2, correct_lift=stats["correct_lift"],
                          members_verified=len(hashes)+1, success=ok, steps=n, frames=n+1), "dual receipt")
    matches(score["video"], dict(decoded_frames=n+1, fps=20, pts_checked=True, sha256=movie_sha), "video")
    matches(verified_video, dict(**evidence, archive_sha256=archive["archive_sha256"],
                                decoded_frames=n+1, pts_checked=True, first_state=0, last_state=n,
                                checkpoint_sha256=model["checkpoint_sha256"], correct_lift=stats["correct_lift"]),
            "decoded media")
    stage = "success" if ok else next((label for field, label in (
        ("target_lift_i", "no_correct_lift"), ("geometry_i", "no_geometry"), ("released_i", "no_release"))
        if stats[field] is None), "not_stable")
    status = "valid_success" if ok else "valid_timeout" if row["truncated"] or n == 552 else "valid_failure"
    episode = dict(**common, queue=queue(scene), parent_mode="D", visual_sampling=variant["visual_sampling"],
                   spatial_rule="intact", source="direct_temporal", status=status, success=int(ok), steps=n,
                   reason=row["reason"], stage=stage, requests=len(packets), target_slot=tr["layout"]["target_slot"],
                   attempt=done["dispatched"]["attempt"], **{k:stats[k] for k in frozen.STAGE_FIELDS}, **counts,
                   receipt_sha256=digest(path), score_sha256=digest(score_file), scorer_sha256=score["source_sha256"],
                   video_sha256=movie_sha, rollout_config_sha256=done["dispatched"]["config_hash"], **frozen.poses(tr),
                   first_rgb_sha256=score["first"]["input"]["rgb"], first_noise_sha256=score["first"]["noise_sha256"],
                   **{k+"_sha256": hashes[k+ext] for k, ext in (("trajectory", ".npz"), ("plans", ".npz"),
                       ("goals", ".json"), ("results", ".json"), ("requests", ".json"), ("frames", ".json"))})
    hw = done["renderer"]
    device = hw["name"].replace("NVIDIA", "").replace("GeForce", "").replace(" ", "")
    renderer = dict(mode=mode, seed=seed, scene=scene, renderer=device, receipt_sha256=digest(path),
                    evidence_sha256=hw["lease_sha256"])
    return episode, renderer, clocks


def audit_history(study, archives, models, output):
    """An exact re-score, including prior failures and all stage metrics."""
    reference = unique(rows(study / "per_episode.csv"), key)
    expected = {(mode, s, t) for mode in OLD + NEW + CURRENT for s in SEEDS for t in SCENES}
    check(set(reference) == expected, "incomplete prior ledger")
    devices = {}
    reset = study / "reset/reset_pairs.csv"
    source = digest(reset)
    for pair in rows(reset):
        for side in ("left", "right"):
            k = pair[side], int(pair["seed"]), int(pair["scene"])
            label = pair[f"{side}_device"]
            check(pair[f"{side}_receipt"] == reference[k]["receipt_sha256"]
                  and devices.setdefault(k, label) == label, "render provenance")
    check(devices.keys() == expected, "missing renderer")
    rows_out, hw, timings = [], [], []
    for k, signed in reference.items():
        mode, s, scene = k
        trained = dict(models[mode, s], seed=s)
        r, _, plans = frozen.episode(archives[mode], trained, scene)
        mismatch = [f for f in signed if signed[f] != ("" if r[f] is None else str(r[f]))]
        check(not mismatch, f"prior discrepancy {k} {mismatch}")
        rows_out.append(r)
        timings.extend({p:plan[p] for p in ("mode", "seed", "scene", "t", "executed", "latency_ms",
                                             "roundtrip_ms", "pack_ms", "client_ms")} for plan in plans)
        hw.append(dict(mode=mode, seed=s, scene=scene, renderer=devices[k], receipt_sha256=r["receipt_sha256"],
                       evidence_sha256=source))
        if len(rows_out) % 60 == 0:
            print("verified historical native records", len(rows_out), flush=True)
    fields = list(next(iter(reference.values())))
    write(output / "per_episode.csv", rows_out, fields)
    write(output / "renderers.csv", hw)
    write(output / "clocks.csv.gz", timings)
    check(digest(output / "per_episode.csv") == digest(study / "per_episode.csv"), "historical file mismatch")


def consolidate(study, prior, root, models, output):
    check(digest(prior / "per_episode.csv") == digest(study / "per_episode.csv"), "history altered")
    ledger = list(rows(prior / "per_episode.csv"))
    renderers = list(rows(prior / "renderers.csv"))
    fields = list(ledger[0])
    plans = list(rows(prior / "clocks.csv.gz"))
    for mode in sorted(ADDED):
        for s in SEEDS:
            for scene in SCENES:
                r, hw, clocks = direct_episode(root, models[mode, s], scene)
                check(set(r) == set(fields), "record fields")
                ledger.append(r)
                renderers.append(hw)
                plans.extend(clocks)
    expected = {(m, s, t) for m in OLD+CURRENT+NEW+ADDED for s in SEEDS for t in SCENES}
    check(unique(ledger, key).keys() == unique(renderers, key).keys() == expected, "key coverage")
    check(len(plans) == sum(int(r["requests"]) for r in ledger), "missing plans")
    write(output / "per_episode.csv", ledger, fields)
    write(output / "renderers.csv", renderers)
    write(output / "clocks.csv.gz", plans)
    write_json(output / "summary.json", dict(episodes=len(ledger), models=len(models), plans=len(plans),
                                            controls=sum(int(r["steps"]) for r in ledger),
                                            success=sum(int(r["success"]) for r in ledger),
                                            correct_lift=sum(int(r["correct_lift"]) for r in ledger)))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--study", required=True, type=Path, help="Frozen ST report directory")
    p.add_argument("--models", required=True, type=Path, help="Verified endpoint CSV")
    p.add_argument("--out", required=True, type=Path)
    cmd = p.add_subparsers(dest="action", required=True)
    base = cmd.add_parser("history")
    for name in ("adaptive", "current", "st"):
        base.add_argument("--"+name, type=Path, required=True)
    merged = cmd.add_parser("merge")
    merged.add_argument("--history", type=Path, required=True)
    merged.add_argument("--supplement", type=Path, required=True)
    a = p.parse_args()
    models = unique(rows(a.models), lambda m: (m["mode"], int(m["seed"])))
    a.out.mkdir(parents=True, exist_ok=False)
    if a.action == "history":
        archives = {m:a.adaptive for m in OLD} | {m:a.st for m in NEW} | {m:a.current for m in CURRENT}
        audit_history(a.study, archives, models, a.out)
    else:
        check(len(models) == 36, "model coverage")
        consolidate(a.study, a.history, a.supplement, models, a.out)


if __name__ == "__main__":
    main()
