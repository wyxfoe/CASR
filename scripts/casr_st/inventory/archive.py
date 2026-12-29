"""Original Adaptive receipts, Git blobs and trajectory checks, based on 1e4f1a8."""

import json
import re
import subprocess
from functools import lru_cache
from pathlib import Path

import numpy as np

from scripts.paper_nf.F.common import Key, digest as file_hash, read_json as read, valid_digest
from scripts.paper_nf.F.native import tac_result, tac_trajectory

from .identity import (ADAPTIVE, BASE, NATIVE_STATS, OLD, PARAMS, PAST, SEEDS, TASK, TOUCH,
                       check, digest, identity, require, sha)

ROOT = Path(__file__).resolve().parents[3]
CORE = ("scripts/train_policy.py", "scripts/adaptive_policy.py", "scripts/adaptive_sensors.py",
        "scripts/openvitac_fm.py", "scripts/train_casr_crossed.py", "tacloop/adaptive_readout.py")


@lru_cache(maxsize=128)
def blob(revision, name):
    require(re.fullmatch(r"[0-9a-f]{40}", revision) and
            re.fullmatch(r"(scripts|tacloop)/[a-zA-Z_0-9]+\.py", name), "source identity")
    return sha(subprocess.check_output(["git", "cat-file", "blob", f"{revision}:{name}"], cwd=ROOT))


def array_sha(x):
    return sha(np.ascontiguousarray(x).view(np.uint8))


def cache_digest(value):
    # Native cache code uses openvitac_fm.digest, not adaptive_plan.digest.
    return sha(json.dumps(value, sort_keys=True).encode())


def normalizations(train):
    norm = train["norm"]
    require(train["stats_sha256"] == cache_digest(norm), "cache statistics JSON digest")
    arrays = {k: np.asarray(v, dtype=np.float32) for k, v in norm.items()}
    require({k: x.shape for k, x in arrays.items()} == {"cm": (9,), "cs": (9,), "ym": (8,), "ys": (8,)},
            "native normalization shape")
    require({k: array_sha(v) for k, v in arrays.items()} == NATIVE_STATS, "native training normalization")
    return dict(cache_stats_sha256=train["stats_sha256"], normalization_sha256=digest(NATIVE_STATS))


def check_bank(root, split):
    folder = root / "cache" / TASK
    plan = read(folder / "plan.json", split["cache_plan_sha256"])
    bank = read(folder / "complete.json", split["index_sha256"])
    for obj in plan, bank:
        check(obj, task=TASK, ntrain=20933, nval=2318, split_sha256=split["split_sha256"])
    check(bank, sensor_sha256=split["sensor_sha256"], plan_sha256=split["cache_plan_sha256"],
          replay_sha256=split["replay_sha256"])
    check(plan, state_dim=9, action_offset=0, no_vq=True, horizon=16, hz=20,
          current_offsets=[0]*4, past_offsets=list(range(-31, 0, 2)), touch_offsets=list(range(-31, 1)))
    rows = plan["rows"]
    require(len(rows) == len({r["name"] for r in rows}) == len(bank["shards"]) == 90, "cache coverage")
    plan_digest = cache_digest(plan)
    evidence = []
    for i, (row, shard) in enumerate(zip(rows, bank["shards"])):
        check(row, ordinal=i)
        part = f"part{i:03d}"
        check(shard, file=part + ".npz")
        record = read(folder / "evidence" / (part + ".json"))
        t = np.arange(row["count"], dtype=np.int64)
        rgb = np.maximum(t[:, None] + [*PAST["long"], 0], 0)
        pads = np.maximum(t[:, None] + TOUCH, 0)
        ids = np.column_stack((np.full_like(t, row["seed"]), t))
        check(record, plan_digest=plan_digest, episode=row["seed"], ordinal=i, n=len(t),
              split=row["split"], source_sha256=row["sha256"], sha256=shard["sha256"],
              rgb_indices=array_sha(rgb), touch_indices=array_sha(pads), ids=array_sha(ids))
        evidence.append({k: record[k] for k in ("ordinal", "episode", "n", "split", "sha256", "ids",
                                                "rgb_indices", "touch_indices", "state", "target")})
        check(shard, split=row["split"], n=row["count"])
        require(row["count"] == row["frames"] - 15, "cache action horizon")
    for subset, demos, windows in (("train", 80, 20933), ("val", 10, 2318)):
        counts = [r["count"] for r in rows if r["split"] == subset]
        require(len(counts) == demos and sum(counts) == windows, "cache split")

    metadata = bank["metadata"]
    check(metadata, jepa=plan["jepa"], ae=plan["ae"], action_offset=0, horizon=16, hz=20, state_dim=9)
    return dict(**normalizations(metadata["splits"]["train"]), jepa=plan["jepa"], ae=plan["ae"],
                shards=len(evidence), evidence_sha256=digest(evidence), cameras=plan["cameras"],
                fingers=plan["fingers"], past_offsets=plan["past_offsets"], touch_offsets=plan["touch_offsets"])


def verify_model(root, model, versions):
    mode, seed = model["mode"], int(model["train_seed"])
    folder = root / "train" / TASK / f"{mode}_s{seed}"
    done = read(folder / "completed.json", model["receipt_sha256"])
    hashes = done["sha256"]
    manifest = read(folder / "manifest.json", hashes["manifest.json"])
    check(hashes, **{"model.pt": model["checkpoint_sha256"], "order.npy": model["order_sha256"],
                     "resume.pt": model["resume_recorded_sha256"]})
    persistent = read(root / "control/persistent" / f"{TASK}_{mode}_s{seed}.json")
    check(persistent, model=hashes["model.pt"], receipt=model["receipt_sha256"], resume=hashes["resume.pt"])
    for name in ("order.npy", "train.jsonl", "eval_val.json", "predictions.npz",
                 *(f"probes/step{i}.json" for i in (0, 250, 1000, 4000, 8000))):
        file_hash(folder / name, hashes[name])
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
    check(manifest, observation="native", precision="BF16 autocast train, FP32 high validation",
          optimizer="AdamW, fused, wd=.01, lr=2e-4, warmup=250, cosine floor .05, clip=1")
    check(manifest["plan_key"], task=TASK, mode=mode, train_seed=str(seed), run_id=ADAPTIVE,
          config_hash=model["config_hash"], attempt="1", steps="8000", batch="128")
    sources = manifest["source_sha256"]
    require(digest(sources) == model["source_digest"], "training source manifest")
    for name, expected in sources.items():
        require(blob(model["train_revision"], name) == expected, f"training source: {name}")
    for name in CORE:
        require(blob(model["inference_revision"], name) == blob(BASE, name) == sources[name], f"deployment source: {name}")
    require(digest(manifest["init_tensors"]) == model["init_sha256"], "initial tensors")
    deploy = read(root / "control" / f"deploy_{TASK}_{mode}_s{seed}.json", model["deployment_sha256"])
    check(deploy, task=TASK, mode=mode, seed=seed, valid=True, revision=model["inference_revision"],
          train_revision=model["train_revision"], bank_sha256=model["cache_sha256"],
          checkpoint_sha256=model["checkpoint_sha256"])
    require(sorted(r["t"] for r in deploy["rows"]) == [0, 4, 52], "replay windows")
    for replay in deploy["rows"]:
        check(replay, episode=1201007, valid=True, exact_singleton=True)
        require(replay["arm_max_mrad"] <= 5 and replay["grip_max"] <= .05, "deployment mismatch")
    return manifest["init_tensors"], {name: hashes[name] for name in ("manifest.json", "train.jsonl")}


def verify_requests(requests, ident, steps, noises):
    require(len(requests) == (steps + 3)//4, "request coverage")
    for t, request in zip(range(0, steps, 4), requests):
        past = [max(0, t+i) for i in range(-31, 0, 2)]
        check(request, **ident, train_seed=ident["seed"], scene_seed=ident["scene"], t=t,
              current_indices=[t]*4, rgb_indices=past+[t], history_source_indices=past,
              touch_indices=[max(0, t+i) for i in range(-31, 1)], uses_touch=ident["mode"] != "V",
              length=min(31, t), executed=min(4, steps-t))
        require(valid_digest(request["noise_sha256"]), "invalid request noise")
        key = (ident["scene"], t)
        require(noises.setdefault(key, request["noise_sha256"]) == request["noise_sha256"],
                "mismatched noise at same scene and control step")


def verify_episode(root, e, summary, noises):
    mode, seed, scene = e["mode"], int(e["train_seed"]), int(e["scene_id"])
    # T_001 predates separate pack/client clocks. It was scored with the later scorer.
    early = (mode, seed, scene) == ("D", 0, 9000)
    require(early == (e["book"] == "T_001"), "unexpected first pilot")
    sim = summary["versions"]["sim" if early else "sim2"]["revision"]
    scorer = summary["versions"]["sim2"]["revision"]
    folder = root / "rollout" / TASK / f"{mode}_s{seed}" / str(scene)
    media = root / "media" / TASK / f"{mode}_s{seed}" / str(scene)
    book = e["book"]
    done = read(folder / "completed.json", e["receipt_sha256"])
    ident = dict(task=TASK, mode=mode, seed=seed, scene=scene, revision=e["inference_revision"],
                 checkpoint_sha256=e["checkpoint_sha256"])
    for name in (f"grants/{book}_1.json", f"receipts/{book}.json", f"media/{book}.json"):
        file_hash(root / "control" / name, file_hash(root / "control/live_final" / name))
    check(read(root / "control/vault_check" / f"{book}.json"), archive=e["archive"],
          sha256=e["archive_sha256"], bytes=int(e["archive_bytes"]))
    check(read(root / "control/grants" / f"{book}_1.json"), **ident, config_hash=e["config_hash"],
          attempt=1, run_id=ADAPTIVE)
    check(read(root / "control/receipts" / f"{book}.json"), **done, ok=True)
    check(read(root / "control/media" / f"{book}.json"), receipt_sha256=e["receipt_sha256"],
          score_sha256=e["score_sha256"], archive_sha256=e["archive_sha256"])
    success, steps = e["success"] == "1", int(e["steps"])
    end = dict(**ident, group=e["queue"], success=success, steps=steps, reason=e["reason"])
    check(done, **end, gaps=[], gate_order=["gf", "gq", "gh"], official_valid=True,
          archive_complete=True, consumed=True, train_seed=seed, scene_seed=scene, requests=(steps + 3)//4, frames=steps+1,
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
        file_hash(folder / filename, hashes[filename])
    report = read(folder / "results.json", hashes["results.json"])
    key = Key(e["queue"], TASK, mode, str(seed), str(scene))
    terminal = tac_result(report, key, e["checkpoint_sha256"], [scene])
    check(report, revision=e["inference_revision"])
    check(terminal, success=success, steps=steps, truncated=not success, reason=e["reason"])
    lift = tac_trajectory(folder, key, hashes, terminal, report["success_contract"])
    require(("" if lift is None else str(lift)) == e["target_lift_i"], "trajectory lift disagreement")
    requests = read(folder / "requests.json", hashes["requests.json"])
    verify_requests(requests, dict(**ident, group=e["queue"]), steps, noises)
    verify_inputs(folder / "trajectory.npz", requests)
    split_clocks = verify_plans(folder / "plans.npz", requests, mode)
    require(split_clocks != early, "unrecognized clock version")
    score = read(media / "score.json", e["score_sha256"])
    check(score, official_valid=True, native_sha256=hashes["results.json"],
          receipt_sha256=e["receipt_sha256"], source_sha256=blob(scorer, "scripts/adaptive_tac_score.py"))
    target, = (obj for obj in score["objects"] if obj["cap"] == "cap_horizontal")
    check(score["episode"], **end, correct_lift=int(e["correct_lift"]), target_lift_i=target["lift_i"])
    require(int(e["correct_lift"]) == int(target["lift_i"] is not None), "target lift")
    check(score["video"], sha256=e["video_sha256"], decoded_frames=steps+1)
    file_hash(media / "video.mp4", e["video_sha256"])
    return dict(**identity(mode, str(seed), str(scene)), book=book, split_clocks=split_clocks,
                trajectory_lift=int(lift is not None), official_success=int(terminal["success"]),
                simulator_revision=sim, simulator_source_sha256=digest(code),
                upstream_revision=done["upstream"]["upstream"],
                benchmark_sha256=done["upstream"]["benchmark_sha256"],
                success_contract_sha256=digest(report["success_contract"]),
                scorer_sha256=score["source_sha256"], official_sha256=hashes["results.json"],
                requests=len(requests), requests_sha256=hashes["requests.json"],
                noise_sha256=digest([r["noise_sha256"] for r in requests]))


def verify(root, models, episodes, summary):
    for name, expected in summary["adaptive_plan"].items():
        file_hash(root / "control" / name, expected)
    summary["bank"] = check_bank(root, summary["split"])
    verify_ledger(root / "control/live_final", summary, episodes)
    init, manifests = {}, {}
    for key, m in models.items():
        init[key], manifests[key] = verify_model(root, m, summary["versions"])
    for seed in SEEDS:
        shared = {}
        for mode in OLD:
            for name, value in init[mode, seed].items():
                require(shared.setdefault(name, value) == value, "shared parameter mismatch")
            require(init["V", seed].items() <= init[mode, seed].items(), "missing shared parameter")
    noises = {}
    proofs = [verify_episode(root, e, summary, noises) for e in episodes.values()]
    for field in ("upstream_revision", "benchmark_sha256",
                  "success_contract_sha256", "scorer_sha256"):
        require(len({p[field] for p in proofs}) == 1, f"mixed {field}")
    summary["archive"] = dict(early_recorder="T_001", recorded_raw_archive_bytes=sum(
                                  int(e["archive_bytes"]) for e in episodes.values()),
                              training_records=len(manifests), matched_media_and_receipts=len(proofs),
                              requests=sum(p["requests"] for p in proofs), scene_time_keys=len(noises),
                              limits="Archived hashes for raw sensor streams, cache shards and optimizer states. "
                                     "Video bytes checked against the sealed decode record.")
    return manifests, proofs


def verify_inputs(path, requests):
    """Link each recorded plan to its real state, history length and executed trajectory."""
    with np.load(path, allow_pickle=False) as z:
        joints, chunks = z["joints"], z["predicted_chunks"]
    require(chunks.shape == (len(requests), 16, 8) and chunks.dtype == np.float32,
            "unexpected trajectory chunks")
    for chunk, request in zip(chunks, requests):
        t = request["t"]
        check(request, time_s=t*.05, prediction_sha256=array_sha(chunk))
        check(request["input_sha256"], state=array_sha(joints[t]),
              length=array_sha(np.asarray(min(31, t), dtype=np.int64)))


def verify_plans(path, requests, mode):
    """Validate all recorded gate, prediction and noise bytes, including short final prefixes."""
    with np.load(path, allow_pickle=False) as z:
        arrays = {name: z[name] for name in z.files}
    n = len(requests)
    require(np.array_equal(arrays["t"], np.arange(n) * 4), "planning clock")
    for name, field, shape in (("target", "prediction_sha256", (16, 8)),
                               ("noise", "noise_sha256", (16, 8)),
                               ("gates", "gates_sha256", (20, 16, 3))):
        data = arrays[name]
        require(data.shape == (n, *shape) and data.dtype == np.float32 and np.isfinite(data).all(),
                "plan data shape or precision")
        require(all(array_sha(x) == r[field] for x, r in zip(data, requests)), f"plan {name}")
    gates = arrays["gates"]
    active = np.array([mode == "D", mode == "NF", True])
    require((gates[..., ~active] == -1).all() and (gates[..., active] >= 0).all()
            and (gates <= 1).all(), "unexpected gate path")
    clocks = ("pack_ms", "client_ms")
    split = any(k in arrays or any(k in r for r in requests) for k in clocks)
    for k in ("latency_ms", "roundtrip_ms", *(clocks if split else ())):
        require(k in arrays and all(k in r for r in requests)
                and np.array_equal(arrays[k], [r[k] for r in requests])
                and np.isfinite(arrays[k]).all() and (arrays[k] >= 0).all(), "planning time")
    require((arrays["roundtrip_ms"] > 0).all(), "nonpositive roundtrip")
    if split:
        require(np.allclose(arrays["pack_ms"] + arrays["client_ms"], arrays["roundtrip_ms"],
                            rtol=0, atol=1e-6), "split planning times")
    return split


def verify_ledger(control, summary, episodes):
    """Use the immutable final snapshot. Each terminal has one original issue chain."""
    from scripts.paper_nf.F.internal import events_by_book

    file_hash(control / "SHA256SUMS", "f2f7b43eb03b94b23d7be3548b18569bbae12633636f72e653072c3a334ad85a")
    sums = dict(line.split("  ./", 1)[::-1] for line in (control / "SHA256SUMS").read_text().splitlines())
    snapshot = read(control / "snapshot.json", summary["inputs"][f"{ADAPTIVE}/checks/snapshot.json"])
    file_hash(control / "ledger.jsonl", snapshot["sha256"])
    events = [json.loads(line) for line in (control / "ledger.jsonl").read_bytes().splitlines()]
    require(len(events) == snapshot["events"], "incomplete ledger")
    books = {f"T_{i:03}" for i in range(600)} | {f"U_{i:03}" for i in range(60)}
    by_book = events_by_book(events, books)
    for e in episodes.values():
        book = e["book"]
        grant, receipt, media = f"grants/{book}_1.json", f"receipts/{book}.json", f"media/{book}.json"
        job = read(control / grant, sums[grant])
        delivered = read(control / receipt, sums[receipt])
        archived = read(control / media, sums[media])
        for event in ("grant", "issued", "native_complete"):
            check(by_book[event][book], run_id=ADAPTIVE, job=job)
        check(by_book["grant"][book], sha256=sums[grant])
        check(by_book["native_complete"][book], success=delivered["success"],
              steps=delivered["steps"], receipt_sha256=sums[receipt])
        check(by_book["archived"][book], **archived)


def decode_videos(root, episodes):
    """Optional extra CPU pass over every frame of the sealed display videos."""
    for (mode, seed, scene), row in episodes.items():
        path = root / "media" / TASK / f"{mode}_s{seed}" / scene / "video.mp4"
        file_hash(path, row["video_sha256"])
        result = subprocess.run(
            ["ffprobe", "-v", "error", "-threads", "1", "-count_frames", "-select_streams", "v:0",
             "-show_entries", "stream=codec_name,nb_read_frames,width,height,avg_frame_rate",
             "-of", "json", str(path)], capture_output=True, check=True)
        require(not result.stderr, f"decode error {row['book']}")
        stream, = json.loads(result.stdout)["streams"]
        check(stream, codec_name="h264", width=1280, height=720, avg_frame_rate="20/1",
              nb_read_frames=str(int(row["steps"]) + 1))
        yield dict(**identity(mode, seed, scene), book=row["book"], video_sha256=row["video_sha256"],
                   **stream)
