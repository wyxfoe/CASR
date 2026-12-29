"""Cross-check the sealed simulation cohort against independent public records."""

import argparse
import json
from pathlib import Path

from .common import (ADAPT, ALL, HISTORY, MODES, NA, NEW, NF, OLD_U, QUEUE, ROOT, T, U, VT,
                     digest, dp_noise, expect, flag, identity, index, material, read, require,
                     save_json, sha, write)


def model_key(r, mode="mode"):
    task = U if r["task"] == OLD_U else r["task"]
    return task, MODES[r[mode]], int(r["seed"])


def episodes(path, mode="mode", *, select=lambda r: True):
    return index((r for r in read(path) if r[mode] in MODES and select(r)),
                 lambda r: (*model_key(r, mode), int(r["scene"])))


def models(nf, adaptive):
    def select(path, col="mode"):
        return index((r for r in read(path) if r[col] in MODES and r["task"] in {U, T, OLD_U}),
                     lambda r: model_key(r, col))

    registry = select(nf / "tables/checkpoint_manifest.csv")
    prior = select(nf / "audit/weights.csv")
    internal = select(adaptive / "models.csv")
    external = select(nf / "external/checkpoint_manifest.csv", "method")
    expected = {k[:3] for k in HISTORY}
    require(registry.keys() == prior.keys() == expected == internal.keys() | external.keys()
            and len(internal) == 12 and len(external) == 5, "incomplete or extra historical weights")
    require(len({sha(m["checkpoint_sha256"]) for m in registry.values()}) == len(expected),
            "same checkpoint registered to different keys")
    for k, m in registry.items():
        task, method, _ = k
        uni, dp = task == U, method == "diffusion"
        expect(m, steps="8000", batch="128", input_dim="8" if uni else "9")
        expect(prior[k], episodes="5" if uni else "20",
               training_receipt_sha256=sha(m["training_receipt_sha256"]),
               checkpoint_sha256=m["checkpoint_sha256"])
        shared = dict(batch="128", params=m["params"], split_sha256=sha(m["split_sha256"]))
        if method in ("V", "NF"):
            ref = internal[k]
            expect(m, version="adaptive_v1", pathways="gh" if method == "V" else "gh gq u z",
                   noise="0", label="q[t+1]" if uni else "A[t]")
            expect(ref, **shared, git=m["git"], updates="8000", config_hash=sha(m["config_hash"]),
                   receipt_sha256=m["training_receipt_sha256"], checkpoint_sha256=m["checkpoint_sha256"])
            expect(json.loads(m["norm"]), **{p: sha(ref["stats_" + p]) for p in ("cm", "cs", "ym", "ys")})
        else:
            ref = external[k]
            expect(m, version=VT if uni else "act01", noise="native_keyed" if dp else "zero_latent")
            expect(ref, **shared, steps="8000", cohort="VT", uses_touch="1", streams="4",
                   input_edge="256", observations="2" if dp else "1", horizon="16",
                   prefix_start=str(int(dp)), prefix_length="8" if uni else "4",
                   label_first_offset=str(int(uni) - int(dp)), state_dim=m["input_dim"],
                   control_hz="60" if uni else "20", physics_hz="120" if uni else "100",
                   train="515" if uni else "20933", val="65" if uni else "2318",
                   sampling="DDIM 20, train T=100, clip_sample=False" if dp else "zero latent",
                   train_revision=m["git"], config_sha256=sha(m["config_hash"]),
                   weights_sha256=m["checkpoint_sha256"], completed_sha256=m["training_receipt_sha256"])
        sha(ref["order_sha256"])
    return registry


def layouts(adaptive):
    scenes = index(read(adaptive / "scene_geometry.csv"), lambda r: int(r["scene"]))
    require(scenes.keys() == {s for s in QUEUE if QUEUE[s] != "U1"}, "Recog coverage")
    for scene, row in scenes.items():
        order = row["permutation"]
        require(sorted(order) == list("012"), f"invalid layout {scene}")
        expect(row, group=QUEUE[scene], target_slot=order[1])
    return scenes


def historical(root=ROOT):
    nf, adaptive = root / NF, root / ADAPT / "data"
    sealed = nf / "tables/per_episode.csv"
    require(digest(sealed) == "7d482c92eda1c7a325d14b3a37c7df036df279686f124c152d3ddabbb886f02e"
            and len(read(sealed)) == 730, "changed frozen per_episode.csv")
    registry, geometry = models(nf, adaptive), layouts(adaptive)
    final = episodes(sealed)
    ledger = episodes(nf / "tables/job_ledger.csv", "policy")
    independent = episodes(nf / "audit/episodes.csv")
    original = episodes(adaptive / "episodes.csv")
    archive = episodes(adaptive / "archive_index.csv")
    earlier = episodes(nf / "external/per_episode.csv", "method", select=lambda r: r["cohort"] == "VT")
    ext_scores = episodes(nf / "inputs/external_episodes.csv")
    proofs = [episodes(nf / "inputs/internal_proof.csv", "policy"),
              episodes(nf / "inputs/external_receipts.csv", "policy"),
              episodes(nf / "inputs/external_inventory.csv", "policy", select=lambda r: r["source"] == "reuse")]
    evidence = index((r for part in proofs for r in part.values()),
                     lambda r: (*model_key(r, "policy"), int(r["scene"])))
    require(final.keys() == independent.keys() == evidence.keys() == HISTORY
            and ledger.keys() == ALL and original.keys() == archive.keys() == proofs[0].keys()
            and ext_scores.keys() == proofs[1].keys() | proofs[2].keys()
            and earlier.keys() == proofs[2].keys() and list(map(len, proofs)) == [150, 55, 15],
            "frozen episode keys or provenance differ")
    for k in NEW:
        expect(ledger[k], status="missing_weight", final="0", success=NA, queue=QUEUE[k[3]])

    media = index(read(nf / "tables/external_media.csv"), lambda r: r["book"])
    packets = index(read(root / VT / "uni_packets.csv"), lambda r: (r["case"], int(r["step"])))
    result = []
    for k in sorted(final):
        task, method, seed, scene = k
        row, train, job = final[k], registry[k[:3]], ledger[k]
        win, n = flag(row["success"]), int(row["steps"])
        uni = task == U
        limit = 300 if uni else 552
        reason = "policy time limit" if row["reason"] == "time_out" else row["reason"]
        expected_reason = (("step_limit", "success") if uni else
                           ("policy time limit", "shared task success monitor"))[win]
        require(reason == expected_reason and 0 < n <= limit and (win or n == limit), f"terminal {k}")
        expect(row, queue=QUEUE[scene], scene_seed=str(scene), checkpoint_sha256=train["checkpoint_sha256"],
               model_version=train["version"], noise_id=train["noise"], train_split_sha256=train["split_sha256"],
               status="valid_success" if win else "valid_timeout")
        common = {p: sha(row[p]) for p in ("checkpoint_sha256", "trajectory_sha256", "score_sha256",
                                         "receipt_sha256", "reset_sha256")}
        for ref in (job, independent[k], evidence[k]):
            expect(ref, queue=row["queue"], steps=str(n), **common)
            require(flag(ref["success"]) == win, f"native success disagreement {k}")
        expect(job, final="1", reason=row["reason"], status=row["status"], book=row["book"],
               train_config_sha256=train["config_hash"], split_sha256=train["split_sha256"],
               revision=row["revision"], protocol=row["protocol_id"], noise=row["noise_id"],
               video_sha256=row["video_sha256"])
        expect(independent[k], reason=reason, correct_lift="" if uni else row["correct_lift"])
        # An Adaptive rollout config is distinct from its training config.
        ref = original.get(k) or ext_scores[k]
        expect(ref, steps=str(n), reason=row["reason"], revision=row["revision"],
               config_hash=row["config_hash"], checkpoint_sha256=train["checkpoint_sha256"],
               receipt_sha256=row["receipt_sha256"], trajectory_sha256=row["trajectory_sha256"],
               score_sha256=row["score_sha256"])
        require(flag(ref["success"]) == win, f"score disagreement {k}")
        if k in earlier:
            old = earlier[k]
            # The old five-scene Recog report is shared. The trace identifies each episode.
            expect(old, weights_sha256=train["checkpoint_sha256"], trajectory_sha256=row["trajectory_sha256"],
                   steps=str(n), success=str(win), reason=reason, receipt_sha256=row["score_sha256"],
                   video_sha256="" if row["video_sha256"] == NA else row["video_sha256"])
            require(row["receipt_sha256"] == old["receipt_sha256" if uni else "trace_sha256"], f"old receipt {k}")
        if k in archive:
            a = archive[k]
            expect(a, group=row["queue"], key=row["book"], receipt_sha256=row["receipt_sha256"],
                   checkpoint_sha256=row["checkpoint_sha256"], termination=reason,
                   video_sha256=sha(row["video_sha256"]), frames=str(n+1), score_sha256=row["score_sha256"])
            require(flag(a["success"]) == win, f"archive mismatch {k}")
            video, verification = f'{ADAPT}/{a["video"]}', ref["media_evidence"]
        else:
            a = media[row["book"]]
            expect(a, mode=row["mode"], seed=str(seed), scene=str(scene), video_sha256=row["video_sha256"])
            video, verification = a["video"], a["verification"]
        lift, slot, permutation, choice = NA, NA, NA, NA
        if uni:
            choice = material(scene)
            expect(row, choice=choice, goal="orange" if choice == "rough" else "green")
            expect(ref, choice=choice)
        else:
            lift = flag(row["correct_lift"])
            slot, permutation = geometry[scene]["target_slot"], geometry[scene]["permutation"]
            expect(row, target_slot=slot)
            expect(ref, correct_lift=str(lift), target_slot=slot)
            require(lift == int(row["target_lift_i"] != NA), f"lift timestamp {k}")
        if method == "diffusion":
            for t in range(0, n, 8):
                expect(packets[f"{scene}_diffusion_tactile", t], rng=str(dp_noise(task, scene, t)),
                       observation_frames="2")
        legacy = task == T and method == "act" and seed == 0 and QUEUE[scene] == "T1"
        decoded = int(verification in {"decoded_local", "decoded_h264_frame_count_and_pts"})
        result.append(dict(**identity(k), source="history", source_id=row["book"],
                           model_version=row["model_version"], **common, success=win, reason=reason, steps=n,
                           correct_lift=lift, target_slot=slot, permutation=permutation, choice=choice,
                           noise_seed0=dp_noise(task, scene) if method == "diffusion" else NA,
                           video=video, video_sha256=row["video_sha256"], video_decodable=1 if decoded else NA,
                           archive_ok=NA if legacy else 1, media_evidence=verification,
                           limitation=("lossy_rgb" if scene == 9000 else "no_original_images") if legacy else NA))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows = historical(args.results)
    summary = dict(episodes=len(rows), successes=sum(r["success"] for r in rows),
                   weights=len({r["checkpoint_sha256"] for r in rows}), missing=len(NEW),
                   weight_verification="registered hashes only")
    args.out.mkdir(parents=True)
    write(args.out / "history_episodes.csv", rows)
    write(args.out / "missing_episodes.csv", map(identity, sorted(NEW)))
    save_json(args.out / "history.json", summary)
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
