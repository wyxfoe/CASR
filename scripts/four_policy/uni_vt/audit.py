"""Reconcile sealed U1 s0 evidence, without loading a policy or requesting any new actions."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from safetensors import safe_open

from audit_univtac_vt import group
from four_policy.uni_vt.worker import ANCHORS, verify_archive
from train_univtac_vt import load_bank, sample_seed
from univtac_data import SEEDS
from univtac_vt_data import EXEC, NTRAIN, NVAL, SPLIT, start
from univtac_vt_protocol import CASES, indices, seed_for
from vt_baselines.common import ARMS, KEYS, UNI, check, digest, read, sha, write

NAMES = {"act": "ACT-Tactile", "diffusion": "DP-Tactile"}
PAPER = {"act": "ACT-VT", "diffusion": "DP-VT"}


def records(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def save_rows(path, rows):
    with path.open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def one(rows, **values):
    selected = [r for r in rows if all(r[k] == str(v) for k, v in values.items())]
    check(len(selected) == 1, f"ambiguous or missing record {values}")
    return selected[0]


def check_tensors(folder, method, bank, meta):
    """Inspect trained buffers and backbone layout directly on CPU, without model construction."""
    with safe_open(folder / "model.safetensors", framework="np") as tensors:
        for layer, keys in [("normalize_inputs", ("observation.state", *KEYS)),
                            ("normalize_targets", ("action",)), ("unnormalize_outputs", ("action",))]:
            for k in keys:
                for op, expected in bank["stats"][k].items():
                    name = f"{layer}.buffer_{k.replace('.', '_')}.{op}"
                    np.testing.assert_array_equal(tensors.get_tensor(name), expected)
                    np.testing.assert_array_equal(meta["config"]["stats"][k][op], expected)
        if method == "act":
            stems = [tensors.get_tensor(f"model.backbone.{slot}.conv1.weight")
                     for slot in ("rgb", "left", "right")]
            check(all(x.shape == (64, 3, 7, 7) for x in stems) and
                  not np.array_equal(stems[1], stems[2]), "missing independent ACT tactile stems")
        else:
            # 128 time features + two observations of 8 states and 4 x 32 x 2 keypoints.
            film = "diffusion.unet.down_modules.0.0.cond_encoder.1.weight"
            check(tensors.get_slice(film).get_shape() == [1024, 128 + 2*(8+4*32*2)] and
                  tensors.get_slice("diffusion.rgb_encoder.backbone.0.weight").get_shape() == [64, 3, 7, 7],
                  "wrong DP shared encoder or FiLM layout")


def check_training(root, method, bank, paper):
    name = f"{method}_s0"
    folder = root / "models" / UNI / name
    meta, weight, val = verify_archive(folder, method, 0, bank)
    check_tensors(folder, method, bank, meta)
    ref = one(paper, task=UNI, method=NAMES[method], seed=0, cohort="VT")
    check(ref["weights_sha256"] == weight and ref["config_sha256"] == meta["config_sha256"] and
          ref["completed_sha256"] == sha(folder / "completed.json") and
          ref["manifest_sha256"] == sha(folder / "manifest.json") and
          ref["split_sha256"] == SPLIT and ref["train_revision"] == meta["git"] and
          ref["order_sha256"] == meta["order_sha256"] and
          ref["predictions_sha256"] == sha(folder / "val.npz"), "s0 public checkpoint mismatch")
    original = root / "preflight" / UNI / meta["git"] / (name+".json")
    check(sha(original) == sha(folder / "preflight.json"), "preflight receipt mismatch")
    ev = read(original)["evidence"]
    check(ev["reload_max_error"] == 0 and ev["inverse_max_error"] <= 2e-6 and
          (method == "act" or ev["fixed_draw_max_error"] == 0), "failed original preflight")
    log_hashes = {}
    for phase in ("check", "train"):
        log = root.parent / "logs" / f"{UNI}_{name}_{phase}_u1.log"
        header = f"PREFLIGHT {UNI} {method} 0 " if phase == "check" else "COMPLETE "
        check(log.with_suffix(".rc").read_text().strip() == "0" and
              any(x.startswith(header) for x in log.read_text().splitlines()), "s0 training log")
        log_hashes[phase+"_log_sha256"] = sha(log)
    (deploy,) = (root / "logs").glob("check.*/check.log")
    line = f"VERIFIED {method} {weight} first, adjacent and second plan [0.0, 0.0, 0.0]"
    check(line in deploy.read_text().splitlines() and all((deploy.parent / k).read_text().strip() == "0"
          for k in ("exit_code", "python.rc")), "s0 archived worker check")
    return dict(method=method, paper=PAPER[method], train_seed=0, weights_sha256=weight,
                config_sha256=meta["config_sha256"], initialization_sha256=meta["initialization_sha256"],
                stats_sha256=digest(meta["config"]["stats"]), split_sha256=SPLIT,
                order_sha256=meta["order_sha256"], data_sha256=meta["data_sha256"],
                validation_sha256=ref["predictions_sha256"], validation_count=NVAL,
                validation_episode=int(val["ids"][0, 0]), validation_t=list(ANCHORS),
                validation_seeds=val["noise_seed"][list(ANCHORS)].tolist(),
                archived_reload_max_error=ev["reload_max_error"], archived_worker_max_error=0.,
                archived_worker_log_sha256=sha(deploy), **log_hashes)


def noise(scene, t):
    payload = f"0/grasp_classify/{scene}/{t}/rgb_dev".encode("ascii")
    return int.from_bytes(hashlib.sha256(payload).digest()[:4], "little")


def audit(root, results, out):
    nf = results / "paper_nf_20261229_210100"
    old = results / "vt_baselines_20261228_173154"
    checkpoints = records(nf / "external/checkpoint_manifest.csv")
    external = records(nf / "external/per_episode.csv")
    terminals = records(nf / "tables/per_episode.csv")
    packets = records(old / "uni_packets.csv")
    bank = load_bank(root / "cache", "cpu")
    models = {method: check_training(root, method, bank, checkpoints) for method in ARMS}
    check(models["act"]["stats_sha256"] == models["diffusion"]["stats_sha256"], "normalizer drift")
    all_results = read(root / "sim/complete.json")
    check(all_results["episodes"] == len(CASES) == len(all_results["results"]), "U1 count")
    episodes, requests = [], []
    for scene in SEEDS:
        cases = [case for case, (s, _) in CASES.items() if s == scene]
        # Original CPU checks for the poses, every PNG, marker tensors, readbacks and sliced actions.
        rows, _ = group(root / "sim", root / "models", None, cases)
        for case, row in rows.items():
            method = CASES[case][1]
            folder = root / "sim" / case
            result = row["result"]
            check(result == all_results["results"][case] and result["checkpoint"] ==
                  models[method]["weights_sha256"] and row["official_recomputed"], "raw terminal mismatch")
            a = one(external, queue="U1", seed=0, scene=scene, method=NAMES[method], cohort="VT")
            b = one(terminals, queue="U1", seed=0, scene=scene, mode=NAMES[method])
            check(a["receipt_sha256"] == b["receipt_sha256"] == row["result_sha256"] and
                  a["weights_sha256"] == b["checkpoint_sha256"] == result["checkpoint"] and
                  a["trajectory_sha256"] == b["trajectory_sha256"] == result["files"]["trajectory.npz"] and
                  a["success"] == b["success"] == str(int(result["success"])) and
                  a["steps"] == b["steps"] == str(result["steps"]) and
                  a["choice"] == b["choice"] == result["choice"], "conflicting U1 terminal")
            reset = read(folder / "reset.json")
            episodes.append(dict(method=method, paper=PAPER[method], train_seed=0, scene=scene,
                                 success=int(result["success"]), reason=result["reason"], steps=result["steps"],
                                 requests=result["replans"], material=result["choice"], goal=result["goal"],
                                 reset_q_rad_m=json.dumps(reset["q"]), reset_item_pose=json.dumps(reset["item"]),
                                 receipt_sha256=row["result_sha256"], weight_sha256=result["checkpoint"],
                                 trajectory_sha256=a["trajectory_sha256"], reset_sha256=result["files"]["reset.json"]))
            for t in range(0, result["steps"], EXEC):
                path = folder / "requests" / f"{t:04d}.npz"
                ref = one(packets, case=case, step=t)
                with np.load(path, allow_pickle=False) as z:
                    rng = noise(scene, t)
                    check(int(z["rng"]) == int(ref["rng"]) == rng == seed_for(scene, t) ==
                          sample_seed(UNI, scene, t) and sha(path) == ref["request_sha256"] and
                          z["images_sha"].tobytes().hex() == ref["images_sha256"] and
                          z["normalized_sha"].tobytes().hex() == ref["input_sha256"] and
                          np.all(z["features_var"] > 0), "incorrect noise or sensor evidence")
                    check(int(ref["observation_frames"]) == len(z["raw"]) == 1+start(method) and
                          float(ref["left_feature_var_min"]) == float(z["features_var"][:, 2].min()) and
                          float(ref["right_feature_var_min"]) == float(z["features_var"][:, 3].min()) and
                          float(ref["compute_ms"]) == float(z["compute_ms"]) and
                          float(ref["rtt_ms"]) == float(z["worker_ms"]), "s0 packet ledger mismatch")
                    requests.append(dict(method=method, train_seed=0, scene=scene, t=t,
                                         observation_indices="|".join(map(str, indices(method, t))),
                                         prefix_start=start(method), rng=rng, draw=int(method == "diffusion"),
                                         request_sha256=ref["request_sha256"], input_sha256=ref["input_sha256"]))
    check(len(requests) == len(packets) and len(episodes) == len(CASES), "extra or missing U1 receipts")
    summary = dict(task=UNI, models=models, train=NTRAIN, val=NVAL, statistics_frames=bank["meta"]["statistics_frames"],
                   unique_episodes=len(episodes), requests=len(requests), steps=sum(x["steps"] for x in episodes),
                   raw_png=4*sum(x["steps"]+1 for x in episodes), new_inferences=0, new_rollouts=0,
                   counts={m: dict(success=sum(x["success"] for x in episodes if x["method"] == m),
                                   episodes=sum(x["method"] == m for x in episodes),
                                   requests=sum(x["method"] == m for x in requests)) for m in ARMS})
    out.mkdir(parents=True, exist_ok=False)
    save_rows(out / "episodes.csv", episodes)
    save_rows(out / "requests.csv", requests)
    write(out / "summary.json", summary)
    write(out / "READY", {p.name: sha(p) for p in sorted(out.iterdir())})
    print("VERIFIED", summary["counts"], out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--uni", type=Path, required=True, help="archived VT uni/ with cache, models and sim")
    parser.add_argument("--results", type=Path, default=Path(__file__).resolve().parents[3] / "docs/results")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    audit(args.uni, args.results, args.out)
