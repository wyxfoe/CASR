"""Bind the frozen model, controller and official result namespaces. No sim imports."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

ORIGIN = "adaptive_20261229_013742"
VT = "vt_baselines_20261228_173154"
BENCH = "bench_dev_20261221"
BASE = "ae61eb877813e4ac85a1f6383f8962d1ec564b39"
UPSTREAM = "c32136505ccd13ff919e7bb9623d27617e1466b2"
TM, UNI = "recog07", "univtac_grasp_classify"
ACT, DP = "ACT-Tactile", "DP-Tactile"
GROUPS = {"T1": range(9000, 9005), "T2": range(9100, 9115), "U1": range(8800, 8805)}
PENDING = "user_completed_pending_import"


def check(test, context):
    if not test:
        raise ValueError(str(context))


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(path.read_text())


def rows(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def write(path, records):
    check(records, path)
    with path.open("x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in records for k in r)),
                           lineterminator="\n")
        w.writeheader()
        w.writerows(records)


def dumps(path, value):
    with path.open("x") as f:
        json.dump(value, f, indent=2, ensure_ascii=False, sort_keys=True, allow_nan=False)
        f.write("\n")


def index(records, *fields):
    result = {}
    for r in records:
        key = tuple(r[k] for k in fields)
        check(key not in result, ("duplicate", fields, key))
        result[key] = r
    return result


def equal(r, ref, fields):
    for k in fields.split():
        check(str(r[k]) == str(ref[k]), (k, r[k], ref[k]))


def internal(data, remote):
    """Bind all terminal models to the H200 byte scan and original configuration."""
    models = rows(data / "models.csv")
    by_key = index(rows(data / "training.csv"), "task", "mode", "seed")
    paths = index(rows(data / "pathway_check.csv"), "task", "mode")
    sizes = index(rows(data / "data_splits.csv"), "task")
    specs = index(rows(data / "train_plan.csv"), "task", "mode", "train_seed")
    versions = read(data / "sources.json")
    lookup = {}
    for line in remote.read_text().splitlines():
        sha, name = line.split()
        name = "train/" + name.removeprefix("./")
        check(name not in lookup, name)
        lookup[name] = sha
    check(len(lookup) == len(models) == len(specs) == len(by_key) == 90, "training size")
    for m in models:
        t, mode, s = m["task"], m["mode"], m["seed"]
        name = m["storage_prefix"] + "/model.pt"
        tr, spec, split = by_key[t, mode, s], specs[t, mode, s], sizes[t,]
        p = paths[t, mode]
        equal(m, tr, "git checkpoint_sha256 config_hash params split_sha256 cache_sha256 receipt_sha256")
        equal(m, split, "split_sha256")
        equal(m, spec, "config_hash batch")
        check(spec["steps"] == tr["steps"] == m["updates"] == "8000" and m["batch"] == "128"
              and m["git"] == versions["train"]["revision"] and lookup[name] == m["checkpoint_sha256"]
              and m["params"] == p["active_after_isolated_test"] == m["connected_numel"]
              and m["params"] == m["active_tensor_numel"] and split["sensor_sha256"] == tr["sensor_sha256"],
              (t, mode, s, name))
        stats = json.loads(tr["stats_sha256"])
        check(all(m["stats_" + k] == stats[k] for k in ("cm", "cs", "ym", "ys")), name)
        deploy = versions["deploy"]["revision"] if t in (TM, UNI) else "not_deployed"
        yield dict(task=t, mode=mode, seed=s, version="adaptive_v1", source=ORIGIN + "/" + name,
                   git=m["git"], inference_version=deploy, steps=m["updates"], batch=m["batch"],
                   params=m["params"], config_hash=m["config_hash"], checkpoint_sha256=m["checkpoint_sha256"],
                   split_sha256=m["split_sha256"], encoder="V-JEPA2" + ("" if mode == "V" else "+TemporalAE"),
                   sensor_sha256=tr["sensor_sha256"], pathways=p["routes"], norm=tr["stats_sha256"],
                   training_receipt_sha256=m["receipt_sha256"], verified="h200_weight+train+routes",
                   input_dim=split["condition_dim"], label=split["label_origin"], noise="0")


def validate_archive(data, run, models):
    for f, h in read(data / "frozen.json").items():
        check(digest(data / f) == h, f)
    entries = index(rows(data / "episodes.csv"), "task", "mode", "seed", "scene")
    ledger = index((r for r in rows(data / "ledger.csv") if r["kind"] == "rollout"), "book")
    plan = index(rows(data / "rollout_plan.csv"), "task", "mode", "train_seed", "scene_id")
    archive = index(rows(data / "archive_index.csv"), "key")
    snap = run / "control/live_final"
    check(read(snap / "snapshot.json") == read(data.parent / "checks/snapshot.json"), "snapshot")
    check(len(entries) == len(ledger) == len(plan) == len(archive) == 660, "episode count")
    for (book,), a in archive.items():
        key = tuple(a[k] for k in ("task", "mode", "seed", "scene"))
        m = models[key[:3]]
        e, job, row = entries[key], plan[key], ledger[book,]
        check(job["queue"] == row["queue"] == a["group"] == e["queue"]
              and int(e["scene"]) in GROUPS[e["queue"]] and job["attempt"] == "1"
              and job["config_hash"] == e["config_hash"] == row["config_hash"] and job["train_hash"] == m["config_hash"]
              and m["inference_version"] == e["revision"] and job["run_id"] == ORIGIN
              and (e["split_sha256"] == m["split_sha256"] or (e["queue"] == "U1" and not e["split_sha256"])), key)
        check(row["status"] == "valid" and row["grants"] == "1" and row["executed"] == "True"
              and row["control_success"] == row["official_success"] == e["success"], book)
        equal(e, a, "checkpoint_sha256 receipt_sha256 score_sha256 success steps video_sha256")
        native = run / a["native"] / "completed.json"
        score = run / a["score"]
        transfer = snap / "receipts" / (book + ".json")
        permit = snap / "grants" / (book + "_1.json")
        media = read(snap / "media" / (book + ".json"))
        equal(a, media, "receipt_sha256 score_sha256 archive_sha256")
        check(digest(native) == e["receipt_sha256"] and digest(score) == e["score_sha256"]
              and digest(transfer) == row["control_sha256"] and digest(permit) == row["grant_sha256"]
              and m["checkpoint_sha256"] == e["checkpoint_sha256"], book)
        d, score = read(native), read(score)
        equal(e, read(permit), "task mode seed scene checkpoint_sha256 config_hash revision")
        for audit in (read(transfer), d, score.get("episode", score)):
            equal(e, audit, "mode seed scene checkpoint_sha256 steps success reason")
        hashes = d.get("hashes", d.get("sha256"))
        check(hashes["trajectory.npz"] == e["trajectory_sha256"] and
              score.get("receipt_sha256", score.get("completed_sha256")) == e["receipt_sha256"], book)
        if e["queue"].startswith("T"):
            check(score["official_valid"] and d["official_valid"] and d["archive_complete"], book)
        yield dict(book=book, protocol=ORIGIN, queue=e["queue"], task=e["task"], policy=e["mode"],
                   seed=e["seed"], scene=e["scene"], noise="0", source="reuse", success=e["success"],
                   steps=e["steps"], reason=e["reason"], checkpoint_sha256=e["checkpoint_sha256"],
                   receipt_sha256=e["receipt_sha256"], reset_sha256=hashes["reset.json"],
                   trajectory_sha256=hashes["trajectory.npz"], score_sha256=e["score_sha256"],
                   revision=e["revision"], archive_sha256=a["archive_sha256"], video_sha256=a["video_sha256"])


def files_ok(folder, checks, files):
    for k in files:
        check(digest(folder / k) == checks[k], (folder, k))


def external_models(runs):
    for seed in range(3):
        folder = runs / BENCH / "policy/act01/recog/07" / f"act_tactile_s{seed}"
        info = read(folder / "manifest.json")
        hashes = read(folder / "completed.json")["sha256"]
        files_ok(folder, hashes, hashes)
        c = info["config"]
        check((info["task"], info["adapter"], info["seed"], c["seed"], c["policy_type"], c["chunk_size"],
               c["n_action_steps"], c["action_offset"], c["steps"], c["batch_size"], c["temporal_ensemble_coeff"])
              == ("recog/07", UPSTREAM, seed, seed, "act_tactile", 16, 4, 0, 8000, 128, None), folder)
        yield dict(task=TM, mode=ACT, seed=str(seed), version="act01", source=str(folder.relative_to(runs)),
                   git=info["git"], inference_version=UPSTREAM, steps=8000, batch=128,
                   params=info["params"], config_hash=info["config_sha256"],
                   checkpoint_sha256=hashes["model.safetensors"], split_sha256=info["split_sha256"],
                   encoder="TacMind ACT-Tactile", pathways="raw RGB x2 + GSmini x2", norm=hashes["normalization.npz"],
                   training_receipt_sha256=digest(folder / "completed.json"), verified="weights+train+adapter",
                   input_dim=9, label="A[t]", noise="zero_latent")
    for arm, mode, start in (("act", ACT, 0), ("diffusion", DP, 1)):
        folder = runs / VT / "uni/models/grasp_classify" / (arm + "_s0")
        info = read(folder / "manifest.json")
        hashes = read(folder / "completed.json")["sha256"]
        files_ok(folder, hashes, ["manifest.json", "config.json", "model.safetensors", "preflight.json"])
        c = info["config"]
        check((info["policy"], info["seed"], c["prefix_start"], c["state_dim"], c["prefix"],
               c["action_offset"], c["steps"], c["batch"], c["n_obs_steps"])
              == (arm, 0, start, 8, 8, 1, 8000, 128, 1 + start)
              and c["label_offsets"] == list(range(1 - start, 17 - start))
              and info["data"]["recipe"]["image_order"] == ["front", "wrist", "left", "right"], folder)
        yield dict(task=UNI, mode=mode, seed="0", version=VT, source=str(folder.relative_to(runs)),
                   git=info["git"], inference_version=info["lerobot"], steps=8000, batch=128,
                   params=info["params"], config_hash=info["config_sha256"],
                   checkpoint_sha256=hashes["model.safetensors"], split_sha256=info["data"]["split_sha256"],
                   encoder=c["vision"], pathways="RGB x2 + rgb_marker x2", norm=str(c["stats"]),
                   training_receipt_sha256=digest(folder / "completed.json"), verified="weights+train+adapter",
                   input_dim=8, label=f"q[t+1] at index {start}", noise="zero_latent" if not start else "native_keyed")

def prior_external(runs, vt_data, models):
    old = runs / BENCH / "l20/devrecog07acta/recog/07/act_tactile"
    t1 = read(old / "results.json")
    check(t1["status"] == "completed" and t1["max_steps"] == 552 and
          t1["seeds"] == list(GROUPS["T1"]) and t1["task_id"] == 7 and
          t1["checkpoint"].endswith("/act01/recog/07/act_tactile_s0/model.safetensors"), "legacy T1")
    for ep in t1["episodes"]:
        scene = ep["seed"]
        path = old / f"scene_{scene}"
        tr = read(path / "trace.json")
        check((tr["scene_seed"], tr["train_seed"], tr["steps"], tr["mode"], tr["dt"], tr["decimation"])
              == (scene, 0, ep["steps"], "act_tactile", .05, 5)
              and ep["status"] == "completed" and not ep["perturbation"]["enabled"], scene)
        files_ok(path, tr["files"], ("reset.json", "trajectory.npz", "goals.json"))
        yield dict(queue="T1", task=TM, policy=ACT, seed="0", scene=str(scene), success=ep["success"],
                   reason="; ".join(tr["terms"]) if not ep["success"] else "official success",
                   steps=ep["steps"], checkpoint_sha256=models[TM, ACT, "0"]["checkpoint_sha256"],
                   receipt_sha256=digest(path / "trace.json"), score_sha256=digest(old / "results.json"),
                   reset_sha256=tr["files"]["reset.json"], trajectory_sha256=tr["files"]["trajectory.npz"],
                   revision=UPSTREAM, evidence=str(path.relative_to(runs)),
                   sensors="rgb.zip" if (path / "rgb.zip").is_file() else "no original frames")
    uni = runs / VT / "uni/sim"
    ev = index(rows(vt_data / "uni_evidence.csv"), "case")
    ref = index(rows(vt_data / "uni_scenes.csv"), "scene", "method")
    for arm, mode, start in (("act_tactile", ACT, 0), ("diffusion_tactile", DP, 1)):
        for scene in GROUPS["U1"]:
            case = f"{scene}_{arm}"
            path = uni / case
            r = read(path / "result.json")
            archived = ev[case,]
            files_ok(path, r["files"], ("trajectory.npz", "reset.json", "requests.json"))
            check((r["task"], r["policy"], r["train_seed"], r["scene"], r["prefix_start"],
                   r["physical_hz"], r["clock_hz"]) == ("grasp_classify", arm, 0, scene, start, 120, 60)
                  and r["checkpoint"] == models[UNI, mode, "0"]["checkpoint_sha256"] == archived["weights_sha256"]
                  and digest(path / "result.json") == archived["result_json_sha256"]
                  and digest(path / "controller.npz") == archived["controller_npz_sha256"]
                  and str(int(r["success"])) == ref[str(scene), mode]["success"], case)
            yield dict(queue="U1", task=UNI, policy=mode, seed="0", scene=str(scene), success=r["success"],
                       steps=r["steps"], reason=r["reason"], checkpoint_sha256=r["checkpoint"],
                       receipt_sha256=archived["result_json_sha256"], score_sha256=archived["result_json_sha256"],
                       reset_sha256=r["files"]["reset.json"], trajectory_sha256=r["files"]["trajectory.npz"],
                       revision=models[UNI, mode, "0"]["git"], evidence=str(path.relative_to(runs)),
                       sensors="dual_rgb+tactile")


def make_plan(models, prior):
    """A new path/name cannot restore eligibility to a key with a verdict."""
    old = index(prior, "task", "policy", "seed", "scene")
    for queue, scenes in GROUPS.items():
        task = UNI if queue == "U1" else TM
        for method, code in ((ACT, "act"), (DP, "dp")):
            for seed in ("0", "1", "2"):
                m = models.get((task, method, seed))
                for scene in scenes:
                    key = (task, method, seed, str(scene))
                    item = dict(book=f"{queue}_{code}_s{seed}_{scene}", queue=queue, task=task, policy=method,
                                seed=seed, scene=str(scene), noise="N/A", checkpoint_sha256="")
                    if m:
                        item.update(checkpoint_sha256=m["checkpoint_sha256"], noise=m["noise"])
                    if key in old:
                        check(m is not None and m["checkpoint_sha256"] == old[key]["checkpoint_sha256"], key)
                        item.update(old.pop(key), source="reuse",
                                    protocol=VT if task == UNI else "devrecog07acta")
                    elif m:
                        check(task == TM and method == ACT and not (queue == "T1" and seed == "0"), key)
                        item.update(source="confirmed_missing", protocol="act01_nominal_recog07")
                    else:
                        item.update(source="missing_weight", protocol="not_run")
                    yield item
    check(not old, old)


def preflight(out, source, runs, remote):
    data = source / ORIGIN / "data"
    entries = list(internal(data, remote)) + list(external_models(runs))
    models = index(entries, "task", "mode", "seed")
    check(len(models) == 95, "changed checkpoint inventory")
    for s in range(3):
        check(models[TM, ACT, str(s)]["split_sha256"] == models[TM, "NF", str(s)]["split_sha256"], "ACT split")
    internal_rows = list(validate_archive(data, runs / ORIGIN, models))
    priors = list(prior_external(runs, source / VT, models))
    external = list(make_plan(models, priors))
    check(len(external) == 150 and len(priors) == 15, "external inventory")
    jobs = [dict(book=r["book"], group=r["queue"], task=r["task"], seed=int(r["seed"]), scene=int(r["scene"]),
                 mode="act_tactile", checkpoint_sha256=r["checkpoint_sha256"])
            for r in external if r["source"] == "confirmed_missing"]
    check(len(jobs) == 55 and len(index(jobs, "seed", "scene")) == 55, "refuse changed external scope")
    out.mkdir(parents=True, exist_ok=False)
    write(out / "checkpoint_manifest.csv", entries)
    write(out / "internal_proof.csv", internal_rows)
    write(out / "external_inventory.csv", external)
    plan = dict(base=BASE, snapshot=read(data.parent / "checks/snapshot.json"),
                inventory={p.name: digest(p) for p in sorted(out.glob("*.csv"))},
                new_training=0, new_internal=0, offline_nf=PENDING, offline_nf_repeat=False,
                local_nf_timing="pending_user_scope_no_duplicate", prior_external=15, missing_weight=80,
                scenes_sha256=digest(data / "scenes.json"), allowed=jobs, external_additional_limit=len(jobs),
                contract="TacMind Recog07 official default 20 Hz absolute A[t] prefix 4/16 max 552",
                preexisting={"devrecog07acta": "T1 ACT-Tactile s0", VT: "U1 both VT s0"},
                exceptions="No retry of an effective final result. Quarantine conflicts.")
    dumps(out / "frozen_plan.json", plan)
    print("Verified 90 + 5 models, 660 + 15 existing finals. 55 new ACT keys. No DP-VT on Recog07.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=Path("docs/results"))
    p.add_argument("--runs", required=True, type=Path)
    p.add_argument("--remote-sha", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    preflight(args.out, args.source, args.runs, args.remote_sha)
