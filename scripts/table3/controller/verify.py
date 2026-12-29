"""Master's CPU-only rebuild from frozen training and terminal artifacts.

Does not import the scoring, training, release, or bootstrap implementations.
Use --preview for an in-progress batch. Only full releases can be compared.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import math
from pathlib import Path

import numpy as np

TAGS = ("V_CUR", "V", "NF_CUR", "NF_SHARED", "NF_POST", "NF")
USED = ("V", "NF")
SEEDS = (0, 1, 2)
SCENES = (*range(9000, 9005), *range(9100, 9115))
TESTS = {
    "V-V_CUR": dict(V=1, V_CUR=-1),
    "NF-NF_CUR": dict(NF=1, NF_CUR=-1),
    "(NF-NF_CUR)-(V-V_CUR)": dict(NF=1, NF_CUR=-1, V=-1, V_CUR=1),
    "NF-NF_SHARED": dict(NF=1, NF_SHARED=-1),
    "NF-NF_POST": dict(NF=1, NF_POST=-1),
}
FROZEN = "9d86539ab4875edc15636d6ff182fa0a87a4f2b5c3f4b66458f17a4a1b1f641e"
ISSUED = "bfbec425c99a06cc8e0864f82cbe54395dfcc42608c87fa9fbdab9e5893f130b"
METRICS = ("success", "correct_lift")


def check(ok, detail):
    if not ok:
        raise ValueError(str(detail))


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def rows(path):
    with path.open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def save(path, records):
    with path.open("x", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(records)


def audit_models(old, run):
    ctl = run/"control"
    check(sha(ctl/"frozen.json") == FROZEN, "frozen plan")
    for name, digest in read(ctl/"frozen.json").items():
        check(sha(ctl/name) == digest, name)
    reg = ctl/"registry/dispatch.json"
    check(sha(reg) == ISSUED, "registry")
    reg, parents = read(reg), read(ctl/"parents.json")
    result, fits = {}, {}
    for tag, seed in itertools.product((*USED, *(m for m in TAGS if m not in USED)), SEEDS):
        prior = tag in USED
        name = f"{tag}_s{seed}"
        base = (old if prior else run)/"train/recog07"/name
        c = read(base/"completed.json")
        m = read(base/"manifest.json")
        parent = f"{tag.split('_')[0]}_s{seed}"
        key = (tag, seed)
        for record in (c, m):
            check((record["task"], record["mode"], record["seed"], record["steps"]) ==
                  ("recog07", tag, seed, 8000), key)
        check((m["batch"], m["cond_dim"], m["horizon"], m["midpoint"]) == (128, 9, 16, 10), key)
        check((c["train"], c["val"], c["windows"], c["optimizer_steps"]) ==
              (20933, 2318, 1024000, 8000), key)
        check(c["git"] == m["git"] and c["init_sha256"] == m["init_sha256"], key)
        files = c["sha256"]
        for filename in ("manifest.json", "order.npy", "train.jsonl", "predictions.npz", "eval_val.json"):
            check(sha(base/filename) == files[filename], (key, filename))
        order = np.load(base/"order.npy", mmap_mode="r", allow_pickle=False)
        check(order.shape == (8000, 128) and order.min() >= 0 and order.max() < 20933, key)
        log = [json.loads(line) for line in (base/"train.jsonl").read_text().splitlines()]
        check(log[-1]["step"] == 8000 and all(math.isfinite(q["loss"]) for q in log), key)
        check(all(l["step"] < h["step"] for l, h in zip(log, log[1:])), key)
        digest = files["model.pt"]
        endpoint = sha(base/"completed.json")
        match = (c["streams"], c["init_sha256"], m["init_tensors"], c["stats_sha256"],
                 files["order.npy"], c["split_sha256"], c["cache_sha256"], m["sensor_sha256"])
        if prior:
            check((digest, endpoint, files["manifest.json"]) ==
                  tuple(parents[name][k] for k in ("checkpoint_sha256", "completed_sha256",
                                                   "manifest_sha256")), name)
            fits[parent] = match
        else:
            check(match == fits[parent], ("parent alignment", name))
            check(c["parent_mode"] == tag.split("_")[0] and m["ablation_id"] == tag, name)
            check(digest == sha(base/"model.pt") == reg[name]["checkpoint_sha256"], name)
            deploy = read(ctl/f"deploy_recog07_{name}.json")
            check(deploy["valid"] is True and deploy["checkpoint_sha256"] == digest, name)
            check([q["t"] for q in deploy["rows"]] == [0, 4, 52], name)
            for q in deploy["rows"]:
                check(q["exact_singleton"] and 0 <= q["arm_max_mrad"] <= 5
                      and 0 <= q["grip_max"] <= .05, name)
            mix = deploy["mixed"]
            check(mix["observer_exact"] and mix["calls"] == 20 and mix["length"] == [0, 4, 31], name)
            for k in ("raw_vs_stored", "raw_vs_validation", "stored_vs_validation"):
                check(0 <= mix[k]["arm_max_rad"] <= .005 and 0 <= mix[k]["grip_max"] <= .05, name)
        result[key] = dict(mode=tag, seed=seed, steps=c["steps"], params=c["params"],
                           checkpoint_sha256=digest, receipt_sha256=endpoint,
                           order_sha256=files["order.npy"], git=c["git"],
                           weight_check="registered_parent" if prior else "local_sha256")
    check(len({x["checkpoint_sha256"] for x in result.values()}) == 18, "duplicate model")
    return result


def lift_index(z):
    # Position of cap_horizontal root in mm, from the first measured state.
    pos = z["objects"][:, 1, :3].astype(float) * 1000
    near = np.linalg.norm(pos - z["ee"][:, :3]*1000, axis=1) <= 60
    raised = pos[:, 2] - pos[0, 2] >= 15
    loaded = np.zeros(len(pos), dtype=bool)
    for kind in ("case_force_w", "gel_force_w"):
        forces = z[kind]
        check(forces.shape == (len(pos), 5, 2, 3, 3) and np.isfinite(forces).all(), kind)
        loaded[1:] |= (forces[1:, :, :, 1, :] != 0).any(axis=(1, 2, 3))
    ok = near & raised & loaded
    starts = np.flatnonzero(ok[:-2] & ok[1:-1] & ok[2:])
    return int(starts[0]) if starts.size else None


def pose_key(reset):
    # Match compare_state's exact joint, translation and sign-invariant quaternion rule.
    parts = []
    for t in ("reset", "initial"):
        state = reset[t]
        parts.extend(state["joints"])
        for body in (*state["objects"], state["destination"]):
            parts.extend(body[:3])
            q = np.asarray(body[3:7], dtype=float)
            check(.99 <= np.linalg.norm(q) <= 1.01, "quaternion")
            parts.extend(q if q[np.argmax(abs(q))] > 0 else -q)
    check(np.isfinite(parts).all(), "non-finite reset")
    data = np.asarray(parts, dtype="<f8")
    data[data == 0.] = 0.
    return hashlib.sha256(data.tobytes()).hexdigest()


def task_result(report, goals, markers):
    steps = len(goals)
    check(1 <= steps <= 552 and len(report["episodes"]) == 1, "episode count")
    e, = report["episodes"]
    check((report["suite"], report["task_id"], report["backend"], report["max_steps"]) ==
          ("tac_recog", 7, "gsmini", 552), "suite")
    check(report["score_complete"] is True and report["status"] == "completed"
          and report["episodes_completed"] == report["episodes_requested"] == 1
          and report["control_hz"] == 20 and report["replan_every_steps"] == 4
          and report["score_type"] == "nominal" and report["development_only"] is True, "status")
    check(all(type(s["success"]) is bool for s in goals), "invalid goal")
    check(np.array_equal(markers, [s["success"] for s in goals]) and not np.any(markers[:-1]),
          "goal sequence is inconsistent")
    ok = e["success"]
    check(type(ok) is bool and ok is goals[-1]["success"] and e["steps"] == steps
          and report["successes"] == int(ok) and report["success_rate"] == float(ok),
          "official outcome")
    check((ok and e["reason"] == "shared task success monitor")
          or (not ok and e["reason"] == "policy time limit" and steps == 552), "termination")
    return int(ok)


def official(old, run, models, key):
    tag, seed, scene = key
    model = models[tag, seed]["checkpoint_sha256"]
    prior = tag in USED
    relative = Path(f"recog07/{tag}_s{seed}/{scene}")
    source = old if prior else run
    base, media = source/"rollout"/relative, source/"media"/relative
    rec = read(base/"completed.json")
    digest = sha(base/"completed.json")
    check((rec["mode"], rec["seed"], rec["scene"]) == key and
          rec["scene_seed"] == scene and rec["train_seed"] == seed and
          rec["checkpoint_sha256"] == model and rec["task"] == "recog07", key)
    check(rec["consumed"] is rec["official_valid"] is rec["archive_complete"] is True
          and not rec["gaps"] and rec["geometry"]["matches"], key)
    hashes = rec["sha256"]
    check({"trajectory.npz", "results.json", "plans.npz", "goals.json", "events.jsonl",
           "frames.json", "requests.json", "reset.json"}.issubset(hashes), key)
    cameras = {f"raw/{x}.rgb" for x in ("agentview", "wristview", "gsmini_left", "gsmini_right")}
    check({k for k in hashes if k.startswith("raw/")} == cameras, key)
    for name, h in hashes.items():
        check(Path(name).as_posix() == name and not name.startswith("/") and
              ".." not in Path(name).parts, name)
        if name not in cameras:
            check(sha(base/name) == h, (key, name))
    report, goals = read(base/"results.json"), read(base/"goals.json")
    n = len(goals)
    check((report["model"], report["train_seed"], report["seeds"]) == (tag, seed, [scene])
          and report["revision"] == rec["revision"] and report["checkpoint_sha256"] == model, key)
    reset = read(base/"reset.json")
    check(reset["object_names"] == ["cap_smooth", "cap_horizontal", "cap_crosshatch"]
          and (reset["decimation"], reset["dt"], reset["physics_dt"]) == (5, .05, .01), key)
    check(rec["steps"] == n and rec["frames"] == n+1 and rec["requests"] == (n+3)//4, key)
    with np.load(base/"trajectory.npz", allow_pickle=False) as z, \
            np.load(base/"plans.npz", allow_pickle=False) as p:
        success = task_result(report, goals, z["success"])
        lift = lift_index(z)
        check(z["joints"].shape == (n+1, 9) and np.all(np.diff(z["sim_step"]) == 1), key)
        for k in ("joints", "objects", "destination"):
            check(np.array_equal(reset["initial"][k], z[k][0]), (key, k))
        plans = p["target"]
        check(plans.shape == ((n+3)//4, 16, 8) and np.isfinite(plans).all()
              and np.array_equal(plans, z["predicted_chunks"])
              and np.array_equal(p["t"], np.arange(0, n, 4))
              and np.array_equal(plans[:, :4].reshape(-1, 8)[:n], z["raw_targets"]), key)
        noise = hashlib.sha256(p["noise"][0].tobytes()).hexdigest()
    check(rec["reason"] == report["episodes"][0]["reason"] and
          rec["success"] is bool(success) and report["episodes"][0]["seed"] == scene, key)
    score = read(media/"score.json")
    check(score["receipt_sha256"] == digest and score["native_sha256"] == hashes["results.json"], key)
    obj, e = score["objects"][1], score["episode"]
    check(obj["cap"] == "cap_horizontal" and obj["lift_i"] == lift == e["target_lift_i"]
          and int(lift is not None) == e["correct_lift"] and e["success"] == success, key)
    check(score["initial"] == reset["initial"] and score["reset"] == reset["reset"], key)
    movie = sha(media/"video.mp4")
    vid = score["video"]
    check((vid["sha256"], vid["decoded_frames"], vid["fps"], vid["codec"],
           vid["pts_checked"]) == (movie, n+1, 20, "h264", True), key)
    archive = ""
    if not prior:
        ctl = run/"control"
        token = f"{tag}_s{seed}_{scene}"
        end = read(ctl/"finals"/(token+".json"))
        job = end["job"]
        check(end["claimed"]["dispatch"] == ISSUED and end["claimed"]["issuer"] == "master"
              and end["native"] == hashes["results.json"] and end["receipt"] == digest
              and end["success"] == success and end["steps"] == n and job["attempt"] == 1, key)
        check(all(job[k] == rec[k] for k in ("mode", "seed", "scene", "checkpoint_sha256",
                                              "protocol_sha256", "train_revision", "config_hash")), key)
        mark = ctl/"collected"/(token+".json")
        proof = read(mark)
        check(proof["verified"] is True and proof["mirrors"] == 2
              and proof["members_verified"] == len(hashes)+1 and proof["receipt_sha256"] == digest
              and proof["movie_sha256"] == movie and proof["score_sha256"] == sha(media/"score.json")
              and proof["frames"] == n+1 and proof["correct_lift"] == int(lift is not None)
              and proof["success"] == success and proof["key"] == token, key)
        archive = proof["archive_sha256"]
        if job["order"] >= 4:
            check(read(ctl/"collected"/(token+".migrated.json"))["sha256"] == sha(mark), key)
        else:
            check(sha(run/proof["archive"]) == archive, key)
    first = score["first"]["raw"]
    check(set(first) == {Path(x).stem for x in cameras}, key)
    return dict(mode=tag, seed=seed, scene=scene, correct_lift=int(lift is not None),
                target_lift_i=lift, success=success, steps=n, receipt_sha256=digest,
                results_sha256=hashes["results.json"], checkpoint_sha256=model,
                trajectory_sha256=hashes["trajectory.npz"], noise_sha256=noise, pose=pose_key(reset),
                video_sha256=movie, archive_sha256=archive,
                camera_pair=hashlib.sha256((first["agentview"]+first["wristview"]).encode()).hexdigest())


def summarize(episodes):
    """Resample scene rows together, retaining all policies and train seeds."""
    # The same little-endian seed indices are used for all outcomes.
    sample = np.random.default_rng(20261230).integers(20, size=(10_000, 20))
    identity = hashlib.sha256(sample.astype("<i8").tobytes()).hexdigest()
    summaries = []
    for contrast, weights in TESTS.items():
        for metric in METRICS:
            for sub, train in itertools.product(("all", "strict"), ("all", *SEEDS)):
                mask = np.zeros((20, 3), dtype=bool)
                diff = np.zeros((20, 3), dtype=np.int64)
                for i, scene in enumerate(SCENES):
                    for seed in SEEDS:
                        if train != "all" and train != seed:
                            continue
                        matched = [episodes[(tag, seed, scene)] for tag in weights]
                        if sub == "strict" and len({e["pose"] for e in matched}) != 1:
                            continue
                        mask[i, seed] = True
                        diff[i, seed] = sum(w * row[metric] for w, row in zip(weights.values(), matched))
                size = int(mask.sum())
                total = int(diff.sum())
                denominator = mask.sum(1)[sample].sum(1)
                numerator = diff.sum(1)[sample].sum(1)
                retain = denominator > 0
                if size and retain.any():
                    rates = 100. * numerator[retain] / denominator[retain]
                    lo, hi = np.quantile(rates, [.025, .975])
                else:
                    lo = hi = None
                singles = len(weights) == 2
                summaries.append(dict(contrast=contrast, metric=metric, subset=sub, seed=train,
                                      pairs=size, delta_pp=total*100/size if size else None,
                                      wins=int((diff[mask] > 0).sum()) if singles and size else None,
                                      ties=int((diff[mask] == 0).sum()) if singles and size else None,
                                      losses=int((diff[mask] < 0).sum()) if singles and size else None,
                                      ci95_low_pp=lo, ci95_high_pp=hi, valid_draws=int(retain.sum()),
                                      indices_sha256=identity))
    return summaries


def tabulate(models, episodes, out, preview=False):
    check(not out.exists(), "new output directory required")
    check(set(models) == set(itertools.product(TAGS, SEEDS)), "model matrix")
    if not preview:
        check(set(episodes) == set(itertools.product(TAGS, SEEDS, SCENES)), "episode matrix")
    check(len(episodes) == len({r["receipt_sha256"] for r in episodes.values()}), "duplicate receipt")
    for (tag, seed, scene), row in episodes.items():
        check(row["checkpoint_sha256"] == models[tag, seed]["checkpoint_sha256"], "weight link")
        check(all(row[k] in (0, 1) for k in METRICS), "missing metric")
        check(bool(row["correct_lift"]) == (row["target_lift_i"] not in (None, "")), "lift event")
    for seed, scene in itertools.product(SEEDS, SCENES):
        check(len({e["noise_sha256"] for e in episodes.values()
                   if (e["seed"], e["scene"]) == (seed, scene)}) == 1, ("noise", seed, scene))
    totals = []
    for mode, seed in itertools.product(TAGS, ("all", *SEEDS)):
        chunk = [e for e in episodes.values() if e["mode"] == mode
                 and (seed == "all" or e["seed"] == seed)]
        totals.append(dict(mode=mode, seed=seed, n=len(chunk),
                           **{metric: sum(e[metric] for e in chunk) for metric in METRICS}))
    for mode, lifts, successes in (("V", 48, 38), ("NF", 33, 28)):
        row, = [t for t in totals if (t["mode"], t["seed"]) == (mode, "all")]
        check((row["n"], row["correct_lift"], row["success"]) == (60, lifts, successes), mode)
    out.mkdir(parents=True)
    save(out/"models.csv", list(models.values()))
    save(out/"episodes.csv", list(episodes.values()))
    save(out/"counts.csv", totals)
    if not preview:
        save(out/"effects.csv", summarize(episodes))


def from_public(folder, out):
    """Regenerate counts and effects from the master's sanitized rows alone."""
    endpoints = rows(folder/"models.csv")
    records = rows(folder/"episodes.csv")
    check(len(endpoints) == 18 and len(records) == 360, "required coverage")
    models = {(r["mode"], int(r["seed"])): r for r in endpoints}
    episodes = {}
    for item in records:
        for key in ("seed", "scene", *METRICS):
            item[key] = int(item[key])
        episodes[item["mode"], item["seed"], item["scene"]] = item
    tabulate(models, episodes, out)
    for f in ("models.csv", "episodes.csv", "effects.csv", "counts.csv"):
        check(sha(folder/f) == sha(out/f), ("independent master result", f))


def rebuild(run, old, out, preview):
    check(not out.exists(), "new output directory required")
    models = audit_models(old, run)
    episodes = {}
    keys = list(itertools.product(TAGS, SEEDS, SCENES))
    for tag, seed, scene in keys:
        key = tag, seed, scene
        if preview and tag not in USED:
            token = f"{tag}_s{seed}_{scene}"
            tail = ".json" if (seed, scene) == (0, 9000) else ".migrated.json"
            if not (run/"control/collected"/(token+tail)).exists():
                continue
        episodes[key] = official(old, run, models, key)
    if not preview:
        check(len(episodes) == 360, "incomplete")
        ctl = run/"control"
        expected = {f"{m}_s{s}_{b}.json" for m, s, b in keys if m not in USED}
        for sub in ("collected", "finals"):
            check({p.name for p in (ctl/sub).glob("*.json") if not p.name.endswith(".migrated.json")} ==
                  expected, (sub, "unexpected termination keys"))
    tabulate(models, episodes, out, preview)
    print(f"{len(models)} training identities, {len(episodes)} raw terminal checks.")


def compare(data, reference):
    def by(path, fields, count):
        values = rows(path)
        table = {tuple(x[c] for c in fields.split()): x for x in values}
        check(len(values) == len(table) == count, (path, len(values)))
        return table

    for file_a, file_b, key, n, verify in (
        ("models", "models", "mode seed", 18,
         "steps params checkpoint_sha256 receipt_sha256 order_sha256 git"),
        ("episodes", "per_episode", "mode seed scene", 360,
         "correct_lift success target_lift_i steps receipt_sha256 results_sha256 "
         "checkpoint_sha256 trajectory_sha256"),
        ("effects", "paired_effects", "contrast metric subset seed", 80,
         "pairs wins ties losses delta_pp ci95_low_pp ci95_high_pp valid_draws indices_sha256"),
    ):
        a, b = by(data/(file_a+".csv"), key, n), by(reference/(file_b+".csv"), key, n)
        check(set(a) == set(b), file_a)
        for k, row in a.items():
            for field in verify.split():
                x, y = row[field], b[k][field]
                if x == y:
                    continue
                check(field.endswith("_pp") and x and y and abs(float(x)-float(y)) < 1e-8,
                      (file_a, k, field, x, y))
    overall = by(reference/"table3.csv", "mode", 6)
    groups = by(reference/"per_seed.csv", "mode seed", 18)
    check([m for m, in overall] == list(TAGS), "row order")
    for (tag, seed), a in by(data/"counts.csv", "mode seed", 24).items():
        b = overall[tag,] if seed == "all" else groups[tag, seed]
        check(a["n"] == b["terminals"] == ("60" if seed == "all" else "20"), (tag, seed))
        for metric in METRICS:
            check(a["n"] == b[metric+"_den"] and a[metric] == b[metric+"_num"], metric)
            exact = 100*int(a[metric])/int(a["n"])
            check(f"{exact:.1f}" == f"{float(b[metric+'_pct']):.1f}", metric)
    print("Agreement on all 18 models, 360 paired outcomes, 24 denominators and 80 contrast rows.")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", type=Path)
    ap.add_argument("--adaptive", type=Path)
    ap.add_argument("--public", type=Path, help="Sanitized master evidence")
    ap.add_argument("--out", type=Path, required=True, help="Fresh output or previously computed master tables")
    ap.add_argument("--preview", action="store_true")
    ap.add_argument("--compare", type=Path, help="Compare existing master tables against an independent rebuild")
    args = ap.parse_args()
    if args.compare:
        check(not (args.run or args.adaptive or args.preview or args.public), "compare separately")
        compare(args.out, args.compare)
    elif args.public:
        check(not (args.run or args.adaptive or args.preview), "public rebuild separately")
        from_public(args.public, args.out)
    else:
        check(args.run and args.adaptive, "run and adaptive required")
        rebuild(args.run, args.adaptive, args.out, args.preview)


if __name__ == "__main__":
    main()
