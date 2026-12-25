"""Verify and publish the fixed CASR development cohorts, without launching a policy or simulator."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import io
import re
import json
from pathlib import Path
from statistics import median
import tarfile

MAIN = Path("runs/casr_main_experiments")
REPORTS = MAIN/"reports"
GENERAL = MAIN/"tacmind_generalization"
BENCH = Path("runs/bench_dev_20261221")
VIS = Path("runs/isaac_visual_diagnosis")
DOCS = Path("docs/results/casr_development")
FM = ("vision", "parallel", "query", "hybrid")
RECOG = "recog/07"
MEDIA = ("nominal_success", "recog07_generalization", "recog07_scene9004")
TEXT = ("README.md", "command_index.md", "research_summary_zh.md", "d06_recommendation.md",
        "experiment_status.csv", "resources.csv")


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024*1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read(path):
    return json.loads(path.read_text())


def table(rows):
    out = io.StringIO()
    w = csv.DictWriter(out, fieldnames=list(dict.fromkeys(k for r in rows for k in r)), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return out.getvalue().encode()


def as_bool(x):
    check(str(x) in {"True", "False"}, f"missing binary status: {x}")
    return str(x) == "True"


def comparison(key, task, peer, q, p):
    """Join by preset and scene ID. No inference of independence or identical states."""
    check(set(q) == set(p) and len(q) > 0 and peer != "query", "unpaired observations")
    counts = Counter((as_bool(q[k]), as_bool(p[k])) for k in q)
    a, b = counts[True, False], counts[False, True]
    return dict(scope=key, task=task, reference=peer, n=len(q), scenes=len({k[1] for k in q}),
                query_only=a, reference_only=b, both_success=counts[True, True],
                both_failed=counts[False, False], query_minus_reference_pp=round(100*(a-b)/len(q), 4))


def paired(rows, env):
    scores = defaultdict(lambda: defaultdict(dict))
    for r in rows:
        check(r["train_seed"] == 0, "non-development seed")
        key = ("nominal", r["task"])
        token = ("nominal", r["scene_seed"])
        arm = scores[key][r["policy"]]
        check(token not in arm, "duplicate nominal")
        arm[token] = as_bool(r["success"])
    for r in env:
        if r["look"] == "nominal":
            continue
        for group in ("official_presets", r["family"]):
            arm = scores[group, RECOG][r["mode"]]
            token = r["look"], r["scene"]
            check(token not in arm, "duplicate preset")
            arm[token] = as_bool(r["success"])
    output = []
    for (group, task), arms in scores.items():
        for m, vals in arms.items():
            if m != "query":
                output.append(comparison(group, task, m, arms["query"], vals))
    per_scene = []
    for s in range(9000, 9005):
        for m in FM:
            values = [v for (_, i), v in scores["official_presets", RECOG][m].items() if i == s]
            check(len(values) == 12, "incomplete official catalog for scene")
            per_scene.append(dict(task=RECOG, scene=s, policy=m,
                nominal_success=scores["nominal", RECOG][m]["nominal", s],
                presets_completed=len(values), preset_successes=sum(values)))
    return output, per_scene


def stages(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[r["task"], r["policy"]].append(r)
    out = []
    for (task, mode), rr in groups.items():
        metrics = ()
        if task.startswith("recog/"):
            metrics = ("effective_gel_contact", "target_gel_contact", "grasp", "correct_choice",
                       "wrong_choice", "stable_correct_placement")
        if task.endswith("_classification"):
            metrics = ("grasp", "lift", "retention", "correct_classification", "correct_placement")
        row = dict(task=task, policy=mode, n=len(rr), successes=sum(as_bool(r["success"]) for r in rr))
        for k in metrics:
            row[k] = sum(as_bool(r[k]) for r in rr)
        if task.startswith("recog/"):
            for k in ("contact_events", "distinct_caps_touched", "contact_to_selection_s"):
                a = [r[k] for r in rr if r[k] is not None]
                row[k+"_n"] = len(a)
                row[k+"_median"] = median(a) if a else None
        out.append(row)
    return out


def check_presets(g):
    check(g["presets"] == 12 and not g["missing"] and g["task"] == RECOG and
          len(g["episodes"]) == 260 and len(g["runs"]) == 13, "incomplete generalization")
    seen = set()
    for row in g["episodes"]:
        k = row["look"], row["mode"], row["scene"]
        check(k not in seen and k[1] in FM and k[2] in range(9000, 9005) and row["train_seed"] == 0,
              "scene coverage")
        seen.add(k)
        arm = g["runs"][k[0]]["trials"][k[1]]
        check(row["success"] == arm["episodes"][k[2]-9000]["success"] and
              row["sha256"] == arm["results_sha256"], "inconsistent scene")
    script_names = ("scripts/tacmind_worker.py", "scripts/run_tacmind_sim.sh",
                    "scripts/eval_tacmind.py", "scripts/tacmind_rollout.py")
    previous = None
    sources = []
    for look, item in g["runs"].items():
        if look == "nominal":
            continue
        name = item["source"]
        check(name == f"std07_{look}_a", "wrong source")
        directory = BENCH/"l20"/name
        receipt = BENCH/"l20_checks"/(name+".sha256")
        for line in receipt.read_text().splitlines():
            expected, filename = line.split("  ", 1)
            check(filename.startswith("./") and ".." not in Path(filename).parts
                  and digest(directory/filename) == expected, "transfer digest: "+name)
        done = read(directory/"complete.json")
        check(not done["preview"] and not done["diagnostic"] and done["episodes"] == 20
              and done["successes"] == sum(x["totals"]["successes"] for x in item["trials"].values()),
              "invalid termination ledger")
        for mode, rec in item["trials"].items():
            check(rec["checkpoint_sha256"] == g["runs"]["nominal"]["trials"][mode]["checkpoint_sha256"]
                  and rec["results_sha256"] == digest(directory/RECOG/mode/"results.json"), "changed preset results")
        archive = BENCH/"sources"/(name+".tar")
        with tarfile.open(archive) as tar:
            code = {k: hashlib.sha256(tar.extractfile(k).read()).hexdigest() for k in script_names}
        check(previous is None or previous == code, "different simulator or worker")
        previous = code
        seal = directory/"source.sha256"
        exit_path = directory/"launcher.exit"
        if look not in ("camera_left", "lighting_warm", "scale_085"):
            check(exit_path.read_text().strip() == "0", "failed remote launch")
        if look != "scale_085":
            check(seal.read_text().strip() == digest(archive), "source archive mismatch")
        log = BENCH/"l20_checks/logs"/(name+".log")
        check(log.read_text(errors="replace").count("[RESULT] seed=") == 20, "missing trial log")
        sources.append(dict(preset=look, source=name, launcher_exit=exit_path.read_text().strip()
                            if exit_path.is_file() else None, sha256_receipt=digest(receipt),
                            complete_sha256=digest(directory/"complete.json"), log_sha256=digest(log),
                            source_archive_sha256=digest(archive), remote_source_receipt=seal.exists()))
    return sources, previous


def collect():
    inventory = read(REPORTS/"artifacts_final.json")
    main = read(REPORTS/"main_results.json")
    details = read(REPORTS/"failure_analysis.json")
    timing = read(REPORTS/"deployment_efficiency.json")
    src = read(REPORTS/"provenance.json")
    rows = details["episodes"]
    check(len(rows) == main["scored_episodes"] == 226 and len(main["nominal"]) == len(timing) == 48 and
          len(details["repeats"]) == 14 and Counter(r["benchmark"] for r in rows) ==
          {"OpenViTac": 56, "TacMind": 140, "UniVTAC": 30}, "wrong number of scored episodes")
    check(src["inventory_sha256"] == digest(REPORTS/"artifacts_final.json"), "changed inventory")
    for k, rr in (("main_results", main["nominal"]), ("failure_analysis", rows), ("deployment_efficiency", timing)):
        check(table(rr) == (REPORTS/(k+".csv")).read_bytes(), "CSV and JSON disagree: "+k)
    models = inventory["models"]
    check(len(models) == len({(m["task"], m["mode"], m["seed"]) for m in models}) == 104 and
          all(m["steps"] == 8000 and m["split"] == inventory["data"][m["task"]]["split"]
              for m in models), "training or split ledger")
    remote = [r.split()[0] for r in (REPORTS/"pi05_remote.sha256").read_text().splitlines()]
    check(len(remote) == 14 and sorted(remote) == sorted(m["checkpoint"] for m in models
          if m["evidence"] == "remote_sha256_receipt"), "remote weights")
    by_id = {(r["task"], r["policy"]): r for r in src["sources"]}
    check(len(by_id) == len(src["sources"]) == 48, "incorrect origin count")
    sources = []
    for s in main["nominal"]:
        k = s["task"], s["policy"]
        cohort = [r for r in rows if (r["task"], r["policy"]) == k]
        check(len(cohort) == s["n"] and sum(r["success"] for r in cohort) == s["successes"]
              and [r["scene_seed"] for r in cohort] == inventory["data"][s["task"]]["scenes"], "cohort changed")
        info = by_id[k]
        model = info["checkpoint_info"]
        check(model in models and s["checkpoint_sha256"] == model["checkpoint"] and model["seed"] == 0
              and digest(info["receipt"]) == info["receipt_sha256"], "invalid score origin")
        sources.append(dict(task=k[0], policy=k[1], receipt=info["receipt"], sha256=info["receipt_sha256"],
                            checkpoint=model["checkpoint"], train_revision=model["git"]))
    g = read(GENERAL/"results.json")
    audits, code = check_presets(g)
    controls = {(r["policy"], r["scene_seed"]): r["success"] for r in rows
                if r["task"] == RECOG and r["policy"] in FM}
    check(len(controls) == 20 and all(r["nominal_success"] == controls[r["mode"], r["scene"]]
          for r in g["episodes"]), "nominal control differs")
    check(all(g["runs"]["nominal"]["trials"][m]["checkpoint_sha256"] ==
              by_id[RECOG, m]["checkpoint_info"]["checkpoint"] for m in FM), "different nominal model")
    pairs, scenes = paired(rows, g["episodes"])
    media = read(REPORTS/"media_checks.json")
    check(media["new_decode"] and len(media["records"]) == media["count"] == 325
          and sum(x["decoded"] for x in media["records"]) == media["decoded_frames"]
          and all(digest(x["path"]) == x["sha256"] and x["black_count"] == 0
                  and x["codec_name"] == "h264" for x in media["records"]), "media mismatch")
    check(len(read(MAIN/"fr3_replay/replay.json")["windows"]) == 18, "wrong FR3 replay count")
    with (MAIN/"fr3_replay/paired_draw_template.csv").open() as f:
        check(Counter(x["status"] for x in csv.DictReader(f)) == {"not_executed": 36}, "changed FR3 status")
    manifest = dict(nominal=len(rows), official_presets=len(g["episodes"])-len(controls),
        nominal_checkpoints=len(by_id), training_artifacts=len(models), nominal_compiler_git=src["revision"],
        compiler_sha256=src["compiler_sha256"], inventory_sha256=src["inventory_sha256"],
        official_catalog_sha256=g["catalog_sha256"], tacmind_git=g["revision"], rollout_sources=code,
        data=inventory["data"], videos=media["count"], decoded_frames=media["decoded_frames"])
    return {"main_results.csv": table(main["nominal"]), "failure_analysis.csv": table(rows),
            "deployment_efficiency.csv": table(timing), "generalization_groups.csv": table(g["groups"]),
            "generalization_episodes.csv": table([r for r in g["episodes"] if r["look"] != "nominal"]),
            "generalization_by_scene.csv": table(scenes), "generalization_sources.csv": table(audits),
            "nominal_sources.csv": table(sources), "model_inventory.csv": table(models),
            "paired_results.csv": table(pairs), "stage_summary.csv": table(stages(rows)),
            "media_checks.csv": table(media["records"]),
            "experiment_manifest.json": (json.dumps(manifest, ensure_ascii=False, indent=2)+"\n").encode()}


def publish(files, verify):
    for p, content in files.items():
        if verify or p.exists():
            check(p.is_file() and p.read_bytes() == content, f"missing or changed destination {p}")
    for p, content in files.items():
        if not p.exists() and not verify:
            p.parent.mkdir(exist_ok=True, parents=True)
            with p.open("xb") as f:
                f.write(content)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true", help="Require identical existing files, read only")
    args = parser.parse_args()
    data = collect()
    data.update({k: (DOCS/k).read_bytes() for k in TEXT})
    for name in MEDIA:
        k = "figures/"+name+".png"
        data[k] = (REPORTS/k).read_bytes()
    for name, body in data.items():
        if name.endswith((".md", ".csv", ".json")):
            check(not re.search(rb"/home/|/data/wyx|\b172\.(?:1[6-9]|2\d|3[01])\.\d+\.\d+\b", body),
                  "private paths or hosts in "+name)
    sums = "".join(f"{hashlib.sha256(b).hexdigest()}  {k}\n" for k, b in sorted(data.items()))
    data["SHA256SUMS"] = sums.encode()
    files = {base/name: b for name, b in data.items() for base in (REPORTS, DOCS)}
    extra = [VIS/"experiment_manifest.json", VIS/"failure_analysis.csv", VIS/"README.md"]
    extra.extend(REPORTS/k for k in ("artifacts_final.json", "deployment_efficiency.json", "diagnostic_repeats.csv",
        "failure_analysis.json", "main_results.json", "media_checks.json", "m03_summary.json", "m03_physical_results.csv",
        "m03_geometry_pairs.csv", "pi05_remote.sha256", "provenance.json", "video_index.md", "figures/recog07_scene9004.json"))
    extra.extend(REPORTS/"figures"/(k+".pdf") for k in MEDIA)
    extra.append(MAIN/"fr3_act.json")
    extra.extend(MAIN/(f"openvitac_{task}/seven/physical_summary.json") for task in ("weight", "hardness"))
    extra.extend([MAIN/"tacmind_insertion/insertion_diagnostics.json",
                  MAIN/"tacmind_recog_eight/recog_diagnostics.json"])
    for base in (GENERAL, MAIN/"univtac_grasp_classify", MAIN/"fr3_replay"):
        extra.extend(p for p in base.rglob("*") if p.is_file() and p.suffix in (".json", ".csv"))
    files[REPORTS/"delivery.sha256"] = ("".join(f"{digest(p)}  {p}\n" for p in sorted(set(extra)))+
        "".join(f"{hashlib.sha256(b).hexdigest()}  {p}\n" for p,b in sorted(files.items())
                if REPORTS in p.parents)).encode()
    publish(files, args.verify)
    print("Verified 226 nominal outcomes, 240 trials across 12 presets, 104 training artifacts, 325 videos.")
    print("Validated" if args.verify else "Published", len(data), "files in each summary folder.")


if __name__ == "__main__":
    main()
