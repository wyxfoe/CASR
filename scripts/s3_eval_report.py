"""Re-score S3 raw traces, check video decodes and export compact comparison tables."""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from campaign_shared import SCENES, digest
from casr_movie import verify as decode
from fm_boundary_audit import save_json, table
from fm_vision_probe import read
from s3_campaign_contract import LABELS, MODES, OLD_RUN, PAD, read_job, vision_job
from s3_eval_metrics import chronology, episode, group, latency, pairs
from s3_eval_verify import audit
from tacmind_rollout import checksum, require
from verify_fm_campaign import read_npz


def check_plan(run):
    lock = read(run / "orchestrator/protocol_lock.json")
    require(lock == {name: checksum(run / name) for name in ("protocol.json", "plan.json")}, "changed protocol")
    protocol, plan = read(run / "protocol.json"), read(run / "plan.json")
    require(protocol["plan_digest"] == digest(plan) and protocol["run_id"] == run.name == plan["run_id"]
            and protocol["reference_job"] == plan["reference"]["job"] == vision_job()
            and plan["reference"]["read_only"] is True and protocol["scenes"] == list(SCENES)
            and protocol["classes"] == {str(k): v for k, v in LABELS.items()} and protocol["targets"] == PAD
            and protocol["gates_mrad"] == dict(second_max=[20, 25, 1], full_mean=1.1,
                                                 max_rewrite=50, max_jump=50, max_step_mae=5)
            and [(r["mode"], r["scene"]) for r in plan["new_episodes"]] ==
            [(m, s) for m in MODES if m != "vision" for s in SCENES], "not the sealed S3 comparison")
    return lock


def paths(evidence, run, mode, verified_root):
    """Resolve every job and attempt explicitly. Vision is confined to the previous archive."""
    if mode == "vision":
        batch = evidence / "runs" / OLD_RUN
        base = batch / "b/s3"
        spec = vision_job()
        candidate, checked = base / "train", base / "verified"
    else:
        batch = run
        base = run / "eval" / mode / "01"
        spec = read_job(base / "job.json")
        pin = read(run / "orchestrator/eval_pin.json")
        train_pin = read(run / "orchestrator/train_pin.json")
        require(spec["mode"] == mode and spec["run_id"] == run.name == pin["run_id"] == train_pin["run_id"]
                and pin["git"] == spec["source_sha"] and train_pin["git"] == spec["train_sha"]
                and pin["archive"] == (base / "sim/source.sha256").read_text().strip(), "wrong frozen job")
        candidate = run / "train" / mode / "01/train"
        checked = base / "verified" if verified_root is None else verified_root / mode
    meta = batch / "orchestrator/jobs" / spec["job_id"] / "01/model/meta"
    return spec, base, candidate, checked, meta


def videos(checked, spec, sources, episodes):
    manifest = read(checked / "manifest.json")
    require(manifest["job"] == spec and manifest["episodes"] == len(sources) == len(episodes) == 5
            and manifest["successes"] == sum(r["success"] for r in episodes)
            and manifest["requests"] == sum(r["requests"] for r in episodes)
            and manifest["strict_all"] == sum(r["strict_all"] == 1 for r in episodes)
            and manifest["strict_second"] == sum(r["strict_second"] == 1 for r in episodes)
            and manifest["files"]["decisions.csv"] == checksum(checked / "decisions.csv"),
            "verification manifest does not match raw outcomes")
    with (checked / "decisions.csv").open() as f:
        decisions = list(csv.DictReader(f))
    require([int(r["scene"]) for r in decisions] == list(SCENES)
            and [r["scene"] for r in manifest["videos"]] == list(SCENES), "wrong video order")
    rows = []
    for (folder, info, _), r, d, receipt in zip(sources, episodes, decisions, manifest["videos"]):
        scene, mode = r["scene"], r["mode"]
        require(d["mode"] == mode and d["hash"] == r["trace_sha256"] and
                d["result_sha256"] == r["result_sha256"] and d["checkpoint_sha256"] == r["weights_sha256"]
                and int(d["success"]) == r["success"] and float(d["all_mae_mrad"]) == r["all_mae"],
                "delivered scores disagree")
        name = f'videos/{spec["job_id"]}_{scene}_{mode}.mp4'
        movie = checked / name
        receipt_file = movie.with_suffix(".json")
        require(receipt["path"] == name and receipt["job"] == spec and receipt == read(receipt_file)
                and receipt["result"] == info["result_sha256"] and receipt["source"] == checksum(folder / "rgb.zip")
                and checksum(receipt_file) == manifest["files"][str(receipt_file.relative_to(checked))]
                and receipt["video"]["sha256"] == manifest["files"][name], "wrong video identity")
        verified = decode(movie, r["steps"]+1, 60, 100)
        require(verified["sha256"] == receipt["video"]["sha256"] and
                verified["decoded"] == receipt["video"]["decoded"], "video mismatch")
        rows.append(dict(mode=mode, scene=scene, run_id=r["run_id"], historical=r["historical"],
                         job_id=spec["job_id"], attempt=r["attempt"], first_pad=r["first_pad"],
                         first_pad_state=r["first_pad_state"], success=r["success"], terminal_state=r["steps"],
                         fps=60, frames=verified["decoded"], duration_s=verified["duration"], path=str(movie),
                         sha256=verified["sha256"], source=str(folder / "rgb.zip"), source_sha256=receipt["source"],
                         trace_sha256=r["trace_sha256"], result_sha256=r["result_sha256"]))
    return rows


def video_index(path, rows):
    lines = ["# S3 单策略录像", "",
             "每段包含头部、腕部和双指图像，以 60 fps 播放。首帧为预抓持后的状态 0。"
             "首次完整到垫与官方成功分列。帧数含初态，提前结束后不补帧。"
             "历史 Vision 沿用原始单路录像。视频与来源的完整哈希见同目录 videos.csv。",
             "", "|策略|场景|首达垫位与状态|成功|终态|解码帧数|录像|",
             "|---|---:|---|---|---:|---:|---|"]
    for r in rows:
        pad = {"orange": "橙", "green": "绿", "none": "均未达"}[r["first_pad"]]
        hit = pad if r["first_pad_state"] is None else f'{pad} {r["first_pad_state"]}'
        mode = r["mode"].title() + ("（历史）" if r["historical"] else "")
        ok = "是" if r["success"] else "否"
        lines.append(f'|{mode}|{r["scene"]}|{hit}|{ok}|{r["terminal_state"]}|{r["frames"]}|'
                     f'[MP4](<{r["path"]}>)|')
    with path.open("x", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def collect(evidence, run, modes, verified_root):
    records, raw, hashes = defaultdict(list), {}, {}
    original = evidence / "runs/univtac_20261223"
    for mode in modes:
        spec, base, candidate, checked, meta = paths(evidence, run, mode, verified_root)
        tables, sources = audit(original, base, spec, candidate, meta / "exit_code", meta / "model.log")
        scores = []
        for r, (folder, info, _) in zip(tables["episodes"], sources, strict=True):
            scene = r["scene"]
            require(scene == info["scene"] and (mode, scene) not in raw, "duplicate trial")
            z = read_npz(folder / "trajectory.npz")
            require(r["trace_sha256"] == checksum(folder / "trajectory.npz"), "trace changed after audit")
            press = read_npz(folder / "controller.npz")["press_mm"]
            requests = [p for p in tables["requests"] if p["scene"] == scene]
            result, curve = episode(r, z, press, requests)
            receipt = base / "inputs" / f'{spec["job_id"]}_{scene}_{mode}.json'
            result.update(config_sha256=spec["config_sha256"], git_sha=spec["source_sha"],
                          source_sha=spec["source_sha"], video_name=receipt.stem+".mp4",
                          train_git_sha=read(candidate / "manifest.json")["git"], cond_dim=spec["cond_dim"],
                          seed=spec["train_seed"], step=spec["steps"], input_sha256=checksum(receipt),
                          inputs_sha256=checksum(base / "inputs/inputs.json"))
            records["events"].extend(chronology(result, curve))
            raw[mode, scene] = z
            records["projection"].extend(curve)
            scores.append(result)
        summary, by_class = group(scores)
        if mode == "vision":
            require(summary["success"] == 2 and summary["rough_success"] == 0 and summary["plain_success"] == 2
                    and summary["green"] == summary["strict_all"] == 5
                    and abs(summary["all_mae_median"]-.229) < .001, "historical discrepancy")
        records["episodes"].extend(scores)
        records["summary"].append(dict(**summary, **latency(tables["requests"])))
        records["classes"].extend(by_class)
        records["videos"].extend(videos(checked, spec, sources, scores))
        records["reset"].extend(tables["reset"])
        records["validation"].extend(tables["validation"])
        records["requests"].extend({k: p[k] for k in ("mode", "scene", "t", "compute_ms", "worker_ms",
                                  "query_l2", "direct_l2", "casr_l2", "gate", "calls", "sha256", "file")}
                                   for p in tables["requests"])
        evidence_files = [base / "job.json", base / "inputs/inputs.json", base / "sim/plan.json",
                          base / "sim/complete.json", base / "sim/sim.log", base / "sim/exit_code",
                          meta / "model.log", meta / "exit_code", checked / "manifest.json",
                          candidate / "completed.json", candidate / "policy.pt",
                          (base if mode == "vision" else candidate) / "train_verified.json"]
        evidence_files.extend(d / "native/metadata.json" for d, _, _ in sources)
        hashes[mode] = {str(f): checksum(f) for f in evidence_files}
        print("SCORED", mode, summary["success"], summary["first_correct"], summary["strict_all"], flush=True)
    require(len({r["weights_sha256"] for r in records["episodes"]}) == len(modes), "shared checkpoint")
    if modes == MODES:
        records["pairs"] = pairs(records["episodes"], raw)
        require(len(records["pairs"]) == 15, "missing reset comparisons")
    return records, hashes


def report(evidence, run, out, verified_root=None, vision_only=False):
    require(not out.exists(), "report destination already exists")
    lock = check_plan(run)
    modes = ("vision",) if vision_only else MODES
    tables, hashes = collect(evidence.resolve(), run.resolve(), modes,
                             verified_root.resolve() if verified_root else None)
    from s3_eval_plot import plot
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".s3-report-", dir=out.parent) as tmp:
        dest = Path(tmp) / "analysis"
        dest.mkdir()
        for name, rows in tables.items():
            table(dest / (name + ".csv"), rows)
        video_index(dest / "video_index.md", tables["videos"])
        plot(tables["episodes"], tables["projection"], dest / "projection.png", modes)
        requests = tables["requests"]
        require(len(tables["episodes"]) == 5*len(modes) and len(tables["validation"]) == 3*len(modes)
                and len(tables["projection"]) == sum(r["steps"]+1 for r in tables["episodes"])
                == sum(r["frames"] for r in tables["videos"])
                and len({(p["mode"], p["scene"], p["t"]) for p in requests}) == len(requests),
                "wrong comparison totals")
        files = {p.name: checksum(p) for p in sorted(dest.iterdir())}
        scripts = {p.name: checksum(p) for p in sorted(Path(__file__).parent.glob("s3_eval_*.py"))}
        save_json(dest / "checks.json", dict(run_id=run.name, historical_batch=OLD_RUN, modes=modes,
                  complete_comparison=modes == MODES, protocol_lock=lock, rows={k: len(v) for k, v in tables.items()},
                  network_calls=sum(p["calls"] for p in requests), states=len(tables["projection"]),
                  commands=sum(r["steps"] for r in tables["episodes"]), sources=hashes, files=files, scripts=scripts,
                  git=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=Path(__file__).parent, text=True).strip(),
                  alignment="state 0 after pre_move. State s>0 follows command s-1. No terminal extension.",
                  timing="Per-request model time includes route hooks and solver logging. RTT also includes packing, "
                         "cross-host transfer and synchronous evidence writes. Simulator waits for each block.",
                  units="Projected motion and indentation in mm. Arm command and tracking metrics in mrad. "
                        "Clock 60 Hz. First pad means concurrent XYZ and cosine. Indentation is not a force measure."))
        require(not out.exists(), "output conflict")
        dest.rename(out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--evidence", type=Path, default=os.environ.get("CASR_EVIDENCE_REPO"),
                   required="CASR_EVIDENCE_REPO" not in os.environ)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--verified-root", type=Path, help="Explicit parent of parallel/ and query/ verifier outputs")
    p.add_argument("--vision-only", action="store_true", help="Pinned historical audit only, no comparison")
    report(**vars(p.parse_args()))
