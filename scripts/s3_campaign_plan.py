"""Declare the entire S3 comparison before training and pin one version per runtime role."""
from __future__ import annotations

from pathlib import Path
from collections import Counter
import csv
import re

import numpy as np

from campaign_shared import ORDER, SCENES, digest
from campaign_shared_plan import read, sha, write
from s3_campaign_contract import (BASE, CACHE, JOBS, LABELS, MODES, OLD_RUN, PAD, VISION,
                                  config, require, train_spec, vision_job)
from s3_campaign_score import ENV_SHA, INPUT_SHA

PROMPT = "d9d7d5829449dddb4f8123aca475269dc948048d71088cfbaec6b97ca8ee74a6"
MANIFEST = "a808fd4a7434dd7d1bb065142b147ebe9e0189cf1be3142851da799cb296e755"
STAGES = {"vision0": ("vision", 0, 1), "vision-rest": ("vision", 1, 32),
          "parallel": ("parallel", 0, 32), "query": ("query", 0, 32)}


def draw_keys(stage):
    mode, start, stop = STAGES[stage]
    return [(mode, s, j) for s in SCENES for j in range(start, stop)]


def planned(run_id, revision):
    trains = [train_spec(run_id, k, revision) for k in JOBS]
    closed = [dict(job_id=t["job_id"], mode=t["mode"], config_sha256=t["config_sha256"],
                   scene=s, schema="S3", variant="native", cond_dim=8, train_seed=0,
                   weights_from=t["job_id"], checkpoint_sha256=None)
              for t in trains for s in SCENES]
    probes = {k: draw_keys(k) for k in STAGES}
    keys = [x for group in probes.values() for x in group]
    require(len(keys) == len(set(keys)) == 480 and
            len({(r["job_id"], r["scene"]) for r in closed}) == len(closed) == 10,
            "duplicate or incomplete key registry")
    return dict(run_id=run_id, train=trains, new_episodes=closed, probes=probes,
                reference=dict(job=vision_job(), scenes=list(SCENES), read_only=True))


def make_protocol(run, evidence, revision):
    """Use the real historical manifest and source hashes, without loading any new model."""
    old = evidence / "runs" / OLD_RUN / "b/s3"
    uni = evidence / "runs/univtac_20261223"
    cache = uni / "unidev01/cache/grasp_classify"
    require(sha(run/"orchestrator/CASR_S3_Fusion_Master_Prompt.md") == PROMPT and
            sha(cache/"complete.json") == CACHE and
            sha(uni/"UniVTAC/envs/grasp_classify.py") == ENV_SHA and
            sha(old/"train/manifest.json") == MANIFEST and
            sha(old/"train/policy.pt") == VISION and
            sha(old/"inputs/inputs.json") == INPUT_SHA, "source or reference changed")
    ref = read(old/"train/manifest.json")
    meta = read(cache/"complete.json")
    for f, h in meta["files"].items():
        require(sha(cache/f) == h, "unverified training cache file "+f)
    require(ref["cache"] == CACHE and ref["config"]["order"] == ORDER and
            ref["train"] == 515 and ref["val"] == 65 and ref["params"] == 23137289 and
            len(ref["initial_sha256"]) == 102 and
            all(ref["split_names"][k] == meta["spec"][k] for k in ("train","val")),
            "incompatible S3 reference")
    with (evidence/"docs/results"/OLD_RUN/"b/data/demonstrations.csv").open() as f:
        demos = list(csv.DictReader(f))
    require([f"episode_{int(r['demo']):03}" for r in demos] == ref["split_names"]["train"]
            and all(PAD[r["choice"]] == r["goal"] and int(r["origins"]) ==
                    ref["index"]["windows"][f"episode_{int(r['demo']):03}"] for r in demos)
            and Counter(x["choice"] for x in demos) == {"rough": 5, "plain": 11}
            and sum(int(r["origins"]) for r in demos if r["choice"] == "plain") == 353,
            "wrong class distribution")
    require(all(LABELS[s] == np.random.default_rng(s).choice(["rough","plain"]) for s in SCENES),
            "wrong development metadata")
    return dict(
        run_id=run.name, task="UniVTAC/clean51/grasp_classify", scope="development",
        prompt_sha256=PROMPT, base_git=BASE, train_git=revision,
        version_rule="Single clean snapshot per role. Separate immutable eval/probe pins at staging.",
        plan_digest=digest(planned(run.name, revision)),
        reference_job=vision_job(), reference_manifest=MANIFEST, reference_inputs=INPUT_SHA,
        official_git=ref["official"], official_task_sha256=ENV_SHA,
        split=ref["split"], split_names=ref["split_names"], cache=CACHE, index=ref["index"],
        reference_config=ref["config"], initialization=digest(ref["initial_sha256"]),
        params=ref["params"], encoder_hashes={k: ref[k] for k in ("tok","sensor","jepa")},
        configs={j:digest(config(j)) for j in JOBS}, scenes=list(SCENES), classes=LABELS,
        targets=PAD, class_train_episodes_windows=dict(plain=[11,353],rough=[5,162]),
        route_direct_query=dict(vision=[0,0], parallel=[1,0], query=[0,1]),
        training="random matched seed 0, terminal step 8000; no resampling or model selection",
        budget=dict(train=2, closed=10, vision_reused=5, offline=480, original_included=15),
        control=dict(physics_hz=120, command_hz=60, start="after official pre_move",
                     execution=8, horizon=16, step_limit=300, midpoint=10, nfe=20),
        noise=dict(online="noise(0,TASK,scene,t)", offline="noise(draw,TASK,scene,0)",
                   draws=[0,31], input="saved lossless Vision t=0; no online substitution",
                   validation="4 fixed draws x 65 windows per model, plus software checks, excluded"),
        direction=dict(proxy="1000 * (physical[k-1,6]-q0[6])", k=[8,16],
                       neutral_mrad_inclusive=[-1,1], negative="orange", positive="green",
                       observed="mm from initial item along horizontal wrong-to-right axis at states 8,16"),
        gates_mrad=dict(second_max=[20,25,1], full_mean=1.1, max_rewrite=50,
                        max_jump=50, max_step_mae=5),
        geometry=dict(offset_mm=[0,0,15], abs_less_mm=[20,20,10], cos_greater=.965,
                      first="earliest simultaneous pose hit on either pad, no release required"),
        endpoints=["official", "first_correct", "strict_second", "strict_all", "success_and_strict_all"],
        balanced="0.5*(rough / 3 + plain / 2) separately for first-correct and success",
        missing="Report unavailable outcomes as missing, never change denominators or impute; no-hit counts incorrect. All simulator entries consume the budget.",
        inference="Descriptive only, nonidentical resets, seed 0, no held-out, interventions or retuning.")


def pin(run, phase, rev, blob):
    require(phase in ("train","eval","probe") and re.fullmatch("[0-9a-f]{40}", rev) and
            re.fullmatch("[0-9a-f]{64}", blob), "invalid source pin")
    data = dict(phase=phase, git=rev, archive=blob, run_id=run.name)
    p = run/"orchestrator"/(phase+"_pin.json")
    if not p.exists():
        write(p, data)
        p.chmod(0o444)
    require(read(p) == data, "cannot replace pinned "+phase+" code")
    return data


def freeze_protocol(run, evidence, rev, blob):
    protocol = make_protocol(run, evidence, rev)
    pin(run,"train",rev,blob)
    for name, obj in [("protocol", protocol), ("plan", planned(run.name, rev))]:
        path = run/(name+".json")
        if not path.exists():
            write(path, obj)
            path.chmod(0o444)
        require(digest(read(path)) == digest(obj), "unexpected prior "+name)
    lock = run/"orchestrator"/"protocol_lock.json"
    if not lock.exists():
        write(lock, {n:sha(run/n) for n in ("protocol.json","plan.json")})
        lock.chmod(0o444)
    return check_protocol(run)


def check_protocol(run):
    lock = read(run/"orchestrator/protocol_lock.json")
    p = read(run/"protocol.json")
    revision = read(run/"orchestrator/train_pin.json")["git"]
    require(lock == {n:sha(run/n) for n in ("protocol.json","plan.json")} and
            p["base_git"] == BASE and p["train_git"] == revision and
            p["run_id"] == run.name and
            digest(read(run/"plan.json")) == p["plan_digest"] == digest(planned(run.name,revision)),
            "budget, protocol or revision changed")
    return p
