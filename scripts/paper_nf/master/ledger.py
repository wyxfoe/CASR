"""Join model identities, the immutable plan and native receipts without taking new work."""
from __future__ import annotations

import json
import re
from collections import Counter
from itertools import product

from paper_nf.B.common import ADAPTIVE, NA, PENDING, SCENES, SEEDS, bit, by, check, digest, index, read
from paper_nf.B.episodes import modes

ACT, DP = "ACT-Tactile", "DP-Tactile"
TM, UNI = "recog07", "univtac_grasp_classify"
BASE = "ae61eb877813e4ac85a1f6383f8962d1ec564b39"
PLAN = "165e2bea8ccd35e0f19d4cf57d4004ac758cd8c5a4abb8da7b9e5ae9713c8a38"
FAMILY = {ACT, DP}
SHA = re.compile("[0-9a-f]{64}")


def identity(r):
    return r["task"], r["mode"], r["seed"]


def load_plan(frozen, allow_partial):
    inputs = json.loads((frozen / "inputs.json").read_text())
    check(allow_partial or not inputs["partial"], "partial collection cannot be the terminal table")
    check(inputs["plan_sha256"] == digest(frozen / "frozen_plan.json") == PLAN, "plan changed")
    for k, v in inputs["files"].items():
        check(k == k.split("/")[-1] and digest(frozen / k) == v, k)
    plan = json.loads((frozen / "frozen_plan.json").read_text())
    check(plan["base"] == BASE and plan["offline_nf"] == PENDING and not plan["offline_nf_repeat"] and
          plan["new_internal"] == plan["new_training"] == 0, "unauthorized experiment")
    for name in ("internal_proof.csv", "external_inventory.csv"):
        check(digest(frozen / name) == plan["inventory"][name], name)
    models = index(read(frozen / "checkpoint_manifest.csv"), "task", "mode", "seed")
    check(len(models) == 95 and len({r["checkpoint_sha256"] for r in models.values()}) == 95, "weights")
    for key, m in models.items():
        check(m["steps"] == "8000" and m["batch"] == "128" and int(m["params"]) > 0
              and m["norm"] and m["pathways"] and m["seed"] in SEEDS and
              all(SHA.fullmatch(m[k]) for k in ("checkpoint_sha256", "split_sha256", "config_hash",
                                                "training_receipt_sha256")), key)
        if m["mode"] in FAMILY:
            check(m["task"] == UNI and m["seed"] == "0" or m["task"] == TM and m["mode"] == ACT, key)
        else:
            check(m["version"] == "adaptive_v1", "different architecture")
    pre = json.loads((frozen / "preflight01.json").read_text())
    check(pre["resets"] == 0 and pre["passed"] and
          {(c["seed"], c["t"]) for c in pre["checks"]} == set(product(range(3), (0, 31, 63))),
          "unverified ACT worker")
    return plan, models, inputs


def population():
    for q, scenes in SCENES.items():
        yield from product([q], [*modes(q), ACT, DP], SEEDS, map(str, scenes))


def join(frozen, episodes, allow_partial=False):
    plan, models, inp = load_plan(frozen, allow_partial)
    raw = read(frozen / "internal_proof.csv") + read(frozen / "external_inventory.csv")
    check(set(index(raw, "queue", "policy", "seed", "scene")) == set(population()), "invalid coverage")
    planned = index(plan["allowed"], "book")
    new = index(read(frozen / "external_receipts.csv"), "book")
    check(len(planned) == 55 and len(new) == inp["receipt_count"] and
          set(new) <= set(planned) and (allow_partial or set(planned) == set(new)), "attempt limits")
    check(set(planned) == {(r["book"],) for r in raw if r["source"] == "confirmed_missing"}, "new eligibility")
    check(len(index(raw, "book")) == 810, "duplicate episode")
    valid = index(episodes, "book")
    out = []
    for r in raw:
        key = r["book"],
        mode, seed, scene = r["policy"], r["seed"], r["scene"]
        identity_key = (r["task"], mode, seed)
        if r["source"] == "missing_weight":
            check(key not in valid and key not in new and identity_key not in models and
                  not r["checkpoint_sha256"] and mode in FAMILY, key)
            out.append(dict(r, status="missing_weight", final=0))
            continue
        model = models[identity_key]
        check(r["checkpoint_sha256"] == model["checkpoint_sha256"], key)
        if key in planned:
            j = planned[key]
            check((j["task"], j["group"], j["scene"], j["mode"], j["seed"], j["checkpoint_sha256"]) ==
                  (r["task"], r["queue"], int(scene), "act_tactile", int(seed), r["checkpoint_sha256"]), key)
            if key not in new:
                check(allow_partial and key not in valid, key)
                out.append(dict(r, status="outside_partial_snapshot", final=0))
                continue
            attempt = new.pop(key)
            check(attempt["source"] == "new" and mode == ACT and
                  attempt["preflight_sha256"] == digest(frozen / "preflight01.json") and
                  int(attempt["video_frames"]) == int(attempt["steps"])+1 and
                  all(SHA.fullmatch(attempt[k+"_sha256"]) for k in ("job", "sensor_index", "native", "video")) and
                  all(r[f] == attempt[f] for f in ("queue", "task", "policy", "seed", "scene", "protocol",
                                                   "noise", "checkpoint_sha256")), key)
            r = attempt
        else:
            check(r["source"] == "reuse", key)
        e = valid.pop(key)
        check(identity_key == identity(e) and e["protocol_id"] == r["protocol"] and
              e["scene_seed"] == scene and e["noise_id"] == r["noise"] and
              e["model_version"] == model["version"] and model["split_sha256"] == e["train_split_sha256"] and
              all(r[f] == e[f] for f in ("queue", "scene", "reason", "steps", "checkpoint_sha256",
                                         "receipt_sha256", "trajectory_sha256", "score_sha256", "revision")) and
              all(SHA.fullmatch(r[k+"_sha256"]) for k in ("reset", "receipt", "trajectory", "score")) and
              bit(r["success"]) == bit(e["success"]) == int(e["status"] == "valid_success"), key)
        if mode in FAMILY:
            check(e["config_hash"] == model["config_hash"] and e["source"] == r["source"], key)
        else:
            check(r["protocol"] == ADAPTIVE and e["revision"] == model["inference_version"], key)
        out.append(dict(r, status=e["status"], success=bit(e["success"]), final=1,
                        train_config_sha256=model["config_hash"], split_sha256=model["split_sha256"]))
    check(not valid and not new, "unused terminals")
    check(len({r["trajectory_sha256"] for r in out if r["final"]}) == len(episodes), "duplicate trajectory")
    return out, models


def coverage(ledger):
    for (q, mode), part in by(ledger, "queue", "policy").items():
        for seed in ("all", *SEEDS):
            group = [r for r in part if seed == "all" or r["seed"] == seed]
            origin = Counter(r["source"] for r in group)
            status = Counter(r["status"] for r in group)
            count = sum(r["final"] for r in group)
            check(count == origin["reuse"] + origin["new"] and
                  count == status["valid_success"] + status["valid_timeout"] + status["valid_failure"], mode)
            yield dict(queue=q, task=group[0]["task"], mode=mode, seed=seed,
                       cohort="native_external" if mode in FAMILY else "sealed_internal",
                       possible_keys=len(group), reuse=origin["reuse"], new=origin["new"],
                       valid=count, success=status["valid_success"] if count else NA,
                       timeouts=status["valid_timeout"] if count else NA,
                       other_failures=status["valid_failure"] if count else NA,
                       missing_weight=status["missing_weight"], outside_partial=status["outside_partial_snapshot"],
                       infrastructure=0, queued=0, running=0, missing_terminal=0, unresolved_conflicts=0)


def assets(ledger, models):
    counts = by(ledger, "task", "policy", "seed")
    for key, m in models.items():
        group = counts.get(key, [])
        yield dict(task=key[0], mode=key[1], seed=key[2], unit="checkpoint", status="verified",
                   version=m["version"], checkpoint_sha256=m["checkpoint_sha256"],
                   use="development" if group else "F1_validation",
                   episodes=sum(r["final"] for r in group) if group else NA)
    for task, mode, seed in sorted(set(counts) - set(models)):
        yield dict(task=task, mode=mode, seed=seed, unit="checkpoint", status="missing_weight", use="not_run",
                   episodes=0)
    yield dict(task="unknown", mode="NF", unit="user_offline", status=PENDING, use="import_only")
    yield dict(task=TM, mode="NF", unit="isolated_planning", status="pending_user_timing_scope", use="no_repeat")
