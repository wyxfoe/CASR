"""Join reset, request, results and collection evidence by the original signed key."""
from functools import lru_cache
import hashlib
import json
from pathlib import Path

import numpy as np

from scripts.paper_nf.F.native import CONTRACT

from ..archive import array_sha, verify_plans
from ..identity import CURRENT, NEW, OLD, TASK, digest, require, sha
from .common import (checksum, hex_id, match, model_spec, present, read, route, source_hash,
                     suffix, token, variant)
from .events import stage, stages
from .media import files, media
from .physical import STREAMS, physical, pixels

SUCCESS = "shared task success monitor"
TIMEOUT = "policy time limit"
LIMIT = "552-step evaluation limit"
TERMINATED = "environment termination"
SCORES = {
    "old": "c72a586472524a76ff811f7d5d70dc07420a86a9913aa8afa35ef2b0da7cf2b8",
    "st": "b5079fee37630e360c2a27e84743a7581be0a3158f0b6794f2242e367a2233b9",
    "current": "4119746311df160110a1dd987569916416ef5981c815063c4c7d79be6d522281",
}


def scorer(mode):
    return SCORES["old" if mode in OLD else "current" if mode in CURRENT else "st"]


def terminal(report, model, scene):
    match(report, suite="tac_recog", task_id=7, backend="gsmini", model=model["mode"],
          train_seed=model["seed"], checkpoint_sha256=model["checkpoint_sha256"],
          revision=model["inference_git"], seeds=[scene], seed_start=scene, status="completed",
          max_steps=552, success_timing="first_satisfied_control_step", score_type="nominal",
          score_complete=True, development_only=True, scene_reset="fresh_per_seed", replan_every_steps=4,
          control_hz=20., replan_hz=5., episodes_completed=1, episodes_requested=1)
    require(sha(json.dumps(report["success_contract"], sort_keys=True).encode()) == CONTRACT, "success contract")
    end, = report["episodes"]
    match(end, seed=scene, status="completed")
    match(end["perturbation"], enabled=False, kinds=[], object_scale=1.)
    ok, steps = end["success"], end["steps"]
    require(type(steps) is int and 1 <= steps <= 552 and all(type(end[k]) is bool for k in
            ("success", "terminated", "truncated")), "native terminal")
    match(end["goal_status"], success=ok)
    match(report, successes=int(ok), success_rate=float(ok))
    reason = SUCCESS if ok else TERMINATED if end["terminated"] else TIMEOUT if end["truncated"] else LIMIT
    match(end, reason=reason)
    require(reason != LIMIT or steps == 552, "unfinished episode")
    return end


@lru_cache(maxsize=2760)
def noise(scene, t):
    import torch

    raw = json.dumps([0, "recog/07", scene, t, "sample"]).encode()
    rng = torch.Generator(device="cpu").manual_seed(int.from_bytes(hashlib.sha256(raw).digest()[:8], "big"))
    return array_sha(torch.randn(16, 8, dtype=torch.float32, device="cpu", generator=rng).numpy())


def sampling(mode, t):
    spec = model_spec(mode)
    touch = spec["parent_mode"] != "V"
    pads = [max(0, j) for j in range(t-31, t+1)]
    current = mode in CURRENT
    rgb = pads[-17:] if spec["visual_sampling"] == "short" else pads[:-1:2]+[t]
    values = dict(current_indices=[t]*4, length=min(t, 31), uses_touch=touch, touch_indices=pads,
                  rgb_indices=[t]*17 if current else rgb, history_source_indices=[t]*4 if current else rgb[:-1])
    if mode not in OLD:
        values.update(wire_rgb_indices=[t] if current else rgb, wire_touch_indices=pads if touch else [])
    if mode in NEW:
        values["valid"] = t > 0
    return values


def verify_requests(requests, identity, steps, z):
    mode, scene = identity["mode"], identity["scene"]
    require(len(requests) == (steps+3)//4, "missing request")
    encoded_indices = {}
    for j, r in enumerate(requests):
        t = j*4
        match(r, **identity, scene_seed=scene, train_seed=identity["seed"], t=t, time_s=t*.05,
              group="T1" if scene < 9100 else "T2", executed=min(4, steps-t),
              prediction_sha256=array_sha(z["predicted_chunks"][j]), noise_sha256=noise(scene, t))
        expected = sampling(mode, t)
        require(all(r[k] == v and type(v) is type(r[k]) and
                    (not isinstance(v, list) or all(type(i) is int for i in r[k])) for k, v in expected.items()),
                "wrong visual or tactile window")
        packet = r["input_sha256"]
        require(set(packet) == {"state", "rgb", "touch", "length"}, "input packet")
        match(packet, state=array_sha(z["joints"][t]), length=array_sha(np.int64(min(t, 31))))
        hex_id(packet["rgb"])
        hex_id(packet["touch"])
        if mode not in OLD:
            match(r, noise_key=[0, "recog/07", scene, t, "sample"])
            wire = dict(packet)
            if not expected["uses_touch"]:
                del wire["touch"]
            if mode in CURRENT:
                wire["rgb"] = hex_id(r["wire_sha256"]["rgb"])
            require(r["wire_sha256"] == wire, "wrong transmitted modalities")
        indices = r["current_indices"] if mode in CURRENT else r["rgb_indices"]
        encoded_indices[t] = json.dumps(indices, separators=(",", ":"))
    return encoded_indices


def provenance(root, model, scene, reg, done, actual, receipt_hash):
    """Verify the four sources of an issued key without trusting remote absolute paths."""
    m, seed = model["mode"], model["seed"]
    job = reg["episodes"][m, seed, scene]
    spec = variant(m) if m in NEW else dict(ablation_id=m, parent_mode=model["parent_mode"])
    signed = dict(**spec, run_id=root.name, config_hash=job["config_hash"], train_hash=model["config_hash"],
                  protocol_sha256=model["protocol_sha256"], cache_sha256=model["cache_sha256"],
                  split_sha256=model["split_sha256"], train_revision=model["git"])
    match(done, **signed)
    order, attempt = int(job["order"]), done["dispatched"]["attempt"]
    require(type(attempt) is int and attempt >= 1, "invalid attempt")
    match(done["dispatched"], **signed, order=order, attempt=attempt)
    common = dict(**actual, **spec)
    control = root / "control"
    final = read(control / "finals" / (token(m, seed, scene)+".json"))
    match(final, receipt=receipt_hash, native=done["sha256"]["results.json"],
          success=done["success"], reason=done["reason"], steps=done["steps"])
    match(final["job"], **actual, **signed, train_seed=seed, scene_seed=scene, order=order, attempt=attempt,
          group=job["queue"])
    path = Path(final["job"]["out"])
    require(path.is_absolute() and ".." not in path.parts and
            path.parts[-5:] == (root.name, "rollout", TASK, f"{m}_s{seed}", str(scene)), "dispatch path")
    registry = control / "registry/dispatch.json"
    if m in NEW or present(registry):
        dispatch = read(registry)
        if m in NEW:
            require(set(dispatch) == {f"{arm}_s{k}" for arm in NEW for k in range(3)}, "dispatch coverage")
        item = dispatch[f"{m}_s{seed}"]
        match(item, checkpoint_sha256=model["checkpoint_sha256"], revision=model["inference_git"],
              **{k: v for k, v in signed.items() if k not in ("run_id", "config_hash")})
    revision = hex_id(done["renderer_revision"], 40)
    code = done["code_sha256"]
    module = "casr_st" if m in NEW else "table3"
    require({"adaptive_tac_rollout", "adaptive_tac_archive", "eval_tacmind",
             f"{module}/rollout/consumer.py", f"{module}/rollout/archive.py"} <= set(code), "renderer identity")
    for name, value in code.items():
        source = "scripts/" + (name if "/" in name else name+".py")
        require(source_hash(revision, source) == value, f"renderer source {name}")
    return dict(common, **signed), dict(actual, **signed) if m in NEW else common


def episode(root, model, scene, reg, catalogue, old=None):
    m, seed = model["mode"], model["seed"]
    tail = suffix(m, seed, scene)
    folder = root / "rollout" / tail
    receipt = folder / "completed.json"
    done = read(receipt)
    receipt_hash = checksum(receipt)
    report = read(folder / "results.json", done["sha256"]["results.json"])
    end = terminal(report, model, scene)
    n, ok = end["steps"], end["success"]
    route_fields = route(m, seed, scene)
    actual = dict(task=TASK, mode=m, seed=seed, scene=scene,
                  revision=model["inference_git"], checkpoint_sha256=model["checkpoint_sha256"])
    details = dict(group=route_fields["queue"], success=ok, reason=end["reason"], steps=n)
    layout = next(x for x in catalogue["scenes"] if x["scene"] == scene)
    match(done, **actual, **details, train_seed=seed, scene_seed=scene, consumed=True, archive_complete=True,
          official_valid=True, gaps=[], gate_order=["gf", "gq", "gh"], layout=layout, upstream=catalogue["source"],
          frames=n+1, requests=(n+3)//4, split_sha256=model["split_sha256"],
          scenes_sha256="dfdcd1d8b82cf52f8e37b889a7c99699844cddf0b7ffd0f871637fda44941bc3")
    if m in OLD:
        match(done["dispatched"], run_id=root.name, config_hash=old["config_hash"], attempt=1)
        require(receipt_hash == old["receipt_sha256"], "different baseline receipt")
        signed = request_id = actual
    else:
        signed, request_id = provenance(root, model, scene, reg, done, actual, receipt_hash)
    raw_count = files(folder, done)
    requests = read(folder / "requests.json")
    z, frames, values = physical(folder, end, done, requests, report, signed)
    encoded_indices = verify_requests(requests, request_id, n, z)
    pads = pixels(folder, frames, requests) if raw_count else None
    split = verify_plans(folder / "plans.npz", requests, model["parent_mode"])
    require(split == ((m, seed, scene) != ("D", 0, 9000)), "unexpected recorder version")
    hashes = done["sha256"]
    row = dict(**route_fields, **values, success=int(ok), steps=n, reason=end["reason"], requests=len(requests),
               receipt_sha256=receipt_hash, checkpoint_sha256=model["checkpoint_sha256"],
               revision=model["inference_git"], rollout_config_sha256=done["dispatched"]["config_hash"],
               attempt=done["dispatched"]["attempt"], benchmark_sha256=done["upstream"]["benchmark_sha256"],
               renderer_git=done.get("renderer_revision"), renderer_sha256=digest(done["code_sha256"]),
               first_noise_sha256=requests[0]["noise_sha256"], first_rgb_sha256=requests[0]["input_sha256"]["rgb"],
               score_sha256=None, scorer_sha256=None, score_status="missing",
               **{f+"_sha256": hashes[f+ending] for f, ending in
                  (("trajectory", ".npz"), ("reset", ".json"), ("goals", ".json"), ("frames", ".json"),
                   ("plans", ".npz"), ("requests", ".json"), ("results", ".json"), ("events", ".jsonl"))})
    row["stage"] = stage(row)
    row["final_sha256"] = None if m in OLD else checksum(root / "control/finals" / (token(m, seed, scene)+".json"))
    row["raw_sha256"] = digest({k: hashes[f"raw/{k}.rgb"] for k in STREAMS})
    path = root / "media" / tail / "score.json"
    score = None
    if present(path):
        score = read(path)
        match(score, receipt_sha256=receipt_hash, native_sha256=hashes["results.json"], official_valid=True,
              source_sha256=scorer(m), geometry=done["geometry"])
        if m not in OLD:
            match(score, pixels_verified=True)
        match(score["episode"], **signed, **details, terminated=end["terminated"], truncated=end["truncated"],
              **{k: values[k] for k in ("correct_lift", "target_lift_i", "geometry_i", "released_i",
                                       "stable_i", "placement", "correct_lift_without_success")})
        match(score["first"], raw=frames[0]["sha256"], input=requests[0]["input_sha256"],
              noise_sha256=requests[0]["noise_sha256"])
        match(score["checks"], decoded_per_stream=n+1, frames=n+1, verified_input_packets=len(requests),
              unique_frames={k: len({f["sha256"][k] for f in frames}) for k in STREAMS},
              official_recheck_disagreements=dict(geometry=[], released=[], stable=[]))
        reset = read(folder / "reset.json")
        match(score, **{k: reset[k] for k in ("initial", "reset")})
        row.update(stages(z, score, model["parent_mode"], encoded_indices, pads), score_sha256=checksum(path),
                   scorer_sha256=score["source_sha256"], score_status="verified")
    if old:
        require(row["score_sha256"] == old["score_sha256"] and row["success"] == int(old["success"])
                and row["correct_lift"] == int(old["correct_lift"]), "baseline terminal disagreement")
    row.update(media(root, row, done, score, old, raw_count))
    return row
