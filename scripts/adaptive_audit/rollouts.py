"""Independent audit of plan arrays and deployment identity. No policy imports."""
from __future__ import annotations

from functools import lru_cache
import hashlib
import json

import numpy as np

from .core import FR3, TM, array_sha, check, is_hash, local, matches, parse, sha

from .media import read_score, verify_video

GATES = ("gf", "gq", "gh")


@lru_cache(maxsize=4096)
def noise_sample(task, scene, t):
    """Recreate the native draw-0 random stream on CPU, without executing a model."""
    import torch
    name = "recog/07" if task == TM else "grasp_classify"
    key = (f"ep{int(scene):03d}", int(t)) if task in FR3 else (name, int(scene), int(t))
    buf = json.dumps((0, *key, "sample"), ensure_ascii=False).encode()
    seed = int.from_bytes(hashlib.sha256(buf).digest()[:8], "big")
    generator = torch.Generator(device="cpu").manual_seed(seed)
    draw = torch.randn(16, 8, generator=generator, device="cpu", dtype=torch.float32).numpy()
    draw.setflags(write=False)
    return draw


@lru_cache(maxsize=4096)
def noise_digest(task, scene, t):
    return array_sha(noise_sample(task, scene, t))


def deployment(run, model):
    task, mode, seed = (model[k] for k in ("task", "mode", "seed"))
    p = local(run/"control"/f"deploy_{task}_{mode}_s{seed}.json")
    if not p.exists():
        return None
    doc = parse(p.read_bytes())
    matches(doc, dict(task=task, mode=mode, seed=seed, valid=True, train_revision=model["git"],
                      bank_sha256=model["cache_sha256"], checkpoint_sha256=model["checkpoint_sha256"]),
            "deployment")
    ep, times = (1201007, [0, 4, 52]) if task == TM else (83, [0, 8, 16])
    check([r["t"] for r in doc["rows"]] == times, "replay clock")
    for r in doc["rows"]:
        matches(r, dict(episode=ep, valid=True, exact_singleton=True), "native replay")
        check(r["noise"] == noise_digest(task, ep, r["t"]) and is_hash(r["target"]), "replay fingerprints")
        check(0 <= r["arm_max_mrad"] and 0 <= r["grip_max"], "invalid replay error")
        if task == TM:
            check(r["arm_max_mrad"] <= 5 and r["grip_max"] <= .05, "Recog deployment tolerance")
    return dict(task=task, mode=mode, seed=seed, revision=doc["revision"], sha256=sha(p),
                max_arm_mrad=max(r["arm_max_mrad"] for r in doc["rows"]),
                max_gripper=max(r["grip_max"] for r in doc["rows"]), device=doc["device"])


def check_array(x, shape, name, dtype=None):
    check(x.shape == shape and (dtype is None or x.dtype == dtype) and np.isfinite(x).all(),
          f"invalid array {name}")


def gate_names(mode):
    return [k for k, enabled in zip(GATES, (mode not in ("NF", "V"), mode not in ("V", "D"), True))
            if enabled]


def gate_stats(x):
    x = x.astype(float)
    p05, p50, p95 = np.percentile(x, [5, 50, 95])
    return dict(n=x.size, mean=x.mean(), std=x.std(), p05=p05, p50=p50, p95=p95,
                le_005=int((x <= float(np.float32(.05))).sum()),
                ge_095=int((x >= float(np.float32(.95))).sum()))


def variation(x, axes):
    """Marginal variance shares on the balanced Cartesian product. Keep all interactions."""
    x = np.asarray(x, float)
    var = x.var()
    effects = {}
    for i, name in enumerate(axes):
        dims = tuple(j for j in range(x.ndim) if j != i)
        effects[name+"_share"] = min(1., np.var(x.mean(dims))/var) if np.ptp(x) > 0 else None
    effects["interaction_share"] = max(0., 1-sum(effects.values())) if np.ptp(x) else None
    return effects


def plan_evidence(base, t, gates, noise, local_ms, end_ms, pack_ms=None, client_ms=None):
    task, mode, scene = (base[k] for k in ("task", "mode", "scene"))
    stride, hz = (4, 20) if task == TM else (8, 60)
    n = base["steps"]
    ticks = np.arange(0, n, stride)
    k = len(ticks)
    check(np.array_equal(t, ticks), "replan clock")
    check_array(gates, (k, 20, 16, 3), "gates", np.float32)
    check_array(noise, (k, 16, 8), "noise", np.float32)
    evidence = []
    for draw, when in zip(noise, ticks):
        h = array_sha(draw)
        check(h == noise_digest(task, scene, int(when)), "wrong rollout sample noise")
        evidence.append(h)
    base["_noise"] = evidence
    rows = []
    for label, values in (("worker", local_ms), ("roundtrip", end_ms)):
        check_array(values, (k,), label)
        check(np.all(values >= 0), "negative request latency")
        base[label+"_ms_p50"], base[label+"_ms_p95"] = np.percentile(values, [50, 95])
        base[label+"_over_window"] = int((values > 1000*stride/hz).sum())
    base["requests"] = k
    base["execution_ms"] = 1000*stride/hz
    if pack_ms is not None or client_ms is not None:
        for name, values in (("pack_ms", pack_ms), ("client_ms", client_ms)):
            check_array(values, (k,), name)
            check(np.all(values >= 0), "negative request duration")
        check(np.allclose(end_ms, pack_ms+client_ms, rtol=0, atol=1e-6), "request duration decomposition")
    base["_timing"] = [dict(t=int(when), compute_ms=local_ms[i], roundtrip_ms=end_ms[i],
                            pack_ms=pack_ms[i] if pack_ms is not None else None,
                            client_ms=client_ms[i] if client_ms is not None else None,
                            execution_ms=base["execution_ms"], noise_sha256=evidence[i])
                       for i, when in enumerate(ticks)]
    for j, gate in enumerate(GATES):
        values = gates[..., j]
        if gate not in gate_names(mode):
            check(np.all(values == -1), f"unexpected gate {gate}")
            continue
        check(np.all((values >= 0) & (values <= 1)), f"missing/invalid gate {gate}")
        if mode in ("SS", "IS"):
            check(np.all(values == values.flat[0]), "static gate varies within a policy")
        # Invalid histories cannot contribute to the gated readout, including NH and DPX.
        mask = (ticks > 0) | (gate == "gf")
        active = values[mask]
        for i in np.flatnonzero(mask):
            rows.append(dict(gate=gate, axis="request_t", value=int(ticks[i]), **gate_stats(values[i]),
                             worker_ms=float(local_ms[i]), roundtrip_ms=float(end_ms[i])))
        if len(active):
            rows.append(dict(gate=gate, axis="all_active", value=None, **gate_stats(active),
                             **variation(active, ("request_t", "tau", "action"))))
            for i in range(20):
                rows.append(dict(gate=gate, axis="flow_tau", value=i/20, **gate_stats(active[:, i])))
            for i in range(16):
                rows.append(dict(gate=gate, axis="action_i", value=i, **gate_stats(active[:, :, i])))
    return rows


def audit_episode(ev, plan, key, media=None):
    task, mode, seed, scene = key
    assignment = plan.rollout[key]
    done = ev.seal("sha256" if task == TM else "hashes")
    matches(done, dict(task=task, mode=mode, seed=seed, scene=scene), "rollout key")
    check(is_hash(done["checkpoint_sha256"]) and isinstance(done["revision"], str) and done["revision"]
          and type(done["success"]) is bool and type(done["steps"]) is int
          and 0 < done["steps"] <= (552 if task == TM else 300), "invalid completion")
    score, source = read_score(ev, media)
    keys = ("task", "mode", "seed", "scene", "checkpoint_sha256", "revision", "steps", "success", "reason")
    base = {k: done[k] for k in keys}
    if score is not None:
        matches(score["episode"] if task == TM else score, base, "score verdict")
        field = "receipt_sha256" if task == TM else "completed_sha256"
        check(score[field] == ev.checked["completed.json"], "score references different receipt")
    base.update(queue=assignment["queue"], config_hash=assignment["config_hash"],
                receipt_sha256=ev.checked["completed.json"], score_source=source,
                score_sha256=ev.checked.get("media/score.json", ev.checked.get("score.json")))
    if task == TM:
        from .recog import verify
    else:
        from .univtac import verify
    extras = verify(ev, plan, base, done, score)
    extras["request_timing"] = base["_timing"]
    base["trajectory_sha256"] = ev.checked["trajectory.npz"]
    base["media_evidence"] = verify_video(ev, media, base)
    return base, extras
