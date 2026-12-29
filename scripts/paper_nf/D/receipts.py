"""Optional offline reconciliation of terminal clocks. Never load policies or pixels."""
from __future__ import annotations

import io
import math
from collections import Counter

import numpy as np

from adaptive_audit.core import Evidence, TM, check, matches, parse
from adaptive_audit.latency import distribution, online
from adaptive_first_packet import identity

from .common import checked, hashes, keyed

FINAL = "f2f7b43eb03b94b23d7be3548b18569bbae12633636f72e653072c3a334ad85a"


def compare(csv_row, values):
    for field, expected in values.items():
        value = csv_row[field]
        ok = (math.isclose(float(value), expected, rel_tol=1e-10, abs_tol=1e-8)
              if isinstance(expected, (float, np.floating)) else value == str(expected))
        check(ok, f"{field}: expected {expected}, found {value}")


def clocks(ticks, worker, total, pack, client, *, steps, stride, missing):
    """Enforce one logical request per prefix, including any final partial prefix."""
    ticks = np.asarray(ticks)
    check(np.array_equal(ticks, np.arange(0, steps, stride)), "request clock or duplicate")
    check((pack is None) == (client is None) == missing, "partial or unexpected missing clocks")
    check(all(v.shape == ticks.shape and np.isfinite(v).all() and (v >= 0).all()
              for v in (worker, total, pack, client) if v is not None), "bad duration")
    check(np.all((worker > 0) & (total >= worker)), "worker outside round trip")
    if not missing:
        check(np.allclose(pack + client, total, atol=1e-6, rtol=0), "packing + client mismatch")
    return [dict(compute_ms=w, roundtrip_ms=r, pack_ms=None if missing else pack[i],
                 client_ms=None if missing else client[i]) for i, (w, r) in enumerate(zip(worker, total))]


def trial(run, sealed, episode, archive, costs):
    queue, scene, seed, mode = identity(episode)
    task, steps = episode["task"], int(episode["steps"])
    ev = Evidence(run / "rollout" / task / f"{mode}_s{seed}" / scene)
    done = ev.seal("sha256" if task == TM else "hashes")
    check(ev.checked["completed.json"] == archive["receipt_sha256"] == episode["receipt_sha256"],
          "terminal receipt hash")
    matches(sealed, done, "sealed receipt")
    matches(done, dict(task=task, mode=mode, scene=int(scene), seed=int(seed), steps=steps,
                       checkpoint_sha256=episode["checkpoint_sha256"], revision=episode["revision"],
                       success=episode["success"] == "True"), "terminal identity")
    if task == TM:
        samples = ev.json("requests.json")
        for r in samples:
            matches(r, {k: done[k] for k in ("task", "mode", "seed", "scene", "checkpoint_sha256",
                                            "revision", "group")}, "request identity")
        missing = archive["key"] in ("T_000", "T_001")
        check(samples and all(("pack_ms" in r) == ("client_ms" in r) == (not missing)
                              for r in samples), "unexpected partial clocks")
        fields = ("t", "latency_ms", "roundtrip_ms", "pack_ms", "client_ms")
        cols = [np.asarray([r[k] for r in samples]) if k in samples[0] else None for k in fields]
        with np.load(io.BytesIO(ev.blob("plans.npz")), allow_pickle=False) as z:
            for field, values in zip(fields, cols, strict=True):
                check((field in z.files) == (values is not None), "different plan clocks")
                if values is not None:
                    np.testing.assert_array_equal(z[field], values)
        timing = done["timing"]
        wall, control = timing["total_s"], timing["control_wall_s"]
        count = done["requests"]
    else:
        # UniVTAC names its full client round trip worker_ms.
        with np.load(io.BytesIO(ev.blob("trajectory.npz")), allow_pickle=False) as z:
            cols = [z[k] for k in ("t", "compute_ms", "worker_ms", "pack_ms", "client_ms")]
        check(ev.checked["trajectory.npz"] == episode["trajectory_sha256"], "U1 trajectory hash")
        wall, control = done["elapsed_s"] + done["reset_s"], done["elapsed_s"]
        missing, count = False, done["replans"]
    data = clocks(*cols, steps=steps, stride=4 if task == TM else 8, missing=missing)
    check(len(data) == count == int(episode["requests"]), "request count")
    compare(costs, dict(control_s=control, wall_s=wall, worker_s=cols[1].sum()/1000,
                        roundtrip_s=cols[2].sum()/1000))
    budget = float(episode["execution_ms"])
    for key, values in zip(("worker", "roundtrip"), cols[1:3]):
        stats = distribution(values, budget)
        compare(episode, {key+"_ms_p50": stats["p50"], key+"_ms_p95": stats["p95"],
                          key+"_over_window": stats["over_deadline"]})
    return [dict(r, queue=queue, scene=scene, seed=seed, mode=mode, execution_ms=budget) for r in data]


def audit(run, snapshot, archive, episodes, costs, reference, deployment, local):
    final = run / "control/live_final"
    manifest = hashes(checked(final / "SHA256SUMS", FINAL))
    checked(final / "snapshot.json", snapshot)
    check({r["key"] for r in archive} ==
          {k[9:-5] for k in manifest if k.startswith("receipts/")}, "terminal key set")
    check(len(keyed(archive, "key")) == 660, "terminal coverage")
    requests = []
    for ep, item, wall in zip(episodes, archive, costs, strict=True):
        name = f"receipts/{item['key']}.json"
        sealed = parse(checked(final / name, manifest[name]).read_bytes())
        requests.extend(trial(run, sealed, ep, item, wall))
    recomputed = keyed(online(requests), "queue", "mode", "seed", "clock")
    check(reference.keys() == recomputed.keys(), "online group coverage")
    for key, row in recomputed.items():
        compare(reference[key], row)

    # Deployment checks time three different inputs. Never pool these as steady trials.
    for r in deployment:
        task, mode, seed = r["task"], r["mode"], r["seed"]
        file = run / "control" / f"deploy_{task}_{mode}_s{seed}.json"
        doc = parse(checked(file, r["sha256"]).read_bytes())
        matches(doc, dict(task=task, mode=mode, seed=int(seed), valid=True), "preflight")
        times = [0, 4, 52] if task == TM else [0, 8, 16]
        check([z["t"] for z in doc["rows"]] == times and
              all(z["valid"] and 0 < z["latency_ms"] < math.inf for z in doc["rows"]),
              "preflight samples")
    folders = {run / "timing" / r["task"] / (r["mode"] + "_s0") for r in local}
    check({p.parent for p in (run / "timing").glob("*/*/timing.json")} == folders,
          "unreviewed isolated timing")
    for r in local:
        path = run / "timing" / r["task"] / (r["mode"] + "_s0")
        raw = parse(checked(path / "timing.json", r["timing_sha256"]).read_bytes())
        receipt = parse((path / "completed.json").read_bytes())
        matches(receipt, dict(task=r["task"], mode=r["mode"], seed=0, timing_sha256=r["timing_sha256"],
                              checkpoint_sha256=raw["input_sha256"]["model.pt"],
                              local_plan=raw["local_plan"]["summary"],
                              components={k: v["summary"] for k, v in raw["components"].items()}),
                "isolated timing receipt")
    return dict(receipts=len(archive), final_manifest_sha256=FINAL,
                requests=dict(Counter(r["queue"] for r in requests)),
                online_clock_groups=len(recomputed), isolated_receipts=len(local),
                deployment_checks_excluded=3*len(deployment),
                pack_client_missing=sum(r["pack_ms"] is None for r in requests))


def external_clocks(runs, scene):
    """Trace paths come from a pinned public development manifest."""
    path = checked(runs / scene["path"] / "trajectory.npz", scene["trace_sha256"])
    with np.load(path, allow_pickle=False) as z:
        return z["worker_ms"], z["compute_ms"] if scene["cohort"] == "VT" else None
