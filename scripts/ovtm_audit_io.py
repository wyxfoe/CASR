"""Read-only CPU audit of the six sealed development tasks. No simulator imports."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np

DOC = Path(__file__).resolve().parents[1] / "docs/results"
DEV = DOC / "casr_development"
FM_DATA = DOC / "fm_boundary/data"
OV = Path("runs/openvitac_20261215/native01")
TM = Path("runs/bench_dev_20261221")
VIS = Path("runs/isaac_visual_diagnosis")
MAIN = Path("runs/casr_main_experiments")
BOUNDARY = Path("runs/fm_boundary_20261225")
SORT = ("weight_classification", "hardness_classification")
CAP = ("recog/03", "recog/07")
PLUG = ("precision/04", "dynamic/00")
TASKS = SORT + CAP + PLUG
FM = ("vision", "parallel", "query", "hybrid")
RGB = ("act", "diffusion")
OV_SEEDS = (7800, 7804, 7801, 7807)
TM_SEEDS = tuple(range(9000, 9005))
ID = ("group", "task", "policy", "scene")


def check(value, where):
    if not value:
        raise ValueError(f"Evidence mismatch: {where}")


def read(path):
    return json.loads(Path(path).read_text())


def rows(path):
    with Path(path).open(newline="") as f:
        return list(csv.DictReader(f))


def load(path):
    with np.load(path, allow_pickle=False) as d:
        return dict(d)


def sha(path, expected=None):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(2**20), b""):
            h.update(block)
    value = h.hexdigest()
    check(expected is None or value == expected, path)
    return value


def write(path, records):
    """Empty cells denote unobserved or inapplicable quantities, never zero."""
    def render(x):
        if isinstance(x, (float, np.floating)):
            return format(x, ".9g") if np.isfinite(x) else None
        if isinstance(x, (bool, np.bool_)):
            return int(x)
        return x
    check(records, path)
    fields = dict.fromkeys(k for r in records for k in r)
    with path.open("x", newline="") as f:
        w = csv.DictWriter(f, fields, lineterminator="\n")
        w.writeheader()
        for r in records:
            w.writerow({k: render(v) for k, v in r.items()})


def index(records, *fields):
    out = {}
    for r in records:
        key = tuple(r[k] for k in fields)
        check(key not in out, ("duplicate", key))
        out[key] = r
    return out


def identity(r):
    return {k: r[k] for k in ID}


def spans(mask, length=1):
    """Half-open intervals on the original clock, with no filling of dropouts."""
    x = np.asarray(mask, bool)
    check(x.ndim == 1 and length >= 1, "mask")
    starts, stops = np.flatnonzero(np.diff(np.r_[False, x, False])).reshape(-1, 2).T
    return [(int(i), int(j)) for i, j in zip(starts, stops) if j-i >= length]


def first(mask, length=1):
    runs = spans(mask, length)
    return runs[0][0] if runs else None


def at(t, hz=20):
    return None if t is None else t / hz


def clips(t, raw, n, hz, lower=-1., upper=1.):
    """Sparse rows may omit non-clipped commands. Duration uses original indices."""
    t, raw = np.asarray(t, int), np.asarray(raw)
    check(len(t) == len(raw) and np.all((0 <= t) & (t < n)) and
          np.all(np.diff(t) > 0) and np.isfinite(raw).all(), "clip index")
    over = np.zeros(n)
    over[t] = abs(raw - np.clip(raw, lower, upper))
    peak = int(over.argmax())
    bad = over > 0
    big = over > .1
    return dict(clip_n=int(bad.sum()), clip_s=bad.sum()/hz, first_clip_s=at(first(bad), hz),
                peak_excess=over[peak], peak_raw=raw[np.searchsorted(t, peak)] if bad.any() else None,
                peak_clip_s=peak/hz if bad.any() else None, tiny_le_0p0001_n=int(((over <= 1e-4) & bad).sum()),
                excess_gt_0p1_n=int(big.sum()), first_gt_0p1_s=at(first(big), hz),
                longest_clip_s=max((j-i for i, j in spans(bad)), default=0)/hz,
                longest_gt_0p1_s=max((j-i for i, j in spans(big)), default=0)/hz)


def sparse(folder, episode):
    """Read the official one-based clipping ledger. Keep non-clipped rows unknown."""
    info = episode["action_clipping"]
    n = episode["steps"]
    k = info["clipped_steps"]
    if k:
        path = folder / f"seed{episode['seed']:05d}_clipped_actions.npz"
        check(path.name == Path(info["file"]).name, path)
        z = load(path)
        t, raw, applied = z["steps"]-1, z["raw_targets"], z["applied_targets"]
        check(t.shape == (k,) and raw.shape == applied.shape == (k, 8), path)
        np.testing.assert_array_equal(np.clip(raw[:, 7], -1, 1), applied[:, 7])
        diff = abs(raw - applied)
        check((diff.max(1) > 0).all(), path)
        digest = sha(path)
    else:
        t, raw = np.empty(0, int), np.empty((0, 8))
        diff, digest = raw, None
    arm = diff[:, :7].max(1)
    c = clips(t, raw[:, 7], n, 20)
    check((info["gripper_steps"], info["arm_steps"], info["max_arm_excess_rad"],
           info["max_gripper_excess"]) == (c["clip_n"], int((arm > 0).sum()),
                                           arm.max(initial=0), c["peak_excess"]), folder)
    return dict(**c, arm_clip_n=info["arm_steps"], arm_peak_excess_mrad=arm.max(initial=0)*1000,
                first_arm_clip_s=at(int(t[arm > 0][0])) if (arm > 0).any() else None,
                clip_sha256=digest)


def tacmind_result(root, r, receipt, preset=False):
    path = root / r["source"]
    data = read(path)
    check(sha(path, receipt) and data["status"] == "completed" and data["score_complete"]
          and data["development_only"] and data["scene_reset"] == "fresh_per_seed"
          and (data["model"], data["train_seed"], data["checkpoint_sha256"]) ==
          (r["policy"], 0, r["checkpoint"]) and data["control_hz"] == 20
          and data["replan_every_steps"] == 4 and data["score_type"] ==
          ("robustness" if preset else "nominal"), path)
    episodes = data["episodes"]
    check([e["seed"] for e in episodes] == list(TM_SEEDS) and
          sum(e["success"] for e in episodes) == data["successes"], path)
    e = episodes[r["scene"]-9000]
    check((e["status"], e["success"], e["steps"], e["reason"], e["perturbation"]["enabled"])
          == ("completed", r["success"], r["steps"], r["termination"], preset)
          and abs(e["simulation_seconds"]-e["steps"]/20) < 1e-6 and
          0 < e["steps"] <= data["max_steps"], (path, r["scene"]))
    if preset:
        check(e["perturbation"]["kinds"] == [r["family"]], path)
    return dict(sparse(path.parent, e), source_sha256=receipt, max_steps=data["max_steps"],
                final_reason=e["goal_status"].get("reason"))


def tacmind_arrays(root, r, verify=True):
    """Derivative NPZ is tied to the raw recorder, scorer and all sensor file digests."""
    path = root / r["trajectory"]
    m = read(path.parent / "metrics.json")
    source = root / m["source"]
    tr = read(source / "trace.json")
    goals = read(source / "goals.json")
    z = load(path)
    if not verify:
        return z, tr, goals
    check(m["trajectory_sha256"] == sha(path, r["trajectory_sha256"]) and
          m["run"] in source.parts and (r["group"] != "nominal" or m["run"] in Path(r["source"]).parts)
          and m["checkpoint"] == r["checkpoint"], path)
    sha(source / "trace.json", m["trace_sha256"])
    for name, digest in tr["files"].items():
        sha(source / name, digest)
    for name, arr in load(source / "trajectory.npz").items():
        np.testing.assert_array_equal(z[name], arr, err_msg=str(path))
    n = r["steps"]
    check((tr["task"], tr["mode"], tr["scene_seed"], tr["steps"]) ==
          (r["task"], r["policy"], r["scene"], n) and len(goals) == n
          and (tr["dt"], tr["decimation"], tr["physics_dt"]) == (.05, 5, .01)
          and tr["quaternion"] == "wxyz", path)
    np.testing.assert_array_equal(np.diff(z["sim_step"]), 1)
    np.testing.assert_allclose(z["time"], np.arange(n+1)/20, atol=1e-7)
    np.testing.assert_array_equal(z["success"], [e["success"] for e in goals])
    check(bool(z["success"].any()) == r["success"] and
          (r["policy"] == "expert" or not z["success"][:-1].any()), path)
    for key, a in tr["initial"].items():
        np.testing.assert_array_equal(z[key][0], a)
    j, g = (tr["contract"][k] for k in ("joint_action", "gripper_action"))
    check(j["state_names"] == tr["joint_names"] == j["arm_joint_names"] + g["joint_names"]
          and j["observations"] == "pre-action", path)
    q = z["joints"]
    raw, applied, controller = (z[k] for k in ("raw_targets", "applied_targets", "controller_command"))
    check(q.shape == (n+1, 9) and raw.shape == applied.shape == (n, 8), path)
    np.testing.assert_array_equal(z["actual_opening_m"], q[:, 7:].sum(1))
    np.testing.assert_allclose(np.clip(raw[:, :7], *np.array(tr["arm_limits"]).T),
                               applied[:, :7], atol=3e-6, rtol=0)
    np.testing.assert_allclose(controller[:, :7]*j["arm_scale"] + j["arm_offset"],
                               z["arm_processed"], atol=3e-6, rtol=0)
    np.testing.assert_allclose(z["arm_processed"], applied[:, :7], atol=3e-6, rtol=0)
    np.testing.assert_array_equal(np.clip(raw[:, 7], -1, 1), applied[:, 7])
    closed, opened = np.array(g["closed"]), np.array(g["open"])
    np.testing.assert_allclose(closed+(opened-closed)*(applied[:, 7:]+1)/2, z["finger_processed"],
                               atol=3e-6, rtol=0)
    if tr["mode"] != "expert":
        b = z["predicted_chunks"]
        check(b.shape == ((n+3)//4, 4 if tr["mode"] in RGB else 16, 8), path)
        np.testing.assert_array_equal(b[:, :4].reshape(-1, 8)[:n], raw)
    for pad in ("gel", "case"):
        force = z[pad+"_force_w"]
        check(force.shape == (n+1, 5, 2, len(tr["object_names"]), 3)
              and np.isfinite(force).all(), path)
        np.testing.assert_array_equal(np.linalg.norm(force, axis=-1).max(1), z[pad+"_peak_N"])
    return z, tr, goals


def ov_arrays(root, r, verify=True):
    path = root / r["trajectory"]
    expert = r["policy"] == "expert"
    physical = path if expert else path.parent / "physical" / path.name
    m = read(physical.with_suffix(".json"))
    d = load(physical)
    a = {} if expert else load(path)
    if verify:
        sha(physical, m["trace_sha256"])
        sha(physical.with_suffix(".zip"), m["frames_sha256"])
        check((m["seed"], m["arm"], m["success"], m["dt"]) ==
              (r["scene"], r["policy"], r["success"], 1/120), path)
        np.testing.assert_array_equal(d["tick"], np.arange(m["n"]+1))
        check(d["pad_valid"].all() and not d["stale"].any(), path)
        if not expert:
            meta = read(path.with_suffix(".json"))
            plan = read(path.parent / "manifest.json")
            sha(physical.with_suffix(".json"), meta["physical_sha256"])
            check(sha(path, r["trajectory_sha256"]) == meta["sha256"] and
                  (plan["task"], plan["seed"], plan["prefix"], plan["ticks_per_command"]) ==
                  (r["task"], 0, 8, 2) and plan["dt"] == 1/120 and
                  plan["weights"][r["policy"]] == meta["weights"] == r["checkpoint"]
                  and (meta["controls"], meta["ticks"]) == (r["steps"], m["n"]), path)
            n = r["steps"]
            off = int(r["policy"] == "diffusion")
            check(plan.get("prefix_start", {}).get(r["policy"], 0) == off and
                  a["blocks"].shape == ((n+7)//8, 16, 8) and m["n"] in (2*n, 2*n-1), path)
            x = a["blocks"][:, off:off+8].reshape(-1, 8)[:n].copy()
            x[:, 7] = np.clip(x[:, 7]*.04, 0, .039)
            np.testing.assert_array_equal(x, a["requested"])
            np.testing.assert_array_equal(np.repeat(x, 2, axis=0)[:m["n"]], a["actual"])
            for key, name in (("observed", "state"), ("actual", "sent"), ("ee", "ee")):
                np.testing.assert_array_equal(a[key], d[name])
    return a, d, m
