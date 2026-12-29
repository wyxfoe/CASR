"""Frozen identities, axes and numeric reductions for the Fig. 6 archive."""
from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np

TIMES = (48, 52, 56)
MODES = ("V", "NF")
CAMERAS = ("agent", "wrist")
VIEWS = CAMERAS + ("left", "right")
SLOTS = ("early", "late", "current")
ROWS = ("V", "NF", "diff")
ESTIMATES = ("main", "tau0", "all16")
LABELS = {"V": "Vision", "NF": "CASR", "diff": "CASR − Vision"}
TIME_LABELS = {48: "Before contact", 52: "First tactile evidence", 56: "Next plan"}
EPS = 1e-12
SLOT_METRICS = ("E", "agent_late", "wrist_early", "wrist_late")
LOCATION_METRICS = ("target", "distractor", "target_cond", "distractor_cond")
METRICS = SLOT_METRICS + LOCATION_METRICS
PAIR_ONLY = ("tv64", "tv_early")

REFERENCES = {
    "replay_jobs.csv": "a88c970f0431af6a1c34d0676840ccb7d954bcba115a667b3c93b3d80ead8bed",
    "requests.csv": "aec9a35a53cbc6c1b7cb5594cfa4740e790cf540b9e08bfaaba8633b823199cb",
    "trajectories.csv": "16545ef6bc2d0c810ddd62c73b848d516b3de56b927606d97331dfd6234412aa",
    "weights.csv": "a313a42b8e108c85ece46b401b82a23920f4f721509b943c9df4d5e08cf5f117",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def fingerprint(arr):
    return hashlib.sha256(np.ascontiguousarray(arr)).hexdigest()


def read_json(path):
    return Path(path).read_text(encoding="utf-8")


def read(path):
    return json.loads(read_json(path))


def save(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True,
                               allow_nan=False) + "\n", encoding="utf-8")


def write_csv(path, rows, columns=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = list(rows)
    if columns is None:
        require(rows, "No rows or explicit columns for " + path.name)
        columns = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def rows(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def references(folder):
    for name, expected in REFERENCES.items():
        require(sha(folder / name) == expected, "Different frozen reference file " + name)
    tracks = rows(folder / "trajectories.csv")
    requests = {(r["archive_key"], int(r["request_t"])): r for r in rows(folder / "requests.csv")}
    jobs = {(r["archive_key"], int(r["request_t"]), r["replay_mode"]): r
            for r in rows(folder / "replay_jobs.csv")}
    require((len(tracks), len(requests), len(jobs)) == (13, 39, 78), "Unexpected cohort")
    for tr in tracks:
        k = tr["archive_key"]
        for t in TIMES:
            r = requests[k, t]
            for i, slot in enumerate(("early", "late")):
                indices = list(map(int, r[slot + "_indices"].split("|")))
                require(indices == history(t)[8 * i:8 * (i + 1)], k + " history clock")
            for mode in MODES:
                j = jobs[k, t, mode]
                require(j["train_seed"] == tr["train_seed"] and j["source_mode"] == tr["source_mode"]
                        and j["scene"] == tr["scene"] and j["noise_id"] == tr["noise_id"]
                        and ((j["role"] == "self") == (tr["source_mode"] == mode)), k + " job identity")
    return tracks, jobs


def history(t):
    require(t in TIMES, "Unregistered control time")
    return list(range(t - 31, t, 2))


def native_tau():
    """Reconstruct the fixed FP32 grid, never substitute for logged tau in attention."""
    grid = np.linspace(0, 1, 11, dtype=np.float32)
    return np.stack((grid[:-1], grid[:-1] + np.diff(grid) / 2), axis=1).ravel()


def cell(center):
    """Model image coordinates refer to boundaries, origin at top left."""
    x, y = center
    require(0 <= x < 256 and 0 <= y < 256, "Center outside 256 × 256 support")
    return (int(y // 64), int(x // 64))


def roi_metrics(roi, t):
    """No annotation is inferred from attention. The analysis frame stays at 27."""
    ref = roi.get("agent", {}).get("t027", {})
    places = {}
    for kind in ("target", "distractor"):
        obj = ref.get(kind, {})
        center = obj.get("center_xy")
        if obj.get("visible") is not True or center is None:
            return None, "reference_missing_or_invisible"
        pos = cell(center)
        if obj.get("grid_rc") is not None:
            require(tuple(obj["grid_rc"]) == pos, "Inconsistent supplied ROI coordinates")
        places[kind] = pos
    if places["target"] == places["distractor"]:
        return None, "same_cell"
    window = roi.get("windows", {}).get(f"t{t:03}", {})
    valid = window.get("valid_for_comparison", roi.get("valid_for_comparison", False))
    if isinstance(valid, dict):
        valid = valid.get(f"t{t:03}", valid.get(str(t)))
    for kind in places:
        stable = window.get(kind, {}).get("stable", ref[kind].get("stable", False))
        if isinstance(stable, dict):
            stable = stable.get(f"t{t:03}", stable.get(str(t)))
        if stable is not True:
            return None, "unstable_or_unknown"
    if valid is not True:
        return None, "unverified"
    return places, "valid"


def check_weights(array, tokens, npos):
    require(array.dtype == np.float64 and array.shape == (20, 8, npos, tokens),
            "Expected FP64 [20, 8, action, token]")
    require(np.isfinite(array).all() and array.min() >= 0
            and np.max(np.abs(array.sum(axis=-1) - 1)) <= EPS, "Invalid attention probabilities")


def reduce_weights(arrays, mode, npos):
    """Only 0–3 for main and tau0. Missing positions never enter the all16 view."""
    require(mode in MODES and npos in (4, 16), "Unknown branch or action count")
    require(np.array_equal(arrays["tau"], native_tau()), "Unexpected midpoint clock")
    result = {}
    shapes = {"hist": (2, 2, 4, 4), "cur": (2, 4, 4)}
    if mode == "NF":
        shapes["q"] = (2, 8)
    else:
        require("q" not in arrays and "g_q" not in arrays, "V must not contain tactile attention")
    for name, shape in shapes.items():
        w = arrays[name]
        check_weights(w, math.prod(shape), npos)
        for key, part in (("main", w[:, :, :4]), ("tau0", w[:1, :, :4]), ("all16", w)):
            if key == "all16" and npos != 16:
                continue
            avg = part.mean(axis=(0, 1, 2), dtype=np.float64).reshape(shape)
            require(abs(float(avg.sum()) - 1) <= EPS, "Averaging did not conserve probability")
            result[f"{key}_{name}"] = avg
    for name in (("g_h", "g_q") if mode == "NF" else ("g_h",)):
        g = arrays[name]
        require(g.dtype == np.float32 and g.shape == (20, 16) and np.isfinite(g).all()
                and g.min() >= 0 and g.max() <= 1, "Gate outside [0,1] or wrong dtype or shape")
        result[name] = g
    result["tau"] = arrays["tau"]
    return result


def metrics(hist, places):
    if hist is None:
        return {k: None for k in METRICS}
    require(hist.shape == (2, 2, 4, 4) and abs(float(hist.sum()) - 1) <= EPS,
            "Invalid global 64-token support")
    values = dict(zip(SLOT_METRICS, map(float, hist.sum(axis=(-1, -2)).ravel()), strict=True))
    for kind in ("target", "distractor"):
        raw = float(hist[0, 0][places[kind]]) if places else None
        values[kind] = raw
        values[kind + "_cond"] = raw / values["E"] if raw is not None and values["E"] > EPS else None
    return values


def subtract(a, b):
    return a - b if a is not None and b is not None else None


def distance(v, nf):
    """TV on the global bank and separately within the external early slot."""
    a, b = v[0, 0], nf[0, 0]
    ta, tb = a.sum(), b.sum()
    cond = float(0.5 * np.abs(a / ta - b / tb).sum()) if min(ta, tb) > EPS else None
    return float(0.5 * np.abs(v - nf).sum()), cond


def pair_status(v, nf):
    if not (v and nf):
        return "missing_" + ("both" if not v and not nf else ("V" if not v else "NF"))
    if not v["complete"] or not nf["complete"]:
        return "partial"
    if not all(r["verified"] for r in (v, nf)):
        return "unverified"
    if sorted(r["role"] for r in (v, nf)) != ["cross", "self"]:
        return "invalid_roles"
    if not next(r["self_verified"] for r in (v, nf) if r["role"] == "self"):
        return "source_not_reproduced"
    if any(v[k] != nf[k] for k in ("archive_key", "request_t", "train_seed", "source_mode")):
        return "mismatched_keys"
    if not v["common_sha256"] or v["common_sha256"] != nf["common_sha256"]:
        return "mismatched_common_fields"
    return "paired"


def map_key(view, slot):
    if slot == "current":
        return "cur", (CAMERAS.index(view),)
    return "hist", (CAMERAS.index(view), SLOTS.index(slot))


def estimate_maps(observation, estimate="main"):
    """Return only available branches. A difference always needs a passed complete pair."""
    maps = {}
    for mode in MODES:
        data = observation.get(mode, {})
        if estimate + "_hist" in data:
            maps[mode] = {name: data[estimate + "_" + name] for name in ("hist", "cur")}
    if observation["status"] == "paired":
        require(set(maps) == set(MODES), "Complete pair missing a reduction")
        maps["diff"] = {name: maps["NF"][name] - maps["V"][name] for name in ("hist", "cur")}
    return maps


def freeze_limits(observations, overrides):
    peaks = {"weights": None, "difference": None}
    for obs in observations.values():
        for mode, banks in estimate_maps(obs).items():
            family = "difference" if mode == "diff" else "weights"
            value = max(float(np.abs(w).max()) * 100 for w in banks.values())
            peaks[family] = max(peaks[family] or 0, value)
    limits = {}
    for name, peak in peaks.items():
        if peak is None:
            limits[name] = None
            continue
        requested = overrides.get(name)
        if requested is None:
            requested = max(0.5, math.ceil(2 * peak) / 2)
        require(isinstance(requested, (float, int)) and math.isfinite(requested)
                and requested > 0 and requested >= peak, "Colour limit would clip " + name)
        limits[name] = requested
    return limits, peaks
