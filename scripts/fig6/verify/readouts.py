"""Second implementation of the native readout audit, in NumPy on the CPU.

Read projection rows and independently form dot products with einsum and a
log-sum-exp normalizer. Compact traces remain prefix evidence only. No missing
query or value is estimated from another request.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .common import (DEPLOY, arrays, check, digest, fingerprint, load, rows, safe_child)

BRANCHES = {"hist": ("history", 64), "cur": ("current", 32), "q": ("touch", 16)}
CLOCK = np.array([v for a, b in zip(range(10), range(1, 11))
                  for v in (np.float32(a / 10), np.float32(a / 10) +
                            (np.float32(b / 10) - np.float32(a / 10)) * np.float32(.5))])
DEPLOY_PACKAGE = "d6f254104c84c627b86c030aa0ef6170233af0b7e0b51f07500778a44f2aeb89"


def tensor(value, shape, dtype=np.float32):
    check(value.shape == shape and value.dtype == dtype and np.isfinite(value).all(),
          f"expected a finite {shape} {np.dtype(dtype).name} array")
    return value


def metadata(folder, job, n):
    path = folder / "metadata.json"
    check(digest(path) == (folder / "READY").read_text().strip(), "broken capture seal")
    meta = load(path)
    check(all(str(meta[k]) == v for k, v in job.items()) and meta["complete"] is (n == 16)
          and meta["n_positions"] == n and meta["self_verified"] is True and meta["verified"] is True
          and meta["device"] == "NVIDIA H200" and meta["torch"] == "2.7.0+cu126"
          and meta["precision"] == "high" and meta["origin"] in ("cache", "forward")
          and meta["revision"] == DEPLOY and meta["package_sha256"] == DEPLOY_PACKAGE,
          "capture identity, completeness or arithmetic environment")
    check(meta["trace_file"] == ("raw.npz" if n == 16 else "trace.npz")
          and meta["scale"] == 1 / 8 and meta["head_dim"] == 64 and meta["velocity_calls"] == 20
          and meta["gate_order"] == ["gf", "gq", "gh"] and meta["camera_order"] == ["agent", "wrist"]
          and meta["historical_axes"] == ["camera", "slot", "row", "column"], "capture schema")
    check(set(meta["files"]) == {p.name for p in folder.iterdir()} - {"metadata.json", "READY"},
          "unlisted or missing capture files")
    for rel, expected in meta["files"].items():
        check(digest(safe_child(folder, rel)) == expected, "capture file checksum " + rel)
    return meta


def solve(raw, name, width, n):
    """Work in [call, position, head, feature] until final serialization."""
    def split(suffix, length):
        x = raw[name + "_" + suffix]
        calls = x.shape[0]
        check(calls == 20 or (n == 4 and suffix in ("k", "v") and calls == 1),
              "invalid time dimension")
        return tensor(x, (calls, length, 512)).reshape(calls, length, 8, 64).astype(np.float64)

    q, k, v, actual = split("q", n), split("k", width), split("v", width), split("out", n)
    logits = np.einsum("tahd,tkhd->tahk", q, k, optimize=False) / np.sqrt(64.)
    log_sum = np.logaddexp.reduce(logits, axis=-1, keepdims=True)
    w = np.exp(logits - log_sum)
    row_error = float(np.max(np.abs(np.sum(w, axis=-1) - 1)))
    check(row_error < 1e-12 and (w >= 0).all() and np.isfinite(w).all(), "softmax normalization")
    y = np.einsum("tahk,tkhd->tahd", w, v, optimize=False)
    error = np.abs(y - actual)
    ratio = error / (5e-5 + 5e-5 * np.abs(actual))
    check((ratio <= 1).all(), "component outside native SDPA tolerance")
    info = dict(memory=name, positions=n, weights=w.size, readout_elements=y.size,
                row_sum_error=row_error, max_abs=float(error.max()), max_bound_ratio=float(ratio.max()))
    return w.swapaxes(1, 2), info


def residuals(raw, mode, n):
    check(n in (4, 16) and mode in ("V", "NF"), "unregistered readout")
    check(np.array_equal(tensor(raw["tau"], (20,)), CLOCK), "flow clock")
    check(tensor(raw["valid"], (20,), np.bool_).all(), "unexpected invalid history")
    gates = tensor(raw["gates"], (20, 16, 3))
    first = 1 if mode == "NF" else 2
    check((gates[..., :first] == -1).all() and (gates[..., first:] >= 0).all()
          and (gates[..., first:] <= 1).all(), "missing gate sentinel or out-of-range gate")
    shape = (20, n, 512)
    query = tensor(raw["x"], shape)
    if mode == "NF":
        query = query + tensor(raw["touch_out"], shape) * gates[:, :n, 1, None]
    else:
        check(not any(name.startswith("touch_") for name in raw), "unexpected V tactile path")
    expected = tensor(raw["current_out"], shape) + tensor(raw["history_out"], shape) * gates[:, :n, 2, None]
    check(np.array_equal(query, tensor(raw["query_input"], shape)), "pre-norm historical query")
    check(np.array_equal(expected, tensor(raw["y"], shape)), "gated history residual")


def reductions(w):
    """Independent order of summation over evaluations, heads and action positions."""
    def reduce(a):
        return a.mean(axis=2).mean(axis=1).mean(axis=0)
    result = {"main": reduce(w[:, :, :4]), "tau0": reduce(w[:1, :, :4])}
    if w.shape[2] == 16:
        result.update(all16=reduce(w), tau0_all16=reduce(w[:1]))
    for vector in result.values():
        check(abs(float(vector.sum()) - 1) < 1e-12, "mass loss in reduction")
    return result


def verify_csv(folder, job_id, weights, n):
    names = list(weights)
    columns = [f"{key}_{index}" for key in names for index in range(weights[key].shape[-1])]
    count = 0
    for row in rows(folder / "heads.csv.gz"):
        call, head, pos = map(int, (row["call"], row["head"], row["position"]))
        check(row["job_id"] == job_id and count == (8 * call + head) * n + pos and
              0 <= pos < n and 0 <= head < 8 and 0 <= call < 20 and float(row["tau"]) == CLOCK[call],
              "shifted head, position or evaluation")
        exported = np.array([float(row[c]) for c in columns])
        expected = np.concatenate([weights[k][call, head, pos] for k in names])
        check(np.max(abs(exported - expected)) < 1e-12, "long table weights")
        count += 1
    check(count == 160 * n, "missing individual heads")
    sizes = {k: w.shape[-1] for k, w in weights.items()}
    seen = set()
    for r in rows(folder / "tokens.csv"):
        name, i = r["memory"], int(r["token"])
        check((name, i) not in seen and 0 <= i < sizes[name] and r["job_id"] == job_id, "token identity")
        seen.add((name, i))
        if name != "q":
            slots = 2 if name == "hist" else 1
            flat = int(r["row"]) * 4 + int(r["col"])
            check(i == flat + 16 * (int(r["slot"]) + slots * ["agent", "wrist"].index(r["view"])),
                  "historical token order")
        else:
            check(i == int(r["slot"]) + 8 * ["left", "right"].index(r["view"]), "touch token order")
    check(len(seen) == sum(sizes.values()), "token coverage")


def review(folder: Path, job, n, source, packet, *, long_table=True):
    meta = metadata(folder, job, n)
    mode, key = job["replay_mode"], job["job_id"]
    common = {field: source[field + "_sha256"] for field in ("rgb", "state", "length", "noise")}
    check(meta["common_sha256"] == common and all(fingerprint(packet[k]) == v for k, v in common.items()),
          "common fields from a different observation")
    if mode == "NF":
        check(meta["touch_sha256"] == fingerprint(packet["touch"]) == source["touch_sha256"],
              "NF must use the original tactile history")
    else:
        check(meta["touch_sha256"] is None, "V must omit tactile inputs")
    raw, exported, means = (arrays(folder / name) for name in (meta["trace_file"], "weights.npz", "means.npz"))
    residuals(raw, mode, n)
    for field in ("noise", "target", "gates"):
        value = tensor(raw[field], (20, 16, 3) if field == "gates" else (16, 8))
        check(fingerprint(value) == meta["outputs_sha256"][field], "prediction output digest")
        if field == "noise" or job["role"] == "self":
            check(value.tobytes() == packet[field].tobytes(), f"archived {field} mismatch")
    check(np.array_equal(raw["tau"], exported["tau"]) and np.array_equal(exported["g_h"], raw["gates"][..., 2]),
          "exported gate or clock")
    if mode == "NF":
        check(np.array_equal(exported["g_q"], raw["gates"][..., 1]), "query gate")
    else:
        check("g_q" not in exported and "q" not in exported, "invented V channel")
    reduced, diagnostics, weights = {}, [], {}
    for bank, (name, width) in BRANCHES.items():
        if bank == "q" and mode == "V":
            continue
        w, stats = solve(raw, name, width, n)
        weights[bank] = w
        gap = float(np.max(abs(w - tensor(exported[bank], w.shape, np.float64))))
        check(gap < 1e-12, "independent softmax mismatch")
        diagnostics.append(dict(job_id=key, **stats, probability_abs_error=gap))
        for window, vector in reductions(w).items():
            suffix = {"main": "first4", "tau0": "tau0_first4"}.get(window, window)
            check(np.max(abs(vector - tensor(means[f"{bank}_{suffix}"], (width,), np.float64))) < 1e-12,
                  "first-four or sensitivity reduction")
            reduced.setdefault(window, {})[bank] = vector
    if long_table:
        verify_csv(folder, key, weights, n)
    return meta, reduced, diagnostics
