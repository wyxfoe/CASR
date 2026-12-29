"""Audit unmodified H200 readouts on a non-rendering CPU. No neural network imports."""
from __future__ import annotations

import csv
import gzip
import io
from pathlib import Path
import shutil

import numpy as np

from scripts.adaptive_plan import require, sha
from .common import (ENVIRONMENT, OUTPUTS, REVISION, TASK, check_array, compare, fingerprint,
                     publish, validate_reply, write_rows)

ATOL = RTOL = 5.e-5
SHORT = {"history": "hist", "current": "cur", "touch": "q"}
VIEWS = ("agent", "wrist")
SIDES = ("left", "right")


def branches(mode):
    require(mode in ("V", "NF"), "unsupported mode")
    return {"history": 64, "current": 32, **({"touch": 16} if mode == "NF" else {})}


def check_trace(raw, mode, n):
    """Compact captures stored identical K/V once and discarded Q rows 4–15."""
    require(n in (4, 16), "unknown action span")
    validate_reply(raw, mode)
    action = (20, n, 512)
    shapes = dict(OUTPUTS, tau=(20,), valid=(20,), x=action, y=action, query_input=action)
    for branch, size in branches(mode).items():
        for suffix in ("q", "out", "k", "v"):
            name = f"{branch}_{suffix}"
            if suffix in ("k", "v"):
                calls = len(raw[name])
                require(calls == 20 or (calls == 1 and n == 4), "K/V call layout")
                shapes[name] = (calls, size, 512)
            else:
                shapes[name] = action
    require(set(raw) == set(shapes), "incomplete or extra trace fields")
    for name, shape in shapes.items():
        check_array(raw[name], np.bool_ if name == "valid" else np.float32, shape, name)
    grid = np.arange(11, dtype=np.float32) / np.float32(10)
    clock = np.stack((grid[:-1], grid[:-1] + np.diff(grid) / np.float32(2)), axis=1).flatten()
    require(np.array_equal(raw["tau"], clock), "unexpected native midpoint clock")
    require(raw["valid"].all(), "masked history")
    gates = raw["gates"][:, :n]
    x = raw["x"]
    q0 = x + gates[..., 1:2] * raw["touch_out"] if mode == "NF" else x
    require(np.array_equal(raw["query_input"], q0), "norm_q input")
    y = raw["current_out"] + gates[..., 2:3] * raw["history_out"]
    require(np.array_equal(raw["y"], y), "history residual")


def attention(q, k, v, observed):
    """FP64 reconstruction on the on-disk Q/K/V layout, with full memory for each softmax."""
    def split(a):
        return a.astype(np.float64).reshape(*a.shape[:2], 8, 64).transpose(0, 2, 1, 3)
    q, k, v, observed = map(split, (q, k, v, observed))
    score = q @ k.swapaxes(-2, -1) / 8.
    weights = np.exp(score - score.max(axis=-1, keepdims=True))
    weights /= weights.sum(axis=-1, keepdims=True)
    row_error = abs(weights.sum(axis=-1) - 1.)
    require(np.isfinite(weights).all() and row_error.max() < 1e-12 and weights.min() >= 0.,
            "attention probability rows")
    error = abs(weights @ v - observed)
    fraction = error / (ATOL + RTOL * abs(observed))
    require(np.isfinite(error).all() and np.all(fraction <= 1.),
            f"SDPA outside fixed tolerance, max fraction {fraction.max()}")
    axes = (1, 2, 3)
    return weights, dict(max_abs=error.max(axis=axes), rmse=np.sqrt((error ** 2).mean(axis=axes)),
                         max_bound_fraction=fraction.max(axis=axes), max_row_error=row_error.max((1, 2)))


def reconstruct(raw, mode, n):
    check_trace(raw, mode, n)
    weights, rows = {}, []
    for branch in branches(mode):
        weight, stats = attention(*(raw[f"{branch}_{s}"] for s in ("q", "k", "v", "out")))
        weights[SHORT[branch]] = weight
        for i in range(20):
            rows.append(dict(memory=branch, call=i, step=i // 2, substep=("start", "midpoint")[i % 2],
                             tau=float(raw["tau"][i]), n_positions=n, heads=8, dim=64,
                             atol=ATOL, rtol=RTOL, **{k: float(v[i]) for k, v in stats.items()}))
    return weights, rows


def check_compact_archive(raw, maps, weights):
    """Recheck every preserved probability, conditional mask, gate and clock in the prefix cache."""
    require(set(maps) == {k for k, name in SHORT.items() if name in weights}
            | {"gates", "tau", "mass", "conditional", "conditional_valid"}, "wrong compact map fields")
    for k, w in weights.items():
        (name,) = (s for s, label in SHORT.items() if label == k)
        check_array(maps[name], np.float64, w.shape, name)
        require(abs(maps[name] - w).max() < 1e-12, "cached weights disagree")
    for key, expected in (("tau", raw["tau"]), ("gates", raw["gates"][:, :4])):
        check_array(maps[key], np.float32, expected.shape, key)
        require(np.array_equal(maps[key], expected), "compact " + key)
    joint = weights["hist"].reshape(20, 8, 4, 2, 2, 4, 4)
    mass = joint.sum(axis=(-1, -2))
    valid = mass > 1e-12
    check_array(maps["conditional_valid"], np.bool_, valid.shape, "conditional_valid")
    check_array(maps["mass"], np.float64, mass.shape, "mass")
    require(maps["conditional"].shape == joint.shape and maps["conditional"].dtype == np.float64
            and np.array_equal(valid, maps["conditional_valid"])
            and abs(maps["mass"] - mass).max() < 1e-12
            and np.isnan(maps["conditional"][~valid]).all()
            and np.allclose(maps["conditional"][valid], joint[valid] / mass[valid, None, None],
                            rtol=0, atol=1e-12), "compact conditional maps")


def reduce_means(weights, n):
    out = {}
    selections = {"first4": (slice(None), 4), "tau0_first4": (slice(1), 4)}
    if n == 16:
        selections.update(all16=(slice(None), 16), tau0_all16=(slice(1), 16))
    for branch, array in weights.items():
        require(array.shape[:3] == (20, 8, n), "wrong weight axes")
        for window, (calls, length) in selections.items():
            result = array[calls, :, :length].mean((0, 1, 2), dtype=np.float64)
            require(abs(result.sum() - 1.) < 1e-12, "invalid joint mass")
            out[f"{branch}_{window}"] = result
    return out


def gate_arrays(raw, mode):
    gates = raw["gates"]
    return dict(tau=raw["tau"], g_h=gates[..., 2], **({"g_q": gates[..., 1]} if mode == "NF" else {}))


def write_tables(work, job, raw, weights, means):
    t = job["request_t"]
    addresses = []
    for branch in weights:
        for token in range(weights[branch].shape[-1]):
            if branch == "q":
                finger, slot = divmod(token, 8)
                # TemporalAE k=3 convolution, then k=4 stride 4. Clip zero padding.
                source = list(range(t - 31, t + 1))[max(0, 4 * slot - 1):4 * slot + 5]
                view = SIDES[finger]
                row = col = ""
            else:
                group, cell = divmod(token, 16)
                camera, slot = divmod(group, 2 if branch == "hist" else 1)
                view = VIEWS[camera]
                row, col = divmod(cell, 4)
                source = list(range(t - 31, t, 2))[8 * slot:8 * (slot + 1)] if branch == "hist" else [t] * 4
            addresses.append(dict(job_id=job["job_id"], memory=branch, token=token, view=view,
                                  slot=slot, row=row, col=col, source_indices="|".join(map(str, source))))
    write_rows(work / "tokens.csv", addresses)
    long = []
    for name, values in means.items():
        branch, window = name.split("_", 1)
        for row in addresses:
            if row["memory"] == branch:
                long.append(dict(row, window=window, probability=values[row["token"]]))
        if branch == "q":
            np.savetxt(work / f"{name}.csv", values.reshape(2, 8), delimiter=",", fmt="%.17g")
        else:
            for index, matrix in enumerate(values.reshape(-1, 4, 4)):
                camera, slot = divmod(index, 2 if branch == "hist" else 1)
                np.savetxt(work / f"{name}_{VIEWS[camera]}_s{slot}.csv", matrix,
                           delimiter=",", fmt="%.17g")
    write_rows(work / "means.csv", long)
    write_rows(work / "gates.csv", [
        dict(job_id=job["job_id"], call=i, step=i // 2, substep=("start", "midpoint")[i % 2],
             tau=float(raw["tau"][i]), position=a, valid=int(raw["valid"][i]),
             g_h=float(raw["gates"][i, a, 2]),
             g_q=float(raw["gates"][i, a, 1]) if "q" in weights else "N/A")
        for i in range(20) for a in range(16)])
    with gzip.GzipFile(str(work / "heads.csv.gz"), mode="xb", compresslevel=4, mtime=0) as gz:
        with io.TextIOWrapper(gz, encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(["job_id", "call", "head", "tau", "position"] +
                            [f"{r['memory']}_{r['token']}" for r in addresses])
            row_values = np.concatenate(list(weights.values()), axis=-1)
            for i, h, a in np.ndindex(row_values.shape[:3]):
                writer.writerow([job["job_id"], i, h, float(raw["tau"][i]), a, *row_values[i, h, a]])


def export(folder, job, raw, reference, hashes, provenance, *, origin, n, originals=None,
           compact=None, self_metadata=None):
    """No cross result can pass without the matching complete, verified source run."""
    mode = job["replay_mode"]
    common = {k: hashes[k] for k in ("rgb", "length", "state")}
    common["noise"] = fingerprint(reference["noise"])
    if job["role"] == "cross":
        require(self_metadata and self_metadata["role"] == "self" and self_metadata["complete"]
                and self_metadata["verified"] and self_metadata["common_sha256"] == common
                and all(job[k] == self_metadata[k] for k in
                        ("archive_key", "request_t", "train_seed", "source_mode", "scene")),
                "cross before source replay or different packet")
    response = compare(raw, reference, job)
    require(response["exact"], "reply mismatch " + job["job_id"])
    weights, rows = reconstruct(raw, mode, n)
    if compact is not None:
        check_compact_archive(raw, compact, weights)
    means = reduce_means(weights, n)
    summary = {k: max(row[k] for row in rows) for k in
               ("max_abs", "max_bound_fraction", "max_row_error")}
    metadata = dict(job, **ENVIRONMENT, task=TASK, revision=REVISION, origin=origin,
                    n_positions=n, complete=n == 16, self_verified=True, verified=True,
                    common_sha256=common, touch_sha256=hashes.get("touch") if mode == "NF" else None,
                    outputs_sha256={k: fingerprint(raw[k]) for k in OUTPUTS},
                    response=response, trace_file="raw.npz" if n == 16 else "trace.npz",
                    provenance=provenance, sdpa=summary,
                    weight_axes=["velocity_call", "head", "action_position", "token"],
                    historical_axes=["camera", "slot", "row", "column"],
                    camera_order=list(VIEWS), finger_order=list(SIDES), gate_order=["gf", "gq", "gh"],
                    gates_positions=16, full_softmax_keys=branches(mode),
                    velocity_calls=20, head_dim=64, scale=0.125, atol=ATOL, rtol=RTOL,
                    listwise_normalization="per memory over all keys", unit="probability",
                    valid_scope="all_positions" if n == 16 else "prefix_only_unpaired_preview")
    with publish(folder, metadata) as work:
        for name, file in (originals or {}).items():
            require(Path(name).name == name and not (work / name).exists(), "original file name")
            shutil.copyfile(file, work / name)
            require(sha(work / name) == sha(file), "changed archived material")
        if n == 16:
            np.savez_compressed(work / "raw.npz", **raw)
        else:
            require((work / "trace.npz").is_file(), "compact source trace missing")
        np.savez_compressed(work / "weights.npz", **weights, **gate_arrays(raw, mode))
        np.savez(work / "means.npz", **means)
        write_rows(work / "checks.csv", rows)
        write_tables(work, job, raw, weights, means)
    return metadata
