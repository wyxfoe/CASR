"""CPU-only independent Q/K/V audit of compact captures and the six frozen E reads."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from scripts.adaptive_plan import require, sha
from scripts.paper_nf.E.attention import ATOL, RTOL
from . import legacy, trace
from .capture import capture_header
from .schedule import options, packets, publish, selected, selection, verified


def recompute(q, k, v, actual, stored):
    """Keep concatenated tokens in their original layout. No SDPA or E matmul path."""
    n = stored.shape[2]

    def split(array):
        return array.astype(np.float64).reshape(len(array), -1, 8, 64)

    q, k, v = split(q[:, :n]), split(k), split(v)
    logits = np.einsum("cahd,cthd->chat", q, k) * .125
    # Stable log-sum-exp is independent of E's explicit softmax reduction.
    centered = logits - logits.max(-1, keepdims=True)
    w = np.exp(centered - np.logaddexp.reduce(centered, axis=-1, keepdims=True))
    predicted = np.einsum("chat,cthd->cahd", w, v).reshape(20, n, 512)
    native = actual[:, :n].astype(np.float64)
    error = abs(predicted - native)
    fraction = error / (ATOL + RTOL * abs(native))
    require(np.all(fraction <= 1), "independent WV disagrees with native SDPA")
    distance = abs(w - stored)
    require(np.max(distance) <= 1e-12 and np.max(abs(stored.sum(-1) - 1)) <= 1e-12
            and (stored >= 0).all(), "independent QK disagrees with stored probabilities")
    return dict(max_abs=float(error.max()), max_bound_fraction=float(fraction.max()),
                max_weight_error=float(distance.max()), by_call_max_abs=error.max((1, 2)).tolist())


def check_maps(x, maps, mode, n):
    branches = trace.branches(mode)
    require(set(maps) == set(branches) | {"gates", "tau", "mass", "conditional", "conditional_valid"},
            "unexpected map keys")
    for key, expected in (("gates", x["gates"][:, :n]), ("tau", x["tau"])):
        require(maps[key].dtype == np.float32 and np.array_equal(maps[key], expected),
                "changed native " + key)
    errors = {}
    for branch, tokens in branches.items():
        w = maps[branch]
        require(w.dtype == np.float64 and w.shape == (20, 8, n, tokens), "wrong attention layout")
        errors[branch] = recompute(*(x[f"{branch}_{k}"] for k in ("q", "k", "v", "out")), w)
    mass, cond, valid = (maps[k] for k in ("mass", "conditional", "conditional_valid"))
    require(mass.shape == valid.shape == (20, 8, n, 2, 2) and cond.shape == mass.shape + (4, 4)
            and mass.dtype == cond.dtype == np.float64 and valid.dtype == np.bool_,
            "wrong conditional layout")
    for i in range(4):
        group = maps["history"][..., 16*i:16*(i+1)]
        denominator = group.sum(-1)
        camera, slot = divmod(i, 2)
        mask = valid[..., camera, slot]
        probability = cond[..., camera, slot, :, :].reshape(group.shape)
        require(np.array_equal(mask, denominator > trace.MIN_MASS)
                and np.allclose(mass[..., camera, slot], denominator, rtol=0, atol=1e-14)
                and np.isnan(probability[~mask]).all()
                and np.allclose(probability[mask], group[mask] / denominator[mask, None],
                                rtol=0, atol=1e-13), "conditional spatial distribution")
    return errors


def read_new(args, meta, rows):
    folder = args.packets / meta["key"]
    for record, _, expected in packets(folder, meta, rows):
        case = args.captures / meta["key"] / f"t{record['t']:03d}"
        cap = verified(case, capture_header(meta, record, folder))
        require(set(cap["files"]) == {"trace.npz", "attention.npz"}, "capture schema")
        with np.load(case / "trace.npz", allow_pickle=False) as z:
            x = dict(z)
        with np.load(case / "attention.npz", allow_pickle=False) as z:
            maps = dict(z)
        trace.validate(x, meta["mode"], record["executed"])
        audit = trace.response(x, expected, record)
        require(all(cap[k] == v for k, v in audit.items()), "different response audit")
        origin = dict(source="natural_replay", packet_sha256=cap["files"]["trace.npz"],
                      packets_sha256=cap["packets_sha256"], capture_manifest_sha256=sha(case / "manifest.json"),
                      response_origin="native_copies", **audit)
        yield record, x, maps, origin


def read_old(examples, meta, rows):
    for row in rows:
        if row["source"] != "reuse_example":
            continue
        t = int(row["t"])
        old, record, x, maps = examples[meta["key"], t]
        require(all(old[k] == meta[k] for k in old.keys() & meta.keys())
                and record["executed"] == int(row["executed"])
                and record["history"] == list(map(int, row["history_source_indices"].split("|")))
                and record["touch"] == list(range(t-31, t+1)), "legacy schedule or identity mismatch")
        origin = dict(source="reuse_example", packet_sha256=old["files"][f"t{t:03d}.npz"],
                      packets_sha256=old["packets_sha256"], capture_manifest_sha256=legacy.PROJECTIONS[meta["scene"]],
                      heads_manifest_sha256=legacy.HEADS, tables_manifest_sha256=legacy.TABLES,
                      response_origin="old_probe_exact_and_stored_gates", status="exact",
                      actual_sha256=record["outputs"])
        yield dict(record, events=row["events"]), x, maps, origin


def audit_case(out, meta, record, x, maps, origin):
    from recog07_freeze_report_trace import noise_hash

    t, n = record["t"], record["executed"]
    require(noise_hash(meta["scene"], t) == record["outputs"]["noise"], "independent FM seed")
    errors = check_maps(x, maps, meta["mode"], n)
    header = dict(meta, **origin, kind="natural_verified", request=record, verifier_sha256=sha(__file__),
                  conditional_min_mass=trace.MIN_MASS,
                  near_zero_count=int((~maps["conditional_valid"]).sum()))
    folder = out / meta["key"] / f"t{t:03d}"
    if folder.exists():
        saved = verified(folder, header)
        require(set(saved["files"]) == {"attention.npz"}, "incomplete audit outputs")
        with np.load(folder / "attention.npz", allow_pickle=False) as z:
            require(set(z.files) == set(maps) and all(np.array_equal(z[k], v, equal_nan=True)
                                                       for k, v in maps.items()), "audit changed")
    else:
        with publish(folder, dict(header, checks=errors)) as work:
            np.savez_compressed(work / "attention.npz", **maps)
    print(meta["key"], t, origin["source"], origin["status"], "WV max abs",
          max(r["max_abs"] for r in errors.values()), flush=True)
    if origin["status"] != "exact":
        print("quarantine", meta["key"], t, origin["differences"], flush=True)
    return origin["status"]


def run(args):
    groups = selection(args)
    want_new, want_old = args.source != "reuse", args.source != "new"
    have_old = any(r["source"] == "reuse_example" for _, rows in groups for r in rows)
    if want_new:
        require(args.packets and args.captures, "expected --packets and --captures")
    if want_old and have_old:
        require(args.old_root, "expected --old-root for the six frozen E examples")
    require(all(not args.out.resolve().is_relative_to(p.resolve()) for p in
                (args.packets, args.captures, args.old_root) if p), "use an isolated verification tree")
    examples = legacy.load(args.old_root) if want_old and have_old else {}
    failures, count = [], 0
    for meta, rows in groups:
        streams = []
        if want_new and selected(rows):
            streams.append(read_new(args, meta, rows))
        if examples:
            streams.append(read_old(examples, meta, rows))
        for stream in streams:
            for record, x, maps, origin in stream:
                status = audit_case(args.out, meta, record, x, maps, origin)
                count += 1
                if status != "exact":
                    failures.append((meta["key"], record["t"]))
    require(count, "selection contains no requested sources")
    print("checked", count, "quarantined", len(failures), flush=True)
    require(not failures, f"quarantined replay mismatches {failures}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    options(parser)
    parser.add_argument("--source", choices=("all", "new", "reuse"), default="all")
    for name in ("packets", "captures", "old-root"):
        parser.add_argument("--" + name, type=Path)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
