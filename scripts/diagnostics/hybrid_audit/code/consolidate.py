"""Check the three normal archives and emit one row for each distinct policy."""
import argparse
import csv
import hashlib
from pathlib import Path

import numpy as np

if __package__:
    from . import audit, records
else:
    import audit
    import records


def verify_shared(task, group):
    if task == "crossed":
        return None
    directory = records.BATCH / "shared" / task.replace("/", "")
    ready = records.read(directory / "ready.json")
    for filename in ("inputs.npz", "models.json"):
        records.verify(directory / filename, ready["files"][filename])
    models = records.read(directory / "models.json")["models"]
    for row in group:
        item = models[f'{row["arm"]}_s{row["seed"]}']
        records.require(item["completed"]["sha256"]["policy.pt"] == row["asset_sha256"]["policy.pt"]
                        and item["manifest"]["config_sha256"] == row["config_sha256"], "shared policy")
    e = group[0]["evidence"]
    ix = e["archive_rows"]
    with np.load(directory / "inputs.npz", allow_pickle=False) as data:
        np.testing.assert_array_equal(data["ids"][ix], e["ids"])
        records.require(all(records.array_sha(data[k]) == h for k, h in e["norm_hashes"].items())
                        and records.array_sha(data["cond"][ix]) == e["input_hashes"]["cond"]
                        and records.array_sha(data["y"][ix]) == e["input_hashes"]["target"]
                        and records.array_sha(data["z"][ix]) == group[0]["samples"][0]["noise_sha256"],
                        "shared numeric rows or noise")
    path = directory / "features.npz"
    if path.exists():
        records.verify(path, ready["files"][path.name])
        with np.load(path, allow_pickle=False) as bank:
            for k in ("video", "touch"):
                records.require(records.array_sha(bank[k][ix]) == e["input_hashes"][k], "shared frozen tokens")
    return dict(ready_sha256=records.sha(directory / "ready.json"), numeric=True,
                local_frozen_features=path.exists(), models=len(group))


def summarize(group):
    cases = [case for r in group for case in (r["field"], *r["grid"])]
    errors = {k: max(c["errors"][k] for c in cases) for k in
              ("velocity_rel", "velocity_max", "casr_max", "casr_rel", "loss_delta",
               "touch_row_sum_max", "video_row_sum_max", "touch_attention_max", "video_attention_max")}
    records.require(all(c["errors"]["exact_sdpa"] for c in cases), "functional equality")
    pairs = [(v, r["task"], r["arm"], r["seed"], s["draw"], r["evidence"]["ids"][j])
             for r in group for s in r["samples"] for j, v in enumerate(s.get("joint_max_mrad", []))]
    g = [c["grads"] for c in cases if c["grads"]["gate_grad"] is not None]
    h = [d for d in g if d["query_z_l2"] is not None]
    return dict(models=len(group), field_batches=len(cases),
                grid_batches=len(cases) - len(group), max_errors=errors,
                max_gate_error=max(abs(d["gate_grad"] - d["gate_expected"]) for d in g),
                hybrids=len(h), max_z_vjp_relative=max(d["z_vjp_rel"] for d in h),
                paired_blocks=len(pairs), worst_joint_mrad=max(pairs, default=None),
                worst_gripper=max((v for r in group for s in r["samples"] for v in s.get("grip_max", [])),
                                  default=None),
                hybrid_gate=[r["gate"] for r in group if r["arm"] == "hybrid"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", nargs=3, default=["primary_01", "extensions_01", "recog03_cache_01"])
    p.add_argument("--name", required=True)
    args = p.parse_args()
    out = records.OUT / args.name
    records.require(out.resolve().parent == records.OUT and Path.cwd() == records.ROOT, "output path")
    rows, sources, full, replay = [], {}, [], []
    for name in args.runs:
        d = records.OUT / name
        records.require(d.resolve().parent == records.OUT, "input path")
        summary = records.read(d / "summary.json")
        records.require(summary["passed"] and not summary["cuda_initialized"], "CPU completion receipt")
        for file, digest in summary["files"].items():
            records.verify(d / file, digest)
        for file in ("native.py", "formula.py"):
            # Initial evidence scripts had one additional blank line at EOF.
            data = (Path(__file__).parent / file).read_bytes().rstrip(b"\n") + b"\n"
            records.require(summary["script_sha256"][file] in
                            {hashlib.sha256(data + end).hexdigest() for end in (b"", b"\n")},
                            f"changed numerical code {file}")
        data = records.read(d / "acceptance.json")["models"]
        audit.validate_matrix(summary["tasks"], data)
        sources[name] = records.sha(d / "summary.json")
        with (d / "replay.csv").open() as stream:
            replay.extend(csv.DictReader(stream))
        for r in data:
            if r["task"] == "recog/03":
                records.require(r["evidence"]["feature_source"] == "original cache_v1", "exclude CPU re-encoding")
            stage = "P1" if r["task"] in records.MAIN else "P2"
            rows.append(dict(stage=stage, run=name, **audit.flat_row(r)))
            full.append(r)
    tasks = records.MAIN + records.EXTRA
    audit.validate_matrix(tasks, full)
    by_task = {t: [r for r in full if r["task"] == t] for t in tasks}
    shared = {t: verify_shared(t, g) for t, g in by_task.items()}
    stats = {t: summarize(g) for t, g in by_task.items()}
    stages = {name: summarize([r for r in full if r["task"] in cohort])
              for name, cohort in (("P1", records.MAIN), ("P2", records.EXTRA))}
    records.require(len(replay) == sum(s["paired_blocks"] for s in stages.values()) == 2304,
                    "replay coverage")
    out.mkdir(exist_ok=False)
    audit.table(out / "acceptance.csv", rows)
    audit.table(out / "replay.csv", replay)
    audit.save(out / "acceptance.json", dict(stages=stages, tasks=stats, rows=rows,
                                             source_summaries=sources, shared=shared,
                                             note="passed refers to implementation checks only. "
                                                  "Archive deltas are measurements, not equivalence certificates."))
    audit.save(out / "checksums.json", {f.name: records.sha(f) for f in out.iterdir()})
    print(len(rows), "unique models", len(replay), "paired action blocks", stages)


if __name__ == "__main__":
    main()
