"""Rebuild the four FR3 validation rows from archived trajectory-level sufficient statistics."""

import argparse
import math
from pathlib import Path

from .common import (ADAPT, MODES, NA, NF, PAPER, ROOT, SEEDS, VT, expect, index, read,
                     require, sha, write)

# dit02 effective trajectories (train, validation) and windows (train, validation).
GRID = {"cap": (170, 22, 32255, 4057), "draw": (167, 22, 22489, 2890),
        "dispense": (167, 22, 13201, 1735), "gauze": (164, 21, 11137, 1321)}
SPLIT = "241421c169735644062bcf8ddf767bd89dff67470815212d7cd90a4770fd5bad"
PENDING = "user_completed_pending_import"
LABEL = "absolute_command_t+1_to_t+16"
DRAWS = {"act": 1, "diffusion": 4, "V": 4}
KEYS = {(task, method, seed) for task in GRID for method in DRAWS for seed in SEEDS}
SENSORS = ("front", "wrist", "left", "right")  # LeRobot slot wrist is physically cam_high.
SOURCE = {"act": VT + "/fr3_trajectory.csv", "diffusion": VT + "/fr3_trajectory.csv",
          "V": ADAPT + "/data/fr3_demo.csv"}


def match(value, reference, name):
    require(math.isfinite(float(value)) and float(value) >= 0
            and math.isclose(float(value), float(reference), rel_tol=1e-11, abs_tol=1e-13),
            f"{name} differs: {value} vs {reference}")


def validation_grid(root):
    split = index(read(root / ADAPT / "data/data_splits.csv"), lambda r: r["task"])
    parts = index(read(root / VT / "fr3_inputs.csv"), lambda r: (r["task"], r["split"], r["episode"]))
    grid = {}
    for (task, part, episode), row in parts.items():
        require(task in GRID and part in ("train", "val"), "unapproved FR3 partition")
        n, first, last = (int(row[k]) for k in ("windows", "first", "last"))
        require(n > 0 and first >= 31 and (first-31) % 8 == 0 and last == first + 8*(n-1), "dit02 clock")
        grid.setdefault((task, part), {})[episode] = n
    train, val = ({e for t in GRID for e in grid[t, s]} for s in ("train", "val"))
    require(not train & val and len(val) == 22, "split overlap or validation coverage")
    for task, (nt, nv, wt, wv) in GRID.items():
        expect(split[task], split_sha256=SPLIT, label_origin="A[t+1]", condition_dim="8",
               train_demos=str(nt), val_demos=str(nv), train_windows=str(wt), val_windows=str(wv))
        for name, count, windows in (("train", nt, wt), ("val", nv, wv)):
            valid = grid[task, name]
            require((len(valid), sum(valid.values())) == (count, windows), f"{task} {name} grid")
    return {t: grid[t, "val"] for t in GRID}


def vt_only(root, name):
    rows = read(root / VT / name)
    selected = [r for r in rows if r["cohort"] == "vt"]
    for r in selected:
        require(r["method"] in ("ACT-Tactile", "DP-Tactile"), "VT cohort identity")
        expect(r, device_panel="H200", slots="Native")
    return selected


def vt_key(row):
    return row["task"], MODES[row["method"]], int(row["seed"])


def training(root):
    vt = index(vt_only(root, "fr3_training.csv"), vt_key)
    vision = index((r for r in read(root / ADAPT / "data/models.csv")
                    if r["task"] in GRID and r["mode"] == "V"), lambda r: (r["task"], "V", int(r["seed"])))
    require(vt.keys() | vision.keys() == KEYS, "missing registered FR3 weights")
    preflight = index((r for r in read(root / VT / "preflight.csv") if r["task"] in GRID),
                      lambda r: (r["task"], r["policy"], int(r["seed"]), int(r["slot"])))
    require(len(preflight) == len(vt) * 4, "preflight coverage")
    out = {}
    for key in sorted(KEYS):
        task, method, seed = key
        v = vision[task, "V", seed]
        if method == "V":
            expect(v, updates="8000", batch="128", split_sha256=SPLIT, params="23203465",
                   storage_prefix=f"train/{task}/V_s{seed}", connected_numel=v["params"])
            for p in ("cm", "cs", "ym", "ys"):
                sha(v["stats_" + p])
            model = dict(sha256=sha(v["checkpoint_sha256"]), completed=sha(v["receipt_sha256"]),
                         config=sha(v["config_hash"]), predictions=sha(v["prediction_sha256"]),
                         version="adaptive_v1", git=v["git"], order=sha(v["order_digest"]), stored=v)
        else:
            r = vt[key]
            expect(r, policy=method, steps="8000", batch="128", device="NVIDIA H200",
                   train=str(GRID[task][2]), val=str(GRID[task][3]), order_sha256=v["order_digest"],
                   params="73892176" if method == "act" else "274084720",
                   path=f"{VT}/fr3/models/{task}/{method}_s{seed}")
            for slot, name in enumerate(SENSORS):
                check = preflight[(*key, slot)]
                expect(check, key="observation.images." + name, sha256=sha(r["preflight_sha256"]))
                require(float(check["reload_max"]) == 0 and float(check["inverse_max"]) < 1e-6
                        and all(math.isfinite(float(check[f])) and float(check[f]) > 0
                                for f in ("input_var", "feature_var", "feature_grad_l2", "param_grad_l2")),
                        f"invalid archived preflight {key} {slot}")
                if name in ("left", "right"):
                    for f in ("feature_grad_l2", "feature_var"):
                        match(check[f], r[name + "_" + f], name + " " + f)
            model = dict(sha256=sha(r["weights_sha256"]), completed=sha(r["completed_sha256"]),
                         config=sha(r["config_sha256"]), predictions=sha(r["predictions_sha256"]),
                         version="native_vt", git=r["git"], order=sha(r["order_sha256"]), stored=r)
        out[key] = model
    require(len({m["sha256"] for m in out.values()}) == len(KEYS), "duplicate weight")
    return out


def pool(rows):
    """Micro-average over individual coordinates, with repetitions in both SSE and n."""
    totals = {}
    for kind, unit, scale in (("joint", "_rad2", 1000), ("gripper", "", 1)):
        field = kind + "_sse" + unit
        count = kind + "_n"
        require(rows and all(math.isfinite(r[field]) and r[field] >= 0 and r[count] > 0 for r in rows),
                f"invalid {kind} moments")
        totals[field] = math.fsum(r[field] for r in rows)
        totals[count] = sum(r[count] for r in rows)
        totals[kind + ("_rmse_mrad" if scale == 1000 else "_rmse")] = scale * math.sqrt(
            totals[field] / totals[count])
    return totals


def moments(row, n, draws, *, vt):
    expect(row, windows=str(n), draws=str(draws))
    grip = "grip" if vt else "gripper"
    g = n * 16 * draws
    require(int(row["joint_n"]) == 7*g and int(row[grip + "_n"]) == g, "invalid FR3 element denominator")
    result = pool([dict(joint_sse_rad2=float(row["joint_sse_rad2"]), joint_n=7*g,
                        gripper_sse=float(row[grip + "_sse"]), gripper_n=g)])
    match(row["joint_mrad" if vt else "joint_rmse_mrad"], result["joint_rmse_mrad"], "joint RMSE")
    match(row[grip + "_rmse"], result["gripper_rmse"], "gripper RMSE")
    return result


def verify_metrics(actual, ref):
    for k in ("joint_sse_rad2", "gripper_sse", "joint_rmse_mrad", "gripper_rmse"):
        match(actual[k], ref[k], k)
    for k in ("joint_n", "gripper_n"):
        require(int(ref[k]) == actual[k], k)


def aggregate(root=ROOT):
    grid, registry = validation_grid(root), training(root)
    vt = index(vt_only(root, "fr3_trajectory.csv"), lambda r: (*vt_key(r), r["episode"]))
    vision = index((r for r in read(root / ADAPT / "data/fr3_demo.csv") if r["mode"] == "V"),
                   lambda r: (r["task"], "V", int(r["seed"]), f'ep{int(r["episode"]):03d}'))
    trajectories = {**vt, **vision}
    expected = {(*key, e) for key in KEYS for e in grid[key[0]]}
    require(trajectories.keys() == expected, "FR3 validation trajectory keys differ from dit02")
    vt_seeds = index(vt_only(root, "fr3_seed.csv"), vt_key)
    require(vt_seeds.keys() == {k for k in KEYS if k[1] != "V"}, "VT seed keys")
    report = root / NF / "tables"
    pending, = read(report / "nf_user_status.csv")
    expect(pending, mode="NF", status=PENDING, imported_rows="0")
    refs = index((r for r in read(report / "fr3_results.csv")
                  if (r["cohort"], r["mode"]) in {("F1", "V"), ("F1", "NF"),
                                                   ("vt", "ACT-Tactile"), ("vt", "DP-Tactile")}),
                 lambda r: (r["subtask"], MODES[r["mode"]], r["seed"]))
    require(len(refs) == 52, "FR3 reference coverage")
    seeds, pooled = {}, {}
    for task, (nt, nv, _, windows) in GRID.items():
        expect(refs[task, "NF", NA], status="not_evaluated_in_F1", joint_rmse_mrad=NA, gripper_rmse=NA)
        for method, draws in DRAWS.items():
            ids = []
            for seed in SEEDS:
                key = task, method, seed
                ids.append(registry[key]["sha256"])
                group = [moments(trajectories[(*key, e)], n, draws, vt=method != "V")
                         for e, n in grid[task].items()]
                stats = pool(group)
                if method != "V":
                    verify_metrics(stats, moments(vt_seeds[key], windows, draws, vt=True))
                seeds[key] = dict(method=PAPER[method], subtask=task.title(), train_seed=seed,
                                  trajectories=nv, windows=windows, draws=draws, **stats,
                                  weight_sha256=ids[-1], source=SOURCE[method])
            pooled[task, method] = pool([seeds[task, method, s] for s in SEEDS])
            for group in ("0", "1", "2", "all"):
                ref = refs[task, method, group]
                count = 3 if group == "all" else 1
                expect(ref, split="val", task="FR3", label=LABEL, horizon="16", train_demos=str(nt),
                       episodes=str(nv), windows=str(windows), draws=str(draws), aggregation="micro_sse",
                       hardware="H200", joint_unit="mrad", gripper_unit="fraction", status="verified",
                       seeds=str(count), seed_windows=str(count*windows), source=SOURCE[method],
                       model_version=registry[task, method, 0]["version"],
                       weight_id="|".join(ids) if group == "all" else ids[int(group)])
                verify_metrics(pooled[task, method] if group == "all" else seeds[task, method, int(group)], ref)
    return registry, seeds, pooled


def offline_rows(pooled):
    for method, label in PAPER.items():
        pending = method == "NF"
        row = dict(method=label, split="val", hardware=NA if pending else "H200",
                   train_seeds=NA if pending else "0|1|2", draws=DRAWS.get(method, NA),
                   source=SOURCE.get(method, "user"), status=PENDING if pending else "verified",
                   label=NA if pending else LABEL, aggregation=NA if pending else "micro_sse")
        for task in GRID:
            for metric in ("joint_rmse_mrad", "gripper_rmse"):
                row[f"{task}_{metric}"] = NA if pending else pooled[task, method][metric]
        yield row


def tex(rows):
    lines = [r"\begin{table*}[t]", r"\centering\small", r"\setlength{\tabcolsep}{3pt}",
             r"\caption{FR3 offline validation against 16-step absolute expert commands. "
             r"Joint RMSE in mrad (J) and gripper opening RMSE as a fraction (G).}",
             r"\begin{tabular}{@{}ll*{8}{r}@{}}", r"\toprule",
             "Method & Source & " + " & ".join(r"\multicolumn{2}{c}{" + t.title() + "}" for t in GRID) + r" \\",
             r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}\cmidrule(lr){9-10}",
             r" & & J & G & J & G & J & G & J & G \\", r"\midrule"]
    for row in rows:
        label = row["method"]
        source = {"Vision": "Adaptive F1", "CASR": "Pending"}.get(label, "VT archive")
        cells = [label, source]
        for task in GRID:
            for name, digits in (("joint_rmse_mrad", 3), ("gripper_rmse", 4)):
                value = row[f"{task}_{name}"]
                cells.append(NA if value == NA else f"{value:.{digits}f}")
        lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\par\smallskip",
              r"\begin{minipage}{0.98\linewidth}\footnotesize",
              r"Archived H200 runs used training seeds 0, 1 and 2. Each window contributed one ACT-VT "
              r"prediction or four fixed DP-VT or Vision draws. Squared errors and element counts were pooled "
              r"before taking the square root. The four stages contain 4,057, 2,890, 1,735 and 1,321 "
              r"windows from 22, 22, 22 and 21 validation demonstrations, respectively. "
              r"User-completed CASR results await import. No robot success rates are reported.",
              r"\end{minipage}", r"\end{table*}"]
    return "\n".join(lines) + "\n"


def export(out, seeds, pooled):
    rows = list(offline_rows(pooled))
    write(out / "fr3_offline.csv", rows)
    write(out / "fr3_per_seed.csv", seeds.values())
    with (out / "fr3_offline.tex").open("x", encoding="utf-8") as dest:
        dest.write(tex(rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    _, seeds, pooled = aggregate(args.results)
    args.out.mkdir(parents=True)
    export(args.out, seeds, pooled)
    print(f"Verified {len(seeds)} FR3 seed records and {len(pooled)} pooled results. CASR {PENDING}.")


if __name__ == "__main__":
    main()
