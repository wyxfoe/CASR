"""Read portable numeric evidence and write descriptive tables without inference."""
from __future__ import annotations

import itertools
from pathlib import Path
from statistics import fmean

import numpy as np

if __package__:
    from . import protocol as p
else:
    import protocol as p


def identity(tr):
    return dict(archive_key=tr["archive_key"], scene=int(tr["scene"]),
                train_seed=int(tr["train_seed"]), source_mode=tr["source_mode"])


def value_for(obs, mode, estimate, bank):
    return obs.get(mode, {}).get(estimate + "_" + bank)


def compare(tr, t, obs, roi, estimate):
    values = dict(identity(tr), request_t=t, status=obs["status"],
                  paired=int(obs["status"] == "paired"))
    places, reason = p.roi_metrics(roi, t)
    values.update(roi_status=reason, roi_eligible=int(places is not None))
    hist = {}
    for mode in p.MODES:
        info = obs["blocks"].get(mode)
        values[mode + "_job"] = info["job_id"] if info else None
        values[mode + "_positions"] = info["n_positions"] if info else None
        hist[mode] = value_for(obs, mode, estimate, "hist")
        values.update({mode + "_" + key: val for key, val in p.metrics(hist[mode], places).items()})
    for key in p.METRICS:
        values["NF_minus_V_" + key] = (p.subtract(values["NF_" + key], values["V_" + key])
                                       if values["paired"] else None)
        values["source_" + key] = values[tr["source_mode"] + "_" + key]
    values["tv64"], values["tv_early"] = (p.distance(hist["V"], hist["NF"])
                                         if values["paired"] else (None, None))
    return values


def changes(before, after):
    """Delta in each mode, then difference of deltas. Never use another source trajectory."""
    p.require(before["request_t"] == 48 and after["request_t"] in (52, 56)
              and all(before[k] == after[k] for k in ("archive_key", "scene", "train_seed", "source_mode")),
              "Mismatched temporal pair")
    row = {k: before[k] for k in ("archive_key", "scene", "train_seed", "source_mode")}
    paired = bool(before["paired"] and after["paired"])
    row.update(end_t=after["request_t"], paired=int(paired), before_status=before["status"],
               after_status=after["status"])
    for key in p.METRICS:
        for mode in (*p.MODES, "source"):
            name = mode + "_" + key
            row[name] = p.subtract(after[name], before[name])
        row["NF_minus_V_" + key] = p.subtract(row["NF_" + key], row["V_" + key]) if paired else None
    for key in p.PAIR_ONLY:
        row[key] = p.subtract(after[key], before[key]) if paired else None
    return row


def groups(rows, fields):
    key = lambda r: tuple(r[k] for k in fields)
    for values, group in itertools.groupby(sorted(rows, key=key), key=key):
        yield dict(zip(fields, values, strict=True)), list(group)


def summarize(rows, name, *, paired):
    """Nested means. For analytic contrasts, enforce a paired denominator even for V and NF."""
    valid = [r for r in rows if r[name] is not None and (r["paired"] or not paired)]
    seeds = []
    for keys, sub in groups(valid, ("scene", "train_seed")):
        seeds.append(dict(keys, value=fmean(r[name] for r in sub)))
    scenes = []
    for keys, sub in groups(seeds, ("scene",)):
        scenes.append(dict(keys, value=fmean(r["value"] for r in sub)))
    return dict(n_tracks=len(valid), n_groups=len(seeds), n_scenes=len(scenes),
                tracks_planned=len(rows), groups_planned=len({(r["scene"], r["train_seed"]) for r in rows}),
                scenes_planned=len({r["scene"] for r in rows}),
                positive=sum(r[name] > 0 for r in valid), zero=sum(r[name] == 0 for r in valid),
                negative=sum(r[name] < 0 for r in valid),
                value=fmean(r["value"] for r in scenes) if scenes else None,
                trajectory_mean=fmean(r[name] for r in valid) if valid else None)


def grouped_table(samples, deltas, estimate):
    for phase, rows, time in (("request", samples, "request_t"), ("change", deltas, "end_t")):
        for interval, block in groups(rows, (time,)):
            for scope, fields in (("scene_seed", ("scene", "train_seed")), ("scene", ("scene",)),
                                  ("source", ("source_mode",)), ("scene_equal", ())):
                for group, sub in groups(block, fields):
                    detail = dict(estimate=estimate, phase=phase, end_t=interval[time], scope=scope,
                                  scene="", train_seed="", source_mode="")
                    detail.update(group)
                    for metric in p.METRICS:
                        for mode in (*p.MODES, "NF_minus_V", "source"):
                            name = mode + "_" + metric
                            yield dict(detail, metric=name, population="source_only" if mode == "source" else "paired",
                                       **summarize(sub, name, paired=mode != "source"))
                    for metric in p.PAIR_ONLY:
                        yield dict(detail, metric=metric, population="paired",
                                   **summarize(sub, metric, paired=True))


def load(folder):
    folder = Path(folder)
    meta_path = folder / "index.json"
    p.require((folder / "READY").read_text().strip() == p.sha(meta_path), "Drawing index changed")
    meta = p.read(meta_path)
    p.require(meta["version"] == 1, "Incompatible dataset version")
    for rel, expected in meta["files"].items():
        file = folder / rel
        p.require(not Path(rel).is_absolute() and ".." not in Path(rel).parts and not file.is_symlink()
                  and file.resolve().is_relative_to(folder.resolve()) and p.sha(file) == expected,
                  "Changed compact source " + rel)
    observations = {}
    for tr in meta["tracks"]:
        k = tr["archive_key"]
        for t in p.TIMES:
            obs = dict(meta["requests"][k][str(t)])
            blocks = obs["blocks"]
            p.require(p.pair_status(blocks.get("V"), blocks.get("NF")) == obs["status"],
                      "Pair status changed " + k)
            p.require(obs["file"] in meta["files"], "Unsigned compact array")
            with np.load(folder / obs["file"], allow_pickle=False) as z:
                obs["gates"], obs["state"] = z["gates"], z["state"]
                obs["current_rgb"] = z.get("current_rgb")
                for mode in blocks:
                    prefix = mode + "_"
                    obs[mode] = {name[len(prefix):]: z[name] for name in z.files if name.startswith(prefix)}
                    p.require(np.array_equal(obs[mode]["tau"], p.native_tau()), "Derived τ differs from logged τ")
            observations[k, t] = obs
    return meta, observations


def source_gates(tr, t, obs, mode):
    """Read the recorded gates even if a projection is missing."""
    if tr["source_mode"] == mode:
        g = obs["gates"]
        q, h = (g[:, :, 1] if mode == "NF" else None), g[:, :, 2]
        origin = "source_receipt"
    elif mode in obs:
        q, h = obs[mode].get("g_q"), obs[mode]["g_h"]
        origin = "cross_forward"
    else:
        return
    logged = obs.get(mode, {}).get("tau")
    grid = p.native_tau()
    for i, tau in enumerate(grid):
        yield dict(identity(tr), request_t=t, mode=mode, gate_source=origin,
                   action_positions="0-3", call=i, step=i // 2, phase=("start", "midpoint")[i % 2],
                   tau_logged=float(logged[i]) if logged is not None else None,
                   tau_from_integrator=float(tau), clock="logged" if logged is not None else "derived",
                   g_h=float(h[i, :4].mean(dtype=np.float64)),
                   g_q=float(q[i, :4].mean(dtype=np.float64)) if q is not None else None,
                   g_h_all16=float(h[i].mean(dtype=np.float64)),
                   g_q_all16=float(q[i].mean(dtype=np.float64)) if q is not None else None)


def motion(tr, t, obs, anchor):
    row = dict(identity(tr), request_t=t, control_seconds=t / 20, first_touch_seconds=int(tr["first_touch_tick"]) / 100,
               early_frames="|".join(map(str, p.history(t)[:8])), late_frames="|".join(map(str, p.history(t)[8:])))
    diff = obs["state"].astype(np.float64) - anchor["state"].astype(np.float64)
    row.update(arm_l2_rad=float(np.linalg.norm(diff[:7])), finger_left_change=float(diff[7]),
               finger_right_change=float(diff[8]))
    for i, view in enumerate(p.CAMERAS):
        a, b = obs["current_rgb"], anchor["current_rgb"]
        row[view + "_image_mae_255"] = (float(np.abs(a[i].astype(np.float64) - b[i]).mean())
                                       if a is not None and b is not None else None)
    return row


def source_grid(roi, tr):
    for view in p.CAMERAS:
        for kind in ("target", "distractor"):
            obj = roi.get(view, {}).get("t027", {}).get(kind, {})
            point = obj.get("center_xy")
            rc = p.cell(point) if obj.get("visible") is True and point is not None else (None, None)
            yield dict(identity(tr), view=view, frame=27, object=kind, visible=obj.get("visible"),
                       x=point[0] if point else None, y=point[1] if point else None,
                       row=rc[0], col=rc[1], rc_index=4 * rc[0] + rc[1] if rc[0] is not None else None,
                       stable=obj.get("stable"))


def cell_rows(meta, observations, estimate, out):
    """Numeric matrices in probability units and an equivalent indexed long table."""
    for tr in meta["tracks"]:
        k = tr["archive_key"]
        for t in p.TIMES:
            obs = observations[k, t]
            for mode, banks in p.estimate_maps(obs, estimate).items():
                for view in p.CAMERAS:
                    for slot in p.SLOTS:
                        bank, ix = p.map_key(view, slot)
                        grid = banks[bank][ix]
                        rel = f"matrices/{estimate}/{k}/t{t:03}_{mode}_{view}_{slot}.csv"
                        (out / rel).parent.mkdir(parents=True, exist_ok=True)
                        np.savetxt(out / rel, grid, fmt="%.17g", delimiter=",")
                        block = obs["blocks"].get(mode)
                        job_id = (block["job_id"] if block else
                                  "|".join(obs["blocks"][m]["job_id"] for m in ("NF", "V")))
                        for (row, col), v in np.ndenumerate(grid):
                            yield dict(identity(tr), request_t=t, estimate=estimate, mode=mode,
                                       job_id=job_id, paired=int(obs["status"] == "paired"), bank=bank,
                                       camera=view, slot=slot, row=row, col=col,
                                       token=int(np.ravel_multi_index((*ix, row, col), banks[bank].shape)),
                                       value=float(v), matrix=rel)


def source_only(tracks, samples, changes):
    result = []
    for tr in tracks:
        k = tr["archive_key"]
        series = {r["request_t"]: r for r in samples if r["archive_key"] == k}
        move = {r["end_t"]: r for r in changes if r["archive_key"] == k}
        result.append(dict(identity(tr), E48=series[48]["source_E"], E52=series[52]["source_E"],
                           E56=series[56]["source_E"], E52_minus_E48=move[52]["source_E"],
                           E56_minus_E48=move[56]["source_E"], paired52=move[52]["paired"],
                           paired56=move[56]["paired"]))
    return result


def analysis(meta, observations, out):
    """Export all eligible estimates. The same frozen reductions feed the panels."""
    out.mkdir(parents=True, exist_ok=False)
    tracks = meta["tracks"]
    gates, moves, roi_cells, grouped, cells = [], [], [], [], []
    for tr in tracks:
        k = tr["archive_key"]
        roi_cells.extend(source_grid(meta["roi"][k], tr))
        for t in p.TIMES:
            obs = observations[k, t]
            move = motion(tr, t, obs, observations[k, 48])
            move.update(meta["roi"][k].get("motion", {}).get(f"t{t:03}", {}))
            moves.append(move)
            for mode in p.MODES:
                gates.extend(source_gates(tr, t, obs, mode))
    p.write_csv(out / "gates.csv", gates)
    p.write_csv(out / "motion.csv", moves)
    p.write_csv(out / "roi.csv", roi_cells)
    report = {}
    for estimate in p.ESTIMATES:
        data = out if estimate == "main" else out / estimate
        samples, deltas = [], []
        for tr in tracks:
            k = tr["archive_key"]
            points = [compare(tr, t, observations[k, t], meta["roi"][k], estimate) for t in p.TIMES]
            samples.extend(points)
            deltas.extend(changes(points[0], later) for later in points[1:])
        p.write_csv(data / "requests.csv", samples)
        p.write_csv(data / "changes.csv", deltas)
        p.write_csv(data / "source_only.csv", source_only(tracks, samples, deltas))
        grouped.extend(grouped_table(samples, deltas, estimate))
        cells.extend(cell_rows(meta, observations, estimate, out))
        report[estimate] = dict(samples=samples, changes=deltas)
    p.write_csv(out / "summary.csv", grouped)
    p.write_csv(out / "cells.csv", cells,
                ["archive_key", "scene", "train_seed", "source_mode", "request_t", "estimate", "mode",
                 "job_id", "paired", "bank", "camera", "slot", "row", "col", "token", "value", "matrix"])
    return report["main"], gates
