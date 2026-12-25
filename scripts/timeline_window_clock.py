"""Independent timing baselines, with no use of video annotations or policy outcomes."""
from __future__ import annotations

import argparse
from collections import defaultdict
from decimal import Decimal
from pathlib import Path

import numpy as np
from timeline_window_protocol import (FR, MODES, TM, config, development, read,
                                      require, save_json, sha, table, verify)


def ticks(seconds):
    if seconds in ("", None):
        return None
    v = Decimal(str(seconds))*100
    require(v == v.to_integral_value(), "off 100 Hz grid")
    return int(v)


def first_run(mask, length):
    m = np.asarray(mask, dtype=bool)
    if len(m) < length:
        return None
    full = np.lib.stride_tricks.sliding_window_view(m, length).all(1)
    return int(full.argmax()) if full.any() else None


def request_frame(tick):
    require(tick >= 0 and isinstance(tick, int), "invalid clock")
    return (tick+19)//20*4


def indices(t, spec, start=0, stop=None, repeat=False):
    require(start <= t and (stop is None or t < stop), "invalid request")
    raw = list(range(t, t-spec["T"]*spec["d"], -spec["d"]))[::-1]
    require(spec["d"] > 0 and len(raw) == spec["T"] and raw[-1] == t and
            [j-t for j in raw] == spec["offsets"], "ordering or future frame")
    require(raw[0] >= start or (repeat and start == 0), "cross-segment history")
    return tuple(max(start, j) for j in raw)


def positions(frames, low, high):
    half = len(frames)//2
    return "".join(c for c, group in zip("EL", (frames[:half], frames[half:]))
                   if any(low <= f < high for f in group)) or "-"


def phase(spec, stride):
    # At a 4k or 31+8k decision, reachable frame classes modulo the decision stride.
    origin = 0 if stride == 4 else 31
    return sorted(set((origin+j) % stride for j in spec["offsets"]))


def spaced(values):
    return " ".join(map(str, values))


def timing_metrics(t, spec, anchor, contact):
    frames = indices(t, spec, repeat=True)
    samples = [5*i for i in frames]
    actual = sorted(set(samples))
    require(t*5 >= contact, "request before contact")
    before = [a for a in actual if a < contact]
    near = [a for a in actual if anchor <= a < contact]
    after = [a for a in actual if a >= contact]
    return dict(t=t, frames=spaced(frames), first_half=spaced(frames[:len(frames)//2]),
                second_half=spaced(frames[len(frames)//2:]), unique=len(actual), pad=5*t+5*spec["offsets"][0]<0,
                actual_ms=10*(actual[-1]-actual[0]), pre=bool(before),
                spans=actual[0] <= anchor <= actual[-1], exact=anchor in actual,
                near=bool(near), post2=len(after) >= 2, n_pre=len(before), n_near=len(near),
                n_post=len(after), anchor_group=positions(samples, anchor, anchor+1),
                near_group=positions(samples, anchor, contact), post_group=positions(samples, contact, 5*t+1))


def raw_trace(x, r):
    from ovtm_audit_signals import tcp
    mode = r["policy"]
    folder = (x/r["source"]).parent/("scene_"+r["scene"])
    trace = read(folder/"trace.json")
    names = trace["object_names"]
    require([v.rsplit("/", 1)[-1] for v in trace["filters"]] == names and len(names) == 3,
            "object identities")
    with np.load(folder/"trajectory.npz", allow_pickle=False) as z:
        n = len(z["raw_targets"])
        require(len(z["predicted_chunks"]) == (n+3)//4, "incorrect planner clock")
        np.testing.assert_allclose(z["time"], np.arange(n+1)/20, atol=1e-6, rtol=0)
        np.testing.assert_array_equal(np.diff(z["sim_step"]), np.ones(n))
        pos = z["objects"][:-1,:,:3].astype(float)
        fk = tcp(z)
        distance = np.linalg.norm(pos - fk["raw"][:,None]/1000, axis=-1)
        gel = z["gel_force_w"][1:]
        require(gel.shape == (n,5,2,3,3) and np.isfinite(gel).all(), "bad force record")
        contacts = np.any(gel.reshape(-1,2,3,3) != 0, axis=-1)
        times = [first_run(contacts[:,:,i].any(1), 5) for i in range(3)]
        approaches = [first_run(distance[:,i]<=.06, 3) for i in range(3)]
        def earliest(items, scale, add):
            present = [(scale*(v+add),names[i]) for i,v in enumerate(items) if v is not None]
            require(present, "missing event")
            start = min(k for k,_ in present)
            name = [s for k,s in present if k == start]
            return start, name[0] if len(name) == 1 else "simultaneous"
        anchor, candidate = earliest(approaches, 5, 0)
        start, cap = earliest(times, 1, 1)
        both = first_run(contacts[:,:,names.index(cap)].all(1), 5)
        dual = both + 1 if both is not None else None
    require((anchor, candidate, start, cap, dual) == (ticks(r["raw_approach_s"]), r["raw_approach_cap"],
            ticks(r["first_touch_s"]), r["first_touched"], ticks(r["bilateral_gel_s"])),
            f"raw clock disagreement {mode} {r['scene']} {anchor, candidate, start, cap, dual}")
    q = request_frame(start)
    return dict(mode=mode, scene=int(r["scene"]), controls=n, approach_cap=candidate, touch_cap=cap,
                approach_tick=anchor, approach_confirm_tick=anchor+10,
                first_tick=start, confirm_tick=start+4, bilateral_tick=dual,
                bilateral_confirm_tick=dual+4 if dual is not None else None,
                first_request_t=q, confirmed_request_t=request_frame(start+4),
                approach_to_touch_ms=10*(start-anchor), approach_to_request_ms=10*(q*5-anchor),
                actual_phase="100Hz after control, first tick 1", have_rgb=int((folder/"rgb.zip").is_file()),
                fk_check_um=fk["fk_um"], trace_sha256=sha(folder/"trajectory.npz"))


def development_tables(x, cfg, out):
    events = [raw_trace(x, r) for r in development(x)]
    table(out/"dev_clock.csv", events)
    sample, metrics = [], []
    for name, spec in cfg.items():
        if not spec["recog"]:
            continue
        for field in ("first_tick", "confirm_tick", "bilateral_tick", "bilateral_confirm_tick"):
            rows = []
            for obs in events:
                time = obs[field]
                if time is None:
                    continue
                req = request_frame(time)
                require(req < obs["controls"], "request outside trajectory")
                a = timing_metrics(req, spec, obs["approach_tick"], time)
                base = timing_metrics(req, spec, obs["approach_tick"], obs["first_tick"])
                rows.append(dict(config=name, clock=field, scene=obs["scene"], mode=obs["mode"], tick=time,
                                 **a, near_vs_onset=base["near"], post2_vs_onset=base["post2"]))
            sample.extend(rows)
            for cohort in ("all","unpadded"):
                chosen = [r for r in rows if cohort=="all" or not r["pad"]]
                counts = {k:sum(r[k] for r in chosen) for k in
                          ("pre","spans","exact","near","post2","post2_vs_onset","near_vs_onset")}
                metrics.append(dict(config=name, clock=field, cohort=cohort, n=len(chosen),
                                    missing=20-len(rows), padded=sum(r["pad"] for r in rows),
                                    scenes=len(set(r["scene"] for r in chosen)), **counts))
    table(out/"dev_index.csv", sample)
    table(out/"dev_timing.csv", metrics)
    by_metric = {k:np.percentile([r[k] for r in events],[0,50,100]).tolist()
                 for k in ("approach_to_touch_ms","approach_to_request_ms")}
    return dict(**by_metric, scenes=len(set(r["scene"] for r in events)), raw_dev=len(events),
                with_video=sum(r["have_rgb"] for r in events),
                confirmed_request_delayed=sum(r["first_request_t"] != r["confirmed_request_t"] for r in events))


def sampling_matrix(cfg):
    for task, stride, hz in [("recog",4,20),("fr3",8,30)]:
        for key, c in cfg.items():
            if not c[task]:
                continue
            relative = set(c["offsets"])
            yield dict(task=task, config=key, frames=c["T"], step=c["d"], nominal_ms=-min(relative)*1000/hz,
                       offsets=spaced(c["offsets"]), request_stride=stride,
                       adjacent_shared=len(relative & {v+stride for v in relative}),
                       phases=spaced(phase(c,stride)), step_phase_mod=stride,
                       time_group_frames=c["T"]//2, encoded_slots=c["T"]//2,
                       gpu_measured=int(c["gpu"] and task == "recog"))



def fr3_grid(lo, stop):
    # Enumerate from a common episode origin, without resetting the sampling phase.
    return [t for t in range(31, stop, 8) if t-31 >= lo and t+16 < stop]


def fr3_times(x, episode, start, stop):
    """Only frame and timestamp columns from row groups intersecting the allowed segment."""
    import pyarrow.parquet as pq
    number = int(episode[2:])
    subset, index = ("lt", number) if number < 20 else ("long",number-20)
    path = x.parent/(subset+"_lerobot_v21")/"data/chunk-000"/f"episode_{index:06d}.parquet"
    file = pq.ParquetFile(path)
    require(0 <= start < stop <= file.metadata.num_rows, "source extent")
    begin = 0
    selected, offset = [], None
    for j in range(file.num_row_groups):
        end = begin+file.metadata.row_group(j).num_rows
        if begin < stop and end > start:
            selected.append(j)
            if offset is None:
                offset = begin
        begin = end
    fields = ["frame_index","source_timestamp","timestamp"]
    data = file.read_row_groups(selected, columns=fields, use_threads=False).slice(start-offset, stop-start)
    frame, source, nominal = [data[k].to_numpy() for k in fields]
    np.testing.assert_array_equal(frame, np.arange(start,stop))
    np.testing.assert_allclose(nominal, frame/30, atol=1e-4, rtol=0)
    require(np.all(np.isfinite(source)) and len(source)==stop-start, "incomplete acquisition timestamps")
    return source


def pt(values):
    a = np.array(values)
    require(len(a)>0 and np.isfinite(a).all(), "clock coverage")
    return dict(zip(("min_ms","p10_ms","p50_ms","p90_ms","max_ms"),
                    np.percentile(a,[0,10,50,90,100]).tolist()))


def fr3_tables(x, cfg, protocol, out):
    index = read(x/FR/"index.json")
    windows, events, summaries, episodes = [], [], [], []
    durations = defaultdict(list)
    for row in protocol["allowed_fr3"]:
        if row["reason"] != "included":
            require(int(row["windows"]) == 0, "invalid excluded record")
            continue
        split, ep = row["split"], row["episode"]
        b, e = int(row["start"]), int(row["stop"])
        info = index["records"][ep]
        labels = info["events"]
        require((b,e)==(labels["withdrawal"],labels["stand_release"]+12), "incorrect segment")
        ts = fr3_times(x, ep, b, e)
        deltas = np.diff(ts)*1000
        grid = fr3_grid(b,e)
        require(len(grid) == int(row["windows"]) > 0 and 31<=grid[0]-b<=38, "decision grid")
        record = dict(split=split, episode=ep, start=b, stop=e, frames=len(ts), first_t=grid[0],
                      first_delay=grid[0]-b, first_L4_delay=grid[0]-30-b, n=len(grid), last_t=grid[-1],
                      lo_time=ts[0], last_time=ts[-1], nonpositive=int(sum(deltas<=0)),
                      gt100ms=int(sum(deltas>100)), dt_min_ms=float(deltas.min()), dt_max_ms=float(deltas.max()))
        episodes.append(record)
        for name,c in cfg.items():
            if not c["fr3"]:
                continue
            a = np.array([indices(t,c,b,e) for t in grid])
            require(np.all(a[:,0] >= b) and np.all(a[:,-1]+16 < e), "illegal FR3 interval")
            stamps = ts[a-b]
            spans = 1000*(stamps[:,-1]-stamps[:,0])
            durations[split,name].extend(spans)
            durations["pooled",name].extend(spans)
            for k, t in enumerate(grid):
                windows.append(dict(split=split, episode=ep, t=t, config=name,
                                    first=int(a[k,0]), indices=spaced(a[k]), first_s=stamps[k,0],
                                    current_s=stamps[k,-1], span_ms=spans[k],
                                    prior_to_withdrawal=int(a[k,0] < b),
                                    crosses_100ms=int(np.any(deltas[a[k,0]-b:t-b]>100))))
            for label in ("withdrawal","over_gauze","stand_release"):
                f = labels[label]
                where = (a==f)
                tl = np.asarray(grid)
                targets = (tl < f) & (tl+16 >= f)
                in_span = (a[:,0]<=f) & (f<=tl)
                tactile = (tl-31<=f) & (f<=tl)
                events.append(dict(split=split,episode=ep,config=name,anchor=label,frame=f,
                                   in_segment=int(b<=f<e), span_windows=int(in_span.sum()),
                                   sampled_windows=int(where.sum()), early=int(where[:,:c["group"]].sum()),
                                   late=int(where[:,c["group"]:].sum()), tactile_windows=int(tactile.sum()),
                                   action_windows=int(targets.sum()), sampled_t=spaced(tl[where.any(1)]),
                                   action_t=spaced(tl[targets])))
    for (sp,name), ms in durations.items():
        cohort = [r for r in events if r["config"] == name and (sp=="pooled" or r["split"]==sp)]
        stats = dict(split=sp,config=name,windows=len(ms),nominal_ms=-cfg[name]["offsets"][0]*1000/30,**pt(ms))
        for label in ("withdrawal","over_gauze","stand_release"):
            s = [r for r in cohort if r["anchor"]==label]
            stats[label+"_n"] = len(s)
            for key in ("span","sampled","tactile","action"):
                field = key+"_windows"
                stats[label+"_"+key+"_episodes"] = sum(r[field]>0 for r in s)
                stats[label+"_"+key+"_windows"] = sum(r[field] for r in s)
        summaries.append(stats)
    for sp,n,w in [("train",167,13201),("val",22,1735)]:
        require(sum(r["split"]==sp for r in episodes)==n and len(durations[sp,"L4"])==w, "FR3 totals")
    require(len(windows) == 14936*6 and len(episodes)==189, "FR3 panel")
    for name, data in [("fr3_spans",windows), ("fr3_anchors",events), ("fr3_clocks",episodes),
                       ("fr3_index",summaries)]:
        table(out/(name+".csv"), data)
    return dict(segments=len(episodes), sample_sets=len(windows),
                windows=sum(r["n"] for r in episodes), nonpositive=sum(r["nonpositive"] for r in episodes),
                over100ms=sum(r["gt100ms"] for r in episodes), transitions=sum(r["frames"]-1 for r in episodes),
                all_prior=sum(r["prior_to_withdrawal"] for r in windows),
                first_decision_range=[min(r["first_delay"] for r in episodes),max(r["first_delay"] for r in episodes)],
                first_L4_range=[min(r["first_L4_delay"] for r in episodes),max(r["first_L4_delay"] for r in episodes)])


def build(x, run, out):
    from timeline_window_protocol import contract
    out.mkdir(parents=True, exist_ok=False)
    cfg, reg = config(run), read(run/"protocol.json")
    require(reg == contract(x,run), "protocol changed")
    table(out/"sampling.csv", sampling_matrix(cfg))
    first = development_tables(x,cfg,out)
    second = fr3_tables(x,cfg,reg,out)
    info = dict(recog=first,fr3=second,files={p.name:sha(p) for p in sorted(out.glob("*.csv"))})
    save_json(out/"clock_checks.json",info)
    print(first,second)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("evidence","run","out"):
        parser.add_argument("--"+field, required=True, type=Path)
    args = parser.parse_args()
    build(args.evidence.resolve(),args.run.resolve(),args.out.resolve())
