"""Small reproducible public bundle for the timeline and 64-token timing study.

Export is for the owner of the sealed local run. Verify uses only the distributed
files, numpy and these independent CPU scripts. No GPU or model is imported.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import gzip
import io
from pathlib import Path
import re
import shutil
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

from timeline_window_clock import fr3_grid, indices
from timeline_window_perf import STAGES, matrix, reporting
from timeline_window_protocol import (
    CONFIGS, KEYS, config, read, require, rows, save_json, sha, table, verify,
)
from timeline_window_score import rectangular, run_analysis

SOURCES = (("recog", "visibility", "main"), ("recog", "initial_visibility", "initial"),
           ("recog", "visibility_extra", "later"), ("fr3", "visibility", "main"))
COHORT = {"recog": {"train": 80, "val": 10, "dev": 20}, "fr3": {"train": 174, "val": 22}}
FREEZE = "d393d2b41aa61f6657d9a7289a0f2e11551d0972b9b4a9909cacb5bcd9e33cc9"
PROTOCOL = "d579076fa0ad0419738cd821d3c147e197ea6638b6ab51bd9f0c436301a79008"
SENSITIVE = re.compile(
    rb"(?:/home/|/data/wyx|/Workspace_mount|/mnt/|GPU-[0-9a-f]{8}-|172\.(?:18|31)\.\d{1,3}\.\d{1,3}|"
    rb"-----BEGIN .*PRIVATE|gh[pors]_[A-Za-z0-9]{20})", re.I)


def transfer(src, dst):
    dst.parent.mkdir(exist_ok=True, parents=True)
    with src.open("rb") as inf, dst.open("xb") as outf:
        shutil.copyfileobj(inf, outf)
    verify(dst, sha(src))


def condensed(source, destination, keys):
    with source.open(newline="") as inf, destination.open("xb") as buf:
        with gzip.GzipFile(fileobj=buf, mode="wb", filename="", mtime=0) as z:
            with io.TextIOWrapper(z, encoding="utf-8", newline="") as out:
                w = csv.DictWriter(out, fieldnames=keys, extrasaction="ignore", lineterminator="\n")
                w.writeheader()
                w.writerows(csv.DictReader(inf))


def intervals(source, task, part, fixes):
    """Keep both the original reviewers and the final call. Runs are [start, stop)."""
    states, lasts = {}, {}
    count = 0
    with source.open() as f:
        for row in csv.DictReader(f):
            frame = int(row["frame"])
            key = (row["split"], row["episode"], row.get("event_id", ""), row["view"], row["cue"])
            require(frame > lasts.get(key, -1), "duplicate or unordered visibility key")
            lasts[key] = frame
            at = row.get("source_s", row.get("source_timestamp", ""))
            labels = {}
            for field in ("visible", "raw_visible"):
                v = row[field]
                require(v in ("0", "1", "?", "-1"), "invalid visibility")
                labels["team_" + field] = "?" if v == "-1" else v
                hit = task, key[1], frame, key[3], key[4], field
                labels[field] = "?" if hit in fixes else labels["team_" + field]
            tags = dict(**labels, policy_only=row.get("policy_only", ""), reason=row["reason"], confidence=row.get("confidence", ""),
                        review_tags=row.get("review_tags", ""), primary_cue=row.get("primary_cue", ""))
            if key in states:
                old = states[key]
                if frame != old["stop"] or any(old[k] != v for k, v in tags.items()):
                    yield old
                    del states[key]
            if key not in states:
                states[key] = dict(task=task, part=part, split=key[0], episode=key[1], event_id=key[2],
                                   view=key[3], cue=key[4], start=frame, first_source_s=at)
            states[key].update(stop=frame+1, last_source_s=at, **tags)
            count += 1
    require(count, "empty review file")
    yield from states.values()


def export_annotations(run, dest):
    overview, actions = [], []
    for task, cohort in COHORT.items():
        catalog = rows(run/task/"inventory.csv")
        events = rows(run/task/"events.csv")
        require(Counter(r["split"] for r in catalog) == cohort, "wrong split")
        for r in catalog:
            if task == "fr3" and r["reason"] == "included":
                m = read(run/task/"sensors"/(r["episode"]+".json"))
                s = m["segment"]
                require(s["episode"] == r["episode"] and s["split"] == r["split"], "wrong segment")
                r.update(batch=s["batch"], local_index=s["local_index"], frames_in_source=s["n"],
                         numeric_sha256=m["data_sha256"], parquet_footer_sha256=m["parquet_footer_sha256"],
                         matching_jpegs=m["matching_jpegs"])
            overview.append(dict(task=task, **r))
        actions.extend(dict(task=task, **e) for e in events)
    table(dest/"inventory.csv", rectangular(overview))
    table(dest/"events.csv", rectangular(actions))
    fixes = {(r["domain"], r["episode"], int(r["frame"]), r["view"], r["cue"], r["level"])
             for r in rows(dest/"adjudication.csv") if r["resolution"] == "unknown"}
    lines = sorted((i for domain, file, part in SOURCES for i in
                    intervals(run/domain/(file+".csv"), domain, part, fixes)),
                   key=lambda i: tuple(i[k] for k in ("task","episode","event_id","part","view","cue","start")))
    table(dest/"visibility.csv", lines)
    condensed(run/"fr3/frames.csv", dest/"fr3/timestamps.csv.gz",
              ("split", "episode", "frame", "source_timestamp"))


def contact_order(events, windows, inventory):
    """Purely descriptive audit of the actual later probes, after selection and the main vote."""
    by_episode = defaultdict(list)
    for e in events:
        if e["task"] == "recog":
            by_episode[e["episode"]].append(e)
    inputs = {r["episode"]:r for r in inventory if r["task"]=="recog"}
    timeline = defaultdict(dict)
    for w in windows:
        if w["task"] == "recog" and w["config"] in CONFIGS:
            timeline[w["episode"]][w["config"]] = w
    require(set(timeline) == set(inputs) == set(by_episode),"episode mismatch")
    for ep, probes in by_episode.items():
        probes.sort(key=lambda e:int(e["event_order"]))
        e, = [p for p in probes if p["primary"]=="1"]
        spec = timeline[ep]
        require(set(spec) == set(CONFIGS) and {s["event_id"] for s in spec.values()} == {e["event_id"]},
                "unaligned probe")
        require([int(p["event_order"]) for p in probes]==list(range(1,len(probes)+1)), "probe gap")
        subsequent = [p["slot"] for p in probes[int(e["event_order"]):]]
        cues = set(spec["L16"]["recovered_cues"].split("|"))-{""}
        uses = [j+1 for j,s in enumerate(subsequent) if "position_"+s in cues]
        target = [j for j,p in enumerate(probes,1) if p["cap"]=="cap_horizontal"]
        flags = {}
        for c in CONFIGS:
            vote = spec[c]
            flags[c+"_sampled_recovered_frames"] = (len(vote["recovered_frames"].split())
                                                   if vote["common"]=="1" else "")
        yield dict(split=e["split"],episode=ep,scene=e["scene"],policy=e["policy"],
                   first_slot=probes[0]["slot"],first_cap=probes[0]["cap"],probe_count=len(probes),
                   sequence=" ".join(p["slot"] or "?" for p in probes),
                   first_target_probe=target[0] if target else "",
                   primary_event_id=e["event_id"], primary_slot=e["slot"],role=e["role"],
                   t=e["t"],has_rgb=inputs[ep]["has_rgb"],has_touch=inputs[ep]["has_touch"],
                   eligible=spec["L16"]["common"],verdict=spec["L16"]["verdict"],
                   l16_cues="|".join(sorted(cues)),**flags,
                   later_sustained_probe_at_l16_cue=(str(uses[0]) if uses else "unobserved") if cues else "",
                   any_alternative=spec["L16"]["any_alternative"],
                   last_control_proxy=probes[-1]["departure_type"])


def common_stats(a, b):
    """No changes to measurement units. Compare independently generated shared fields."""
    x = {i["config"]:i for i in rows(a)}
    y = {i["config"]:i for i in rows(b)}
    require(set(x) == set(y) == set(CONFIGS), "missing configuration")
    parts = set.intersection(set(x["R4"]), set(y["R4"]))
    require("worker_p95_ms" in parts and len(parts) >= 48, "summary columns")
    for key in CONFIGS:
        for item in parts:
            if x[key][item] != y[key][item]:
                require(np.isclose(float(x[key][item]), float(y[key][item]), rtol=1e-9, atol=1e-10),
                        f"inconsistent {key} {item}")
    return sorted(parts)


def curve_records(run, examples):
    """Export the 32 actual input rows behind each published tactile curve."""
    signals = {"recog":("tactile","source_s","left_mae","right_mae","gray_mae"),
               "fr3":("frames","source_timestamp","left_rms","right_rms","centered_lag8_rms")}
    selected = {(r["task"], r["episode"]) for r in examples}
    lookup = {}
    for task, (file, clock, left, right, units) in signals.items():
        with (run/task/(file+".csv")).open() as f:
            for row in csv.DictReader(f):
                ep = row["episode"]
                if (task,ep) not in selected:
                    continue
                key = (task,ep,int(row["frame"]))
                require(key not in lookup, "duplicate sensor frame")
                lookup[key] = (clock, row[clock], units, row[left], row[right])
    for e in examples:
        task, ep, t = e["task"],e["episode"], int(e["frame"])
        now = float(lookup[task,ep,t][1])
        require(len(e["status"])==32,"curve length")
        for u in range(t-31,t+1):
            clock, stamp, units, left, right = lookup[task,ep,u]
            require(left and right and float(stamp)<=now,"invalid tactile interval")
            yield dict(task=task,episode=ep,event_id=e["event_id"],t=t,frame=u,source_clock=clock,
                       source_s=stamp,relative_ms=round(1000*(float(stamp)-now),6),
                       cue=e["cue"],dual_view=e["status"][u-t+31],metric=units,left=left,right=right)


def verify_export_files(root):
    files = sorted(p for p in root.rglob("*") if p.is_file() and p.name != "SHA256SUMS")
    for p in files:
        require(not p.is_symlink() and p.stat().st_size and
                p.suffix in (".md", ".csv", ".json", ".gz", ".png"), "unreviewed artefact "+str(p))
        if p.suffix != ".png":
            data = gzip.decompress(p.read_bytes()) if p.suffix == ".gz" else p.read_bytes()
            require(not SENSITIVE.search(data), "private path in "+str(p))
    return "".join(f"{sha(p)}  {p.relative_to(root)}\n" for p in files)


def export(run, dest):
    work = run/"integration"
    art = work/"artifacts"
    require(read(run/"protocol.json")["run_id"] == run.name, "run name changed")
    verify(run/"protocol.json", PROTOCOL)
    verify(work/"selection.json", FREEZE)
    verify(work/"benchmark_keys.csv", KEYS)
    config(run)
    dest.mkdir(parents=True, exist_ok=False)
    receipts = {}
    for task in ("recog","fr3","perf"):
        receipt = read(run/task/"READY.json")
        require(receipt["protocol_sha256"] == PROTOCOL, "wrong protocol")
        hashes = receipt.get("artifacts",receipt.get("files",{}))
        require(hashes, "missing hashes")
        for name, digest in hashes.items():
            src = run/task/name
            if name.startswith(("scripts/","tests/")):
                src = Path(__file__).resolve().parents[1]/name
            elif not src.exists() and receipt.get("output"):
                src = Path(receipt["output"])/name
            verify(src, digest)
        receipts[task] = dict(git=receipt.get("commit", receipt.get("git")),
                              sha256=sha(run/task/"READY.json"), files=len(hashes))
    for name in ("clock","full","diagnosis","perf"):
        checked = work/"replicate"/name
        orig = {p.name:sha(p) for p in (art/name).iterdir()}
        require(orig == {p.name:sha(p) for p in checked.iterdir()}, "CPU repeat differs: "+name)
    for file in ("protocol.json","configs.json","recog/method.json","recog/schema.json","recog/requests.csv",
                 "recog/sensor_paths.csv","recog/image_runs.csv","fr3/annotation_protocol.json",
                 "fr3/continuous_summary.json","fr3/entry.csv","fr3/observability.csv","fr3/pixel_checks.csv",
                 "fr3/phase_exceptions.csv","fr3/transit_review.csv","fr3/clock_anomalies.csv"):
        transfer(run/file,dest/file)
    for file in ("selection.json","benchmark_keys.csv","adjudication.csv",
                 "independent/extra_requested.json", "independent/recog/answers.json",
                 "independent/fr3/answers.json","independent/fr3_extra/answers.json"):
        transfer(work/file,dest/file)
    for src in (run/"recog/checks").glob("*"):
        transfer(src,dest/"recog"/src.name)
    transfer(run/"perf/public/checks.json", dest/"timing_receipts.json")
    for name in ("full","clock","diagnosis","perf","figures04"):
        for src in (art/name).iterdir():
            if src.name in ("fr3_spans.csv","all_events_windows.csv"):
                continue
            folder = {"full":"", "perf":"", "figures04":"figures"}.get(name, name)
            transfer(src,dest/folder/src.name)
    table(dest/"figures/curves.csv", curve_records(run, rows(dest/"figures/examples.csv")))
    # Preserve original decimals and exact column order for the supplementary events.
    with (dest/"all_events_windows.csv.gz").open("xb") as raw:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as f:
            f.write((art/"full/all_events_windows.csv").read_bytes())
    export_annotations(run,dest)
    table(dest/"recog/contact_order.csv", contact_order(rows(dest/"events.csv"), rows(dest/"windows.csv"),
                                                        rows(dest/"inventory.csv")))
    verify(work/"adjudication.csv",sha(work/"replicate/adjudication.csv"))
    verify(art/"crosscheck.json",sha(work/"replicate/crosscheck.json"))
    verify(dest/"confirmation.json",sha(art/"confirmation/confirmation.json"))
    checks = dict(
        receipts=receipts, independent=read(art/"crosscheck.json"), cpu_replicated=True,
        unmodified_confirmation_sha256=sha(dest/"confirmation.json"),
        group_C_and_master_matching_metrics=common_stats(run/"perf/public/perf_summary.csv",dest/"perf_summary.csv"),
        row_counts={name:len(rows(dest/(name+".csv"))) for name in
                    ("inventory","events","visibility","windows","input_manifest","latency_raw","latency_stages",
                     "resource_ledger","processes","adjudication")},
        local_raw_sha256={
            str(p.relative_to(run)):sha(p)
            for p in (run/"recog/visibility.csv",run/"fr3/visibility.csv",run/"fr3/frames.csv",
                      art/"full/all_events_windows.csv",art/"clock/fr3_spans.csv",work/"logs/gpu_outputs.sha256")},
        master_script_sha256={p.name:sha(p) for p in sorted(Path(__file__).parent.glob("timeline_window_*.py"))},
    )
    save_json(dest/"checks.json",checks)
    verify_export_files(dest)
    print(checks["row_counts"])


def expand_visibility(source, dest):
    count = 0
    for task in COHORT:
        def records():
            seen = set()
            for r in rows(source/"visibility.csv"):
                if task != r["task"] or r["part"] != "main":
                    continue
                low, high = int(r["start"]), int(r["stop"])
                require(0 <= low < high, "invalid interval")
                for t in range(low, high):
                    k = (r["event_id"], r["episode"], r["view"], r["cue"], t)
                    require(k not in seen, "overlap within one cue")
                    seen.add(k)
                    yield dict(episode=r["episode"],event_id=r["event_id"],view=r["view"],cue=r["cue"],
                               frame=t,visible=r["team_visible"],raw_visible=r["team_raw_visible"])
        table(dest/task/"visibility.csv",records())
        with (dest/task/"visibility.csv").open() as f:
            count += sum(1 for _ in f)-1
    require(count == 199728+62368, "partial annotations")


def check_clocks(source, scratch):
    clocks = defaultdict(dict)
    with gzip.open(source/"fr3/timestamps.csv.gz","rt") as f, (scratch/"fr3/frames.csv").open("x") as out:
        header = f.readline()
        out.write(header)
        for line in f:
            out.write(line)
            _, ep, frame, time = line.strip().split(",")
            require(int(frame) not in clocks[ep], "duplicate timestamp key")
            clocks[ep][int(frame)] = float(time)
    require(len(clocks) == 189 and sum(map(len,clocks.values())) == 128362,"missing clock data")
    cfg = config(source)
    spans = defaultdict(list)
    for rec in rows(scratch/"fr3/inventory.csv"):
        if rec["reason"] != "included":
            continue
        lo, hi = int(rec["start"]),int(rec["stop"])
        grid = fr3_grid(lo,hi)
        clock = clocks[rec["episode"]]
        require(set(clock) == set(range(lo,hi)) and len(grid)==int(rec["windows"]), "illegal segment bounds")
        for name, spec in cfg.items():
            if not spec["fr3"]:
                continue
            data = [1e3*(clock[t]-clock[indices(t,spec,lo,hi)[0]]) for t in grid]
            for split in ("pooled", rec["split"]):
                spans[split,name].extend(data)
    for r in rows(source/"clock/fr3_index.csv"):
        dist = spans[r["split"], r["config"]]
        require(len(dist)==int(r["windows"]), "incomplete grid")
        for q in (10,50,90):
            require(abs(np.percentile(dist,q)-float(r[f"p{q}_ms"])) < 1e-7, "wrong span")


def check_timings(source, out):
    """Reconstruct the 16-batch schedule, including repeats, from the public raw files."""
    schedule = {(c,r):p for c,r,p in matrix()}
    env = read(source/"perf_env.json")
    gold = {}
    for r in rows(source/"input_manifest.csv"):
        key = (r["split"],r["config"],int(r["index"]))
        require(key not in gold, "duplicate input")
        gold[key] = r
    index = {k for k in gold if k[0] == "train"}
    require(index == {("train",c,i) for c in CONFIGS for i in range(20)}, "input matrix")
    for i in range(20):
        require(len({tuple(gold["train",c,i][k] for k in
                           ("episode","t","noise_sha256","condition_sha256","touch_sha256"))
                     for c in CONFIGS}) == 1, "unpaired observations")
    panels = []
    for name, columns, n in (("raw", ("worker",), 40), ("stages", STAGES, 20)):
        panel = {}
        for r in rows(source/f"latency_{name}.csv"):
            c, order, j = r["config"], int(r["round"]), int(r["sequence"])
            key = (c, order, j)
            ref = gold["train",c,j%20]
            require(r["run_id"] == env["run_id"] and r["attempt"] == "1" and
                    schedule[c,order] == int(r["position"]) and 0<=j<n and key not in panel and
                    int(r["repeat"])==j//20+1 and int(r["index"])==j%20 and
                    all(r[x]==ref[x] for x in ("episode","t","noise_sha256")), "invalid request")
            values = {s:float(r[s+"_ms"]) for s in columns}
            require(all(np.isfinite(x) and x>=0 for x in values.values()),"non-finite latency")
            panel[key] = values
        panels.append(panel)
    ledgers = rows(source/"resource_ledger.csv")
    require(len(ledgers)==32 and {(r["config"],int(r["round"]),r["phase"]) for r in ledgers} ==
            {(c,n,p) for (c,n) in schedule for p in ("worker","stages")}, "missing memory record")
    for r in ledgers:
        require(r["foreign_processes"]=="0" and r["attempt"]=="1" and int(r["samples"])>0,
                "invalid process attestation")
        for k in list(r):
            if k.endswith(("_allocated","_reserved")):
                r[k] = int(r[k])
    reporting(*panels,ledgers,gold,env["device"],out)
    for name in ("perf_summary.csv","round_summary.csv","paired_worker.csv","paired_summary.csv"):
        verify(out/name,sha(source/name))


def check_coverage(source, scratch):
    run = scratch / read(source/"protocol.json")["run_id"]
    run.mkdir()
    for file in ("protocol.json","configs.json","recog/method.json","recog/requests.csv"):
        transfer(source/file,run/file)
    for task in COHORT:
        (run/task).mkdir(exist_ok=True)
        for file in ("inventory.csv","events.csv"):
            table(run/task/file,(r for r in rows(source/file) if r["task"]==task))
    table(run/"fr3/phase_order.csv", (dict(event_id=r["event_id"],task_relevance=r["task_relevance"])
                                      for r in rows(run/"fr3/events.csv")))
    table(scratch/"order.csv", contact_order(rows(source/"events.csv"), rows(source/"windows.csv"),
                                             rows(source/"inventory.csv")))
    verify(scratch/"order.csv",sha(source/"recog/contact_order.csv"))
    check_clocks(source,run)
    expand_visibility(source,run)
    opts = SimpleNamespace(mode="report",run=run,domains=tuple(COHORT),out=scratch/"scores",
                           freeze=source/"selection.json",adjudication=source/"adjudication.csv")
    run_analysis(opts)
    for name in ("coverage_summary.csv","windows.csv","all_summaries.csv","all_stride_common.csv","confirmation.json"):
        verify(opts.out/name,sha(source/name))
    require(gzip.decompress((source/"all_events_windows.csv.gz").read_bytes()) ==
            (opts.out/"all_events_windows.csv").read_bytes(), "secondary events differ")
    verify(opts.out/"all_events_windows.csv",read(source/"checks.json")["local_raw_sha256"][
        "integration/artifacts/full/all_events_windows.csv"])


def check_public(source, seal):
    if not seal:
        require((source/"SHA256SUMS").read_text()==verify_export_files(source), "release hash mismatch")
    verify(source/"protocol.json", PROTOCOL)
    verify(source/"selection.json", FREEZE)
    verify(source/"benchmark_keys.csv", KEYS)
    config(source)
    with TemporaryDirectory(prefix="timeline64_") as tmp:
        check_timings(source,Path(tmp))
        check_coverage(source,Path(tmp))
    if seal:
        with (source/"SHA256SUMS").open("x") as f:
            f.write(verify_export_files(source))
    print("OK: frozen candidate and comparison, frame windows, all event tables, clocks, "
          "640 worker and 320 stage samples, rounds and paired timings")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("export","verify","seal"))
    p.add_argument("--run",type=Path)
    p.add_argument("--bundle",type=Path,required=True)
    a = p.parse_args()
    if a.mode=="export":
        require(a.run is not None, "missing run")
        export(a.run.resolve(),a.bundle)
    else:
        check_public(a.bundle,a.mode=="seal")
