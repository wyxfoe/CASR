"""Tabulate the unique thirty planned keys, with explicit missingness and paired effects."""
from __future__ import annotations

import csv
import io
import json
from statistics import median

import numpy as np
from scipy.spatial.transform import Rotation

from recog07_freeze_report_archive import (
    EPISODES, METRICS, MODELS, MODES, OFFSETS, PROJECT, PROTOCOL, SCENES, Key, filehash, require,
)
from recog07_freeze_report_events import EVENT_METRICS, UNKNOWN, count_events

NA = "N/A"
IDENT = ("window", "mode", "train_seed", "scene_seed")
EPISODE_RATES = ("selection_target", "first_probe_target", "correct_lift", "placement", "continuous")
TRACKING = ("arm_mae_mrad", "finger_mae_mm", "opening_mae_mm")


def percent(num, den):
    return 100*num/den if den else NA


def ratio(out, name, num, den, unknown):
    require(0 <= num <= den and unknown >= 0, f"invalid denominator {name}")
    out.update({name+"_num": num, name+"_den": den, name+"_unknown": unknown,
                name+"_pct": percent(num, den)})


def episode_rows(records):
    require(set(records) <= set(EPISODES), "outside the fixed thirty")
    rows = {}
    for key in EPISODES:
        if key not in records:
            rows[key] = dict(**key.fields(), status="no_accepted_receipt", consumed=None,
                             official_valid=False, success=None, steps=None, events_known=False,
                             gaps="no_accepted_receipt")
            continue
        record = records[key]
        r = dict(record["episode"], gaps="|".join(record["gaps"]))
        require(all(r[k] == v for k, v in key.fields().items()), "score identity")
        require(type(r["official_valid"]) is bool and
                (type(r["success"]) is bool if r["official_valid"] else r["success"] is None),
                "missing official label must be null")
        if r["events_known"]:
            counts = count_events(record["events"])
            require(all(r[k] == v for k, v in counts.items())
                    and len(record["events"]) == r["probes"], "event totals disagree")
        rows[key] = r
    return rows


def summary_for(model, episodes):
    rows = [episodes[Key(model.window, model.mode, s)] for s in SCENES]
    valid = [r for r in rows if r["official_valid"]]
    wins = sum(int(r["success"]) for r in valid)
    out = dict(window=model.window, mode=model.mode, train_seed=0, planned=5,
               accepted=sum(r["status"] != "no_accepted_receipt" for r in rows),
               consumed_confirmed=sum(r["consumed"] is True for r in rows),
               consumption_unknown=sum(r["consumed"] is None for r in rows),
               success_count=wins, official_valid=len(valid),
               success_pct_full5=percent(wins, 5) if len(valid) == 5 else NA)
    ratio(out, "official", wins, len(valid), 5-len(valid))
    for name in EPISODE_RATES:
        values = [r.get(name, UNKNOWN) for r in rows]
        require(all(v in (0, 1, UNKNOWN, None) for v in values), f"bad {name}")
        ratio(out, name, values.count(1), values.count(1)+values.count(0), values.count(UNKNOWN))
        out[name+"_inapplicable"] = values.count(None)
    out["no_selection"] = sum(r.get("selection") == "none" for r in rows)
    out["no_probe"] = sum(r.get("first_probe") == "none" for r in rows)
    known = [r for r in rows if r["events_known"]]
    out["unobserved_event_episodes"] = len(rows)-len(known)
    out["probes"] = sum(r["probes"] for r in known)
    for name in EVENT_METRICS:
        ratio(out, name, *(sum(r[name+"_"+part] for r in known)
                           for part in ("num", "den", "unknown")))
    for name in TRACKING:
        values = [r[name] for r in rows if r.get(name) is not None]
        require(np.isfinite(values).all(), f"nonfinite {name}")
        out[name+"_median"] = median(values) if values else NA
        out[name+"_n"] = len(values)
        out[name+"_unknown"] = len(rows)-len(values)
    return out


def comparisons():
    for mode in MODES:
        yield f"L16-R4/{mode}", (Key("L16", mode), Key("R4", mode)), (1, -1)
    for w in OFFSETS:
        yield f"query-parallel/{w}", (Key(w, "query"), Key(w, "parallel")), (1, -1)
    yield "delta_CASR", (Key("L16", "query"), Key("R4", "query"),
                         Key("L16", "parallel"), Key("R4", "parallel")), (1, -1, -1, 1)


def reset_differences(left, right):
    out = {}
    for label in ("reset", "initial"):
        a, b = left.get(label), right.get(label)
        if not a or not b:
            continue
        dq = abs(np.asarray(a["joints"], float)-np.asarray(b["joints"], float))
        aa, bb = (np.asarray(item["objects"], float) for item in (a, b))
        pos = np.linalg.norm(aa[:, :3]-bb[:, :3], axis=1)
        ra, rb = (Rotation.from_quat(np.roll(x[:, 3:7], -1, axis=1)) for x in (aa, bb))
        out.update({label+"_max_joint_mrad": float(dq[:7].max()*1000),
                    label+"_max_finger_mm": float(dq[7:].max()*1000),
                    label+"_max_object_mm": float(pos.max()*1000),
                    label+"_max_object_mrad": float((ra.inv()*rb).magnitude().max()*1000)})
    return out


def paired(episodes, records):
    pairs, deltas = [], []
    for name, models, weights in comparisons():
        common, diffs = [], []
        counts = dict(win=0, loss=0, both_succeed=0, both_fail=0)
        for scene in SCENES:
            keys = [Key(k.window, k.mode, scene) for k in models]
            labels = [episodes[k]["success"] for k in keys]
            available = None not in labels
            d = sum(w*int(y) for w, y in zip(weights, labels)) if available else None
            if available:
                common.append(scene)
                diffs.append(d)
            if len(keys) == 2:
                kind = "missing"
                if available:
                    kind = ("win" if d > 0 else "loss" if d < 0 else
                            "both_succeed" if labels[0] else "both_fail")
                    counts[kind] += 1
                pairs.append(dict(contrast=name, scene_seed=scene, lhs=models[0].identifier,
                                  rhs=models[1].identifier, lhs_success=labels[0],
                                  rhs_success=labels[1], outcome=kind,
                                  **reset_differences(*(records.get(k, {}) for k in keys))))
        den = len(common)
        value = percent(sum(diffs), den)
        deltas.append(dict(contrast=name, planned=5, common_n=den, missing=5-den,
                           common_scenes="|".join(map(str, common)), common_delta_pp=value,
                           complete_delta_pp=value if den == 5 else NA,
                           **{k: v if len(models) == 2 else NA for k, v in counts.items()}))
    return pairs, deltas


def compact(x):
    if isinstance(x, bool):
        return int(x)
    if isinstance(x, (list, dict)):
        return json.dumps(x, separators=(",", ":"), ensure_ascii=False, sort_keys=True, allow_nan=False)
    return x


def csv_bytes(rows, prefix=()):
    fields = list(dict.fromkeys([*prefix, *(k for r in rows for k in r)]))
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    writer.writerows({k: compact(v) for k, v in r.items()} for r in rows)
    return stream.getvalue().encode()


def table_data(records):
    episodes = episode_rows(records)
    summary = [summary_for(m, episodes) for m in MODELS]
    pairs, deltas = paired(episodes, records)
    event_rows, objects, archives, requests = [], [], [], []
    noise = {}
    for key in EPISODES:
        if key not in records:
            continue
        record = records[key]
        for field, target in (("events", event_rows), ("objects", objects),
                              ("files", archives), ("requests", requests)):
            for item in record.get(field, []):
                if field == "requests":
                    k = key.scene, item["t"]
                    require(noise.setdefault(k, item["noise_sha256"]) == item["noise_sha256"],
                            "noise differs for a shared scene and request")
                target.append({**key.fields(), **item})
    return {
        "per_episode.csv": csv_bytes(episodes.values(), (*IDENT, "status", "consumed", "official_valid",
                                                        "success", "steps", "reason", "gaps")),
        "summary.csv": csv_bytes(summary),
        "paired_by_scene.csv": csv_bytes(pairs),
        "deltas.csv": csv_bytes(deltas),
        "stage_events.csv": csv_bytes(event_rows, (*IDENT, "event", "cap", "first_touch_tick",
                                                   "confirm_tick", "last_tick", *EVENT_METRICS)),
        "object_lifts.csv": csv_bytes(objects, (*IDENT, "cap", "lift_i", "bottom_lift_i")),
        "archive_index.csv": csv_bytes(archives, (*IDENT, "path", "bytes", "sha256")),
        "requests.csv": csv_bytes(requests, (*IDENT, "t", "rgb_indices", "touch_indices")),
    }


def publish(run, dest, index, accepted_sha):
    from recog07_freeze_report import atomic, encoded, output_path, saved_score

    output_path(run, dest)
    records = {key: saved_score(run, key, index) for key in EPISODES if key in index}
    tables = table_data(records)
    dest.mkdir(parents=True, exist_ok=False)
    for name, data in tables.items():
        atomic(dest / name, data)
    result = dict(project=PROJECT, accepted_sha256=accepted_sha, protocol_sha256=PROTOCOL,
                  metrics_sha256=METRICS, accepted=len(records), planned=30,
                  valid=sum(d["episode"]["official_valid"] for d in records.values()),
                  files={name: filehash(dest / name) for name in tables})
    atomic(dest / "checks.json", encoded(result))
    return result
