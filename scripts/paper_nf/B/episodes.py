"""Join official outcomes, physical resets and frozen Recog event definitions."""

from collections import Counter
from itertools import combinations, product

from adaptive_reselection import event_record, identity

from .common import ADAPTIVE, KEY, MODES, NA, SCENES, SEEDS, bit, by, check, digest, index, read

LIFTS_SHA = "c6ddeaa83ead8828d1ee11b0594d5d674739eca79e746fee80918bd9b3c19280"
EVENTS = ("rejection", "reexploration", "repeated", "new_motion_after_read")
RECOG = (
    "first_touch_tick first_read_request_t first_fusion_read_t tactile_path first_probe first_probe_target "
    "selection selection_target selection_source selection_t selection_request_t selection_timing "
    "selection_after_read no_clear_selection early_target target_given_read probes ambiguous_probes "
    "first_rejection_confirm_i first_next_motion_t first_next_motion_request_t target_lift_i correct_lift "
    "geometry_i released_i stable_i placement correct_lift_without_success continuous arm_mae_mrad target_slot"
).split()
UNI = "choice goal first_pad first_pad_state first_correct strict_all strict_second all_mae_mrad".split()
SOURCE_FIELDS = (
    "queue task mode seed scene steps reason checkpoint_sha256 config_hash revision "
    "receipt_sha256 score_sha256 trajectory_sha256"
).split()


def modes(queue):
    return MODES[:4] if queue == "U1" else MODES


def physical_pairs(packet):
    fields = ("queue", "scene", "seed", "a", "b")
    resets = index(read(packet / "data/reset_differences.csv"), *fields)
    inputs = index(read(packet / "initial/pairs.csv"), *fields)
    expected = {(q, str(s), k, a, b) for q, scenes in SCENES.items()
                for s, k in product(scenes, SEEDS) for a, b in combinations(sorted(modes(q)), 2)}
    check(resets.keys() == inputs.keys() == expected, "incomplete pair matrix")
    for key, r in resets.items():
        record = inputs[key]
        differences = [float(v) for k, v in r.items() if k.endswith(("_mrad", "_mm", "_quat")) and v]
        check(differences and (not any(differences)) == bit(r["matches_reset"]) == bit(record["physical"]),
              f"physical reset {key}")
        check(bit(record["noise"]) and int(r["matched_plans"]) > 0, f"noise prefix {key}")
    return inputs


def failure_stage(row):
    if bit(row["success"]):
        return "success"
    for key, label in (("target_lift_i", "no_correct_lift"), ("geometry_i", "no_geometry"),
                       ("released_i", "no_release")):
        if not row[key]:
            return label
    return "not_stable"


def add_recog(e, events, objects):
    key = identity(e)
    n = len(events)
    check(n == int(e["probes"]) and [int(r["event"]) for r in events] == list(range(1, n + 1)),
          f"contact sequence {key}")
    tick = events[0]["first_touch_tick"] if n else ""
    read_at = min((int(r["read_request_t"]) for r in events if r["read_request_t"]), default="")
    check(tick == e["first_touch_tick"] and str(read_at) == e["first_read_request_t"]
          and e["first_fusion_read_t"] == ("" if e["mode"] == "V" else str(read_at)), f"read clock {key}")
    success, lift = bit(e["success"]), bit(e["correct_lift"])
    check(lift == bool(e["target_lift_i"]) == bit(e["placement_den"]) and
          e["placement"] == (str(success) if lift else "") and
          bit(e["correct_lift_without_success"]) == (lift and not success) and
          success == bool(e["stable_i"]), f"placement {key}")
    out = {field: e[field] for field in RECOG}
    out["stage"] = failure_stage(e)
    out["touch_status"] = "confirmed" if tick else "no_confirmed_contact"
    out["read_status"] = ("confirmed" if read_at != "" else
                          "no_confirmed_image" if tick else "no_confirmed_contact")
    for field in EVENTS:
        values = Counter(r[field] for r in events)
        counts = (values["1"], values["1"] + values["0"], values["-1"], values[""])
        check(sum(counts[1:]) == n, f"unrecognized {field} {key}")
        for suffix, count in zip(("num", "den", "unknown", "ineligible"), counts):
            name = f"{field}_{suffix}"
            check(count == int(e[name]), f"{name} {key}")
            out[name] = count
    # The original clock rule works for every mode. It also rechecks the global choice.
    after = event_record(e, events, objects)
    if after:
        for field in ("rejected", "global_issued_after", "later_choice", "later_command",
                      "later_request", "request_is_earlier", "different_object", "correct"):
            v = after[field]
            out["after_" + field] = int(v) if isinstance(v, bool) else v
    return out, after


def episodes(packet, lifts_path):
    check(digest(lifts_path) == LIFTS_SHA, "invalid object clock packet")
    data = packet / "data"
    ledger = index((r for r in read(data / "ledger.csv") if r["kind"] == "rollout"), *KEY)
    planned = index(read(data / "rollout_plan.csv"), "queue", "scene_id", "train_seed", "mode")
    source = index(read(data / "episodes.csv"), *KEY)
    models = index(read(data / "models.csv"), "task", "mode", "seed")
    splits = index(read(data / "data_splits.csv"), "task")
    expected = {(q, str(s), k, m) for q, scenes in SCENES.items()
                for s, k, m in product(scenes, SEEDS, modes(q))}
    check(len(models) == 90 and expected == source.keys() == ledger.keys() == planned.keys(),
          "incomplete or unexpected final matrix")
    contacts = by(read(data / "contacts.csv.gz"), *KEY)
    clocks = index(read(lifts_path), *KEY)
    check(contacts.keys() <= clocks.keys() == {k for k in expected if k[0] != "U1"}, "clock keys")
    for key, r in clocks.items():
        clocks[key] = {k: "" if v == NA else v for k, v in r.items()}
    for r in read(packet / "after/object_lifts.csv"):
        check(clocks[identity(r)] == r, "legacy lift clock mismatch")
    rows, after = [], []
    for key, e in sorted(source.items()):
        q, scene, seed, mode = key
        plan, entry, model = planned[key], ledger[key], models[e["task"], mode, seed]
        check(plan["run_id"] == ADAPTIVE and plan["train_hash"] == model["config_hash"]
              and plan["config_hash"] == entry["config_hash"] == e["config_hash"]
              and model["checkpoint_sha256"] == e["checkpoint_sha256"] and model["updates"] == "8000"
              and model["split_sha256"] == splits[e["task"],]["split_sha256"]
              and (q == "U1" or model["split_sha256"] == e["split_sha256"]), f"model {key}")
        check(entry["status"] == "valid" and entry["official_success"] == e["success"] and
              all(e[k] == entry["control_" + k] for k in ("success", "reason", "steps")), f"ledger {key}")
        success = bit(e["success"])
        r = {field: e[field] for field in SOURCE_FIELDS}
        check(success or e["reason"] in ("policy time limit", "step_limit"), "unknown terminal failure")
        r.update(protocol_id=ADAPTIVE, model_version="adaptive_v1", noise_id=0,
                 scene_seed=scene, success=success,
                 status="valid_success" if success else "valid_timeout", book=entry["book"],
                 train_split_sha256=model["split_sha256"], rollout_split_sha256=e["split_sha256"])
        if q == "U1":
            check(e["choice"] in ("rough", "plain") and bit(e["first_correct"]) == (e["first_pad"] == e["goal"]),
                  f"pad identity {key}")
            r.update({field: e[field] for field in UNI})
            for flag in ("first_correct", "strict_all", "strict_second"):
                r[flag] = bit(e[flag])
            r.update(stage=e["stage"], continuous=bit(e["strict_all"]))
        else:
            check(e["duplicate_of"] == "[]", f"duplicated physical scene {key}")
            extra, later = add_recog(e, contacts.get(key, []), clocks[key])
            r.update(extra)
            if later:
                after.append(later)
        rows.append(r)
    for q, n in (("T1", 47), ("T2", 153), ("U1", 43)):
        check(sum(e["success"] for e in rows if e["queue"] == q) == n, f"{q} official outcomes")
    check(Counter(e["target_slot"] for e in rows if e["queue"] == "T2" and e["mode"] == "NF"
                  and e["seed"] == "0") == {"0": 8, "1": 7}, "T2 slot coverage")
    baseline = read(packet / "after/after_rejection.csv")
    overlap = [{k: "" if v is None else str(v) for k, v in e.items()}
               for e in after if e["mode"] in ("NF", "V", "Full")]
    check(index(overlap, *KEY) == index(baseline, *KEY), "historical reselection differs")
    return rows, models, splits
