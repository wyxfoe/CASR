"""Fixed scope and merging of synthetic labels only. No raw scenes or model calls."""
import json
from collections import Counter
from pathlib import Path

import pytest

from scripts.paper_nf.C import events, supplement as supp
from scripts.paper_nf.C.frozen import Final, clock, rows, seal, write
from scripts.paper_nf.C.report import windows

SOURCE = Path(__file__).resolve().parents[3] / "docs/results/adaptive_20261229_013742"


@pytest.fixture(scope="module")
def final():
    return Final(SOURCE)


def test_exact_plan(final):
    plan = supp.plans(final)
    assert len(plan) == 96 and all(p.identity[2] != "NF" for p in plan.values())
    assert plan["T_065"].times == (216, 308, 392)
    assert plan["T_232"].times == (424, 516)
    phases = Counter()
    for p in plan.values():
        k = p.identity
        e = final.episodes[k]
        original = {int(r["t"]) for r in final.annotations[k]}
        assert not original.intersection(p.times)
        turns = {int(c["next_motion_request_t"]) for c in final.contacts[k] if c["next_motion_request_t"]}
        phases[p.source] += len(turns.intersection(p.times))
        if p.source == supp.NO_CHOICE:
            assert e["selection"] == "none" and p.times == tuple(range(0, 552, 4))
        else:
            assert set(p.times) == turns - original
            assert all(t > int(e["selection_request_t"]) for t in p.times)
    assert phases == {"non_nf_no_choice": 169, "post_choice_turn": 21}


def synthetic(final, key, item, original):
    """One synthetic absence. Every distinct past frame, if present, has a positive vote."""
    e = final.episodes[item.identity]
    phase = "after" if item.source == supp.AFTER_TURN else "no_choice"
    absent = item.times[0] if phase == "after" else 48
    frames, records = {}, []
    read = e["first_fusion_read_t"]
    for q in clock(e["mode"], int(e["steps"])):
        t = q["t"]
        if t not in item.times:
            continue
        past = sorted({i for i in q["history_source_indices"] if i < t})
        seen = past if t == absent else []
        frames[t] = int(t != absent)
        frames.update({i: 1 for i in seen})
        records.append(dict(key=key, scene=e["scene"], seed=e["seed"], mode=e["mode"], queue=e["queue"],
                            t=t, phase=phase, selection_request=False, source=item.source, current=frames[t],
                            hidden_both=t == absent, past=past, visible_past=seen, unknown_past=[],
                            at_or_after_read=t >= int(read) if read else None,
                            history_supplies_position=True if seen else None, displacement_mm=[0.5] * len(seen)))
    views = [dict(key=key, frame=i, agent=v, agent_native=v, agent_policy=v, agent_reason="test",
                  wrist=0, wrist_native=0, wrist_policy=0, wrist_reason="test", either=v)
             for i, v in sorted(frames.items())]
    audit = {n: e[n] for n in ("mode", "queue", "scene", "seed", "receipt_sha256", "trajectory_sha256",
                              "target_slot", "requests")}
    audit.update(key=key, source=item.source, registration_valid=1, frames_annotated=len(views), measured=len(records),
                 archive_sha256=final.archive[item.identity]["archive_sha256"], requests_sha256=original["requests_sha256"])
    return [audit], views, records


def parts(final, audits, root):
    for key, item in supp.plans(final).items():
        folder = root / key
        folder.mkdir(parents=True)
        for name, data in zip(supp.FILES, synthetic(final, key, item, audits[key])):
            write(folder / name, data)
        seal(folder)


@pytest.fixture(scope="module")
def merged(final, tmp_path_factory):
    tmp_path = tmp_path_factory.mktemp("supplement")
    inputs, partial, combined = [tmp_path / name for name in ("inputs", "parts", "merged")]
    inputs.mkdir()
    audits = {final.archive[k]["key"]: dict(key=final.archive[k]["key"], requests=e["requests"],
              requests_sha256="0" * 64, score_sha256=e["score_sha256"]) for k, e in final.episodes.items()}
    write(inputs / "request_audit.csv", audits.values())
    for name in supp.INPUTS - {"request_audit.csv"}:
        write(inputs / name, [{"fixture": 1}])
    seal(inputs)
    parts(final, audits, partial)
    supp.merge(SOURCE, inputs, partial, combined)
    return inputs, partial, combined, audits


def test_merge_requires_complete_new_output(merged, tmp_path):
    inputs, partial, combined, _ = merged
    with pytest.raises(ValueError, match="96 supplement"):
        supp.merge(SOURCE, inputs, tmp_path, tmp_path / "incomplete")
    with pytest.raises(ValueError, match="already exists"):
        supp.merge(SOURCE, inputs, partial, combined)
    assert len(list(rows(combined / "audit.csv"))) == 96


@pytest.fixture(scope="module")
def loaded(final, merged):
    _, _, combined, audits = merged
    plan = supp.plans(final)
    _, tables = supp.load(combined, final, audits, plan)
    assert sum(map(len, tables[2].values())) == 10785
    return plan, tables


@pytest.mark.parametrize("key", ("T_022", "T_236", "T_065"))
def test_issued_evidence(final, loaded, key):
    plan, (_, images, additions) = loaded
    item = plan[key]
    k = item.identity
    e = final.episodes[k]
    ann = final.annotations[k]
    views = {int(v["frame"]): (int(v["agent"]), int(v["wrist"])) for v in images[key]}
    for a in ann:
        views[int(a["t"])] = (int(a["current"]),) * 2
        if a["current"] == "0":
            seen, unknown = json.loads(a["visible_past"]), json.loads(a["unknown_past"])
            for i in json.loads(a["past"]):
                views[i] = (1 if i in seen else -1 if i in unknown else 0,) * 2
    req = list(events.requests(e, key, final.contacts[k], ann, views, additional=additions[key],
                               with_distances=True))
    summary = events.summarize(e, key, final.contacts[k], req)
    if key == "T_022":
        assert k[2] == "NH" and req[12]["position"] == "no_past"
        assert summary["no_choice_history_only"] == 0 and summary["before"] == 0
    else:
        assert k[2] == "V" and all(not r["uses_touch"] and not r["matched_in_window"]
                                  and r["after_read"] is None for r in req)
        t = 216 if key == "T_065" else 48
        hit = req[t // 4]
        assert hit["position"] == "history_only" and hit["displacement_mm"].split("|") == ["0.5"] * 16
        assert float(hit["visible_past_s"].split("|")[0]) == (t - 31) / 20
        if key == "T_065":
            assert all(r["source"] == (supp.AFTER_TURN if r["turn_event"] else "unannotated")
                       for r in req if r["phase"] == "after")
            assert summary["no_choice_annotated"] == 0 and summary["before"] == 12
            assert all(w["choice"] is None for w in windows({k: req}) if w["phase"] == "after")
        else:
            assert summary["no_choice_history_only"] == 1 and summary["choice"] == "none"
            assert not summary["before"] and not summary["history_only"]


def test_reject_wrong_digest_clock_or_displacement(final, merged, loaded):
    _, _, _, audits = merged
    plan, (audit, images, additions) = loaded
    key = "T_065"
    args = final, audits, key, plan[key]
    for bad in (dict(audit[key][0], requests_sha256="x"), dict(audit[key][0], trajectory_sha256="x")):
        with pytest.raises(ValueError, match="audit mismatch"):
            supp.validate(*args, bad, images[key], additions[key])
    with pytest.raises(ValueError, match="wrong times"):
        supp.validate(*args, audit[key][0], images[key], additions[key][::-1])
    bad = [dict(additions[key][0], displacement_mm="[]"), *additions[key][1:]]
    with pytest.raises(ValueError, match="displacement"):
        supp.validate(*args, audit[key][0], images[key], bad)
    invalid = [dict(images[key][0], agent_native="-1"), *images[key][1:]]
    with pytest.raises(ValueError, match="scale mismatch"):
        supp.validate(*args, audit[key][0], invalid, additions[key])


def test_one_delegates_only_planned_times(final, tmp_path, monkeypatch):
    key = "T_065"
    item = supp.plans(final)[key]
    out = tmp_path / key

    def fake_positions(folder, e, requested, phase, times):
        assert requested == key and e == final.episodes[item.identity]
        assert phase == "after" and times == (216, 308, 392)
        return {"key": key}, [{"key": key}], [{"key": key, "t": t} for t in times]

    monkeypatch.setattr(supp, "measure_positions", fake_positions)
    assert supp.annotate_one(SOURCE, tmp_path / "unused", key, out) == out
    assert supp.read_inputs(out, set(supp.FILES))
    assert all(r["source"] == supp.AFTER_TURN for r in rows(out / "visibility.csv.gz"))
    with pytest.raises(ValueError, match="already exists"):
        supp.annotate_one(SOURCE, tmp_path / "unused", key, out)
    with pytest.raises(ValueError, match="outside supplement"):
        supp.annotate_one(SOURCE, tmp_path / "unused", "T_537", tmp_path / "excluded")
