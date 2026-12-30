"""In-memory synthetic test observations for complete, partial, and tampered portable replays."""
from copy import deepcopy
from itertools import product
import json

import pytest

from scripts.casr_st.inventory import sealed
from scripts.casr_st.inventory.acceptance import compare, release, validate
from scripts.casr_st.inventory.acceptance.__main__ import destination, main, publish, replay
from scripts.casr_st.inventory.acceptance.common import (CURRENT, NEW, OLD, REGISTRIES, RUN, SCENE, SEEDS,
                                                       TABLE, digest, encoded, route, sha, train_hash)
from scripts.casr_st.inventory.acceptance.native import SUCCESS, TERMINATED, TIMEOUT, scorer
from scripts.casr_st.inventory.identity import ADAPTIVE, NATIVE_STATS, PARAMS

H = "a"*64


def mock_fit(m, s, prior):
    spec = route(m, s)
    parent = spec["parent_mode"]
    ref = prior[parent, str(s)]
    reg = REGISTRIES[TABLE if m in CURRENT else RUN]
    fields = {k: digest(["test", m, s, k]) for k in validate.MODEL_FIELDS}
    fields.update(**spec, params=PARAMS[parent], steps=8000, batch=128, windows=1024000, arm_max_mrad=.01,
                  grip_max=.01, validation_ids_sha256=H, validation_target_sha256=H,
                  **{"stats_"+k: v for k, v in NATIVE_STATS.items()},
                  **{k: ref[k] for k in ("split_sha256", "sensor_sha256", "init_sha256", "order_sha256",
                                         "order_digest", "noise_digest", "tau_digest")})
    if m in OLD:
        fields.update(git=ref["train_revision"], inference_git=ref["inference_revision"],
                      source_sha256=ref["source_digest"], deploy_receipt_sha256=ref["deployment_sha256"],
                      resume_sha256=ref["resume_recorded_sha256"], preflight_sha256=None, acceptance_sha256=None,
                      weight_evidence="sealed_reference",
                      **{k: ref[k] for k in ("config_hash", "cache_sha256", "protocol_sha256",
                                             "checkpoint_sha256", "receipt_sha256")})
    else:
        fields.update(git=reg["training_revision"], inference_git=reg["training_revision"],
                      protocol_sha256=reg["protocol_sha256"], config_hash=train_hash(m, s),
                      cache_sha256=reg["short_sha256"] if spec["visual_sampling"] == "short" else ref["cache_sha256"],
                      weight_evidence="local_file", acceptance_sha256=digest(["test", s]),
                      preflight_sha256=H, source_sha256=H)
    return fields


def mock_trial(fit, scene, anchors):
    m, s = fit["mode"], fit["seed"]
    r = {k: digest(["test", m, s, scene, k]) for k in validate.EPISODE_FIELDS}
    r.update(**route(m, s, scene), layout_sha256=digest(["test", scene]), benchmark_sha256=H,
             first_noise_sha256=digest(["test noise", scene]), target_slot=0, reset_linf_m=0.,
             revision=fit["inference_git"], checkpoint_sha256=fit["checkpoint_sha256"], attempt=1,
             raw_local=0, member_count=16, video_status="decoded", score_status="verified", scorer_sha256=scorer(m))
    for k in release.POSE:
        r[k] = digest(["test", scene, k])
    if m in OLD:
        a = anchors[m, str(s), str(scene)]
        r.update(rollout_config_sha256=a["config_hash"], final_sha256=None, renderer_git=None, mirrors=None,
                 archive_status="legacy_vault", target_lift_i=int(a["target_lift_i"]) if a["target_lift_i"] else None,
                 **{k: int(a[k]) for k in ("steps", "success", "correct_lift", "archive_bytes")},
                 **{k: a[k] for k in ("receipt_sha256", "score_sha256", "video_sha256",
                                        "trajectory_sha256", "reset_sha256", "archive_sha256", "reason")})
    else:
        ok = int((s+scene) % 3 == 1)
        r.update(rollout_config_sha256=digest([fit["config_hash"], scene]), renderer_git="e"*40,
                 mirrors=2, archive_status="mirrored", archive_bytes=9000, success=ok, steps=300 if ok else 552,
                 target_lift_i=100, correct_lift=1, reason=SUCCESS if ok else TIMEOUT)
    n, ok, lift = r["steps"], r["success"], r["target_lift_i"]
    r.update(geometry_i=n-11 if ok else None, released_i=n-10 if ok else None, stable_i=n if ok else None,
             correct_lift_without_success=int(not ok and lift is not None), placement=ok if lift is not None else None,
             requests=(n+3)//4, decoded_frames=n+1)
    r["stage"] = "success" if ok else "no_geometry" if lift is not None else "no_correct_lift"
    r.update(dict.fromkeys(validate.EVENT_FIELDS, 0))
    r.update(first_probe="none", first_probe_target=None, selection="none", selection_target=None,
             selection_source=None, no_clear_selection=1, selection_t=None, selection_request_t=None,
             selection_after_read=None, first_read_request_t=None, first_fusion_read_t=None,
             first_touch_tick=None, first_jump_t=None, first_rejection_confirm_i=None,
             first_rejection_request_t=None, first_next_motion_t=None, first_next_motion_request_t=None,
             continuous=1, tactile_path=int(fit["parent_mode"] != "V"))
    return r


@pytest.fixture(scope="module")
def synthetic():
    prior, anchors, _ = sealed.build()
    fits = [mock_fit(m, s, prior) for m, s in product((*OLD, *NEW), SEEDS)]
    rows = [mock_trial(f, scene, anchors) for f, scene in product(fits, SCENE)]
    # A test-only pin keeps every validation path active on the synthetic rows.
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(validate, "FIT_PIN", digest([r for r in fits if r["mode"] in NEW]))
        yield dict(schema=1, run_id=RUN, registries={RUN: REGISTRIES[RUN]}, models=fits, episodes=rows, gaps=[])


def test_complete_grid_and_optional_current(synthetic):
    audit, tables = release.build(synthetic)
    assert audit["complete"] and audit["current_status"] == "pending_table3"
    assert audit["exceptions"] == {"pending_table3": 126}
    assert audit["new"]["terminals"] == audit["new"]["archive_index"] == audit["new"]["decoded_videos"] == 300
    assert audit["new"]["models"] == 15 and audit["new"]["steps"] == 120000
    assert audit["historical"]["terminals"] == 180
    assert len(tables["paired_effects"]) == 224 and len(tables["paired_keys"]) == 600
    assert all(r["n_episodes"] == (60 if r["seed"] == "all" else 20)
               for r in tables["per_seed"] if r["mode"] in NEW)
    prior, anchors, _ = sealed.build()
    data = deepcopy(synthetic)
    data["registries"][TABLE] = REGISTRIES[TABLE]
    fits = [mock_fit(m, s, prior) for m, s in product(CURRENT, SEEDS)]
    data["models"].extend(fits)
    data["episodes"].extend(mock_trial(f, i, anchors) for f, i in product(fits, SCENE))
    audit, tables = release.build(data)
    assert audit["complete"] and audit["current_status"] == "verified"
    assert audit["new"]["terminals"] == 300 and audit["current"]["terminals"] == 120
    assert not tables["exceptions"] and len(tables["paired_keys"]) == 840
    data["episodes"].pop()
    with pytest.raises(ValueError, match="reference grid"):
        validate.validate(data)


@pytest.mark.parametrize(("table", "field", "replacement"), [
    ("models", "checkpoint_sha256", "same_as_reference"), ("models", "steps", 7999),
    ("models", "visual_sampling", "long"), ("models", "cache_sha256", H),
    ("models", "noise_digest", H), ("models", "stats_ys", H), ("models", "weight_evidence", "sealed_reference"),
    ("models", "acceptance_sha256", None), ("models", "grip_max", .051),
    ("episodes", "checkpoint_sha256", H), ("episodes", "scene", 9115), ("episodes", "seed", True),
    ("episodes", "rollout_config_sha256", H), ("episodes", "first_noise_sha256", H),
    ("episodes", "correct_lift", 0), ("episodes", "score_sha256", None), ("episodes", "mirrors", 1),
    ("episodes", "decoded_frames", 0), ("episodes", "stage", "bad"), ("episodes", "attempt", 0),
    ("episodes", "private_path", "/private"), ("episodes", "reexploration_num", 1),
])
def test_reject_tampered_records(synthetic, table, field, replacement):
    data = dict(synthetic)
    if replacement == "same_as_reference":
        replacement = synthetic["models"][0]["checkpoint_sha256"]
    data[table] = [*synthetic[table][:-1], dict(synthetic[table][-1], **{field: replacement})]
    with pytest.raises(ValueError):
        validate.validate(data)


def test_archive_gaps_do_not_discard_native_terminal(synthetic):
    data = deepcopy(synthetic)
    row = data["episodes"][-1]
    row.update(score_status="missing", scorer_sha256=None, score_sha256=None, video_status="missing",
               decoded_frames=None, video_sha256=None, archive_status="pending", mirrors=None,
               collection_sha256=None, archive_sha256=None, archive_bytes=None)
    for k in validate.EVENT_FIELDS:
        del row[k]
    audit, tables = release.build(data)
    assert not audit["complete"] and audit["new"]["terminals"] == 300
    assert audit["new"]["verified_scores"] == audit["new"]["decoded_videos"] == 299
    assert {r["reason"] for r in tables["exceptions"]} == {"missing_score", "missing_video",
                                                           "missing_archive", "pending_table3"}
    assert next(x for x in tables["stage_metrics"] if x["mode"] == row["mode"] and x["seed"] == "all"
                and x["metric"] == "first_probe_target")["unobserved"] == 1
    release.render(data, audit, tables)


def test_no_imputation_and_duplicate_rejection(synthetic):
    data = dict(synthetic, episodes=synthetic["episodes"][:-1])
    audit, tables = release.build(data)
    assert not audit["complete"] and audit["new"]["terminals"] == 299
    assert audit["exceptions"]["no_native_terminal"] == 1
    assert all(r["pairs"] == 59 for r in tables["paired_effects"] if r["contrast"] == "T_NF-T_V"
               and r["seed"] == "all" and r["subset"] == "all")
    data["episodes"].append(data["episodes"][-1])
    with pytest.raises(ValueError, match="duplicate"):
        validate.validate(data)


def test_success_timeout_and_early_environment_exit():
    row = dict(steps=552, reason=TIMEOUT, success=0, target_lift_i=100, correct_lift=1,
               correct_lift_without_success=1, placement=0, geometry_i=None, released_i=None,
               stable_i=None, stage="no_geometry", requests=138)
    validate.terminal_check(row)
    validate.terminal_check(dict(row, steps=201, requests=51, reason=TERMINATED))
    with pytest.raises(ValueError):
        validate.terminal_check(dict(row, steps=99, requests=25, reason=TERMINATED))
    with pytest.raises(ValueError):
        validate.terminal_check(dict(row, success=1, reason=SUCCESS, stage="success"))


def test_public_replay_and_csv_comparison_from_empty_directory(tmp_path, monkeypatch, synthetic):
    origin, empty = tmp_path / "export", tmp_path / "empty"
    empty.mkdir()
    audit, tables = release.build(synthetic)
    publish(origin, release.render(synthetic, audit, tables))
    monkeypatch.chdir(empty)
    assert main(["--evidence", "../export/evidence.json", "--out", "rebuilt", "--compare", "../export",
                 "--require-complete", "--tables", "../export"]) == 0
    for path in origin.iterdir():
        assert path.read_bytes() == (empty / "rebuilt" / path.name).read_bytes()
    with pytest.raises(ValueError, match="empty"):
        destination(empty / "rebuilt")
    csv = origin / "paired_effects.csv"
    csv.write_text(csv.read_text().replace("NF|NF_SHORT|V|V_SHORT", "V|V_SHORT|NF|NF_SHORT", 1))
    with pytest.raises(ValueError, match="arms"):
        compare.compare_tables(origin, tables)
    path = origin / "evidence.json"
    path.write_bytes(path.read_bytes()+b" ")
    with pytest.raises(ValueError, match="changed"):
        replay(path, None)


def test_incomplete_exit_and_protected_outputs(tmp_path, synthetic):
    path = tmp_path / "partial.json"
    path.write_bytes(encoded(dict(synthetic, episodes=synthetic["episodes"][:-1])))
    out = tmp_path / "out"
    assert main(["--evidence", str(path), "--evidence-sha256", sha(path.read_bytes()), "--require-complete",
                 "--out", str(out)]) == 2
    assert json.loads((out / "audit.json").read_bytes())["complete"] is False
    for protected in (ADAPTIVE, TABLE, RUN+"/control", RUN+"/D", RUN+"/rollout"):
        with pytest.raises(ValueError, match="protected"):
            destination(tmp_path / protected / "no")
    with pytest.raises(ValueError, match="linked"):
        (tmp_path / "alias").symlink_to(out, target_is_directory=True)
        destination(tmp_path / "alias" / "no")


def test_full_grid_is_pinned_even_if_new_file_digests_look_well_formed(synthetic):
    rows = synthetic["models"][:]
    rows[-1] = dict(rows[-1], manifest_sha256="e"*64)
    with pytest.raises(ValueError, match="pinned endpoint"):
        validate.validate(dict(synthetic, models=rows))


def test_export_reserves_wins_ties_losses_for_direct_contrasts(tmp_path, synthetic):
    audit, tables = release.build(synthetic)
    publish(tmp_path, release.render(synthetic, audit, tables))
    path = tmp_path / "paired_effects.csv"
    exported = compare.read_csv(path)
    index = {(r["mode"], r["seed"], r["scene"]): r for r in synthetic["episodes"]}
    raw, keys, _ = release.effects(index)
    assert tables["paired_keys"] == keys
    counts = ("wins", "ties", "losses")
    assert {r["kind"] for r in raw} == {"direct", "interaction"}
    for internal, public, row in zip(raw, tables["paired_effects"], exported, strict=True):
        if internal["kind"] == "direct":
            assert public == internal
            assert all(row[k] == ("" if internal[k] is None else str(internal[k])) for k in counts)
        else:
            assert sum(internal[k] for k in counts) == internal["pairs"]
            assert public == dict(internal, wins=None, ties=None, losses=None)
            assert all(row[k] == "" for k in counts)
    # A numeric zero in a non-applicable field must still fail the strict comparison.
    next(r for r in exported if r["kind"] == "interaction")["wins"] = "0"
    path.write_bytes(release.csv_bytes(exported))
    with pytest.raises(ValueError, match="mismatch in wins"):
        compare.compare_tables(tmp_path, tables)
