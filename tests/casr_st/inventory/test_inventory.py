"""Public CPU inventory tests. No run directory, node, or model dependencies."""

from collections import Counter
import csv
from itertools import product
import json

import pytest

from scripts.casr_st.inventory import sealed
from scripts.casr_st.inventory.__main__ import emit, matrix, routes
from scripts.casr_st.inventory.identity import (
    ADAPTIVE, EPISODE_COLUMNS, MODEL_COLUMNS, NATIVE_STATS, OLD, PAPER, expected,
    identity, index, sha, table3_pending,
)

MODES = {"V_SPAVG": ("V", "long", "avg"), "D_SPAVG": ("D", "long", "avg"),
         "NF_SPAVG": ("NF", "long", "avg"), "V_SHORT": ("V", "short", "intact"),
         "NF_SHORT": ("NF", "short", "intact")}
SEEDS = ("0", "1", "2")
SCENES = tuple(map(str, (*range(9000, 9005), *range(9100, 9115))))


@pytest.fixture(scope="module")
def data():
    return sealed.build()


def test_authorized_cartesian_product():
    tables = expected()
    models, episodes = tables["expected_models.csv"], tables["expected_episodes.csv"]
    for rows, columns in ((models, MODEL_COLUMNS), (episodes, EPISODE_COLUMNS)):
        for r in rows:
            assert tuple(r) == columns
            assert r["task"] == "recog07"
            assert (r["parent_mode"], r["visual_sampling"], r["spatial_rule"]) == MODES[r["mode"]]
    assert len(models) == 15 and len(episodes) == 300
    assert {(r["mode"], r["train_seed"]) for r in models} == set(product(MODES, SEEDS))
    assert {(r["mode"], r["train_seed"], r["scene_id"]) for r in episodes} == set(
        product(MODES, SEEDS, SCENES))
    assert all(r["queue"] == ("T1" if r["scene_id"] < "9100" else "T2") for r in episodes)


@pytest.mark.parametrize("args", [("D_SHORT", "0"), ("V_CUR", "0"), ("NH", "0"),
                                   ("NF_SHARED", "0"), ("V_SHORT", "3"),
                                   ("V_SHORT", "0", "9005"), ("NF_SHORT", "0", "9115")])
def test_unsupported_identity(args):
    with pytest.raises(ValueError, match="unknown key"):
        identity(*args)


def test_routes_d_and_two_same_shape_variants():
    by_mode = {r["mode"]: r for r in routes()}
    assert len({r["route_sha256"] for r in by_mode.values()}) == len(by_mode) == 8
    for mode, (parent, sampling, rule) in MODES.items():
        r = by_mode[mode]
        assert r["params"] == by_mode[parent]["params"]
        assert r["pathways"] == {"V": "gh", "D": "a f gf gh z", "NF": "gh gq u z"}[parent]
        assert r["touch_offsets"] == list(range(-31, 1))
        assert r["past_offsets"] == (list(range(-16, 0)) if sampling == "short" else list(range(-31, 0, 2)))
        assert (r["spatial_operation"] == "none") == (rule == "intact")


def test_old_evidence_counts_and_key_binding(data):
    models, episodes, audit = data
    assert len(models) == 9 and len(episodes) == 180
    assert audit["counts"] == {
        "V": {"correct_lift": 48, "success": 38, "episodes": 60},
        "D": {"correct_lift": 40, "success": 24, "episodes": 60},
        "NF": {"correct_lift": 33, "success": 28, "episodes": 60},
    }
    assert sum(r["terminal_status"] == "valid_timeout" for r in episodes.values()) == 90
    assert sum(r["correct_lift"] == "1" and r["success"] == "0" for r in episodes.values()) == 31
    for (mode, seed, scene), row in episodes.items():
        model = models[mode, seed]
        assert row["train_config_hash"] == model["config_hash"] != row["config_hash"]
        assert row["checkpoint_sha256"] == model["checkpoint_sha256"]
        assert row["source"] == f"{ADAPTIVE}/rollout/recog07/{mode}_s{seed}/{scene}/completed.json"
        assert {k: model["stats_" + k] for k in NATIVE_STATS} == NATIVE_STATS
    assert episodes["D", "0", "9000"]["book"] == "T_001"


def test_table3_pending_is_separate():
    rows = list(table3_pending())
    assert len(rows) == 126
    assert {(r["mode"], r["train_seed"], r["scene_id"]) for r in rows} == set(
        product(("V_CUR", "NF_CUR"), SEEDS, ("", *SCENES)))
    assert {r["status"] for r in rows} == {"pending_table3"}


def test_no_node_evidence_does_not_mean_missing(data):
    models, episodes, _ = data
    for surveyed in (True, False):
        rows = list(matrix(models, episodes, surveyed))
        assert len(rows) == 504
        counts = Counter((r["kind"], r["status"]) for r in rows)
        status = "planned" if surveyed else "blocked"
        assert counts == {("model", "reused"): 9, ("episode", "reused"): 180,
                          ("model", status): 15, ("episode", status): 300}
        for row in rows:
            reused = row["mode"] in OLD
            assert reused == (row["scope"] == "reference") == bool(row["checkpoint_sha256"])
            assert row["action"] == ("reuse" if reused else "review" if not surveyed else
                                     "train" if row["kind"] == "model" else "rollout")


def test_deterministic_exports_and_no_overwrite(tmp_path, data):
    for name in ("a", "b"):
        out = tmp_path / name
        audit = emit(out, *data)
        assert audit["authorization"] is False
        with pytest.raises(FileExistsError):
            emit(out, *data)
    for path in (tmp_path / "a").iterdir():
        raw = path.read_bytes()
        assert raw == (tmp_path / "b" / path.name).read_bytes()
        assert all(t not in raw for t in (b"/home/", b"/Workspace", b"GPU-", b"@"))
        if path.suffix == ".csv":
            assert sha(raw) == json.loads((path.parent / "audit.json").read_bytes())["outputs"][path.name]
            assert all(None not in row for row in csv.DictReader(raw.decode().splitlines()))
    with (out / "reuse_plan.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert sum(int(r["budget_updates"]) for r in rows) == 120000
    assert sum(int(r["budget_episodes"]) for r in rows) == 300
    assert all(r["budget_updates"] == r["budget_episodes"] == "0"
               for r in rows if r["scope"] == "reference")


def test_duplicate_or_missing_keys():
    key = ("V", "1")
    row = dict(mode="V", seed="1")
    with pytest.raises(ValueError, match="duplicate"):
        index([row, row], ("mode", "seed"), [key])
    with pytest.raises(ValueError, match="missing"):
        index([], ("mode", "seed"), [key])


def test_reject_changed_frozen_source(tmp_path):
    folder = tmp_path / ADAPTIVE / "data"
    folder.mkdir(parents=True)
    (folder / "frozen.json").write_text("{}")
    with pytest.raises(ValueError, match="sealed input"):
        sealed.build(tmp_path)


@pytest.mark.parametrize("field,bad", [
    ("correct_lift", ""), ("success", "N/A"), ("scene_seed", "9012"), ("tactile_path", "0"),
    ("checkpoint_sha256", "a"*64), ("config_hash", "b"*64), ("noise_id", "1"),
    ("revision", "0"*40), ("queue", "T2"), ("status", "failed"), ("target_lift_i", "14"),
])
def test_reject_corrupt_d_episode(monkeypatch, data, field, bad):
    folder = sealed.RESULTS / ADAPTIVE / "data"
    _, plan = sealed.plans(folder)
    original = sealed.records

    def read(path, *args):
        rows = original(path, *args)
        if path.name == "per_episode.csv":
            rows["D", "0", "9000"][field] = bad
        return rows

    monkeypatch.setattr(sealed, "records", read)
    with pytest.raises(ValueError):
        sealed.episode_rows(folder, sealed.RESULTS / PAPER / "tables", plan, data[0])


def test_fixed_input_timing_is_bound_to_native_vision_and_direct_only(data):
    import gzip
    import numpy as np

    models, _, summary = data
    with (sealed.RESULTS / PAPER / "timing/efficiency.csv").open() as stream:
        fixed = {r["mode"]: r for r in csv.DictReader(stream)
                 if r["task"] == "recog07" and r["group"] == "fixed_input" and r["clock"] == "local_plan"}
    assert fixed["NF"]["status"] == "pending_user_timing_scope"
    assert not fixed["NF"]["p95_ms"]
    same_input = set()
    for mode in ("V", "D"):
        model, row = models[mode, "0"], fixed[mode]
        timing = json.loads(gzip.decompress((sealed.RESULTS / ADAPTIVE / row["source"]).read_bytes()))
        assert (timing["task"], timing["mode"], timing["seed"], timing["batch"]) == ("recog07", mode, 0, 1)
        assert timing["revision"] == model["inference_revision"]
        assert timing["training"]["config_hash"] == model["config_hash"]
        assert timing["input_sha256"] == {
            "complete.json": model["cache_sha256"], "model.pt": model["checkpoint_sha256"],
            "completed.json": model["receipt_sha256"], "sensor.pt": model["sensor_sha256"],
            "replay.npz": summary["split"]["replay_sha256"]}
        assert timing["steady_input"] == dict(episode=1201007, t=52, length=31)
        same_input.add((timing["environment"]["uuid_sha256"], timing["initial_plans"][-1]["noise_sha256"]))
        samples = timing["local_plan"]
        wall = [x["wall_ms"] for x in samples["steady"]]
        assert (len(samples["warmup"]), len(wall)) == (20, 100)
        assert np.percentile(wall, [50, 95]) == pytest.approx([float(row["p50_ms"]), float(row["p95_ms"])])
        assert int(row["over_deadline"]) == sum(t > 200 for t in wall) == 0
    assert len(same_input) == 1
