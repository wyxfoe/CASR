"""Use only sealed public inputs, temporary synthetic surveys and CPU checks."""

import csv
import json
from dataclasses import replace
from itertools import product

import pytest

from scripts.table3.inventory import archive, sealed, snapshots
from scripts.table3.inventory.__main__ import emit
from scripts.table3.inventory.identity import (
    ADAPTIVE, LEGACY, OLD, ROUTES, SCENES, SEEDS, canonical, index, sha,
)


@pytest.fixture(scope="module")
def evidence():
    return sealed.build()


def test_unique_keys_and_nonconditional_denominators(evidence):
    models, episodes, summary = evidence
    assert len(models) == 6 and len(episodes) == 120
    assert list(ROUTES) == ["V_CUR", "V", "NF_CUR", "NF_SHARED", "NF_POST", "NF"]
    rows = list(sealed.matrix(models, episodes))
    assert len(rows) == 378
    assert {(r["variant"], r["seed"], r["scene"]) for r in rows} == set(
        product(ROUTES, SEEDS, ("", *SCENES)))
    for r in rows:
        assert (r["evidence"] == "sealed_reuse") == (r["variant"] in OLD)
        assert bool(r["checkpoint_sha256"]) == (r["variant"] in OLD)
    assert summary["counts"] == {
        "V": {"correct_lift": 48, "success": 38, "episodes": 60},
        "NF": {"correct_lift": 33, "success": 28, "episodes": 60},
    }
    assert sum(r["status"] == "valid_timeout" for r in episodes.values()) == 54
    assert any(r["correct_lift"] == "1" and r["success"] == "0" for r in episodes.values())
    for (mode, seed, scene), e in episodes.items():
        m = models[mode, seed]
        assert e["train_config_hash"] == m["config_hash"] != e["config_hash"]
        assert e["checkpoint_sha256"] == m["checkpoint_sha256"]
        assert e["queue"] == ("T1" if int(scene) < 9100 else "T2")


def test_semantic_identity_rejects_extra_paths():
    assert {canonical(v) for v in LEGACY.values()} == {"V", "NF", None}
    assert all(canonical(LEGACY[k]) is None for k in ("NH", "SS", "SD", "DPX", "Full"))
    assert canonical(replace(LEGACY["NF"], second_visual=ROUTES["V_CUR"].second_visual)) == "NF_CUR"
    assert canonical(replace(LEGACY["NF"], fusion="R(X)+gq*U")) == "NF_POST"
    assert canonical(replace(LEGACY["NF"], touch_read="mean_i(attention(X_i,Z))")) is None
    assert canonical(replace(ROUTES["NF_SHARED"], gates="shared")) is None
    assert canonical(replace(ROUTES["NF_POST"], direct=True)) is None


def test_keyset_precedes_aggregation():
    row = dict(seed="1", scene="9001")
    with pytest.raises(ValueError, match="duplicate"):
        index([row, row], ("seed", "scene"), [("1", "9001")])
    with pytest.raises(ValueError, match="missing"):
        index([row], ("seed", "scene"), [("1", "9002")])


def test_reproducible_public_output_and_no_overwrite(tmp_path, evidence):
    models, episodes, summary = evidence
    for name in ("a", "b"):
        out = tmp_path / name
        emit(out, models, episodes, summary.copy())
        with pytest.raises(FileExistsError):
            emit(out, models, episodes, summary.copy())
    for path in (tmp_path / "a").iterdir():
        content = path.read_bytes()
        assert content == (tmp_path / "b" / path.name).read_bytes()
        assert all(k not in content for k in (b"/home/", b"/Workspace", b"GPU-", b"@"))
        if path.suffix == ".csv":
            assert sha(content) == json.loads((path.parent / "audit.json").read_bytes())["outputs"][path.name]
            assert not any(None in row for row in csv.DictReader(content.decode().splitlines()))


def test_frozen_export_digest_checked_before_merge(tmp_path):
    folder = tmp_path / ADAPTIVE / "data"
    folder.mkdir(parents=True)
    (folder / "frozen.json").write_text("{}")
    with pytest.raises(ValueError, match="sealed input"):
        sealed.build(tmp_path)


@pytest.mark.parametrize("field,bad", [
    ("correct_lift", ""), ("success", "N/A"), ("scene_seed", "9012"),
    ("checkpoint_sha256", "a"*64), ("config_hash", "b"*64), ("noise_id", "1"),
    ("revision", "0"*40), ("queue", "T2"), ("status", "failed"),
])
def test_corrupt_episode_fields_rejected(monkeypatch, evidence, field, bad):
    data = sealed.RESULTS / ADAPTIVE / "data"
    _, plan = sealed.plans(data)
    original = sealed.records

    def read(path, *args):
        rows = original(path, *args)
        if path.name == "per_episode.csv":
            rows["V", "0", "9000"][field] = bad
        return rows

    monkeypatch.setattr(sealed, "records", read)
    with pytest.raises(ValueError):
        sealed.episode_rows(data, sealed.RESULTS / sealed.PAPER / "tables", plan, evidence[0])


def test_mirrors_do_not_add_keys_or_hide_conflicts():
    path = f"{ADAPTIVE}/train/recog07/V_s0/model.pt"
    mirror = f"copy/{path}"
    files = {path: (4, "same"), mirror: (4, "same")}
    expected = {path: "same"}
    assert snapshots.compare(files, expected, required=expected) == 1
    with pytest.raises(ValueError, match="conflicting"):
        snapshots.compare({**files, mirror: (4, "other")}, expected, required=expected)
    with pytest.raises(ValueError, match="unavailable"):
        snapshots.compare({mirror: files[mirror]}, expected, required=expected)


def survey(**updates):
    raw = dict(host="local", time="2026-12-29T18:06:41+00:00", files=[], matches=[],
               jobs=[], locks=[], roots=[ADAPTIVE], read_errors=[])
    raw.update(updates)
    return json.dumps(raw)


@pytest.mark.parametrize("update", [
    {"files": [["runs/recog07/NF_POST_s2/resume.pt", 1, 1, ""]]},
    {"matches": ["runs/recog07/NF-Current/manifest.json"]},
    {"matches": ["old/manifest.json"]}, {"jobs": [[5, 1, "python", ["NF_SHARED_s0"]]]},
    {"locks": ["old/vision-current/s1.lock"]}, {"roots": ["table3_old"]},
    {"host": "other"}, {"read_errors": ["unreachable"]}, {"files": None},
])
def test_unknown_assets_or_incomplete_survey_require_review(update):
    with pytest.raises(ValueError):
        snapshots.parse(survey(**update), "local")


def test_prior_shared_query_is_a_different_task():
    old = "openvitac_20261215/vq_multitask_v1/policies/012_shared_query_ae_s2"
    assert snapshots.parse(survey(matches=[old]), "local")[1] == {"openvitac_multitask": 1}
    with pytest.raises(ValueError):
        snapshots.parse(survey(matches=[old.replace("openvitac_20261215", "recog07")]), "local")


def test_request_identity_and_paired_noise():
    ident = dict(mode="NF", seed=1, scene=9104)
    req = dict(**ident, scene_seed=9104, train_seed=1, t=0, current_indices=[0]*4, rgb_indices=[0]*17,
               history_source_indices=[0]*16, touch_indices=[0]*32, uses_touch=True, length=0,
               executed=4, noise_sha256="a"*64)
    noises = {}
    archive.verify_requests([req], ident, 4, noises)
    with pytest.raises(ValueError, match="length"):
        archive.verify_requests([dict(req, length=1)], ident, 4, noises)
    with pytest.raises(ValueError, match="noise"):
        archive.verify_requests([dict(req, noise_sha256="b"*64)], ident, 4, noises)
