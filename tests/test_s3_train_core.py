"""CPU identity, cache and real-forward tests. Never call an optimizer or simulator."""
from copy import deepcopy
import json
import os
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import s3_campaign_contract as contract
import s3_train_load as loader
import s3_train_run as run
from campaign_shared import HISTORY, ORDER, digest, standardize
from openvitac_fm import sample
from train_univtac import TASK, aligned, native_windows, noise, readout
from uni_state_conditions import train_prefixes
from uni_state_verify import check_exports, check_windows

RUN = "uni_20261225_095514"
TRAIN = "a" * 40
EVAL = "b" * 40


@pytest.fixture(scope="module")
def evidence():
    repo = Path(os.environ.get("CASR_EVIDENCE_REPO", Path(__file__).resolve().parents[1]))
    old = repo / "runs" / contract.OLD_RUN / "b"
    if not old.is_dir():
        pytest.skip("requires the historical S3 archive")
    root, folder = old / "unidev01", old / "s3" / "train"
    rows = loader.cache_rows(root, features=True)
    return root, folder, rows, run.adapt(rows, "S3", "cpu")


@pytest.mark.parametrize("mode", ["parallel", "query"])
def test_reject_stale_job_and_duplicate_before_cuda(tmp_path, monkeypatch, mode):
    train = contract.train_spec(RUN, "s3_" + mode, TRAIN)
    assert "checkpoint_sha256" not in train
    assert train["config_sha256"] == digest(contract.config(train["job_id"]))
    for bad in (dict(train, mode="vision"), dict(train, cond_dim=32),
                dict(train, checkpoint_sha256=HISTORY[mode]), dict(train, train_seed=1)):
        with pytest.raises(ValueError):
            run.train(tmp_path / "root", tmp_path / "absent", bad)
    monkeypatch.setenv("CASR_GIT_REVISION", EVAL)
    with pytest.raises(ValueError, match="revision"):
        run.train(tmp_path / "root", tmp_path / "absent", train)
    monkeypatch.setenv("CASR_GIT_REVISION", TRAIN)
    with pytest.raises(FileExistsError):
        run.train(tmp_path / "root", tmp_path, train)
    with pytest.raises(ValueError, match="read-only"):
        run.train(tmp_path, tmp_path / "train", train)
    with pytest.raises(ValueError, match="historical"):
        contract.job_spec(RUN, train["job_id"], EVAL, HISTORY[mode], TRAIN)


def test_native_alignment_and_once_only_finger_scaling():
    q = np.arange(48 * 8, dtype="f").reshape(-1, 8) * .0001
    c, y = native_windows(*aligned(q))
    norm = {"cm": torch.zeros(8), "cs": torch.ones(8)}
    for t in (0, 8, 16):
        x = standardize(torch.from_numpy(c[t:t+1]), norm, "S3").numpy()
        np.testing.assert_array_equal(x[0, :7], q[t, :7])
        assert x[0, 7] == np.float32(q[t, 7] / .04)
        np.testing.assert_array_equal(y[t, :, :7], q[t+1:t+17, :7])
        np.testing.assert_allclose(y[t, :, 7] * .04, q[t+1:t+17, 7], atol=1e-8)


def test_reference_and_train_only_statistics(evidence):
    root, folder, rows, b = evidence
    assert loader.checksum(folder / "manifest.json") == loader.ref.MANIFEST_SHA256
    old = loader.read(folder / "manifest.json")
    assert loader.checked_index(rows) == old["index"]
    assert old["initial_sha256"] == loader.ref.INITIAL_SHA256
    assert rows["ids"].shape == (515 + 65, 2)
    demos = list(train_prefixes(root, rows["ids"][:515]))
    for label, expected in (("plain", (11, 353)), ("rough", (5, 162))):
        counts = [r["origins"] for r in demos if r["choice"] == label]
        assert (len(counts), sum(counts)) == expected
    assert [(r["seed"], r["t"]) for r in check_windows(root, rows, "S3", b)] == [
        (83, 0), (83, 8), (83, 16)]
    assert check_exports(folder, rows, b)["normalization_max_abs"] == 0
    modified = dict(rows, cond=rows["cond"].copy(), target=rows["target"].copy())
    modified["cond"][:, 8:] = 1234
    modified["cond"][515:] = -99
    modified["target"][515:] = -99
    loader.check_norm(b["norm"], loader.checked_stats(modified))
    modified["cond"][0, 7] /= .04
    with pytest.raises(ValueError, match="statistics"):
        loader.checked_stats(modified)
    with pytest.raises(ValueError, match="sample"):
        loader.checked_index(dict(rows, ids=rows["ids"][::-1]))


def test_historical_vision_and_validation(evidence):
    root, folder, rows, b = evidence
    job = contract.vision_job()
    for key, wrong in (("source_sha", EVAL), ("run_id", RUN), ("cond_dim", 32)):
        with pytest.raises(ValueError, match="historical Vision"):
            loader.load_s3(root, folder, dict(job, **{key: wrong}), "cpu")
    model, norm = loader.load_s3(root, folder, job, "cpu")
    assert not model.training and all(torch.equal(norm[k], v) for k, v in b["norm"].items())
    with np.load(folder / "val.npz") as z:
        routes = run.validation_routes(model, norm, "vision", rows, z)
    assert len(routes) == 3 and all(r["calls"] == 20 for r in routes)
    assert all(not any(r["direct_l2"] + r["query_delta_l2"]) for r in routes)


def test_reject_wrong_receipt_fields_and_weights(tmp_path):
    w = tmp_path / "policy.pt"
    w.write_bytes(b"test only")
    sha = loader.checksum(w)
    job = contract.job_spec(RUN, "s3_query", EVAL, sha, TRAIN)
    rec = dict(run_id=RUN, job_id="s3_query", schema="S3", mode="query", variant="native",
               cond_dim=8, seed=0, step=8000, weights_sha256=sha,
               config_sha256=job["config_sha256"], git_sha=TRAIN)
    for k in rec:
        (tmp_path / "train_verified.json").write_text(json.dumps(dict(rec, **{k: None})))
        with pytest.raises(ValueError, match="receipt"):
            loader.load_s3(tmp_path, tmp_path, job, "cpu")
    (tmp_path / "train_verified.json").write_text(json.dumps(rec))
    w.write_bytes(b"swapped")
    with pytest.raises(ValueError, match="weights hash"):
        loader.load_s3(tmp_path, tmp_path, job, "cpu")


def test_wrong_initialization_and_optimizer_steps():
    wrong = dict(loader.ref.INITIAL_SHA256)
    wrong["net.cond_embed.weight"] = "0" * 64
    with pytest.raises(ValueError, match="net.cond_embed.weight"):
        loader.check_initial(wrong)
    steps = dict.fromkeys(wrong, 8000)
    loader.check_updates(steps, "parallel")
    with pytest.raises(ValueError, match="optimizer"):
        loader.check_updates(steps, "query")
    steps["casr.tac_gate"] = 0
    loader.check_updates(steps, "query")
    with pytest.raises(ValueError, match="optimizer"):
        loader.check_updates(steps, "parallel")
    assert run.learning_rate(1) == pytest.approx(2e-4 / 250)
    assert run.learning_rate(250) == 2e-4
    assert run.learning_rate(8000) == pytest.approx(1e-5)


@pytest.mark.parametrize("mode", ["parallel", "query"])
def test_seed_zero_and_real_route_on_cached_validation(evidence, mode):
    root, folder, rows, b = evidence
    train = contract.train_spec(RUN, "s3_" + mode, TRAIN)
    spec = loader.training_spec(root, train)
    assert spec["config"] == dict(loader.read(folder / "manifest.json")["config"], mode=mode)
    model, initial = loader.seeded_model(mode, "cpu")
    assert initial == loader.ref.INITIAL_SHA256 and len(initial) == 102
    assert sum(p.numel() for p in model.parameters()) == 23137289
    # Only this software fixture opens the zero-initialized readout. No training.
    model.eval()
    with torch.no_grad():
        model["casr"].out.weight.fill_diagonal_(.05)
    ids = np.array([[83, t] for t in (0, 8, 16)])
    blocks = []
    for _, t in ids:
        ix = 515 + t
        flow = readout(model, b["touch"][ix:ix+1].float(), b["video"][ix:ix+1])
        y = sample(flow, b["c"][ix:ix+1], noise(0, TASK, 83, t)[None], 10)
        blocks.append((y * b["norm"]["ys"] + b["norm"]["ym"]).numpy())
    val = dict(ids=ids, target=rows["target"][515 + ids[:, 1]], native=np.stack(blocks, axis=1))
    # Match the three true dataset offsets, keeping all other examples untouched.
    subset = {k: np.concatenate((v[:515], v[515 + ids[:, 1]])) for k, v in rows.items()
              if isinstance(v, np.ndarray)}
    routes = run.validation_routes(model, b["norm"], mode, subset, val)
    assert all(r["calls"] == 20 and r["arm_max_mrad"] == 0 for r in routes)
    wrong = deepcopy(routes)
    wrong[1]["direct_l2"][7] = 0 if mode == "parallel" else 1
    with pytest.raises(ValueError, match="route"):
        loader.check_routes(wrong, mode)
    model["casr"].fusion = "parallel" if mode == "query" else "query"
    with pytest.raises(ValueError, match="fusion"):
        run.validation_routes(model, b["norm"], mode, subset, val)


def seal_fixture(folder, spec, state, b, index, routes):
    """Build an isolated file set for testing provenance, without any optimizer steps."""
    folder.mkdir()
    train = spec["job"]
    plan = dict(**spec, train=515, val=65, git=TRAIN, params=loader.PARAMS, index=index,
                initial_sha256=loader.ref.INITIAL_SHA256, device="H200 fixture",
                visible="GPU-test", gpu_uuid="test", pid=1)
    run.save_json(folder / "manifest.json", plan)
    steps = dict.fromkeys(loader.ref.INITIAL_SHA256, 8000)
    if train["mode"] == "query":
        steps["casr.tac_gate"] = 0
    torch.save(dict(state=state, norm=b["norm"], spec=spec, step=8000, order=ORDER,
                    optimizer_steps=steps), folder / "policy.pt")
    with (folder / "progress.jsonl").open("x") as f:
        for i in range(500, 8001, 500):
            print(json.dumps(dict(loss=.1, step=i, seconds=i / 100)), file=f)
    for name in run.ARTIFACTS:
        if not (folder / name).exists():
            (folder / name).write_bytes(b"unit test placeholder")
    hashes = {k: loader.checksum(folder / k) for k in run.ARTIFACTS}
    done = dict(seconds=81., schema="S3", steps=8000, order=ORDER, sha256=hashes, job=train,
                validation=routes)
    run.save_json(folder / "completed.json", done)
    run.save_json(folder / "train_verified.json", loader.receipt(folder, train, done))
    return contract.job_spec(RUN, train["job_id"], EVAL, hashes["policy.pt"], TRAIN)


def test_same_shape_weight_exchange_with_rehashed_sidecars(evidence, tmp_path):
    root, _, rows, b = evidence
    jobs = {m: contract.train_spec(RUN, "s3_" + m, TRAIN) for m in loader.MODES}
    specs = {m: loader.training_spec(root, job) for m, job in jobs.items()}
    models = {m: loader.seeded_model(m, "cpu")[0] for m in loader.MODES}
    with torch.no_grad():
        for m in models.values():
            m["casr"].out.weight.fill_diagonal_(.05)
        models["parallel"]["casr"].tac_gate.fill_(.7)
    # Both modes have the very same state_dict layout.
    states = {m: model.state_dict() for m, model in models.items()}
    assert {k: v.shape for k, v in states["parallel"].items()} == {
        k: v.shape for k, v in states["query"].items()}
    folders = {m: tmp_path / m for m in models}
    for mode in models:
        routes = [dict(mode=mode, seed=83, t=t, prefix=8, calls=20, casr_l2=[1.] * 20,
                       query_sum_error=[0.] * 20, query_delta_l2=[float(mode == "query")] * 20,
                       direct_l2=[float(mode == "parallel")] * 20) for t in loader.TIMES]
        job = seal_fixture(folders[mode], specs[mode], states[mode], b, loader.checked_index(rows), routes)
        model, norm = loader.load_s3(root, folders[mode], job, "cpu")
        assert not model.training and model["casr"].fusion == mode
        assert all(torch.equal(norm[k], v) for k, v in b["norm"].items())
    for mode, other in (("parallel", "query"), ("query", "parallel")):
        folder = folders[mode]
        done = loader.read(folder / "completed.json")
        dest = folder / "policy.pt"
        dest.write_bytes((folders[other] / "policy.pt").read_bytes())
        sha = done["sha256"]["policy.pt"] = loader.checksum(dest)
        (folder / "completed.json").write_text(json.dumps(done))
        (folder / "train_verified.json").write_text(json.dumps(loader.receipt(folder, jobs[mode], done)))
        job = contract.job_spec(RUN, jobs[mode]["job_id"], EVAL, sha, TRAIN)
        with pytest.raises(ValueError, match="checkpoint mode"):
            loader.load_s3(root, folder, job, "cpu")
        # Restore the original for the reverse exchange.
        ck = torch.load(dest, map_location="cpu", weights_only=True)
        ck.update(state=states[mode], spec=specs[mode])
        ck["optimizer_steps"]["casr.tac_gate"] = 8000 if mode == "parallel" else 0
        torch.save(ck, dest)
