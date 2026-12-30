"""CPU-only execution contracts. The opt-in suite runs in an isolated interpreter."""
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import torch


ROOT = Path(__file__).resolve().parents[3]


@pytest.fixture
def api(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT/"scripts"))
    from scripts.casr_direct_temporal.engine import fit, replay
    return fit, replay


def test_current_replay_reads_only_current_pairs(api, tmp_path, monkeypatch):
    """Synthetic transport records, no network, model, training or simulator."""
    _, r = api
    raw = tmp_path/"replay.npz"
    rgb = np.zeros((3, 17, 2, 256, 256, 3), dtype=np.uint8)
    for i in range(3):
        rgb[i] = np.arange(17, dtype=np.uint8)[:, None, None, None, None] + 20*i
    data = dict(ids=np.array([[1201007, t] for t in (0, 4, 52)], np.int64),
                state=np.zeros((3, 9), np.float32), length=np.array([0, 4, 31], np.int64),
                touch=np.arange(3*32*2*28*16, dtype=np.uint8).reshape(3, 32, 2, 28, 16))
    np.savez(raw, rgb=rgb, **data)
    loader = np.lib.npyio.NpzFile.__getitem__
    opened = []

    def guarded(obj, k):
        opened.append(k)
        assert k != "rgb"
        return loader(obj, k)

    with monkeypatch.context() as patch:
        patch.setattr(np.lib.npyio.NpzFile, "__getitem__", guarded)
        cur = r.inputs(raw, "recog07", "D_CUR")
    assert set(opened) == {"ids", "touch", "state", "length"}
    short = r.inputs(raw, "recog07", "D_SHORT")
    for i, ((episode, t, c), (e, s, h)) in enumerate(zip(cur, short, strict=True)):
        assert (episode, t) == (e, s) == tuple(data["ids"][i])
        np.testing.assert_array_equal(c["rgb"], np.repeat(rgb[i, -1:], 17, axis=0))
        np.testing.assert_array_equal(h["rgb"], rgb[i])
        for key in ("state", "length", "touch"):
            np.testing.assert_array_equal(c[key], data[key][i])
    data["ids"][1, 1] = 8
    np.savez(raw, rgb=rgb, **data)
    with pytest.raises(ValueError, match="replay keys"):
        r.inputs(raw, "recog07", "D_CUR")
    with pytest.raises(ValueError, match="Direct validation"):
        r.inputs(raw, "recog07", "D_SPAVG")


def test_cache_contract_and_exact_preflight_thresholds(api):
    _, r = api
    names = ("current", "length", "touch", "instant")
    r.check_fields("D_CUR", names)
    r.check_fields("D_SHORT", names + ("past",))
    for mode, bad in (("D_CUR", (*names, "past")), ("D_SHORT", names),
                      ("D_CUR", names[:-1]), ("D_SHORT", (*names[:2], "past", "instant"))):
        with pytest.raises(ValueError, match="sensor features"):
            r.check_fields(mode, bad)
    x = np.zeros((3, 16, 8))
    y = x.copy()
    y[2, -1, [6, 7]] = [.005, .05]
    assert r.difference(x, y) == dict(arm_max_rad=.005, grip_max=.05)
    for j in (6, 7):
        bad = y.copy()
        bad[2, -1, j] += 1e-9
        with pytest.raises(ValueError, match="mismatch"):
            r.difference(x, bad)


def test_direct_observer_checks_mask_and_path(api):
    _, r = api
    a = torch.ones(3, 16, 8)
    obs = dict(gf=a/4, f=a, a=a, c=a, gh=a/2, r=a, valid=torch.tensor([False, True, True]))
    obs["y"] = a * torch.tensor([1.25, 1.75, 1.75])[:, None, None]
    r.check_call(obs)
    for bad in (dict(gq=a), dict(valid=~obs["valid"]), dict(y=a)):
        with pytest.raises(ValueError):
            r.check_call({**obs, **bad})


def test_fit_requires_unclaimed_unfinished_key(api, tmp_path, monkeypatch):
    fit, _ = api
    root = tmp_path/"run"
    control = root/"control"
    control.mkdir(parents=True)
    (control/"protocol.json").write_text("{}")
    row = {"run_id": root.name, "mode": "D_CUR", "train_seed": "2", "steps": "8000", "batch": "128"}
    monkeypatch.setattr(fit, "authorize", lambda *_: row)
    monkeypatch.setattr(fit, "execution", lambda *_: Path("lease"))
    monkeypatch.setenv("CASR_GIT_REVISION", "rev")
    monkeypatch.setenv("CASR_PACKAGE_SHA256", "pkg")
    monkeypatch.setattr(fit.subprocess, "Popen", lambda *_a, **_kw: pytest.fail("no process expected"))
    (control/"preflight_recog07.json").write_text(json.dumps({
        "protocol_sha256": fit.sha(control/"protocol.json"), "modes": ["D_SHORT", "D_CUR"],
        "git": "rev", "package": "pkg"}))
    (control/"claims/train_D_CUR_s2").mkdir(parents=True)
    with pytest.raises(FileExistsError):
        fit.run_one(root, "D_CUR", 2)
    target = root/"train/recog07/D_CUR_s2"
    target.mkdir(parents=True)
    (target/"completed.json").write_text("{}")
    for resume in (True, False):
        with pytest.raises(ValueError, match="immutable"):
            fit.run_one(root, "D_CUR", 2, resume)


def test_direct_only_opt_in_and_transport(tmp_path):
    # Never let the Direct mode constants enter another test module's import cache.
    script = Path(__file__).with_name("direct_worker_cases.py")
    env = dict(os.environ, CASR_DIRECT_TEMPORAL="1", CUDA_VISIBLE_DEVICES="",
               PYTHONDONTWRITEBYTECODE="1", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
               PYTHONPATH=os.pathsep.join((str(ROOT/"scripts"), str(ROOT), os.environ.get("PYTHONPATH", ""))))
    subprocess.run([sys.executable, str(script), str(tmp_path)], cwd=ROOT, env=env, check=True)


def test_independent_evaluation_checks_all_actions(api):
    from scripts.casr_direct_temporal.engine.audit import check_replay
    rows = [dict(episode=1201007, t=t, valid=True, exact_singleton=True,
                 arm_max_mrad=3., grip_max=.001) for t in (0, 4, 52)]
    mixed = dict(valid=True, keys=[[1201007, t] for t in (0, 4, 52)], observer_exact=True,
                 length=[0, 4, 31], calls=20, fields=["current", "length", "touch", "instant"],
                 wire_rgb_count=1, touch_frames=32, direct=True, correction=False, noise_sha256="hash")
    for key in ("raw_vs_stored", "raw_vs_validation", "stored_vs_validation"):
        mixed[key] = dict(arm_max_rad=.005, grip_max=.05)
    proof = dict(valid=True, mixed=mixed, rows=rows)
    assert check_replay(proof, "D_CUR")["arm_max_mrad"] == 5
    with pytest.raises(ValueError):
        check_replay(proof, "D_SHORT")
    mixed["stored_vs_validation"]["grip_max"] += .00001
    with pytest.raises(ValueError, match="mixed"):
        check_replay(proof, "D_CUR")


def test_independent_optimizer_progress_rejects_repetition(api, tmp_path):
    import math
    from scripts.casr_direct_temporal.engine.audit import verify_logs
    f = tmp_path/"train.jsonl"
    rows = []
    for step in [1, *range(250, 8001, 250)]:
        phase = math.pi*max((step-250)/7750, 0)
        lr = 2e-4*min(step/250, 1)*(.525+.475*math.cos(phase))
        rows.append(json.dumps(dict(step=step, lr=lr, peak_bytes=9, loss=1., grad=1.)))
    f.write_text("\n".join(rows))
    assert verify_logs(f) == 9
    f.write_text("\n".join(rows + [rows[-1]]))
    with pytest.raises(ValueError, match="duplicate"):
        verify_logs(f)
