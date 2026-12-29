"""CPU only. Feed the file protocol synthetic receipts without a policy or simulator."""
import itertools

import pytest

from four_policy.sim import contract as c


def job(root, task=c.UNI, method="diffusion", seed=1, scene=8800):
    out = root / "rollout" / task / f"{method}_s{seed}" / str(scene)
    return dict(task=task, method=method, seed=seed, scene=scene, checkpoint_sha256="1"*64, out=str(out))


def test_matrix_and_original_draws():
    valid = set()
    for k in itertools.product((c.UNI, c.RECOG, "recog/07", "other"), ("act", "diffusion", "DPX", "act_rgb"),
                               (-1, 0, 1, 2, 3, True), (*c.U1, *c.T1, *c.T2, 8805, 9005, 9115, 10000)):
        try:
            g = c.key(*k)
        except ValueError:
            continue
        assert type(k[2]) is int
        assert k[3] in c.GROUPS[g["group"]][1]
        valid.add(k)
    assert len(valid) == 80
    assert sum(r[0] == c.UNI for r in valid) == 20
    assert (c.UNI, "act", 0, 8800) not in valid
    assert (c.RECOG, "act", 2, 9100) not in valid
    assert [c.noise_seed(c.UNI, 8800, t) for t in (0, 8)] == [3368463095, 2066172333]
    assert [c.noise_seed(c.RECOG, 9000, t) for t in (0, 4)] == [3461913916, 2194370095]


@pytest.mark.parametrize("invalid", [dict(task=c.RECOG), dict(seed=True), dict(train_seed=0),
                                     dict(mode="NF"), dict(scene_id=8801), dict(revision="0"*40),
                                     dict(group="T1"), dict(checkpoint_sha256="bad"), dict(out="/tmp")])
def test_reject_conflicts(tmp_path, invalid):
    with pytest.raises(ValueError):
        c.output(tmp_path, c.UNI, "a"*40, dict(job(tmp_path), **invalid))


def test_ack_and_failure_are_separate(tmp_path, monkeypatch):
    path = tmp_path / "q"
    path.mkdir()
    request = job(tmp_path)
    c.publish(path / "ready.json", request)
    calls = []

    def execute(dest, g):
        assert (path / "active.json").is_file() and not (path / "ready.json").exists()
        assert str(dest) == request["out"]
        calls.append(g)
        return dict(g, official_valid=True, archive_complete=True, success=False, reason="step_limit")

    def controller(_):
        assert not (path / "active.json").exists()
        done = c.read(path / "done.json")
        assert done["ok"] and not done["success"]
        (path / "done.json").rename(path / "ack.json")
        c.publish(path / "ready.json", request)

    monkeypatch.setattr(c.time, "sleep", controller)
    with pytest.raises(ValueError, match="duplicate"):
        c.queue(path, tmp_path, c.UNI, "a"*40, execute)
    assert not c.read(path / "done.json")["ok"]
    assert len(calls) == 1
    with pytest.raises(ValueError, match="stale"):
        c.queue(path, tmp_path, c.UNI, "a"*40, execute)


def test_terminal_survives_incomplete_archive(tmp_path):
    c.publish(tmp_path / "ready.json", job(tmp_path))

    def interrupted(dest, ids):
        dest.mkdir(parents=True)
        c.publish(dest / "terminal.json", dict(ids, official_valid=True, success=False, steps=300))
        raise OSError("archive failed")

    with pytest.raises(OSError):
        c.queue(tmp_path, tmp_path, c.UNI, "a"*40, interrupted)
    r = c.read(tmp_path / "done.json")
    assert not r["ok"] and r["official_valid"] and not r["success"]
    assert (tmp_path / "active.json").is_file()
    with pytest.raises(ValueError, match="occupied"):
        c.output(tmp_path, c.UNI, "a"*40, job(tmp_path))
