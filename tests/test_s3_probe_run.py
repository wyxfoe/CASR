"""No policy forwards or external data. The numerical fixture is a constant zero velocity field."""
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from campaign_shared_plan import write
from fm_vision_probe import physical
from s3_campaign_contract import MODES, SCENES, VISION, job_spec, vision_job
from s3_probe_inputs import RUN_ID, raw_condition
from s3_probe_records import (PRIOR, STAGES, check_job, check_result, claim, identity, keys, name,
                              receipt, verify_key, verify_stage)
from s3_probe_run import stage_job
from train_tacmind import noise
from univtac_data import TASK


def test_cartesian_budget_and_pairing():
    groups = [keys(stage) for stage in STAGES]
    assert list(map(len, groups)) == [5, 155, 160, 160]
    assert PRIOR["vision-rest"] == ("vision0",)
    assert PRIOR["parallel"] == PRIOR["query"] == ("vision0", "vision-rest")
    planned = sum(groups, [])
    assert len(set(map(name, planned))) == len(planned) == 480
    assert set(planned) == {(m, s, d) for m in MODES for s in SCENES for d in range(32)}
    hashes = {}
    for key in planned:
        m, s, d = key
        rec = identity(key, {"job": {"checkpoint_sha256": m}}, {"packet_sha256": str(s)})
        assert rec["eps_sha256"] == hashes.setdefault((s, d), rec["eps_sha256"])
    assert len(set(hashes.values())) == 160


def test_s3_padding_and_scale():
    state = np.zeros((9, 8), dtype="f")
    state[:, 7] = .01
    raw = raw_condition({"state": state})
    assert raw.shape == (1, 32) and raw[0, 7] == .25 and not raw[0, 8:].any()


def test_reject_wrong_stage_or_weight(tmp_path):
    job = job_spec(RUN_ID, "s3_query", "a"*40, "b"*64, "c"*40)
    check_job("query", job)
    check_job("vision0", vision_job())
    for stage, bad in (("parallel", job), ("query", dict(job, cond_dim=32)),
                       ("query", dict(job, run_id="uni_20261225_095513")),
                       ("query", dict(job, checkpoint_sha256=VISION)),
                       ("vision-rest", dict(vision_job(), source_sha="a"*40))):
        with pytest.raises(ValueError):
            check_job(stage, bad)
    with pytest.raises(ValueError, match="fixed"):
        stage_job("vision0", tmp_path, tmp_path, {})
    with pytest.raises(ValueError, match="required"):
        stage_job("parallel", None, tmp_path, {})
    with pytest.raises(ValueError, match="completed stage"):
        verify_stage(tmp_path, "vision0", "a"*40, {}, ())


def fixture(key):
    mode, scene, draw = key
    eps = noise(draw, TASK, scene, 0).numpy()[None]
    times = np.linspace(0, 1, 11, dtype="f")
    calls = np.column_stack((times[:-1], times[:-1]+np.diff(times)/2)).ravel()
    a = dict(x=np.zeros((1, 8), "f"), output_z=eps.copy(), output=eps.copy(),
             eps=eps, call_inputs=eps.repeat(20, 0), call_times=calls,
             call_velocities=np.zeros((20, 16, 8), "f"), ends=eps.repeat(10, 0),
             physical=physical(eps), prefix=physical(eps)[:8], tac_gate=np.ones(1, "f"),
             query_delta_l2=np.full(20, int(mode == "query"), "f"),
             direct_l2=np.full(20, int(mode == "parallel"), "f"),
             query_sum_error=np.zeros(20, "f"), casr_l2=np.ones(20, "f"))
    return a, {k: v.copy() for k, v in a.items()}, dict(ym=np.zeros(8, "f"), ys=np.ones(8, "f"))


@pytest.mark.parametrize("mode", MODES)
def test_route_grid_noise_and_prefix(mode):
    key = mode, 8802, 0
    result, packet, norm = fixture(key)
    check_result(key, result, packet, norm, packet["tac_gate"])
    for k in ("x", "eps", "call_inputs", "call_times", "ends", "physical", "prefix", "tac_gate",
              "query_delta_l2", "direct_l2", "casr_l2", "query_sum_error"):
        bad = result[k].copy()
        bad.flat[-1] = 1 - bad.flat[-1]
        with pytest.raises((AssertionError, ValueError)):
            check_result(key, dict(result, **{k: bad}), packet, norm, packet["tac_gate"])
    if mode == "vision":
        packet["physical"][-1, 6] += 1e-5
        with pytest.raises(AssertionError):
            check_result(key, result, packet, norm, packet["tac_gate"])


def test_no_duplicate_or_unsealed_resume(tmp_path):
    key = "vision", 8801, 0
    result, packet, norm = fixture(key)
    info = dict(job=vision_job(), tac_gate=[1.])
    obs = dict(packet_sha256="a"*64)
    data = (dict(norm=norm), {8801: packet}, {8801: obs})
    folder = claim(tmp_path, key, info, obs)
    with pytest.raises(FileExistsError):
        claim(tmp_path, key, info, obs)
    with pytest.raises(ValueError, match="unresolved"):
        verify_key(tmp_path, key, info, data)
    f = folder / "result.npz"
    np.savez(f, **result)
    errors = check_result(key, result, packet, norm, packet["tac_gate"])
    write(folder / "receipt.json", receipt(folder, key, info, obs, result, errors))
    verify_key(tmp_path, key, info, data)
    with pytest.raises(ValueError, match="reservation"):
        verify_key(tmp_path, key, dict(info, source_sha="a"*40), data)
    f.write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed"):
        verify_key(tmp_path, key, info, data)
