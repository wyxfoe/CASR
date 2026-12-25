"""CPU checks of sealed provenance, validation and the on-policy packet contract."""
import json
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from fm_vision_probe import integrate
from s3_campaign_contract import job_spec, vision_job
from s3_eval_protocol import BASE_CODE
from s3_eval_verify import audit, check_source, check_trial
from s3_eval_worker import check_paths
from train_tacmind import noise
from uni_eval_protocol import digest, implementation
from uni_eval_verify import check_packet
from uni_eval_worker import conditions
from univtac_data import TASK


def job(mode):
    return job_spec("uni_20261225_095514", "s3_" + mode, "a"*40, "b"*64, "c"*40)


def test_no_historical_fallback(tmp_path):
    original = tmp_path / "runs/univtac_20261223"
    for name in ("sim/plan.json", "sim/complete.json", "inputs/inputs.json"):
        p = tmp_path / name
        p.parent.mkdir(exist_ok=True)
        p.write_text("{}")
    with pytest.raises(ValueError, match="historical evidence"):
        audit(original, tmp_path, vision_job(), tmp_path, None, None)
    with pytest.raises((KeyError, ValueError)):
        audit(original, tmp_path, dict(vision_job(), mode="parallel"), tmp_path, None, None)
    base = implementation(job("parallel"))
    assert digest(base) == BASE_CODE
    with pytest.raises(ValueError, match="code manifest"):
        check_source(job("parallel"), base)


def test_native_metadata_and_trace_required(tmp_path):
    spec = job("query")
    key = "8801_query"
    meta = tmp_path / "sim" / key / "native"
    meta.mkdir(parents=True)
    (tmp_path / "inputs").mkdir()
    (tmp_path / "inputs" / f"s3_query_{key}.json").write_text('{"attempt":"01"}')
    result = dict(choice="rough", goal="orange", contact_initialization="official pre_move",
                  success=False, files={"trajectory.npz": "d"*64})
    ack = dict(attempt="01", trace_sha256="d"*64)
    done = dict(attempt="01", controller={key: ack}, results={key: result})
    state = dict(physical=np.array([10, 12]))
    def check():
        return check_trial(tmp_path, spec, done, 8801, state, False)
    for outcome, end in (("success", 12), ("failed", 10), ("failed", 12)):
        (meta / "metadata.json").write_text(json.dumps({"8801": dict(result=outcome, cost_physics_step=end)}))
        if outcome == "failed" and end == 12:
            assert check() == "d"*64
        else:
            with pytest.raises(ValueError, match="official metadata"):
                check()
    for data, field, wrong in ((ack, "trace_sha256", "a"*64), (ack, "attempt", "02"),
                               (result, "choice", "plain"), (result, "goal", "green")):
        before, data[field] = data[field], wrong
        with pytest.raises(ValueError):
            check()
        data[field] = before


@pytest.mark.parametrize("mode", ["parallel", "query"])
@pytest.mark.parametrize("t", [0, 8, 16])
def test_packet_normalization_noise_and_solver(mode, t):
    # Software fixture. No trained model, scene observation or policy evaluation.
    spec = job(mode)
    norm = dict(cm=torch.arange(8).float(), cs=torch.ones(8), ym=torch.zeros(8), ys=torch.ones(8))
    raw = torch.arange(32).float()
    native, x, effective = conditions(raw[None], norm, "S3")
    np.testing.assert_array_equal(x, np.zeros((1, 8)))
    eps = noise(0, TASK, 8800, t)[None]
    a = integrate(lambda v, tau, global_cond: .01*v, x, eps, norm, track=True)
    gate = np.array([.9], "f")
    a.update(state=np.zeros((9, 8), "f"), touch=np.zeros((32, 2, 28, 16), "u1"),
             rgb=np.zeros((4, 2, 256, 256, 3), "u1"), vis=np.zeros((1, 64, 1024), "f2"),
             tact=np.zeros((1, 16, 512), "f2"), compute_ms=np.array(1.),
             condition=raw[None].numpy(), x=x.numpy(), effective=effective.numpy(), eps=eps.numpy(),
             x_native=native.numpy(), prefix=a["physical"][:8], tac_gate=gate,
             query_delta_l2=np.full(20, float(mode == "query")),
             direct_l2=np.full(20, float(mode == "parallel")),
             casr_l2=np.ones(20), query_sum_error=np.zeros(20))
    def check(packet):
        check_paths(packet, mode)
        return check_packet(packet, spec, 8800, t, raw.numpy(), norm, gate)
    assert not check(a).any()
    for key in ("eps", "effective", "condition", "prefix", "physical", "ends", "call_times", "call_velocities"):
        with pytest.raises(AssertionError):
            check({**a, key: a[key]+1})
