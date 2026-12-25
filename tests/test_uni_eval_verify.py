from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from campaign_shared import job_spec
from fm_vision_probe import integrate
from train_tacmind import noise
from uni_eval_metrics import alarm_times, edit_counts, geometry, motion
from uni_eval_verify import check_packet, check_route, TASK
from uni_eval_worker import conditions


def test_ninth_command_uses_same_time_slot_then_post_state():
    y = np.zeros((5, 16, 8))
    y[0, 7, 1], y[0, 8, 1], y[1, 0, 1] = .01, .02, .035
    y[3, 0, 3] = .1
    u = y[:, :8].reshape(-1, 8)
    q = np.vstack((np.zeros(8), u))
    q[9, 0] = .007
    m = motion(dict(predicted=y, target=u, q=q))
    assert m["rewrite_mrad"][8] == pytest.approx(15)
    assert m["jump_mrad"][8] == pytest.approx(25)
    assert m["post_mae_mrad"][8] == pytest.approx(1)
    assert m["post_mae_mrad"][7] == 0
    a = alarm_times(m)
    assert a["first_alarm_t"] == a["later_alarm_t"] == 24
    assert a["recovery_after_alarm_t"] == 26
    assert a["next_alarm_t"] is None


def test_goal_coordinates_do_not_turn_wrong_pad_into_success():
    p = np.array([[.4, 0, .05, 1, 0, 0, 0], [.4, -.08, .035, 1, 0, 0, 0],
                  [.4, .08, .015, 1, 0, 0, 0], [.4, -.08, .015, 1, 0, 0, 0]])
    def pad(y):
        return np.array([[.4, y, 0, 1, 0, 0, 0]])
    g = geometry(dict(item=p, ee=p, orange=pad(-.08), green=pad(.08)), "orange")
    assert g["axis_mm"].tolist() == [0, 80, -80, 80]
    assert g["goal_ok"].tolist() == [False, False, False, True]
    assert g["other_ok"].tolist() == [False, False, True, False]
    assert g["goal_xy_ok"][1] and g["goal_z_mm"][1] == pytest.approx(20)


def test_edits_use_request_and_per_channel_denominators():
    rows = [dict(t=8*i, edits=sum(e), edit_lag1=e[0], edit_lag4=e[1], edit_lag8=e[2])
            for i, e in enumerate([(0, 0, 0), (1, 0, 1), (0, 0, 1)])]
    counts = edit_counts(rows)
    assert counts["n_edited_requests"] == counts["n_edited_lag8"] == 2
    assert counts["first_edit_t"] == counts["first_edit_lag1_t"] == 8
    assert counts["first_edit_lag4_t"] is None


@pytest.mark.parametrize("name", ["a_parallel", "a_query", "a_hybrid", "b_s2", "b_s3"])
def test_lossless_packet_and_falsifications(name):
    j = job_spec("test", name, "c"*40, "d"*64 if name.startswith("b") else None)
    n, mode = j["cond_dim"], j["mode"]
    norm = dict(cm=torch.ones(n), cs=torch.ones(n), ym=torch.ones(8), ys=torch.ones(8))
    raw = torch.arange(32).float()
    native, x, effective = conditions(raw[None], norm, j["schema"])
    eps = noise(0, TASK, 8800, 8)[None]
    a = integrate(lambda v, t, global_cond: v*.001, x, eps, norm, True)
    gate = np.array([.9], "f")
    a.update(state=np.zeros((9, 8)), touch=np.zeros((32, 2, 28, 16), "u1"),
             rgb=np.zeros((4, 2, 256, 256, 3), "u1"), vis=np.zeros((1, 64, 1024), "f2"),
             tact=np.zeros((1, 16, 512), "f2"), compute_ms=np.array(1.),
             condition=raw[None].numpy(), x=x.numpy(), effective=effective.numpy(), eps=eps.numpy(),
             x_native=native.numpy(), prefix=a["physical"][:8], tac_gate=gate,
             query_delta_l2=np.full(20, float(mode in ("query", "hybrid"))),
             direct_l2=np.full(20, float(mode in ("parallel", "hybrid"))),
             casr_l2=np.ones(20), query_sum_error=np.zeros(20))
    def check(b):
        return check_packet(b, j, 8800, 8, raw.numpy(), norm, gate)
    assert check(a).sum() == (3 if j["schema"] == "S1" else 0)
    with pytest.raises(ValueError):
        check_route(dict(a, direct_l2=1-a["direct_l2"]), mode, gate)
    for k in ("effective", "x", "ends", "physical", "prefix", "eps", "call_velocities"):
        with pytest.raises(AssertionError):
            check(dict(a, **{k: a[k]+1}))
