"""The online audit must follow the columns actually consumed by each policy."""
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from uni_state_conditions import excursion, physical_condition, prefix, shared, verify_packet
from uni_state_compare import check_independent, table


@pytest.mark.parametrize("schema", ["S2", "S3"])
def test_roundtrip_packet_and_wrong_input_rejected(schema):
    job = shared.job_spec("unit", "b_"+schema.lower(), "9"*40, "1"*64)
    q = np.arange(11*9, dtype="f").reshape(11, 9)*.0001
    t = 8
    raw = physical_condition(q, False)[t:t+1]
    plan = np.ones((16, 8), "f")
    cols = list(job["indices"])
    eff = raw[:, cols]
    x = (eff-1)/2
    norm = dict(cm=np.ones(len(cols), "f"), cs=np.full(len(cols), 2., "f"))
    packet = dict(key=[0, 8801, t], state=q[:9, :8], job=np.frombuffer(bytes.fromhex(shared.digest(job)), "u1"),
                  condition=raw, effective=eff, x=x, x_native=x, physical=plan, prefix=plan[:8])
    def check(**changes):
        return verify_packet(dict(packet, **changes), job, 8801, t, q, raw, plan, norm)
    np.testing.assert_array_equal(check(), x[0])
    for k in ("condition", "state", "effective", "x", "x_native", "physical", "prefix"):
        with pytest.raises(AssertionError):
            check(**{k: packet[k]+.01})
    with pytest.raises(ValueError):
        check(job=np.zeros(32, "u1"))
    with pytest.raises(AssertionError):
        check(key=[0, 8800, t])


def test_excess_differs_from_largest_z_and_ignores_removed_inputs():
    raw = np.zeros(32)
    raw[[15, 23, 31]] = 1e3
    raw[5] = 3
    raw[25] = -2
    train = np.ones(32)
    train[5] = 3.5
    train[25] = 1.8
    def measure(schema):
        return excursion(shared.select_condition(raw, schema), shared.select_condition(train, schema), schema)
    result = measure("S2")
    assert result["max_channel"] == "J6" and result["margin_channel"] == "J2_lag8"
    assert result["margin_input_z"] == -2 and result["margin_z"] == pytest.approx(.2)
    assert result["outside_channels"] == 1 and result["lag_max_abs_z"] == 2
    assert measure("S3")["outside_channels"] == 0 and measure("S3")["lag_max_abs_z"] is None
    raw[25] = -1.800009
    assert measure("S2")["outside_channels"] == 0
    with pytest.raises(ValueError):
        excursion(raw, train, "S2")


def test_direction_uses_state_eight_and_target_seven():
    q = np.zeros((10, 9))
    q[8, 6] = .008
    q[9, 6] = -.050
    item = np.zeros((10, 7))
    item[8, 1] = .006
    u = np.zeros((9, 8))
    u[7, 6] = .009
    u[8, 6] = -.030
    pad = np.array([0., .08])
    result = prefix(q, item, -pad, pad, u)
    assert result["observed_dj7_mrad"] == 8 and result["command_dj7_mrad"] == 9
    assert result["goal_projection_mm"] == -6 and result["item_dy_mm"] == 6
    assert prefix(q, item, pad, -pad)["goal_projection_mm"] == 6


def test_compare_both_verified_recoveries_separately(tmp_path):
    refs, rows = [], []
    for s in shared.SCENES:
        keys = dict(schema="S2", scene=s, choice="rough", goal="orange", checkpoint_sha256="c"*64,
                    first_alarm_t=8, recovery_start_t=21)
        refs.append(dict(keys, job_id="b_s2", variant="native", train_seed=0, n_edited_requests=0,
                         recovery_after_alarm_t=9, next_alarm_t=20, first_other_pose_state=None,
                         first_block_axis_mm=1., first_lost_bilateral_state=None,
                         max_relative_ee_drift_mm=0., latency_p50_ms=5., latency_p95_ms=6.))
        rows.append(dict(keys, group="b_s2", recovery_from_any_alarm_t=9, after_any_recovery_alarm_t=20,
                         other_pose_first=None, prefix_goal_projection_mm=1., first_nonbilateral=None,
                         max_item_ee_drift_mm=0., rtt_p50_ms=5., rtt_p95_ms=6.))
    path = tmp_path / "decisions.csv"
    table(path, refs)
    check_independent(path, rows)
    rows[0]["recovery_start_t"] = 9
    with pytest.raises(AssertionError, match="recovery_start_t"):
        check_independent(path, rows)


def test_green_pose_is_relative_to_task_and_can_lapse():
    from uni_state_conditions import pad_visits
    states = [dict(state=t, left_mm=int(t != 6), right_mm=int(t not in (5, 6)),
                   other_pose=t in (1, 3, 4), success=t == 16, projected_mm=t,
                   goal_mm=4., other_mm=29., dx_mm=2., dy_mm=2., dz_mm=2., cosine=1.)
              for t in range(17)]
    rough = pad_visits(states, "orange")
    assert rough["first_green_state"] == 1 and rough["green_states"] == 3
    assert rough["green_through_end"] == 0 and rough["first_no_press_state"] == 6
    assert rough["end_green_mm"] == 29. and rough["projected_9_mm"] == 9
    plain = pad_visits(states, "green")
    assert plain["first_green_state"] == 16 and plain["green_through_end"] == 1
    assert plain["green_states"] == 1 and plain["end_green_mm"] == 4.
