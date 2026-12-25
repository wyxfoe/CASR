from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from uni_eval_ranges import columns, GROUPS, phase, signed_excess


def test_signed_column_extrema_include_endpoints_and_respect_asymmetry():
    values = np.array([-1.5, -1., 2., 2.125])
    # An absolute-peak comparison would miss the first excursion.
    np.testing.assert_array_equal(signed_excess(values, np.full(4, -1.), np.full(4, 2.)),
                                  [-.5, 0., 0., .125])


def test_actual_current_finger_is_not_a_treated_lag():
    assert sorted(i for v in GROUPS.values() for i in v) == list(range(32))
    assert len(GROUPS["arm_lags"]) == 21
    assert columns(7) == dict(col=7, axis="F1", group="finger_now", lag=0, unit="um", factor=40000)
    assert columns(24)["axis"] == "J1" and columns(24)["lag"] == 8
    assert [columns(k)["lag"] for k in GROUPS["finger_lags"]] == [1, 4, 8]


def test_first_alarm_order_is_not_rounded_to_a_replan():
    assert [phase(t, 40) for t in (32, 40, 48)] == ["before", "at", "after"]
    assert [phase(t, 41) for t in (40, 48)] == ["before", "after"]
    assert phase(16, None) == "no_alarm"
