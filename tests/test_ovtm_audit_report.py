"""No artifact paths required for checking timing and exclusion rules."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from ovtm_audit_report import annotate, comparison_window, signal_summary
from ovtm_audit_io import CAP, PLUG


def test_no_timestamp_transfer_from_repeat():
    r = dict(task=PLUG[1], coverage="sparse", stage="unresolved_legacy", event_s=None, success=False)
    annotate([r])
    assert r["event_s"] is None and r["cue_s"] is None and "control_n" not in r


def test_late_lift_is_right_censored():
    pool = [dict(target_lift_s=5., goal_geometry_s=7.), dict(target_lift_s=3., goal_geometry_s=6.)]
    r = dict(task=CAP[0], stage="target_lifted_no_verified_placement", target_lift_s=9., duration_s=10.)
    w = comparison_window(r, pool)
    assert w["slowest_ref_s"] == 3. and w["still_missing_at_s"] is None
    assert comparison_window(dict(r, duration_s=12.), pool)["still_missing_at_s"] == 12.


def test_arm_error_known_after_command_and_equal_time_not_prior():
    r = dict(task=CAP[0], policy="query", group="nominal", success=False, cue_s=.2, event_s=.25,
             first_arm_oor_t=4, arm_post_over_demo_t=4, coverage="trajectory")
    row, = signal_summary([r])
    assert row["arm_oor_before_cue"] == row["arm_post_over_demo_before_event"] == 0
    assert row["arm_oor_before_event"] == 1
    assert "rewrite_gt50_available" not in row
